from __future__ import annotations

import json
from typing import Any

import pytest

from canonarc import EpisodeRecord, EpistemicUpdate, POVSpec, StepDelta, World
from canonarc.engine import RetrievalQuery
from canonarc.extractors import CallableExtractor
from canonarc.models import EdgeDelta, EntityDelta, POVView
from canonarc.presets import (
    DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS,
    ConversationalAdapter,
    NarrativeToMAdapter,
    conversational_config,
    narrative_tom_config,
)
from canonarc.workflows.extraction import (
    ExtractionConfig,
    ExtractionSchemaOptions,
    build_extraction_messages_for_timeline,
    build_extraction_schema,
)


def test_build_extraction_schema_strips_engine_managed_fields_and_respects_options() -> None:
    default_schema = build_extraction_schema()
    ep_props = default_schema["$defs"]["EpisodeInput"]["properties"]
    alias_props = default_schema["$defs"]["AliasInput"]["properties"]

    # Engine-managed / retrieval-only fields are always stripped
    for forbidden in ("timeline_id", "step", "consolidated_from", "match_score"):
        assert forbidden not in ep_props
    for forbidden in ("valid_from_step", "valid_to_step"):
        assert forbidden not in alias_props

    # NarrativeToM slim schema prunes aliases, flashbacks, hierarchy, salience, metadata, etc.
    tom_config = narrative_tom_config()
    tom_schema = build_extraction_schema(
        tom_config.graph, ExtractionConfig(schema=DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS)
    )
    top_props = tom_schema["properties"]
    tom_defs = tom_schema["$defs"]

    assert "AliasInput" not in tom_defs
    assert "add_aliases" not in tom_defs["EntityDelta"]["properties"]
    assert "remove_aliases" not in tom_defs["EntityDelta"]["properties"]
    assert "base_attributes" not in tom_defs["EntityDelta"]["properties"]
    assert "remove" not in tom_defs["EntityDelta"]["properties"]
    assert "merge_state" not in tom_defs["EntityDelta"]["properties"]
    assert "remove" not in tom_defs["EdgeDelta"]["properties"]
    assert "merge" not in tom_defs["EdgeDelta"]["properties"]

    for field in ("is_flashback", "story_time", "chapter_id", "scene_id"):
        assert field not in top_props
    for field in ("story_time", "chapter_id", "scene_id", "salience", "metadata"):
        assert field not in tom_defs["EpisodeInput"]["properties"]
    for field in ("representation", "as_of_step", "metadata"):
        assert field not in tom_defs["EpistemicUpdate"]["properties"]

    # Essential ToM fields remain intact
    for field in ("entity_id", "canonical_name", "kind", "state", "private_state"):
        assert field in tom_defs["EntityDelta"]["properties"]
    for field in ("episode_id", "predicate", "summary", "participants", "witnesses", "location_id"):
        assert field in tom_defs["EpisodeInput"]["properties"]
    for field in (
        "scope",
        "observer_chain",
        "group_members",
        "target_type",
        "target_key",
        "status",
        "source",
        "believed_payload",
        "is_deceptive",
    ):
        assert field in tom_defs["EpistemicUpdate"]["properties"]

    # Significant prompt-size reduction vs pretty full Pydantic schema
    raw_pretty = json.dumps(StepDelta.model_json_schema(), indent=2)
    tom_compact = json.dumps(tom_schema, separators=(",", ":"))
    assert len(tom_compact) < len(raw_pretty) * 0.36


def test_callable_extractor_uses_policy_pruned_schema() -> None:
    captured_schemas: list[dict[str, Any]] = []

    def _fake_fn(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        captured_schemas.append(schema)
        return {}

    tom_policy = narrative_tom_config()
    extractor = CallableExtractor(
        _fake_fn,
        graph=tom_policy.graph,
        extraction=ExtractionConfig(schema=DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS),
        schema_builder=build_extraction_schema,
    )
    delta = extractor.extract_delta("prompt", "scene", "Alice smiled politely.")
    assert isinstance(delta, StepDelta)
    assert len(captured_schemas) == 1
    schema = captured_schemas[0]
    assert "AliasInput" not in schema.get("$defs", {})
    assert "match_score" not in schema["$defs"]["EpisodeInput"]["properties"]
    assert "is_flashback" not in schema["properties"]


def test_narrative_tom_preset_defaults_and_instructions() -> None:
    preset = NarrativeToMAdapter()
    preset_config = narrative_tom_config()
    assert preset_config.graph.active_tiers == frozenset({1, 2, 3, 4, 6})
    assert not preset_config.graph.has_tier(5)
    assert NarrativeToMAdapter.schema_options == DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS
    assert preset.order_episodes_by == "step"
    assert preset.show_awareness is False
    assert preset.show_ignorant is False

    with pytest.raises(ValueError, match="Invalid order_episodes_by"):
        NarrativeToMAdapter(order_episodes_by="chronological")  # type: ignore[arg-type]

    instructions = preset.extraction_instructions()
    assert "private_state" in instructions
    assert "facade" in instructions
    assert "concrete textual evidence of unexpressed thoughts, contradiction, or deception" in instructions
    assert "Do NOT invent hidden insincerity or motives for sincere/neutral statements." in instructions
    assert "multiple episodes" in instructions.lower()
    assert "target_type='entity'" in instructions
    assert "target_type='episode'" in instructions
    assert "observer_chain=['<char_a>', '<char_b>']" in instructions

    # Decoupled from RPG / InteractiveFictionAdapter specifics
    for rpg_term in ("balcony", "vault", "draught", "at most **1 primary"):
        assert rpg_term not in instructions.lower()

    # Compact schema is used by default in build_extraction_messages
    with World(":memory:", policy=narrative_tom_config()) as world:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(0, RetrievalQuery(text="Alice entered the kitchen."))
        sys_prompt, _ = build_extraction_messages_for_timeline(
            tl, ctx, "Alice entered the kitchen.", adapter=preset
        )
        schema_part = sys_prompt.split("### Target StepDelta JSON Schema:\n\n", 1)[1]
        assert "\n" not in schema_part
        parsed = json.loads(schema_part)
        assert "AliasInput" not in parsed.get("$defs", {})


def test_narrative_tom_preset_pov_private_state_gaps_and_provenance() -> None:
    preset = NarrativeToMAdapter()
    with World(":memory:", policy=narrative_tom_config()) as world:
        tl = world.timeline("main")
        # Step 1: Alice and Bob are in the kitchen; Alice gives insincere praise (private_state + facade)
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_alice",
                        canonical_name="Alice",
                        kind="character",
                        state={"location_id": "loc_kitchen"},
                        private_state={"true_feeling": "disappointed", "insincere": True},
                    ),
                    EntityDelta(
                        entity_id="char_bob",
                        canonical_name="Bob",
                        kind="character",
                        state={"location_id": "loc_kitchen"},
                    ),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_alice",
                        target_id="char_bob",
                        relation_type="facade",
                        state={"attitude": "warm_praise"},
                        reason="sparing Bob's feelings",
                    ),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_1",
                        step=1,
                        predicate="praise",
                        summary="Alice told Bob his soup tasted wonderful.",
                        participants={"char_alice": "speaker", "char_bob": "listener"},
                        witnesses=["char_alice", "char_bob"],
                        location_id="loc_kitchen",
                    ),
                ],
            ),
        )

        # Step 2: Bob leaves; Step 3: Alice confesses to Carol while Bob is away
        tl.commit_step(
            2,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_bob",
                        state={"location_id": "loc_garden"},
                    ),
                    EntityDelta(
                        entity_id="char_carol",
                        canonical_name="Carol",
                        kind="character",
                        state={"location_id": "loc_kitchen"},
                    ),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_2a",
                        step=2,
                        predicate="departure",
                        summary="Bob stepped out into the garden.",
                        participants={"char_bob": "actor"},
                        witnesses=["char_alice", "char_bob"],
                        location_id="loc_kitchen",
                    ),
                    EpisodeRecord(
                        episode_id="ep_2b",
                        step=2,
                        predicate="observation",
                        summary="Carol walked into the kitchen.",
                        participants={"char_carol": "actor"},
                        witnesses=["char_alice", "char_bob", "char_carol"],
                        location_id="loc_kitchen",
                    ),
                ],
            ),
        )

        tl.commit_step(
            3,
            delta=StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_3",
                        step=3,
                        predicate="confession",
                        summary="Alice admitted to Carol that the soup was far too salty.",
                        participants={"char_alice": "speaker", "char_carol": "listener"},
                        witnesses=["char_alice", "char_carol"],
                        location_id="loc_kitchen",
                    ),
                ],
            ),
        )

        # Step 4: Carol later tells Bob a softened version of ep_3
        tl.commit_step(
            4,
            delta=StepDelta(
                entities=[
                    EntityDelta(entity_id="char_bob", state={"location_id": "loc_kitchen"}),
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_bob"],
                        target_type="episode",
                        target_key="ep_3",
                        status="active",
                        source="testimony",
                        believed_payload={"summary": "Alice thought the soup needed less salt."},
                    )
                ],
            ),
        )

        # 1. Omniscient view at step 5 (after steps 1-4 committed) sees private_state and all events
        omni_ctx = tl.retrieve_context(5, RetrievalQuery(text="Alice and Bob in the kitchen.", top_k_episodes=10))
        omni_text = preset.render(omni_ctx)
        assert "### Narrative Context (Step 5)" in omni_text
        assert "[inferred private: true_feeling=disappointed, insincere=True]" in omni_text
        assert "[private:" not in omni_text
        assert "[facade]" in omni_text
        assert "Alice admitted to Carol that the soup was far too salty." in omni_text
        # Both episodes from step 2 are present in chronological order
        assert omni_text.index("Bob stepped out into the garden.") < omni_text.index(
            "Carol walked into the kitchen."
        )

        # 2. Bob's 1st-order POV at step 5: Alice's private_state is stripped; ep_3 shows secondhand provenance
        bob_ctx = tl.retrieve_context(
            5,
            RetrievalQuery(
                text="Alice and Bob in the kitchen.",
                pov=POVSpec.nested("char_bob"),
                top_k_episodes=10,
            ),
        )
        bob_text = preset.render(bob_ctx)
        assert "[inferred private:" not in bob_text
        assert "[private:" not in bob_text
        assert "reported at Step 4 (secondhand)" in bob_text
        assert "Alice thought the soup needed less salt." in bob_text
        assert "far too salty" not in bob_text

        # 3. Alice's 1st-order POV at step 5: sees her own private_state (hedged as inferred)
        alice_ctx = tl.retrieve_context(
            5,
            RetrievalQuery(
                text="Alice and Bob in the kitchen.",
                pov=POVSpec.nested("char_alice"),
                top_k_episodes=10,
            ),
        )
        alice_text = preset.render(alice_ctx)
        assert "[inferred private: true_feeling=disappointed, insincere=True]" in alice_text

        # 4. 2nd-order POV (Alice's model of Bob) at step 4 (after steps 1-3 committed):
        #    nested POV banner + co-presence + gap for step 3
        nested_ctx = tl.retrieve_context(
            4,
            RetrievalQuery(
                text="Alice and Bob in the kitchen.",
                pov=POVSpec.nested("char_alice", "char_bob", include_epistemic_gaps=True),
                top_k_episodes=10,
            ),
        )
        nested_text = preset.render(nested_ctx)
        assert "Perspective: What Alice knows about Bob's knowledge" in nested_text
        assert "Co-presence: Alice and Bob were co-present and directly witnessed" in nested_text
        assert "[Step 3: 1 event occurred while absent/unobserved]" in nested_text
        assert "[inferred private:" not in nested_text
        assert "[private:" not in nested_text


def test_conversational_and_narrative_tom_share_formatting_semantics() -> None:
    """Both ToM presets share POV-chain and EpisodeGap rendering with domain-appropriate step labels."""
    conv = ConversationalAdapter()
    narr = NarrativeToMAdapter()

    with World(":memory:", policy=conversational_config()) as world:
        tl = world.timeline("main")
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(entity_id="a", canonical_name="Alice", state={"location_id": "room"}),
                    EntityDelta(entity_id="b", canonical_name="Bob", state={"location_id": "room"}),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_1",
                        step=1,
                        predicate="statement",
                        summary="Alice greeted Bob.",
                        participants={"a": "speaker"},
                        witnesses=["a", "b"],
                        location_id="room",
                    )
                ],
            ),
        )
        tl.commit_step(
            2,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="b", state={"location_id": "away"})],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_2",
                        step=2,
                        predicate="disclosure",
                        summary="Alice spoke alone.",
                        participants={"a": "speaker"},
                        witnesses=["a"],
                        location_id="room",
                    )
                ],
            ),
        )
        ctx = tl.retrieve_context(
            3,
            RetrievalQuery(
                text="Alice and Bob",
                pov=POVSpec.nested("a", "b", include_epistemic_gaps=True),
                top_k_episodes=10,
            ),
        )
        conv_out = conv.render(ctx)
        narr_out = narr.render(ctx)

        assert "[Turn 2: 1 turn occurred while absent/unobserved]" in conv_out
        assert "[Step 2: 1 event occurred while absent/unobserved]" in narr_out
        assert "Perspective: What Alice knows about Bob's knowledge" in conv_out
        assert "Perspective: What Alice knows about Bob's knowledge" in narr_out


def test_extraction_schema_options_can_be_overridden_on_any_preset() -> None:
    extraction = ExtractionConfig(
        schema=ExtractionSchemaOptions(
            include_aliases=False,
            include_flashbacks=False,
            compact=False,
        )
    )
    with World(":memory:") as world:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(0, RetrievalQuery(text="Test scene."))
        sys_prompt, _ = build_extraction_messages_for_timeline(
            tl, ctx, "Test scene.", extraction=extraction
        )
        schema_part = sys_prompt.split("### Target StepDelta JSON Schema:\n\n", 1)[1]
        assert "\n" in schema_part  # compact=False pretty-printed
        parsed = json.loads(schema_part)
        assert "AliasInput" not in parsed.get("$defs", {})
        assert "is_flashback" not in parsed["properties"]


def test_omniscient_epistemic_beliefs_and_canonical_id_labels() -> None:
    """Option A: omniscient StepContext populates and renders divergent 1st-order & 2nd-order beliefs
    and resolves canonical names in awareness tags, locations, edges, and belief lines."""
    preset = NarrativeToMAdapter(show_awareness=True, show_ignorant=True)
    with World(":memory:", policy=narrative_tom_config()) as world:
        tl = world.timeline("main")
        # Step 1: Sally, Anne, and Bob are in the Playroom; Marble starts in Basket.
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_sally",
                        canonical_name="Sally",
                        kind="character",
                        state={"location_id": "loc_playroom"},
                    ),
                    EntityDelta(
                        entity_id="char_anne",
                        canonical_name="Anne",
                        kind="character",
                        state={"location_id": "loc_playroom"},
                    ),
                    EntityDelta(
                        entity_id="char_bob",
                        canonical_name="Bob",
                        kind="character",
                        state={"location_id": "loc_playroom"},
                    ),
                    EntityDelta(
                        entity_id="loc_playroom",
                        canonical_name="Playroom",
                        kind="location",
                    ),
                    EntityDelta(
                        entity_id="loc_basket",
                        canonical_name="Basket",
                        kind="location",
                    ),
                    EntityDelta(
                        entity_id="loc_box",
                        canonical_name="Box",
                        kind="location",
                    ),
                    EntityDelta(
                        entity_id="obj_marble",
                        canonical_name="Marble",
                        kind="item",
                        state={"location_id": "loc_basket", "color": "blue"},
                    ),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_anne",
                        target_id="char_sally",
                        relation_type="facade",
                        state={"attitude": "innocent"},
                    ),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_move",
                        step=1,
                        predicate="object_move",
                        summary="Anne secretly moved the marble from the basket to the box.",
                        participants={"char_anne": "actor", "obj_marble": "object"},
                        witnesses=["char_anne"],
                        location_id="loc_playroom",
                    ),
                ],
            ),
        )

        # Step 2: Marble is actually in Box; Sally has a false belief it's in Basket,
        # Anne has a 2nd-order belief about Sally's belief, Bob is deceived about ep_move,
        # and Anne has an aligned partial belief about Marble (which should NOT clutter output).
        tl.commit_step(
            2,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="obj_marble",
                        state={"location_id": "loc_box"},
                    ),
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_sally"],
                        target_type="entity",
                        target_key="obj_marble",
                        status="active",
                        source="memory",
                        believed_payload={"location_id": "loc_basket"},
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_anne"],
                        target_type="entity",
                        target_key="obj_marble",
                        status="active",
                        source="perception",
                        believed_payload={"location_id": "loc_box"},
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_anne", "char_sally"],
                        target_type="entity",
                        target_key="obj_marble",
                        status="active",
                        source="inference",
                        believed_payload={"location_id": "loc_basket"},
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_bob"],
                        target_type="episode",
                        target_key="ep_move",
                        status="active",
                        source="testimony",
                        believed_payload={"summary": "Anne left the marble untouched in the basket."},
                        is_deceptive=True,
                    ),
                ],
            ),
        )

        # 1. Omniscient retrieval populates epistemic_beliefs and resolves canonical names everywhere
        ctx = tl.retrieve_context(
            3,
            RetrievalQuery(
                text="Sally, Anne, and Bob looked for the marble in the playroom.",
                top_k_episodes=10,
            ),
        )
        assert len(ctx.view.epistemic_beliefs) == 3  # type: ignore[union-attr]
        assert ctx.to_summary().counts["epistemic_beliefs"] == 3

        rendered = preset.render(ctx)

        # Edges use canonical names instead of raw slugs
        assert "- Anne → Sally [facade]: attitude=innocent" in rendered
        assert "char_anne → char_sally" not in rendered

        # Episode location & awareness tags use canonical names instead of raw slugs
        assert "@ Playroom" in rendered
        assert "@ loc_playroom" not in rendered
        assert "witnessed by: Anne" in rendered
        assert "deceived: Bob" in rendered
        assert "ignorant: Sally" in rendered
        assert "witnessed by: char_anne" not in rendered
        assert "deceived: char_bob" not in rendered
        assert "ignorant: char_sally" not in rendered

        # Character Beliefs & Misconceptions renders false entity belief, deceived episode belief,
        # and 2nd-order belief with canonical names — and skips Anne's aligned partial belief.
        assert "#### Character Beliefs & Misconceptions:" in rendered
        assert (
            "- Sally believes Marble: location_id=Basket (actual: location_id=Box) [false]"
            in rendered
        )
        assert (
            '- Bob believes [Step 1]: "Anne left the marble untouched in the basket." [deceived]'
            in rendered
        )
        assert "- Anne believes Sally believes Marble: location_id=Basket" in rendered
        assert "- Anne believes Marble:" not in rendered

        # 2. Anti-metagaming guard: POV retrieval never populates or renders omniscient beliefs
        pov_ctx = tl.retrieve_context(
            3,
            RetrievalQuery(
                text="Sally looked for the marble.",
                pov=POVSpec.single("char_sally"),
                top_k_episodes=10,
            ),
        )
        assert isinstance(pov_ctx.view, POVView)
        assert not hasattr(pov_ctx.view, "epistemic_beliefs")
        assert not hasattr(pov_ctx.view, "epistemic_beliefs")
        pov_rendered = preset.render(pov_ctx)
        assert "#### Character Beliefs & Misconceptions:" not in pov_rendered
        assert "actual: location_id=Box" not in pov_rendered
