from __future__ import annotations

from canonarc import AliasRecord, EntityRecord, POVSpec, StepDelta, Timeline, World
from canonarc.engine import RetrievalQuery
from canonarc.extractors import CallableExtractor
from canonarc.models import EdgeDelta, EntityDelta
from compat import apply_delta, extract_and_commit


def _seed_council_cast(tl: Timeline) -> None:
    tl.entities.register(
        EntityRecord(entity_id="char_elena", canonical_name="Elena", state={"mood": "calm"}),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_julian", canonical_name="Julian", state={"mood": "nervous"}),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_marcus", canonical_name="Marcus", state={"mood": "watchful"}),
        step=0,
    )
    tl.commit_step(
        step=0,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="char_elena",
                    target_id="char_julian",
                    relation_type="stance",
                    state={"register": "Vi", "tone": "suspicious", "trust": -0.3},
                )
            ]
        ),
    )


def test_retrieve_context_prev_text_fallback_resolves_pronouns_and_edges() -> None:
    """prev_text resolves active characters & edges when target chunk has < 2 character mentions."""
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_council_cast(tl)

        # Without prev_text: pronoun-only chunk resolves nothing
        ctx_no_halo = tl.retrieve_context(
            step=5,
            query=RetrievalQuery(
                text="Still furious, she slammed her palm against the oak table and demanded that he empty his pockets.",
                fallback_on_empty_mentions="none",
            ),
        )
        assert ctx_no_halo.resolved_mentions == []
        assert ctx_no_halo.entities == []
        assert ctx_no_halo.active_edges == []

        # With prev_text: fallback resolves Elena & Julian and keeps their active edge
        ctx_with_halo = tl.retrieve_context(
            step=5,
            query=RetrievalQuery(
                text="Still furious, she slammed her palm against the oak table and demanded that he empty his pockets.",
                prev_text="Elena confronted Julian over the missing treasury ledger.",
                fallback_on_empty_mentions="none",
            ),
        )
        ent_ids = {e.entity_id for e in ctx_with_halo.entities}
        assert ent_ids == {"char_elena", "char_julian"}
        assert len(ctx_with_halo.active_edges) == 1
        assert ctx_with_halo.active_edges[0].source_id == "char_elena"
        assert ctx_with_halo.active_edges[0].target_id == "char_julian"

        # When target chunk ALREADY has >= 2 characters, prev_text does not pull in extra characters
        ctx_two_present = tl.retrieve_context(
            step=5,
            query=RetrievalQuery(
                text="Elena faced Julian across the oak table.",
                prev_text="Marcus paced near the terrace doors.",
                fallback_on_empty_mentions="none",
            ),
        )
        assert {e.entity_id for e in ctx_two_present.entities} == {"char_elena", "char_julian"}


def test_retrieve_context_prev_text_respects_epistemic_disguise() -> None:
    """Fallback mentions from prev_text still obey POV disguise masking."""
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_council_cast(tl)
        tl.entities.register(
            EntityRecord(entity_id="char_lyra", canonical_name="Lyra", state={"mood": "watchful"}),
            aliases=[
                AliasRecord(
                    alias="the hooded courier",
                    entity_id="char_lyra",
                    kind="disguise",
                    persona_name="Courier",
                )
            ],
            step=0,
        )

        ctx_marcus = tl.retrieve_context(
            step=2,
            query=RetrievalQuery(
                text="She lowered her voice and waited for an answer.",
                prev_text="The hooded courier bowed low before Marcus.",
                pov=POVSpec.single("char_marcus"),
            ),
        )
        seen_ids = {e.entity_id for e in ctx_marcus.entities}
        assert "masked:char_lyra" in seen_ids
        assert "char_lyra" not in seen_ids


def test_extract_dialogue_candidates_split_attribution_and_no_halo_leak() -> None:
    """prev_text / next_text attribute boundary-split quotes without extracting quotes from the halo."""
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_council_cast(tl)

        # 1. Trailing quote in chunk k, speaker tag at start of chunk k+1 (next_text)
        chunk_k = '"Drop the obsidian signet right there on the oak table before I call the royal guard!"'
        chunk_k_plus_1 = (
            'Marcus barked from the doorway, drawing his sword. '
            'Julian replied, "Please, General, this is all a terrible misunderstanding among cousins!"'
        )
        cands_no_next = tl.voice.extract_candidates(chunk_k, step=1)
        assert len(cands_no_next) == 1
        assert cands_no_next[0].speaker_id is None

        cands_with_next = tl.voice.extract_candidates(
            chunk_k,
            step=1,
            next_text=chunk_k_plus_1,
        )
        # Must extract ONLY the quote inside chunk_k (NOT Julian's quote inside next_text!)
        assert len(cands_with_next) == 1
        assert cands_with_next[0].text.startswith("Drop the obsidian signet")
        assert cands_with_next[0].speaker_id == "char_marcus"
        assert cands_with_next[0].speaker_surface == "marcus"

        # 2. Leading quote in chunk k, speaker tag at end of chunk k-1 (prev_text)
        prev_chunk = (
            'Marcus whispered, "Keep your voice down near the stairs." '
            "Elena leaned across the table toward Julian."
        )
        curr_chunk = '"You will hand over the forged treasury ledger before the bells ring at midnight."'
        cands_with_prev = tl.voice.extract_candidates(
            curr_chunk,
            step=2,
            prev_text=prev_chunk,
        )
        # Must extract ONLY the quote inside curr_chunk (NOT Marcus's quote inside prev_text!)
        assert len(cands_with_prev) == 1
        assert cands_with_prev[0].text.startswith("You will hand over")
        assert cands_with_prev[0].speaker_id == "char_elena"
        assert cands_with_prev[0].addressee_id == "char_julian"


def test_build_extraction_prompt_and_step_transaction_fence_read_only_halo() -> None:
    """build_extraction_prompt and StepTransaction fence prev_text/next_text as read-only."""
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_council_cast(tl)

        captured_prompts: list[str] = []

        def _fake_llm(prompt: str, schema: dict) -> StepDelta:
            captured_prompts.append(prompt)
            return StepDelta(
                entities=[EntityDelta(entity_id="char_elena", state={"mood": "furious"})]
            )

        extractor = CallableExtractor(_fake_llm)
        prev_text = "Elena confronted Julian over the missing ledger."
        scene_text = '"Drop the obsidian signet right now!"'
        next_text = "Marcus barked from the doorway, drawing his sword."

        with tl.step(
            step=1,
            query=RetrievalQuery(text=scene_text, prev_text=prev_text),
        ) as tx:
            assert {e.entity_id for e in tx.context.entities} == {"char_elena", "char_julian"}
            extract_and_commit(
                tl, tx, scene_text, extractor=extractor, next_text=next_text
            )

        assert len(captured_prompts) == 1
        prompt = captured_prompts[0]
        assert "### Preceding Context (Already Committed — Use ONLY to resolve pronouns like he/she/they; DO NOT re-extract events):" in prompt
        assert prev_text in prompt
        assert "### Target Scene Chunk (EXTRACT ONLY state changes and episodes occurring in THIS text):" in prompt
        assert scene_text in prompt
        assert "### Following Context (Read-Only Lookahead — Use ONLY to identify speakers/addressees of trailing dialogue; DO NOT extract future events):" in prompt
        assert next_text in prompt


def test_store_apply_delta_idempotent_state_guard_preserves_trajectory() -> None:
    """store.apply_delta skips no-op entity/edge revisions while still applying alias updates."""
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_council_cast(tl)

        # Step 4: Elena calm -> furious; stance Vi/suspicious -> ti/furious
        apply_delta(tl, 
            step=4,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_elena", state={"mood": "furious"})],
                edges=[
                    EdgeDelta(
                        source_id="char_elena",
                        target_id="char_julian",
                        relation_type="stance",
                        state={"register": "ti", "tone": "furious", "trust": -0.95},
                    )
                ],
            ),
        )

        # Step 5: Re-emitting identical mood="furious" (plus adding an alias) & identical edge state
        apply_delta(tl, 
            step=5,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_elena",
                        state={"mood": "furious"},
                        add_aliases=["the angry chancellor"],
                    )
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_elena",
                        target_id="char_julian",
                        relation_type="stance",
                        state={"register": "ti", "tone": "furious", "trust": -0.95},
                    )
                ],
            ),
        )

        elena = world.store.graph.get_entity("main", "char_elena", cutoff_step=5)
        assert elena is not None
        assert elena.state == {"mood": "furious"}
        assert elena.prior_state == {"mood": "calm"}
        assert elena.prior_step == 0
        assert elena.revision_count == 2  # step 0 and step 4 only

        aliases = world.store.graph.get_all_aliases("main", 5)
        assert any(a.alias == "the angry chancellor" and a.entity_id == "char_elena" for a in aliases)

        edge = world.store.graph.get_edge(
            "main", "char_elena", "char_julian", relation_type="stance", cutoff_step=5
        )
        assert edge is not None
        assert edge.state == {"register": "ti", "tone": "furious", "trust": -0.95}
        assert edge.prior_state == {"register": "Vi", "tone": "suspicious", "trust": -0.3}
        assert edge.prior_step == 0
        assert edge.revision_count == 2  # step 0 and step 4 only
