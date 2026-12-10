"""Layer 3 opt-in causal vocabulary registry (``canonarc.workflows``) tests.

Covers the default-off invariant, causal isolation, prefix-cache stability,
fixed-mode JSON-schema enums, deterministic token canonicalization (including
epistemic edge target synchronization), and an end-to-end ``StepRunner`` run.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from canonarc import (
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeInput,
    EpisodeRecord,
    StepDelta,
    Timeline,
    TimelineSnapshot,
    World,
    WorldPolicy,
)
from canonarc.engine import RetrievalQuery
from canonarc.extractors import CallableExtractor
from canonarc.keys import edge_subject_key
from canonarc.models import EdgeDelta, EntityDelta, EpistemicUpdate
from canonarc.policy import GraphPolicy
from canonarc.presets.conversational import ConversationalAdapter
from canonarc.presets.translation import TranslationAdapter
from canonarc.workflows import (
    ExtractionConfig,
    StepRunner,
    VocabularyConfig,
    build_extraction_schema,
    canonicalize_vocabulary_token,
    extract_vocabulary_from_snapshot,
    format_vocabulary_block,
)
from canonarc.workflows.extraction import (
    build_extraction_messages_for_timeline,
    normalize_delta_for_timeline,
)

_SCHEMA_MARKER = "### Target StepDelta JSON Schema:\n\n"
_STATE_KEYS_MARKER = "\n\n### Canonical State Keys by Entity Kind:"


def _fixed_vocabulary() -> VocabularyConfig:
    return VocabularyConfig(
        mode="fixed",
        seed_entity_kinds=("project", "character"),
        seed_relation_types=("contractor", "depends_on"),
        seed_episode_predicates=("decision",),
        seed_state_keys=(("project", ("budget", "deadline")),),
    )


def _schema_from_system_prompt(system_prompt: str) -> dict[str, Any]:
    section = system_prompt.split(_SCHEMA_MARKER, 1)[1]
    schema_section = section.split(_STATE_KEYS_MARKER, 1)[0]
    parsed: dict[str, Any] = json.loads(schema_section)
    return parsed


def _vocabulary_block(user_prompt: str) -> str:
    """Returns only the rendered Active Vocabulary section (excludes scene text)."""
    marker = "### Active Vocabulary"
    if marker not in user_prompt:
        return ""
    return user_prompt.split(marker, 1)[1].split("\n\n### ", 1)[0]


def _seed_cast(tl: Timeline) -> None:
    tl.entities.seed(
        [
            EntityRecord(
                entity_id="proj_alpha",
                kind="project",
                canonical_name="Kitchen Remodel",
            ),
            EntityRecord(entity_id="char_bob", kind="character", canonical_name="Bob"),
        ],
        step=0,
    )


# ---------------------------------------------------------------------------
# 1. Default off invariance
# ---------------------------------------------------------------------------


def test_default_off_is_byte_for_byte_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot_kwargs: list[dict[str, Any]] = []
    original_snapshot = Timeline.snapshot

    def _capturing_snapshot(
        self: Timeline,
        at_step: int | None = None,
        *,
        include_edges: bool = True,
        include_episodes: bool = False,
    ) -> TimelineSnapshot:
        snapshot_kwargs.append(
            {
                "at_step": at_step,
                "include_edges": include_edges,
                "include_episodes": include_episodes,
            }
        )
        return original_snapshot(
            self,
            at_step,
            include_edges=include_edges,
            include_episodes=include_episodes,
        )

    monkeypatch.setattr(Timeline, "snapshot", _capturing_snapshot)

    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        scene = "Bob stared at the unfinished counters."
        ctx = tl.retrieve_context(step=1, query=RetrievalQuery(text=scene))

        sys_default, user_default = build_extraction_messages_for_timeline(
            tl, ctx, scene
        )
        sys_off, user_off = build_extraction_messages_for_timeline(
            tl,
            ctx,
            scene,
            extraction=ExtractionConfig(vocabulary=VocabularyConfig(mode="off")),
        )

    assert sys_default == sys_off
    assert user_default == user_off
    assert "### Active Vocabulary" not in user_default
    assert "### Canonical State Keys" not in sys_default
    assert snapshot_kwargs, "extraction messages must load a snapshot"
    assert all(call["include_edges"] is False for call in snapshot_kwargs)
    assert all(call["include_episodes"] is False for call in snapshot_kwargs)

    schema_default = build_extraction_schema()
    schema_off = build_extraction_schema(
        None, ExtractionConfig(vocabulary=VocabularyConfig(mode="off"))
    )
    assert schema_default == schema_off

    kind_schema = schema_default["$defs"]["EntityDelta"]["properties"]["kind"]
    assert "enum" not in kind_schema
    assert all("enum" not in branch for branch in kind_schema["anyOf"])

    # Seeds are inert while the mode remains "off" (strict opt-in).
    off_with_seeds = build_extraction_schema(
        None,
        ExtractionConfig(
            vocabulary=VocabularyConfig(
                mode="off", seed_entity_kinds=("project",)
            )
        ),
    )
    seeded_kind_schema = off_with_seeds["$defs"]["EntityDelta"]["properties"]["kind"]
    assert all("enum" not in branch for branch in seeded_kind_schema["anyOf"])


# ---------------------------------------------------------------------------
# 2. Causal isolation + registry harvesting
# ---------------------------------------------------------------------------


def test_reuse_or_mint_is_strictly_causal() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)

        # Step 1: active domain vocabulary.
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(entity_id="proj_alpha", state={"budget": "500"})
                ],
                edges=[
                    EdgeDelta(
                        source_id="proj_alpha",
                        target_id="char_bob",
                        relation_type="contractor",
                    )
                ],
            ),
        )
        # Step 3: future vocabulary that must never leak into a step-2 prompt.
        tl.commit_step(
            3,
            delta=StepDelta(
                entities=[
                    EntityDelta(entity_id="proj_alpha", state={"deadline": "May"})
                ],
                edges=[
                    EdgeDelta(
                        source_id="proj_alpha",
                        target_id="char_bob",
                        relation_type="blocked_by",
                    )
                ],
            ),
        )

        scene = "The foreman inspected the site."
        ctx = tl.retrieve_context(step=2, query=RetrievalQuery(text=scene))
        _, user_prompt = build_extraction_messages_for_timeline(
            tl,
            ctx,
            scene,
            extraction=ExtractionConfig(
                vocabulary=VocabularyConfig(mode="reuse_or_mint")
            ),
        )

    assert "### Active Vocabulary" in user_prompt
    assert "project" in user_prompt
    assert "budget" in user_prompt
    assert "contractor" in user_prompt
    assert "blocked_by" not in user_prompt
    assert "deadline" not in user_prompt


def test_include_episode_predicates_loads_snapshot_episodes_and_renders_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot_calls: list[dict[str, Any]] = []
    original_snapshot = Timeline.snapshot

    def _capturing_snapshot(
        self: Timeline,
        at_step: int | None = None,
        *,
        include_edges: bool = True,
        include_episodes: bool = False,
    ) -> TimelineSnapshot:
        snapshot_calls.append(
            {"include_edges": include_edges, "include_episodes": include_episodes}
        )
        return original_snapshot(
            self,
            at_step,
            include_edges=include_edges,
            include_episodes=include_episodes,
        )

    monkeypatch.setattr(Timeline, "snapshot", _capturing_snapshot)

    config = VocabularyConfig(mode="reuse_or_mint", include_episode_predicates=True)
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        tl.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_decision",
                        predicate="Decision",
                        summary="They decided on the counters.",
                    )
                ]
            ),
        )
        scene = "Someone restated the decision."
        ctx = tl.retrieve_context(step=2, query=RetrievalQuery(text=scene))
        _, user_prompt = build_extraction_messages_for_timeline(
            tl,
            ctx,
            scene,
            extraction=ExtractionConfig(vocabulary=config),
        )

    assert "- episode_predicates: Decision" in user_prompt
    assert any(call["include_episodes"] for call in snapshot_calls)


def test_normalize_delta_loads_snapshot_episodes_when_enabled() -> None:
    config = VocabularyConfig(mode="reuse_or_mint", include_episode_predicates=True)
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        tl.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_decision",
                        predicate="Decision",
                        summary="They decided on the counters.",
                    )
                ]
            ),
        )
        normalized = normalize_delta_for_timeline(
            tl,
            StepDelta(
                episodes=[
                    EpisodeInput(
                        predicate="Decision",
                        summary="They restated the decision.",
                    )
                ]
            ),
            step=2,
            vocabulary=config,
        )

    # Without snapshot episodes the custom-cased active predicate would mint "decision".
    assert normalized.episodes[0].predicate == "Decision"


def test_step_runner_loads_snapshot_episodes_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot_calls: list[dict[str, Any]] = []
    prompts: list[str] = []
    original_snapshot = Timeline.snapshot

    def _capturing_snapshot(
        self: Timeline,
        at_step: int | None = None,
        *,
        include_edges: bool = True,
        include_episodes: bool = False,
    ) -> TimelineSnapshot:
        snapshot_calls.append(
            {"include_edges": include_edges, "include_episodes": include_episodes}
        )
        return original_snapshot(
            self,
            at_step,
            include_edges=include_edges,
            include_episodes=include_episodes,
        )

    def _messages_fn(
        system_prompt: str, user_prompt: str, schema: dict[str, Any]
    ) -> StepDelta:
        prompts.append(user_prompt)
        return StepDelta(
            episodes=[
                EpisodeInput(
                    predicate="Decision", summary="They decided again."
                )
            ]
        )

    monkeypatch.setattr(Timeline, "snapshot", _capturing_snapshot)

    config = VocabularyConfig(mode="reuse_or_mint", include_episode_predicates=True)
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        tl.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_decision",
                        predicate="Decision",
                        summary="They decided on the counters.",
                    )
                ]
            ),
        )
        runner = StepRunner(
            tl,
            extractor=CallableExtractor(messages_fn=_messages_fn),
            extraction=ExtractionConfig(vocabulary=config),
        )
        runner.run_step(2, "Someone restated the decision.")

    assert "- episode_predicates: Decision" in prompts[0]
    assert sum(1 for call in snapshot_calls if call["include_episodes"]) >= 2


def test_disabled_tier_seeds_do_not_leak_into_snapshot_or_prompt() -> None:
    policy = WorldPolicy(graph=GraphPolicy.with_tiers((1, 3, 4)))
    config = VocabularyConfig(
        mode="reuse_or_mint",
        seed_entity_kinds=("project",),
        seed_relation_types=("contractor",),
        seed_episode_predicates=("decision",),
        include_episode_predicates=True,
    )
    snapshot = TimelineSnapshot(
        timeline_id="t",
        step=2,
        entities=(
            EntityRecord(entity_id="proj_a", kind="project", canonical_name="P"),
        ),
        edges=(
            DirectedEdgeRecord(
                source_id="proj_a", target_id="proj_a", relation_type="contractor"
            ),
        ),
        episodes=(EpisodeRecord(predicate="decision", summary="They decided."),),
        policy=policy,
    )

    vocab = extract_vocabulary_from_snapshot(snapshot, config)
    assert vocab.entity_kinds == ("project",)
    assert vocab.relation_types == ()
    assert vocab.episode_predicates == ()

    block = format_vocabulary_block(vocab, config, graph=policy.graph)
    assert block is not None
    assert "contractor" not in block[1]
    assert "episode_predicates" not in block[1]

    with World(policy=policy) as world:
        tl = world.timeline("main")
        tl.entities.seed(
            [EntityRecord(entity_id="proj_a", kind="project", canonical_name="P")]
        )
        scene = "The project continued."
        ctx = tl.retrieve_context(step=1, query=RetrievalQuery(text=scene))
        _, user_prompt = build_extraction_messages_for_timeline(
            tl,
            ctx,
            scene,
            extraction=ExtractionConfig(vocabulary=config),
        )

    assert "contractor" not in user_prompt
    assert "episode_predicates" not in user_prompt


def test_seed_relation_types_render_when_tier2_active_but_episodes_do_not() -> None:
    policy = WorldPolicy(graph=GraphPolicy.with_tiers((1, 2, 3, 4)))
    config = VocabularyConfig(
        mode="reuse_or_mint",
        seed_entity_kinds=("project",),
        seed_relation_types=("contractor",),
        seed_episode_predicates=("decision",),
        include_episode_predicates=True,
    )
    with World(policy=policy) as world:
        tl = world.timeline("main")
        tl.entities.seed(
            [EntityRecord(entity_id="proj_a", kind="project", canonical_name="P")]
        )
        scene = "The project continued."
        ctx = tl.retrieve_context(step=1, query=RetrievalQuery(text=scene))
        _, user_prompt = build_extraction_messages_for_timeline(
            tl,
            ctx,
            scene,
            extraction=ExtractionConfig(vocabulary=config),
        )

    assert "- relation_types: contractor" in user_prompt
    assert "episode_predicates" not in user_prompt


def test_extract_vocabulary_skips_masked_entities_and_respects_caps() -> None:
    snapshot = TimelineSnapshot(
        timeline_id="t",
        step=2,
        entities=(
            EntityRecord(entity_id="char_a", kind="character", canonical_name="A"),
            EntityRecord(
                entity_id="masked:char_secret",
                kind="secret_kind",
                canonical_name="Secret",
            ),
            EntityRecord(entity_id="loc_a", kind="location", canonical_name="L"),
            EntityRecord(entity_id="fac_a", kind="faction", canonical_name="F"),
            EntityRecord(
                entity_id="proj_a",
                kind="project",
                canonical_name="P",
                state={"budget": "1"},
            ),
        ),
        edges=(
            DirectedEdgeRecord(
                source_id="char_a", target_id="proj_a", relation_type="contractor"
            ),
        ),
        episodes=(EpisodeRecord(predicate="decision", summary="A decided."),),
        policy=WorldPolicy(graph=GraphPolicy.with_tiers((1, 2, 3, 4, 6))),
    )

    config = VocabularyConfig(
        mode="reuse_or_mint",
        seed_entity_kinds=("project",),
        max_entity_kinds=3,
        include_episode_predicates=True,
        max_state_keys_per_kind=1,
    )
    vocab = extract_vocabulary_from_snapshot(snapshot, config)

    assert vocab.entity_kinds == ("project", "character", "faction")
    assert "secret_kind" not in vocab.entity_kinds
    assert vocab.relation_types == ("contractor",)
    assert vocab.episode_predicates == ("decision",)
    assert vocab.state_keys_by_kind == (("project", ("budget",)),)

    fixed = VocabularyConfig(mode="fixed", seed_entity_kinds=("project",))
    fixed_vocab = extract_vocabulary_from_snapshot(snapshot, fixed)
    assert fixed_vocab.entity_kinds == ("project",)
    assert fixed_vocab.relation_types == ()
    assert fixed_vocab.episode_predicates == ()
    assert format_vocabulary_block(fixed_vocab, fixed) is None

    empty_snapshot = TimelineSnapshot(
        timeline_id="empty", step=0, policy=WorldPolicy.full()
    )
    empty_reuse = VocabularyConfig(mode="reuse_or_mint")
    assert (
        format_vocabulary_block(
            extract_vocabulary_from_snapshot(empty_snapshot, empty_reuse),
            empty_reuse,
        )
        is None
    )
    capped_reuse = VocabularyConfig(mode="reuse_or_mint", max_entity_kinds=5)
    capped_block = format_vocabulary_block(
        extract_vocabulary_from_snapshot(empty_snapshot, capped_reuse),
        capped_reuse,
    )
    assert capped_block is not None
    assert "entity_kinds<=5" in capped_block[1]


def test_canonicalize_vocabulary_token_is_deterministic() -> None:
    assert canonicalize_vocabulary_token("Vi", ("Vi",)) == "Vi"
    assert canonicalize_vocabulary_token("assigned-to", ("assigned_to",)) == "assigned_to"
    assert canonicalize_vocabulary_token("Assigned To", ("assigned_to",)) == "assigned_to"
    assert canonicalize_vocabulary_token("Budget", ("budget",)) == "budget"
    assert canonicalize_vocabulary_token("Kitchen Remodel", ()) == "kitchen_remodel"
    assert canonicalize_vocabulary_token("HTTPStatus", ()) == "http_status"


def test_vocabulary_config_validation_and_seed_normalization() -> None:
    with pytest.raises(ValueError):
        VocabularyConfig(mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VocabularyConfig(max_entity_kinds=-1)
    with pytest.raises(ValueError):
        VocabularyConfig(seed_entity_kinds=(" ",))

    config = VocabularyConfig(
        seed_state_keys={"project": ("budget", "budget")}  # type: ignore[arg-type]
    )
    assert config.seed_state_keys == (("project", ("budget",)),)
    assert config.enabled is False


# ---------------------------------------------------------------------------
# 3. Prefix-cache invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config",
    [
        VocabularyConfig(mode="reuse_or_mint"),
        _fixed_vocabulary(),
    ],
    ids=["reuse_or_mint", "fixed"],
)
def test_system_prompt_stays_byte_identical_as_vocabulary_grows(
    config: VocabularyConfig,
) -> None:
    systems: list[str] = []
    users: list[str] = []
    deltas = [
        StepDelta(
            entities=[
                EntityDelta(
                    entity_id="proj_alpha", kind="Project", state={"Budget": "500"}
                )
            ],
            edges=[
                EdgeDelta(
                    source_id="proj_alpha",
                    target_id="char_bob",
                    relation_type="Assigned-To",
                )
            ],
        ),
        StepDelta(
            entities=[EntityDelta(entity_id="proj_alpha", state={"Deadline": "May"})],
            episodes=[EpisodeInput(predicate="Decision", summary="Chose the counters.")],
        ),
        StepDelta(
            entities=[EntityDelta(entity_id="proj_alpha", state={"Status": "green"})]
        ),
    ]

    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        for step, delta in enumerate(deltas, start=1):
            scene = f"Scene {step} unfolded at the site."
            ctx = tl.retrieve_context(step, query=RetrievalQuery(text=scene))
            system_prompt, user_prompt = build_extraction_messages_for_timeline(
                tl,
                ctx,
                scene,
                extraction=ExtractionConfig(vocabulary=config),
            )
            systems.append(system_prompt)
            users.append(user_prompt)
            if step < len(deltas):
                normalized = normalize_delta_for_timeline(
                    tl, delta, step=step, vocabulary=config
                )
                tl.commit_step(step, delta=normalized)

    assert len(set(systems)) == 1
    if config.mode == "reuse_or_mint":
        # The step-0 seeded cast is already visible, but step-1-only vocabulary is not.
        assert "### Active Vocabulary" in users[0]
        assert "budget" not in _vocabulary_block(users[0])
        assert "assigned_to" not in _vocabulary_block(users[0])
        assert "### Active Vocabulary" in users[1]
        assert "budget" in _vocabulary_block(users[1])
        assert "assigned_to" in _vocabulary_block(users[1])
        assert "deadline" not in _vocabulary_block(users[1])
        # Deadline was minted at step 2 and only becomes visible in the step-3 prompt.
        assert "deadline" in _vocabulary_block(users[2])
    else:
        assert "### Canonical State Keys by Entity Kind:" in systems[0]
        assert "### Active Vocabulary" not in "\n".join(users)


# ---------------------------------------------------------------------------
# 4. Fixed preset JSON-schema enums
# ---------------------------------------------------------------------------


def test_fixed_mode_json_schema_enums_preserve_nullable_kind() -> None:
    extraction = ExtractionConfig(vocabulary=_fixed_vocabulary())
    schema = build_extraction_schema(GraphPolicy.full(), extraction)

    kind_schema = schema["$defs"]["EntityDelta"]["properties"]["kind"]
    branches = {branch.get("type"): branch for branch in kind_schema["anyOf"]}
    assert branches["string"]["enum"] == ["project", "character"]
    assert branches["null"] == {"type": "null"}

    # The nullable kind remains valid for partial state updates.
    parsed = StepDelta.model_validate(
        {"entities": [{"entity_id": "proj_alpha", "kind": None}]}
    )
    assert parsed.entities[0].kind is None

    assert schema["$defs"]["EdgeDelta"]["properties"]["relation_type"]["enum"] == [
        "contractor",
        "depends_on",
    ]
    assert schema["$defs"]["EpisodeInput"]["properties"]["predicate"]["enum"] == [
        "decision"
    ]


@pytest.mark.parametrize(
    "adapter",
    [ConversationalAdapter(), TranslationAdapter()],
    ids=["conversational", "translation"],
)
def test_fixed_mode_enums_apply_through_builtin_adapters(adapter: Any) -> None:
    extraction = ExtractionConfig(vocabulary=_fixed_vocabulary())
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        scene = "Bob reviewed the plans."
        ctx1 = tl.retrieve_context(step=1, query=RetrievalQuery(text=scene))
        sys1, _ = build_extraction_messages_for_timeline(
            tl, ctx1, scene, adapter=adapter, extraction=extraction
        )
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="proj_alpha", state={"budget": "1"})]
            ),
        )
        ctx2 = tl.retrieve_context(step=2, query=RetrievalQuery(text=scene))
        sys2, _ = build_extraction_messages_for_timeline(
            tl, ctx2, scene, adapter=adapter, extraction=extraction
        )

    assert sys1 == sys2
    assert "### Canonical State Keys by Entity Kind:" in sys1
    assert "- project: budget, deadline" in sys1

    schema = _schema_from_system_prompt(sys1)
    kind_schema = schema["$defs"]["EntityDelta"]["properties"]["kind"]
    kind_branches = {branch.get("type"): branch for branch in kind_schema["anyOf"]}
    assert kind_branches["string"]["enum"] == ["project", "character"]
    assert schema["$defs"]["EdgeDelta"]["properties"]["relation_type"]["enum"] == [
        "contractor",
        "depends_on",
    ]


def test_fixed_seed_relation_types_do_not_resurrect_disabled_tier2() -> None:
    graph = GraphPolicy.with_tiers((1, 3, 4))
    schema = build_extraction_schema(
        graph, ExtractionConfig(vocabulary=_fixed_vocabulary())
    )

    assert "edges" not in schema["properties"]
    assert "EdgeDelta" not in schema["$defs"]
    assert "EpisodeInput" not in schema["$defs"]
    kind_schema = schema["$defs"]["EntityDelta"]["properties"]["kind"]
    kind_branches = {branch.get("type"): branch for branch in kind_schema["anyOf"]}
    assert kind_branches["string"]["enum"] == ["project", "character"]


# ---------------------------------------------------------------------------
# 5. Token canonicalization & epistemic edge target sync
# ---------------------------------------------------------------------------


def test_normalize_delta_canonicalizes_tokens_and_syncs_edge_target_key() -> None:
    vocabulary = VocabularyConfig(
        mode="reuse_or_mint",
        seed_entity_kinds=("project", "character"),
        seed_relation_types=("assigned_to",),
        seed_state_keys=(("project", ("budget",)),),
        include_episode_predicates=True,
        seed_episode_predicates=("decision",),
    )
    raw = StepDelta(
        entities=[
            EntityDelta(
                entity_id="proj_alpha",
                kind="Project",
                state={"budget": "500", "Budget": "600"},
            )
        ],
        edges=[
            EdgeDelta(
                source_id="proj_alpha",
                target_id="char_bob",
                relation_type="Assigned-To",
            )
        ],
        episodes=[EpisodeInput(predicate="Decision", summary="Bob was assigned.")],
        epistemic_updates=[
            EpistemicUpdate(
                scope="public",
                target_type="edge",
                target_key=edge_subject_key(
                    "proj_alpha", "char_bob", "Assigned-To"
                ),
            )
        ],
    )

    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        normalized = normalize_delta_for_timeline(
            tl, raw, step=1, vocabulary=vocabulary
        )
        unnormalized = normalize_delta_for_timeline(tl, raw, step=1)

    assert normalized.entities[0].kind == "project"
    assert normalized.entities[0].state == {"budget": "600"}
    assert normalized.edges[0].relation_type == "assigned_to"
    assert normalized.episodes[0].predicate == "decision"
    assert normalized.epistemic_updates[0].target_key == edge_subject_key(
        "proj_alpha", "char_bob", "assigned_to"
    )

    # mode="off" / no vocabulary is a strict no-op.
    assert unnormalized.entities[0].kind == "Project"
    assert unnormalized.entities[0].state == {"budget": "500", "Budget": "600"}
    assert unnormalized.edges[0].relation_type == "Assigned-To"
    assert unnormalized.episodes[0].predicate == "Decision"
    assert unnormalized.epistemic_updates[0].target_key == edge_subject_key(
        "proj_alpha", "char_bob", "Assigned-To"
    )

    disabled = VocabularyConfig(
        mode="reuse_or_mint",
        seed_relation_types=("assigned_to",),
        normalize_tokens=False,
    )
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        tokens_disabled = normalize_delta_for_timeline(
            tl, raw, step=1, vocabulary=disabled
        )
    assert tokens_disabled.edges[0].relation_type == "Assigned-To"


def test_normalize_delta_preserves_engine_relation_layer_names() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        normalized = normalize_delta_for_timeline(
            tl,
            StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="proj_alpha",
                        target_id="char_bob",
                        relation_type="Stance",
                    ),
                    EdgeDelta(
                        source_id="proj_alpha",
                        target_id="char_bob",
                        relation_type="Facade",
                    ),
                ]
            ),
            step=1,
            vocabulary=VocabularyConfig(mode="reuse_or_mint"),
        )

    assert [edge.relation_type for edge in normalized.edges] == ["stance", "facade"]


# ---------------------------------------------------------------------------
# 6. StepRunner end-to-end
# ---------------------------------------------------------------------------


def test_step_runner_causal_prompt_growth_and_normalized_commits() -> None:
    prompts: list[tuple[str, str]] = []
    raw_deltas = [
        StepDelta(
            entities=[
                EntityDelta(
                    entity_id="proj_alpha", kind="Project", state={"Budget": "500"}
                )
            ],
            edges=[
                EdgeDelta(
                    source_id="proj_alpha",
                    target_id="char_bob",
                    relation_type="Assigned-To",
                )
            ],
        ),
        StepDelta(
            entities=[EntityDelta(entity_id="proj_alpha", state={"budget": "700"})]
        ),
        StepDelta(
            entities=[EntityDelta(entity_id="proj_alpha", state={"Deadline": "May"})]
        ),
    ]

    def _messages_fn(
        system_prompt: str, user_prompt: str, schema: dict[str, Any]
    ) -> StepDelta:
        prompts.append((system_prompt, user_prompt))
        return raw_deltas[len(prompts) - 1]

    extraction = ExtractionConfig(vocabulary=VocabularyConfig(mode="reuse_or_mint"))
    with World(":memory:") as world:
        tl = world.timeline("main")
        _seed_cast(tl)
        runner = StepRunner(
            tl,
            extractor=CallableExtractor(messages_fn=_messages_fn),
            extraction=extraction,
        )
        for step, scene in enumerate(
            [
                "The builder met Bob at the site.",
                "Bob raised the budget after lunch.",
                "A new deadline was agreed in the evening.",
            ],
            start=1,
        ):
            runner.run_step(step, scene)

        snapshot = tl.snapshot(3)

    assert len(prompts) == 3
    systems = [system for system, _ in prompts]
    assert len(set(systems)) == 1

    assert "### Active Vocabulary" in prompts[0][1]
    assert "budget" not in _vocabulary_block(prompts[0][1])
    assert "assigned_to" not in _vocabulary_block(prompts[0][1])
    assert "### Active Vocabulary" in prompts[1][1]
    assert "assigned_to" in _vocabulary_block(prompts[1][1])
    assert "budget" in _vocabulary_block(prompts[1][1])
    assert "deadline" not in _vocabulary_block(prompts[2][1])

    project = next(
        entity for entity in snapshot.entities if entity.entity_id == "proj_alpha"
    )
    assert project.kind == "project"
    assert project.state["budget"] == "700"
    assert project.state["deadline"] == "May"
    assert any(
        edge.relation_type == "assigned_to"
        and edge.source_id == "proj_alpha"
        and edge.target_id == "char_bob"
        for edge in snapshot.edges
    )
