from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from canonarc import (
    CommitResult,
    EntityRecord,
    EpisodeInput,
    EpisodeRecord,
    StepContext,
    StepDelta,
    VoiceExemplar,
    World,
    WorldPlugins,
    WorldPolicy,
)
from canonarc.epistemics import CoLocationObservabilityPolicy
from canonarc.models import (
    EpisodeGap,
    OmniscientView,
    POVView,
    ProjectedEntity,
)
from canonarc.observability import ExplicitWitnessPolicy
from canonarc.policy import GraphPolicy
from canonarc.presets import InteractiveFictionAdapter
from canonarc.workflows import traces as workflow_traces
from canonarc.workflows.extraction import (
    build_extraction_schema,
)


def test_world_config_is_explicit_and_immutable() -> None:
    explicit_config = WorldPolicy(graph=GraphPolicy.with_tiers({1, 4}))
    adapter = InteractiveFictionAdapter()
    assert not hasattr(adapter, "config")

    explicit_world = World(":memory:", policy=explicit_config)
    assert explicit_world.policy is explicit_config

    override = WorldPolicy(graph=GraphPolicy.full())
    override_world = World(":memory:", policy=override)
    assert override_world.policy is override

    default_world = World(":memory:")
    assert default_world.policy == WorldPolicy()

    with pytest.raises(FrozenInstanceError):
        explicit_config.epistemic_default = "closed"  # type: ignore[misc]


def test_step_context_discriminated_view_round_trips() -> None:
    pov_ctx = StepContext(
        timeline_id="main",
        step=4,
        view=POVView(
            pov_chain=["alice", "bob"],
            pov_mode="all",
            common_knowledge_episode_ids=["ep_shared"],
            episode_gaps=[EpisodeGap(start_step=2, end_step=3, count=2)],
        ),
    )
    assert pov_ctx.is_pov
    dumped = pov_ctx.model_dump()
    assert dumped["view"]["mode"] == "pov"
    restored = StepContext.model_validate(dumped)
    assert isinstance(restored.view, POVView)
    assert restored.view.pov_chain == ["alice", "bob"]
    assert restored.view.episode_gaps[0].count == 2

    omni_ctx = StepContext(timeline_id="main", step=4, view=OmniscientView())
    assert not omni_ctx.is_pov
    assert omni_ctx.model_dump()["view"]["mode"] == "omniscient"
    restored_omni = StepContext.model_validate_json(omni_ctx.model_dump_json())
    assert isinstance(restored_omni.view, OmniscientView)

    # Unknown/unconditional top-level view fields stay out of the schema entirely.
    assert "episode_gaps" not in StepContext.model_json_schema()["properties"]
    assert "epistemic_beliefs" not in StepContext.model_json_schema()["properties"]


def test_step_context_coerces_entities_to_projected_entities() -> None:
    ctx = StepContext(
        timeline_id="main",
        step=1,
        entities=[EntityRecord(entity_id="char_a", canonical_name="Alice")],  # type: ignore[list-item]
        related_entities=[EntityRecord(entity_id="char_b", canonical_name="Bob")],  # type: ignore[list-item]
    )

    assert all(
        isinstance(e, ProjectedEntity) for e in (*ctx.entities, *ctx.related_entities)
    )
    assert ctx.entities[0].is_masked is False

    restored = StepContext.model_validate(ctx.model_dump())
    assert isinstance(restored.entities[0], ProjectedEntity)
    assert isinstance(restored.related_entities[0], ProjectedEntity)


def test_episode_input_extraction_schema_has_zero_retrieval_only_fields() -> None:
    schema = build_extraction_schema()
    defs = schema["$defs"]
    assert "EpisodeRecord" not in defs
    episode_props = defs["EpisodeInput"]["properties"]
    for forbidden in ("timeline_id", "step", "seq", "consolidated_from", "match_score"):
        assert forbidden not in episode_props

    items = schema["properties"]["episodes"]["items"]
    assert items["$ref"].endswith("/EpisodeInput")

    # EpisodeRecord still carries the engine-managed fields for stored/retrieved rows.
    record_props = EpisodeRecord.model_json_schema()["properties"]
    for expected in ("timeline_id", "step", "seq", "consolidated_from", "match_score"):
        assert expected in record_props


def test_observability_requires_active_state_controls_state_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ExplicitWitnessPolicy().requires_active_state is False
    assert CoLocationObservabilityPolicy().requires_active_state is True

    class DerivedExplicitWitnessPolicy(ExplicitWitnessPolicy):
        requires_active_state = True

    assert DerivedExplicitWitnessPolicy().requires_active_state is True

    def _install_spy(world: World) -> list[tuple[Any, ...]]:
        calls: list[tuple[Any, ...]] = []
        original = world.store.graph.get_active_state

        def _spy(*args: Any, **kwargs: Any) -> Any:
            calls.append((args, kwargs))
            return original(*args, **kwargs)

        monkeypatch.setattr(world.store.graph, "get_active_state", _spy)
        return calls

    explicit_world = World(":memory:", plugins=WorldPlugins(observability=ExplicitWitnessPolicy()))
    explicit_calls = _install_spy(explicit_world)
    explicit_tl = explicit_world.timeline("main")
    explicit_tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[EpisodeInput(episode_id="ep_1", summary="Alice arrived.")],
        ),
    )
    explicit_tl.episodes.index(
        2,
        [EpisodeRecord(episode_id="ep_2", summary="Bob replied.", step=2)],
    )
    assert explicit_calls == []

    colocated_world = World(":memory:", plugins=WorldPlugins(observability=CoLocationObservabilityPolicy()))
    colocated_calls = _install_spy(colocated_world)
    colocated_tl = colocated_world.timeline("main")
    colocated_tl.entities.register(
        EntityRecord(
            entity_id="alice",
            canonical_name="Alice",
            kind="character",
            state={"location_id": "room"},
        ),
        step=0,
    )
    colocated_tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_3",
                    summary="Alice spoke.",
                    participants={"alice": "speaker"},
                )
            ],
        ),
    )
    assert colocated_calls
    colocated_calls.clear()
    colocated_tl.episodes.index(
        2,
        [EpisodeRecord(episode_id="ep_4", summary="Alice spoke again.", step=2)],
    )
    assert colocated_calls


def test_commit_result_returns_episodes_and_checkpoint_without_contextvar() -> None:
    assert not hasattr(workflow_traces, "_ACTIVE_COMMIT_EPISODES")

    world = World(":memory:")
    tl = world.timeline("main")
    result = tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_committed",
                    summary="Arthur drew the sword.",
                    participants={"char_arthur": "actor"},
                )
            ]
        ),
        exemplars=[
            VoiceExemplar(
                exemplar_id="vx_1",
                step=1,
                speaker_id="char_arthur",
                text="I will not yield.",
                quality_score=9.0,
            )
        ],
        bypass_gate=True,
    )

    assert isinstance(result, CommitResult)
    assert result.timeline_id == "main"
    assert result.step == 1
    assert [ep.episode_id for ep in result.episodes] == ["ep_committed"]
    assert [ex.exemplar_id for ex in result.exemplars] == ["vx_1"]
    assert result.checkpoint.step == 1  # type: ignore[union-attr]
    assert result.checkpoint.timeline_id == "main"  # type: ignore[union-attr]

    with tl.step(2) as tx:
        tx.stage_delta(
            StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_transaction",
                        summary="Merlin answered.",
                        participants={"char_merlin": "actor"},
                    )
                ]
            )
        )
    assert tx.status == "committed"
    assert tx.result is not None
    assert [ep.episode_id for ep in tx.result.episodes] == ["ep_transaction"]
    assert tx.result.exemplars == []


def test_world_config_episodic_consolidation_is_used_at_runtime() -> None:
    from canonarc.engine import ConsolidationConfig
    from canonarc.episodic import HeuristicEpisodeConsolidator
    from canonarc.policy import EpisodicPolicy

    custom_config = WorldPolicy(
        episodic=EpisodicPolicy(
            consolidation=ConsolidationConfig(
                max_salience=5.0,
                min_episodes=2,
                predicate="world_config_summary",
                default_salience=6.5,
            )
        )
    )
    world = World(":memory:", policy=custom_config)
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(episode_id="ep_a", summary="First low-salience beat.", salience=3.0),
                EpisodeInput(episode_id="ep_b", summary="Second low-salience beat.", salience=3.0),
            ]
        ),
    )

    assert tl.episodes.count_consolidatable(2, before_step=2) == 2

    consolidated = tl.episodes.consolidate_auto(
        2,
        before_step=2,
        consolidator=HeuristicEpisodeConsolidator(),
    )
    assert len(consolidated) == 1
    assert consolidated[0].predicate == "world_config_summary"

    chapter_world = World(":memory:", policy=custom_config)
    chapter_tl = chapter_world.timeline("main")
    chapter_tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_c1",
                    summary="Chapter beat one.",
                    chapter_id="ch_1",
                    salience=3.0,
                ),
                EpisodeInput(
                    episode_id="ep_c2",
                    summary="Chapter beat two.",
                    chapter_id="ch_1",
                    salience=3.0,
                ),
            ]
        ),
    )
    chapter_consolidated = chapter_tl.episodes.consolidate_chapter(
        2, "ch_1", before_step=2, consolidator=HeuristicEpisodeConsolidator()
    )
    assert len(chapter_consolidated) == 1
    assert chapter_consolidated[0].predicate == "world_config_summary"


def test_index_episodes_embeds_observability_episode_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from canonarc.models import EpistemicUpdate

    class _OverridePolicy:
        requires_active_state = False

        def derive_epistemics(
            self,
            *,
            step: int,
            delta: StepDelta,
            active_entities: Any,
            active_edges: Any,
        ) -> list[EpistemicUpdate]:
            return [
                EpistemicUpdate(
                    scope="public",
                    target_type="episode",
                    target_key="ep_projected",
                    believed_payload={"summary": "A summarized override for retrieval."},
                )
            ]

    world = World(":memory:", plugins=WorldPlugins(observability=_OverridePolicy()))
    tl = world.timeline("main")
    captured: dict[str, Any] = {}
    original = world.store.epistemics.record_updates

    def _spy(*args: Any, **kwargs: Any) -> Any:
        captured["embeddings"] = kwargs.get("embeddings")
        return original(*args, **kwargs)

    monkeypatch.setattr(world.store.epistemics, "record_updates", _spy)
    tl.episodes.index(
        1,
        [
            EpisodeRecord(
                episode_id="ep_projected",
                summary="Original episode summary.",
                participants={"char_a": "actor"},
                step=1,
            )
        ],
    )

    embeddings = captured.get("embeddings")
    assert isinstance(embeddings, dict)
    assert embeddings
    assert all(isinstance(vec, bytes) and vec for vec in embeddings.values())
