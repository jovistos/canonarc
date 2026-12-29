from __future__ import annotations

import pytest

from canonarc import EpisodeInput, StepDelta, World
from canonarc.cli import main as cli_main
from canonarc.engine.pipeline import StepCommitBatch, WritePipeline
from canonarc.extractors import TokenUsage
from canonarc.models import EntityDelta, EntityPatch, EpistemicUpdate, GraphPatch
from canonarc.store import SpeculativeStoreOverlay
from canonarc.store.sqlite import SQLiteStore
from canonarc.workflows.inflection import LLMInflectionGenerator


def test_overlay_delete_base_episode_rollback_and_removed_count() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(entity_id="alice", kind="character", canonical_name="Alice")
                ],
                episodes=[
                    EpisodeInput(
                        episode_id="ep_base",
                        predicate="met",
                        participants={"actor": "alice"},
                        summary="Alice arrived.",
                        witnesses=["alice"],
                    )
                ],
            ),
        )
        tl.commit_step(
            2,
            delta=StepDelta(entities=[EntityDelta(entity_id="alice", state={"mood": "calm"})]),
        )

        with tl.speculate(at_step=2) as spec:
            spec.commit_step(
                5,
                delta=StepDelta(
                    entities=[EntityDelta(entity_id="alice", state={"mood": "tense"})]
                ),
            )
            removed = spec._runtime.store.episodes.delete(spec.timeline_id, ["ep_base"])
            assert removed == 1
            assert spec._runtime.store.episodes.get(spec.timeline_id, "ep_base", cutoff_step=5) is None

            spec.rollback_to(3)
            assert spec._runtime.store.episodes.get(spec.timeline_id, "ep_base", cutoff_step=3) is not None
            spec.promote()

        assert world.store.episodes.get(tl.timeline_id, "ep_base", cutoff_step=5) is not None


def test_overlay_delete_overlay_episode_rollback_restores_bucket() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(entity_id="alice", kind="character", canonical_name="Alice")
                ]
            ),
        )

        with tl.speculate(at_step=1) as spec:
            spec.commit_step(
                2,
                delta=StepDelta(
                    episodes=[
                        EpisodeInput(
                            episode_id="ep_ov",
                            predicate="found",
                            participants={"actor": "alice"},
                            summary="Alice found a key.",
                            witnesses=["alice"],
                        )
                    ]
                ),
            )
            spec.commit_step(
                5,
                delta=StepDelta(
                    entities=[EntityDelta(entity_id="alice", state={"key": True})]
                ),
            )
            assert spec._runtime.store.episodes.get(spec.timeline_id, "ep_ov", cutoff_step=5) is not None
            removed = spec._runtime.store.episodes.delete(spec.timeline_id, ["ep_ov"])
            assert removed == 1
            assert spec._runtime.store.episodes.get(spec.timeline_id, "ep_ov", cutoff_step=5) is None

            spec.rollback_to(3)
            restored = spec._runtime.store.episodes.get(spec.timeline_id, "ep_ov", cutoff_step=3)
            assert restored is not None
            assert restored.episode_id == "ep_ov"
            spec.promote()

        assert world.store.episodes.get(tl.timeline_id, "ep_ov", cutoff_step=3) is not None


class _FailingInflectionClient:
    def __init__(self) -> None:
        self.calls = 0

    def call_json_api(self, prompt: str, **_: object) -> tuple[str, TokenUsage]:
        self.calls += 1
        return (
            "not valid json",
            TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


def test_single_item_inflection_records_usage_on_failure() -> None:
    client = _FailingInflectionClient()
    gen = LLMInflectionGenerator(client, max_retries=1)

    with pytest.raises(Exception):
        gen.generate_inflections("Alice", "en")

    assert client.calls == 2
    assert gen.api_calls == 2
    assert gen.last_usage.total_tokens == 15
    assert gen.total_usage.total_tokens == 30


def test_direct_graph_patch_prepare_sets_revision_stamp() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        initial_stamp = world.store.revision_stamp(tl.timeline_id)
        batch = StepCommitBatch(
            delta=StepDelta(),
            graph_patch=GraphPatch(
                entities=[
                    EntityPatch(
                        entity_id="alice",
                        kind="character",
                        canonical_name="Alice",
                    )
                ]
            ),
        )
        prepared = WritePipeline.prepare(tl._runtime, tl.timeline_id, 1, batch)
        assert prepared.prepared_revision_stamp == initial_stamp


def test_sqlite_get_active_beliefs_hydrates_group_members() -> None:
    store = SQLiteStore(":memory:")
    try:
        store.epistemics.record_updates(
            "main",
            1,
            [
                EpistemicUpdate(
                    scope="group",
                    observer_chain=(),
                    group_members=frozenset({"char_a", "char_b"}),
                    target_type="entity",
                    target_key="secret",
                    status="active",
                    source="perception",
                    representation="explicit",
                    believed_payload={"name": "Secret"},
                )
            ],
        )
        direct = store.epistemics.get_active_beliefs("main", 1, ("char_a",))
        assert len(direct) == 1
        assert direct[0].group_members == frozenset({"char_a", "char_b"})

        overlay = SpeculativeStoreOverlay(
            store, parent_timeline_id="main", fork_step=1
        )
        via_overlay = overlay.epistemics.get_active_beliefs(
            overlay.timeline_id, 1, ("char_a",)
        )
        assert len(via_overlay) == 1
        assert via_overlay[0].group_members == frozenset({"char_a", "char_b"})

        # Shadow char_b with a newer chain belief and verify migrate_entity keeps full group
        store.epistemics.record_updates(
            "main",
            2,
            [
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=("char_b",),
                    target_type="entity",
                    target_key="secret",
                    status="suppressed",
                    source="testimony",
                    representation="explicit",
                )
            ],
        )
        overlay2 = SpeculativeStoreOverlay(
            store, parent_timeline_id="main", fork_step=2
        )
        migrated = overlay2.epistemics.migrate_entity(
            overlay2.timeline_id, "char_a", "char_a_canon", step=3
        )
        assert migrated == 1
        after = overlay2.epistemics.get_active_beliefs(
            overlay2.timeline_id, 3, ("char_a_canon",)
        )
        assert len(after) == 1
        assert after[0].group_members == frozenset({"char_a_canon", "char_b"})
    finally:
        store.close()


def test_same_step_overwrite_preserves_first_seen_and_revision_count(tmp_path) -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="alice",
                        kind="character",
                        canonical_name="Alice",
                        state={"hp": 10},
                    )
                ]
            ),
        )
        tl.commit_step(
            2,
            delta=StepDelta(entities=[EntityDelta(entity_id="alice", state={"hp": 8})]),
        )
        tl.commit_step(
            3,
            delta=StepDelta(entities=[EntityDelta(entity_id="alice", state={"hp": 6})]),
        )

        # Overlay fork at step 3, overwrite at exact same step 3
        with tl.speculate(at_step=3) as spec:
            spec.commit_step(
                3,
                delta=StepDelta(entities=[EntityDelta(entity_id="alice", state={"hp": 5})]),
            )
            ent = spec._runtime.store.graph.get_entity(spec.timeline_id, "alice", cutoff_step=3)
            assert ent is not None
            assert ent.first_seen_step == 1
            assert ent.revision_count == 3

        snap_db = tmp_path / "snap.sqlite"
        world.store.timelines.export_snapshot(tl.timeline_id, str(snap_db), at_step=3)

    with World(str(snap_db)) as snap_world:
        snap_tl = snap_world.timeline("main")
        snap_tl.commit_step(
            3,
            delta=StepDelta(entities=[EntityDelta(entity_id="alice", state={"hp": 5})]),
        )
        ent = snap_world.store.graph.get_entity(snap_tl.timeline_id, "alice", cutoff_step=3)
        assert ent is not None
        assert ent.first_seen_step == 1
        assert ent.revision_count == 3


def test_cli_inspect_empty_pov_chain_fails(tmp_path) -> None:
    db_path = tmp_path / "cli_test.sqlite"
    with World(str(db_path)) as world:
        tl = world.timeline("main")
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(entity_id="alice", kind="character", canonical_name="Alice")
                ]
            ),
        )

    rc = cli_main(["inspect", str(db_path), "--pov-chain", ">"])
    assert rc != 0
