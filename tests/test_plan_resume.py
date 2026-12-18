from __future__ import annotations

import pytest

from canonarc import EntityRecord, StepDelta, Timeline, World, WorldPlugins, WorldPolicy
from canonarc.hooks import BaseEngineHooks
from canonarc.models import EntityDelta, EntityPatch, GraphPatch, ResumePlan
from canonarc.store import TimelineBranchConflictError


class _RecordingHooks(BaseEngineHooks):
    def __init__(self) -> None:
        self.rollbacks: list[tuple[int, str, int]] = []

    def on_rollback(self, step: int, timeline_id: str, deleted_rows: int) -> None:
        self.rollbacks.append((step, timeline_id, deleted_rows))


def _commit_entity(
    tl: Timeline,
    step: int,
    entity_id: str,
    name: str,
    content_hash: str,
    *,
    metadata: dict | None = None,
) -> None:
    tl.commit_step(
        step,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id=entity_id,
                    kind="character",
                    canonical_name=name,
                )
            ]
        ),
        content_hash=content_hash,
        checkpoint_metadata=metadata,
    )


def test_plan_resume_empty_and_clean_interruption() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        # Empty DB (1-based)
        plan0 = tl.checkpoints.plan_resume([(1, "h1"), (2, "h2"), (3, "h3")])
        assert isinstance(plan0, ResumePlan)
        assert plan0.causal is True
        assert plan0.reusable_steps == []
        assert plan0.pending_steps == [1, 2, 3]
        assert plan0.missing_steps == [1, 2, 3]
        assert plan0.stale_steps == []
        assert plan0.first_stale_step is None
        assert plan0.rollback_to_step is None
        assert plan0.needs_rollback is False
        assert plan0.is_up_to_date is False

        # Empty DB (0-based) must not trigger false rollback
        plan_zero = tl.checkpoints.plan_resume([(0, "h0"), (1, "h1")])
        assert plan_zero.rollback_to_step is None
        assert plan_zero.needs_rollback is False

        # Commit steps 1..2, leave 3..4 missing (clean interruption)
        _commit_entity(tl, 1, "e1", "Alice", "h1")
        _commit_entity(tl, 2, "e2", "Bob", "h2")

        plan_resume = tl.checkpoints.plan_resume([(1, "h1"), (2, "h2"), (3, "h3"), (4, "h4")])
        assert plan_resume.reusable_steps == [1, 2]
        assert plan_resume.pending_steps == [3, 4]
        assert plan_resume.missing_steps == [3, 4]
        assert plan_resume.stale_steps == []
        assert plan_resume.invalidated_steps == []
        assert plan_resume.first_stale_step is None
        assert plan_resume.rollback_to_step is None
        assert plan_resume.needs_rollback is False

        # Fully up-to-date
        plan_done = tl.checkpoints.plan_resume([(1, "h1"), (2, "h2")])
        assert plan_done.is_up_to_date is True
        assert plan_done.reusable_steps == [1, 2]
        assert plan_done.pending_steps == []
        assert plan_done.rollback_to_step is None


def test_plan_resume_causal_edit_dry_run_and_apply_rollback() -> None:
    hooks = _RecordingHooks()
    with World(":memory:", plugins=WorldPlugins(hooks=[hooks])) as world:  # type: ignore[arg-type]
        tl = world.timeline("main")
        for i in range(1, 6):
            _commit_entity(tl, i, f"e{i}", f"Char{i}", f"h{i}")

        edited = [(1, "h1"), (2, "h2"), (3, "h3_EDITED"), (4, "h4"), (5, "h5")]

        # Dry run (default apply_rollback=False) does not mutate DB
        dry = tl.checkpoints.plan_resume(edited)
        assert dry.causal is True
        assert dry.reusable_steps == [1, 2]
        assert dry.first_stale_step == 3
        assert dry.stale_steps == [3]
        assert dry.invalidated_steps == [4, 5]
        assert dry.pending_steps == [3, 4, 5]
        assert dry.steps_to_purge == [3, 4, 5]
        assert dry.rollback_to_step == 2
        assert dry.needs_rollback is True
        assert dry.rollback_applied is False
        assert dry.deleted_rows == 0
        assert tl.checkpoints.is_committed(5, content_hash="h5") is True
        assert hooks.rollbacks == []

        # Apply rollback
        applied = tl.checkpoints.plan_resume(edited, apply_rollback=True)
        assert applied.rollback_to_step == 2
        assert applied.rollback_applied is True
        assert applied.needs_rollback is False
        assert applied.deleted_rows > 0
        assert len(hooks.rollbacks) == 1
        assert hooks.rollbacks[0][0] == 2
        assert hooks.rollbacks[0][1] == "main"

        assert tl.checkpoints.is_committed(2, content_hash="h2") is True
        assert tl.checkpoints.is_committed(3) is False
        assert tl.checkpoints.is_committed(4) is False
        assert tl.checkpoints.is_committed(5) is False
        assert world.store.graph.get_entity("main", "e2", cutoff_step=10) is not None
        assert world.store.graph.get_entity("main", "e3", cutoff_step=10) is None


def test_plan_resume_first_step_stale_preserves_step_zero_seed() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="seed_0", kind="term", canonical_name="GlossaryTerm"),
            step=0,
        )
        _commit_entity(tl, 1, "e1", "Alice", "h1")
        _commit_entity(tl, 2, "e2", "Bob", "h2")

        plan = tl.checkpoints.plan_resume([(1, "h1_new"), (2, "h2")], apply_rollback=True)
        assert plan.reusable_steps == []
        assert plan.first_stale_step == 1
        assert plan.rollback_to_step == 0
        assert plan.rollback_applied is True
        assert tl.checkpoints.is_committed(1) is False
        assert tl.checkpoints.is_committed(2) is False
        # Step 0 seed entity is preserved!
        assert world.store.graph.get_entity("main", "seed_0", cutoff_step=10) is not None


def test_plan_resume_shortened_input_prune_tail() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        for i in range(1, 6):
            _commit_entity(tl, i, f"e{i}", f"Char{i}", f"h{i}")

        # prune_tail=False keeps steps 4..5 untouched
        keep = tl.checkpoints.plan_resume([(1, "h1"), (2, "h2"), (3, "h3")], prune_tail=False)
        assert keep.is_up_to_date is True
        assert keep.orphaned_steps == []
        assert keep.rollback_to_step is None

        # prune_tail=True (default) rolls back orphaned tail 4..5
        pruned = tl.checkpoints.plan_resume([(1, "h1"), (2, "h2"), (3, "h3")], apply_rollback=True)
        assert pruned.reusable_steps == [1, 2, 3]
        assert pruned.pending_steps == []
        assert pruned.orphaned_steps == [4, 5]
        assert pruned.steps_to_purge == [4, 5]
        assert pruned.rollback_to_step == 3
        assert pruned.rollback_applied is True
        assert tl.checkpoints.is_committed(3, content_hash="h3") is True
        assert tl.checkpoints.is_committed(4) is False
        assert tl.checkpoints.is_committed(5) is False


def test_plan_resume_detects_partial_uncheckpointed_writes() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        _commit_entity(tl, 1, "e1", "Alice", "h1")
        _commit_entity(tl, 2, "e2", "Bob", "h2")
        # Simulate crash after writing graph_revisions at step 3 without recording checkpoint
        world.store.graph.apply_patch(
            "main",
            3,
            GraphPatch(entities=[EntityPatch(entity_id="e3_partial", kind="character", canonical_name="Partial")]),
        )
        assert tl.checkpoints.is_committed(3) is False

        plan = tl.checkpoints.plan_resume([(1, "h1"), (2, "h2"), (3, "h3")], apply_rollback=True)
        assert plan.reusable_steps == [1, 2]
        assert plan.pending_steps == [3]
        assert plan.rollback_to_step == 2
        assert plan.rollback_applied is True
        assert world.store.graph.get_entity("main", "e3_partial", cutoff_step=10) is None


def test_plan_resume_non_causal_lexicon_only_purges_only_stale_steps() -> None:
    with World(":memory:", policy=WorldPolicy.lexicon_only()) as world:
        tl = world.timeline("main")
        for i in range(1, 5):
            _commit_entity(tl, i, f"term_{i}", f"Term{i}", f"h{i}")

        edited = [(1, "h1"), (2, "h2_EDITED"), (3, "h3"), (4, "h4")]

        # Defaults causal=False for LEXICON_ONLY
        dry = tl.checkpoints.plan_resume(edited)
        assert dry.causal is False
        assert dry.reusable_steps == [1, 3, 4]
        assert dry.pending_steps == [2]
        assert dry.stale_steps == [2]
        assert dry.invalidated_steps == []
        assert dry.first_stale_step == 2
        assert dry.rollback_to_step is None
        assert dry.needs_rollback is True
        assert dry.steps_to_purge == [2]

        # apply_rollback=True purges ONLY step 2 via delete_steps, keeping 1, 3, 4 intact
        applied = tl.checkpoints.plan_resume(edited, apply_rollback=True)
        assert applied.rollback_applied is True
        assert applied.needs_rollback is False
        assert applied.deleted_rows > 0

        assert tl.checkpoints.is_committed(1, content_hash="h1") is True
        assert tl.checkpoints.is_committed(2) is False
        assert tl.checkpoints.is_committed(3, content_hash="h3") is True
        assert tl.checkpoints.is_committed(4, content_hash="h4") is True
        assert world.store.graph.get_entity("main", "term_2", cutoff_step=10) is None
        assert world.store.graph.get_entity("main", "term_3", cutoff_step=10) is not None
        assert world.store.graph.get_entity("main", "term_4", cutoff_step=10) is not None


def test_plan_resume_metadata_match_and_causal_override() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        _commit_entity(tl, 1, "e1", "Alice", "h1", metadata={"model": "v1"})
        _commit_entity(tl, 2, "e2", "Bob", "h2", metadata={"model": "v1"})
        _commit_entity(tl, 3, "e3", "Cara", "h3", metadata={"model": "v2"})

        # Metadata mismatch at step 1..2 when requiring model=v2
        plan = tl.checkpoints.plan_resume(
            [(1, "h1"), (2, "h2"), (3, "h3")],
            metadata_match={"model": "v2"},
        )
        assert plan.reusable_steps == []
        assert plan.first_stale_step == 1
        assert plan.stale_steps == [1, 2]
        assert plan.invalidated_steps == [3]
        assert plan.rollback_to_step == 0

        # Explicit causal=False override on a FULL world
        non_causal = tl.checkpoints.plan_resume(
            [(1, "h1"), (2, "h2"), (3, "h3")],
            metadata_match={"model": "v2"},
            causal=False,
        )
        assert non_causal.causal is False
        assert non_causal.reusable_steps == [3]
        assert non_causal.pending_steps == [1, 2]
        assert non_causal.rollback_to_step is None


def test_plan_resume_branched_timeline_and_fork_conflict() -> None:
    with World(":memory:") as world:
        main = world.timeline("main")
        _commit_entity(main, 1, "e1", "Alice", "h1")
        _commit_entity(main, 2, "e2", "Bob", "h2")
        _commit_entity(main, 3, "e3", "Cara", "h3")

        alt = main.branch(at_step=2, name="alt")
        _commit_entity(alt, 3, "e3_alt", "CaraAlt", "h3_alt")
        _commit_entity(alt, 4, "e4_alt", "DanAlt", "h4_alt")

        # Edit after fork_step (step 3 changed on alt) -> rolls back alt to 2 without touching main
        ok_plan = alt.checkpoints.plan_resume(
            [(1, "h1"), (2, "h2"), (3, "h3_alt_v2"), (4, "h4_alt")],
            apply_rollback=True,
        )
        assert ok_plan.timeline_id == "alt"
        assert ok_plan.rollback_to_step == 2
        assert ok_plan.fork_conflict_step is None
        assert ok_plan.rollback_applied is True
        assert alt.checkpoints.is_committed(3) is False
        assert main.checkpoints.is_committed(3, content_hash="h3") is True

        # Edit before fork_step (step 2 changed on alt, which forked at 2) -> watermark=1 < fork_step=2
        conflict_dry = alt.checkpoints.plan_resume([(1, "h1"), (2, "h2_NEW"), (3, "h3_alt_v2")])
        assert conflict_dry.rollback_to_step == 1
        assert conflict_dry.fork_conflict_step == 2
        assert conflict_dry.rollback_applied is False

        with pytest.raises(TimelineBranchConflictError, match="forked at step 2"):
            alt.checkpoints.plan_resume(
                [(1, "h1"), (2, "h2_NEW"), (3, "h3_alt_v2")],
                apply_rollback=True,
            )

        # Rolling back main past child fork_step=2 raises unless force=True
        with pytest.raises(TimelineBranchConflictError):
            main.checkpoints.plan_resume([(1, "h1"), (2, "h2_NEW"), (3, "h3")], apply_rollback=True)

        forced = main.checkpoints.plan_resume(
            [(1, "h1"), (2, "h2_NEW"), (3, "h3")],
            apply_rollback=True,
            force=True,
        )
        assert forced.rollback_applied is True
        assert forced.rollback_to_step == 1


def test_plan_resume_validates_step_ordering() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        with pytest.raises(ValueError, match="Duplicate step"):
            tl.checkpoints.plan_resume([(1, "a"), (1, "b")])
        with pytest.raises(ValueError, match="strictly ascending"):
            tl.checkpoints.plan_resume([(2, "a"), (1, "b")])
