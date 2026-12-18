# Causal Time Travel: Branching, Rollback & Snapshots

Narrative worlds are rarely linear: a player can refuse the pact, a translation pipeline can be interrupted, and a chapter can flash back ten years without moving the discourse cursor backward. `canonarc` models this with a **copy-on-write timeline tree**: every timeline-owned historical row belongs to exactly one timeline, and a branch is represented by a single lineage row plus an immutable `Timeline` handle.

`World` is the composition root (storage, policy, and shared runtime). A `Timeline` is a lightweight, immutable handle bound to one `timeline_id`; it is the object you read from and commit to.

---

## 1. Entry Points: `World` and Immutable `Timeline` Handles

```python
from canonarc import World

with World("save.sqlite") as world:
    main = world.timeline("main")          # "main" is auto-created on first open
    print(main.timeline_id, main.info().head_step)
    print([info.timeline_id for info in world.list_timelines()])
```

- `World(path)` opens a SQLite store and creates `"main"` with `{"description": "Primary timeline"}` if it does not exist. `World(":memory:")` is useful for tests.
- `world.timeline("missing")` raises `ValueError`; it never creates a timeline implicitly.
- `world.timeline()` defaults to `"main"`.
- `Timeline` exposes `timeline_id`, `info() -> TimelineInfo`, `policy`, `text_processor`, `metadata`, and the bound services `entities`, `episodes`, `epistemics`, `voice`, and `checkpoints`.
- A handle holds no `World` reference. It is safe to pass to another function, thread, or task. Use `tl.clone()` when you want a second independent handle to the same timeline.

`TimelineInfo` is the timeline-tree metadata: `timeline_id`, `parent_id`, `fork_step`, `head_step`, and `metadata`. `head_step` is computed as the maximum step across the five timeline-owned tables, so a graph-only write can advance it even when no checkpoint was recorded.

---

## 2. Zero-Copy Branching: `branch(at_step, name)`

Two equivalent entry points return a new, bound `Timeline`:

```text
Timeline.branch(at_step, name, *, metadata=None) -> Timeline
World.branch(from_timeline, at_step, name, *, metadata=None) -> Timeline
```

`world.branch("main", 20, "dark_pact_route")` is the ID-based form; `from_timeline` is the source timeline ID. There is no separate switching step and no mutable current-timeline pointer. The returned handle **is** the branch.

```python
from canonarc import World, StepDelta
from canonarc.models import EdgeDelta, EntityDelta

with World(":memory:") as world:
    main = world.timeline("main")

    main.commit_step(
        0,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    canonical_name="Arthur",
                    state={"mood": "calm"},
                ),
                EntityDelta(entity_id="char_merlin", canonical_name="Merlin"),
            ]
        ),
        content_hash="seed",
    )
    main.commit_step(
        20,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "furious"})],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    state={"register": "formal"},
                )
            ],
        ),
        content_hash="main-20",
    )

    # Fork at step 20; keep using the returned handle.
    dark_pact = main.branch(
        at_step=20,
        name="dark_pact_route",
        metadata={"route": "accept_pact"},
    )
    dark_pact.commit_step(
        30,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "wary"})]
        ),
        content_hash="dark-pact-30",
    )

    print(main.info().head_step, dark_pact.info().head_step)  # 20 30
    print(
        [
            (info.timeline_id, info.parent_id, info.fork_step)
            for info in world.list_timelines()
        ]
    )
    # [('main', None, None), ('dark_pact_route', 'main', 20)]
```

### 2.1 Temporary / Lookahead Branches (`ephemeral_branch`)

When an agent or planner wants to simulate candidate actions ("what if Merlin accuses Mordred next turn?") without polluting the timeline tree or paying embedding costs, use the **`Timeline.ephemeral_branch(...)`** context manager:

```text
Timeline.ephemeral_branch(at_step, *, name_prefix="ephemeral", metadata=None) -> Iterator[Timeline]
```

`ephemeral_branch()` forks a uniquely named branch (`f"{name_prefix}_{uuid4().hex[:8]}"`) at `at_step` and unconditionally deletes it (`cascade=True`) in a `finally:` block on exit — even if an exception is raised inside the `with` block.

Pair it with **`commit_step(..., skip_embeddings=True)`** and **`RetrievalQuery(..., skip_semantic_scoring=True)`** for **zero-embedder-call lookahead**:

```python
from canonarc import POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta

with World(":memory:") as world:
    main = world.timeline("main")
    main.commit_step(
        0,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"})]),
        skip_embeddings=True,
    )

    with main.ephemeral_branch(at_step=0, name_prefix="lookahead") as sim:
        sim.commit_step(
            1,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "alarmed"})]),
            skip_embeddings=True,
            record_checkpoint=False,
        )
        ctx = sim.retrieve_context(
            2,
            RetrievalQuery(
                text="Arthur",
                pov=POVSpec.single("char_arthur"),
                skip_semantic_scoring=True,
            ),
        )
        assert ctx.entities[0].state["mood"] == "alarmed"

    # Branch is unconditionally deleted on exit; main is untouched
    assert [t.timeline_id for t in world.list_timelines()] == ["main"]
```

### 2.2 In-Memory Counterfactual Rollouts (`SnapshotOverlay`)

When a planner, strategic evaluator, or offline search needs to test dozens or hundreds of hypothetical `StepDelta` mutations in a tight loop **without touching SQLite**, use **`Timeline.overlay(...)`** (`SnapshotOverlay`):

```text
Timeline.overlay(at_step=None, *, include_edges=True, include_episodes=True) -> SnapshotOverlay
```

`SnapshotOverlay` is a mutable, copy-on-write in-memory overlay built from a `TimelineSnapshot` (`SnapshotOverlay.from_snapshot(snap)`):

- **`overlay.apply_delta(delta, *, step=None)`** mutates the overlay in place (entities, aliases, directed edges, tombstones, and episodes) with zero SQL writes and zero embedder calls.
- **`overlay.fork()`** returns an independent deep copy for branching tree search.
- **`overlay.edge_state(source_id, target_id, relation_type="stance")`** and **`overlay.episodes_by_predicate(predicate)`** provide fast in-memory lookups.
- **`overlay.to_snapshot()`** freezes the overlay back into an immutable `TimelineSnapshot`.

```python
from canonarc import SnapshotOverlay, StepDelta, World
from canonarc.models import EdgeDelta, EntityDelta

with World(":memory:") as world:
    main = world.timeline("main")
    main.commit_step(
        0,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}),
                EntityDelta(entity_id="char_mordred", canonical_name="Mordred"),
            ]
        ),
        skip_embeddings=True,
    )

    base = main.overlay(at_step=0)
    branch_a = base.fork().apply_delta(
        StepDelta(edges=[EdgeDelta(source_id="char_arthur", target_id="char_mordred", state={"trust": 0.1})]),
        step=1,
    )
    branch_b = base.fork().apply_delta(
        StepDelta(edges=[EdgeDelta(source_id="char_arthur", target_id="char_mordred", state={"trust": 0.9})]),
        step=1,
    )
    assert branch_a.edge_state("char_arthur", "char_mordred")["trust"] == 0.1
    assert branch_b.edge_state("char_arthur", "char_mordred")["trust"] == 0.9
    assert base.edge_state("char_arthur", "char_mordred") is None  # SQLite untouched
```

Use **`ephemeral_branch()`** when you need full SQLite `retrieve_context()` / POV projection on a temporary branch; use **`SnapshotOverlay`** when you need ultra-fast, zero-SQL in-memory state rollouts.

### 2.3 Full-Stack Speculative Overlays (`timeline.speculate()`)

`SnapshotOverlay` is state-only. When a counterfactual rollout needs the complete
Tier 1–6 engine — POV projection, `epistemics.diff()` / `trace_gaps()`, voice
harvesting, episodes, checkpoints, and nested speculation — use
`timeline.speculate()`:

```text
Timeline.speculate(*, at_step=None, label=None) -> SpeculativeTimeline
SpeculativeTimeline.promote(*, force=False) -> None
SpeculativeTimeline.persist(timeline_id, *, metadata=None) -> Timeline
SpeculativeTimeline.discard() -> None
```

`SpeculativeTimeline` subclasses `Timeline` and wraps any parent `StorageBackend`
in an in-memory `SpeculativeStoreOverlay`. Reads below the fork step come from the
parent; every write stays buffered in RAM:

- `promote(*, force=False)` atomically flushes buffered operations onto the parent
  timeline. When the fork precedes the parent head, the parent is rolled back to the
  fork step; a child branch forked after that step raises
  `TimelineBranchConflictError` unless `force=True` is passed explicitly.
- `persist(timeline_id, metadata=...)` materializes the overlay as a permanent child timeline.
- `discard()` drops the buffers without touching parent storage.
- `spec.speculate()` nests another full overlay for multi-ply rollouts.
- A `with spec:` block discards buffered state on exit unless the overlay was already
  promoted or persisted. Outside a context block, call `promote()`, `persist()`, or
  `discard()` explicitly.

```python
from canonarc import POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta

with World(":memory:") as world:
    main = world.timeline("main")
    main.commit_step(
        0,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"})]),
    )

    with main.speculate(label="what-if") as spec:
        spec.commit_step(
            1,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "alarmed"})]),
        )
        ctx = spec.retrieve_context(2, RetrievalQuery(text="Arthur", pov=POVSpec.single("char_arthur")))
        assert ctx.entities[0].state["mood"] == "alarmed"
        assert main.info().head_step == 0  # parent untouched
        spec.discard()

    # Optional alternatives on a fresh overlay:
    with main.speculate() as spec:
        spec.commit_step(1, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "furious"})]))
        permanent = spec.persist("furious_route")
        assert permanent.info().parent_id == "main"
```

`TimelineSnapshot` and `SnapshotOverlay` remain available for Layer-3 read-only
snapshots and ultra-fast state-only rollouts; `StepRunner.run_best_of_n()` uses
`speculate()` internally to evaluate candidate drafts in isolated branches.

### How Zero-Copy Works

- `branch()` inserts exactly one row into `timelines`:

  ```sql
  INSERT INTO timelines (timeline_id, parent_id, fork_step, metadata)
  VALUES (?, ?, ?, ?);
  ```

  No entity revisions, edges, aliases, voice exemplars, episodes, epistemic rows, or checkpoints are copied.

- Reads resolve a timeline by walking its parent chain with a recursive CTE. Each ancestor's visibility is capped at the child's `fork_step`:

  ```sql
  WITH RECURSIVE lineage(timeline_id, parent_id, max_step, depth) AS (
      SELECT timeline_id, parent_id, :cutoff_step, 0
      FROM timelines
      WHERE timeline_id = :timeline_id
      UNION ALL
      SELECT
          t.timeline_id,
          t.parent_id,
          CASE
              WHEN l.max_step IS NULL THEN t_child.fork_step
              WHEN t_child.fork_step IS NULL THEN l.max_step
              ELSE MIN(l.max_step, t_child.fork_step)
          END,
          l.depth + 1
      FROM lineage l
      JOIN timelines t_child ON t_child.timeline_id = l.timeline_id
      JOIN timelines t       ON t.timeline_id = l.parent_id
      WHERE l.parent_id IS NOT NULL
  )
  ```

  A branch therefore inherits all parent records at steps `<= fork_step`.

- Writes to the parent **after** the fork are allowed, but parent changes above `fork_step` are invisible to the child because the parent's `max_step` is clamped to the child's `fork_step`. The child resolves the parent's latest records at or before the fork step.

- A child may write at a step `<= fork_step`. Its own revision or checkpoint shadows the inherited parent row at the same step (the lineage CTE ranks the nearer timeline first). This is copy-on-write at step granularity for graph revisions and checkpoints.

- `world.list_timelines()` returns `list[TimelineInfo]` for the whole tree; `tl.info()` returns the current metadata for one handle.

---

## 3. Instant Rollback: `rollback_to(step)`

```text
Timeline.rollback_to(step, *, force=False) -> int
```

It deletes every timeline-owned record at a step greater than the target and returns the number of directly deleted rows. The operation runs in one transaction.

```python
from canonarc import World, StepDelta
from canonarc.models import EntityDelta
from canonarc.store import TimelineBranchConflictError

with World(":memory:") as world:
    main = world.timeline("main")
    main.commit_step(
        0,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", canonical_name="Arthur")]),
        content_hash="seed",
    )
    main.commit_step(
        10,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "tense"})]),
        content_hash="main-10",
    )
    main.commit_step(
        20,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "furious"})]),
        content_hash="main-20",
    )

    route = main.branch(at_step=20, name="dark_pact_route")
    route.commit_step(
        30,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "wary"})]),
        content_hash="route-30",
    )

    # A child forked after the target would lose inherited history.
    try:
        main.rollback_to(15)
    except TimelineBranchConflictError as exc:
        print("blocked:", exc)

    deleted = route.rollback_to(20)
    print("rows deleted:", deleted)          # 2: one graph revision + one checkpoint
    print("head:", route.info().head_step)   # 20
    print("checkpoints:", [cp.step for cp in route.checkpoints.list_all()])
```

### SQL Implementation

The implementation iterates `TIMELINE_OWNED_TABLES` in schema order. The statements use `?` binding; named parameters are shown for readability:

```sql
DELETE FROM graph_revisions  WHERE timeline_id = :tl AND step > :step;
DELETE FROM voice_exemplars  WHERE timeline_id = :tl AND step > :step;
DELETE FROM episodes         WHERE timeline_id = :tl AND step > :step;
DELETE FROM epistemic_states WHERE timeline_id = :tl AND step > :step;
DELETE FROM step_checkpoints WHERE timeline_id = :tl AND step > :step;
```

- `epistemic_group_members` has no `timeline_id` or `step` column. Its rows are removed by the foreign key `ON DELETE CASCADE` from `epistemic_states` (`PRAGMA foreign_keys = ON` is set by the SQLite store connection).
- `episodes_fts` is kept in sync by the `episodes_ad` delete trigger, so no separate FTS delete is needed.
- `rollback_to()` also invalidates cached `bible_sync:<timeline_id>:*` metadata for steps after the target step, so a later Bible sync cannot skip re-importing invalidated content.
- The returned count covers direct deletes from the five owned tables. Cascaded group members and trigger-driven FTS changes are not included.

### Branch Conflicts

- If a direct child of the target timeline has `fork_step > step`, `rollback_to()` raises `TimelineBranchConflictError` before deleting anything.
- Pass `force=True` to override. This can amputate the child's inherited history; prefer pruning or re-forking the child first.
- A child forked exactly at `step` does not block a rollback to that step (the check is strict `fork_step > step`).
- `plan_resume(..., apply_rollback=True)` uses the same rollback path and therefore also raises on child-branch conflicts; see the checkpoint section for its additional own-branch `fork_conflict_step` guard.

---

## 4. Checkpoints and Resumable Pipelines (`plan_resume`)

A checkpoint is a lineage-aware row in `step_checkpoints(timeline_id, step, content_hash, metadata_json)`. It records that a discrete step was committed and optionally stores a caller-supplied content hash and metadata.

- `commit_step(...)` records one by default (`record_checkpoint=True`). An empty-delta or `delta=None` commit still records a checkpoint, so empty narration/scenery steps advance `head_step`.
- Pass `record_checkpoint=False` to commit graph/voice/episode writes without a checkpoint.
- `tl.step(...)` is the atomic read-stage-commit path. Staging any delta (even `StepDelta()`) or calling `tx.set_checkpoint()` causes its clean exit to commit and record a checkpoint. If nothing is staged, `tx.status` is `"skipped"`; with the default `rerun_clean=True`, the exit still performs its rerun-clean rollback to `step - 1`.
- `tl.entities.register()` / `tl.entities.seed()` write graph revisions directly and intentionally do **not** create a checkpoint.

Inspection surface:

```text
Timeline.checkpoints.get(step) -> StepCheckpoint | None
Timeline.checkpoints.is_committed(step, *, content_hash=None, metadata_match=None) -> bool
Timeline.checkpoints.last_step() -> int | None
Timeline.checkpoints.list_all(*, cutoff_step=None) -> list[StepCheckpoint]
Timeline.checkpoints.plan_resume(
    step_hashes,
    *,
    causal=None,
    metadata_match=None,
    apply_rollback=False,
    force=False,
    prune_tail=True,
) -> ResumePlan
```

`StepCheckpoint` exposes `timeline_id`, `step`, `content_hash`, and `metadata`. `get()`/`list_all()` resolve along the lineage, so a branch sees a parent-owned checkpoint; the returned `timeline_id` identifies the row's owner. `is_committed(step)` checks presence only; pass `content_hash=` and/or `metadata_match=` for subset matching on the checkpoint metadata.

```python
import hashlib

from canonarc import World, StepDelta
from canonarc.models import EntityDelta

with World(":memory:") as world:
    tl = world.timeline("main")

    # Content hashes are opaque strings. A SHA-256 of the normalized chunk is typical.
    hashes = {
        step: hashlib.sha256(f"chunk-{step}".encode()).hexdigest()
        for step in range(1, 5)
    }
    for step in range(1, 5):
        tl.commit_step(
            step,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id=f"char_{step}",
                        canonical_name=f"Character {step}",
                    )
                ]
            ),
            content_hash=hashes[step],
            checkpoint_metadata={"model": "extract-v1"},
        )

    plan = tl.checkpoints.plan_resume(
        [(step, hashes[step]) for step in range(1, 5)],
        metadata_match={"model": "extract-v1"},
    )
    print(plan.is_up_to_date, plan.reusable_steps, plan.pending_steps)
    # True [1, 2, 3, 4] []

    print(tl.checkpoints.get(4).metadata)  # {'model': 'extract-v1'}
    print(tl.checkpoints.is_committed(4, content_hash=hashes[4]))
    print(tl.checkpoints.last_step())      # 4
    print([cp.step for cp in tl.checkpoints.list_all(cutoff_step=3)])  # [1, 2, 3]

    # Edit chunk 3: dry-run first, then apply.
    edited = dict(hashes)
    edited[3] = hashlib.sha256(b"chunk-3-edited").hexdigest()

    dry = tl.checkpoints.plan_resume([(step, edited[step]) for step in range(1, 5)])
    print(dry.first_stale_step, dry.stale_steps, dry.invalidated_steps, dry.rollback_to_step)
    # 3 [3] [4] 2

    applied = tl.checkpoints.plan_resume(
        [(step, edited[step]) for step in range(1, 5)],
        apply_rollback=True,
    )
    print(applied.rollback_applied, applied.deleted_rows, tl.checkpoints.last_step())
    # True 4 2

    # The lean transaction also checkpoints when it commits staged content.
    with tl.step(step=5, content_hash="tx-5", checkpoint_metadata={"source": "pipeline"}) as tx:
        tx.stage_delta(StepDelta())
    print(tx.status, tl.checkpoints.is_committed(5, content_hash="tx-5"))  # committed True
```

### `ResumePlan` Semantics

```mermaid
flowchart LR
    subgraph Causal["Causal Mode (STATE_ONLY / FULL) — Step 3 Edited"]
        C1["Step 1: OK<br/>(reusable)"] --> C2["Step 2: OK<br/>(reusable)"] --> C3["Step 3: STALE<br/>(hash changed)"] --> C4["Step 4: INVALIDATED<br/>(downstream of 3)"] --> C5["Step 5: INVALIDATED<br/>(downstream of 3)"]
        C2 -. "rollback_to_step = 2" .-> C3
    end

    subgraph NonCausal["Non-Causal Mode (LEXICON_ONLY) — Step 3 Edited"]
        N1["Step 1: OK<br/>(reusable)"] --- N2["Step 2: OK<br/>(reusable)"] --- N3["Step 3: STALE<br/>(targeted delete)"] --- N4["Step 4: OK<br/>(reusable)"] --- N5["Step 5: OK<br/>(reusable)"]
    end
```

`plan_resume()` validates that `step_hashes` is ordered by strictly ascending, unique step numbers. It then decides causal versus independent evaluation:

- **Causal mode** is the default when `tl.policy.graph.active_tiers` contains any of `2`, `3`, `5`, or `6` (`STATE_ONLY` or `FULL`). Override with `causal=True/False`.
- **Non-causal mode** applies when only the lexicon tiers are active (for example `WorldPolicy.lexicon_only()`).

In causal mode, the first step that is missing or does not match invalidates the whole suffix:

- `missing_steps` are planned steps with no checkpoint.
- `stale_steps` are planned steps whose checkpoint exists but whose content hash or metadata does not match.
- `invalidated_steps` are later checkpoints that still match their hash but are causally downstream of the first divergence.
- `first_stale_step` is the first checkpointed step that mismatches (or `None` when every divergence is a missing checkpoint). `rollback_to_step` is the last reusable step (or one less than the first planned step when nothing is reusable, preserving step-0 seed data).
- Uncheckpointed partial writes are detected through `head_step`; a rollback is also scheduled when the head is ahead of the reusable watermark.
- `orphaned_steps` are checkpoints beyond the last planned step when `prune_tail=True` (the default). Set `prune_tail=False` to leave a shortened tail untouched.
- On a branch, a rollback watermark below its own `fork_step` is reported as `fork_conflict_step` during a dry run and raises `TimelineBranchConflictError` when `apply_rollback=True`. `force=True` does not bypass this branch-lineage guard; roll back or re-fork the parent instead. (A separately detected child-branch conflict from the underlying rollback can be forced.)

In non-causal mode, every step is evaluated independently: `rollback_to_step` stays `None`, and `apply_rollback=True` deletes only the exact stale and orphaned steps via the store's targeted `delete_steps()` (same five owned tables, `step IN (...)`). Other chunks are untouched.

Convenience properties on `ResumePlan`:

- `steps_to_purge` — sorted union of `stale_steps`, `invalidated_steps`, and `orphaned_steps`, for deleting external output files.
- `is_up_to_date` — no pending steps, no scheduled rollback, and no orphaned steps.
- `needs_rollback` — a rollback or targeted purge is still pending (`False` after `apply_rollback=True` succeeds).

---

## 5. Comparing Counterfactual Branches: `diff_timelines`

```text
World.diff_timelines(timeline_a, timeline_b, *, at_step) -> TimelineDiff
```

The timeline arguments are **timeline IDs** (strings), not `Timeline` handles; pass `tl_a.timeline_id` if you are holding handles. `at_step` is required and keyword-only.

```python
from canonarc import World, StepDelta
from canonarc.models import EntityDelta
from canonarc.store import TimelineDiff, TimelineDiffChange

with World(":memory:") as world:
    main = world.timeline("main")
    main.commit_step(
        10,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="char_arthur", canonical_name="Arthur"),
                EntityDelta(entity_id="char_merlin", canonical_name="Merlin"),
            ]
        ),
        content_hash="seed",
    )
    dark_pact = main.branch(at_step=10, name="dark_pact_route")

    main.commit_step(
        20,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="char_arthur", state={"mood": "furious"}),
                EntityDelta(entity_id="char_lancelot", canonical_name="Lancelot"),
            ]
        ),
        content_hash="main-20",
    )
    dark_pact.commit_step(
        20,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="char_arthur", state={"mood": "wary"}),
                EntityDelta(entity_id="char_morgana", canonical_name="Morgana"),
            ]
        ),
        content_hash="dark-pact-20",
    )

    diff = world.diff_timelines("main", "dark_pact_route", at_step=20)
    print(type(diff).__name__)          # TimelineDiff
    print(diff.only_in_a)               # ['char_lancelot']
    print(diff.only_in_b)               # ['char_morgana']
    print([change.subject_key for change in diff.changed])  # ['char_arthur']
    print(diff.changed[0].timeline_a, diff.changed[0].timeline_b)
    print(diff.identical)               # ['char_merlin']

    for entry in dark_pact.get_history("char_arthur", record_type="entity"):
        print(entry.valid_from_step, entry.valid_to_step, entry.payload)
```

`TimelineDiff` is a frozen dataclass, not a dict:

```python
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TimelineDiffChange:
    subject_key: str
    timeline_a: dict[str, Any]
    timeline_b: dict[str, Any]


@dataclass(frozen=True)
class TimelineDiff:
    only_in_a: list[str]
    only_in_b: list[str]
    changed: list[TimelineDiffChange]
    identical: list[str]
```

- `only_in_a` / `only_in_b` list subject keys active on only one side.
- `changed` holds one `TimelineDiffChange` per differing subject; the two payloads are decoded graph states.
- `identical` lists subjects whose active payloads are equal.
- Comparison covers the active **graph** state (entities, aliases, and edges) at `at_step`. Episodes, voice exemplars, and checkpoints are compared through their own read surfaces, not this diff.
- `tl.get_history(subject_key, *, record_type=None)` returns `list[HistoryEntry]` for one timeline: `revision_id`, `timeline_id`, `record_type`, `valid_from_step`, `valid_to_step`, `is_tombstone`, and `payload`.

---

## 6. Standalone Save-Slot Snapshots (`export_snapshot`)

To create an isolated `.sqlite` save slot that can be copied, archived, or opened independently:

```python
from pathlib import Path
import tempfile

from canonarc import World, StepDelta
from canonarc.models import EntityDelta

with tempfile.TemporaryDirectory() as tmp:
    slot = Path(tmp) / "slot_01.sqlite"

    with World(":memory:") as world:
        main = world.timeline("main")
        main.commit_step(
            0,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_arthur",
                        canonical_name="Arthur",
                        state={"mood": "calm"},
                    ),
                    EntityDelta(entity_id="char_merlin", canonical_name="Merlin"),
                ]
            ),
            content_hash="seed",
        )

        route = main.branch(at_step=0, name="dark_pact_route")
        route.commit_step(
            10,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_arthur", state={"mood": "wary"})]
            ),
            content_hash="route-10",
        )

        view = route.snapshot(at_step=10, include_edges=True, include_episodes=True)
        print(view.timeline_id, view.step, len(view.entities))  # dark_pact_route 10 2

        exported = route.export_snapshot(slot, at_step=10)
        print(exported)  # .../slot_01.sqlite

    with World(slot) as save_slot:
        snap = save_slot.timeline("main")
        arthur = next(
            entity
            for entity in snap.snapshot(at_step=10).entities
            if entity.entity_id == "char_arthur"
        )
        print(snap.info().head_step, arthur.state)  # 10 {'mood': 'wary'}
        print([cp.step for cp in snap.checkpoints.list_all()])  # [0, 10]
```

- `tl.export_snapshot(path, *, at_step=...) -> Path` writes a fresh database and flattens the resolved lineage state at `at_step` onto a single `main` timeline. The target's parent directory must already exist.
- Original step numbers are preserved (this is not a re-based step-0 dump): checkpoints and `valid_from_step` values keep their original numbers, and `head_step` is recomputed from the exported rows (at most `at_step`).
- The export includes active graph revisions, lineage episodes, voice exemplars, `epistemic_states` plus `epistemic_group_members`, and `step_checkpoints` at or before `at_step`. It also preserves prior-state/revision-count trajectories and watermark revisions needed by stale beliefs.
- An existing target file is removed before export.
- Export requires a backend implementing `SnapshotExportableRepo`; the built-in SQLite store does. Other backends raise `NotImplementedError`.
- For an in-memory, immutable view instead of a file, use `tl.snapshot(at_step=None, *, include_edges=True, include_episodes=False) -> TimelineSnapshot`. `at_step=None` means the current head. `TimelineSnapshot` exposes tuples of `entities`, `aliases`, `edges`, and (when requested) `episodes`, plus `timeline_id`, `step`, `policy`, and `text_processor`.

---

## 7. Deleting and Pruning Timelines

```text
World.delete_timeline(timeline_id, *, cascade=False) -> int
```

```python
from canonarc import World, StepDelta
from canonarc.models import EntityDelta
from canonarc.store import TimelineBranchConflictError

with World(":memory:") as world:
    main = world.timeline("main")
    main.commit_step(
        0,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", canonical_name="Arthur")]),
        content_hash="seed",
    )

    parent = main.branch(at_step=0, name="parent")
    child = parent.branch(at_step=0, name="child")
    parent.commit_step(
        1,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "wary"})]),
        content_hash="parent-1",
    )
    child.commit_step(
        1,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "bold"})]),
        content_hash="child-1",
    )

    try:
        world.delete_timeline("parent")
    except TimelineBranchConflictError as exc:
        print("blocked:", exc)

    removed = world.delete_timeline("parent", cascade=True)
    print("rows removed:", removed)
    print([info.timeline_id for info in world.list_timelines()])  # ['main']

    try:
        world.delete_timeline("main")
    except ValueError as exc:
        print(exc)  # Cannot delete the primary 'main' timeline.
```

- A leaf branch is deleted with its owned graph revisions, voice exemplars, episodes, epistemic states (plus cascaded group members), checkpoints, and its `timelines` row. The return value counts those rows.
- A branch with direct children raises `TimelineBranchConflictError` unless `cascade=True`; cascade walks the subtree and deletes descendants first.
- `"main"` can never be deleted.
- Parent and sibling histories are unaffected: only rows owned by the deleted timelines are removed.
- Handles to a deleted timeline are stale; calling `info()` on one raises `ValueError`. Do not use them after deletion.
- For targeted pruning without deleting a timeline, use `rollback_to(step)` (prefix rollback) or `plan_resume(..., causal=False, apply_rollback=True)` (exact stale/orphaned steps). There is no public per-handle `delete_steps`; that is a store capability used internally by the non-causal planner.

---

## 8. Concurrency-Safe Immutable Handles

There is no global mutable current-timeline pointer. Every operation is expressed on a `Timeline` handle that already binds a `timeline_id`, so concurrent tasks can hold different handles without interfering.

```python
from concurrent.futures import ThreadPoolExecutor

from canonarc import World, StepDelta
from canonarc.models import EntityDelta


def advance(tl, mood, steps):
    for step in steps:
        tl.commit_step(
            step,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_arthur", state={"mood": mood})]
            ),
            content_hash=f"{tl.timeline_id}-{step}",
        )
    return tl.timeline_id, tl.info().head_step


with World(":memory:") as world:
    main = world.timeline("main")
    main.commit_step(
        0,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", canonical_name="Arthur")]),
        content_hash="seed",
    )

    route_a = main.branch(at_step=0, name="route_a")
    route_b = main.branch(at_step=0, name="route_b")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda args: advance(*args),
                [
                    (route_a.clone(), "bold", [1, 2, 3]),
                    (route_b.clone(), "cautious", [1, 2, 3]),
                ],
            )
        )

    print(results)  # [('route_a', 3), ('route_b', 3)]
    print(next(e for e in route_a.snapshot(at_step=3).entities if e.entity_id == "char_arthur").state)
    # {'mood': 'bold'}
    print(next(e for e in route_b.snapshot(at_step=3).entities if e.entity_id == "char_arthur").state)
    # {'mood': 'cautious'}
```

- Any `Timeline` handle can be passed to another thread or `asyncio` task; no context variable or mutable current-timeline state is involved.
- `tl.clone()` returns a new handle bound to the same `timeline_id`. Use it when a function should not retain the caller's object identity.
- Each `commit_step()` is atomic, and the SQLite store serializes writers with a reentrant connection lock. For a read-stage-commit sequence, use `with tl.step(step) as tx:` and stage mutations inside the block.
- Two tasks writing the same timeline still serialize at the store; they are not isolated transactions from each other's logical decisions. Give independent branches separate handles for parallel branch exploration.
- `tl.metadata` is a narrow key-value facade for toolkit watermarks. It is not a concurrency isolation boundary; use unique keys per worker.

---

## 9. Non-Linear Narrative Time and Flashbacks

`canonarc` distinguishes **discourse order** (`step: int`, the commit cursor) from **diegetic story order** (`story_time`, `chapter_id`, `scene_id`). A flashback advances `step` while describing an earlier moment in the story world.

```python
from canonarc import World, StepDelta, EpisodeInput
from canonarc.models import EdgeDelta, EntityDelta

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.commit_step(
        0,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    canonical_name="Arthur",
                    state={"mood": "wary"},
                ),
                EntityDelta(entity_id="char_merlin", canonical_name="Merlin"),
            ],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    state={"register": "formal"},
                )
            ],
        ),
        content_hash="seed",
    )

    tl.commit_step(
        40,
        delta=StepDelta(
            is_flashback=True,
            story_time="10 years earlier",
            chapter_id="ch_04",
            scene_id="flashback_citadel",
            entities=[
                # Existing Arthur is not overwritten by a flashback.
                EntityDelta(entity_id="char_arthur", state={"mood": "oathbound"}),
                # A flashback-only entity is still created.
                EntityDelta(entity_id="char_young_squire", canonical_name="Young Squire"),
            ],
            # Edges in a flashback delta are ignored.
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    state={"register": "ritual"},
                )
            ],
            episodes=[
                EpisodeInput(
                    summary="Young Arthur swore the Secret Citadel Oath.",
                    participants={"char_arthur": "actor"},
                    witnesses=["char_merlin"],
                )
            ],
        ),
        content_hash="flashback-40",
    )

    view = tl.snapshot(at_step=40, include_episodes=True)
    arthur = next(e for e in view.entities if e.entity_id == "char_arthur")
    edge = next(
        e
        for e in view.edges
        if e.source_id == "char_arthur" and e.target_id == "char_merlin"
    )
    episode = next(e for e in view.episodes if e.step == 40)

    print(arthur.state)                 # {'mood': 'wary'} -- not rewound
    print(edge.state)                   # {'register': 'formal'} -- flashback edge ignored
    print("char_young_squire" in {e.entity_id for e in view.entities})  # True
    print(episode.story_time, episode.chapter_id, episode.scene_id)
    # 10 years earlier ch_04 flashback_citadel
```

- `StepDelta.episodes` is typed as `list[EpisodeInput]`. `EpisodeInput` is the write-side payload: optional `episode_id`, `predicate`, `summary`, `participants`, `witnesses`, `location_id`, `story_time`, `chapter_id`, `scene_id`, `salience`, and `metadata`. `EpisodeRecord` is the read-side record; the write path assigns `episode_id` (when empty), `timeline_id`, and `step`, and the episode repository assigns `seq` for same-step ordering.
- `commit_step(..., episodes=[...])` is an alternative to embedding the same `EpisodeInput` objects in `delta.episodes`. Both paths go through the same write pipeline.
- Delta-level `story_time`, `chapter_id`, and `scene_id` act as fallbacks for an episode that does not set its own value. The stored episode metadata carries `_story_time`, `_chapter_id`, and `_scene_id`.
- With `is_flashback=True`, existing entity state is not overwritten or removed, and edges supplied in the flashback delta are dropped. Brand-new entities in the delta are still created; episodes and epistemic updates are committed normally.
- A flashback does **not** rewind the graph, delete later rows, or change `head_step` semantics. It is a write-time guard plus diegetic metadata, not a rollback.

---

## 10. CLI Timeline Inspection

The CLI opens a database, binds a timeline handle internally, and prints the read surface without a Python script:

```bash
# Render the timeline tree (with --json for machine-readable output)
canonarc tree saves/story.sqlite

# Inspect a point-in-time POV view
canonarc inspect saves/story.sqlite --timeline dark_pact_route --step 50 --pov char_arthur

# Compare two observers' beliefs on one timeline
canonarc epistemic-diff saves/story.sqlite char_arthur char_merlin \
  --timeline dark_pact_route --step 50

# Diff active graph state between two timelines; --step is required
canonarc diff saves/story.sqlite main dark_pact_route --step 50

# Trajectory for one subject (optional --type entity|edge|alias)
canonarc history saves/story.sqlite char_arthur --timeline dark_pact_route --type entity

# Series Bible export/import
canonarc export saves/story.sqlite saves/bible.json --timeline dark_pact_route --step 50
canonarc import saves/story.sqlite saves/bible.json --timeline dark_pact_route --step 50

# Continuity/localization verification, duplicate scan, and entity merge
canonarc verify saves/story.sqlite --timeline dark_pact_route --from-step 0 --to-step 50
canonarc duplicates saves/story.sqlite --timeline dark_pact_route --step 50
canonarc merge saves/story.sqlite char_arthur_duplicate char_arthur \
  --timeline dark_pact_route --step 50 --dry-run
```

The available subcommands are `tree`, `inspect`, `epistemic-diff`, `trace-gaps`, `diff`, `history`, `export`, `import`, `verify`, `duplicates`, and `merge`. Use `<command> --help` for the full option set; most read commands accept `--timeline` and `--step`, and most support `--json`.
