[← Previous: Chapter 10](ch10-closing-the-neuro-symbolic-loop.md) | [Book Home](index.md) | [Next: Chapter 12 →](ch12-engineering-and-evaluating-at-scale.md)

---

# Chapter 11: Under the Hood — Pluggable Storage, Recursive Lineage SQL, and Resumable Checkpoints

> *"For ten chapters we forked zero-copy branches in under a millisecond, read `prior_state` trajectories without extra queries, searched thousands of episodes without spoilers, and rolled back turns atomically. A studio trying to rebuild this from separate graph, vector, and document servers discovers that shipping a 20 MB desktop RPG now requires three background daemons—and rolling back Save Slot 2 leaves the vector index out of sync with the graph!"*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–10 (all 6 tiers, branching, POV projection, episodic ranking, voice gating, and transactions).
> - **Learning Objectives:**
>   1. Explain why `canonarc` decouples `World(backend)` via the 7-repository `StorageBackend` protocol while shipping single-file **SQLite Schema v3** out of the box.
>   2. Trace the **3-stage Recursive Lineage + Window-Function CTE** row by row to see how zero-copy branching and `prior_state` trajectories resolve in one SQL pass.
>   3. Recover crashed or edited multi-hundred-chapter runs cleanly using `step_checkpoints` and `timeline.checkpoints.plan_resume()`.
>   4. Attach zero-overhead production telemetry via `BaseEngineHooks`.
> - **Theoretical Concepts:** Repository Abstraction (`StorageBackend`); Append-Only Revisions & Composite Branch Keys; Recursive Lineage CTE & `LEAD()` Window Functions; Bounded FTS5 Pre-Filtering; Causal Prefix Invalidation (`plan_resume`); Lifecycle Observability Hooks.
> - **New `canonarc` API Unlocked:** `StorageBackend`, `SQLiteStore`, `EpisodeQuery` (`canonarc.store`), `timeline.checkpoints` (`get`, `is_committed`, `last_step`, `list_all`, `plan_resume()`), `BaseEngineHooks` / `EngineHooks` (`canonarc.hooks`), `WorldPlugins(hooks=...)`.

---

## 11.1 The Problem: Multi-Database Desync and Interrupted Long Pipelines

Now that you have mastered *every* narrative, epistemic, and neuro-symbolic concept in Chapters 1–10, it is time to open the hood and ask: **how does all of this stay atomic, portable, and fast?**

Watch two classic infrastructure headaches that hit naive multi-store or non-checkpointed pipelines:

```python
# Headache 1 (Multi-Store Desync): Rolling back the graph store without rolling back the vector store
graph_store = {1: "calm", 2: "furious"}
vector_store = {1: "ep_arrival", 2: "ep_secret_clash"}
# Rewind graph to step 1, forgetting external vector store:
del graph_store[2]
assert 2 not in graph_store and 2 in vector_store  # Ghost vector from erased step!

# Headache 2 (Stale Causal Tail): A 4-chapter pipeline commits hashes [h1, h2, h3, h4].
# Later, Chapter 2 is edited (h2 -> h2_new). Skipping Chapters 3 and 4 just because they exist
# leaves Chapters 3 and 4 built on top of the OLD Chapter 2!
committed = {1: "h1", 2: "h2", 3: "h3", 4: "h4"}
desired = {1: "h1", 2: "h2_new", 3: "h3", 4: "h4"}
naive_pending = [s for s, h in desired.items() if committed.get(s) != h]
assert naive_pending == [2]  # BUG: Chapters 3 and 4 are causally invalidated and MUST re-run too!
```

We need **one atomic persistence boundary** for all 6 tiers—plus **causal checkpoint planning** so interrupted or edited pipelines never leave stale history behind.

---

## 11.2 Conceptual Foundations: One Backpack, Nine Tables, and One Recursive Query

### 1. One Backpack vs. Three Moving Trucks (`StorageBackend` & `SQLiteStore`)

`World(backend)` never writes raw SQL inside engine or epistemic logic. Instead, every read and write goes through the **`StorageBackend` protocol**—seven narrow, typed repositories inside an atomic `transaction()`:
`timelines`, `graph`, `epistemics`, `episodes`, `voice`, `checkpoints`, and `metadata`.

Out of the box, `SQLiteStore` packs all seven repositories into **one standard SQLite file (Schema v3, `PRAGMA foreign_keys = ON`)**—zero external servers, zero distributed rollback bugs, and instant save-file portability! Yet whenever you need a remote cloud database (like Postgres), you can plug a custom `StorageBackend` directly into `World(backend)` without touching your application code.

### 2. The 9 Tables of Schema v3 — Everything You Learned Maps 1-to-1!

Because you already know all 6 tiers from Chapters 1–10, every single table in `SQLiteStore` makes instant sense:

| # | SQLite Table | What It Stores | Chapter |
| :-: | :--- | :--- | :-: |
| 1 | `timelines` | Copy-on-Write branch tree (`timeline_id`, `parent_id`, `fork_step`) | Ch. 5 |
| 2 | `graph_revisions` | Append-only snapshots of entities, typed edges, and aliases (+ `is_tombstone`) | Chs. 2–4 |
| 3 | `voice_exemplars` | Vetted Tier 5 dialogue anchors (`PRIMARY KEY (timeline_id, exemplar_id)`) | Ch. 9 |
| 4 | `episodes` | Immutable N-ary Tier 6 plot events (`PRIMARY KEY (timeline_id, episode_id)`) | Chs. 4, 8 |
| 5–6 | `epistemic_states` + `epistemic_group_members` | Chains, $O(N)$ common-knowledge groups, `as_of_step` watermarks, and `believed_embedding` | Chs. 6–7 |
| 7 | `episodes_fts` | SQLite FTS5 full-text index kept in sync by triggers for bounded SQL pre-filtering | Ch. 8 |
| 8 | `store_metadata` | `embedder_id`, `embedding_dim`, and Series Bible sync hashes | Chs. 8, 12 |
| 9 | `step_checkpoints` | Lineage-aware `(timeline_id, step, content_hash, metadata_json)` for `plan_resume()` | Ch. 11 |

Notice two quiet superpowers in that schema:
- **Append-Only Revisions (`graph_revisions`):** Rows are *never* updated in place. That single choice makes `as_of_step` watermarks (Ch. 6) zero-duplication and turns `rollback_to(S)` (Ch. 5) into five indexed `DELETE ... WHERE timeline_id = ? AND step > ?` statements!
- **Composite Branch Primary Keys `(timeline_id, episode_id)` & `(timeline_id, exemplar_id)`:** Two divergent branches (`"main"` and `"peaceful_council"`) can independently commit `"ep_finale"` without ever colliding!

### 3. The "Aha!" Climax: Climbing the Family Tree & Stacking Polaroids (The Recursive CTE)

How does `SQLiteStore` resolve an entity's current state, its `prior_state`, its `prior_step`, and its `revision_count` across a multi-generation branching tree in **one single SQL query**?

Picture **climbing a family tree while collecting Polaroid snapshots**:
1. **Stage 1 (`lineage` — Climb & Clamp):** Start at the requested child timeline (`depth = 0`, ceiling = `cutoff_step`). Walk upward to each parent (`depth + 1`), clamping that parent's ceiling to `MIN(max_step, fork_step)` so post-fork parent commits are locked out!
2. **Stage 2 (`step_deduped` — Child Shadows Parent):** If both child (`depth = 0`) and parent (`depth = 1`) wrote a Polaroid for `char_arthur` at the *exact same step*, keep only the child's Polaroid (`step_rn = 1`) so the discarded parent row never contaminates history!
3. **Stage 3 (`ranked_revisions` — Top Polaroid + Peek Underneath with `LEAD()`):** Stack each entity's surviving Polaroids newest-first (`rn = 1` is current state). In the exact same pass, `COUNT(*)` computes `revision_count`, and **`LEAD(payload)` peeks at the Polaroid directly underneath** to populate `prior_state` and `prior_step`!

```mermaid
flowchart LR
    S1["Stage 1: lineage (WITH RECURSIVE)\nClimb child -> parent, clamping\nparent max_step = MIN(cutoff, fork_step)"] --> S2["Stage 2: step_deduped\nIf child & parent both wrote at step S,\nkeep closest branch (depth ASC)"]
    S2 --> S3["Stage 3: ranked_revisions\nROW_NUMBER() picks current state (rn=1)\nLEAD() peeks 1 card down for prior_state!"]
```

```sql
WITH RECURSIVE lineage(timeline_id, parent_id, max_step, depth) AS (
    SELECT timeline_id, parent_id, :cutoff_step, 0
    FROM timelines WHERE timeline_id = :timeline_id
    UNION ALL
    SELECT t.timeline_id, t.parent_id,
           MIN(COALESCE(l.max_step, t_child.fork_step), COALESCE(t_child.fork_step, l.max_step)),
           l.depth + 1
    FROM lineage l
    JOIN timelines t_child ON t_child.timeline_id = l.timeline_id
    JOIN timelines t       ON t.timeline_id = l.parent_id
    WHERE l.parent_id IS NOT NULL
),
step_deduped AS (
    SELECT r.*, l.depth,
           ROW_NUMBER() OVER (PARTITION BY r.record_type, r.subject_key, r.step
                              ORDER BY l.depth ASC, r.revision_id DESC) AS step_rn
    FROM graph_revisions r
    JOIN lineage l ON r.timeline_id = l.timeline_id
                  AND (l.max_step IS NULL OR r.step <= l.max_step)
),
ranked_revisions AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY record_type, subject_key ORDER BY depth ASC, step DESC, revision_id DESC) AS rn,
           COUNT(*)     OVER (PARTITION BY record_type, subject_key) AS revision_count,
           LEAD(payload) OVER (PARTITION BY record_type, subject_key ORDER BY depth ASC, step DESC, revision_id DESC) AS prior_payload,
           LEAD(step)    OVER (PARTITION BY record_type, subject_key ORDER BY depth ASC, step DESC, revision_id DESC) AS prior_step
    FROM step_deduped WHERE step_rn = 1
)
SELECT subject_key, step AS valid_from_step, payload, revision_count, prior_payload, prior_step
FROM ranked_revisions WHERE rn = 1 AND is_tombstone = 0;
```

> [!NOTE]
> **Foundations — Database Systems (SQL:1999 Recursive CTEs & Analytic Window Functions)**
> In 1999, the SQL standard added recursive `WITH RECURSIVE` queries (inspired by Datalog graph traversal) and later analytic window functions (`ROW_NUMBER`, `LEAD`, `COUNT OVER`). Combining them lets an embedded SQLite file execute both persistent DAG traversal and trajectory lookback in a single linear pass—while SQLite's built-in **FTS5** inverted index (`episodes_fts`) narrows thousands of episodes down to a bounded candidate pool before Python/NumPy ever scores a single vector!

### 4. Incremental Build System for Stories (`plan_resume`) & Telemetry (`BaseEngineHooks`)

Think of how build tools like `make` skip unchanged source files. Every `commit_step(..., content_hash=..., checkpoint_metadata=...)` writes a row in Table #9 (`step_checkpoints`). When you restart a crashed 500-chapter pipeline—or edit Chapter 118's source text—`timeline.checkpoints.plan_resume(step_hashes, apply_rollback=True)` compares your desired hashes against committed checkpoints:
- Chapters `1..117` match $\to$ **`reusable_steps`** (skipped!).
- Chapter `118` changed $\to$ **`first_stale_step`** (`stale_steps`).
- Chapters `119..141` depended on old Chapter 118 $\to$ **`invalidated_steps`**, rolled back atomically to Step `117`!
- Chapters `142..500` were never committed $\to$ **`missing_steps`**.

Meanwhile, subclassing **`BaseEngineHooks`** and passing `WorldPlugins(hooks=(MyHooks(),))` lets you log every commit, branch, rollback, voice rejection, consolidation, and merge cleanly without touching engine internals.

> [!IMPORTANT]
> **Conceptual Law 11.1 — Single-Pass Lineage & Trajectory Resolution**
> Ancestral `fork_step` clamping, same-step `depth` deduplication, and `LEAD()` window functions resolve active state, `prior_state`, `prior_step`, and `revision_count` in one SQL pass with zero copied ancestor data.

> [!IMPORTANT]
> **Conceptual Law 11.2 — Causal Prefix Invalidation (`plan_resume`)**
> Because narrative state is causally cumulative, changing the `content_hash` (or required metadata) at Step $K$ invalidates Step $K$ and every committed step $> K$ along that timeline while preserving Steps $< K$ as reusable.

---

## 11.3 Worked Pencil-and-Paper Trace

Suppose branch `alt` forked from `main` at `fork_step = 20`, and we query `alt` at `cutoff_step = 30` for `char_arthur` across 5 raw rows in `graph_revisions`:

| Raw Row | Timeline | Step | Payload | Stage 1 (`lineage` ceiling) | Stage 2 (`step_deduped`) | Stage 3 (`ranked_revisions`) |
| :-: | :--- | :-: | :--- | :--- | :--- | :--- |
| `rev 1` | `main` | `0` | `calm` | Keep (`0 <= 20`, `depth=1`) | `step_rn=1` (kept) | `rn=3` |
| `rev 2` | `main` | `20` | `suspicious` | Keep (`20 <= 20`, `depth=1`) | **`step_rn=2` (DROPPED!)** | — |
| `rev 3` | `main` | `25` | `furious` | **DROPPED (`25 > 20`)** | — | — |
| `rev 4` | `alt` | `20` | `trusting` | Keep (`20 <= 30`, `depth=0`) | `step_rn=1` (beats `rev 2`!) | `rn=2` $\to$ becomes **`prior_payload`**! |
| `rev 5` | `alt` | `28` | `resolute` | Keep (`28 <= 30`, `depth=0`) | `step_rn=1` (kept) | **`rn=1` (ACTIVE!)**, `prior_step=20`, `revision_count=3` |

> **Pause & Predict:** Look closely at `rev 2` (`main`, step 20) and `rev 4` (`alt`, step 20). What exact bug would appear in `arthur.prior_state` and `arthur.revision_count` if we skipped Stage 2 (`step_deduped`)?
>
> <details>
> <summary>Check Answer</summary>
>
> Without `step_deduped`, both `rev 4` (`alt@20`) and `rev 2` (`main@20`) would survive into Stage 3! `LEAD()` would see `rev 4` (`trusting`), and then `COUNT(*)` would falsely inflate `revision_count` from `3` to `4`—and if `alt` had NOT written at Step 28, `LEAD()` from `rev 4` would falsely report `main`'s overridden `"suspicious"` as `prior_state` instead of `"calm"` from Step 0!
>
> </details>

---

## 11.4 Engineering It in `canonarc`: Peeking Inside `SQLiteStore`, Hooks & `plan_resume`

### Example 1 — Verifying Zero-Copy Rows in `SQLiteStore` + Lifecycle `BaseEngineHooks`

```python
import sqlite3
import tempfile
from pathlib import Path

from canonarc import RetrievalQuery, StepDelta, World, WorldPlugins
from canonarc.hooks import BaseEngineHooks
from canonarc.models import EntityDelta, EntityInput


class TelemetryHooks(BaseEngineHooks):
    def __init__(self) -> None:
        self.events: list[str] = []

    def on_after_commit(self, step, timeline_id, committed_episodes, indexed_exemplars):
        self.events.append(f"commit:{timeline_id}@{step}")

    def on_branch(self, timeline_info):
        self.events.append(f"branch:{timeline_info.timeline_id}@{timeline_info.fork_step}")

    def on_rollback(self, step, timeline_id, deleted_count):
        self.events.append(f"rollback:{timeline_id}->{step}")


hooks = TelemetryHooks()
with tempfile.TemporaryDirectory() as tmp:
    db_path = Path(tmp) / "under_the_hood.sqlite"

    with World(db_path, plugins=WorldPlugins(hooks=(hooks,))) as world:
        main = world.timeline("main")
        main.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}), step=0)
        main.commit_step(20, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "suspicious"})]))

        alt = main.branch(at_step=20, name="alt")
        alt.commit_step(20, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "trusting"})]))
        alt.commit_step(28, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "resolute"})]))

        ctx = alt.retrieve_context(30, RetrievalQuery(text="Arthur"))
        arthur = ctx.entities[0]
        assert arthur.state["mood"] == "resolute"
        assert arthur.prior_state["mood"] == "trusting" and arthur.prior_step == 20
        assert arthur.revision_count == 3  # main@20 was deduplicated cleanly!

    # Peek directly at the raw SQLite file to verify zero-copy storage!
    with sqlite3.connect(db_path) as conn:
        alt_rows = conn.execute("SELECT step FROM graph_revisions WHERE timeline_id = 'alt' ORDER BY step ASC").fetchall()
        assert [r[0] for r in alt_rows] == [20, 28]  # Zero pre-fork rows copied from 'main'!

    assert "branch:alt@20" in hooks.events
    assert "commit:alt@28" in hooks.events
```

### Example 2 — Crash & Mid-Book Edit Recovery (`timeline.checkpoints.plan_resume`)

```python
import hashlib

from canonarc import StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)

    hashes = {s: hashlib.sha256(f"chapter-{s}".encode()).hexdigest() for s in range(1, 6)}

    # Simulate a pipeline that committed Chapters 1..4 before crashing prior to Chapter 5
    for s in range(1, 5):
        tl.commit_step(
            s,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"chapter": s})]),
            content_hash=hashes[s],
            checkpoint_metadata={"model": "extract-v1"},
        )

    # Now suppose the editor ALSO revised Chapter 3's prose before restarting!
    revised = dict(hashes)
    revised[3] = hashlib.sha256(b"chapter-3-revised").hexdigest()
    desired_steps = [(s, revised[s]) for s in range(1, 6)]

    # 1. Dry-run plan: Chapters 1-2 reusable, 3 stale, 4 causally invalidated, 5 missing!
    dry = tl.checkpoints.plan_resume(desired_steps, metadata_match={"model": "extract-v1"})
    assert dry.reusable_steps == [1, 2]
    assert dry.stale_steps == [3]
    assert dry.invalidated_steps == [4]
    assert dry.missing_steps == [5]
    assert dry.pending_steps == [3, 4, 5]
    assert dry.rollback_to_step == 2

    # 2. Apply atomic rollback so we can resume cleanly from Chapter 3
    applied = tl.checkpoints.plan_resume(
        desired_steps,
        metadata_match={"model": "extract-v1"},
        apply_rollback=True,
    )
    assert applied.rollback_applied is True
    assert tl.checkpoints.last_step() == 2
```

---

## 11.5 Design Trade-Offs: Embedded `SQLiteStore` vs. Custom Remote `StorageBackend`

- **Stay on built-in `SQLiteStore`** for desktop/mobile games, localization CLIs, local evaluation harnesses, and single-node servers up to tens of thousands of steps (sub-millisecond branching, zero infra ops, portable single-file saves).
- **Implement a custom `StorageBackend`** (passing it to `World(my_backend)`) when you need horizontally scaled multi-region web servers sharing one remote Postgres or cloud database—see [Extending `canonarc`](../extending-canonarc.md) for the exact 7-repository contract and optional capability protocols (`WatermarkedGraphRepo`, `SnapshotExportableRepo`, `ReindexableRepo`).

---

## 11.6 Running Case Study: *The Chronicles of Camelot* (Part 11)

Let us wire Camelot's 4-chapter Act I run with SHA-256 checkpoints and `BaseEngineHooks` telemetry, simulate a mid-act rewrite of Chapter 2, and confirm `plan_resume(apply_rollback=True)` rewinds cleanly while firing `on_rollback`:

```python
import hashlib

from canonarc import StepDelta, World, WorldPlugins
from canonarc.hooks import BaseEngineHooks
from canonarc.models import EntityDelta, EntityInput


class CamelotTelemetry(BaseEngineHooks):
    def __init__(self) -> None:
        self.rollbacks: list[int] = []

    def on_rollback(self, step, timeline_id, deleted_count):
        self.rollbacks.append(step)


telemetry = CamelotTelemetry()
with World(":memory:", plugins=WorldPlugins(hooks=(telemetry,))) as world:
    camelot = world.timeline("main")
    camelot.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)

    act_hashes = {s: hashlib.sha256(f"camelot-ch-{s}".encode()).hexdigest() for s in range(1, 5)}
    for s in range(1, 5):
        camelot.commit_step(
            s,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"act1_ch": s})]),
            content_hash=act_hashes[s],
        )

    # Rewrite Chapter 2 and recover causally
    act_hashes[2] = hashlib.sha256(b"camelot-ch-2-director-cut").hexdigest()
    plan = camelot.checkpoints.plan_resume(
        [(s, act_hashes[s]) for s in range(1, 5)],
        apply_rollback=True,
    )
    assert plan.reusable_steps == [1]
    assert plan.pending_steps == [2, 3, 4]
    assert telemetry.rollbacks == [1]
    print("Camelot recovered cleanly to Step", camelot.checkpoints.last_step(), "— ready to rerun:", plan.pending_steps)
```

---

## 11.7 Chapter Summary & Core Laws

- **One Backpack, Pluggable by Design:** `World(backend)` uses 7 typed `StorageBackend` repositories; `SQLiteStore` (Schema v3) packs all 9 tables into one zero-server `.sqlite` file.
- **Conceptual Law 11.1 (Single-Pass Lineage & Trajectory Resolution):** Ancestral `fork_step` clamping, same-step `depth` deduplication, and `LEAD()` window functions resolve active state and `prior_state` trajectories in one SQL pass with zero copied ancestor data.
- **Conceptual Law 11.2 (Causal Prefix Invalidation):** Editing Step $K$'s `content_hash` invalidates Steps $\ge K$ while keeping Steps $< K$ reusable via `timeline.checkpoints.plan_resume(apply_rollback=True)`.
- **Zero-Invasion Observability:** Subclass `BaseEngineHooks` via `WorldPlugins(hooks=...)` for commit, branch, rollback, gate-rejection, and merge telemetry.

---

## 11.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-11-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 11.1 (CTE Tombstone Trace):** Suppose `item_goblet` was created on `main` at `step=0` (`is_tombstone=0`), and branch `alt` (forked at `step=10`) tombstoned it at `step=15` (`is_tombstone=1`). In Stage 3 of the recursive CTE (`WHERE rn = 1 AND is_tombstone = 0`), why does `item_goblet` disappear on `alt` at `step=20`, yet remain visible on `main` at `step=20`?
2. **Exercise 11.2 (`plan_resume` Classification):** A timeline has committed Steps `1..4` with hashes `[A, B, C, D]`. You call `plan_resume([(1, "A"), (2, "B_edited"), (3, "C"), (4, "D"), (5, "E")])`. List the exact step numbers in `reusable_steps`, `stale_steps`, `invalidated_steps`, `missing_steps`, and `rollback_to_step`.
3. **Exercise 11.3 (Composite Primary Keys):** Why does `episodes` use `PRIMARY KEY (timeline_id, episode_id)` instead of `PRIMARY KEY (episode_id)`?

### Tier B — Guided Coding Labs

4. **Exercise 11.4 (Lifecycle Telemetry Hook):** Subclass `BaseEngineHooks` to count `on_after_commit`, `on_branch`, and `on_rollback` calls. Create a `World(":memory:", plugins=WorldPlugins(hooks=(counter,)))`, register `char_arthur` at Step 0, commit 2 steps on `"main"`, fork `"alt"` at Step 1, commit 1 step on `"alt"`, and roll `"alt"` back to Step 1. Assert `commits == 4` (including `register()`), `branches == 1`, and `rollbacks == 1`.
5. **Exercise 11.5 (Model-Upgrade Resumable Pipeline):** Commit Steps `1..3` with `content_hash=f"h{s}"` and `checkpoint_metadata={"prompt_v": 1}`. Then call `plan_resume([(1, "h1"), (2, "h2"), (3, "h3")], metadata_match={"prompt_v": 2}, apply_rollback=True)` and assert `reusable_steps == []`, `stale_steps == [1, 2, 3]`, `pending_steps == [1, 2, 3]`, and `tl.checkpoints.last_step() is None` (rolled back to 0!).

### Tier C — Open-Ended Design Challenge

6. **Exercise 11.6 (Designing a Postgres `StorageBackend`):** If you were porting `SQLiteStore` to Postgres + `pgvector`, which of the 7 repository protocols would need `WITH RECURSIVE` lineage queries, and how would you replace SQLite's `episodes_fts` virtual table?

---

[← Previous: Chapter 10](ch10-closing-the-neuro-symbolic-loop.md) | [Book Home](index.md) | [Next: Chapter 12 →](ch12-engineering-and-evaluating-at-scale.md)
