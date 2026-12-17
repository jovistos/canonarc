[← Previous: Chapter 4](ch04-change-events-and-causality.md) | [Book Home](index.md) | [Next: Chapter 6 →](ch06-epistemic-logic-1-knowledge-and-stale-worlds.md)

---

# Chapter 5: Branching Realities and Counterfactual Time

> *"At Scene 82, right before Arthur explodes at Merlin over the dragon prophecy, the game offers the player a choice: '[Confront Merlin in fury]' or '[Hold your tongue and trust him].' A naive save system either deep-copies the entire world on every choice—bloating memory across 50 save slots—or rewinds in place, erasing the original route forever."*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–4 (`World`, `Timeline`, `EntityInput`, `EdgeDelta`, `EntityDelta`, `EpisodeInput`, `StepDelta`).
> - **Learning Objectives:**
>   1. Fork alternate storylines in constant time without copying historical data (**zero-copy branching**).
>   2. Rewind mistakes atomically via `rollback_to()` and understand why **branch-conflict protection** prevents amputating child timelines.
>   3. Compare two divergent realities side by side using `world.diff_timelines()`.
>   4. Flatten a branched route into a standalone, portable save-slot file with `export_snapshot()`.
> - **Theoretical Concepts:** Linear History vs. Persistent Causal Trees; Zero-Copy Forking (Copy-on-Write); Atomic Rollback; Child-Branch Amputation Hazard; Counterfactual World Diffing; Save-Slot Snapshots.
> - **New `canonarc` API Unlocked:** `timeline.branch()` / `world.branch()`, `timeline.rollback_to()`, `TimelineBranchConflictError` (`canonarc.store`), `world.list_timelines()`, `world.delete_timeline()`, `world.diff_timelines()` (`TimelineDiff`), `timeline.export_snapshot()`.

---

## 5.1 The Problem: Shallow-Copy Corruption vs. Deep-Copy Bloat

Part I gave us one rich, linear storyline—`"main"`. In interactive fiction, RPGs, visual novels, and counterfactual simulations, players constantly undo choices, fork parallel routes, and keep dozens of save slots.

Watch what happens when you try to support branching save slots with plain Python dictionaries:

```python
import copy

# Route A at Step 50
route_a = {
    "arthur": {"mood": "calm", "trust_in_merlin": 0.8},
    "episodes": ["ep_arrival_1", "ep_council_10"],
}

# Failure 1 (Shallow-Copy Corruption): Forgetting deep copy links both routes to the same inner dicts!
route_b_shallow = dict(route_a)
route_b_shallow["arthur"]["mood"] = "furious"
assert route_a["arthur"]["mood"] == "furious"  # Route A was silently corrupted!

# Failure 2 (Deep-Copy Bloat): Copying everything avoids corruption,
# but 50 save slots x 5,000 events = 250,000 duplicated records in RAM/disk!
route_a["arthur"]["mood"] = "calm"
route_b_deep = copy.deepcopy(route_a)
route_b_deep["arthur"]["mood"] = "furious"
assert route_a["arthur"]["mood"] == "calm"
assert route_b_deep["arthur"]["mood"] == "furious"
```

Shallow copies silently corrupt earlier routes; deep copies duplicate the entire history of the kingdom every time a player clicks *"Quick Save"*. We need a way to fork a storyline instantaneously **without copying a single character, edge, or episode**.

---

## 5.2 Conceptual Foundations: Tree Trunks, Bookmarks, and Safe Rollbacks

Think of a **living oak tree**:

- The main trunk (`"main"`) grows upward from `step = 0` to `step = 50` and keeps growing to `step = 82`.
- When you call `peaceful = main.branch(at_step=50, name="peaceful_council")`, `canonarc` does **not** photocopy the trunk. It simply records **one tiny bookmark**: *"Branch `peaceful_council` sprouts from `main` at height 50."*
- When you read `peaceful_council` at Step 95, `canonarc` walks down `peaceful_council`'s own commits first, and then falls back to `main`'s shared trunk—strictly **clamped at Step 50**!
- That means anything committed on `"main"` *after* Step 50 (like Arthur's Step 82 fury!) lives higher up on `"main"`'s limb and is **completely invisible** to `"peaceful_council"`.

```mermaid
flowchart LR
    M0["main @ step 0\nArthur: calm"] --> M50["main @ step 50\n(Fork point)"]
    M50 --> M82["main @ step 82\nArthur: furious (ep_arg_82)"]
    M82 --> M95["main @ step 95"]
    M50 -. "branch(at_step=50)" .-> P50["peaceful_council @ fork=50"]
    P50 --> P60["peaceful_council @ step 60\nArthur: trusting"]
    P60 -. "rollback_to(50)" .-> P50R["peaceful_council @ step 50\n(Step 60 erased in <1ms)"]
```

> [!NOTE]
> **Foundations — Computer Science & Philosophy (Persistent Trees & Counterfactuals)**
> In computer science (popularized by Chris Okasaki's *Purely Functional Data Structures*, 1998, and made famous by Git's commit graph), sharing an immutable ancestor prefix while recording only new changes on a child branch is called **Copy-on-Write** (or structural sharing). In philosophy and AI planning, comparing two branches that share the exact same past up to a fork point is **counterfactual reasoning**: *"What would Camelot look like at Step 95 if Arthur had stayed calm at Step 82?"*

### The Branch Amputation Hazard

Now picture our oak tree again. Suppose `"peaceful_council"` sprouted from `"main"` at height `50`, and later you try to run `main.rollback_to(10)` (sawing off `"main"`'s trunk above height `10`).

What would happen to `"peaceful_council"`? You would **amputate the shared trunk** (`steps 11..50`) that `"peaceful_council"` depends on!

To stop accidental data corruption, `canonarc` raises `TimelineBranchConflictError` whenever a rollback would slice below a child's `fork_step`. You must either delete the child branch first (`world.delete_timeline("peaceful_council", cascade=True)`) or explicitly pass `force=True` if you truly intend to override the guard.

> [!IMPORTANT]
> **Conceptual Law 5.1 — Fork Isolation & Zero-Copy Inheritance**
> A child branch forked at `at_step = F` inherits all ancestor history at `step <= F` without copying data, shadows ancestor records if the child writes at `step <= F`, and **never** sees ancestor writes committed at `step > F`.

> [!IMPORTANT]
> **Conceptual Law 5.2 — Branch-Safe Rollback**
> `rollback_to(S)` atomically deletes every record owned by that timeline at `step > S`, leaving `step <= S` intact—and refuses (`TimelineBranchConflictError`) to roll a parent back past any child branch with `fork_step > S`.

---

## 5.3 Worked Pencil-and-Paper Trace

Suppose `"main"` starts at `step = 0` (`Arthur.mood = "calm"`), updates at `step = 50` (`mood = "tense"`), and explodes at `step = 82` (`mood = "furious"`). Now we fork `"peaceful_council"` from `"main"` at `at_step = 50` and commit `mood = "trusting"` on `"peaceful_council"` at `step = 60`:

| Query | Timeline | Visible Commits | Resulting `Arthur.mood` | `prior_state["mood"]` |
| :--- | :--- | :--- | :---: | :---: |
| Step 95 on `"main"` | `main` | `0 (calm)` $\to$ `50 (tense)` $\to$ `82 (furious)` | `"furious"` | `"tense"` *(step 50)* |
| Step 95 on `"peaceful_council"` | `peaceful_council` | `main:0` $\to$ `main:50` $\to$ `peaceful:60` | `"trusting"` | `"tense"` *(step 50)* |
| After `peaceful.rollback_to(50)` | `peaceful_council` | `main:0` $\to$ `main:50` *(step 60 deleted!)* | `"tense"` | `"calm"` *(step 0)* |

> **Pause & Predict:** Remember `"peaceful_council"` forked from `"main"` at `at_step = 50`. Does `main.rollback_to(50)` raise `TimelineBranchConflictError`? What about `main.rollback_to(49)`?
>
> <details>
> <summary>Check Answer</summary>
>
> - **`main.rollback_to(50)` SUCCEEDS!** It deletes only steps `> 50` (like Step 82 on `"main"`), leaving Steps `0..50` completely intact—so `"peaceful_council"` loses none of its inherited history.
> - **`main.rollback_to(49)` RAISES `TimelineBranchConflictError`!** Because `fork_step (50) > 49`, rolling back to 49 would delete Step 50 right out from under `"peaceful_council"`.
>
> </details>

---

## 5.4 Engineering It in `canonarc`: Branching, Rollback, Diffs & Save Slots

Let us run all five multiverse primitives—`branch()`, `rollback_to()`, `TimelineBranchConflictError`, `diff_timelines()`, and `export_snapshot()`—in one self-contained script:

```python
import tempfile
from pathlib import Path

from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput
from canonarc.store import TimelineBranchConflictError

with tempfile.TemporaryDirectory() as tmp, World(":memory:") as world:
    main = world.timeline("main")
    main.entities.register(
        EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}),
        step=0,
    )
    main.commit_step(50, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "tense"})]))
    main.commit_step(82, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "furious"})]))

    # 1. Zero-copy fork at Step 50 (before Step 82's explosion!)
    peaceful = main.branch(at_step=50, name="peaceful_council")
    peaceful.commit_step(60, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "trusting"})]))

    assert {t.timeline_id for t in world.list_timelines()} == {"main", "peaceful_council"}

    # 2. Counterfactual diff at Step 95: Arthur diverged between the two realities
    diff = world.diff_timelines("main", "peaceful_council", at_step=95)
    assert [c.subject_key for c in diff.changed] == ["char_arthur"]

    # 3. Instant rollback on the child branch (erases Step 60 in <1ms)
    deleted_rows = peaceful.rollback_to(50)
    assert deleted_rows >= 1
    ctx_after_rewind = peaceful.retrieve_context(95, RetrievalQuery(text="Arthur"))
    assert ctx_after_rewind.entities[0].state["mood"] == "tense"  # Back to Step 50!

    # 4. Branch-conflict protection: rolling 'main' back past fork_step=50 is blocked
    conflict_raised = False
    try:
        main.rollback_to(10)
    except TimelineBranchConflictError:
        conflict_raised = True
    assert conflict_raised

    # 5. Export 'peaceful_council' as a standalone, flattened save-slot file
    slot_path = Path(tmp) / "slot_01.sqlite"
    peaceful.export_snapshot(slot_path, at_step=95)

    # Open the exported save slot in a brand-new independent World!
    with World(slot_path) as loaded_save:
        slot_tl = loaded_save.timeline("main")  # Flattened onto 'main' inside the snapshot
        ctx = slot_tl.retrieve_context(95, RetrievalQuery(text="Arthur"))
        arthur = ctx.entities[0]
        assert arthur.state["mood"] == "tense"
        assert arthur.prior_state["mood"] == "calm"  # Trajectory preserved across export!

    # 6. Deleting the child branch unlocks rolling 'main' back to Step 10
    world.delete_timeline("peaceful_council", cascade=True)
    main.rollback_to(10)
    assert main.retrieve_context(95, RetrievalQuery(text="Arthur")).entities[0].state["mood"] == "calm"
```

### Ephemeral / Lookahead Branches (`ephemeral_branch`)

Sometimes an AI planner or simulation agent wants to test a speculative *"what if?"* move for one turn and immediately discard it—without leaving orphan timelines behind or paying embedding costs. `Timeline.ephemeral_branch(at_step, *, name_prefix="ephemeral", metadata=None)` is a context manager that forks a uniquely named branch and **unconditionally deletes it (`cascade=True`) on exit** (even if an exception occurs).

Combine `ephemeral_branch()` with `commit_step(..., skip_embeddings=True)` and `RetrievalQuery(..., skip_semantic_scoring=True)` for **zero-embedder-call lookahead**:

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    main = world.timeline("main")
    main.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}), step=0)

    with main.ephemeral_branch(at_step=0, name_prefix="lookahead") as sim:
        sim.commit_step(
            1,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "alarmed"})]),
            skip_embeddings=True,
            record_checkpoint=False,
        )
        ctx = sim.retrieve_context(
            2,
            RetrievalQuery(text="Arthur", skip_semantic_scoring=True),
        )
        assert ctx.entities[0].state["mood"] == "alarmed"

    # The ephemeral branch is automatically deleted on exit; 'main' is untouched
    assert [info.timeline_id for info in world.list_timelines()] == ["main"]
```

---

## 5.5 Design Trade-Offs: Live Branches vs. Flattened Save Snapshots

- **Use `timeline.branch()` inside one `World`** for persistent counterfactual routes, undo stacks, and branching visual-novel arcs—it takes **< 0.1 ms** and adds zero duplicated history.
- **Use `timeline.ephemeral_branch()`** (paired with `skip_embeddings=True` and `skip_semantic_scoring=True`) for short-lived speculative lookahead that needs full SQLite retrieval and must clean itself up automatically.
- **Use `timeline.overlay(at_step=...)` (`SnapshotOverlay`)** for ultra-fast, zero-SQL in-memory hypothetical rollouts (`overlay.fork().apply_delta(...)`) inside planners or game-theoretic search loops.
- **Use `timeline.export_snapshot(path, at_step=...)`** when a player clicks *"Export Save File"* to archive, email, or sync a single self-contained `.sqlite` file to cloud storage. The snapshot flattens the entire ancestor chain onto a fresh `"main"` timeline while preserving original step numbers, `prior_state` trajectories, and episodes.

---

## 5.6 Running Case Study: *The Chronicles of Camelot* (Part 5)

Let us answer the first cliffhanger from Chapter 4! We take Camelot's Step 82 dragon-prophecy confrontation on `"main"`, fork `"peaceful_council"` at Step 50, play out a diplomatic reconciliation on the alternate route, and compare the two Camelots at Step 95:

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityDelta, EntityInput

with World(":memory:") as world:
    main = world.timeline("main")

    # Shared Camelot trunk (Steps 0..50)
    main.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"mood": "calm"}),
        ],
        step=0,
    )
    main.commit_step(
        10,
        delta=StepDelta(
            edges=[EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"register": "Vi", "tone": "respectful"})]
        ),
    )

    # Fork BEFORE the Step 82 explosion
    peaceful = main.branch(at_step=50, name="peaceful_council")

    # Main Route (Step 82): Explosive argument
    main.commit_step(
        82,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "furious"}, caused_by_episode_id="ep_arg_82")],
            edges=[EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"register": "ti", "tone": "furious"}, caused_by_episode_id="ep_arg_82")],
            episodes=[
                EpisodeInput(
                    episode_id="ep_arg_82",
                    predicate="argument",
                    summary="Arthur confronted Merlin over the concealed dragon prophecy.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    salience=9.0,
                )
            ],
        ),
    )

    # Alternate Route (Step 82): Merlin confesses voluntarily; Arthur stays trusting
    peaceful.commit_step(
        82,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "grateful"}, caused_by_episode_id="ep_confess_82")],
            edges=[EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"register": "Vi", "tone": "trusting"}, caused_by_episode_id="ep_confess_82")],
            episodes=[
                EpisodeInput(
                    episode_id="ep_confess_82",
                    predicate="confession",
                    summary="Merlin voluntarily revealed the dragon prophecy to Arthur.",
                    participants={"char_merlin": "actor", "char_arthur": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    salience=9.0,
                )
            ],
        ),
    )

    # Compare both realities at Step 95
    diff = world.diff_timelines("main", "peaceful_council", at_step=95)
    changed_keys = sorted(c.subject_key for c in diff.changed)
    assert changed_keys == ["char_arthur", "char_arthur:stance->char_merlin"]

    ctx_main = main.retrieve_context(95, RetrievalQuery(text="Arthur and Merlin"))
    ctx_alt = peaceful.retrieve_context(95, RetrievalQuery(text="Arthur and Merlin"))
    assert [ep.episode_id for ep in ctx_main.episodes] == ["ep_arg_82"]
    assert [ep.episode_id for ep in ctx_alt.episodes] == ["ep_confess_82"]
    print("Diverged keys at Step 95:", changed_keys)
```

---

## 5.7 Chapter Summary & Core Laws

- **Conceptual Law 5.1 (Fork Isolation & Zero-Copy Inheritance):** `branch(at_step=F)` shares ancestor history at `step <= F` with zero copying and isolates the child from any later parent commits (`step > F`).
- **Conceptual Law 5.2 (Branch-Safe Rollback):** `rollback_to(S)` atomically erases steps `> S` and blocks with `TimelineBranchConflictError` if a child forked at `fork_step > S`.
- **Counterfactual Diffs & Portable Snapshots:** Use `world.diff_timelines()` to inspect exact state/edge divergence between routes, and `export_snapshot()` to flatten a branch into a standalone `.sqlite` save slot.

---

## 5.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-5-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 5.1 (Three-Generation Lineage):** Suppose `route_a` forks from `main` at `at_step=20`, and `route_a2` forks from `route_a` at `at_step=40`. `main` commits a change to `char_arthur` at `step=10` and `step=30`; `route_a` commits at `step=35` and `step=50`. Which revisions of `char_arthur` are visible to `route_a2` at `step=60`?
2. **Exercise 5.2 (Conflict Guard Boundaries):** Using the same tree (`route_a` forked at `20` from `main`, `route_a2` forked at `40` from `route_a`), which of these rollback calls succeed and which raise `TimelineBranchConflictError`?
   - `main.rollback_to(20)`
   - `main.rollback_to(19)`
   - `route_a.rollback_to(30)`
   - `route_a2.rollback_to(10)`
3. **Exercise 5.3 (AI Lookahead Tree):** Explain how an AI Game Master could simulate 3 candidate player outcomes from Step 40, score each resulting world state, pick the best branch, and clean up the rejected ones without polluting `"main"`.

### Tier B — Guided Coding Labs

4. **Exercise 5.4 (Three-Way Choice & Safe Cleanup):** Write a `:memory:` script that registers `char_arthur` (`mood="calm"`) at `step=0`, forks two sibling branches `"bold"` and `"cautious"` from `"main"` at `at_step=10`, commits different moods on each at `step=20`, verifies `world.diff_timelines("bold", "cautious", at_step=30)` detects `"char_arthur"`, deletes both branches, and confirms `main.rollback_to(5)` now succeeds.
5. **Exercise 5.5 (Snapshot Round-Trip):** Create a branch `"secret_ending"` from `"main"` at `at_step=10`, commit an `EpisodeInput(episode_id="ep_crown", ...)` and a mood change (`"calm"` $\to$ `"triumphant"`) at `step=20`, export a snapshot at `at_step=25` into a `tempfile.TemporaryDirectory()`, reopen it in a new `World`, and assert that `arthur.state["mood"] == "triumphant"`, `arthur.prior_state["mood"] == "calm"`, and `"ep_crown"` is present.

### Tier C — Open-Ended Design Challenge

6. **Exercise 5.6 (Visual-Novel Rewind Scrubber):** Design the timeline naming and cleanup policy for a visual novel where players can scroll backward 20 scenes, try a different dialogue option, and jump between 10 manual save slots without accumulating hundreds of orphaned temporary branches.

---

[← Previous: Chapter 4](ch04-change-events-and-causality.md) | [Book Home](index.md) | [Next: Chapter 6 →](ch06-epistemic-logic-1-knowledge-and-stale-worlds.md)
