[← Previous: Chapter 3](ch03-asymmetric-social-multigraph.md) | [Book Home](index.md) | [Next: Chapter 5 →](ch05-branching-realities-and-counterfactual-time.md)

---

# Chapter 4: Change, Events, and Causal Provenance

> *"At Scene 82, Arthur learns Merlin hid the dragon prophecy and explodes in fury. Eight scenes later, before the court enters, Arthur takes a slow breath and composes himself (`mood = 'calm'`). When Scene 95 begins, a state-only memory sees `mood: calm`—with zero memory that Arthur was furious moments ago, and zero memory of the prophecy that broke their trust. Worse, when Scene 96 flashes back ten years to naive young Arthur, the naive system overwrites present-day King Arthur's mood!"*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–3 (`World`, `Timeline`, `EntityInput`, `AliasRecord`, `EdgeDelta`, `StepDelta`, `RetrievalQuery`).
> - **Learning Objectives:**
>   1. Diagnose **Markovian state-reset amnesia** and explain how windowed trajectories (`prior_state`, `prior_step`, `revision_count`) fix it.
>   2. Separate **current state** (Tiers 1–3) from **N-ary plot events** (Tier 6 `EpisodeInput` / `EpisodeRecord`).
>   3. Connect state changes to their causes via `caused_by_episode_id` and `reason`, and observe **causal provenance pinning**.
>   4. Retire vanished entities or closed edges with **tombstones** (`remove=True`) and ingest non-linear **flashbacks** safely (`is_flashback=True`).
> - **Theoretical Concepts:** Markovian Amnesia; Semantic vs. Episodic Memory (Tulving); Windowed State Trajectories; N-ary Events; Causal Provenance Pinning; Resolve-on-Write Merging; Tombstones; Flashback Isolation.
> - **New `canonarc` API Unlocked:** `EntityDelta` (`merge_state`, `remove`), `EpisodeInput`, `EpisodeRecord`, `StepDelta` (`entities`, `episodes`, `is_flashback`, `story_time`), trajectory fields (`prior_state`, `prior_step`, `revision_count`), `caused_by_episode_id`, `reason`, `timeline.get_history()`.

---

## 4.1 The Problem: Markovian Amnesia and Flashback Clobbering

Chapters 2 and 3 gave us a rich snapshot of a single moment in time: who is in Camelot and how they feel about one another. But stories do not sit still—moods flare and cool, swords change hands, and chapters jump backward into flashbacks.

Watch what happens when you update a naive Python state dictionary in place:

```python
# Naive in-place state store: overwrites old values and loses all history
naive_state = {"char_arthur": {"mood": "calm", "location_id": "loc_council_chamber"}}

# Scene 82: Arthur discovers the hidden prophecy and becomes furious
naive_state["char_arthur"]["mood"] = "furious"

# Scene 90: Arthur regains composure before the court enters
naive_state["char_arthur"]["mood"] = "calm"

# Failure 1 (Markovian Amnesia): Looking at Scene 95, Arthur looks identical to Scene 0!
# The store forgot he was furious at Scene 82—and forgot WHY.
assert naive_state["char_arthur"]["mood"] == "calm"

# Failure 2 (Flashback Clobbering): Scene 96 flashes back 10 years to teenage Arthur.
naive_state["char_arthur"]["mood"] = "naive"
# Present-day King Arthur is now stuck as 'naive'!
assert naive_state["char_arthur"]["mood"] == "naive"
```

Overwriting state in place creates two crippling illusions:
1. **Markovian Amnesia:** When a state returns to its baseline (`"furious"` $\to$ `"calm"`), a state-only store erases the emotional arc *and* forgets the plot event that triggered it.
2. **Flashback Clobbering:** Because the store has no concept of non-linear storytelling, reading a childhood flashback overwrites the character's present-day state.

---

## 4.2 Conceptual Foundations: Speedometers, Dashcams, and Flashback Shields

Think of driving a car:
- **Current State (`state`)** is your **speedometer** right now: `0 mph` (`mood: "calm"`).
- **Windowed Trajectory (`prior_state`, `prior_step`, `revision_count`)** is knowing that **two seconds ago you were going `85 mph`** (`was: "furious" at step 82`). That single difference tells you whether the car was parked all afternoon or just slammed on the brakes!
- **Episodic Memory (`EpisodeInput` / `EpisodeRecord`)** is the **dashcam clip** explaining *why* you braked: *"Arthur confronted Merlin over the concealed dragon prophecy in the council chamber."*

```mermaid
flowchart LR
    EP["Tier 6 Episode (Dashcam)\nep_arg_82 @ step 82\n'Arthur confronted Merlin\nover the dragon prophecy'"]
    E82["Arthur @ step 82\nmood = furious\ncaused_by = ep_arg_82"]
    E90["Arthur @ step 90\nmood = calm\nprior_state = {mood: furious}\nprior_step = 82"]
    FB["Flashback @ step 92\nis_flashback = True\nstory_time = '10 Years Earlier'\n(Episode saved; Arthur stays calm!)"]

    EP -->|"caused_by_episode_id"| E82
    E82 -->|"next revision"| E90
    E90 -.->|"protected by flashback shield"| FB
```

> [!NOTE]
> **Foundations — Cognitive Psychology (Tulving's Semantic vs. Episodic Memory, 1972)**
> Cognitive psychologist Endel Tulving discovered that human long-term memory splits into two distinct systems:
> - **Semantic memory** stores *what is currently true* ("Arthur is King; his mood is calm; he holds formal respect toward Merlin").
> - **Episodic memory** stores *autobiographical events anchored in time and place* ("At Step 82 in the Council Chamber, Arthur confronted Merlin over the prophecy").
>
> `canonarc` mirrors this exact split: Tiers 1–3 hold **current semantic state**, while Tier 6 holds the **immutable episodic event ledger**, linked together by `caused_by_episode_id`.

### Why Plot Events Are N-ary Records (Not Binary Edges)

A directed edge (Chapter 3) connects **two** entities (`source -> target`). Real plot events often involve **three or more** entities at once plus a setting:
- *"Arthur (`giver`) handed Excalibur (`instrument`) to Guinevere (`recipient`) in the Council Chamber (`location_id`) while Merlin (`witness`) watched."*

An `EpisodeInput` captures the whole event in one immutable record:
- `episode_id`: Unique event ID (e.g., `"ep_arg_82"`).
- `predicate`: Short event category (`"argument"`, `"oath"`, `"betrayal"`, `"item_transfer"`).
- `summary`: Plain-English description of what happened.
- `participants`: Dictionary mapping `entity_id -> semantic role` (`{"char_arthur": "actor", "char_merlin": "target"}`).
- `witnesses`: List of entity IDs who directly observed the event (crucial for Part II!).
- `salience`: Importance score from `0.0` (routine small talk) to `10.0` (kingdom-shaking climax).

### Merging, Tombstones, and the Flashback Shield

Three small write-time mechanics make evolving state effortless:
1. **Merge-by-Default (`merge_state=True`):** Committing `EntityDelta(entity_id="char_arthur", state={"mood": "furious"})` merges `"mood"` into Arthur's existing state *without* wiping his `"location_id"`. Pass `merge_state=False` only if you want to replace the entire state dict cleanly.
2. **Tombstones (`remove=True`):** Never delete history in place! To destroy an item or close a `holds` edge when Excalibur changes hands, commit `EntityDelta(..., remove=True)` or `EdgeDelta(..., remove=True)`. That stamps an append-only **tombstone** at the current step—hiding the record from future steps while keeping its pre-deletion history intact for earlier queries.
3. **The Flashback Shield (`StepDelta(is_flashback=True, story_time=...)`):** When you ingest a flashback scene, `is_flashback=True` **skips** all edges and all mutations to already-existing entities so present-day moods and stances are never clobbered—while still indexing the flashback's `EpisodeInput` (and any brand-new flashback-only characters) so present-day characters can recall it later!

> [!IMPORTANT]
> **Conceptual Law 4.1 — Causal Provenance Pinning**
> Whenever an active entity or edge in a scene points to an episode via `caused_by_episode_id`, `canonarc` automatically **pins** that episode into `StepContext.episodes`—ensuring the storyteller always knows *why* a character holds their current mood or stance.

---

## 4.3 Worked Pencil-and-Paper Trace

Trace `char_arthur`'s record across five steps:

| Step | Commit | Resulting `state` | `prior_state` | `prior_step` | `revision_count` |
| :-: | :--- | :--- | :--- | :-: | :-: |
| `0` | Register `mood="calm"`, `location_id="loc_courtyard"` | `{mood: calm, location_id: loc_courtyard}` | `None` | `None` | `1` |
| `10` | `EntityDelta(state={"location_id": "loc_council_chamber"})` | `{mood: calm, location_id: loc_council_chamber}` | `{mood: calm, location_id: loc_courtyard}` | `0` | `2` |
| `82` | `EntityDelta(state={"mood": "furious"}, caused_by_episode_id="ep_arg_82")` | `{mood: furious, location_id: loc_council_chamber}` | `{mood: calm, location_id: loc_council_chamber}` | `10` | `3` |
| `90` | `EntityDelta(state={"mood": "calm"}, reason="Regained composure")` | `{mood: calm, location_id: loc_council_chamber}` | `{mood: furious, location_id: loc_council_chamber}` | `82` | `4` |
| `92` | `StepDelta(is_flashback=True, entities=[EntityDelta(state={"mood": "naive"})], episodes=[ep_oath])` | **Unchanged!** `{mood: calm, location_id: loc_council_chamber}` | `{mood: furious, location_id: loc_council_chamber}` | `82` | `4` *(skipped!)* |

> **Pause & Predict:** At `step=90`, Arthur's entity state resets to `mood="calm"` without a `caused_by_episode_id`. Meanwhile, his `stance` edge `char_arthur -> char_merlin` from `step=82` *still* carries `caused_by_episode_id="ep_arg_82"`. When we retrieve context for Arthur and Merlin at `step=95`, will `ep_arg_82` still be pinned into `ctx.episodes`?
>
> <details>
> <summary>Check Answer</summary>
>
> **Yes!** Causal provenance pinning inspects **both** active entities (`ctx.entities`) **and** active edges (`ctx.active_edges`). Because Arthur's edge toward Merlin still points to `ep_arg_82`, the episode remains pinned so the storyteller remembers the unresolved rift!
>
> </details>

---

## 4.4 Engineering It in `canonarc`: Deltas, Trajectories, Episodes & Flashbacks

Let us run the entire emotional arc—argument, composure recovery, flashback shield, history inspection, and tombstone removal—in one self-contained `:memory:` script:

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")

    # 1. Seed Arthur, Merlin, and a ceremonial goblet at step=0
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm", "location_id": "loc_council_chamber"}),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"mood": "calm", "location_id": "loc_council_chamber"}),
            EntityInput(entity_id="item_goblet", kind="item", canonical_name="Silver Goblet"),
        ],
        step=0,
    )

    # 2. Step 82: Secret argument changes Arthur's mood + stance AND links both to ep_arg_82
    tl.commit_step(
        82,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "furious"},  # merge_state=True keeps location_id intact!
                    caused_by_episode_id="ep_arg_82",
                    reason="Merlin concealed the dragon prophecy",
                ),
                # Arthur smashes the silver goblet in anger -> tombstone removes it from future steps
                EntityDelta(entity_id="item_goblet", remove=True),
            ],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "ti", "tone": "furious"},
                    caused_by_episode_id="ep_arg_82",
                    reason="Concealed the dragon prophecy",
                )
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_arg_82",
                    predicate="argument",
                    summary="Arthur confronted Merlin over the concealed dragon prophecy in the council chamber.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    location_id="loc_council_chamber",
                    salience=9.0,
                )
            ],
        ),
    )

    # 3. Step 90: Arthur cools down (trajectory preserves Step 82!)
    tl.commit_step(
        90,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "calm"},
                    reason="Regained composure before the court assembled",
                )
            ]
        ),
    )

    # 4. Step 92: Flashback to 10 years earlier (is_flashback=True protects present-day Arthur!)
    tl.commit_step(
        92,
        delta=StepDelta(
            is_flashback=True,
            story_time="10 Years Earlier",
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "naive"})],
            episodes=[
                EpisodeInput(
                    episode_id="ep_citadel_oath",
                    predicate="oath",
                    summary="Young Arthur swore the Secret Citadel Oath before Merlin.",
                    participants={"char_arthur": "actor", "char_merlin": "witness"},
                    witnesses=["char_arthur", "char_merlin"],
                    salience=8.5,
                )
            ],
        ),
    )

    # 5. Inspect Step 95: Arthur is calm (NOT naive!), remembers being furious at Step 82,
    #    recalls BOTH episodes, and the smashed goblet is gone!
    ctx = tl.retrieve_context(95, RetrievalQuery(text="Arthur faced Merlin over the Silver Goblet."))
    arthur = next(e for e in ctx.entities if e.entity_id == "char_arthur")

    assert arthur.state["mood"] == "calm"
    assert arthur.state["location_id"] == "loc_council_chamber"  # Preserved by merge_state=True
    assert arthur.prior_state["mood"] == "furious"               # No Markovian amnesia!
    assert arthur.prior_step == 82
    assert arthur.revision_count == 3                            # Steps 0, 82, 90 (flashback 92 skipped)

    assert "item_goblet" not in {e.entity_id for e in ctx.entities}  # Tombstoned at step 82!
    # Yet the goblet STILL exists if we query Step 50 (before it was smashed):
    past_ctx = tl.retrieve_context(50, RetrievalQuery(text="Silver Goblet"))
    assert "item_goblet" in {e.entity_id for e in past_ctx.entities}

    episode_ids = {ep.episode_id for ep in ctx.episodes}
    assert {"ep_arg_82", "ep_citadel_oath"}.issubset(episode_ids)

    # Full revision audit trail for Arthur
    history = tl.get_history("char_arthur")
    assert [entry.valid_from_step for entry in history] == [0, 82, 90]
```

---

## 4.5 Design Trade-Offs: Resolve-on-Write vs. Replay-on-Read

When you commit `EntityDelta(state={"mood": "calm"})` at Step 90, `canonarc` fetches Arthur's previous state, merges the patch, and saves the **complete merged state dictionary** at Step 90. This pattern is called **Resolve-on-Write**.

- **The alternative (Replay-on-Read):** Store only tiny raw patches (`+mood=calm`) and replay every patch from Step 0 to Step 90 every time you read Arthur.
- **Why `canonarc` chooses Resolve-on-Write:** Stories run for hundreds or thousands of steps, and reads happen on *every* turn. Resolve-on-Write keeps reads fast and constant-time—whether Arthur has been updated 3 times or 3,000 times—while still keeping every historical snapshot immutable for time travel!

---

## 4.6 Running Case Study: *The Chronicles of Camelot* (Part 4 — Part I Finale)

Let us combine everything from **Part I (Chapters 1–4)** into one complete, living Camelot simulation—and witness the exact problem that will launch **Part II**:

```python
from canonarc import AliasRecord, EpisodeInput, RetrievalQuery, StepCoordinates, StepDelta, World
from canonarc.models import EdgeDelta, EntityDelta, EntityInput

with World(":memory:") as world:
    camelot = world.timeline("main")

    # Ch. 2: Seed Camelot's cast, exonyms, and epithets at step=0
    camelot.entities.register(
        EntityInput(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"target_name": "Artur", "gender": "M", "title": "King"},
            state={"mood": "calm", "location_id": "loc_council_chamber"},
        ),
        step=0,
    )
    camelot.entities.register(
        EntityInput(
            entity_id="char_merlin",
            canonical_name="Merlin",
            base_attributes={"target_name": "Merlin", "gender": "M", "title": "Court Wizard"},
            state={"mood": "calm", "location_id": "loc_council_chamber"},
        ),
        aliases=[AliasRecord(alias="the old wizard", entity_id="char_merlin", kind="epithet")],
        step=0,
    )
    camelot.entities.register(
        EntityInput(
            entity_id="char_mordred",
            canonical_name="Mordred",
            base_attributes={"target_name": "Mordred", "gender": "M", "title": "Knight"},
            state={"mood": "watchful", "location_id": "loc_courtyard"},
        ),
        step=0,
    )

    # Ch. 3: Establish asymmetric social multigraph at step=10
    camelot.commit_step(
        10,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"register": "Vi", "tone": "respectful"}),
                EdgeDelta(source_id="char_merlin", target_id="char_arthur", relation_type="stance", state={"register": "Vi", "tone": "paternal"}),
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="stance", state={"register": "ti", "tone": "hostile"}),
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="facade", state={"register": "Vi", "tone": "devoted"}),
            ]
        ),
    )

    # Ch. 4: Secret Step 82 argument (Mordred is OUTSIDE in loc_courtyard!)
    camelot.commit_step(
        82,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "furious"},
                    caused_by_episode_id="ep_arg_82",
                    reason="Merlin concealed the dragon prophecy",
                )
            ],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "ti", "tone": "furious"},
                    caused_by_episode_id="ep_arg_82",
                    reason="Concealed the dragon prophecy",
                )
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_arg_82",
                    predicate="argument",
                    summary="Arthur confronted Merlin over the concealed dragon prophecy in the council chamber.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    location_id="loc_council_chamber",
                    salience=9.0,
                )
            ],
        ),
    )

    # Step 90: Arthur cools down; Mordred enters the Council Chamber
    camelot.commit_step(
        90,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="char_arthur", state={"mood": "calm"}, reason="Composed before court"),
                EntityDelta(entity_id="char_mordred", state={"location_id": "loc_council_chamber"}),
            ]
        ),
    )

    # Query Step 95: Look at what our Part I omniscient world returns!
    ctx = camelot.retrieve_context(
        95,
        RetrievalQuery(text="Arthur greeted the old wizard as Mordred bowed."),
        coordinates=StepCoordinates(story_time="Autumn, Year 1 — Dusk", chapter_id="ch_05"),
    )

    arthur = next(e for e in ctx.entities if e.entity_id == "char_arthur")
    assert arthur.state["mood"] == "calm" and arthur.prior_state["mood"] == "furious"
    assert any(ep.episode_id == "ep_arg_82" for ep in ctx.episodes)
    print("Part I complete! Arthur mood:", arthur.state["mood"], "(was:", arthur.prior_state["mood"], "at step", arthur.prior_step, ")")
```

### Cliffhanger — Look Closely at What Just Happened!

Everything in Part I works beautifully from an **omniscient author's** point of view.
Now ask yourself two dangerous questions:
1. *"What if the player wants to rewind Step 82 and explore an alternate timeline where Arthur never lost his temper—without losing the original storyline?"*
2. *"Look at `ctx.episodes` at Step 95: `ep_arg_82` is sitting right there in the context—even though **Mordred was outside in the courtyard**! If we hand this omniscient `ctx` to an LLM playing Mordred, Mordred will immediately metagame Arthur's secret dragon prophecy!"*

Those exact two questions are what **Part II — Multiverses and Computational Theory of Mind** will solve.

---

## 4.7 Chapter Summary & Core Laws

- **Defeat Markovian amnesia:** Windowed trajectory fields (`prior_state`, `prior_step`, `revision_count`) automatically accompany every `EntityRecord` and `DirectedEdgeRecord`, so cooling from `"furious"` to `"calm"` never erases the emotional arc.
- **Separate semantic state from episodic history:** Store current attributes in Tiers 1–3 and N-ary plot events in Tier 6 (`EpisodeInput`), linked via `caused_by_episode_id` and `reason`.
- **Conceptual Law 4.1 (Causal Provenance Pinning):** Active entities or edges pointing to `caused_by_episode_id` automatically pin that episode into `StepContext.episodes`.
- **Safe deletion & non-linear time:** Use `remove=True` tombstones to retire entities/edges without corrupting earlier steps, and `StepDelta(is_flashback=True, story_time=...)` to record flashbacks without clobbering present-day state.

---

## 4.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-4-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 4.1 (Decomposing a Scene into Tiers):** Read this paragraph: *"In the Armory, Queen Guinevere handed Excalibur to Sir Lancelot and whispered that she trusted him with Camelot's fate. Lancelot felt determined."* List which pieces belong in **Tier 1** (`base_attributes`), **Tier 2** (`EdgeDelta`), **Tier 3** (`EntityDelta`), and **Tier 6** (`EpisodeInput`).
2. **Exercise 4.2 (`merge_state=True` vs. `merge_state=False`):** Suppose `char_arthur` has `state = {"mood": "calm", "location_id": "loc_hall", "hp": 100}` at `step=1`. What is Arthur's state at `step=3` if Step 2 commits `EntityDelta(entity_id="char_arthur", state={"mood": "wounded"}, merge_state=True)` versus `merge_state=False`?
3. **Exercise 4.3 (Tombstone vs. Hard Delete):** Why does `canonarc` append a tombstone (`remove=True`) at Step 50 instead of running `DELETE` on the entity's Step 0 creation row?

### Tier B — Guided Coding Labs

4. **Exercise 4.4 (Trajectory & Exclusive Sword Transfer):** Seed `char_arthur`, `char_guinevere`, and `item_excalibur` at `step=0`. At `step=1`, commit `EdgeDelta(source_id="char_arthur", target_id="item_excalibur", relation_type="holds", state={"since": "coronation"})`. At `step=2`, transfer Excalibur to Guinevere by tombstoning Arthur's `holds` edge (`remove=True`) and adding Guinevere's `holds` edge. Assert that at `step=3` only Guinevere holds Excalibur, while querying `step=2` (`inclusive=False`) still shows Arthur holding it!
5. **Exercise 4.5 (Flashback Clobbering vs. Flashback Shield):** Seed `char_arthur` with `mood="furious"` at `step=10`. Commit a flashback at `step=20` with `is_flashback=True`, `story_time="Childhood"`, `entities=[EntityDelta(entity_id="char_arthur", state={"mood": "playful"})]`, and an `EpisodeInput(episode_id="ep_childhood", summary="Young Arthur chased wooden practice swords.", participants={"char_arthur": "actor"}, witnesses=["char_arthur"], salience=7.0)`. Assert at `step=21` that Arthur's mood is still `"furious"` AND `ep_childhood` appears in `ctx.episodes`.

### Tier C — Open-Ended Design Challenge

6. **Exercise 4.6 (Nested Flashbacks):** Imagine Chapter 6 (`step=60`, `story_time="Day 5"`) contains a flashback (`step=61`, `story_time="10 Years Earlier"`) in which Merlin tells young Arthur an ancient legend (`step=62`, `story_time="500 Years Earlier"`). Explain how `step`, `story_time`, and `is_flashback=True` handle all three narrative layers cleanly without clobbering Day 5 or leaking the legend into Chapter 2 (`step=20`).

---

[← Previous: Chapter 3](ch03-asymmetric-social-multigraph.md) | [Book Home](index.md) | [Next: Chapter 5 →](ch05-branching-realities-and-counterfactual-time.md)
