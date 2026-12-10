[← Previous: Chapter 5](ch05-branching-realities-and-counterfactual-time.md) | [Book Home](index.md) | [Next: Chapter 7 →](ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md)

---

# Chapter 6: Epistemic Logic I — Knowledge, Ignorance, and Stale Worlds

> *"While Mordred is outside in the courtyard, Arthur secretly moves Excalibur from the Great Hall to the locked Armory—and privately worries that Merlin is hiding a prophecy. Five minutes later, Mordred steps inside. An omniscient AI playing Mordred blurts out, 'Why did you lock Excalibur in the Armory, and why do you suspect Merlin?' The player instantly loses immersion: the NPC is reading the Game Master's clipboard."*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–5 (`World`, `Timeline`, `EntityInput`, `EntityDelta`, `EpisodeInput`, `StepDelta`, `RetrievalQuery`).
> - **Learning Objectives:**
>   1. Prevent **omniscient metagaming** by projecting world state through a character's point of view (`POVSpec.single`).
>   2. Separate observable `state` from internal `private_state`, and explain why unwitnessed `reason` / `caused_by_episode_id` fields are automatically redacted.
>   3. Contrast **Open-World** (`epistemic_default="open"`) and **Closed-World** (`epistemic_default="closed"`) assumptions.
>   4. Model outdated (**stale**) beliefs without duplicating state via temporal watermarks (`as_of_step`) and automatic `CoLocationObservabilityPolicy`.
> - **Theoretical Concepts:** Omniscient Ground Truth vs. Subjective POV; Private Mental State; Anti-Metagaming Causal Redaction; Open-World vs. Closed-World Assumptions; The Sally–Anne False-Belief Task; Temporal Watermarks (`as_of_step`); Spatial Observability.
> - **New `canonarc` API Unlocked:** `POVSpec.single()`, `EntityInput(..., private_state=...)` / `EntityDelta(..., private_state=...)`, `StepContext.is_pov`, `WorldPolicy(epistemic_default=...)`, `timeline.epistemics.record_belief(..., as_of_step=...)`, `timeline.epistemics.resolve_pov()`, `WorldPlugins(observability=CoLocationObservabilityPolicy(...))`.

---

## 6.1 The Problem: Omniscient Metagaming in Shared-State AI

At the end of Chapter 4, we spotted a glaring flaw in our omniscient Part I Camelot simulation: when Mordred walked into the Council Chamber at Step 95, `ctx.episodes` handed him `ep_arg_82`—even though Mordred had been standing outside in the courtyard during the argument!

Watch how a naive shared-state Python dictionary leaks **three distinct secrets** at once whenever you hand it to an NPC:

```python
# Naive omniscient world state shared by every character
world_state = {
    "arthur": {
        "mood": "furious",
        "private_thought": "I suspect Merlin hid the dragon prophecy.",
        "reason": "Confronted Merlin in the council chamber",
    },
    "excalibur": {"location": "loc_armory"},  # Moved while Mordred was outside!
    "episodes": ["Arthur confronted Merlin over the dragon prophecy."],
}

# Handing the shared dict to Mordred leaks ALL THREE secrets:
mordred_prompt_data = world_state
assert "private_thought" in mordred_prompt_data["arthur"]             # Leak 1: mind-reading!
assert "dragon prophecy" in mordred_prompt_data["episodes"][0]        # Leak 2: off-screen event!
assert mordred_prompt_data["excalibur"]["location"] == "loc_armory"   # Leak 3: unseen move!
```

Every RPG player knows this failure by name: **metagaming**. A character acts on information that exists in the database, yet has never entered that character's eyes or ears.

---

## 6.2 Conceptual Foundations: VR Headsets, Open vs. Closed Worlds, and Photo Bookmarks

To cure metagaming cleanly, `canonarc` separates **what is true in the universe** from **what one observer perceives**.

### 1. Director's Clipboard vs. Character VR Headset (`POVSpec.single`)

- Calling `tl.retrieve_context(step, RetrievalQuery(...))` **without** `pov` hands you the **director's master clipboard** (`ctx.is_pov == False`): you see ground truth, every secret episode, and every character's `private_state`.
- Passing `pov=POVSpec.single("char_mordred")` puts on **Mordred's VR headset** (`ctx.is_pov == True`). The engine projects the entire world through Mordred's eyes:
  - **Private thoughts:** Mordred sees his *own* `private_state`, while every other character's `private_state` is stripped to `{}`.
  - **Episodes:** Mordred sees *only* episodes he witnessed (or later learned about).
  - **Observable state vs. hidden cause:** Mordred *can* see Arthur's flushed angry face (`state={"mood": "furious"}`), yet Arthur's `caused_by_episode_id` and `reason` are stripped to `None` because Mordred never witnessed `ep_arg_82`!

> [!IMPORTANT]
> **Conceptual Law 6.1 — Anti-Metagaming Causal Redaction**
> Under `POVSpec.single(X)`, observer `X` sees only `X`'s own `private_state`, recalls only episodes visible to `X`, and has `caused_by_episode_id` and `reason` automatically stripped from any entity or edge whose causing episode is unseen by `X`.

### 2. Photo Bookmarks: Stale Beliefs Without Copying Data (`as_of_step`)

Now consider **Leak 3** from our naive example: at Step 1, Arthur, Mordred, and Excalibur are all in the Great Hall. At Step 2, Mordred walks outside to the Courtyard. At Step 3, Arthur moves Excalibur to the Armory.

Where does Mordred think Excalibur is at Step 4? **Still in the Great Hall!**

How do we store Mordred's outdated belief without making 50 photocopies of Excalibur's JSON for 50 knights in Camelot?

Think of a **photo bookmark (`as_of_step`)**:
- Because `canonarc` already keeps every historical revision of Excalibur (`step=1: Great Hall`, `step=3: Armory`), Mordred only needs a tiny integer pointer: *"Mordred last observed `item_excalibur` at `as_of_step = 1`."*
- When Mordred queries Step 4, `canonarc` follows Mordred's bookmark back to Step 1 and projects `location_id = "loc_great_hall"`—automatically labeling that belief's `truth_status` as **`"stale"`**!

```mermaid
flowchart LR
    GT["Ground Truth Timeline\n• step 1: Excalibur @ loc_great_hall\n• step 3: Excalibur @ loc_armory"]
    A["Arthur's Bookmark\nas_of_step = 3\n-> sees loc_armory (aligned)"]
    M["Mordred's Bookmark\nas_of_step = 1 (left room at step 2)\n-> sees loc_great_hall (stale!)"]

    GT --> A
    GT --> M
```

> [!NOTE]
> **Foundations — Developmental Psychology & Philosophy (Theory of Mind & The Sally–Anne Test)**
> In 1978, psychologists Premack and Woodruff coined the term **Theory of Mind** for the ability to attribute mental states—beliefs, desires, and ignorance—to oneself and others. In 1985, Baron-Cohen, Leslie, and Frith created the famous **Sally–Anne Task**: Sally puts a marble in a basket and leaves the room; Anne moves the marble to a box; when Sally returns, *where will Sally look for her marble?* Passing this test requires holding an observer's outdated belief (`as_of_step`) separately from ground truth.

> [!IMPORTANT]
> **Conceptual Law 6.2 — Zero-Duplication Stale Watermarks**
> Recording an observation watermarked at `as_of_step = K` causes POV projection to show that entity or edge exactly as it existed at Step `K` (`truth_status = "stale"` whenever ground truth changes later), without duplicating state payloads.

### 3. Open-World (`"open"`) vs. Closed-World (`"closed"`) Defaults

What should happen if an observer has **never** had an explicit belief recorded about some entity (say, a distant castle wall or a minor merchant)? `WorldPolicy.epistemic_default` gives you two clean modes:

| `epistemic_default` | Unrecorded Entities & Edges | Unwitnessed Episodes & Other `private_state` | Best For |
| :--- | :--- | :--- | :--- |
| **`"open"`** *(default)* | Visible at current ground truth (unless overridden by a watermark or false belief). | **Still strictly hidden / redacted!** | RPGs & novels where public rooms and visible NPC moods are shared by default. |
| **`"closed"`** | **Hidden completely** until the observer perceives or hears about them! | **Strictly hidden / redacted!** | Murder mysteries, espionage, and Theory-of-Mind benchmarks (like Sally–Anne). |

### 4. Automatic Room Witnesses (`CoLocationObservabilityPolicy`)

Manually calling `record_belief(..., as_of_step=step)` every time a character moves a sword gets tedious in spatial games. By default, `World` uses `ExplicitWitnessPolicy` (which compiles `EpisodeInput.witnesses` automatically and leaves entity watermarks to you).

If your world tracks room locations (`state={"location_id": "..."}`), simply plug `WorldPlugins(observability=CoLocationObservabilityPolicy())` into `World(...)`! Whenever an entity or edge changes in a room at `step`, `canonarc` automatically stamps `as_of_step = step` for every character currently in that room—while absent characters keep their older watermarks and naturally become `"stale"`!

---

## 6.3 Worked Pencil-and-Paper Trace

Trace our Camelot **Excalibur Relocation (Sally–Anne)** scenario under `CoLocationObservabilityPolicy`:

| Step | Event Committed | Ground Truth (`Excalibur`) | Arthur's `as_of_step` & View | Mordred's `as_of_step` & View |
| :-: | :--- | :--- | :--- | :--- |
| `1` | Arthur, Mordred, Excalibur all placed in `loc_great_hall` | `loc_great_hall` | `as_of_step=1` $\to$ `loc_great_hall` (`aligned`) | `as_of_step=1` $\to$ `loc_great_hall` (`aligned`) |
| `2` | Mordred walks to `loc_courtyard` | `loc_great_hall` | `as_of_step=1` $\to$ `loc_great_hall` (`aligned`) | `as_of_step=1` $\to$ `loc_great_hall` (`aligned`) |
| `3` | Arthur moves Excalibur to `loc_armory` | `loc_armory` | `as_of_step=3` $\to$ `loc_armory` (`aligned`) | **Still `as_of_step=1`!** $\to$ `loc_great_hall` (**`stale`**) |

> **Pause & Predict:** In `WorldPolicy(epistemic_default="closed")`, suppose `char_lancelot` is registered at `step=0` in a distant fortress (`loc_north_keep`), and `char_mordred` has never been in `loc_north_keep` or heard of Lancelot. What happens if we query `RetrievalQuery(mentions=("Lancelot",), pov=POVSpec.single("char_mordred"))`?
>
> <details>
> <summary>Check Answer</summary>
>
> `ctx.entities` will **not** contain `char_lancelot`! Under `"closed"` epistemic default, an entity with zero observations for Mordred is completely invisible to Mordred—he cannot metagame the existence of a knight he has never met or heard about.
>
> </details>

---

## 6.4 Engineering It in `canonarc`: First-Order POV & Spatial Stale Beliefs

### Example 1 — Private Thoughts, Unwitnessed Episodes & Causal Redaction

```python
from canonarc import EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(
                entity_id="char_arthur",
                canonical_name="Arthur",
                state={"mood": "calm"},
                private_state={"suspicion": "merlin_hiding_prophecy"},
            ),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"mood": "calm"}),
            EntityInput(
                entity_id="char_mordred",
                canonical_name="Mordred",
                state={"mood": "watchful"},
                private_state={"ambition": "claim_throne"},
            ),
        ],
        step=0,
    )

    # Secret argument at Step 10 witnessed ONLY by Arthur and Merlin
    tl.commit_step(
        10,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "furious"},
                    caused_by_episode_id="ep_arg_10",
                    reason="Merlin concealed the dragon prophecy",
                )
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_arg_10",
                    predicate="argument",
                    summary="Arthur confronted Merlin over the concealed dragon prophecy.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    salience=9.0,
                )
            ],
        ),
    )

    # Compare Arthur's POV vs. Mordred's POV at Step 11
    query_text = "Arthur glared across the hall while Mordred stood quietly."
    ctx_arthur = tl.retrieve_context(11, RetrievalQuery(text=query_text, pov=POVSpec.single("char_arthur")))
    ctx_mordred = tl.retrieve_context(11, RetrievalQuery(text=query_text, pov=POVSpec.single("char_mordred")))

    assert ctx_mordred.is_pov is True

    # Arthur sees his own private suspicion, the reason for his fury, and ep_arg_10
    arthur_self = next(e for e in ctx_arthur.entities if e.entity_id == "char_arthur")
    assert arthur_self.private_state == {"suspicion": "merlin_hiding_prophecy"}
    assert arthur_self.reason == "Merlin concealed the dragon prophecy"
    assert [ep.episode_id for ep in ctx_arthur.episodes] == ["ep_arg_10"]

    # Mordred sees Arthur's observable furious face, yet ZERO private thoughts, ZERO reason, ZERO secret episode!
    arthur_via_mordred = next(e for e in ctx_mordred.entities if e.entity_id == "char_arthur")
    mordred_self = next(e for e in ctx_mordred.entities if e.entity_id == "char_mordred")
    assert arthur_via_mordred.state["mood"] == "furious"
    assert arthur_via_mordred.private_state == {}
    assert arthur_via_mordred.reason is None
    assert arthur_via_mordred.caused_by_episode_id is None
    assert mordred_self.private_state == {"ambition": "claim_throne"}  # Sees his own private thoughts!
    assert ctx_mordred.episodes == []
```

### Example 2 — Automatic Sally–Anne Stale Watermarks via `CoLocationObservabilityPolicy`

```python
from canonarc import POVSpec, RetrievalQuery, StepDelta, World, WorldPlugins, WorldPolicy
from canonarc.models import EntityDelta
from canonarc.observability import CoLocationObservabilityPolicy

with World(
    ":memory:",
    policy=WorldPolicy(epistemic_default="closed"),
    plugins=WorldPlugins(observability=CoLocationObservabilityPolicy()),
) as world:
    tl = world.timeline("main")

    # Step 1: Arthur, Mordred, and Excalibur start together in loc_great_hall
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="char_arthur", canonical_name="Arthur", state={"location_id": "loc_great_hall"}),
                EntityDelta(entity_id="char_mordred", canonical_name="Mordred", state={"location_id": "loc_great_hall"}),
                EntityDelta(entity_id="item_excalibur", kind="artifact", canonical_name="Excalibur", state={"location_id": "loc_great_hall"}),
            ]
        ),
    )

    # Step 2: Mordred steps outside to loc_courtyard
    tl.commit_step(2, delta=StepDelta(entities=[EntityDelta(entity_id="char_mordred", state={"location_id": "loc_courtyard"})]))

    # Step 3: Arthur moves Excalibur to loc_armory while Mordred is absent!
    tl.commit_step(3, delta=StepDelta(entities=[EntityDelta(entity_id="item_excalibur", state={"location_id": "loc_armory"})]))

    # Step 4: Arthur sees the new location; Mordred STILL believes Excalibur is in loc_great_hall!
    ctx_arthur = tl.retrieve_context(4, RetrievalQuery(mentions=("Excalibur",), pov=POVSpec.single("char_arthur")))
    ctx_mordred = tl.retrieve_context(4, RetrievalQuery(mentions=("Excalibur",), pov=POVSpec.single("char_mordred")))

    assert ctx_arthur.entities[0].state["location_id"] == "loc_armory"
    assert ctx_mordred.entities[0].state["location_id"] == "loc_great_hall"

    # Inspect Mordred's resolved belief metadata directly
    beliefs = tl.epistemics.resolve_pov(["char_mordred"], at_step=3)
    sword_belief = next(b for b in beliefs if b.target_key == "item_excalibur")
    assert sword_belief.truth_status == "stale"
    assert sword_belief.as_of_step == 1
```

---

## 6.5 Design Trade-Offs: Explicit Witnesses vs. Spatial Co-Location

- **`ExplicitWitnessPolicy` *(default)*:** Best for novels, literary translation, and branching visual novels where prose doesn't maintain exact floorplan coordinates for every prop—you list `EpisodeInput.witnesses` explicitly and add manual `record_belief(..., as_of_step=...)` watermarks only for key mystery clues.
- **`CoLocationObservabilityPolicy`:** Best for room-based RPGs, social simulations, and embodied agents where every character and item has a `location_id`. It eliminates manual witness bookkeeping automatically.

---

## 6.6 Running Case Study: *The Chronicles of Camelot* (Part 6)

Let us return to the exact Step 95 cliffhanger from Chapter 4—and verify that Mordred's POV now eliminates the metagaming leak completely:

```python
from canonarc import EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    camelot = world.timeline("main")

    camelot.entities.seed(
        [
            EntityInput(
                entity_id="char_arthur",
                canonical_name="Arthur",
                state={"mood": "calm", "location_id": "loc_council_chamber"},
                private_state={"suspicion": "merlin_hiding_prophecy"},
            ),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"mood": "calm", "location_id": "loc_council_chamber"}),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred", state={"mood": "watchful", "location_id": "loc_courtyard"}),
        ],
        step=0,
    )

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

    # Step 95: Compare Omniscient vs. Arthur POV vs. Mordred POV
    scene = "Arthur greeted Merlin as Mordred entered."
    ctx_omni = camelot.retrieve_context(95, RetrievalQuery(text=scene))
    ctx_arthur = camelot.retrieve_context(95, RetrievalQuery(text=scene, pov=POVSpec.single("char_arthur")))
    ctx_mordred = camelot.retrieve_context(95, RetrievalQuery(text=scene, pov=POVSpec.single("char_mordred")))

    assert len(ctx_omni.episodes) == 1
    assert len(ctx_arthur.episodes) == 1
    assert len(ctx_mordred.episodes) == 0  # Metagaming cured!
    print("Camelot Step 95 episodes -> Omniscient:", len(ctx_omni.episodes), "| Arthur:", len(ctx_arthur.episodes), "| Mordred:", len(ctx_mordred.episodes))
```

---

## 6.7 Chapter Summary & Core Laws

- **Omniscient vs. POV:** Omit `pov` for the director's clipboard; pass `POVSpec.single(observer_id)` for a character's isolated perspective.
- **Conceptual Law 6.1 (Anti-Metagaming Causal Redaction):** Under a POV, other characters' `private_state`, unwitnessed episodes, and `reason` / `caused_by_episode_id` links to unseen episodes are automatically stripped.
- **Conceptual Law 6.2 (Zero-Duplication Stale Watermarks):** Watermarking an observation at `as_of_step = K` projects historical Step `K` state (`truth_status="stale"`) without copying JSON payloads.
- **Spatial Automation:** Pair `WorldPolicy(epistemic_default="closed")` with `CoLocationObservabilityPolicy` for automatic Sally–Anne false-belief tracking in room-based worlds.

---

## 6.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-6-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 6.1 (Observable vs. Private vs. Causal):** In a courtroom drama, Witness Elena looks visibly `"nervous"` because she saw Defendant Marco tamper with the ledger (`ep_tamper_5`), and she privately plans to flee the city tonight (`plan: "flee"`). If Prosecutor Dana was *not* a witness to `ep_tamper_5`, list exactly which of those three facts Dana sees under `POVSpec.single("char_dana")`.
2. **Exercise 6.2 (Open vs. Closed World):** Suppose `item_secret_key` is created at `step=1` in a locked chest, and `char_guard` has never observed it. Contrast what `POVSpec.single("char_guard")` returns for `mentions=("Secret Key",)` under `epistemic_default="open"` versus `epistemic_default="closed"`.
3. **Exercise 6.3 (Manual Watermark Trace):** An artifact `item_ring` is at `loc_vault` (`step=1`), moved to `loc_study` (`step=5`), and moved to `loc_harbor` (`step=9`). Observer `char_spy` has a watermark `as_of_step=5`. At `step=12`, where does `char_spy` think `item_ring` is, and what is `truth_status`?

### Tier B — Guided Coding Labs

4. **Exercise 6.4 (Closed-Door Conspiracy):** Seed `char_arthur`, `char_guinevere`, and `char_mordred` at `step=0` (give `char_arthur` `private_state={"vault_code": "7741"}`). At `step=5`, commit a secret episode `ep_plan_5` witnessed only by Arthur and Guinevere that updates Arthur's `mood="tense"` with `caused_by_episode_id="ep_plan_5"` and `reason="Plotted to arrest Mordred"`. At `step=6`, assert that `POVSpec.single("char_mordred")` sees `arthur.state["mood"] == "tense"`, `arthur.private_state == {}`, `arthur.reason is None`, and `ctx.episodes == []`.
5. **Exercise 6.5 (Manual Sally–Anne Watermark):** Using the default `World(":memory:")` (no `CoLocationObservabilityPolicy`), seed `item_excalibur` at `loc_stone_anvil` (`step=1`), record a manual watermark `tl.epistemics.record_belief(1, observer_chain=["char_mordred"], target_type="entity", target_key="item_excalibur", as_of_step=1)`, then move `item_excalibur` to `loc_armory` at `step=2`. Assert that at `step=3`, `POVSpec.single("char_mordred")` still sees `loc_stone_anvil` and `tl.epistemics.resolve_pov(["char_mordred"], at_step=2)` reports `truth_status == "stale"`.

### Tier C — Open-Ended Design Challenge

6. **Exercise 6.6 (Whispered Secrets in a Crowded Room):** Sometimes two characters whisper in a crowded tavern—so room co-location alone would wrongly assume everyone in the tavern heard them! Explain how `CoLocationObservabilityPolicy(restricted_rooms=..., hidden_triggers=...)` or explicit `EpistemicUpdate` overrides can model selective perception inside a shared room.

---

[← Previous: Chapter 5](ch05-branching-realities-and-counterfactual-time.md) | [Book Home](index.md) | [Next: Chapter 7 →](ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md)
