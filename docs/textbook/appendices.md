[← Previous: Chapter 4](ch04-change-events-and-causality.md) | [Book Home](index.md)

---

# Appendices (Part I Living Back-Matter)

These appendices grow alongside the textbook as Parts II–IV are added.

---

## Appendix A: Summary of Conceptual Laws & Visual Legend

### Conceptual Laws (Part I)

| Law | Chapter | Plain-English Invariant |
| :--- | :-: | :--- |
| **Law 1.1 — The No-Spoiler Cutoff** | [Ch. 1](ch01-stories-are-not-chat-logs.md#12-conceptual-foundations-the-two-clocks-of-every-story) | Context retrieval at Step $N$ defaults to `inclusive=False`, reading strictly `< N` so future revelations never leak backward. Pass `inclusive=True` only for post-commit inspection. |
| **Law 2.1 — Longest-Span Word-Boundary Priority** | [Ch. 2](ch02-identity-archetypes-and-mentions.md#22-conceptual-foundations-things-vs-names) | Surface phrases are matched longest-phrase-first on word boundaries (relaxed for CJK), preventing substring collisions (`"Art"` inside `"Artifact"`) and phrase shadowing (`"wizard"` vs. `"the old wizard"`). |
| **Law 3.1 — The 1-Hop Scene Boundary** | [Ch. 3](ch03-asymmetric-social-multigraph.md#32-conceptual-foundations-direction-masks-and-scene-boundaries) | Edges with both endpoints on-stage go into `ctx.active_edges`; edges reaching an off-screen neighbor go into `ctx.background_edges` (and that neighbor into `ctx.related_entities`); 2+-hop nodes are excluded. |
| **Law 4.1 — Causal Provenance Pinning** | [Ch. 4](ch04-change-events-and-causality.md#42-conceptual-foundations-speedometers-dashcams-and-flashback-shields) | Whenever an active scene entity or edge carries `caused_by_episode_id`, that triggering episode is automatically pinned into `ctx.episodes` so the storyteller knows *why* the current state holds. |

### Visual Diagram Legend
- **Solid arrows (`-->`)**: Causal progression, directed relationships (`stance`, `kinship`), or provenance links (`caused_by_episode_id`).
- **Dashed arrows (`-.->`)**: Outward performed masks (`facade`) or guarded/skipped mutations (such as the `is_flashback=True` shield).

---

## Appendix B: Progressive API Unlock Map

Every `canonarc` primitive is introduced strictly when its conceptual need arises:

| Chapter | Unlocked Primitives | Primary Role |
| :-: | :--- | :--- |
| **[Chapter 1](ch01-stories-are-not-chat-logs.md)** | `World`, `Timeline` (`world.timeline`), `StepCoordinates`, `RetrievalQuery(inclusive=...)`, `timeline.commit_step()`, `timeline.retrieve_context()`, `timeline.info()`, `timeline.clone()` | World container, concurrency-safe timeline handles, discrete causal clock (`step`), and narrative coordinates (`story_time`). |
| **[Chapter 2](ch02-identity-archetypes-and-mentions.md)** | `EntityInput`, `AliasRecord`, `timeline.entities.register()`, `timeline.entities.seed()`, `RetrievalQuery(text=..., mentions=..., fallback_on_empty_mentions=...)`, `StepContext.entities`, `StepContext.resolved_mentions` | Immutable archetypes/exonyms (Tier 1), typed aliases/inflections (Tier 4), and lexical mention resolution. |
| **[Chapter 3](ch03-asymmetric-social-multigraph.md)** | `EdgeDelta`, `DirectedEdgeRecord`, `StepDelta(edges=[...])`, `RetrievalQuery(edge_types=..., location_id=...)`, `StepContext.active_edges`, `StepContext.background_edges`, `StepContext.related_entities` | Directed asymmetric multigraph edges (`stance`, `facade`, `kinship`), T–V register, co-location pull, and 1-hop scene partitioning. |
| **[Chapter 4](ch04-change-events-and-causality.md)** | `EntityDelta` (`merge_state`, `remove`), `EpisodeInput`, `EpisodeRecord`, `StepDelta` (`entities`, `episodes`, `is_flashback`, `story_time`), `prior_state`/`prior_step`/`revision_count`, `caused_by_episode_id`, `reason`, `timeline.get_history()` | Rolling state deltas, windowed emotional trajectories, N-ary plot events (Tier 6), causal pinning, tombstones, and flashback protection. |
| *Chapters 5–12 (Planned)* | Branching & rollback (Ch. 5); POV & epistemics (Ch. 6–7); Salience ranker & consolidation (Ch. 8); Voice Bank gates (Ch. 9); Prompt adapters & `StepRunner` (Ch. 10); Storage CTE & `plan_resume` (Ch. 11); Bibles, QA audits & hygiene (Ch. 12). | Parts II–IV roadmap. |

---

## Appendix C: Interdisciplinary Glossary & Further Reading

### Glossary (Part I)

| Term | Plain-English Definition | `canonarc` Equivalent |
| :--- | :--- | :--- |
| **Analepsis (Flashback)** | A scene revealed later in reading order (`step`) that occurred earlier in-universe (`story_time`). | `StepDelta(is_flashback=True, story_time=...)` |
| **Causal Provenance** | A pointer from a current state or relationship back to the plot event that caused it. | `caused_by_episode_id` + `reason` |
| **Coreference** | Recognizing that different surface phrases (*"Merlin"*, *"the old wizard"*) refer to the same underlying entity. | `AliasRecord` + `DefaultLexicalResolver` |
| **Dramaturgy (Front/Back Stage)** | Goffman's distinction between private internal attitude and outward social performance. | `relation_type="stance"` vs. `relation_type="facade"` |
| **Episodic vs. Semantic Memory** | Tulving's distinction between autobiographical events anchored in time/place vs. current factual state. | Tier 6 `EpisodeRecord` vs. Tiers 1–3 `EntityRecord` / `DirectedEdgeRecord` |
| **Exonym / Target Name** | The localized form of a proper name in a target language (e.g., `"Arthur"` $\to$ `"Artur"`). | `base_attributes["target_name"]` |
| ***Fabula* vs. *Syuzhet*** | In-world chronological calendar order vs. the order the storyteller reveals scenes to the audience. | `story_time` vs. `step` |
| **Markovian Amnesia** | Losing awareness of *how* a state arrived at its current value when state is overwritten in place. | Solved by `prior_state`, `prior_step`, `revision_count` |
| **Morphological Inflection** | Case-ending variants of a proper noun in inflected languages (`"Artur"` $\to$ `"Arturu"`). | `AliasRecord(kind="inflection")` |
| **Resolve-on-Write** | Merging deltas into a complete materialized snapshot at commit time for constant-time reads. | `EntityDelta(merge_state=True)` |
| **T–V Distinction** | Sociolinguistic contrast between intimate/informal (`ti`, `tu`, `du`) and formal/deferential (`Vi`, `vous`, `Sie`) pronouns. | `EdgeDelta(state={"register": "Vi" | "ti"})` |
| **Tombstone** | An append-only deletion marker that hides a record from future steps while preserving pre-deletion history. | `EntityDelta(remove=True)` / `EdgeDelta(remove=True)` |

### Selected Further Reading (Part I)
- **Narratology:** Gérard Genette, *Narrative Discourse: An Essay in Method* (Cornell University Press, 1980) — foundational treatment of order (*analepsis*), duration, and focalization.
- **Sociolinguistics:** Roger Brown & Albert Gilman, *"The Pronouns of Power and Solidarity"* (1960) — classic analysis of T–V register shifts in European languages.
- **Sociology / Dramaturgy:** Erving Goffman, *The Presentation of Self in Everyday Life* (1956) — front-stage vs. back-stage social performance.
- **Cognitive Psychology:** Endel Tulving, *"Episodic and Semantic Memory"* (1972) — why intelligent memory systems separate current state from dated autobiographical events.

---

## Appendix D: Full Solutions to Part I Exercises

### Chapter 1 Solutions

<details>
<summary><strong>Solution — Exercise 1.1 (Fabula vs. Syuzhet)</strong></summary>

The four `(step, story_time)` pairs are:
- Chapter 1: `(step=1, story_time="Tuesday night")`
- Chapter 2: `(step=2, story_time="Sunday afternoon")`
- Chapter 3: `(step=3, story_time="Wednesday morning")`
- Chapter 4: `(step=4, story_time="Tuesday afternoon")`

When generating Chapter 3 (`step=3`), the No-Spoiler Cutoff Law (`inclusive=False`) allows only `step < 3`—so **Chapters 1 and 2 are visible**, while **Chapter 4 (`step=4`) is hidden** even though Tuesday afternoon happened *before* Wednesday morning in-world!

</details>

<details>
<summary><strong>Solution — Exercise 1.2 (<code>inclusive=False</code> vs. <code>inclusive=True</code>)</strong></summary>

- **Start of Turn 10 (prompting the AI):** Use `inclusive=False` *(default)* so the AI reads strictly `step < 10` (Turns 0–9) and cannot accidentally see anything already committed at Turn 10 (especially important if re-running Turn 10!).
- **End of Turn 10 (rendering the post-turn HUD card):** Use `inclusive=True` so the HUD reflects the mutations that just committed *at* Turn 10.

</details>

<details>
<summary><strong>Solution — Exercise 1.3 (Concurrency Hazard)</strong></summary>

Suppose Request 1 calls `world.checkout("route_a")`, pauses while waiting on an LLM API response, and during that pause Request 2 calls `world.checkout("route_b")`. When Request 1 wakes up and calls `world.commit_step(...)`, the global active pointer now points to `"route_b"`, silently corrupting Player 2's storyline! Because `world.timeline("route_a")` returns an immutable handle bound strictly to `"route_a"`, Request 1 and Request 2 can never interfere with each other's timeline target.

</details>

<details>
<summary><strong>Solution — Exercise 1.4 (Step Coordinates & Head Tracking)</strong></summary>

```python
from canonarc import RetrievalQuery, StepCoordinates, World

with World(":memory:") as world:
    tl = world.timeline("main")
    for s in (10, 20, 30):
        tl.commit_step(s)

    assert tl.info().head_step == 30

    coords = StepCoordinates(
        story_time="Day 3",
        chapter_id="ch_03",
        scene_id="bridge_crossing",
    )
    ctx = tl.retrieve_context(25, RetrievalQuery(), coordinates=coords)
    assert ctx.step == 25
    assert ctx.story_time == "Day 3"
    assert ctx.chapter_id == "ch_03"
    assert ctx.scene_id == "bridge_crossing"
```

</details>

<details>
<summary><strong>Solution — Exercise 1.5 (Handle Cloning)</strong></summary>

```python
from canonarc import World

with World(":memory:") as world:
    tl_1 = world.timeline("main")
    tl_2 = tl_1.clone()

    assert tl_1 is not tl_2
    assert tl_1.timeline_id == tl_2.timeline_id == "main"

    tl_1.commit_step(1)
    assert tl_2.info().head_step == 1
```

</details>

---

### Chapter 2 Solutions

<details>
<summary><strong>Solution — Exercise 2.1 (Schema Design)</strong></summary>

- *Captain Lyra Vance* $\to$ `EntityInput(entity_id="char_lyra", kind="character", canonical_name="Lyra Vance")`
- *The Iron Admiral* $\to$ `AliasRecord(alias="the Iron Admiral", entity_id="char_lyra", kind="epithet")`
- *Starship Hyperion* $\to$ `EntityInput(entity_id="loc_hyperion", kind="location", canonical_name="Starship Hyperion")` *(or `kind="artifact"` if treated as a vessel object)*
- *Grammatical gender (`F`) and target name (`Lira`)* $\to$ `base_attributes={"gender": "F", "target_name": "Lira"}` on `char_lyra`.

</details>

<details>
<summary><strong>Solution — Exercise 2.2 (Span Resolution Trace)</strong></summary>

Under Conceptual Law 2.1 (Longest-Span Priority), `"King of the North"` (17 characters) is tested **before** `"King"` (4 characters). It claims the full span `"King of the North"` and resolves cleanly to **`char_2`**—preventing `char_1` from falsely shadowing the longer title.

</details>

<details>
<summary><strong>Solution — Exercise 2.3 (Immutable vs. Mutable)</strong></summary>

`"gender": "M"` is a standing baseline property seeded at `step=0` that almost never changes across a story, so it belongs in Tier 1 `base_attributes`. `"mood": "furious"` fluctuates scene by scene and needs trajectory tracking (`prior_state`, `prior_step`), so it belongs in mutable `state` (covered in Chapter 4).

</details>

<details>
<summary><strong>Solution — Exercise 2.4 (Multilingual Inflections)</strong></summary>

```python
from canonarc import AliasRecord, RetrievalQuery, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(
            entity_id="char_guinevere",
            canonical_name="Guinevere",
            base_attributes={"target_name": "Ginevra", "gender": "F"},
        ),
        aliases=[
            AliasRecord(alias="Ginevru", entity_id="char_guinevere", kind="inflection"),
            AliasRecord(alias="Ginevrom", entity_id="char_guinevere", kind="inflection"),
        ],
        step=0,
    )

    ctx = tl.retrieve_context(1, RetrievalQuery(text="Artur je razgovarao sa Ginevrom."))
    assert [e.entity_id for e in ctx.entities] == ["char_guinevere"]
```

</details>

<details>
<summary><strong>Solution — Exercise 2.5 (Explicit Mentions + Fallback Comparison)</strong></summary>

```python
from canonarc import RetrievalQuery, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
        ],
        step=0,
    )

    scenery = "Snow covered the courtyard."
    ctx_default = tl.retrieve_context(1, RetrievalQuery(text=scenery))
    ctx_explicit = tl.retrieve_context(1, RetrievalQuery(text=scenery, mentions=("Arthur",)))
    ctx_all = tl.retrieve_context(1, RetrievalQuery(text=scenery, fallback_on_empty_mentions="all"))

    assert len(ctx_default.entities) == 0
    assert len(ctx_explicit.entities) == 1
    assert len(ctx_all.entities) == 2
```

</details>

---

### Chapter 3 Solutions

<details>
<summary><strong>Solution — Exercise 3.1 (Spy Thriller Modeling)</strong></summary>

Three directed edges capture the full triangle cleanly without collisions:
1. `char_clara -> char_viktor`, `relation_type="stance"`, `state={"trust": -0.7, "tone": "suspicious"}` *(Clara's real back-stage attitude)*
2. `char_clara -> char_viktor`, `relation_type="facade"`, `state={"register": "Vi", "tone": "loyal"}` *(Clara's performed front-stage mask)*
3. `char_viktor -> char_clara`, `relation_type="stance"`, `state={"register": "ti", "tone": "paternal", "trust": 0.9}` *(Viktor's independent asymmetric attitude)*

</details>

<details>
<summary><strong>Solution — Exercise 3.2 (1-Hop Partition Trace)</strong></summary>

- `ctx.entities`: `{A, B}` (mentioned on-stage)
- `ctx.active_edges`: `{A -> B}` (both endpoints on-stage)
- `ctx.related_entities`: `{C, E}` (1 hop from `B` and `A` respectively)
- `ctx.background_edges`: `{B -> C, A -> E}` (one endpoint on-stage, one off-stage)
- **Omitted completely:** `D` and `C -> D` (2 hops away from the active scene).

</details>

<details>
<summary><strong>Solution — Exercise 3.3 (Edge vs. Entity Attribute)</strong></summary>

A character's general emotional state (`"mood": "furious"`) belongs on `char_arthur.state`. A targeted attitude directed specifically at one person (`"tone": "cold"` toward Mordred while remaining warm toward everyone else) belongs on the directed edge `char_arthur:stance->char_mordred`.

</details>

<details>
<summary><strong>Solution — Exercise 3.4 (Asymmetry Verification)</strong></summary>

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"tone": "suspicious", "register": "ti"}),
                EdgeDelta(source_id="char_merlin", target_id="char_arthur", relation_type="stance", state={"tone": "patient", "register": "Vi"}),
            ]
        ),
    )
    tl.commit_step(
        2,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"tone": "furious"}),
            ]
        ),
    )

    ctx = tl.retrieve_context(3, RetrievalQuery(text="Arthur met Merlin."))
    by_pair = {(e.source_id, e.target_id): e.state for e in ctx.active_edges}
    assert by_pair[("char_arthur", "char_merlin")]["tone"] == "furious"
    assert by_pair[("char_merlin", "char_arthur")] == {"tone": "patient", "register": "Vi"}
```

</details>

<details>
<summary><strong>Solution — Exercise 3.5 (Silent Roommate via <code>location_id</code>)</strong></summary>

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"location_id": "loc_tavern"}),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred", state={"location_id": "loc_tavern"}),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"location_id": "loc_tower"}),
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"tone": "respectful"})]
        ),
    )

    ctx = tl.retrieve_context(2, RetrievalQuery(text="Arthur ordered ale.", location_id="loc_tavern"))
    assert {e.entity_id for e in ctx.entities} == {"char_arthur", "char_mordred"}
    assert {e.entity_id for e in ctx.related_entities} == {"char_merlin"}
```

</details>

---

### Chapter 4 Solutions

<details>
<summary><strong>Solution — Exercise 4.1 (Decomposing a Scene into Tiers)</strong></summary>

- **Tier 1 (`base_attributes`):** Guinevere's title (`"Queen"`), Lancelot's title (`"Sir"`), Excalibur's `kind="artifact"`, Armory's `kind="location"`.
- **Tier 2 (`EdgeDelta`):** `char_guinevere --[stance]--> char_lancelot` (`trust="high"`), `char_lancelot --[holds]--> item_excalibur`.
- **Tier 3 (`EntityDelta`):** `char_lancelot` `state={"mood": "determined", "location_id": "loc_armory"}` with `caused_by_episode_id="ep_handover"`.
- **Tier 6 (`EpisodeInput`):** `ep_handover` (`predicate="item_transfer"`, `location_id="loc_armory"`, `participants={"char_guinevere": "giver", "item_excalibur": "instrument", "char_lancelot": "recipient"}`, `witnesses=["char_guinevere", "char_lancelot"]`).

</details>

<details>
<summary><strong>Solution — Exercise 4.2 (<code>merge_state=True</code> vs. <code>merge_state=False</code>)</strong></summary>

- With `merge_state=True` *(default)*: `{"mood": "wounded", "location_id": "loc_hall", "hp": 100}` — untouched keys are preserved.
- With `merge_state=False`: `{"mood": "wounded"}` — the entire state dictionary is replaced, dropping `location_id` and `hp`.

</details>

<details>
<summary><strong>Solution — Exercise 4.3 (Tombstone vs. Hard Delete)</strong></summary>

Hard-deleting the Step 0 creation row would rewrite the past: querying Step 20 (when the item or edge genuinely existed!) would falsely show it as never having existed. Appending a tombstone (`remove=True`) at Step 50 hides it from Steps $\ge 50$ while keeping Steps `0..49` 100% intact for time-travel queries and rollbacks.

</details>

<details>
<summary><strong>Solution — Exercise 4.4 (Trajectory & Exclusive Sword Transfer)</strong></summary>

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_guinevere", canonical_name="Guinevere"),
            EntityInput(entity_id="item_excalibur", kind="artifact", canonical_name="Excalibur"),
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="item_excalibur", relation_type="holds", state={"since": "coronation"}),
            ]
        ),
    )
    tl.commit_step(
        2,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="item_excalibur", relation_type="holds", remove=True),
                EdgeDelta(source_id="char_guinevere", target_id="item_excalibur", relation_type="holds", state={"since": "council"}),
            ]
        ),
    )

    # At Step 3, ONLY Guinevere holds Excalibur
    ctx_3 = tl.retrieve_context(3, RetrievalQuery(text="Arthur, Guinevere, and Excalibur."))
    holders_3 = [e.source_id for e in ctx_3.active_edges if e.relation_type == "holds"]
    assert holders_3 == ["char_guinevere"]

    # Querying Step 2 (inclusive=False -> reads step < 2) STILL shows Arthur holding Excalibur!
    ctx_2 = tl.retrieve_context(2, RetrievalQuery(text="Arthur, Guinevere, and Excalibur."))
    holders_2 = [e.source_id for e in ctx_2.active_edges if e.relation_type == "holds"]
    assert holders_2 == ["char_arthur"]
```

</details>

<details>
<summary><strong>Solution — Exercise 4.5 (Flashback Clobbering vs. Flashback Shield)</strong></summary>

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "furious"}),
        step=10,
    )
    tl.commit_step(
        20,
        delta=StepDelta(
            is_flashback=True,
            story_time="Childhood",
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "playful"})],
            episodes=[
                EpisodeInput(
                    episode_id="ep_childhood",
                    predicate="memory",
                    summary="Young Arthur chased wooden practice swords.",
                    participants={"char_arthur": "actor"},
                    witnesses=["char_arthur"],
                    salience=7.0,
                )
            ],
        ),
    )

    ctx = tl.retrieve_context(21, RetrievalQuery(text="Arthur stood silent."))
    arthur = next(e for e in ctx.entities if e.entity_id == "char_arthur")
    assert arthur.state["mood"] == "furious"  # Protected by is_flashback=True!
    assert any(ep.episode_id == "ep_childhood" for ep in ctx.episodes)
```

</details>

---

[← Previous: Chapter 4](ch04-change-events-and-causality.md) | [Book Home](index.md)
