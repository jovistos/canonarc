[← Previous: Chapter 2](ch02-identity-archetypes-and-mentions.md) | [Book Home](index.md) | [Next: Chapter 4 →](ch04-change-events-and-causality.md)

---

# Chapter 3: The Asymmetric Social Multigraph

> *"In the Council Chamber, Arthur snaps at Merlin using blunt, informal speech ('ti'), while Merlin answers with calm, formal deference ('Vi'). Across the table, Mordred bows with flawless courtly devotion on the outside—while privately despising the king. An ordinary graph that stores 'Arthur and Merlin know each other' erases all four dramatic truths at once."*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–2 (`World`, `Timeline`, `EntityInput`, `AliasRecord`, `RetrievalQuery`).
> - **Learning Objectives:**
>   1. Explain why human drama requires **directed**, **asymmetric**, and **typed** relationships.
>   2. Model private attitude (`stance`), outward performance (`facade`), and sociolinguistic register (`Vi` vs. `ti`).
>   3. Distinguish **co-present scene entities/edges** (`entities`, `active_edges`) from **1-hop off-screen neighbors** (`related_entities`, `background_edges`).
>   4. Commit edges via `StepDelta(edges=[...])` and filter or expand scenes with `edge_types` and `location_id`.
> - **Theoretical Concepts:** Directed Asymmetric Graph; Typed Multigraph; T–V Sociolinguistic Register; Goffman's Dramaturgy (*Back-Stage* vs. *Front-Stage*); 1-Hop Scene Partitioning.
> - **New `canonarc` API Unlocked:** `EdgeDelta`, `DirectedEdgeRecord`, `StepDelta(edges=[...])`, `RetrievalQuery(edge_types=..., location_id=...)`, `StepContext` (`active_edges`, `background_edges`, `related_entities`).

---

## 3.1 The Problem: The Flat Symmetric Relationship Fallacy

In Chapter 2 we gave every character a permanent `entity_id` and taught the resolver to find them in prose. Now characters need to *relate* to one another.

Most chatbot memory graphs model relationships as a single undirected link between two names—a Python dictionary keyed by an unordered pair like `frozenset({"Arthur", "Merlin"})`. Watch what happens when we try to store Camelot's real court dynamics in that naive structure:

```python
# Naive symmetric graph: one unordered relationship slot per pair of characters
naive_edges: dict[frozenset[str], dict[str, str]] = {}

def set_naive_relation(a: str, b: str, info: dict[str, str]) -> None:
    naive_edges[frozenset({a, b})] = info

# Failure 1 (Asymmetry Overwrite): Arthur is furious & informal, Merlin is calm & formal.
set_naive_relation("Arthur", "Merlin", {"register": "ti", "tone": "furious"})
set_naive_relation("Merlin", "Arthur", {"register": "Vi", "tone": "calm"})
# Merlin's calm update silently WIPED OUT Arthur's fury!
assert naive_edges[frozenset({"Arthur", "Merlin"})]["tone"] == "calm"

# Failure 2 (Facade Overwrite): Mordred is secretly hostile, yet publicly devoted.
set_naive_relation("Mordred", "Arthur", {"tone": "hostile"})
set_naive_relation("Mordred", "Arthur", {"tone": "devoted"})
# Recording Mordred's polite mask silently WIPED OUT his secret hostility!
assert naive_edges[frozenset({"Mordred", "Arthur"})]["tone"] == "devoted"
```

Human relationships are rarely symmetric, and they are rarely one-dimensional. A king and his advisor do not speak to each other in the same tone, and a scheming courtier does not show the same face in public that he holds in private.

---

## 3.2 Conceptual Foundations: Direction, Masks, and Scene Boundaries

To capture real social drama without collisions, `canonarc` upgrades relationships in three simple steps—each solving one exact failure:

1. **Directed (`source_id -> target_id`):** Every relationship is a **one-way arrow**. `Arthur -> Merlin` and `Merlin -> Arthur` are two completely separate records.
2. **Asymmetric (independent values):** Because the arrows are separate, `Arthur -> Merlin` can hold `{"register": "ti", "tone": "furious"}` while `Merlin -> Arthur` holds `{"register": "Vi", "tone": "calm"}`.
3. **Typed Multigraph (`source_id:relation_type->target_id`):** The **relation type** is part of the edge's unique key! That means Mordred can simultaneously hold *two* arrows pointing to Arthur:
   - `char_mordred:stance->char_arthur` (`tone="hostile"`, `register="ti"`) — how Mordred *actually* feels.
   - `char_mordred:facade->char_arthur` (`tone="devoted"`, `register="Vi"`) — the polite mask Mordred *performs* in front of the court.
   - Plus any domain-specific types you invent: `kinship`, `allegiance`, `debt`, or `holds` (inventory).

```mermaid
flowchart LR
    A["Arthur"] -->|"stance: ti, furious"| M["Merlin"]
    M -->|"stance: Vi, calm"| A
    Mo["Mordred"] -->|"stance: ti, hostile (private)"| A
    Mo -.->|"facade: Vi, devoted (performed)"| A
    A ---|"kinship: spouse"| G["Guinevere (off-screen)"]
```

> [!NOTE]
> **Foundations — Sociolinguistics & Dramaturgy**
> Two classic ideas from social science inform `canonarc`'s directed social edges (Tier 2):
> - **Pronouns of Power and Solidarity (Brown & Gilman, 1960):** In their classic study of European T–V pronouns—such as French (*tu/vous*), German (*du/Sie*), Serbian (*ti/Vi*), and Russian (*ty/Vy*)—Brown and Gilman showed that address forms encode two axes: **power** (non-reciprocal, asymmetric: a superior uses *T* while a subordinate replies with *V*) and **solidarity** (reciprocal, symmetric: mutual *T* for intimacy, mutual *V* for distance). Many non-European languages encode similar social hierarchies through broader grammatical and lexical honorific systems, such as Japanese *keigo*. A sudden shift from formal `Vi` to informal `ti` in dialogue is a major dramatic signal—and a notorious failure mode when LLMs translate from English, which lacks a T–V distinction.
> - **Dramaturgy & Impression Management (Erving Goffman, 1956/1959):** In *The Presentation of Self in Everyday Life*, sociologist Erving Goffman distinguished **front-stage** settings (where actors manage impressions for an audience) from **back-stage** regions (where the performance is dropped), and noted that performers can give *cynical* performances they do not privately believe. Adapting this dramaturgical lens to narrative modeling, `canonarc` separates a character's private orientation (`stance`) from their performed public mask (`facade`)—enabling realistic court intrigue, espionage, and white lies.

### On-Stage vs. Off-Stage: 1-Hop Scene Partitioning

Once characters have edges, a subtle retrieval trap appears. Suppose **Arthur** and **Mordred** are talking alone in the Council Chamber, while **Guinevere** is off-screen in the garden. Because Arthur has a `kinship` edge to Guinevere, knowing *about* Guinevere is helpful background context—but she is **not physically standing in the room**!

If the engine dumped Guinevere into `ctx.entities`, the LLM might accidentally write *"Guinevere interrupted Mordred"* even though she is across the castle.

Instead, `StepContext` cleanly splits the graph into **two zones**:

| Zone | `StepContext` Fields | Who / What Belongs Here? |
| :--- | :--- | :--- |
| **Zone 1 — Co-Present Scene** *(On-Stage)* | `ctx.entities`, `ctx.active_edges` | Characters matched in `text`/`mentions` or sharing the active `location_id`, plus edges where **both** endpoints are on-stage. |
| **Zone 2 — 1-Hop Off-Screen Halo** *(Off-Stage)* | `ctx.related_entities`, `ctx.background_edges` | Characters connected by an edge to someone on-stage, but **not** physically present in the scene. |

> [!IMPORTANT]
> **Conceptual Law 3.1 — The 1-Hop Scene Boundary**
> An edge belongs in `active_edges` **only** when both its source and target are co-present in the scene (`ctx.entities`). Edges reaching a neighbor who is off-screen are placed in `background_edges`, and that off-screen neighbor is placed in `related_entities`—never mixed into the physical room. Characters 2 or more hops away are not loaded at all.

---

## 3.3 Worked Pencil-and-Paper Trace

Suppose our Camelot graph has 5 characters and 4 directed edges:
- `Arthur --[stance]--> Merlin`
- `Mordred --[facade]--> Arthur`
- `Arthur --[kinship]--> Guinevere`
- `Guinevere --[stance]--> Lancelot`

Now we query the scene text: *"Arthur spoke sharply with Mordred while Merlin listened."*

Trace where every character and edge lands in `StepContext`:

| Item | On-Stage? | Distance from Scene | Lands In |
| :--- | :-: | :-: | :--- |
| `Arthur`, `Merlin`, `Mordred` | Yes | 0 hops (mentioned) | `ctx.entities` |
| `Arthur --[stance]--> Merlin` | Both on-stage | 0 hops | `ctx.active_edges` |
| `Mordred --[facade]--> Arthur` | Both on-stage | 0 hops | `ctx.active_edges` |
| `Guinevere` | **No** | 1 hop (via Arthur) | `ctx.related_entities` |
| `Arthur --[kinship]--> Guinevere` | One off-screen | 1 hop | `ctx.background_edges` |
| `Lancelot` & `Guinevere -> Lancelot` | **No** | 2 hops | *Not loaded* (bounded!) |

> **Pause & Predict:** Why does `canonarc` stop at **1 hop** (`Guinevere`) instead of walking 2, 3, or 4 hops to load `Lancelot` and the entire Round Table?
>
> <details>
> <summary>Check Answer</summary>
>
> In a connected cast of 100 characters, walking 3 or 4 hops quickly pulls in almost the entire kingdom—blowing up your LLM prompt token budget and distracting the model with irrelevant characters. Stopping at 1 hop keeps every scene's context small, fast, and predictable!
>
> </details>

---

## 3.4 Engineering It in `canonarc`: Building the Social Multigraph

Let us unlock `EdgeDelta` and `StepDelta(edges=[...])`. You commit edges at a causal step via `timeline.commit_step(step, delta=StepDelta(edges=[...]))`, and read them back at any later step (`step > commit_step`):

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")

    # 1. Seed 5 characters at step=0
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred"),
            EntityInput(entity_id="char_guinevere", canonical_name="Guinevere"),
            EntityInput(entity_id="char_lancelot", canonical_name="Lancelot"),
        ],
        step=0,
    )

    # 2. Commit asymmetric and multi-layered edges at step=1
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[
                # Asymmetric Arthur <-> Merlin stances
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "ti", "tone": "furious"},
                ),
                EdgeDelta(
                    source_id="char_merlin",
                    target_id="char_arthur",
                    relation_type="stance",
                    state={"register": "Vi", "tone": "calm"},
                ),
                # Mordred holds BOTH a private 'stance' and a public 'facade' toward Arthur
                EdgeDelta(
                    source_id="char_mordred",
                    target_id="char_arthur",
                    relation_type="stance",
                    state={"register": "ti", "tone": "hostile"},
                ),
                EdgeDelta(
                    source_id="char_mordred",
                    target_id="char_arthur",
                    relation_type="facade",
                    state={"register": "Vi", "tone": "devoted"},
                ),
                # 1-hop off-screen edge (Arthur -> Guinevere) and 2-hop edge (Guinevere -> Lancelot)
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_guinevere",
                    relation_type="kinship",
                    state={"role": "spouse"},
                ),
                EdgeDelta(
                    source_id="char_guinevere",
                    target_id="char_lancelot",
                    relation_type="stance",
                    state={"tone": "warm"},
                ),
            ]
        ),
    )

    # 3. Query Step 2 where Arthur, Merlin, and Mordred are on-stage
    ctx = tl.retrieve_context(
        2,
        RetrievalQuery(text="Arthur glared at Merlin while Mordred bowed deeply."),
    )

    # Zone 1 (On-stage): Arthur, Merlin, Mordred + all 4 edges between them
    assert {e.entity_id for e in ctx.entities} == {"char_arthur", "char_merlin", "char_mordred"}
    assert len(ctx.active_edges) == 4

    # Zone 2 (1-hop off-screen): Guinevere and Arthur->Guinevere ONLY (Lancelot is 2 hops away!)
    assert {e.entity_id for e in ctx.related_entities} == {"char_guinevere"}
    assert len(ctx.background_edges) == 1
    assert ctx.background_edges[0].relation_type == "kinship"

    # 4. Optional filtering: retrieve ONLY 'facade' edges
    facade_ctx = tl.retrieve_context(
        2,
        RetrievalQuery(text="Arthur and Mordred met.", edge_types=("facade",)),
    )
    assert len(facade_ctx.active_edges) == 1
    assert facade_ctx.active_edges[0].state["tone"] == "devoted"
```

---

## 3.5 Design Trade-Offs: What Does *Not* Belong on an Edge?

Two practical rules keep your multigraph clean:
1. **Keep relation types small and consistent:** Prefer a tight vocabulary like `stance`, `facade`, `kinship`, `allegiance`, and `holds` rather than inventing 50 one-off edge names (`"angry_at_for_stealing_horse"`). Put details inside `state={...}`—and put *why* it happened in a plot event (Chapter 4!).
2. **Do not store false beliefs as edges:** If Mordred falsely believes Arthur trusts him, do *not* create a fake `belief_edge` between them. False beliefs and ignorance live in the dedicated epistemic layer we will unlock in Part II.

---

## 3.6 Running Case Study: *The Chronicles of Camelot* (Part 3)

Let us wire up Camelot's court web and also see how **`location_id` co-presence** works: if Mordred is silently standing inside `loc_council_chamber` (recorded in his `state`), passing `RetrievalQuery(..., location_id="loc_council_chamber")` automatically pulls him into the active room even if the paragraph never mentions his name!

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    camelot = world.timeline("main")

    camelot.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"location_id": "loc_council_chamber"}),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"location_id": "loc_council_chamber"}),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred", state={"location_id": "loc_council_chamber"}),
            EntityInput(entity_id="char_guinevere", canonical_name="Guinevere", state={"location_id": "loc_gardens"}),
        ],
        step=0,
    )

    camelot.commit_step(
        1,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"register": "Vi", "tone": "respectful"}),
                EdgeDelta(source_id="char_merlin", target_id="char_arthur", relation_type="stance", state={"register": "Vi", "tone": "paternal"}),
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="stance", state={"register": "ti", "tone": "hostile"}),
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="facade", state={"register": "Vi", "tone": "devoted"}),
                EdgeDelta(source_id="char_arthur", target_id="char_guinevere", relation_type="kinship", state={"role": "spouse"}),
            ]
        ),
    )

    # Notice: the prose mentions ONLY Arthur and Merlin, yet location_id pulls silent roommate Mordred on-stage!
    ctx = camelot.retrieve_context(
        2,
        RetrievalQuery(
            text="Arthur asked Merlin about the northern border.",
            location_id="loc_council_chamber",
        ),
    )

    on_stage = sorted(e.entity_id for e in ctx.entities)
    off_stage = sorted(e.entity_id for e in ctx.related_entities)
    assert on_stage == ["char_arthur", "char_merlin", "char_mordred"]
    assert off_stage == ["char_guinevere"]
    print("On-stage:", on_stage, "| 1-hop off-stage:", off_stage)
```

---

## 3.7 Chapter Summary & Core Laws

- **Directed & Asymmetric:** `A -> B` and `B -> A` are independent edges—letting one character speak in furious `ti` while the other replies in calm `Vi`.
- **Typed Multigraph:** Keying edges by `source_id:relation_type->target_id` lets one pair hold parallel layers such as private `stance` alongside performed `facade`.
- **Conceptual Law 3.1 (The 1-Hop Scene Boundary):** `StepContext` isolates co-present actors (`entities`, `active_edges`) from 1-hop off-screen neighbors (`related_entities`, `background_edges`), while keeping 2+-hop characters out of the prompt.
- **Co-Location Pull:** Passing `location_id` on `RetrievalQuery` brings silent characters sharing the active room onto the stage automatically.

---

## 3.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-3-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 3.1 (Spy Thriller Modeling):** Design the directed edges (specifying `source_id`, `target_id`, `relation_type`, and `state`) for a Cold War thriller where Agent Clara secretly distrusts Handler Viktor, outwardly plays the loyal protégé to Viktor, and Viktor genuinely treats Clara like a daughter.
2. **Exercise 3.2 (1-Hop Partition Trace):** Given edges `A -> B`, `B -> C`, `C -> D`, and `A -> E`, if only `A` and `B` are mentioned in the scene text, list the exact contents of `ctx.entities`, `ctx.related_entities`, `ctx.active_edges`, and `ctx.background_edges`. Which node is omitted completely?
3. **Exercise 3.3 (Edge vs. Entity Attribute):** Should Arthur's `"mood": "furious"` live on `char_arthur.state` or on `char_arthur:stance->char_merlin`? What if Arthur is calm in general, yet cold specifically toward Mordred?

### Tier B — Guided Coding Labs

4. **Exercise 3.4 (Asymmetry Verification):** Write a `:memory:` script with `char_arthur` and `char_merlin`. Commit `char_arthur -> char_merlin` (`tone="suspicious"`, `register="ti"`) and `char_merlin -> char_arthur` (`tone="patient"`, `register="Vi"`) at `step=1`. At `step=2`, update *only* `char_arthur -> char_merlin` to `tone="furious"`, then assert at `step=3` that `char_merlin -> char_arthur` is still `"patient"` and `"Vi"`.
5. **Exercise 3.5 (Silent Roommate via `location_id`):** Seed three characters: two in `loc_tavern` (`char_arthur`, `char_mordred`) and one in `loc_tower` (`char_merlin`), with an edge `char_arthur -> char_merlin`. Query `step=2` with `text="Arthur ordered ale."` and `location_id="loc_tavern"`. Assert that `char_mordred` appears in `ctx.entities` while `char_merlin` appears in `ctx.related_entities`.

### Tier C — Open-Ended Design Challenge

6. **Exercise 3.6 (Exclusive Item Ownership):** Suppose `item_excalibur` can only be held by one character at a time. Compare modeling ownership as an edge (`char_arthur --[holds]--> item_excalibur`) versus an entity state attribute (`item_excalibur.state["holder_id"] = "char_arthur"`). What happens in each design when Arthur hands the sword to Guinevere?

---

[← Previous: Chapter 2](ch02-identity-archetypes-and-mentions.md) | [Book Home](index.md) | [Next: Chapter 4 →](ch04-change-events-and-causality.md)
