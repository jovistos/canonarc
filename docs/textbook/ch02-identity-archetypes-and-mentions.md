[← Previous: Chapter 1](ch01-stories-are-not-chat-logs.md) | [Book Home](index.md) | [Next: Chapter 3 →](ch03-asymmetric-social-multigraph.md)

---

# Chapter 2: Identity, Archetypes, and Surface Mentions

> *"In Chapter 1, the narrator wrote 'Arthur lifted Excalibur.' By Chapter 8, the English text says 'the old wizard bowed to the young king,' while the Serbian draft reads 'Arturu je pružio mač.' A simple dictionary lookup for `'Arthur'` and `'Merlin'` sees neither of them—and the AI invents a brand-new spelling for the king's name."*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapter 1 (`World`, `Timeline`, discrete causal `step`).
> - **Learning Objectives:**
>   1. Separate **stable entity identity** (`entity_id`) from **surface mentions** in prose.
>   2. Model characters, locations, artifacts, and terms with immutable Tier 1 `base_attributes`.
>   3. Register epithets, titles, and grammatical inflections via `AliasRecord`.
>   4. Resolve raw prose into active `StepContext.entities` and control empty-mention fallback behavior.
> - **Theoretical Concepts:** Referential Identity vs. Surface Form; Coreference; Morphological Inflection; Longest-Phrase-First Word-Boundary Matching; Empty-Mention Fallback.
> - **New `canonarc` API Unlocked:** `EntityInput`, `AliasRecord`, `timeline.entities.register()`, `timeline.entities.seed()`, `RetrievalQuery(text=..., mentions=..., fallback_on_empty_mentions=...)`, `StepContext.entities`, `StepContext.resolved_mentions`.

---

## 2.1 The Problem: When `dict["Arthur"]` Meets Real Prose

In Chapter 1 we built an empty timeline with a causal clock. Now we want to populate Camelot with characters, places, and legendary artifacts—and automatically recognize *who* appears in a paragraph so we can fetch their facts.

The first instinct of almost every developer is to store entities in a Python dictionary keyed by name and scan incoming sentences with `if name in text:`. Watch how quickly that naive baseline breaks on three completely ordinary sentences:

```python
naive_cast = {
    "Art": {"role": "King of Camelot"},
    "Merlin": {"role": "Court Wizard"},
    "wizard": {"role": "Generic apprentice"},
}

def naive_find_entities(paragraph: str) -> list[str]:
    return [name for name in naive_cast if name.lower() in paragraph.lower()]

# Failure 1 (Substring Collision): "Art" matches inside "Artifact" and "starting"!
assert "Art" in naive_find_entities("The artifact was starting to glow.")

# Failure 2 (Epithet Shadowing): "the old wizard" refers to Merlin, not a generic apprentice!
hits = naive_find_entities("The old wizard stepped into the council chamber.")
assert "Merlin" not in hits and "wizard" in hits

# Failure 3 (Inflected Case Ending): "Arturu" (dative) only accidentally matches the substring "Art".
assert naive_find_entities("Predao je mač Arturu.") == ["Art"]
```

Three bugs in fifteen lines of code:
1. **Substring collisions:** `"Art"` fires inside `"Artifact"`, and `"Al"` fires inside `"Camelot"` or `"hall"`.
2. **Epithets & titles:** Real authors do not repeat `"Merlin"` six times in one paragraph—they write *"the old wizard"*, *"the Court Wizard"*, or *"the grey-bearded sage"*. Worse, a short generic word (`"wizard"`) can shadow a longer specific phrase (`"the old wizard"`).
3. **Morphological inflections:** In languages with grammatical cases (Serbian, Russian, Polish, German, Finnish, Latin), names change endings depending on grammar (`"Artur"` $\to$ `"Artura"`, `"Arturu"`, `"Arturom"`). Exact matching misses them completely.

---

## 2.2 Conceptual Foundations: Things vs. Names

The cure starts with one clean separation borrowed from both linguistics and database design: **never confuse a *thing* with the *words* people use to refer to it.**

Think of how a passport works:

- **Stable Identity (`entity_id`):** Your passport number (`"char_arthur"`). It never changes, even if you get crowned King, go by a nickname, or get translated into Serbian (`"Artur"`).
- **Immutable Baseline (`base_attributes` — Tier 1):** The fixed facts printed on the passport—grammatical gender (`"M"`), target-language exonym (`"Artur"`), noun declension class (`"type_1"`), or persistent archetype (`"King"`).
- **Surface Realizations (`canonical_name` + `AliasRecord` — Tier 4):** Every phrase in text that points back to that passport number.

```mermaid
flowchart LR
    subgraph Prose["Messy Surface Prose"]
        S1["'Arthur' (canonical name)"]
        S2["'the old wizard' (epithet)"]
        S3["'Court Wizard' (title)"]
        S4["'Arturu' (dative inflection)"]
    end

    subgraph Resolver["Lexical Mention Resolver"]
        R["1. Explicit mentions\n2. Longest-phrase-first word boundaries\n3. Fuzzy inflection fallback"]
    end

    subgraph World["Stable World Identities (Tier 1)"]
        E1["char_arthur\ntarget_name='Artur', gender='M'"]
        E2["char_merlin\ntitle='Court Wizard', gender='M'"]
    end

    S1 & S4 --> R --> E1
    S2 & S3 --> R --> E2
```

### Not Everything Is a Person (`kind`)

A living storyworld contains more than characters. Every entity carries a `kind` string (`"character"` by default, or `"location"`, `"artifact"`, `"faction"`, `"organization"`, `"item"`, `"term"`). Giving places (`loc_council_chamber`) and legendary objects (`item_excalibur`) first-class entity IDs means the resolver spots them in prose just like characters.

### The Five Kinds of Aliases (`AliasRecord.kind`)

| `AliasRecord.kind` | Purpose | Example |
| :--- | :--- | :--- |
| **`"permanent"`** | Standing alternate name or localized exonym | `"Artur"` $\to$ `char_arthur` |
| **`"epithet"`** *(default)* | Descriptive literary phrase used by narrators | `"the old wizard"` $\to$ `char_merlin` |
| **`"title"`** | Formal office or honorific | `"Court Wizard"` $\to$ `char_merlin` |
| **`"inflection"`** | Grammatical case form in inflected languages | `"Arturu"` $\to$ `char_arthur` |
| **`"disguise"`** | Secret persona (*gains special anti-metagaming powers in Part II!*) | `"the grey pilgrim"` $\to$ `char_merlin` |

> [!NOTE]
> **Foundations — Computational Linguistics (Coreference & Morphology)**
> In natural language processing, linking different surface expressions (*"Merlin"*, *"the old wizard"*, *"he"*) to the same real-world referent is called **coreference resolution**. In morphologically rich languages (like Slavic, Uralic, or Romance/Germanic inflected forms), a single proper noun can take 6 to 14 distinct spellings depending on grammatical role (nominative, genitive, dative, instrumental). Tracking inflections explicitly—backed by fuzzy string similarity for unseen endings—prevents silent recall drops in multilingual pipelines.

> [!IMPORTANT]
> **Conceptual Law 2.1 — Longest-Span Word-Boundary Priority**
> Mention resolution scans surface phrases **longest-phrase-first** and enforces **word boundaries** (relaxed automatically for space-less CJK scripts). Therefore, `"Art"` can never falsely trigger inside `"Artifact"`, and `"the old wizard"` always claims its full span before a shorter word like `"wizard"` can match.

---

## 2.3 Worked Pencil-and-Paper Trace

Suppose our world at `step = 0` contains three entities:
- `char_arthur` (`canonical_name="Arthur"`, alias `"Artur"` [`permanent`], alias `"Arturu"` [`inflection`])
- `char_merlin` (`canonical_name="Merlin"`, alias `"the old wizard"` [`epithet`], alias `"Court Wizard"` [`title`])
- `item_excalibur` (`canonical_name="Excalibur"`, `kind="artifact"`)

Now trace `DefaultLexicalResolver` over the sentence:
> *"The old wizard bowed and handed Excalibur to Arturu."*

| Step | Candidate Phrases (Sorted Longest-First) | Match Found? | Resolved Entity | Why |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `"the old wizard"` (14 chars) | **Yes** | `char_merlin` | Exact word-boundary match on epithet alias; claims characters `0..14`. |
| 2 | `"Court Wizard"` (12 chars) | No | — | Not present in text. |
| 3 | `"Excalibur"` (9 chars) | **Yes** | `item_excalibur` | Exact word-boundary match on canonical name. |
| 4 | `"Arthur"` / `"Merlin"` (6 chars) | No | — | Not literally present. |
| 5 | `"Arturu"` (6 chars) | **Yes** | `char_arthur` | Exact word-boundary match on inflection alias (and would even match `"Artur"` via fuzzy fallback!). |

Result: `ctx.entities` contains **all three** entities (`char_arthur`, `char_merlin`, `item_excalibur`)—even though `"Arthur"` and `"Merlin"` never appeared literally in the sentence!

> **Pause & Predict:** What if the next paragraph is pure scenery with **zero** names or aliases—for example: *"Thunder rolled over the stone battlements while rain drenched the courtyard."* What should `ctx.entities` return?
>
> <details>
> <summary>Check Answer</summary>
>
> By default, `RetrievalQuery.fallback_on_empty_mentions` is `"pov_only"` (which we will pair with POV characters in Part II). When no POV is set and no entity is mentioned in `text`, `ctx.entities` returns an **empty list `[]`** so irrelevant characters are not stuffed into a pure scenery prompt! If you *want* every active entity loaded on an empty query (for example, in a debugging inspector), pass `RetrievalQuery(text=..., fallback_on_empty_mentions="all")`.
>
> </details>

---

## 2.4 Engineering It in `canonarc`: Registering & Resolving Entities

Notice the clean naming convention `canonarc` uses across its models:
- **`EntityInput`**: What you **write** when creating an entity (`entity_id`, `canonical_name`, `kind`, `base_attributes`, `state`).
- **`EntityRecord` / `ProjectedEntity`**: What you **read** back from `StepContext.entities` (complete with version metadata).

Let us register Arthur, Merlin, and Excalibur at `step=0` and resolve natural prose at `step=1`:

```python
from canonarc import AliasRecord, RetrievalQuery, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")

    # 1. Register entities with Tier 1 base_attributes and Tier 4 aliases at step=0
    tl.entities.register(
        EntityInput(
            entity_id="char_arthur",
            kind="character",
            canonical_name="Arthur",
            base_attributes={"target_name": "Artur", "gender": "M", "title": "King"},
        ),
        aliases=[
            AliasRecord(alias="Arturu", entity_id="char_arthur", kind="inflection"),
        ],
        step=0,
    )
    tl.entities.register(
        EntityInput(
            entity_id="char_merlin",
            kind="character",
            canonical_name="Merlin",
            base_attributes={"target_name": "Merlin", "gender": "M", "title": "Court Wizard"},
        ),
        aliases=[
            "the old wizard",  # Shorthand string alias (defaults to kind="epithet")
            AliasRecord(alias="Court Wizard", entity_id="char_merlin", kind="title"),
        ],
        step=0,
    )
    tl.entities.register(
        EntityInput(
            entity_id="item_excalibur",
            kind="artifact",
            canonical_name="Excalibur",
            base_attributes={"target_name": "Ekskalibur", "origin": "Lady of the Lake"},
        ),
        step=0,
    )

    # 2. Retrieve context at step=1 (sees everything registered at step < 1, i.e., step=0)
    prose = "The old wizard bowed and handed Excalibur to Arturu."
    ctx = tl.retrieve_context(1, RetrievalQuery(text=prose))

    found_ids = {entity.entity_id for entity in ctx.entities}
    assert found_ids == {"char_arthur", "char_merlin", "item_excalibur"}

    # Inspect how each mention matched (canonical name vs. alias)
    matched_pairs = {(m.surface_text.lower(), m.entity_id) for m in ctx.resolved_mentions}
    assert ("the old wizard", "char_merlin") in matched_pairs
    assert ("excalibur", "item_excalibur") in matched_pairs
    assert ("arturu", "char_arthur") in matched_pairs

    # 3. Pure scenery with no mentions returns [] by default, or all entities with fallback="all"
    empty_ctx = tl.retrieve_context(1, RetrievalQuery(text="Rain fell over the battlements."))
    assert empty_ctx.entities == []

    all_ctx = tl.retrieve_context(
        1,
        RetrievalQuery(text="Rain fell over the battlements.", fallback_on_empty_mentions="all"),
    )
    assert len(all_ctx.entities) == 3
```

You can also pass explicit mentions directly (`RetrievalQuery(mentions=("Arthur", "Court Wizard"))`) when your game UI already knows which NPCs are on screen, or batch-register a whole cast at once using `tl.entities.seed([...], step=0)`.

---

## 2.5 Design Trade-Offs: Lexical Resolution vs. Neural Coreference

Why does `canonarc` resolve mentions at read time using a deterministic lexical scanner + optional `rapidfuzz` inflection fallback, instead of asking an LLM *"Who is in this paragraph?"* on every turn?

- **Speed & Determinism:** Lexical resolution runs in **sub-millisecond time**, completely offline, with zero API cost and 100% reproducible results.
- **Where it needs your help:** Pronouns (*"She turned to him and whispered..."*) carry no character name. In those scenes, you pass either the previous paragraph in `RetrievalQuery(text=current, prev_text=previous)` (a sliding-window mention halo) or explicit `mentions=(...)` from your scene manager.

---

## 2.6 Running Case Study: *The Chronicles of Camelot* (Part 2)

Let us populate Camelot's full Act I cast and locations at `step=0`, then verify that a rich opening paragraph resolves the exact characters and places mentioned:

```python
from canonarc import AliasRecord, RetrievalQuery, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    camelot = world.timeline("main")

    # Seed the main cast and landmarks at step=0
    camelot.entities.seed(
        [
            EntityInput(
                entity_id="char_arthur",
                canonical_name="Arthur",
                base_attributes={"target_name": "Artur", "gender": "M", "title": "King"},
            ),
            EntityInput(
                entity_id="char_guinevere",
                canonical_name="Guinevere",
                base_attributes={"target_name": "Ginevra", "gender": "F", "title": "Queen"},
            ),
            EntityInput(
                entity_id="char_mordred",
                canonical_name="Mordred",
                base_attributes={"target_name": "Mordred", "gender": "M", "title": "Knight"},
            ),
            EntityInput(
                entity_id="loc_council_chamber",
                kind="location",
                canonical_name="Council Chamber",
                base_attributes={"target_name": "Većnica"},
            ),
            EntityInput(
                entity_id="item_excalibur",
                kind="artifact",
                canonical_name="Excalibur",
                base_attributes={"target_name": "Ekskalibur"},
            ),
        ],
        step=0,
    )
    # Register Merlin with his literary epithets
    camelot.entities.register(
        EntityInput(
            entity_id="char_merlin",
            canonical_name="Merlin",
            base_attributes={"target_name": "Merlin", "gender": "M", "title": "Court Wizard"},
        ),
        aliases=[
            AliasRecord(alias="the old wizard", entity_id="char_merlin", kind="epithet"),
            AliasRecord(alias="Court Wizard", entity_id="char_merlin", kind="title"),
        ],
        step=0,
    )

    scene = "Inside the Council Chamber, Arthur awaited the old wizard while Mordred watched from the archway."
    ctx = camelot.retrieve_context(1, RetrievalQuery(text=scene))

    resolved = sorted(e.entity_id for e in ctx.entities)
    assert resolved == ["char_arthur", "char_merlin", "char_mordred", "loc_council_chamber"]
    assert "char_guinevere" not in resolved  # Guinevere was not mentioned in this scene
    print("Camelot scene resolved:", resolved)
```

---

## 2.7 Chapter Summary & Core Laws

- **Separate things from words:** Every entity has one permanent `entity_id`, fixed Tier 1 `base_attributes` (exonyms, gender, archetypes), and zero or more Tier 4 `AliasRecord` surface phrases.
- **Model the whole world:** Characters, locations, artifacts, factions, and glossary terms all share the same unified entity model via `kind`.
- **Conceptual Law 2.1 (Longest-Span Word-Boundary Priority):** Multi-word epithets match longest-phrase-first on word boundaries, preventing substring collisions (`"Art"` inside `"Artifact"`) and phrase shadowing.
- **Control empty scenes:** `fallback_on_empty_mentions` lets you keep pure scenery prompts lean (`"none"` / `"pov_only"`) or load the full cast for inspection (`"all"`).

---

## 2.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-2-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 2.1 (Schema Design):** You are adapting a sci-fi space opera into `canonarc`. Classify each of the following as an `EntityInput` (and pick its `kind`), a `base_attributes` field, or an `AliasRecord` (and pick its `kind`):
   - *Captain Lyra Vance*
   - *The Iron Admiral* (her fearsome nickname)
   - *Starship Hyperion*
   - *Her grammatical gender (`F`) and target-language name (`Lira`)*
2. **Exercise 2.2 (Span Resolution Trace):** Suppose `char_1` has alias `"King"` and `char_2` has alias `"King of the North"`. Under Conceptual Law 2.1, which entity matches the sentence *"The King of the North entered alone"*—and why?
3. **Exercise 2.3 (Immutable vs. Mutable):** Why does `"gender": "M"` belong in `base_attributes`, whereas `"mood": "furious"` does **not**? (Hint: Think about how often each changes across 100 scenes.)

### Tier B — Guided Coding Labs

4. **Exercise 2.4 (Multilingual Inflections):** Write a `:memory:` script that registers `char_guinevere` (`canonical_name="Guinevere"`, `base_attributes={"target_name": "Ginevra", "gender": "F"}`) with two `"inflection"` aliases (`"Ginevru"`, `"Ginevrom"`). Query with `RetrievalQuery(text="Artur je razgovarao sa Ginevrom.")` and assert `char_guinevere` resolves.
5. **Exercise 2.5 (Explicit Mentions + Fallback Comparison):** Register two characters (`char_arthur`, `char_merlin`) at `step=0`. At `step=1`, run three queries on the text `"Snow covered the courtyard."`: (a) default `RetrievalQuery(text=...)`, (b) `RetrievalQuery(text=..., mentions=("Arthur",))`, and (c) `RetrievalQuery(text=..., fallback_on_empty_mentions="all")`. Assert the exact entity count returned by each (`0`, `1`, `2`).

### Tier C — Open-Ended Design Challenge

6. **Exercise 2.6 (Ambiguous Titles):** In a long fantasy trilogy, two different characters hold the title `"the High Marshal"`—Lord Gareth in Chapters 1–10, and Lady Sera in Chapters 11–30 after Gareth retires. Using only what you know about discrete `step` and `AliasRecord`, sketch how you would prevent Chapter 15 from resolving `"the High Marshal"` to Gareth (we will see the exact mechanism—*tombstones*—in Chapter 4!).

---

[← Previous: Chapter 1](ch01-stories-are-not-chat-logs.md) | [Book Home](index.md) | [Next: Chapter 3 →](ch03-asymmetric-social-multigraph.md)
