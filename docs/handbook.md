# `canonarc` Handbook: Comprehensive Tutorial & Architectural Study Book

> **A complete, ground-up guide to the design philosophy, mathematical foundations, pluggable causal lineage storage (with built-in zero-infra SQLite), anti-drift voice bank, epistemic POV projection, LLM extraction pipelines, and time-travel mechanics of stateful narrative intelligence.**

---

## How to Use This Book

- **Building an app right now?** Start with **Chapter 0** (motivation, 4-layer mental model, and 20-line Hello World), skim **Chapter 1** (6-tier model & `TierProfile` matrix), and jump to **Chapter 6** (LLM loops), **Chapter 7** (production guardrails), and **Chapter 8** (complete runnable Arthur & Merlin capstone).
- **Studying the architecture or extending `canonarc`?** Read straight through **Chapters 1–5** for the SQLite Schema v3, recursive lineage CTE trace, Voice Bank math, 4-signal episodic ranker, and epistemic projection rules.
- **Hands-on notebooks:** Pair this book with the 4 offline-runnable Jupyter notebooks in [`examples/`](../examples/README.md).

---

## Table of Contents

1. [Chapter 0: The Problem Space, Motivation & 60-Second Mental Model](#chapter-0-the-problem-space-motivation--60-second-mental-model)
2. [Chapter 1: The Core Ontological Model (The 6-Tier Superset & Tier Profiles)](#chapter-1-the-core-ontological-model-the-6-tier-superset--tier-profiles)
3. [Chapter 2: The Storage Engine, SQLite Schema v4 & Recursive Lineage CTE](#chapter-2-the-storage-engine-sqlite-schema-v4--recursive-lineage-cte)
4. [Chapter 3: Causal Time Travel, Branching, Flashbacks & Resumable Checkpoints](#chapter-3-causal-time-travel-branching-flashbacks--resumable-checkpoints)
5. [Chapter 4: Mention Resolution, The Voice Bank, Anti-Drift Gates & Embedders](#chapter-4-mention-resolution-the-voice-bank-anti-drift-gates--embedders)
6. [Chapter 5: Tier 6 Episodic Event Ledger, Epistemic Visibility & POV Projection](#chapter-5-tier-6-episodic-event-ledger-epistemic-visibility--pov-projection)
7. [Chapter 6: The Live LLM Loop — Transactions, Extractors, Adapters & Hooks](#chapter-6-the-live-llm-loop--transactions-extractors-adapters--hooks)
8. [Chapter 7: Production Operations — Series Bibles, Deterministic QA Repair Loops & Entity Hygiene](#chapter-7-production-operations--series-bibles-deterministic-qa-repair-loops--entity-hygiene)
9. [Chapter 8: End-to-End Capstone & CLI Debugging — The Arthur & Merlin Case Study](#chapter-8-end-to-end-capstone--cli-debugging--the-arthur--merlin-case-study)
10. [Chapter 9: Scaling, Benchmarks, Symptom-to-Cure Reference & Diagnostic Labs](#chapter-9-scaling-benchmarks-symptom-to-cure-reference--diagnostic-labs)

---

## Chapter 0: The Problem Space, Motivation & 60-Second Mental Model

> **Learning Objectives:** Understand the 6 architectural failure modes of chatbot memory frameworks in narrative domains, `canonarc`'s 4 design invariants, its 4-layer architecture and Pydantic model lifecycle, and run a 20-line offline Hello World before diving into internals.

### 0.1 Why Existing LLM Memory Frameworks Fail in Narratives

In the modern LLM ecosystem, memory frameworks such as `mem0`, `zep`, and `langmem` are ubiquitous. However, they were engineered primarily for **conversational support chatbots and enterprise assistants**.

When engineers apply conversational memory engines to **Interactive Fiction (IF), Visual Novels (Ren'Py / Ink), Sequential Game Localization, Multi-Agent Social Simulations, TTRPG Game Masters, or Creative Writing Co-Pilots**, the system breaks down along six architectural fault lines:

```mermaid
flowchart LR
    H1["Conventional Chatbot Memory (mem0, Zep, LangMem)"] ~~~ H2["Narrative Failure Mode"] ~~~ H3["canonarc Architecture"]

    A1["1. Continuous Wall-Clock Time"] --> E1["Breaks on discrete turns, scenes, and ticks"] -.-> B1["Discrete causal steps (step: int) + story_time"]
    A2["2. Global Semantic Vector Search"] --> E2["Spoiler leakage (future spills into past)"] -.-> B2["Causal lineage cutoff (step less than current_step)"]
    A3["3. Flat Symmetric Entity Graph"] --> E3["Cannot express asymmetric A to B vs B to A"] -.-> B3["Directed multigraph (stance / facade)"]
    A4["4. Unfiltered History Injection"] --> E4["Error compounding and voice drift"] -.-> B4["2-stage anti-drift gate + dyadic voice cascade"]
    A5["5. Linear Append-Only History"] --> E5["No save slots, undo, or branching"] -.-> B5["Zero-copy SQLite lineage tree + sub-1ms rollback"]
    A6["6. State-Only Memory (No Ledger)"] --> E6["Causes erased on reset and metagaming"] -.-> B6["Tier 6 episodic ledger + per-POV projection"]

    classDef header fill:#0f172a,stroke:#475569,color:#f8fafc
    classDef chatbot fill:#1e293b,stroke:#64748b,color:#e2e8f0
    classDef failure fill:#3b1d2a,stroke:#f43f5e,color:#ffe4e6
    classDef canonarc fill:#1e1b4b,stroke:#6366f1,color:#e0e7ff

    class H1,H2,H3 header
    class A1,A2,A3,A4,A5,A6 chatbot
    class E1,E2,E3,E4,E5,E6 failure
    class B1,B2,B3,B4,B5,B6 canonarc
```

#### 1. Discrete Causal Time vs. Continuous Wall-Clock Time
- **Chatbots:** Operate on real-world timestamps (`2026-11-12T08:30:00Z`).
- **Narratives:** Operate on **discrete causal steps** (`step: int`) representing turns, scenes, chunks, or simulation ticks. Step 85 occurs strictly after Step 84, whether the player paused for 5 seconds or 3 weeks.
- **Two Independent Clocks (`step` vs. `story_time`):** Stories often jump backward in time (flashbacks) even though the reader is still moving forward through the book. `canonarc` tracks these as two separate concepts:
  - **`step` (reading / telling order):** The sequence in which scenes appear to the reader or player (`step 1` $\to$ `step 2` $\to$ `step 3`). This *always* counts upward and controls **when the audience learns a fact**.
  - **`story_time` (in-world calendar):** When an event actually happened inside the story's universe (e.g., `"Day 4"` or `"10 years earlier"`).
  - **Concrete example:** Imagine Arthur is currently `"furious"` in Chapter 3 (`step = 29`, `story_time = "Day 4"`). In Chapter 4 (`step = 30`), the story cuts to a flashback (`story_time = "10 years earlier"`) showing young Arthur taking a secret oath when he was `"naive"`. Because `step` and `story_time` are separate:
    1. **No spoilers for earlier chapters:** The oath wasn't revealed until `step = 30`, so querying `step = 20` still cannot see it.
    2. **Available going forward:** From `step = 31` onward, the engine can recall the oath.
    3. **Present-day state stays intact:** Marking the scene `is_flashback=True` records the past event without overwriting Arthur's present-day `"furious"` mood with his 10-years-ago `"naive"` mood.

#### 2. The Semantic Spoiler Trap (Temporal Incoherence)
Standard RAG indexes all chunks into one flat vector store. If a query at Chapter 2 asks *"Why is the old advisor so suspicious?"*, semantic similarity can pull a Chapter 15 revelation where the advisor is exposed as a spy. Injecting future events destroys dramatic tension and narrative causality.

#### 3. The Flat Entity Fallacy & Asymmetric Stance
Chatbots treat relationships as symmetric facts (*"Arthur and Merlin know each other"*). In drama, localization, and social simulations, relationships must be **directed**, **asymmetric**, and **typed**:
- **Directed** *(structure)*: Every edge has an explicit direction (`source_id -> target_id`), so `Arthur -> Merlin` and `Merlin -> Arthur` are stored independently.
- **Asymmetric** *(values)*: Because directions are separate, `A -> B` does not have to match `B -> A`—one character can be furious and informal while the other remains calm and formal.
- **Typed** *(multiple layers)*: Each edge carries a `relation_type` (keyed as `source_id:relation_type->target_id`), letting the same pair hold multiple concurrent relationships—such as `stance`, `facade`, or `kinship`—without overwriting each other. Stale or false beliefs about an edge live in the separate epistemic layer.

For example:
- **Arthur $\to$ Merlin (`stance`):** furious, informal register (`"ti"`), distrustful.
- **Merlin $\to$ Arthur (`stance`):** calm, formal register (`"Vi"`), paternal.
- **Mordred $\to$ Arthur (`facade` vs. `stance`):** outwardly devoted and formal (`facade`), secretly hostile (`stance`).

#### 4. The Self-Conditioning / Generation Drift Loop
When past LLM outputs are naively retrieved as few-shot dialogue exemplars, **Error Compounding** sets in:
1. In Scene 3, the LLM writes a bland, cliché line.
2. In Scene 7, vector retrieval surfaces that bland line as an exemplar of the character's voice.
3. The LLM imitates its own mediocrity. By Scene 20, every character sounds like generic assistant prose.

#### 5. Branching Multiverses & Zero-Latency Rollback
In games, visual novels, and counterfactual simulations:
- Players scroll backward to undo choices (`rollback_to`).
- Stories fork into parallel routes (*"Betray the King"* vs. *"Stay Loyal"*).
- Requiring a separate graph database (Neo4j), vector database (Qdrant/Pinecone), and document store just to ship a desktop game save file is operationally unviable.

#### 6. The State-Only Markovian Trap & Omniscient Metagaming
When Arthur's mood cools back to `"calm"` at Step 90, a state-only store erases the fact that he was `"furious"` at Step 82—and forgets *why*. Worse, omniscient memory leaks secret events to characters who were never in the room, causing NPCs to metagame.

### 0.2 The Four Guiding Principles of `canonarc`

1. **Zero-Infra Portability by Default, Pluggable Storage by Design:** Out of the box, the entire multiverse of timelines, graph revisions, episodic events, FTS5 indexes, and embeddings resides in one standard SQLite file (`story.sqlite` or `:memory:`) via `SQLiteStore`, with minimal dependencies (`pydantic`, `numpy`, `rapidfuzz`, stdlib `sqlite3`). Underneath, all persistence goes through a narrow `StorageBackend` protocol (`World(backend)`), keeping the engine open to custom relational or remote backends without changing application code. *([Chapter 2](#chapter-2-the-storage-engine-sqlite-schema-v4--recursive-lineage-cte))*
2. **Strict Causal Lineage Boundary (No Spoilers):** When generating Step 10, the engine only sees history from earlier steps ($\text{record.step} < \text{step}$, `inclusive=False`), so future events can never leak backward. Pass `inclusive=True` only when you intentionally want to inspect the state *after* Step 10 commits. *([Chapter 2](#chapter-2-the-storage-engine-sqlite-schema-v4--recursive-lineage-cte), [Chapter 3](#chapter-3-causal-time-travel-branching-flashbacks--resumable-checkpoints))*
3. **Deterministic Linguistic & Voice Gating (No Drift):** Past dialogue is not blindly recycled as style examples—lines must first pass length and distinctiveness checks (**Gate 1**) and a quality threshold (**Gate 2**) before being saved. At retrieval time, hard rules like grammatical register (`Vi` vs. `ti`) are enforced before vector similarity ranking. *([Chapter 4](#chapter-4-mention-resolution-the-voice-bank-anti-drift-gates--embedders))*
4. **Epistemic & Causal Grounding (No Metagaming):** Story events are stored as dedicated multi-character (*N-ary*) records linked to the state changes they caused (`caused_by_episode_id`). A unified `epistemic_states` layer tracks *who actually knows what*—supporting private/nested beliefs, $O(N)$ common knowledge, stale watermarks, and deceptive cover stories—so you can project the entire world through one character's point of view (**POV projection**). *([Chapter 5](#chapter-5-tier-6-episodic-event-ledger-epistemic-visibility--pov-projection))*

### 0.3 When *Not* to Use `canonarc`

> [!NOTE]
> `canonarc` is intentionally scoped to storyworlds, simulations, and discrete-step pipelines. Choose a different tool for:
> - **Continuous wall-clock CRM / enterprise chatbot logs:** Systems centered on real-world bi-temporal timestamps (`t_valid`/`t_invalid`) like Graphiti or Zep are a better fit.
> - **Million-document static corpus RAG or arbitrary multi-hop Cypher/PageRank QA:** `canonarc` uses SQLite FTS5 pre-filtering + in-memory NumPy scoring over storyworld-scale histories and 1-hop graph expansion. Use a dedicated vector DB or full graph DB for static web-scale corpora.

### 0.4 The 60-Second Mental Model & Hello World

Before diving into the 6 tiers and SQL internals, keep two structural invariants in mind:

#### 1. Four Strict Architectural Layers (`Layer 0–3`)

```mermaid
flowchart TB
    L3["Layer 3 — Workflows & Toolkits<br/>StepRunner • PromptAdapters • BibleService • VerificationService • ToMService"]
    L2["Layer 2 — Engine & Epistemics<br/>World (composition root) • Timeline handles • WritePipeline • EpistemicProjector"]
    L1["Layer 1 — Pluggable Storage<br/>StorageBackend protocol • Built-in SQLiteStore (Schema v3, 9 tables, recursive CTE, FTS5)"]
    L0["Layer 0 — Pure Policy & Models<br/>WorldPolicy (frozen, JSON-serializable) • Input / Delta / Record / Projected Pydantic schemas"]

    L3 --> L2 --> L1 --> L0
```

- **Engine (`Layer 2`) never calls an LLM.** `World` and `Timeline` are deterministic, zero-network state machines. All LLM extraction, prompt rendering, Bible bootstrapping, and QA auditing live cleanly in `Layer 3`.

#### 2. The Pydantic Model Lifecycle (`*Input` $\to$ `*Delta` $\to$ `*Record` $\to$ `Projected*`)

| Model Suffix | Purpose | Examples |
| :--- | :--- | :--- |
| **`*Input`** | Write-side creation payload (no timeline/step assigned yet) | `EntityInput`, `EpisodeInput` |
| **`*Delta`** | Incremental mutation bundle committed at a `step` | `EntityDelta`, `EdgeDelta`, `StepDelta` |
| **`*Record`** | Stored ground truth returned from SQLite (with lineage & trajectory) | `EntityRecord`, `DirectedEdgeRecord`, `EpisodeRecord` |
| **`Projected*`** | Read-time POV-filtered view (disguises masked, secrets redacted, beliefs applied) | `ProjectedEntity`, `ProjectedEpisode` (inside `StepContext`) |

#### 3. 20-Line Offline Hello World

Run this anywhere—no API keys, no external servers, no files written to disk:

```python
from canonarc import EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    tl.entities.register(EntityInput(entity_id="char_mordred", canonical_name="Mordred"), step=0)

    # Commit a secret council event at Step 1 witnessed ONLY by Arthur
    tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_secret_1",
                    predicate="discovery",
                    summary="Arthur hid the dragon prophecy beneath the council altar.",
                    participants={"char_arthur": "actor"},
                    witnesses=["char_arthur"],
                    salience=9.0,
                )
            ]
        ),
    )

    # Query Step 2 through two different POV lenses
    arthur_ctx = tl.retrieve_context(2, RetrievalQuery(text="Arthur and Mordred met.", pov=POVSpec.single("char_arthur")))
    mordred_ctx = tl.retrieve_context(2, RetrievalQuery(text="Arthur and Mordred met.", pov=POVSpec.single("char_mordred")))

    assert len(arthur_ctx.episodes) == 1   # Arthur recalls the hidden prophecy
    assert len(mordred_ctx.episodes) == 0  # Mordred was not a witness -> zero metagaming!
```

---

## Chapter 1: The Core Ontological Model (The 6-Tier Superset & Tier Profiles)

> **Learning Objectives:** Master the 6-tier data hierarchy in [`src/canonarc/models/`](../src/canonarc/models), see how causal provenance connects state to events, and choose the right `TierProfile` for your domain's latency and token budget.

`canonarc` models narrative state as a **6-Tier Architectural Superset**. Rather than flattening everything into text chunks or a single JSON blob, each kind of narrative truth lives at its natural level of abstraction:

```mermaid
erDiagram
    ENTITY_RECORD ||--o{ ALIAS_RECORD : "Tier 4: 1-hop aliases & disguises"
    ENTITY_RECORD ||--o{ DIRECTED_EDGE : "Tier 2-3: source_id -> target_id"
    ENTITY_RECORD ||--o{ VOICE_EXEMPLAR : "Tier 5: speaker_id / addressee_id"
    EPISODE_RECORD ||--o{ ENTITY_RECORD : "caused_by_episode_id"
    EPISODE_RECORD ||--o{ DIRECTED_EDGE : "caused_by_episode_id"
    EPISODE_RECORD ||--o{ EPISTEMIC_STATE : "target_type='episode' (active / forgotten / suppressed)"
    ENTITY_RECORD ||--o{ EPISTEMIC_STATE : "observer_chain / group_members"
```

**Reading the ER Diagram (`||--o{` means "one-to-many", i.e., one left record can link to zero or many right records):**

- **The 6 Nodes (Core Records):**
  - **`ENTITY_RECORD`** — A thing in the story world: character, location, faction, organization, artifact, or term (e.g., *Arthur*, *Merlin*, *Excalibur*).
  - **`ALIAS_RECORD`** — An alternate name, title, epithet, or disguise resolving to an entity (e.g., `"the old wizard"` or `"the grey pilgrim"` $\to$ *Merlin*).
  - **`DIRECTED_EDGE`** — A one-way, typed relationship from one entity to another (e.g., `Arthur --[stance]--> Merlin`).
  - **`VOICE_EXEMPLAR`** — A vetted historical dialogue line in the Tier 5 Voice Bank (text, speaker, addressee, register, tone).
  - **`EPISODE_RECORD`** — A plot event (e.g., `ep_arg_82`: *"Arthur confronted Merlin over the concealed dragon prophecy"*).
  - **`EPISTEMIC_STATE`** — A unified belief record (`epistemic_states` + `epistemic_group_members`) storing *who* knows about an `entity`, `edge`, `alias`, or `episode`, *how* they learned it, whether it is active or forgotten, and any stale watermark (`as_of_step`) or false-belief override (`believed_payload`). *(Full taxonomy in Chapter 5.1.)*

- **The 7 Edges (Relationships):**

| Relationship | Meaning | Example |
| :--- | :--- | :--- |
| `ENTITY_RECORD \|\|--o{ ALIAS_RECORD` | One entity can have many aliases or disguises. | Merlin has `"the old wizard"` and `"the grey pilgrim"`. |
| `ENTITY_RECORD \|\|--o{ DIRECTED_EDGE` | One entity can hold many outgoing/incoming directed relationships. | Arthur has a `stance` edge to Merlin; Mordred has both a `stance` and a `facade` edge to Arthur. |
| `ENTITY_RECORD \|\|--o{ VOICE_EXEMPLAR` | One character can have many saved dialogue examples (as `speaker_id` or `addressee_id`). | Arthur has formal lines to Merlin and furious lines to Merlin. |
| `EPISODE_RECORD \|\|--o{ ENTITY_RECORD` | One event can **cause** many entity state updates (via `caused_by_episode_id`). | `ep_arg_82` caused `Arthur.mood` to become `"furious"`. |
| `EPISODE_RECORD \|\|--o{ DIRECTED_EDGE` | One event can also **cause** many relationship updates (via `caused_by_episode_id`). | `ep_arg_82` also caused `Arthur -> Merlin` trust to drop. |
| `EPISODE_RECORD \|\|--o{ EPISTEMIC_STATE` | One event has many per-observer or group knowledge entries. | For `ep_arg_82`: `[Arthur, Merlin]` = `group`/`perception` (`aligned`), Mordred = `chain`/`testimony` with cover-story `believed_payload` (`deceived`). |
| `ENTITY_RECORD \|\|--o{ EPISTEMIC_STATE` | One character (observer) participates in many belief chains or common-knowledge groups across targets. | Mordred has a `deceived` belief for `ep_arg_82`, a `perception` belief for `ep_banquet_12`, etc. |

```
┌───────────────────────────────────────────────────────────────────┐
│ Tier 6: Episodic Event Ledger (N-ary Events, Provenance, POV)     │
├───────────────────────────────────────────────────────────────────┤
│ Tier 5: Gated Voice Bank (Empirical Style & Syntax Anchors)       │
├───────────────────────────────────────────────────────────────────┤
│ Tier 4: Temporal Versioning, 1-Hop Coreference & Scene Partition  │
├───────────────────────────────────────────────────────────────────┤
│ Tier 3: Rolling State Deltas & Windowed Trajectories (prior_state)│
├───────────────────────────────────────────────────────────────────┤
│ Tier 2: Pairwise Directed Edges (stance, facade, kinship...)        │
├───────────────────────────────────────────────────────────────────┤
│ Tier 1: Base Entity Attributes (Immutable Archetypes & Grammar)   │
└───────────────────────────────────────────────────────────────────┘
```

### Tier 1: Base Entity Attributes (`EntityRecord.base_attributes`)
Entities represent characters, factions, organizations, locations, artifacts, or glossary terms (`kind: str = "character"`). Tier 1 attributes are seeded at `step = 0` and hold baseline invariants:
- Grammatical gender, declension class, and target-language exonyms (`"Arthur"` $\to$ `"Artur"`).
- Character archetypes, titles, and persistent physical traits.

```python
from canonarc.models import EntityInput

arthur = EntityInput(
    entity_id="char_arthur",
    kind="character",
    canonical_name="Arthur",
    base_attributes={"target_name": "Artur", "gender": "M", "declension": "type_1", "title": "King"},
    state={"mood": "calm", "location_id": "loc_council_chamber"},
    private_state={"secret_fear": "merlin_betrayal"},  # Hidden from non-POV observers
)
```

### Tier 2: Pairwise Directed Edges (`DirectedEdgeRecord`)
Relationships are directed, typed multigraph edges keyed by `source_id:relation_type->target_id`. Because `relation_type` is part of the key, a single pair of characters can simultaneously hold multiple independent edges:
- `stance`: Private interpersonal attitude and grammatical register (e.g., `register: "ti" | "Vi"`, `tone: "furious"`, `trust: -0.6`).
- `facade`: Outwardly performed politeness or loyalty that conceals a private `stance` from non-POV observers.
- Stale/false beliefs about an entity's state are **not** edges; store them as `EpistemicUpdate(scope="chain", target_type="entity", target_key="<entity_id>", believed_payload={...})` so POV projection can override ground truth.
- Domain-specific types: `kinship`, `debt`, `allegiance`, `holds` (inventory).

```python
from canonarc.models import EdgeDelta

# Arthur -> Merlin: informal & furious; Merlin -> Arthur remains independent
arthur_to_merlin = EdgeDelta(
    source_id="char_arthur",
    target_id="char_merlin",
    relation_type="stance",
    state={"register": "ti", "tone": "furious", "trust": -0.5},
    caused_by_episode_id="ep_arg_82",
    reason="Discovered Merlin concealed the dragon prophecy",
)
```

### Tier 3: Rolling State Deltas & Windowed Trajectories (`EntityDelta`, `EdgeDelta`, `StepDelta`)
`canonarc` uses **Resolve-on-Write** materialization: when a `StepDelta` containing `EntityDelta(entity_id="char_arthur", state={"mood": "calm"})` (with `merge_state=True`) is committed through `WritePipeline`, it fetches Arthur's active state along the lineage, merges the patch, and appends a complete materialized JSON snapshot into `graph_revisions`.

On read, SQL window functions automatically populate three trajectory fields on every `EntityRecord` and `DirectedEdgeRecord`:
- `prior_state`: The state dictionary immediately before the current revision.
- `prior_step`: The causal step at which `prior_state` took effect.
- `revision_count`: Total number of revisions along this lineage up to the query step.

When Arthur cools to `"calm"` at Step 90, the prompt automatically renders `mood: calm (was: furious at step 82)` without a second database query.

> [!TIP]
> To remove an entity or close an edge (such as transferring an exclusive item to another character), pass `remove=True` on `EntityDelta` or `EdgeDelta`. This appends a **tombstone** (`is_tombstone = 1`) at the current step—erasing it from future queries while keeping history before that step intact for time travel.

### Tier 4: Temporal Versioning, 1-Hop Coreference & Scene Partitioning (`AliasRecord`, `StepContext`)
Tier 4 resolves surface epithets, titles, inflections, and disguises (`"the old wizard"`, `"the grey pilgrim"` $\to$ `char_merlin`) via `AliasRecord`:

```python
from canonarc import AliasRecord

disguise = AliasRecord(
    alias="the grey pilgrim",
    entity_id="char_merlin",
    kind="disguise",                      # "permanent" | "epithet" | "disguise" | "title" | "inflection"
    persona_name="The Grey Pilgrim",
)
# Piercing the disguise is recorded via epistemic_states (target_type="alias")
```

During `retrieve_context()`, Tier 4 cleanly partitions the resolved graph into two zones inside `StepContext`:
- **Co-present scene (`ctx.entities`, `ctx.active_edges`):** Characters matched in `text`/`mentions`, sharing the active `location_id`, or included via `fallback_on_empty_mentions`. Only these characters appear in active scene blocks and `| ignorant:` dramatic irony tags.
- **1-hop off-screen neighbors (`ctx.related_entities`, `ctx.background_edges`):** Characters connected by an edge to someone in the scene, but not physically present. Keeping them separate prevents off-screen characters from polluting scene presence or causal episode pinning.

### Tier 5: Gated Dynamic Voice Bank (`VoiceExemplar`, `DialogueCandidate`)
Stores vetted historical dialogue lines with `speaker_id`, optional `addressee_id`, `metadata` (such as `register` and `tone`), `quality_score`, `distinctiveness_score`, and a float32 embedding vector. Covered in depth in **Chapter 4**.

### Tier 6: Episodic Event Ledger (`EpisodeInput` / `EpisodeRecord`, `EpistemicUpdate`)
Stores immutable N-ary plot events with semantic participant roles (e.g., `{"char_arthur": "giver", "item_excalibur": "instrument", "char_guinevere": "recipient"}`), explicit `witnesses`, optional diegetic coordinates (`story_time`, `chapter_id`, `scene_id`), and `salience` ($\in [0.0, 10.0]$). Write-side payloads use `EpisodeInput`; the engine stamps `timeline_id`, `step`, and same-step insertion order `seq` to produce `EpisodeRecord`, while unified higher-order beliefs live in `epistemic_states`. Covered in depth in **Chapter 5**.

### 1.7 Choosing Your Tier Profile (`TierProfile` & Cost/Latency Budgeting)

Most applications do **not** need all 6 tiers enabled on day one. `GraphPolicy` ([`policy.py`](../src/canonarc/policy.py)) lets you activate only the tiers you need—which automatically prunes unused fields from LLM extraction JSON schemas, skips unnecessary retrieval queries, and trims prompt token budgets:

- **`TierProfile.LEXICON_ONLY`** (`GraphPolicy.lexicon_only()`): Tiers **1 + 4** (glossary, exonyms, aliases, inflections, checkpoints). Zero LLM delta extraction overhead.
- **`TierProfile.STATE_ONLY`** (`GraphPolicy.state_only()`): Tiers **1–4** (adds directed edges and rolling state trajectories; skips Voice Bank & Episodic Memory).
- **`TierProfile.FULL`** (`GraphPolicy.full()`): Tiers **1–6** (full narrative, voice, and epistemic engine).
- **Custom subsets** (`GraphPolicy.with_tiers((1, 2, 3, 4, 6))`): Enable any subset containing Tier 1 (for example, `narrative_tom_config()` disables Tier 5 Voice Bank while keeping Tier 6 epistemics).

| Use Case | Recommended Tiers | Policy Factory & Adapter | Why |
| :--- | :--- | :--- | :--- |
| **Static Glossary / Terminology QA** | Tiers 1, 4 (`LEXICON_ONLY`) | `WorldPolicy.lexicon_only()` + `TranslationAdapter(lexicon_only=True)` | Deterministic exonyms, grammatical gender, and inflections with zero extraction LLM cost. |
| **Literary / Game Translation** | Tiers 1–6 (or 1, 2, 4, 5) | `translation_config()` + `TranslationAdapter()` | Prioritizes target names, declensions, `Vi`/`ti` register, and target-language voice anchors. |
| **Visual Novel / Branching RPG** | Tiers 1–6 (`FULL`) | `interactive_fiction_config()` + `InteractiveFictionAdapter()` | Needs `<1ms` rollback, save-slot snapshots, disguises, facades, and anti-metagaming POV. |
| **Multi-Agent Social Simulation** | Tiers 1, 2, 3, 6 (`CoLocationObservabilityPolicy`) | `simulation_config()` + `SimulationAdapter()` | Auto-derives room common knowledge; skips literary voice gating if agents emit structured actions. |
| **Multi-Party Dialogue / ToM Benchmarks** | Tiers 1–4 + 6 (`epistemic_default="closed"`) | `conversational_config()` / `narrative_tom_config()` + `ConversationalAdapter()` / `NarrativeToMAdapter()` | Strict closed-world higher-order chains (`mordred>arthur`), absence gaps, and slim extraction schema. |

---

## Chapter 2: The Storage Engine, SQLite Schema v4 & Recursive Lineage CTE

> **Learning Objectives:** Understand the 10 tables of SQLite **Schema v4** in [`src/canonarc/store/`](../src/canonarc/store), the pluggable `StorageBackend` repository contract, why different tiers use different primary-key strategies, and trace the recursive lineage CTE row by row.

### 2.1 Pluggable `StorageBackend` & The 10-Table SQLite Schema (Schema v4)

`World(backend)` delegates all persistence through the `StorageBackend` protocol—8 typed domain repositories (`timelines`, `graph`, `epistemics`, `episodes`, `voice`, `commitments`, `checkpoints`, `metadata`) plus atomic `transaction()`, `revision_stamp()`, `list_mutation_steps()`, and optional capability protocols (`SnapshotExportableRepo`, `ReindexableRepo`). See [Extending `canonarc`](extending-canonarc.md) to plug in a custom database backend.

Out of the box, `SQLiteStore` stores the entire multiverse in one WAL-friendly SQLite file (**Schema v4**, `PRAGMA foreign_keys = ON`, 9 regular tables + 1 FTS5 virtual table):

```sql
-- 1. Copy-on-Write Timeline Tree (DAG of branches)
CREATE TABLE IF NOT EXISTS timelines (
    timeline_id TEXT PRIMARY KEY,
    parent_id   TEXT REFERENCES timelines(timeline_id),
    fork_step   INTEGER,
    metadata    TEXT NOT NULL DEFAULT '{}'
);

-- 2. Unified Append-Only Materialized Revisions (Entities, Typed Edges, Aliases)
CREATE TABLE IF NOT EXISTS graph_revisions (
    revision_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    timeline_id   TEXT NOT NULL REFERENCES timelines(timeline_id),
    step          INTEGER NOT NULL,
    record_type   TEXT NOT NULL, -- 'entity' | 'edge' | 'alias'
    subject_key   TEXT NOT NULL, -- 'char_arthur' | 'char_arthur:stance->char_merlin' | 'char_merlin:the old wizard'
    relation_type TEXT,          -- 'stance', 'facade', 'kinship'; NULL for entity/alias
    source_id     TEXT,
    target_id     TEXT,
    is_tombstone  INTEGER NOT NULL DEFAULT 0,
    valid_until_step INTEGER,
    payload       TEXT NOT NULL  -- Full materialized JSON snapshot
);
CREATE INDEX IF NOT EXISTS idx_revisions_lookup
    ON graph_revisions(timeline_id, record_type, subject_key, step DESC, revision_id DESC);
CREATE INDEX IF NOT EXISTS idx_revisions_timeline_step
    ON graph_revisions(timeline_id, step DESC);
CREATE INDEX IF NOT EXISTS idx_revisions_edge_type
    ON graph_revisions(timeline_id, record_type, relation_type, source_id, target_id);

-- 3. Tier 5 Voice Exemplars (Composite PK allows same exemplar_id across forked branches)
CREATE TABLE IF NOT EXISTS voice_exemplars (
    exemplar_id           TEXT NOT NULL,
    timeline_id           TEXT NOT NULL REFERENCES timelines(timeline_id),
    step                  INTEGER NOT NULL,
    speaker_id            TEXT NOT NULL,
    addressee_id          TEXT,
    text                  TEXT NOT NULL,
    source_text           TEXT NOT NULL DEFAULT '',
    metadata              TEXT NOT NULL DEFAULT '{}',
    quality_score         REAL NOT NULL,
    distinctiveness_score REAL NOT NULL,
    embedding             BLOB NOT NULL,
    PRIMARY KEY (timeline_id, exemplar_id)
);
CREATE INDEX IF NOT EXISTS idx_voice_lookup
    ON voice_exemplars(timeline_id, speaker_id, step DESC);

-- 4. Tier 6 Episodic Event Ledger
CREATE TABLE IF NOT EXISTS episodes (
    episode_id   TEXT NOT NULL,
    timeline_id  TEXT NOT NULL REFERENCES timelines(timeline_id),
    step         INTEGER NOT NULL,
    seq          INTEGER NOT NULL DEFAULT 0,  -- preserves same-step insertion order
    predicate    TEXT NOT NULL DEFAULT 'event',
    summary      TEXT NOT NULL,
    location_id  TEXT,
    salience     REAL NOT NULL DEFAULT 5.0,
    participants TEXT NOT NULL DEFAULT '{}',
    witnesses    TEXT NOT NULL DEFAULT '[]',
    metadata     TEXT NOT NULL DEFAULT '{}',
    embedding    BLOB NOT NULL DEFAULT X'',
    PRIMARY KEY (timeline_id, episode_id)
);
CREATE INDEX IF NOT EXISTS idx_episodes_lookup
    ON episodes(timeline_id, step DESC, seq DESC);

-- 5 & 6. Unified Epistemic States & Common-Knowledge Groups (append-only per timeline/step)
CREATE TABLE IF NOT EXISTS epistemic_states (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    timeline_id        TEXT NOT NULL REFERENCES timelines(timeline_id),
    step               INTEGER NOT NULL,
    scope              TEXT NOT NULL DEFAULT 'chain',        -- 'chain' | 'group' | 'public'
    observer_chain     TEXT NOT NULL DEFAULT '',             -- 'mordred' | 'mordred>arthur' (when scope='chain')
    belief_order       INTEGER NOT NULL DEFAULT 1,           -- len(chain) for 'chain'; 0 for 'group'/'public'
    target_type        TEXT NOT NULL,                        -- 'entity' | 'edge' | 'alias' | 'episode'
    target_key         TEXT NOT NULL,
    status             TEXT NOT NULL DEFAULT 'active',       -- 'active' | 'forgotten' | 'suppressed'
    source             TEXT NOT NULL DEFAULT 'perception',   -- 'perception' | 'testimony' | 'inference' | 'memory' | 'imagination' | 'narration'
    representation     TEXT NOT NULL DEFAULT 'explicit',     -- 'explicit' | 'implicit'
    as_of_step         INTEGER,
    believed_payload   TEXT,
    is_deceptive       INTEGER NOT NULL DEFAULT 0,
    believed_embedding BLOB NOT NULL DEFAULT X'',
    metadata           TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS epistemic_group_members (
    epistemic_id INTEGER NOT NULL REFERENCES epistemic_states(id) ON DELETE CASCADE,
    entity_id    TEXT NOT NULL,
    PRIMARY KEY (epistemic_id, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_epistemic_lookup
    ON epistemic_states(timeline_id, scope, observer_chain, target_type, target_key, step DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_epistemic_target
    ON epistemic_states(timeline_id, target_type, target_key, step DESC);
CREATE INDEX IF NOT EXISTS idx_epistemic_timeline_step
    ON epistemic_states(timeline_id, step DESC);

-- 7. SQLite FTS5 Virtual Table (kept in sync via AFTER INSERT / DELETE / UPDATE triggers)
CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    timeline_id UNINDEXED,
    episode_id  UNINDEXED,
    summary
);

-- 8. Store Metadata (embedder_id, embedding_dim, and Bible sync hash provenance)
CREATE TABLE IF NOT EXISTS store_metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- 9. Lineage-Aware Step Checkpoints (for resumable pipelines & plan_resume)
-- 10. Actor Commitments Ledger (Schema v4)
CREATE TABLE IF NOT EXISTS commitments (
    commitment_id             TEXT NOT NULL,
    timeline_id               TEXT NOT NULL REFERENCES timelines(timeline_id),
    step                      INTEGER NOT NULL,
    actor_id                  TEXT NOT NULL,
    predicate                 TEXT NOT NULL,
    polarity                  TEXT NOT NULL,
    target_ids                TEXT NOT NULL DEFAULT '[]',
    addressee_ids             TEXT NOT NULL DEFAULT '[]',
    scope                     TEXT,
    condition_text            TEXT,
    valid_until_step          INTEGER,
    invalidated_by_predicates TEXT NOT NULL DEFAULT '[]',
    status                    TEXT NOT NULL DEFAULT 'open',
    episode_id                TEXT,
    metadata                  TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (timeline_id, commitment_id, step)
);

CREATE TABLE IF NOT EXISTS step_checkpoints (
    timeline_id   TEXT NOT NULL REFERENCES timelines(timeline_id),
    step          INTEGER NOT NULL,
    content_hash  TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (timeline_id, step)
);
```

**Why these design choices matter:**
- **Append-only `graph_revisions` + `is_tombstone`:** Because rows are never updated in place, point-in-time queries at *any* historical step are deterministic and rollback is a single indexed `DELETE WHERE step > :cutoff`.
- **Composite primary keys `(timeline_id, episode_id)` and `(timeline_id, exemplar_id)`:** Two divergent branches can independently generate or modify the same logical ID without colliding in SQLite.
- **`episodes_fts` + bounded SQL pre-filtering:** On long-running campaigns (hundreds or thousands of episodes), `SQLiteStore.episodes.get_lineage_candidates(timeline_id, cutoff_step, EpisodeQuery(limit=...))` narrows candidates directly inside SQLite—combining POV visibility, pinned causal provenance IDs, participant/witness/location overlap, and FTS5 summary matches—before `EpistemicProjector` and the episode ranker ever touch embeddings.

### 2.2 The Recursive Lineage CTE (Line-by-Line Architecture)

Resolving the entire active world state *and* each record's preceding trajectory (`prior_state`, `prior_step`, `revision_count`) happens in **one SQLite query**:

```sql
WITH RECURSIVE lineage(timeline_id, parent_id, max_step, depth) AS (
    -- Anchor: start at the requested timeline with depth = 0
    SELECT timeline_id, parent_id, :cutoff_step, 0
    FROM timelines
    WHERE timeline_id = :timeline_id
    UNION ALL
    -- Recursive step: walk upward to parent, clamping parent visibility at fork_step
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
),
step_deduped AS (
    -- Stage 1: If a child branch overrides a key at the exact same step as its parent,
    -- keep only the lowest-depth (closest branch) latest revision for that step.
    SELECT
        r.*,
        l.depth,
        ROW_NUMBER() OVER (
            PARTITION BY r.record_type, r.subject_key, r.step
            ORDER BY l.depth ASC, r.revision_id DESC
        ) AS step_rn
    FROM graph_revisions r
    JOIN lineage l
      ON r.timeline_id = l.timeline_id
     AND (l.max_step IS NULL OR r.step <= l.max_step)
),
ranked_revisions AS (
    -- Stage 2: Rank deduplicated revisions per subject_key & attach trajectory via LEAD()
    SELECT
        revision_id, timeline_id, step AS valid_from_step,
        record_type, subject_key, relation_type, source_id, target_id,
        is_tombstone, payload,
        ROW_NUMBER() OVER (
            PARTITION BY record_type, subject_key
            ORDER BY depth ASC, step DESC, revision_id DESC
        ) AS rn,
        COUNT(*) OVER (
            PARTITION BY record_type, subject_key
        ) AS revision_count,
        MIN(CASE WHEN is_tombstone = 0 THEN step END) OVER (
            PARTITION BY record_type, subject_key
        ) AS first_seen_step,
        LEAD(payload) OVER (
            PARTITION BY record_type, subject_key
            ORDER BY depth ASC, step DESC, revision_id DESC
        ) AS prior_payload,
        LEAD(step) OVER (
            PARTITION BY record_type, subject_key
            ORDER BY depth ASC, step DESC, revision_id DESC
        ) AS prior_step,
        LEAD(is_tombstone) OVER (
            PARTITION BY record_type, subject_key
            ORDER BY depth ASC, step DESC, revision_id DESC
        ) AS prior_is_tombstone
    FROM step_deduped
    WHERE step_rn = 1
)
SELECT record_type, subject_key, relation_type, source_id, target_id, valid_from_step,
       first_seen_step, payload, revision_count, prior_payload, prior_step, prior_is_tombstone
FROM ranked_revisions
WHERE rn = 1 AND is_tombstone = 0;
```

### 2.3 Worked Visual Trace of the CTE

Suppose we have a branch `alt` forked from `main` at `fork_step = 20`, and we query `alt` at `cutoff_step = 30` for `char_arthur`:

```mermaid
flowchart LR
    subgraph Input["graph_revisions rows for char_arthur"]
        R1["rev 1 | main | step 0 | calm"]
        R2["rev 2 | main | step 20 | suspicious"]
        R3["rev 3 | main | step 25 | furious"]
        R4["rev 4 | alt  | step 20 | trusting"]
        R5["rev 5 | alt  | step 28 | resolute"]
    end

    subgraph S1["1. lineage CTE (alt, cutoff=30)"]
        L0["alt: depth=0, max_step=30"]
        L1["main: depth=1, max_step=MIN(30,20)=20"]
    end

    subgraph S2["2. step_deduped (step_rn = 1)"]
        D1["rev 5 | alt  | step 28 | depth 0"]
        D2["rev 4 | alt  | step 20 | depth 0 (beats rev 2!)"]
        D3["rev 1 | main | step 0  | depth 1"]
    end

    subgraph S3["3. ranked_revisions (rn = 1)"]
        F["valid_from_step=28 | mood=resolute\nprior_step=20 | prior_state=trusting\nrevision_count=3"]
    end

    Input --> S1 --> S2 --> S3
```

Look closely at what just happened:
1. **`rev 3` (`main`, step 25)** is **dropped** because `main`'s `max_step` is clamped to `fork_step = 20`. Future commits on `main` never bleed into `alt`.
2. **`rev 2` (`main`, step 20)** is **deduplicated** by `step_deduped` (`step_rn = 2`) because `alt` (`depth = 0`) also wrote `char_arthur` at step 20 (`rev 4`). Without `step_deduped`, `LEAD()` would have falsely reported `main`'s `"suspicious"` as `prior_state` and inflated `revision_count` to 4!
3. **`rn = 1 AND is_tombstone = 0`** selects `rev 5` (`"resolute"`), while `LEAD()` attaches `prior_state = {"mood": "trusting"}` at `prior_step = 20` and `revision_count = 3`.

---

## Chapter 3: Causal Time Travel, Branching, Flashbacks & Resumable Checkpoints

> **Learning Objectives:** Use zero-copy branching, `< 1ms` rollback, branch conflict safety, concurrency-safe timeline handles, counterfactual diffs, save-slot snapshots, flashback-safe ingestion, and resumable `plan_resume()` checkpoints.

### 3.1 Zero-Copy Branching & Instant Rollback

Branching inserts **one row** into `timelines`—zero entity, edge, voice, or episode rows are copied:

```mermaid
flowchart LR
    M0["main @ step 0\n(Seed)"] --> M20["main @ step 20\n(Fork point)"]
    M20 --> M50["main @ step 50\n(Stayed Loyal)"]
    M20 -. "branch(at_step=20)" .-> D20["dark_pact @ fork_step=20"]
    D20 --> D35["dark_pact @ step 35\n(Betrayed King)"]
    D35 -. "rollback_to(25)" .-> D25["dark_pact @ step 25\n(Steps > 25 deleted in <1ms)"]
```

```python
from canonarc import RetrievalQuery, World
from canonarc.store import TimelineBranchConflictError

with World("save.sqlite") as world:
    campaign = world.timeline("main")

    # Fork an alternate route at Step 20 without copying any data.
    # The returned handle IS the branch — there is no global "active timeline".
    dark_pact = campaign.branch(at_step=20, name="dark_pact")

    # Rewind 'dark_pact' to Step 25 (deletes graph_revisions, voice_exemplars,
    # episodes, epistemic_states, and step_checkpoints at step > 25 atomically)
    deleted = dark_pact.rollback_to(25)

    # Safety guard: rolling 'main' back past a child's fork_step raises an error
    try:
        campaign.rollback_to(10)
    except TimelineBranchConflictError:
        # Either prune the child branch first or pass force=True
        world.delete_timeline("dark_pact", cascade=True)
        campaign.rollback_to(10)
```

> [!WARNING]
> **Branch Conflict Protection:** Rolling `main` back to Step 10 when `dark_pact` forked at Step 20 would silently amputate `dark_pact`'s inherited history. `canonarc` raises `TimelineBranchConflictError` unless you explicitly pass `force=True` or delete the descendant branch first with `delete_timeline("dark_pact", cascade=True)`.

### 3.1a Full-Stack Speculative Overlays (`timeline.speculate()`)

`timeline.overlay()` (`SnapshotOverlay`) is a lightweight state-only view. When a
counterfactual rollout needs the **full Tier 1–6 engine** — POV projection,
`epistemics.diff()`, voice harvesting, episodes, checkpoints, and nested
speculation — use `timeline.speculate()` instead. It wraps the parent
`StorageBackend` in an in-memory `SpeculativeStoreOverlay`; every read below the
fork step comes from the parent, and every write stays in RAM until you choose:

- `spec.promote(*, force=False)` — atomically flushes the buffered operations onto the parent timeline.
- `spec.persist(timeline_id, metadata=...)` — materializes the overlay as a permanent child timeline.
- `spec.discard()` — drops the buffers without touching parent storage.

Speculative handles support the same API as `Timeline`, can be nested
(`spec.speculate()`), and discard their buffered writes when a `with` block exits,
unless the overlay was already promoted or persisted:

```python
from canonarc import POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EpisodeInput, EpistemicUpdate

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="alice",
                    canonical_name="Alice",
                    kind="character",
                    state={"location": "hall"},
                )
            ]
        ),
    )

    with tl.speculate(label="what-if") as spec:
        spec.commit_step(
            2,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="alice", state={"mood": "afraid"})],
                episodes=[
                    EpisodeInput(
                        episode_id="ep_whatif",
                        predicate="event",
                        summary="Alice found a hidden map.",
                        participants={"alice": "actor"},
                        salience=8.0,
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["alice"],
                        target_type="episode",
                        target_key="ep_whatif",
                        source="perception",
                    )
                ],
            ),
        )
        ctx = spec.retrieve_context(
            3,
            RetrievalQuery(text="Alice", pov=POVSpec.single("alice")),
        )
        assert any(ep.episode_id == "ep_whatif" for ep in ctx.episodes)
        # The parent never observes the speculative write until promote().
        assert tl.info().head_step == 1
        spec.discard()
```

`SnapshotOverlay` and `TimelineSnapshot` remain available for Layer-3 read-only
snapshots and lightweight rollouts; use them when you do not need Tier 6 projection
or full write semantics.

### 3.2 Concurrency-Safe Timeline Handles

There is no global active timeline to `checkout()` and no mutable shared session
state. `World.timeline(timeline_id)` returns an immutable `Timeline` handle bound
to exactly one `timeline_id`; the handle holds no `World` reference and is safe to
pass between functions, asyncio tasks, or worker threads:

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    route_a = world.timeline("main")
    route_a.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    route_b = route_a.branch(at_step=20, name="dark_pact")

    route_b.commit_step(30, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "ruthless"})]))

    ctx_a = route_a.retrieve_context(31, RetrievalQuery(mentions=("Arthur",)))
    ctx_b = route_b.retrieve_context(31, RetrievalQuery(mentions=("Arthur",)))
    assert ctx_a.entities[0].state.get("mood") != ctx_b.entities[0].state.get("mood")
```

Call `tl.clone()` when you want a fresh handle object bound to the same timeline
(for example to keep lifecycle ownership explicit in a request handler).

### 3.3 Counterfactual Diffs & Portable Save-Slot Snapshots

- **Compare two timelines at any step:**
  ```python
  diff = world.diff_timelines("main", "dark_pact", at_step=50)
  # TimelineDiff(only_in_a=[...], only_in_b=[...],
  #              changed=[TimelineDiffChange(subject_key, timeline_a, timeline_b), ...],
  #              identical=[...])
  ```
- **Export a standalone save slot:**
  ```python
  dark_pact.export_snapshot("saves/slot_01.sqlite", at_step=50)
  ```
  `export_snapshot()` flattens the resolved lineage state at `at_step=50` onto a standalone `'main'` timeline in `slot_01.sqlite` (preserving original step numbers, `prior_state` trajectories, `revision_count`, voice exemplars, lineage episodes, `epistemic_states` + `epistemic_group_members`, and `step_checkpoints`) so the file can be archived, emailed, or loaded independently.

### 3.4 Non-Linear Narrative Time & Flashbacks (`is_flashback=True`)

Stories frequently jump backward in diegetic time while advancing forward in discourse order (`step`):

```mermaid
flowchart LR
    S1["step 10\nstory_time: Day 1\nArthur: calm"] --> S2["step 20\nstory_time: Day 3\nArthur: furious"]
    S2 --> S3["step 30 (is_flashback=True)\nstory_time: 10 years earlier\nEpisode indexed; Arthur stays furious!"]
    S3 --> S4["step 40\nstory_time: Day 4\nArthur still furious + recalls Oath"]
```

```python
from canonarc import EpisodeInput, StepDelta, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    timeline = world.timeline("main")
    timeline.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "furious"}), step=20)
    timeline.entities.register(EntityInput(entity_id="char_merlin", canonical_name="Merlin"), step=20)

    timeline.commit_step(
        30,
        delta=StepDelta(
            is_flashback=True,
            story_time="10 years earlier",
            chapter_id="ch_04",
            scene_id="flashback_citadel",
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
```

When `is_flashback=True`:
- All edges and any mutations to already-existing entities are **skipped**, so present-day moods, states, and stances are never overwritten with historical flashback values.
- Brand-new flashback-only entities (along with their aliases), episodes, and `EpistemicUpdate` records *are* indexed normally so present-day characters can recall the flashback at Step 40.

### 3.5 Step Checkpoints & Resumable Pipelines (`plan_resume`)

Table #9 (`step_checkpoints`) turns any `Timeline` into a crash-recoverable, edit-aware pipeline. Every `commit_step()` records a lineage-aware checkpoint (`record_checkpoint=True` by default) with an optional caller-supplied `content_hash` and `checkpoint_metadata`:

```python
import hashlib
from canonarc import StepDelta, World
from canonarc.models import EntityDelta

with World(":memory:") as world:
    tl = world.timeline("main")
    hashes = {step: hashlib.sha256(f"chapter-{step}".encode()).hexdigest() for step in range(1, 5)}

    for step in range(1, 5):
        tl.commit_step(
            step,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"chapter": step})]),
            content_hash=hashes[step],
            checkpoint_metadata={"model": "extract-v1"},
        )

    # Suppose Chapter 3's source text was edited; Chapter 4 is now causally invalidated!
    edited = dict(hashes)
    edited[3] = hashlib.sha256(b"chapter-3-revised").hexdigest()

    # Dry-run first to inspect what needs re-running:
    plan = tl.checkpoints.plan_resume(
        [(step, edited[step]) for step in range(1, 5)],
        metadata_match={"model": "extract-v1"},
    )
    assert plan.reusable_steps == [1, 2]
    assert plan.stale_steps == [3]
    assert plan.invalidated_steps == [4]
    assert plan.rollback_to_step == 2

    # Apply atomic rollback to step 2 so steps 3..4 can be re-executed cleanly:
    applied = tl.checkpoints.plan_resume(
        [(step, edited[step]) for step in range(1, 5)],
        metadata_match={"model": "extract-v1"},
        apply_rollback=True,
    )
    assert applied.rollback_applied and tl.checkpoints.last_step() == 2
```

> [!TIP]
> `plan_resume(..., apply_rollback=True)` uses the same child-branch conflict guard as `rollback_to()`, so editing a chapter upstream of a forked timeline raises `TimelineBranchConflictError` unless `force=True` is passed. See [`docs/time-travel.md`](time-travel.md#4-checkpoints-and-resumable-pipelines-plan_resume) for full details.

---

## Chapter 4: Mention Resolution, The Voice Bank, Anti-Drift Gates & Embedders

> **Learning Objectives:** Understand how `DefaultLexicalResolver` links text to entities, the exact mathematics of Gate 1 / Gate 2 and Voice Bank scoring, multi-party dyadic voice resolution, and embedder migration.

### 4.1 Mention Resolution & 1-Hop Coreference ([`lexical/resolver.py`](../src/canonarc/lexical/resolver.py))

Before retrieving edges, episodes, or voice lines, `Timeline.retrieve_context()` runs the shared `MentionResolver` (default: `DefaultLexicalResolver(fuzzy_threshold=88.0)`, available as `world.mention_resolver`):

1. **Explicit mentions** (`mentions=["Arthur", "the old wizard"]`) are matched against canonical names and active aliases.
2. **Word-boundary text scan** scans `text` longest-phrase-first (`(?<!\w)phrase(?!\w)`, with CJK-aware boundary relaxation) so `"the old wizard"` is not shadowed by `"wizard"`.
3. **Fuzzy inflection fallback** (optional, via `rapidfuzz`) catches inflected names in morphologically rich languages (e.g., Slavic/Germanic case endings like `"Arturu"` $\to$ `"Artur"`).
4. **Empty-mention fallback** (`fallback_on_empty_mentions`):
   - `"pov_only"` *(default)*: If no entity is mentioned in `text`, fall back to the POV roots in `RetrievalQuery.pov` (or return an empty scene if no POV is set).
   - `"all"`: Load all active entities (useful for CLI `inspect`).
   - `"none"`: Return an empty scene if nothing matched.

### 4.2 The Two-Stage Anti-Drift Gate ([`voice/`](../src/canonarc/voice))

To stop LLM self-conditioning drift, `IngestionGate` filters candidate dialogue before it ever enters SQLite:

```mermaid
flowchart TD
    Raw["Generated / Translated Prose"] --> Regex["Multi-Script Dialogue Regex\n(&quot;...&quot;, „...“, «...», 「...」, — ...)"]
    Regex --> G1Len{"Gate 1a: Unit Count\n12 <= N <= 60\n(or 108 for CJK)"}
    G1Len -- "Fail" --> Rej1["on_gate_rejected('gate1', ...)"]
    G1Len -- "Pass" --> G1Dist{"Gate 1b: Distinctiveness\nD >= 0.40"}
    G1Dist -- "Fail" --> Rej1
    G1Dist -- "Pass" --> Cand["DialogueCandidate\n(+ local speaker/addressee window)"]
    Cand --> G2{"Gate 2: Quality Score\nquality_score >= 8.0"}
    G2 -- "Fail" --> Rej2["on_gate_rejected('gate2')"]
    G2 -- "Pass" --> VB["Embedded & Indexed in\nTier 5 voice_exemplars"]
```

#### Mathematical Definition of Gate 1 Distinctiveness
Let $N$ be the token/unit count of a dialogue span, $|V|$ the number of unique units, and $B_{\text{div}} = \frac{|\text{unique bigrams}|}{\max(1, N - 1)}$. Define the **Root Type-Token Ratio**:

$$\text{Root-TTR} = \frac{|V|}{\sqrt{N}}$$

- **Latin / Cyrillic / Space-delimited scripts** (with long-word ratio $L_6 = \frac{|\{w : |w| \ge 6\}|}{N}$):
  $$D = \min\!\left(1.0,\; 0.55 \cdot \frac{\text{Root-TTR}}{5.0} + 0.25 \cdot L_6 + 0.20 \cdot B_{\text{div}}\right)$$
- **CJK scripts** (ideographs, Kana, Hangul):
  $$D_{\text{CJK}} = \min\!\left(1.0,\; 0.60 \cdot \frac{\text{Root-TTR}}{5.0} + 0.40 \cdot B_{\text{div}}\right)$$

Short filler lines (*"Yes, my lord."*) fail the unit count bound; repetitive generic lines fail $D \ge 0.40$.

Harvesting is a timeline service rather than a transaction method:
`timeline.voice.harvest(text, *, step, context, source_text="", lang=None, scorer=None, ...)`
automates both gates end-to-end. It runs Gate 1, resolves active dyadic edge
metadata (`register`, `tone`, `facade` overrides, and speaker `disguise` →
`persona`, overlaying any `StepDelta` staged earlier in the same transaction),
scores candidates via `VoiceQualityScorer` (defaulting to the zero-LLM
`HeuristicVoiceQualityScorer`, with optional `CallableVoiceQualityScorer` or
batched `LLMVoiceQualityScorer`), and returns a `VoiceHarvestResult`. Stage
`result.exemplars` on the transaction (or use
`StepRunner.run_step(..., harvest_voice=True)`, which does it for you).

### 4.3 Voice Bank Retrieval Cascade & Multi-Party Dyadic Resolution

When retrieving exemplars for a speaker, `VoiceBank` applies a policy-driven cascade governed by `WorldPolicy.voice` (`VoicePolicy`):

1. **Causal Cutoff:** Only exemplars along the active lineage with `step <= cutoff_step`.
2. **Hard Attribute Filter** (`policy.hard_filter_keys`, default `("register",)`):
   - If the active edge specifies `register="Vi"`, exemplars tagged `register="ti"` are **excluded**.
   - **Sparse Fallback:** If strict filtering leaves zero candidates and `policy.fallback_on_empty_hard_filter=True`, mismatched candidates are reconsidered with a configurable penalty (`policy.hard_filter_mismatch_penalty`).
3. **Composite Score:**
   $$\text{Score}(q, e) = \text{CosineSim}(q, e) + \sum_{k \in \text{soft\_boost\_weights}} w_k \cdot \mathbb{I}(\text{match}_k) + w_{\text{addr}} \cdot \mathbb{I}(\text{addressee match}) + w_{\text{qual}} \cdot \frac{\text{quality}}{10} - \text{penalty}$$

#### Multi-Party Scenes (`rank_exemplars_for_targets`)
Consider a room with **Arthur**, **Merlin** (`ti`, `furious`), and **Guinevere** (`Vi`, `reverent`). Collapsing Arthur's outgoing edges to one target would lock him into a single register. Instead, `canonarc` resolves voice **per dyad**:

```mermaid
flowchart LR
    subgraph Room["Co-Present Scene: Arthur, Merlin, Guinevere"]
        E1["Arthur -> Merlin\nkinship(ti) < stance(furious)\n=> (ti, furious)"]
        E2["Arthur -> Guinevere\nstance(Vi, reverent)\n=> (Vi, reverent)"]
        E3["Arthur -> Off-screen Spy\nfacade(formal)\n(Deprioritized: off-screen)"]
    end
    E1 --> RR["Round-Robin Allocation\n(deduped by exemplar_id,\ntagged with for_addressee)"]
    E2 --> RR
    RR --> Out["top_k_voice exemplars\ncovering BOTH dyads!"]
```

- **Per-Pair Layer Merge (`base < stance < facade`):** Split attributes combine cleanly per `(speaker_id, target_id)`, and a `facade` toward one addressee never leaks into a `stance` toward someone else.
- **Masked Speakers (`masked:<id>`):** Restricted exclusively to outward `facade` edges so hidden `stance` registers never betray a disguised character.

> [!IMPORTANT]
> **Tier 5 Epistemic Boundary (Voice Exemplars Are Stylistic, Not Witness-Gated):** `VoiceBank` filters exemplars by causal lineage (`step <= cutoff_step`) and active dyadic edge constraints (`register`, `tone`, `facade`)—**not** by per-episode `POVSpec` witness membership. If you harvest or seed verbatim dialogue from a closed-door plot-twist scene into Tier 5, an un-witnessed character's POV prompt could still pull that line as a style anchor for the speaker.
> - **Rule of thumb:** Skip `harvest_voice=True` on secret plot-revelation scenes (or filter candidates containing secret entities/terms), and ensure public or disguised interactions carry explicit outward `register` edges so fallback retrieval stays register-scoped.

### 4.4 Embedders, CJK Tokenization & Mismatch Migration ([`embedders.py`](../src/canonarc/embedders.py))

Out of the box, `OfflineNgramEmbedder(dim=128)` requires zero network calls or ML runtimes:
- Tokenizes Latin/Cyrillic words, individual CJK characters + adjacent CJK bigrams, and character 3-grams.
- Uses **Weinberger signed CRC32 feature hashing** (`zlib.crc32` for both bucket index and `±1` sign bit), which cancels hash-collision bias and is 100% deterministic across Python processes (unlike `hash()`).

For semantic dense embeddings, plug in any adapter:
- `CallableEmbedder(fn, batch_fn=..., embedder_id=..., dim=...)` (e.g., `SentenceTransformer.encode`)
- `OpenAICompatibleEmbedder(model="text-embedding-3-small", base_url=..., api_key=...)`
- `OllamaEmbedder(model="nomic-embed-text")`

`SQLiteStore` records `embedder_id` and `embedding_dim` in `store_metadata`. Reopening a database with a different embedder is controlled by `WorldPolicy.on_embedder_mismatch`, passed through `World(..., policy=...)`:
- `"warn"` *(default)*: Emits a `UserWarning`.
- `"raise"`: Raises `EmbedderMismatchError` immediately (catches both dimension changes and same-dimension model swaps).
- `"reindex"`: Automatically runs `world.reindex_embeddings(batch_size=128)` on startup.
- `"ignore"`: Skips the startup check.

---

## Chapter 5: Tier 6 Episodic Event Ledger, Epistemic Visibility & POV Projection

> **Learning Objectives:** Model asymmetric character knowledge and higher-order beliefs via `epistemic_states` (`chain` / `group` common knowledge / `public`), enforce anti-metagaming via `POVSpec` projection and `EpistemicProjector`, understand zero-leak `believed_embedding` vector isolation, tune the 4-signal episodic ranker, and compact old history.

### 5.1 Unified Epistemic States (`EpistemicUpdate` & `ResolvedBelief`)

Every epistemic belief across `entity`, `edge`, `alias`, and `episode` targets is stored in `epistemic_states` + `epistemic_group_members`:

| Dimension | Values | Meaning |
| :--- | :--- | :--- |
| **`scope`** | `"chain"` · `"group"` · `"public"` | Exact observer chain (e.g., `["char_mordred"]`, `["char_mordred", "char_arthur"]`); $O(N)$ common knowledge $C_G(\varphi)$ for `group_members`; or universal public knowledge (1 row). |
| **`status`** | `"active"` · `"forgotten"` · `"suppressed"` | Active belief, or selective retraction for one observer chain without altering other observers or higher-order beliefs. |
| **`source`** | `"perception"` · `"testimony"` · `"inference"` · `"memory"` · `"imagination"` · `"narration"` | How the belief was acquired (distinguishes direct witnessing from secondhand hearsay or false inference). |
| **`truth_status`** *(derived)* | `"aligned"` · `"stale"` · `"deceived"` · `"false"` · `"unknown"` | Computed at read time by comparing the resolved belief against ground truth (`as_of_step` watermark $\to$ `"stale"`; deceptive testimony override $\to$ `"deceived"`; mistaken inference $\to$ `"false"`). |

- **`as_of_step` (Temporal Watermark):** Points back to a historical `graph_revisions` step for zero-duplication stale beliefs (e.g., Mordred last saw Excalibur in `loc_stone_anvil` at Step 1, unaware Arthur moved it to `loc_armory` at Step 2).
- **`believed_payload` & `believed_embedding`:** Optional JSON override for deception (`source="testimony"`, `is_deceptive=True`) or truthful partial recaps (`is_deceptive=False`).

> [!CAUTION]
> **Why Deceived-POV Vector Isolation Matters:** If Mordred is told *"Arthur reprimanded Merlin over a missing grain ledger"* while the ground truth is *"Arthur confronted Merlin over the concealed dragon prophecy"*, scoring against the stored ground-truth embedding would let an adversarial query mentioning `"dragon prophecy"` surface the episode to Mordred. `canonarc` embeds `believed_payload["summary"]` into `epistemic_states.believed_embedding` at write time and `EpistemicProjector` substitutes it **before** `DefaultEpisodeRanker` ever runs—guaranteeing **zero ground-truth vector leakage**.

### 5.2 POV Projection Across Tiers 1–6 (`resolve_pov` & `project_scene_for_pov`)

Passing `RetrievalQuery(..., pov=POVSpec.single("char_mordred"))` or `pov=POVSpec.nested("char_mordred", "char_arthur")` projects the **entire 6-tier world state** through that observer chain's resolved beliefs (respecting `epistemic_default="open" | "closed"`). `EpistemicProjector` owns all POV mention/graph/episode projection, and POV episode summaries/embeddings are substituted **before** ranking:

```mermaid
flowchart LR
    GT["Ground Truth World State\n• Merlin disguised as 'The Grey Pilgrim' (alias group: [Merlin, Arthur, Guinevere])\n• Arthur: mood=tense, private_state={suspicion: merlin_hiding_prophecy},\n  caused_by=ep_arg_82\n• Mordred -> Arthur: stance(hostile) + facade(devoted)\n• Excalibur at loc_armory (step 2), watermarked at loc_stone_anvil (step 1) for Mordred"]

    GT -->|"pov=['char_mordred']\n(Fooled Outsider)"| M["Mordred's Projected Context\n• Sees masked:char_merlin ('The Grey Pilgrim'),\n  base_attributes & stance stripped!\n• Sees Arthur mood=tense, private_state={},\n  caused_by=None, reason=None\n• Sees own private_state & stance\n• Sees Excalibur at loc_stone_anvil (stale)\n• ep_arg_82 hidden (or shows grain-ledger cover story)"]

    GT -->|"pov=['char_guinevere']\n(Pierced Insider)"| E["Guinevere's Projected Context\n• Resolves char_merlin with\n  disguised_as='The Grey Pilgrim' (pierced)\n• Sees Mordred -> Arthur [facade] ONLY\n  (Mordred's hidden hostile stance concealed!)"]
```

**POV Specification (`POVSpec`) & Multi-POV Modes:**
- `POVSpec.nested("char_mordred", "char_arthur")`: Projects arbitrary-depth nested beliefs (what Mordred believes Arthur knows).
- `POVSpec.multi([...], mode="any")` *(default union)*: Visible if **at least one** POV entity knows it.
- `POVSpec.multi([...], mode="all")` *(intersection — common ground)*: Visible **only if every** POV entity knows it and shares the same believed value.
- The resolved orientation metadata is exposed on `ctx.view` (`POVView` vs. `OmniscientView`); check `ctx.is_pov` before reading `ctx.view.episode_gaps`, `ctx.view.common_knowledge_episode_ids`, or `ctx.view.episode_provenance`.

**Epistemic Diff & Pluggable `ObservabilityPolicy`:**
- Use `timeline.epistemics.diff(observer_a, observer_b, at_step=..., perspective="subjective")` for anti-metagaming gap detection (comparing `[A]` vs. `[A, B]` without leaking ground truth) or `perspective="omniscient"` for evaluation/GM debugging (comparing `[A]` vs. `[B]` with `ground_truth_value` attached).
- Inject `WorldPlugins(observability=CoLocationObservabilityPolicy(restricted_rooms=..., hidden_triggers=...))` to auto-emit $O(N)$ common-knowledge watermarks for co-located unrestricted agents on every committed `StepDelta` (default is `ExplicitWitnessPolicy`).

### 5.2a Public/Reader Audience Views, Trajectory Tracing & ToM Toolkit

Three POV scopes cover the common narrative audiences:

- **`POVSpec.single(entity_id)` / `.nested(...)` / `.multi(...)`** — character-scoped POVs (`scope_mode="chains"`).
- **`POVSpec.public(*, epistemic_default="closed")`** — matches only `scope == "public"` belief rows. Private state is always redacted and unpierced disguises stay masked, so this is a safely restricted spectator view (never an omniscient fallthrough).
- **`POVSpec.reader(*, reader_id="__reader__", epistemic_default="open")`** — models audience/reader knowledge for localization and creative writing: public rows plus beliefs recorded for the reader chain. The open default lets narrated scene events through while preserving dramatic-irony disguise masks until the reader explicitly pierces them.

`epistemics.diff()` and `epistemics.trace_gaps()` accept these scopes, entity IDs,
higher-order chains, and the literal `"omniscient"` observer:

```python
from canonarc import POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import AliasRecord, EntityRecord, EpisodeInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(entity_id="alice", canonical_name="Alice"),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="mordred", canonical_name="Mordred"),
        aliases=[
            AliasRecord(
                alias="the bard",
                entity_id="mordred",
                kind="disguise",
                persona_name="The Bard",
            )
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_secret",
                    predicate="event",
                    summary="Alice hid the key.",
                    participants={"alice": "actor"},
                )
            ]
        ),
    )
    tl.epistemics.record_belief(
        1,
        observer_chain=["alice"],
        target_type="episode",
        target_key="ep_secret",
        source="perception",
    )
    tl.epistemics.record_common_knowledge(
        2,
        public=True,
        target_type="episode",
        target_key="ep_secret",
        source="testimony",
        believed_payload={"summary": "Alice was reading quietly."},
        is_deceptive=True,
    )

    public = tl.retrieve_context(
        3,
        RetrievalQuery(text="Alice met the bard.", pov=POVSpec.public(), top_k_episodes=0),
    )
    public_ids = {entity.entity_id for entity in public.entities}
    assert "mordred" not in public_ids and "masked:mordred" in public_ids

    report = tl.epistemics.trace_gaps("alice", POVSpec.public(), from_step=0, to_step=3)
    assert any(
        point.kind == "deception_started" and point.target_key == "ep_secret"
        for point in report.turning_points
    )
    public_diff = tl.epistemics.diff("alice", POVSpec.public(), at_step=2)
    assert public_diff.observer_b == "public"
```

`EpistemicTrajectoryReport` contains the observer labels, step range,
`turning_points` (`gap_opened`, `gap_closed`, `deception_started`,
`deception_pierced`, `stale_diverged`), and `final_diff`. The CLI exposes the
same report: `canonarc trace-gaps world.sqlite alice public --from-step 0 --to-step 3 --json`.

For Theory-of-Mind reasoning beyond projection, `canonarc.tom` provides
`ToMService(timeline)` (presence/absence cohorts and recap linking), the finite
`ConstraintSpace` engine with `revise_edge_credence()`, POV-conditioned
`infer_actor_goals()`, and `ContradictionDetector` for commitment breaches and
facade reversals. See [Epistemics & POV](epistemics-and-pov.md#10-theory-of-mind-toolkit-canonarctom)
for worked examples.

### 5.3 The 4-Signal Tier 6 Episodic Ranker Math ([`episodic.py`](../src/canonarc/episodic.py))

`DefaultEpisodeRanker` ranks POV-eligible candidates using `EpisodicScoringPolicy`. Its score combines **4 conceptual signal families** implemented as **6 additive terms**:

$$\text{Score}(e) = \underbrace{w_{\text{prov}} \cdot \mathbb{I}(e \in P)}_{\text{1. Causal Provenance}} + \underbrace{\Big(S_{\text{overlap}}(e) + w_{\text{loc}} \cdot \mathbb{I}(\text{loc}_e \in E_{\text{scene}})\Big)}_{\text{2. Structural Scene Co-occurrence}} + \underbrace{w_{\text{sem}} \cdot \max(0, \cos(q, e_{\text{eff}}))}_{\text{3. POV-Safe Semantic Sim}} + \underbrace{\Big(w_{\text{sal}} \cdot \hat{s} + w_{\text{rec}} \cdot e^{-\lambda(\hat{s}) \cdot \Delta\text{step}}\Big)}_{\text{4. Salience-Modulated Persistence}}$$

where $\hat{s} = \text{clamp}(\text{salience} / 10.0, 0, 1)$, $\Delta\text{step} = \max(0, \text{current\_step} - e.\text{step})$, and the **salience-modulated decay rate** is:

$$\lambda(\hat{s}) = \lambda_0 \cdot (1 - \rho \cdot \hat{s})$$

Default policy weights (`DEFAULT_EPISODIC_POLICY`):
- **Signal 1 — Causal Provenance:** `provenance_bonus` ($w_{\text{prov}}$) = `1.0` (dominates ranking so causes of active moods/stances are always recalled).
- **Signal 2 — Structural Co-occurrence:** `multi_entity_overlap_score` = `0.60` ($\ge 2$ scene entities) / `single_entity_overlap_score` = `0.30` ($1$ entity) + `location_bonus` ($w_{\text{loc}}$) = `0.25`.
- **Signal 3 — Semantic Similarity:** `semantic_weight` ($w_{\text{sem}}$) = `0.40` (computed strictly over `believed_embedding` when overridden).
- **Signal 4 — Salience-Modulated Persistence:** `salience_weight` ($w_{\text{sal}}$) = `0.25`, `recency_weight` ($w_{\text{rec}}$) = `0.20`, `base_decay_rate` ($\lambda_0$) = `0.04`, `salience_decay_resistance` ($\rho$) = `0.90`.

**Worked Numerical Comparison at `step = 95`** (querying Arthur & Merlin in `loc_council_chamber`, assuming $\cos = 0.50$ for the argument and $0.20$ for the other two):

| Candidate Episode | Step ($\Delta$) | Salience ($\hat{s}$) | 1. Provenance | 2. Overlap + Loc | 3. Semantic | 4. Salience + Decay | **Total Score** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ep_arg_82`** *(pinned secret argument, 2 entities, same room)* | 82 ($\Delta 13$) | 9.0 (0.9) | `1.00` | `0.60 + 0.25` | `0.20` | `0.225 + 0.181` | **2.46** *(Rank #1)* |
| **`ep_oath_5`** *(unpinned coronation oath, 2 entities, other room)* | 5 ($\Delta 90$) | 9.5 (0.95) | `0.00` | `0.60 + 0.00` | `0.08` | `0.238 + 0.123` | **1.04** *(Rank #2)* |
| **`ep_greeting_93`** *(unpinned guard greeting, 1 entity, same room)* | 93 ($\Delta 2$) | 1.5 (0.15) | `0.00` | `0.30 + 0.25` | `0.08` | `0.038 + 0.186` | **0.85** *(Rank #3)* |

Notice the intuition: a trivial `salience = 1.0` event decays at $\lambda = 0.0364$/step (half-life $\approx 19$ steps), while a climactic `salience = 10.0` betrayal decays at $\lambda = 0.004$/step (half-life $\approx 173$ steps)—so `ep_oath_5` from 90 steps ago still outranks routine chatter from 2 steps ago.

### 5.4 Structured Queries & Episode Consolidation

- **Structured Analytics:** Query betrayal counts, location histories, or character arcs directly:
  ```python
  # doctest: skip
  from canonarc.store import EpisodeQuery

  betrayals = timeline.episodes.query(
      query=EpisodeQuery(
          participants=("char_arthur", "char_mordred"),
          match_all_participants=True,
          predicate="betrayal",
          min_salience=7.0,
      ),
  )
  ```
- **Automated LLM-Backed Compaction (`consolidate_auto` & `consolidate_chapter`):** For long-form localization (300–1,000+ chunks) and long-running RPG campaigns, `canonarc` can query eligible low-salience episodes, resolve canonical entity/location names, summarize them via your configured `JsonCompletionClient` (sharing `CachedDeltaExtractor` and `TokenUsage` accounting), and commit the compacted episode in one call:
  ```python
  # doctest: skip
  from canonarc.policy import ConsolidationConfig

  # 1. Zero-LLM readiness check (optional gate)
  if timeline.episodes.count_consolidatable(100, before_step=50, chapter_id="ch_1") >= 5:
      # 2. One-call chapter compaction (reuses the World's episode_consolidator)
      compacted = timeline.episodes.consolidate_chapter(
          100,
          "ch_1",
          config=ConsolidationConfig(
              max_salience=4.0,
              min_episodes=3,
              max_participants=5,              # prevents cameo overlap flooding in Tier 6
              epistemic_merge="intersection",  # optional: strict POV isolation (no secret leakage)
          ),
      )

  # Or compact a sliding step window across chapters (e.g., every 25 RPG turns):
  timeline.episodes.consolidate_auto(
      100,
      before_step=75,
      config=ConsolidationConfig(max_salience=4.0, max_episodes_per_batch=30),
  )
  ```
  - **Built-in safety guards:**
    - `preserve_provenance=True` (default) skips episodes currently referenced by active entity/edge `caused_by_episode_id` pins so causal provenance and `VerificationService.verify_timeline()` stay intact.
    - `preserve_deceived=True` (default) preserves episodes carrying `"deceived"` false beliefs.
    - `anchor_step="last_target"` (default in `consolidate_auto` / `consolidate_chapter`) stamps the summary at the last compacted episode's chronological step rather than `step`, preventing an Act 1 recap from outranking fresh Act 5 events.
    - **Branch safety:** Raises `TimelineBranchConflictError` *before* calling the LLM if a child timeline forked after the target episodes (override with `force=True`).
    - **Pluggable / offline summarizers:** Configure `WorldPlugins(episode_consolidator=...)` or pass `consolidator=` per call with `LLMEpisodeConsolidator(client)`, `CallableEpisodeConsolidator(fn)`, or the zero-LLM `HeuristicEpisodeConsolidator()`.

- **Low-Level Manual Compaction (`consolidate`):** When you already have a hand-written or externally generated summary string (reducing SQLite size by up to **78.5%** and speeding up retrieval by ~21% at 1,500 steps):
  ```python
  timeline.episodes.consolidate(
      100,
      before_step=50,
      summary="Act I: Arthur and Merlin stabilized the northern border before tensions grew.",
      chapter_id="act_1",
      config=ConsolidationConfig(max_salience=4.0, salience=7.5),
  )
  ```

### 5.5 Relayed Testimony, Presence Cohorts & Recap Linking (`canonarc.tom`)

In multi-party conversations and social-deduction scenarios, characters frequently leave a room, miss several turns, and later hear a secondhand recap:
- **Secondhand Testimony Provenance:** `EpistemicProjector` populates `ctx.view.episode_provenance` (`EpisodeEpistemicMeta`), separating direct witnessing (`source="perception"`) from secondhand hearsay (`source="testimony"`). For testimony-only views, `location_id` and `location_bonus` are suppressed so the listener does not hallucinate having been in the room. Configure `EpisodicScoringPolicy.testimony_without_summary` (`"omit"` default, `"stub"`, or `"verbatim"`) to control how testimony without an explicit `believed_payload["summary"]` is handled.
- **Presence/Absence Cohorts & Recap Linking:** `ToMService(timeline)` ([`tom/service.py`](../src/canonarc/tom/service.py)) computes room presence segments (`get_presence_segments`), absence intervals (`get_absence_intervals`), and missed events (`find_unobserved_episodes`), and links later recaps or overhearing events back to unobserved episodes via `link_recap_or_overhearing(...)` without touching storage internals. See [`docs/epistemics-and-pov.md`](epistemics-and-pov.md) for worked multi-party ToM examples.

---

## Chapter 6: The Live LLM Loop — Transactions, Extractors, Adapters & Hooks

> **Learning Objectives:** Wire `canonarc` into a live LLM loop using `Timeline.step()` + `StepRunner`, configure zero-dependency extractors and disk caching, compare the built-in `PromptAdapter` outputs, customize `WorldPolicy`, and attach `BaseEngineHooks`.

### 6.1 The Full Turn Lifecycle (`Timeline.step` vs. `StepRunner.run_step`)

`Timeline.step()` (Layer 2) owns the atomic read/stage/commit transaction—it never calls an LLM or formats prompts. `canonarc.workflows.StepRunner` (Layer 3) composes extraction, ID normalization, optional draft auditing, optional voice harvesting, and `StepTrace` collection on top of it:

```mermaid
sequenceDiagram
    participant App as Game / Pipeline
    participant TL as Timeline (Layer 2)
    participant Runner as StepRunner (Layer 3)
    participant Res as MentionResolver
    participant DB as SQLiteStore
    participant LLM as Generator / Extractor LLM
    participant Hook as EngineHooks

    App->>TL: with timeline.step(85, query) as tx
    Note over TL,DB: If rerun_clean=True, checks for child-branch conflicts on enter
    TL->>DB: Recursive Lineage CTE (step < 85)
    TL->>Res: resolve(text, mentions, entities, aliases)
    TL->>DB: Bounded FTS5 + lineage episode & voice fetch
    TL-->>App: tx.context (POV-projected StepContext)
    App->>App: adapter.render(tx.context)
    App->>LLM: Generate next scene / dialogue
    LLM-->>App: generated_scene
    App->>Runner: runner.extract_delta(tx.context, generated_scene)
    Runner->>LLM: DeltaExtractor.extract_delta(system_prompt, user_prompt, text)
    Runner-->>App: ExtractionOutcome (normalized_delta)
    App->>TL: tx.stage_delta(outcome.normalized_delta)
    opt harvest_voice=True
      App->>TL: timeline.voice.harvest(...) then tx.stage_exemplars(...)
    end
    Note over TL,DB: On clean exit: atomic rollback to step-1 (rerun_clean), then persist
    TL->>Hook: on_before_commit(...) / on_gate_rejected('gate2', ...)
    TL->>DB: Atomic commit (revisions + episodes + epistemics + vetted exemplars)
    TL->>Hook: on_after_commit(...)
    Note over App,DB: Any unhandled exception inside `with` aborts without modifying DB!
```

Choose the orchestration pattern that matches *when* `scene_text` exists so you never run `retrieve_context()` twice for the same step:

- **Pattern A — Pre-Existing Text Ingestion (`StepRunner.run_step`):** Use this for literary translation, book ingestion, or benchmark playback where `source_scene` already exists before Step 85 starts. `run_step()` opens `timeline.step(step, query)` once, runs extraction (plus optional draft auditing and voice harvesting), commits atomically, and returns `StepRunResult(commit, trace)`:
  ```python
  # doctest: skip
  result = runner.run_step(85, source_scene, query=query, harvest_voice=True)
  print(result.trace.model_dump(mode="json"))  # context summary, delta, voice counts, usage
  ```
- **Pattern B — Live Interactive Generation (`with timeline.step(...) as tx:`):** Use this for RPGs, visual novels, and live agent turns where you must render `tx.context` *first* to generate `generated_scene`. Calling `retrieve_context()` followed by `runner.run_step()` would run the lineage CTE and FTS5 twice; opening `with timeline.step(...) as tx:` retrieves context **once** and commits atomically on exit:
  ```python
  # doctest: skip
  with timeline.step(85, query) as tx:
      prompt = adapter.render(tx.context)
      generated_scene = call_your_llm(prompt)

      # Option 1: LLM extraction through StepRunner (Layer 3)
      outcome = runner.extract_delta(tx.context, generated_scene)
      tx.stage_delta(outcome.normalized_delta)

      # Option 2: deterministic deltas from a game engine (zero LLM calls)
      # tx.stage_delta(StepDelta(entities=[...], episodes=[...]))
      # tx.stage_exemplars([VoiceExemplar(...)])
      # tx.set_checkpoint(content_hash=..., metadata={...})
  ```

### 6.2 Zero-Dependency Extractors, Normalization & Caching ([`extractors/`](../src/canonarc/extractors))

`canonarc` ships with zero-dependency HTTP extractors (using `urllib.request`) that handle `<think>` block stripping, Markdown JSON fence stripping, transient `429`/`5xx` retries, and Pydantic validation-error repair loops. Wrap any extractor in `CachedDeltaExtractor` for SHA-256 disk caching during dev/CI:

```python
import tempfile
from canonarc import POVSpec, RetrievalQuery, World
from canonarc.extractors import CachedDeltaExtractor, CallableExtractor
from canonarc.models import EntityInput
from canonarc.presets import InteractiveFictionAdapter
from canonarc.workflows import StepRunner

# Deterministic stand-in (swap for OpenAICompatibleExtractor.from_gemini() / from_deepseek() / from_lmstudio())
def mock_extractor_llm(prompt: str, schema: dict) -> str:
    return (
        '{"entities": [{"entity_id": "char_arthur", "state": {"mood": "resolute"}}],'
        ' "episodes": [{"episode_id": "ep_council_85", "predicate": "decree",'
        ' "summary": "Arthur ordered the northern watchtowers reinforced.",'
        ' "participants": {"char_arthur": "actor"}, "witnesses": ["char_arthur"], "salience": 7.5}]}'
    )

with tempfile.TemporaryDirectory() as cache_dir, World(":memory:") as world:
    timeline = world.timeline("main")
    timeline.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)

    raw_extractor = CallableExtractor(mock_extractor_llm, model="mock-v1")
    extractor = CachedDeltaExtractor(raw_extractor, cache_dir=cache_dir)
    adapter = InteractiveFictionAdapter()
    runner = StepRunner(timeline, adapter=adapter, extractor=extractor)

    query = RetrievalQuery(text="Arthur inspected the map.", pov=POVSpec.single("char_arthur"))

    # Single-pass live generation transaction (zero double-retrieval!)
    with timeline.step(85, query) as tx:
        prompt = adapter.render(tx.context)
        generated_scene = "Arthur steadied his voice and ordered the northern watchtowers reinforced."
        outcome = runner.extract_delta(tx.context, generated_scene)
        tx.stage_delta(outcome.normalized_delta)

    arthur = next(e for e in timeline.snapshot(85).entities if e.entity_id == "char_arthur")
    assert arthur.state["mood"] == "resolute"
    print("Billable tokens:", extractor.billable_usage.total_tokens)
```

**Bridging LangChain or custom SDKs (`CallableExtractor` & `JsonCompletionClient`):** If your application already manages LLM clients (e.g., LangChain, Anthropic SDK, Google GenAI), pass `messages_fn` so `canonarc` keeps the static `system_prompt` separate from the dynamic `user_prompt` (preserving provider prefix caching even across validation retries) and return `(payload, usage)` to bridge token telemetry into `CachedDeltaExtractor`. Because `CallableExtractor` and `CachedDeltaExtractor` also implement `JsonCompletionClient.call_json_api(...)`, the **exact same adapter** powers `DeltaExtractor`, `LLMInflectionGenerator`, and `LLMVoiceQualityScorer` with unified `on_usage` accounting:

```python
# doctest: skip
from canonarc.extractors import CachedDeltaExtractor, CallableExtractor
from canonarc.models import StepDelta
from canonarc.workflows import LLMVoiceQualityScorer
from canonarc.workflows.inflection import LLMInflectionGenerator

def call_sdk(system_prompt: str, user_prompt: str, schema: dict, *, max_tokens=None, temperature=None):
    # `schema` is StepDelta's JSON schema during extraction, and {} for generic JSON calls
    # (inflections / Gate-2 voice scoring). Optional max_tokens / temperature are forwarded when accepted.
    if schema:
        parsed, usage_meta = my_structured_caller.invoke(system_prompt, user_prompt, schema=StepDelta)
        return parsed, usage_meta
    raw_json, usage_meta = my_json_caller.invoke(
        system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
    )
    return raw_json, usage_meta  # accepts TokenUsage or OpenAI / Anthropic / LangChain usage dicts

raw_extractor = CallableExtractor(
    messages_fn=call_sdk,
    model="gemini-2.5-flash",          # flows into CachedDeltaExtractor & inflection cache keys
    max_retries=2,
    on_usage=my_ledger.record,         # unified callback across extraction, inflections, and voice scoring
)
extractor = CachedDeltaExtractor(raw_extractor, cache_dir=".canonarc_cache")

# Reuse the same adapter across all three LLM subsystems:
inflector = LLMInflectionGenerator(extractor, cache_dir=".canonarc_inflections")
voice_scorer = LLMVoiceQualityScorer(extractor)
```

**Why normalization matters:** Even when an LLM emits natural surface names (`"Arthur"`, `"the old wizard"`) instead of canonical IDs (`"char_arthur"`, `"char_merlin"`), or links an `EdgeDelta.caused_by_episode_id` to a newly created episode in the same step, `normalize_delta_for_timeline()` (`canonarc.workflows.extraction`) automatically maps surface names back to canonical IDs and resolves intra-step symbolic episode references before writing to SQLite. `StepRunner.extract_delta()` calls it for you; custom pipelines can call it directly on their timeline.

**Long-book entity hygiene (`known_entity_scope`):** In multi-hundred-chunk books, a minor character introduced early may reappear many chapters later under a new epithet not yet in `AliasRecord`—causing them to miss `ctx.entities` and `ctx.related_entities`. Pass `known_entity_scope="characters_compact"` (or `"all_compact"` to include locations/factions/artifacts) to `build_extraction_messages_for_timeline()` / `build_extraction_prompt_for_timeline()` (both in `canonarc.workflows.extraction`) or `StepRunner.extract_delta()` to append a terse 1-line cast roster (`char_arthur=Arthur/Artur, char_guinevere=Guinevere/Ginevra, ...`, ~3–5 tokens per entity) to `user_prompt` without disturbing the cached `system_prompt` prefix. Use `max_roster_entities` to bound the list on very large corpora.

### 6.3 Prompt Adapters & Rendered Prompt Outputs ([`presets/`](../src/canonarc/presets))

`adapter.render(ctx)` renders the exact same `StepContext` in a format optimized for its target domain. Adapters own no policy: pair them with a `WorldPolicy` factory of the same domain.

#### 1. `InteractiveFictionAdapter` *(Default)*
Pass `include_background_edges=True` to also render off-screen 1-hop ties (`ctx.background_edges`) under a separate heading.

```markdown
### Active Scene Narrative Context (Step: 95)

#### Characters Present & State:
- **Arthur** (char_arthur): mood: calm (was: furious at step 82)
- **Merlin** (char_merlin): mood: calm, disguised as: beggar (pierced) [private: intent=guard_crown]

#### Interpersonal Stances & Register:
- char_arthur → char_merlin: register=formal, tone=neutral, trust=0.0 (because: Reconciled in the council chamber)
- char_mordred → char_arthur [facade]: register=formal, tone=devoted, trust=0.0

#### Episodic Memory (Relevant Past Events):
- [Step 82 | argument @ loc_council_chamber | witnessed by: char_arthur, char_merlin] Arthur and Merlin argued fiercely over the concealed prophecy.

#### Voice Bank (Historical Dialogue Anchors):
- char_arthur [formal, calm]: "I beseech your counsel, venerable wizard, for the kingdom stands upon the precipice."
```

#### 2. `TranslationAdapter`
Emphasizes Tier 1 binding grammar/exonyms, entity kinds, translator `notes`, T–V register, and target-language voice anchors—rendering clean human names by default (`show_entity_ids=False`) while extraction helpers keep full canonical IDs. Supports `include_kind` (`True`, `"non_character"`, `False`), `extra_attributes`, `max_attr_chars`, `empty_text`, `max_voice_per_speaker`, and priority-ordered `max_context_chars` budgeting:

```markdown
## Scene character state & register — binding
- Arthur [character]: target='Artur', M, type_1 [mood: calm]; notes: clipped royal cadence
- Merlin [character]: target='Merlin', M, type_1
- Arthur → Merlin: register=Vi, tone=calm

## Relevant narrative episodes — context
- [Step 82 | witnessed by: Arthur, Merlin] Arthur and Merlin argued fiercely over the war plans.

## Character voice bank — stylistic anchor
- Arthur (Vi): "Molim vas da me saslušate pažljivo, jer kraljevstvo visi o koncu sudbine."
```

#### 3. `SimulationAdapter` *(paired with `simulation_config()`)*
Emphasizes tick-based agent state, numerical affinity edges, and collective event memory (shown here in a non-literary multi-agent tick domain):

```text
=== Agent Simulation State (Tick 120) ===
Agent agent_01 (Alice): state={'energy': 80, 'morale': 'optimistic'}
Relation [stance] agent_01 -> agent_02: {'affinity': 0.85, 'stance': 'cooperative'}
Episodic Memory:
  [Tick 42 | item_transfer] Alice shared her medical supplies with Bob
Past Utterance Anchors:
  agent_01: We should pool our rations before crossing the mountain pass.
```

#### 4. `ConversationalAdapter` *(paired with `conversational_config()`)*
Designed for multi-party dialogues, meetings, and Theory-of-Mind transcripts (such as FANToM). Defaults to chronological ordering (`order_episodes_by="step"`), interleaves unobserved absence gaps (`EpisodeGap`), and tags directly co-witnessed turns vs. secondhand recaps without leaking hidden content:

```markdown
### Conversation Context (Turn 8)
Perspective: What Arthur knows about Mordred's knowledge
Co-presence: Arthur and Mordred were co-present and directly heard the turns marked `co-present` together.

#### Participants:
- **Arthur** (char_arthur) (location_id=loc_council_chamber)
- **Mordred** (char_mordred) (location_id=loc_council_chamber)

#### Conversation History:
- [Turns 2–4: 3 turns occurred while absent/unobserved]
- [Turn 5 | disclosure @ loc_council_chamber | co-present] Arthur announced the border patrol schedule.
- [Turn 6 | reported at Turn 7 (secondhand by Guinevere)] Guinevere told Mordred that the council ended early.
```

#### 5. `NarrativeToMAdapter` *(paired with `narrative_tom_config()`)*
Designed for closed-world prose Theory-of-Mind reasoning (OpenToM, ToMi, Faux Pas, BigToM). Pairs with `narrative_tom_config()` (Tiers `{1, 2, 3, 4, 6}`, Tier 5 Voice Bank disabled) and `DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS` (compact extraction schema) to separate observable state, `[inferred private: ...]`, and outward `[facade]` edges cleanly:

```markdown
### Narrative Context (Step 5)
Perspective: What Mordred knows about Arthur's knowledge

#### Entities & Mental States:
- **Arthur** (char_arthur) (location_id=loc_armory) [inferred private: true_feeling=anxious]
- **Mordred** (char_mordred) (location_id=loc_courtyard)

#### Interpersonal Relations & Facades:
- Mordred → Arthur [facade]: tone=devoted

#### Narrative Events:
- [Step 3 | item_transfer @ loc_armory] Arthur moved Excalibur to the armory while Mordred was in the courtyard.
```

### Situated Intent Synthesis & Causal Vocabulary Registry

Two optional Layer 3 workflow features strengthen generation and extraction quality on long-horizon or high-stakes scenes:

1. **Situated Intent Synthesis (`StepRunner.prepare_turn`, `LLMIntentSynthesizer`, `SituatedPromptAdapter`):**
   An optional pre-generation *Mind* layer that converts a character's POV `StepContext`, causal trajectories (`prior_state`), `facade` vs. `stance` splits, and subjective bystander secrecy (`epistemic_diff`) into a structured `SituatedIntent` (`stance_mode`, `appraisal`, `behavioral_goals`, `must_conceal_or_avoid`, `voice_overrides`). `apply_intent_to_context()` prunes irrelevant episodes (preserving causal pins) and re-ranks Tier 5 voice exemplars per addressee via `timeline.voice.rank_for_targets(...)`; `SituatedPromptAdapter` wraps any existing `PromptAdapter` to render the intent block. See [`docs/situated-intent.md`](situated-intent.md).
2. **Causal Vocabulary Registry (`ExtractionConfig(vocabulary=VocabularyConfig(...))`):**
   Prevents drift in extracted `entity_kinds`, `relation_types`, `episode_predicates`, and `state_keys` without mutating the static `system_prompt` (preserving prefix-cache hits). In `mode="reuse_or_mint"`, active tokens are harvested from the causal `TimelineSnapshot` at `step - 1`, rendered as a terse block in `user_prompt`, and canonicalized via `canonicalize_vocabulary_token()`. In `mode="fixed"`, only `seed_*` tokens are allowed and static JSON-schema `enum` constraints are injected into the extraction schema. See [`docs/presets.md`](presets.md#25-causal-vocabulary-registry-vocabularyconfig-on-extractionconfig).

### 6.4 Customizing `WorldPolicy` & Lifecycle Hooks ([`hooks.py`](../src/canonarc/hooks.py))

Policy is supplied to the `World`, independently of the adapter, so you can adapt `canonarc` to non-narrative domains (such as multi-agent negotiation or comms simulations) without touching engine internals:

```python
from canonarc import World, WorldPlugins
from canonarc.hooks import BaseEngineHooks
from canonarc.policy import EpisodicPolicy, EpisodicScoringPolicy, VoicePolicy
from canonarc.presets import SimulationAdapter, simulation_config

class TelemetryHooks(BaseEngineHooks):
    def on_after_commit(self, step, timeline_id, committed_episodes, indexed_exemplars):
        print(f"[{timeline_id}@{step}] +{len(committed_episodes)} eps, +{len(indexed_exemplars)} voice")

    def on_gate_rejected(self, stage, text, reason, metadata):
        print(f"Voice rejected at {stage}: {reason}")

custom_policy = simulation_config(
    voice=VoicePolicy(
        hard_filter_keys=("channel",),                     # e.g. "slack" vs "email" instead of "register"
        soft_boost_weights={"urgency": 0.25, "stance": 0.15},
    ),
    episodic=EpisodicPolicy(
        scoring=EpisodicScoringPolicy(provenance_bonus=1.2, semantic_weight=0.5, base_decay_rate=0.02),
    ),
)

world = World(
    ":memory:",
    policy=custom_policy,
    plugins=WorldPlugins(hooks=(TelemetryHooks(),)),
)
adapter = SimulationAdapter()   # pass to StepRunner(world.timeline("sim"), adapter=adapter, ...)
world.close()
```

---

## Chapter 7: Production Operations — Series Bibles, Deterministic QA Repair Loops & Entity Hygiene

> **Learning Objectives:** Bootstrap and sync a human-editable Series Bible (`BibleService`), enforce zero-LLM pre-commit QA repair loops (`VerificationService.verify_draft`), and prevent or atomically merge duplicate entities (`FuzzyEntityGuardConfig`, `timeline.entities.merge`).

Running `canonarc` across 500-chapter novels, multi-thousand-line localization spreadsheets, or long-running RPG campaigns requires three operational guardrails around the core loop.

### 7.1 Day-0 Series Bible Lifecycle (`canonarc.bible`)

`BibleService(timeline)` turns a `Timeline` into a bidirectional Series Bible workflow: bootstrap an initial cast/glossary sequentially from raw prose (logging `BibleConflict`s instead of silently flipping attributes), export to Excel-friendly CSV / JSON / Markdown, and re-import human edits idempotently via SHA-256 change detection (`sync_if_changed()`):

```python
import tempfile
from pathlib import Path
from canonarc import World
from canonarc.bible import BibleSection, BibleService
from canonarc.extractors import CallableExtractor

def mock_bible_llm(prompt: str, schema: dict) -> str:
    return (
        '{"entities": ['
        '  {"entity_id": "char_arthur", "kind": "character", "canonical_name": "Arthur",'
        '   "base_attributes": {"target_name": "Artur", "gender": "M", "declension": "type_1"},'
        '   "aliases": ["King Arthur"]}'
        '], "edges": []}'
    )

with tempfile.TemporaryDirectory() as tmp, World(":memory:") as world:
    tl = world.timeline("main")
    bible = BibleService(tl)

    # 1. Bootstrap cast & glossary sequentially from prose sections
    report = bible.bootstrap(
        [BibleSection(section_id="ch_01", title="Chapter 1", text="King Arthur rode to Camelot.")],
        client=CallableExtractor(mock_bible_llm),
        source_lang="en",
        target_lang="sr",
        step=0,
        commit=True,
        check_duplicates=True,
    )
    assert len(report.draft.entities) == 1 and len(report.draft.conflicts) == 0

    # 2. Export UTF-8 BOM CSV for human editors in Excel / Google Sheets
    csv_path = Path(tmp) / "bible.csv"
    bible.export(csv_path, include_provenance=True, excel_bom=True)

    # 3. Idempotent sync: returns skipped=True when file hash is unchanged
    sync_res = bible.sync_if_changed(csv_path, step=0, mode="upsert")
    assert sync_res is not None
```

See [`docs/series-bible.md`](series-bible.md) for conflict resolution, JSON lossless round-tripping, and `canonarc export` / `canonarc import` CLI flags.

### 7.2 Pre-Commit Verification & Draft Repair Loops (`canonarc.verify`)

`VerificationService` ships **14 verification rules** (9 enabled by default via `default_verification_rules()`, plus 5 opt-in rules), automatically filtered to the active `GraphPolicy` tiers:
- **9 Default Rules (`default_verification_rules()`):** `exonym_leak`, `target_term_compliance`, `near_duplicate_entity`, `unexplained_register_flip`, `register_vocabulary_drift`, `voice_target_alignment`, `deterministic_pov_leak`, `ledger_fact_consistency`, and `commitment_continuity`.
- **4 Opt-In Structural/Localization Rules:** `script_consistency`, `placeholder_preservation`, `untranslated_source`, `omission_guard`.
- **1 Opt-In Model-Assisted Rule:** `observer_inference_probe` (requires an injected `JsonCompletionClient`; it probes an isolated observer view and never receives the author POV).

`VerificationService.verify_draft()` is **pure**: call it inside `with timeline.step(...) as tx:` before staging a delta. If it fails, pass `format_repair_instructions(scorecard)` (from `canonarc.verify`) back to your generator LLM for a targeted retry (or plug `CallableVerificationRule` for domain-specific checks):

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.verify import (
    PlaceholderPreservationRule,
    VerificationService,
    default_verification_rules,
    format_repair_instructions,
)
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"target_name": "Artur", "gender": "M"},
        ),
        step=0,
    )

    verifier = VerificationService(tl, rules=[*default_verification_rules(), PlaceholderPreservationRule()])
    source = "Arthur entered the hall. [[IMG_1]]"
    bad_draft = "Arthur je ušao u dvoranu."  # Leaked English exonym + dropped [[IMG_1]]

    with tl.step(1, RetrievalQuery(text=source)) as tx:
        scorecard = verifier.verify_draft(tx.context, bad_draft, source_text=source)
        assert not scorecard.passed
        repair_prompt = format_repair_instructions(scorecard)  # Feed back to generator LLM

        fixed_draft = "Artur je ušao u dvoranu. [[IMG_1]]"
        retry = verifier.verify_draft(tx.context, fixed_draft, source_text=source)
        assert retry.passed
        tx.stage_delta(StepDelta())
```

`VerificationScorecard` exposes per-dimension scores (`terminology_fidelity` through
`ledger_consistency`), `overall_score`, severity-grouped issues, `render()`/`export()`,
and the deterministic `repair_brief`. You can also pass `verifier=VerificationService(tl)`
directly into `StepRunner(tl, verifier=...)` and call `run_step(..., verify_draft=True)`
— a failing draft aborts the transaction with `VerificationBlockedError` unless
`on_verify_failure="sanitize"` and a `sanitizer` produce a re-verified draft. For
counterfactual candidate selection, `StepRunner.run_best_of_n(...)` evaluates drafts in
isolated `timeline.speculate()` branches and promotes the highest-scoring clean one.
Run `canonarc verify story.sqlite --fail-on error` in CI.

### 7.3 Long-Horizon Entity Hygiene: Inflections, Fuzzy Guards & Atomic Merges

Over hundreds of scenes, extractors can misspell names or mint duplicate IDs (`char_merlin` vs. `char_merlin_wizard`), while inflected languages (Serbian, Russian, German, Polish) bend names into case endings (`"Arturu"`, `"Arturom"`). `canonarc` handles all three deterministically:

1. **Morphological Inflections:** Attach `CallableInflectionGenerator` or batched `LLMInflectionGenerator` on `WorldPlugins` so `register()` / `seed()` / `expand_inflections()` automatically populate `kind="inflection"` aliases.
2. **Write-Time Fuzzy Entity Guard (`WorldPolicy.fuzzy_guard`):** Configure `FuzzyEntityGuardConfig(max_edit_distance=2, mode="canonicalize", min_length=5, same_initial=True, same_kind=True)` so minor extractor typos auto-canonicalize to existing IDs during `normalize_delta_for_timeline()` (ties safely emit `action="ambiguous"` instead of guessing).
3. **Post-Hoc Duplicate Scan & Atomic Merge (`timeline.entities.merge`):** Rewrites entities, aliases, directed edges, Tier 5 voice exemplars, Tier 6 episodes, and `epistemic_states` in one transaction, tombstoning the duplicate:

```python
from canonarc import World, WorldPolicy
from canonarc.verify import VerificationService
from canonarc.models import EntityInput
from canonarc.policy import FuzzyEntityGuardConfig

policy = WorldPolicy(
    fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=2, mode="canonicalize", min_length=5)
)
with World(":memory:", policy=policy) as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_merlin", canonical_name="Merlin"), step=0)
    # Write-time fuzzy guard auto-canonicalizes minor 1-char typo ("Merlyn" -> "char_merlin"):
    tl.entities.register(EntityInput(entity_id="char_merlyn", canonical_name="Merlyn"), step=1)
    assert len(tl.snapshot(1).entities) == 1

    # Post-hoc scan catches title-prefixed duplicates ("Sir Merlin") that exceed edit distance 2:
    tl.entities.register(EntityInput(entity_id="char_sir_merlin", canonical_name="Sir Merlin"), step=1)
    dups = VerificationService(tl).find_duplicate_candidates(at_step=1, fuzzy_threshold=70.0)
    assert len(dups) == 1

    # Always preview with dry_run=True before mutating a production save:
    preview = tl.entities.merge("char_sir_merlin", "char_merlin", step=2, dry_run=True)
    report = tl.entities.merge(
        "char_sir_merlin",
        "char_merlin",
        step=2,
        conflict_strategy="canonical_wins",
        reason="Merged title-prefixed duplicate",
    )
    assert "Sir Merlin" in report.aliases_added
```

See [`docs/auditing-and-entity-hygiene.md`](auditing-and-entity-hygiene.md) for all 14 verification rules, inflection caching, and CLI `canonarc duplicates` / `canonarc merge` commands.

---

## Chapter 8: End-to-End Capstone & CLI Debugging — The Arthur & Merlin Case Study

> **Learning Objectives:** Run a complete, self-contained script exercising all 6 tiers—seeding, alias coreference, disguises, causal provenance, trajectory tracking, omniscient vs. ignorant vs. deceived POV projection, branching, diffing, rollback, and CLI inspection.

### 8.1 Complete Runnable Script

Save this script as `walkthrough_arthur.py` and run `python walkthrough_arthur.py` (works 100% offline with zero API keys):

```python
from canonarc import (
    AliasRecord,
    EpisodeInput,
    POVSpec,
    RetrievalQuery,
    StepDelta,
    VoiceExemplar,
    World,
)
from canonarc.models import EdgeDelta, EntityDelta, EntityInput
from canonarc.presets import InteractiveFictionAdapter

with World("arthur_study.sqlite") as world:
    timeline = world.timeline("main")
    adapter = InteractiveFictionAdapter()

    # 1. Tier 1 & Tier 4: Seed entities, aliases, and a scoped disguise at Step 0
    timeline.entities.register(
        EntityInput(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"title": "King", "gender": "M"},
            state={"mood": "calm"},
            private_state={"suspicion": "merlin_hiding_prophecy"},
        ),
        step=0,
    )
    timeline.entities.register(
        EntityInput(
            entity_id="char_merlin",
            canonical_name="Merlin",
            base_attributes={"title": "Court Wizard", "gender": "M"},
            state={"mood": "calm"},
        ),
        aliases=[
            "the old wizard",
            AliasRecord(
                alias="the grey pilgrim",
                entity_id="char_merlin",
                kind="disguise",
                persona_name="The Grey Pilgrim",
            ),
        ],
        step=0,
    )
    # Record who can pierce Merlin's disguise (Mordred is not in the group, so Mordred is fooled!)
    timeline.epistemics.record_common_knowledge(
        step=0,
        group_members=["char_merlin", "char_arthur"],
        target_type="alias",
        target_key="char_merlin:the grey pilgrim",
    )
    timeline.entities.register(
        EntityInput(
            entity_id="char_mordred",
            canonical_name="Mordred",
            base_attributes={"title": "Knight", "gender": "M"},
            state={"mood": "watchful"},
        ),
        step=0,
    )

    # 2. Tier 2 & Tier 5: Seed initial stances, a facade, and vetted voice anchors (Step 10)
    timeline.commit_step(
        10,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "formal", "tone": "respectful"},
                ),
                EdgeDelta(
                    source_id="char_mordred",
                    target_id="char_arthur",
                    relation_type="stance",
                    state={"register": "informal", "tone": "hostile"},
                ),
                EdgeDelta(
                    source_id="char_mordred",
                    target_id="char_arthur",
                    relation_type="facade",
                    state={"register": "formal", "tone": "devoted"},
                ),
            ]
        ),
        exemplars=[
            VoiceExemplar(
                step=10,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text="I beseech your counsel, venerable wizard, for the realm stands upon a razor edge.",
                metadata={"register": "formal", "tone": "respectful"},
                quality_score=9.5,
            ),
            VoiceExemplar(
                step=10,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text="You left the northern watchtowers unmanned while raiders burned our border granaries!",
                metadata={"register": "informal", "tone": "furious"},
                quality_score=9.2,
            ),
        ],
    )

    # 3. Tier 3 & Tier 6: Secret council argument at Step 82 (Mordred NOT present)
    timeline.commit_step(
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
                    state={"register": "informal", "tone": "furious"},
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
                    salience=9.0,
                )
            ],
        ),
    )

    # 4. Step 90: Arthur cools down (state resets cleanly, trajectory preserves Step 82!)
    timeline.commit_step(
        90,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "calm"},
                    reason="Regained composure before the court assembled",
                )
            ],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "formal", "tone": "guarded"},
                )
            ],
        ),
    )

    # 5. Step 92: Feed Mordred a deceptive cover story
    timeline.epistemics.record_belief(
        step=92,
        observer_chain=["char_mordred"],
        target_type="episode",
        target_key="ep_arg_82",
        source="testimony",
        believed_payload={"summary": "Arthur reprimanded Merlin over a missing grain ledger."},
        is_deceptive=True,
    )

    # --- RETRIEVAL COMPARISON AT STEP 95 ---
    scene_text = "Arthur addressed the grey pilgrim while Mordred listened intently."

    # Lens A: Arthur's POV (pierces disguise, knows secret prophecy, sees Mordred's facade only)
    ctx_arthur = timeline.retrieve_context(
        95,
        RetrievalQuery(text=scene_text, pov=POVSpec.single("char_arthur")),
    )
    print("=== ARTHUR POV ===")
    print(adapter.render(ctx_arthur))

    # Lens B: Mordred's POV (fooled by disguise -> masked:char_merlin, recalls cover story only!)
    ctx_mordred = timeline.retrieve_context(
        95,
        RetrievalQuery(text=scene_text, pov=POVSpec.single("char_mordred")),
    )
    print("\n=== MORDRED POV ===")
    print(adapter.render(ctx_mordred))

    # --- TIME TRAVEL: BRANCH & DIFF ---
    # Fork BEFORE the Step 82 argument to explore a peaceful route
    peaceful = timeline.branch(at_step=50, name="peaceful_council")
    diff = world.diff_timelines("main", "peaceful_council", at_step=95)
    print("\n=== TIMELINE DIFF (main vs peaceful_council @ step 95) ===")
    print("Changed keys:", [change.subject_key for change in diff.changed])
```

### 8.2 What to Observe in the Output

- **In `ARTHUR POV`:**
  - Arthur shows `mood: calm [private: suspicion=merlin_hiding_prophecy] (was: furious at step 82)` plus his own `[reason: Regained composure before the court assembled]`.
  - `"the grey pilgrim"` resolves to `char_merlin` with `disguised as: The Grey Pilgrim (pierced)`.
  - Mordred's hidden `hostile` stance is concealed behind `char_mordred → char_arthur [facade]: register=formal, tone=devoted, trust=0.0`.
  - `ep_arg_82` recalls the true dragon prophecy summary, and Arthur's active `formal` stance filters Tier 5 Voice Bank strictly to his formal exemplar.
- **In `MORDRED POV`:**
  - `"the grey pilgrim"` is masked to `masked:char_merlin` (`The Grey Pilgrim`) with Merlin's `base_attributes` and true edges stripped.
  - Arthur's `private_state` is redacted (`{}`).
  - `ep_arg_82` renders the cover story: *"Arthur reprimanded Merlin over a missing grain ledger."*
  - Because `char_arthur → char_merlin` is hidden from Mordred, Tier 5 Voice Bank has no register filter on Arthur and returns his non-spoiler stylistic anchors (demonstrating Chapter 4.3's rule: keep closed-door plot secrets out of Tier 5 exemplars!).
- **In `TIMELINE DIFF`:**
  - `peaceful_council` (forked at Step 50) never experienced Step 82 or Step 90, so `char_arthur` and `char_arthur:stance->char_merlin` appear in `changed`.

<details>
<summary>Click to view exact console output of <code>walkthrough_arthur.py</code></summary>

```text
=== ARTHUR POV ===
### Active Scene Narrative Context (Step: 95)

#### Characters Present & State:
- **Arthur** (char_arthur): mood: calm [private: suspicion=merlin_hiding_prophecy] (was: furious at step 82) [reason: Regained composure before the court assembled]
- **Merlin** (char_merlin): mood: calm, disguised as: The Grey Pilgrim (pierced)
- **Mordred** (char_mordred): mood: watchful

#### Interpersonal Stances & Register:
- char_arthur → char_merlin: register=formal, tone=guarded, trust=0.0
- char_mordred → char_arthur [facade]: register=formal, tone=devoted, trust=0.0

#### Episodic Memory (Relevant Past Events):
- [Step 82 | argument] Arthur confronted Merlin over the concealed dragon prophecy in the council chamber.

#### Voice Bank (Historical Dialogue Anchors):
- char_arthur [formal, respectful]: "I beseech your counsel, venerable wizard, for the realm stands upon a razor edge."

=== MORDRED POV ===
### Active Scene Narrative Context (Step: 95)

#### Characters Present & State:
- **Arthur** (char_arthur): mood: calm (was: furious at step 82) [reason: Regained composure before the court assembled]
- **Mordred** (char_mordred): mood: watchful
- **The Grey Pilgrim** (masked:char_merlin): mood: neutral, disguised as: The Grey Pilgrim

#### Interpersonal Stances & Register:
- char_mordred → char_arthur [facade]: register=formal, tone=devoted, trust=0.0
- char_mordred → char_arthur: register=informal, tone=hostile, trust=0.0

#### Episodic Memory (Relevant Past Events):
- [Step 82 | argument] Arthur reprimanded Merlin over a missing grain ledger.

#### Voice Bank (Historical Dialogue Anchors):
- char_arthur [informal, furious]: "You left the northern watchtowers unmanned while raiders burned our border granaries!"
- char_arthur [formal, respectful]: "I beseech your counsel, venerable wizard, for the realm stands upon a razor edge."

=== TIMELINE DIFF (main vs peaceful_council @ step 95) ===
Changed keys: ['char_arthur', 'char_arthur:stance->char_merlin']
```

</details>

### 8.3 Debugging the Save File with the `canonarc` CLI

Inspect `arthur_study.sqlite` directly from the terminal (add `--json` to any subcommand for scripts):

```bash
# 1. Visualize the branching timeline DAG
canonarc tree arthur_study.sqlite
# main [head=92]
# └─ peaceful_council (fork@50) [head=50]

# 2. Inspect world state through Mordred's POV (or a higher-order --pov-chain) at Step 95
canonarc inspect arthur_study.sqlite --timeline main --step 95 --pov char_mordred \
    --text "Arthur addressed the grey pilgrim while Mordred listened intently."
canonarc inspect arthur_study.sqlite --timeline main --step 95 --pov-chain char_arthur>char_mordred

# 3. Compare subjective (anti-metagaming) or omniscient belief gaps between two characters
canonarc epistemic-diff arthur_study.sqlite char_arthur char_mordred --step 95 --perspective subjective

# 4. Compare two divergent timelines
canonarc diff arthur_study.sqlite main peaceful_council --step 95

# 5. Trace Arthur's full revision trajectory across steps
canonarc history arthur_study.sqlite char_arthur --timeline main

# 6. Export the Series Bible to Markdown, JSON, or Excel-friendly CSV (with optional read-only provenance)
canonarc export arthur_study.sqlite bible.md --timeline main --include-state --include-provenance
canonarc export arthur_study.sqlite glossary.csv --step 0 --include-provenance --excel-bom

# 7. Preview and sync edits from a CSV or JSON Bible back into the database (or short-circuit when unchanged)
canonarc import arthur_study.sqlite glossary.csv --step 0 --dry-run
canonarc import arthur_study.sqlite glossary.csv --step 0 --mode upsert --if-changed

# 8. Run deterministic continuity QA, scan for near-duplicates, and preview an atomic merge
canonarc verify arthur_study.sqlite --from-step 0 --to-step 95 --fail-on error
canonarc duplicates arthur_study.sqlite --threshold 88.0
canonarc merge arthur_study.sqlite char_merlyn char_merlin --dry-run
```

---

## Chapter 9: Scaling, Benchmarks, Symptom-to-Cure Reference & Diagnostic Labs

> **Learning Objectives:** Understand `canonarc`'s real-world scaling envelope, diagnose production failure modes via a Symptom-to-Cure matrix, navigate every module in `src/canonarc/`, and test your mastery with 4 "Break It & Fix It" diagnostic labs.

### 9.1 Engine Scaling & Latency Benchmarks

Measured by [`scripts/benchmark_engine_performance.py`](../scripts/benchmark_engine_performance.py) (full tables in [`docs/benchmarks.md`](benchmarks.md)):

| Timeline Steps | Active Characters | Commit / Step | Zero-Copy `branch()` | 1-Step `rollback_to()` | `retrieve_context()` P50 | Post-Consolidation P50 | SQLite Save Size (Raw $\to$ Consolidated) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 12 | 1.43 ms | **0.101 ms** | **0.130 ms** | 9.84 ms | **6.84 ms** | 272 KB $\to$ **188 KB** (-30.9%) |
| 500 | 50 | 1.54 ms | **0.090 ms** | **0.169 ms** | 40.23 ms | **27.07 ms** | 1,000 KB $\to$ **424 KB** (-57.6%) |
| 1,500 | 120 | 1.52 ms | **0.071 ms** | **0.144 ms** | 57.04 ms | **43.14 ms** | 2,296 KB $\to$ **520 KB** (-77.4%) |

### 9.2 Production Symptom-to-Cure Matrix

Benchmarks across 3K–12K synthetic stories ([`docs/benchmarks.md`](benchmarks.md)) and long-form localization runs highlight six recurring failure modes—each mapped to its built-in `canonarc` mitigation:

| Symptom | Root Cause | Built-in `canonarc` Cure |
| :--- | :--- | :--- |
| **NPC metagames an off-screen secret** | Extractor added an absent character to `witnesses`, or `epistemic_default="open"` exposed an unrecorded entity/edge. | Use `WorldPolicy(epistemic_default="closed")` for strict ToM, inject `CoLocationObservabilityPolicy` to derive room witnesses automatically, and verify with `timeline.epistemics.diff(..., perspective="omniscient")`. |
| **Flashback overwrites present-day mood** | Extractor emitted `EntityDelta` mutations for a flashback without setting `is_flashback=True`. | Prompt for `StepDelta(is_flashback=True, story_time=...)` so episodes & new flashback-only entities index without clobbering present-day state. |
| **Long-horizon token growth or mood drift** | Hundreds of low-salience episodes accumulate or partial reruns leave stale tail steps. | Use `timeline.step(..., rerun_clean=True)`, periodic `timeline.episodes.consolidate_auto()` / `consolidate_chapter()`, and `TranslationAdapter(max_context_chars=...)`. |
| **Mid-book duplicate entities (`char_merlin` + `char_merlyn`)** | Extractor hallucinated a new ID for a returning or inflected character. | Enable `WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=2))`, pass `known_entity_scope="characters_compact"`, run `find_duplicate_candidates()`, and merge atomically via `timeline.entities.merge()`. |
| **Exonym leaks, dropped placeholders, or silent `Vi` $\leftrightarrow$ `ti` flips** | Generator LLM ignored glossary constraints or changed register without a causal episode. | Run `VerificationService.verify_draft()` inside `with timeline.step(...) as tx:` and feed `format_repair_instructions(scorecard)` back before committing; gate CI with `canonarc verify --fail-on error`. |
| **Closed-door plot secret appears in another POV's Voice Bank** | Verbatim secret dialogue was harvested into Tier 5 `VoiceExemplar` (which is stylistic, not witness-gated). | Skip `harvest_voice=True` on secret revelation scenes (or filter secret nouns) and ensure public/disguised scenes have explicit outward `register` edges. |

### 9.3 Component Mapping (`src/canonarc/`)

| Subsystem | Primary Code File | Key Classes & Functions | Responsibility |
| :--- | :--- | :--- | :--- |
| **Policy & Models** | [`src/canonarc/policy.py`](../src/canonarc/policy.py), [`src/canonarc/models/`](../src/canonarc/models) | `WorldPolicy`, `GraphPolicy`, `VoicePolicy`, `EpisodicPolicy`, `TierProfile`; `EntityInput`/`EntityRecord`/`ProjectedEntity`, `EpisodeInput`/`EpisodeRecord`, `StepDelta`, `GraphPatch`, `EpistemicUpdate`, `StepContext` | Pure serializable policy and the Input / Record / Projected Pydantic schema surface for Tiers 1–6 |
| **Storage & CTE** | [`src/canonarc/store/`](../src/canonarc/store) | `StorageBackend`, `SQLiteStore`, `GraphRepo`, `EpistemicRepo`, `EpisodeRepo`, `VoiceRepo`, `CheckpointRepo`, `EpisodeQuery`, `ObserverFilter`, `TimelineDiff` | Typed repository boundaries, 9-table SQLite schema, recursive lineage CTE (incl. `first_seen_step`), FTS5 pre-filtering, snapshots, deletions, rollbacks |
| **Embedders** | [`src/canonarc/embedders.py`](../src/canonarc/embedders.py) | `Embedder`, `OfflineNgramEmbedder`, `CallableEmbedder`, `OpenAICompatibleEmbedder`, `OllamaEmbedder`, `EmbedderMismatchError` | CJK-aware signed CRC32 hashing, batch vectorization, mismatch detection & migration |
| **Voice Bank** | [`src/canonarc/voice/`](../src/canonarc/voice) | `VoiceBank`, `IngestionGate`, `VoiceQualityScorer`, `VoiceScoreResult`, `HeuristicVoiceQualityScorer`, `CallableVoiceQualityScorer`, `resolve_speaker_voice_targets` | Multi-script dialogue regex, Gate 1 (length + composite distinctiveness + lexical similarity deduplication), automated Gate 2 scoring via `timeline.voice.harvest()` / `harvest_utterance()`, multi-party dyadic Round-Robin retrieval |
| **Episodic Ranker** | [`src/canonarc/episodic.py`](../src/canonarc/episodic.py) | `EpisodeRanker`, `DefaultEpisodeRanker`, `EpisodicScoringPolicy`, `EpisodeConsolidator`, `CallableEpisodeConsolidator`, `HeuristicEpisodeConsolidator` | Deceived-POV safe 4-signal scorer with salience-modulated exponential decay & offline episode consolidation (`LLMEpisodeConsolidator` lives in `canonarc.workflows`) |
| **Observability** | [`src/canonarc/observability/`](../src/canonarc/observability/__init__.py) + [`src/canonarc/epistemics/co_location.py`](../src/canonarc/epistemics/co_location.py) | `ObservabilityPolicy`, `ExplicitWitnessPolicy` (Layer 0); `CoLocationObservabilityPolicy` (Layer 2 `canonarc.epistemics`) | Write-side epistemic watermark derivation from step deltas (explicit witnesses vs. spatial co-location) |
| **Mention Resolver** | [`src/canonarc/lexical/resolver.py`](../src/canonarc/lexical/resolver.py) | `MentionResolver`, `DefaultLexicalResolver` | Word-boundary, CJK-safe, shared-span, short-name stem, and `rapidfuzz` inflection matching |
| **Text Masking** | [`src/canonarc/text_masking.py`](../src/canonarc/text_masking.py) | `TextNormalizer`, `COMMON_MARKUP_PATTERNS`, `COMMON_PLACEHOLDER_PATTERNS`, `mask_ignored_spans`, `strip_ignored_spans` | Markup/placeholder masking & text normalization for lexical resolution, voice harvesting, and verification |
| **Inflections** | [`src/canonarc/lexical/inflections.py`](../src/canonarc/lexical/inflections.py) + [`src/canonarc/workflows/inflection.py`](../src/canonarc/workflows/inflection.py) | `InflectionGenerator`, `InflectionRequest`, `CallableInflectionGenerator`, `generate_inflections_batch` (pure Layer 2) and `LLMInflectionGenerator` (Layer 3) | One-shot and batched (`batch_size=25`) morphological inflection generation with shared per-item cache (`kind="inflection"`) |
| **LLM Extractors** | [`src/canonarc/extractors/`](../src/canonarc/extractors) | `DeltaExtractor`, `JsonCompletionClient`, `CallableExtractor`, `OpenAICompatibleExtractor`, `CachedDeltaExtractor`, `TokenUsage`, `load_dotenv` | Zero-dep OpenAI/Gemini/DeepSeek/LM Studio clients, unified JSON completion protocol, `<think>` stripping, retry loop, SHA-256 cache, cost estimation |
| **Lifecycle Hooks** | [`src/canonarc/hooks.py`](../src/canonarc/hooks.py) | `EngineHooks`, `BaseEngineHooks` | Observability callbacks for commit, rollback, branch, Gate 1/2 rejections, entity merges, and episode consolidation |
| **Prompt Adapters** | [`src/canonarc/presets/`](../src/canonarc/presets) | `InteractiveFictionAdapter`, `TranslationAdapter`, `SimulationAdapter`, `ConversationalAdapter`, `NarrativeToMAdapter`, `SituatedPromptAdapter`, `interactive_fiction_config`, `translation_config`, `simulation_config`, `conversational_config`, `narrative_tom_config` | Prompt rendering, situated intent block wrapping, extraction instructions/schema pruning, and pure domain `WorldPolicy` factories with tailored `VerificationPolicy` defaults |
| **Engine** | [`src/canonarc/engine/`](../src/canonarc/engine) | `World`, `WorldPlugins`, `Timeline`, `StepTransaction`, `WritePipeline` (`canonarc.engine.pipeline`), `EntityService`, `EpistemicService`, `EpisodeService`, `VoiceService`, `CheckpointService`, `TimelineSnapshot`, `SnapshotOverlay` | Immutable composition root, concurrency-safe timeline handles/services, `ephemeral_branch()` lookahead & zero-SQL `timeline.overlay()` rollouts, Tier 1–6 retrieval, two-phase write pipeline, snapshots, `plan_resume` |
| **Epistemics & POV** | [`src/canonarc/epistemics/`](../src/canonarc/epistemics) | `POVSpec`, `ResolvedPOV`, `EpistemicProjector`, `PrefixSupport`, `PrefixSupportTrace`, `resolve_pov`, `epistemic_diff`, `query_awareness`, `trace_prefixes`, `collect_omniscient_beliefs` | POV mention/graph/episode projection, belief resolution and `truth_status`, common knowledge, Order-2 witness/informer awareness, per-prefix support tracing, epistemic diffs |
| **Workflows (Layer 3)** | [`src/canonarc/workflows/`](../src/canonarc/workflows) | `StepRunner`, `StepTrace`, `ExtractionConfig`, `VocabularyConfig`, `SituatedDigest`, `SituatedIntent`, `LLMIntentSynthesizer`, `build_extraction_messages_for_timeline` & `normalize_delta_for_timeline` (`canonarc.workflows.extraction`), `LLMEpisodeConsolidator`, `LLMVoiceQualityScorer`, `LLMInflectionGenerator` | End-to-end LLM orchestration, situated intent synthesis, causal vocabulary registry, prompting/schema pruning, provenance traces, and usage/cost accounting |
| **Theory of Mind** | [`src/canonarc/tom/`](../src/canonarc/tom) | `ToMService`, `get_presence_segments`, `get_absence_intervals`, `get_segment_cohort`, `find_unobserved_episodes`, `link_recap_or_overhearing`, `ConstraintSpace`, `SubsetCountConstraint`, `infer_actor_goals`, `revise_edge_credence`, `CommitmentRecord`, `ContradictionDetector`, `detect_contradictions` | Physical presence/absence cohorts, recap/overhearing linking, constrained-assignment inference, POV-grounded abductive goal inversion, and commitment/facade contradiction detection |
| **Series Bible I/O** | [`src/canonarc/bible/`](../src/canonarc/bible) | `BibleService`, `BibleBuilder`, `bootstrap_bible`, `BibleSection`, `BibleDraft`, `BibleConflict`, `BibleBootstrapReport`, `export_bible`, `render_bible`, `sync_bible`, `sync_bible_if_changed`, `BibleExportResult`, `BibleSyncReport` | Sequential LLM Series Bible bootstrapping (disk cache, conflict logging, duplicate scan), CSV/JSON/Markdown export with optional provenance, and change-aware diff/upsert/merge/replace sync |
| **Verification** | [`src/canonarc/verify/`](../src/canonarc/verify) | `VerificationService`, `VerificationRule`, `VerificationScorecard`, `default_verification_rules`, `DeterministicPOVLeakRule`, `ObserverInferenceProbeRule`, `VoiceTargetAlignmentRule`, `LedgerFactConsistencyRule`, `CommitmentContinuityRule`, `run_verify_draft`, `run_verify_step`, `run_verify_timeline`, `find_duplicate_candidates` | Pre-commit draft and timeline verification across terminology, structure, register/voice, epistemic safety, and ledger consistency (9 default + 5 opt-in rules) |
| **CLI Inspector** | [`src/canonarc/cli/`](../src/canonarc/cli/__init__.py) | `canonarc tree / inspect / epistemic-diff / trace-gaps / diff / history / export / import / verify / duplicates / merge` | Terminal & `--json` inspection, epistemic diffing and trajectory tracing, verification, duplicate merging, and Series Bible I/O for `.sqlite` saves |

### 9.4 "Break It & Fix It" Diagnostic Labs & Interactive Notebooks

Pair these 4 diagnostic labs with the runnable Jupyter notebooks in [`examples/`](../examples/README.md):
- [`01_interactive_fiction_and_rpg.ipynb`](../examples/01_interactive_fiction_and_rpg.ipynb) — Branching routes, rollback, and save slots.
- [`02_literary_translation.ipynb`](../examples/02_literary_translation.ipynb) — Multi-party `Vi`/`ti` register and target-language Voice Bank.
- [`03_multi_agent_simulation.ipynb`](../examples/03_multi_agent_simulation.ipynb) — Tick-based salience decay and spatial observability.
- [`04_mystery_and_social_deduction.ipynb`](../examples/04_mystery_and_social_deduction.ipynb) — Deceived-POV vector isolation and epistemic diffs.

#### Lab 1: The Metagaming Detective
**Symptom:** In a murder mystery, `char_mordred` was in the courtyard (`loc_courtyard`) while `char_arthur` moved `item_excalibur` to `loc_armory` at Step 5. Yet querying `POVSpec.single("char_mordred")` at Step 6 still shows `item_excalibur` at `loc_armory`.
<details>
<summary>Solution & Explanation</summary>

By default, `WorldPolicy.epistemic_default` is `"open"`, so entities without an explicit `as_of_step` watermark or `believed_payload` fall back to current ground truth. Fix it by either:
1. Attaching `WorldPlugins(observability=CoLocationObservabilityPolicy())` so characters automatically receive `as_of_step` watermarks for co-located entities and keep stale watermarks when absent; or
2. Recording an explicit watermark (`timeline.epistemics.record_belief(..., target_type="entity", target_key="item_excalibur", as_of_step=1)`). Verify the gap with `canonarc epistemic-diff story.sqlite char_arthur char_mordred --step 6 --perspective omniscient`.

</details>

#### Lab 2: The Clobbered Present
**Symptom:** At Step 20, Arthur is `"furious"`. At Step 30, you ingest a Chapter 4 flashback (`"10 years earlier"`) showing young Arthur as `"naive"`. At Step 31, `ctx.entities` reports Arthur as `"naive"` instead of `"furious"`.
<details>
<summary>Solution & Explanation</summary>

The Step 30 `StepDelta` omitted `is_flashback=True`. Roll back to Step 29 (`timeline.rollback_to(29)`) and recommit Step 30 with `StepDelta(is_flashback=True, story_time="10 years earlier", episodes=[...])`. Existing entity/edge mutations are skipped while the flashback episode is indexed normally; confirm with `canonarc history story.sqlite char_arthur`.

</details>

#### Lab 3: The Split Wizard & Silent Register Flip
**Symptom:** Halfway through a 60-chapter translation, `char_merlyn` appears alongside `char_merlin`, and `char_arthur → char_merlin` silently flips from `Vi` to `ti` with no plot event explaining why.
<details>
<summary>Solution & Explanation</summary>

1. Run `canonarc verify novel.sqlite --from-step 0 --to-step 60` (`UnexplainedRegisterFlipRule` flags the flip; `NearDuplicateEntityRule` flags `char_merlyn`).
2. Preview and merge the duplicate atomically: `canonarc merge novel.sqlite char_merlyn char_merlin --dry-run` then without `--dry-run`.
3. Enable `WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=2, mode="canonicalize"))` and pass `known_entity_scope="characters_compact"` on future extraction calls.

</details>

#### Lab 4: The Interrupted 200-Chapter Translation
**Symptom:** Your 200-chapter localization job crashed at Chapter 142, and your editor also revised the source text of Chapter 118. You want to avoid re-translating Chapters 1–117 while ensuring Chapters 118–141 don't carry stale state from the old Chapter 118.
<details>
<summary>Solution & Explanation</summary>

Pass the updated `(step, sha256)` list to `timeline.checkpoints.plan_resume(step_hashes, apply_rollback=True)`. `plan_resume()` marks Steps `1..117` as `reusable_steps`, identifies Step `118` as `first_stale_step` and Steps `119..141` as `invalidated_steps`, atomically rolls back to Step `117`, and returns `pending_steps = [118..200]` ready to resume.

</details>
