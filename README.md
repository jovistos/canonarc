<p align="center">
  <img src="docs/assets/logo.png" alt="CanonArc — Branchable, spoiler-free narrative memory and world-state engine for LLMs" width="290" />
</p>

<p align="center">
  <strong>Branchable, spoiler-free narrative memory &amp; world-state engine for LLM games, interactive fiction, multi-agent simulations, and localization — zero-infra SQLite out of the box, with a pluggable storage layer.</strong>
</p>

<p align="center">
  <a href="https://github.com/jovistos/canonarc/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/jovistos/canonarc/ci.yml?style=flat-square&label=CI" alt="CI" /></a>
  <a href="https://pypi.org/project/canonarc/"><img src="https://img.shields.io/pypi/v/canonarc?style=flat-square&color=007EC6" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/typing-PEP%20561%20py.typed-3776AB?style=flat-square" alt="PEP 561 Typed" />
  <img src="https://img.shields.io/badge/storage-SQLite%20%7C%20Pluggable-0f766e?style=flat-square" alt="Zero-Infra SQLite" />
  <a href="https://github.com/jovistos/canonarc/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square" alt="Apache 2.0 License" /></a>
</p>

<p align="center">
  <a href="#60-second-quickstart"><strong>Quickstart</strong></a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/textbook/index.md"><strong>Textbook</strong></a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/handbook.md">Handbook</a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/architecture.md">Architecture</a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/examples/README.md">Examples</a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/benchmarks.md">Benchmarks</a> &bull;
  <a href="https://github.com/jovistos/fantom-canonarc/blob/main/canonarc/report/_output/canonarc_fantom_report.pdf">FANToM Paper (PDF)</a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/api-reference.md">API Reference</a>
</p>

---

## Why `canonarc`?

Most LLM memory frameworks (`mem0`, `Zep`, `LangMem`) are designed for continuous wall-clock chatbots. They break down in **RPGs, visual novels, multi-agent simulations, and sequential book/game localization**, where time advances in discrete causal steps (turns, scenes, ticks, or chapters):

- **Zero spoiler leaks & true character POV:** Strict `step < current_step` queries prevent future state from leaking into reruns, while character POV projection redacts unwitnessed secrets, pierces or enforces disguises, and isolates false beliefs.
- **Sub-millisecond branching, undo & speculation:** Fork alternate story routes (`0.09 ms`), rewind failed generations (`0.07 ms`), or run disposable best-of-$N$ rollouts (`with timeline.speculate():`) on a copy-on-write lineage tree.
- **Anti-drift character voice:** Retrieve speaker- and register-matched dialogue anchors guarded by a 2-stage ingestion gate so characters don't flatten into generic LLM prose over 1,000+ turns.
- **Zero infrastructure, zero SDK bloat:** Ships with an embedded single-file `SQLiteStore` (plus `InMemoryBackend` and a pluggable `StorageBackend` protocol) and **only 3 lightweight dependencies** (`pydantic`, `numpy`, `rapidfuzz` — no Docker, no LangChain, no mandatory cloud SDKs).

---

## Installation

```bash
pip install canonarc
```

Requires **Python 3.11+**. To install from source: `pip install git+https://github.com/jovistos/canonarc.git`.

> **Status (`v0.4.x` Beta):** Core engine, copy-on-write timelines, POV epistemics, verification rules, and `SQLiteStore` are battle-tested in production pipelines; minor API refinements may occur before `1.0`.

---

## 60-Second Quickstart

Run this completely offline — **no database server and no API key required**:

```python
from canonarc import (
    EntityRecord, EpisodeInput, POVSpec, RetrievalQuery, StepDelta, VoiceExemplar, World,
)
from canonarc.models import EdgeDelta, EntityDelta
from canonarc.presets import InteractiveFictionAdapter

with World("story_save.sqlite") as world:  # or ":memory:"
    main = world.timeline("main")

    # 1. Seed characters at Step 0 (with alias resolution: "the old wizard" -> Merlin)
    main.entities.register(EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    main.entities.register(
        EntityRecord(entity_id="char_merlin", canonical_name="Merlin"),
        aliases=["the old wizard"], step=0,
    )
    main.entities.register(EntityRecord(entity_id="char_mordred", canonical_name="Mordred"), step=0)

    # 2. Index a historical dialogue anchor for Arthur
    main.voice.index(step=15, exemplars=[VoiceExemplar(
        speaker_id="char_arthur", step=15, quality_score=9.2,
        text="Enough riddles, old man — answer me plainly or leave this hall!",
        metadata={"register": "informal", "tone": "furious"},
    )])

    # 3. Step 82: Commit a secret argument witnessed ONLY by Arthur and Merlin
    main.commit_step(step=82, delta=StepDelta(
        entities=[EntityDelta(
            entity_id="char_arthur", state={"mood": "furious"},
            caused_by_episode_id="ep_prophecy", reason="Merlin concealed the prophecy",
        )],
        edges=[EdgeDelta(
            source_id="char_arthur", target_id="char_merlin",
            state={"register": "informal", "tone": "furious"},
            caused_by_episode_id="ep_prophecy", reason="Concealed the dragon prophecy",
        )],
        episodes=[EpisodeInput(
            episode_id="ep_prophecy", predicate="argument", salience=8.5,
            summary="Arthur confronted Merlin over the concealed dragon prophecy.",
            participants={"char_arthur": "actor", "char_merlin": "target"},
            witnesses=["char_arthur", "char_merlin"],
        )],
    ))

    # 4. Step 85: Retrieve prompt context ("the old wizard" resolves to Merlin)
    scene = 'Arthur glared at the old wizard while Mordred watched. "Speak truth now!"'
    arthur_ctx = main.retrieve_context(85, RetrievalQuery(text=scene, pov=POVSpec.single("char_arthur")))
    mordred_ctx = main.retrieve_context(85, RetrievalQuery(text=scene, pov=POVSpec.single("char_mordred")))

    assert [e.episode_id for e in arthur_ctx.episodes] == ["ep_prophecy"]
    assert mordred_ctx.episodes == []  # Mordred wasn't at Step 82 -> zero spoiler leak!

    print(InteractiveFictionAdapter().render(arthur_ctx))
```

**Rendered prompt block (`arthur_ctx`):**

```markdown
### Active Scene Narrative Context (Step: 85)

#### Characters Present & State:
- **Arthur** (char_arthur): mood: furious [reason: Merlin concealed the prophecy]
- **Merlin** (char_merlin): mood: neutral
- **Mordred** (char_mordred): mood: neutral

#### Interpersonal Stances & Register:
- char_arthur → char_merlin: register=informal, tone=furious, trust=0.0 (because: Concealed the dragon prophecy)

#### Episodic Memory (Relevant Past Events):
- [Step 82 | argument] Arthur confronted Merlin over the concealed dragon prophecy.

#### Voice Bank (Historical Dialogue Anchors):
- char_arthur [informal, furious]: "Enough riddles, old man — answer me plainly or leave this hall!"
```

> **What happens if you render `mordred_ctx` instead?** Mordred still observes Arthur's visible `mood: furious` and `tone=furious` toward Merlin, **but `canonarc` automatically strips `[reason: Merlin concealed the prophecy]`, `(because: Concealed the dragon prophecy)`, and the `ep_prophecy` memory** so Mordred's LLM agent cannot metagame!

---

## Automated LLM Loop (`StepRunner`)

In a live game loop, agent simulation, or translation pipeline, `StepRunner` automates spoiler-free retrieval, structured `StepDelta` extraction, pre-commit draft verification, anti-drift voice harvesting, and atomic commits (with per-stage token usage and provenance traces):

```python
from canonarc import POVSpec, RetrievalQuery, World
from canonarc.extractors import OpenAICompatibleExtractor
from canonarc.presets import InteractiveFictionAdapter
from canonarc.workflows import StepRunner

world = World("story_save.sqlite")
timeline = world.timeline("main")
adapter = InteractiveFictionAdapter()

runner = StepRunner(
    timeline,
    adapter=adapter,
    # Zero-SDK HTTP extractors: .from_gemini() (GEMINI_API_KEY),
    # .from_deepseek() (DEEPSEEK_API_KEY), or local .from_lmstudio()
    extractor=OpenAICompatibleExtractor.from_gemini(),
)

player_prompt = 'Arthur turns to Merlin in the courtyard. "Have you nothing to say?"'
query = RetrievalQuery(text=player_prompt, pov=POVSpec.single("char_arthur"))

# 1. Retrieve spoiler-free POV context & generate your scene with any LLM
prompt_block = adapter.render(timeline.retrieve_context(85, query))
generated_scene = my_llm_generate(system_context=prompt_block, user_input=player_prompt)

# 2. Extract state changes, verify draft, harvest dialogue voice & commit Step 85
result = runner.run_step(85, generated_scene, query=query, verify_draft=True, harvest_voice=True)
trace = result.trace.model_dump(mode="json")
```

*(Need custom retry or best-of-$N$ repair logic before committing? Use `with timeline.step(85) as tx:` or `with timeline.speculate() as spec:` directly.)*

---

## Mental Model & Architecture

### The 4 Core Objects

At runtime, you only interact with four types:

1. **`World`** — Composition root owning your `StorageBackend` (`SQLiteStore` file, `":memory:"`, `InMemoryBackend`, or custom server backend), `WorldPolicy`, and `WorldPlugins`.
2. **`Timeline`** — Concurrency-safe handle (`world.timeline("main")`) exposing domain services (`entities`, `epistemics`, `episodes`, `voice`, `checkpoints`).
3. **`RetrievalQuery`** — Describes *what* is happening at `step` (text, mentions, optional `POVSpec`) to retrieve a projected `StepContext` strictly at `cutoff <= step - 1`.
4. **`StepDelta`** — Describes *what changed* at `step` (entity states, directed edges, plot episodes, epistemic updates), committed atomically in a single transaction.

### Execution Loop

```text
  Player Turn / Chapter Chunk / Simulation Tick
                       │
                       ▼
  ┌──────────────────────────────────────────────────────────┐
  │  1. Retrieve Tiers 1–6 strictly at (step < current)      │
  │  2. Project through POVSpec (redact secrets & disguises) │
  └──────────────────────────┬───────────────────────────────┘
                             │  rendered prompt block
                             ▼
                     Your LLM / Game Loop
                             │  generated prose / actions
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │  3. Optional 14-Rule Draft Verification (canonarc.verify)│
  │  4. Extract StepDelta + 2-Stage Anti-Drift Voice Gate    │
  │  5. Atomic commit to copy-on-write lineage store         │
  └──────────────────────────────────────────────────────────┘
```

### The 6-Tier World-State Model

`canonarc` unifies graph state, character voice, and episodic memory in one append-only copy-on-write lineage store:

| Tier | Layer | What It Tracks |
| :---: | :--- | :--- |
| **1** | **Base Entity Attributes** | Stable identity seeded at Step 0 (canonical names, titles, grammar/gender, glossary locks, archetypes). |
| **2** | **Asymmetric Dyadic Edges** | Directed relationships (`A → B ≠ B → A`): register, tone, trust, or public `facade` vs. true `stance`. |
| **3** | **Rolling State & Trajectories** | Point-in-time entity/edge deltas with causal links (`caused_by_episode_id`, `prior_state`, `revision_count`). |
| **4** | **Temporal Versioning & Coreference** | Strict `step < current_step` cutoffs, alias resolution (`"the old wizard"` → Merlin), and scene co-presence. |
| **5** | **Gated Voice Bank** | Historical dialogue exemplars matched by speaker + active dyadic register, protected by a 2-stage anti-drift gate. |
| **6** | **Episodic Ledger & Epistemics** | N-ary plot events and per-character beliefs (`direct`, `told`, `deceived`, `forgotten`, `suppressed`). |

---

## Core Capabilities

### 1. Anti-Metagaming, Deception & Higher-Order Theory of Mind

Project world state through a single character (`POVSpec.single`), nested belief chains (`POVSpec.nested("char_bob", "char_alice")` — *what Bob thinks Alice believes*), shared group knowledge, or public observer views ([Epistemics & POV Guide](https://github.com/jovistos/canonarc/blob/main/docs/epistemics-and-pov.md)):

```python
# Feed Mordred a cover story at Step 86
# (believed_embedding is indexed separately — 0% ground-truth vector leakage!)
main.epistemics.record_belief(
    step=86, observer_chain=["char_mordred"], target_type="episode", target_key="ep_prophecy",
    source="testimony", is_deceptive=True,
    believed_payload={"summary": "Arthur reprimanded Merlin over a missing supply ledger."},
)

# Mordred recalls the cover story instead of the dragon prophecy
mordred_deceived = main.retrieve_context(
    87, RetrievalQuery(text="Mordred asked about the dispute.", pov=POVSpec.single("char_mordred"))
)
assert mordred_deceived.episodes[0].summary == "Arthur reprimanded Merlin over a missing supply ledger."

# Inspect exact knowledge & deception gaps between two characters
gap_report = main.epistemics.diff("char_arthur", "char_mordred", at_step=87, perspective="subjective")
```

### 2. Zero-Copy Branching, Speculative Rollouts & Instant Rollback

Fork timelines without copying rows, run disposable speculative overlays for best-of-$N$ generation or tree search, diff divergent timelines, and rewind atomically ([Causal Time Travel Guide](https://github.com/jovistos/canonarc/blob/main/docs/time-travel.md)):

```python
# Disposable full Tier 1–6 speculation (auto-discards unless spec.promote() is called)
with main.speculate(label="candidate_draft_1") as spec:
    spec.commit_step(step=88, delta=candidate_delta)
    scorecard = run_verify_draft(spec, step=88, target_text=draft_text)
    if scorecard.passed:
        spec.promote()

# Persistent zero-copy timeline fork (< 0.1 ms)
alt_route = main.branch(at_step=50, name="reconciliation_route")
diff = world.diff_timelines("main", "reconciliation_route", at_step=85)

# Delete child branch and atomically rewind 'main' to Step 15
world.delete_timeline("reconciliation_route")
main.rollback_to(15)
```

### 3. Production Toolkits ("Batteries Included")

| Toolkit | What It Solves in Production |
| :--- | :--- |
| **Verification & Repair (`canonarc.verify`)** | 14 dimension-weighted rules (9 default + 5 opt-in) producing a `VerificationScorecard` for dual-POV spoiler/disguise leaks, glossary locks, voice/register flips, broken character commitments, omissions, and script drift ([Guide](https://github.com/jovistos/canonarc/blob/main/docs/auditing-and-entity-hygiene.md)). |
| **Series Bible Sync (`canonarc.bible`)** | Bootstrap a Step 0 bible sequentially from raw chapters with conflict logs, export to **Excel-ready CSV, JSON, or Markdown**, and two-way sync human edits idempotently via `sync_bible_if_changed()` ([Guide](https://github.com/jovistos/canonarc/blob/main/docs/series-bible.md)). |
| **Theory of Mind & Intent (`canonarc.tom`)** | Presence/absence cohort tracking, recap & overhearing linking, character commitment contradiction detection, and pre-generation **Situated Intent Synthesis** (`StepRunner.prepare_turn`) ([Guide](https://github.com/jovistos/canonarc/blob/main/docs/situated-intent.md)). |
| **Entity Hygiene & Consolidation** | Morphological inflection matching, `FuzzyEntityGuardConfig` against hallucinated near-duplicate entities, atomic `entities.merge()`, flashback-safe commits (`is_flashback=True`), and episode consolidation ([Guide](https://github.com/jovistos/canonarc/blob/main/docs/episodic-memory.md)). |
| **Pluggable Storage, Models & Hooks** | `SQLiteStore`, `InMemoryBackend`, or custom `StorageBackend`; zero-SDK `OfflineNgramEmbedder`, `OpenAICompatibleEmbedder`, `OllamaEmbedder`, `CachedDeltaExtractor`, and `EngineHooks` / `BaseEngineHooks` ([Guide](https://github.com/jovistos/canonarc/blob/main/docs/extending-canonarc.md)). |

### 4. 11-Command CLI Inspector

Inspect `.sqlite` save files, POV projections, epistemic gaps, duplicate entities, verification scorecards, and Series Bibles directly from your terminal (pass `--json` to any command for CI/automation):

```bash
$ canonarc tree story_save.sqlite
main [head=86]
└─ reconciliation_route (fork@50) [head=50]

$ canonarc diff story_save.sqlite main reconciliation_route --step 85
Diff main vs reconciliation_route @ step 85:
  Changed (2):
    - char_arthur: {... 'mood': 'furious', ...} vs {... 'state': {}}
    - char_arthur:stance->char_merlin: {'register': 'informal', 'tone': 'furious'} vs {'register': 'formal', 'tone': 'respectful'}
  Identical keys: 3

# Inspect POV state, trace knowledge gaps across turns, verify continuity, sync bibles & clean duplicates
canonarc inspect story_save.sqlite --timeline main --step 85 --pov char_arthur
canonarc epistemic-diff story_save.sqlite char_arthur char_mordred --step 85 --perspective subjective
canonarc trace-gaps story_save.sqlite char_arthur char_mordred --from-step 1 --to-step 87
canonarc verify story_save.sqlite --timeline main --fail-on error
canonarc export story_save.sqlite bible.csv --step 85 && canonarc import story_save.sqlite bible.csv
canonarc duplicates story_save.sqlite && canonarc merge story_save.sqlite char_merlin_dup char_merlin
```

---

## How `canonarc` Compares

| Capability | Chatbot Memory (`mem0`, `Zep`, `LangMem`) | Storyworld / GraphRAG (`Graphiti`, `ComoRAG`) | `canonarc` |
| :--- | :--- | :--- | :--- |
| **Time Model** | Continuous wall-clock timestamps | Wall-clock or linear chapter order | **Discrete causal steps (`step: int`)** + flashback-safe `story_time` |
| **Branching & Rollback** | Linear history | Full subgraph copies or linear only | **Zero-copy lineage tree** (`0.09 ms` branch, `0.07 ms` undo) + `speculate()` |
| **Character POV & Secrets** | Global memory queries | Global world graph | **Higher-order epistemic layer** (`single` / `nested` / `group` / `public`, deception & disguises) |
| **Dialogue Voice Control** | Outside scope | Unfiltered chunk retrieval | **Tier 5 Voice Bank** (2-stage anti-drift gate + dyadic register matching) |
| **State + Event Provenance** | Flat facts or key-value dicts | Graph triples or text chunks | **Tiers 1–4 State Graph** linked to **Tier 6 Episodes** via `caused_by_episode_id` |
| **Storage & Dependencies** | Cloud APIs / Vector DB + Graph DB | Neo4j / Kuzu / FalkorDB + Vector DB | **Zero-infra `SQLiteStore` default** + pluggable `StorageBackend` (3 lightweight deps) |

### When to Choose Something Else

`canonarc` is deliberately scoped to storyworlds, multi-agent simulations, and discrete-step pipelines ([Domains of Application](https://github.com/jovistos/canonarc/blob/main/docs/domains-of-application.md)). Consider another tool if you need:

- **Continuous wall-clock enterprise chatbots or CRM logs:** Systems built around real-world validity timestamps (`t_valid` / `t_invalid`) such as `Zep` or `Graphiti` are a better fit.
- **Million-document static corpus RAG or multi-hop analytical QA:** `canonarc` uses fast in-memory NumPy scoring over storyworld-scale histories and 1-hop graph expansion; dedicated vector/graph servers (e.g., Qdrant, Neo4j) suit massive static corpora.
- **Out-of-the-box multi-writer distributed clusters:** The built-in `SQLiteStore` targets local saves, game loops, translation jobs, and per-session sandboxes; horizontally scaled multi-writer servers require plugging a custom relational/remote `StorageBackend` into `World(backend)`.

---

## Performance & Benchmarks

### Engine Scaling (`1,500` Steps, `120` Active Characters)

| Operation | Result | Notes |
| :--- | :---: | :--- |
| **Zero-Copy `branch()`** | **`0.071 ms`** | $O(1)$ constant-time lineage fork regardless of history depth |
| **1-Step Undo `rollback_to()`** | **`0.144 ms`** | `5.74 ms` for 50% deep rollback (`-750` steps) |
| **`retrieve_context()` P50** | **`57.0 ms`** | **`43.1 ms`** after `timeline.episodes.consolidate()` |
| **SQLite Save File Size** | **`2.24 MB`** | **`520 KB`** (**-77.4%**) post-consolidation |
| **Deceived-POV Vector Isolation** | **`0%` leakage** | `100%` Recall@1 on `believed_payload['summary']`; adversarial secret queries blocked |

### Multi-Model LLM Extraction & Theory-of-Mind Evaluation

Evaluated across `canonarc`'s 3-tier synthetic story benchmark pyramid (disguises, flashbacks, room exits, false-belief cover stories, and 18-chunk long-horizon marathons):

| Tier / Setting | Model | Unguided Quality | Cost (4 × 3K-Token Stories) | Key Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **Frontier Cloud** | `gemini-4-hydrogen` | **`98.0%`** | Cached eval | Near-oracle unguided state & epistemic extraction (`0` POV leaks). |
| **Best Cloud Value** | `deepseek-flash` | **`88.8% ± 4.8%`** | **`$0.025` total** | `91.2%` epistemic fidelity & `89.4%` POV isolation for pennies per book. |
| **Zero-Cost Local** | `qwen3.8-27b` (LM Studio) | **`81.0% ± 3.1%`** | **`$0.00`** | `91.2%` spatial/state accuracy & top 12K-token marathon score offline. |

*Reproduce engine benchmarks locally with `PYTHONPATH=src:tests python scripts/benchmark_engine_performance.py`. For full extraction tables see [Benchmarks](https://github.com/jovistos/canonarc/blob/main/docs/benchmarks.md), and for our full Theory-of-Mind evaluation on the EMNLP **FANToM** benchmark see the [Technical Report (PDF)](https://github.com/jovistos/fantom-canonarc/blob/main/canonarc/report/_output/canonarc_fantom_report.pdf).*

---

## Learn & Explore

### Choose Your Path

| If you are... | Recommended Starting Path |
| :--- | :--- |
| **Building an RPG, visual novel, or IF game** | [Quickstart Guide](https://github.com/jovistos/canonarc/blob/main/docs/quickstart.md) &rarr; [Causal Time Travel](https://github.com/jovistos/canonarc/blob/main/docs/time-travel.md) &rarr; [Notebook 01: IF & RPG](https://github.com/jovistos/canonarc/blob/main/examples/01_interactive_fiction_and_rpg.ipynb) |
| **Building a book or game localization pipeline** | [Series Bible](https://github.com/jovistos/canonarc/blob/main/docs/series-bible.md) &rarr; [Voice Bank](https://github.com/jovistos/canonarc/blob/main/docs/voice-bank.md) &amp; [Verification](https://github.com/jovistos/canonarc/blob/main/docs/auditing-and-entity-hygiene.md) &rarr; [Notebook 02: Literary Translation](https://github.com/jovistos/canonarc/blob/main/examples/02_literary_translation.ipynb) |
| **Running multi-agent simulations or ToM research** | [Epistemics & POV](https://github.com/jovistos/canonarc/blob/main/docs/epistemics-and-pov.md) &rarr; [FANToM Technical Report (PDF)](https://github.com/jovistos/fantom-canonarc/blob/main/canonarc/report/_output/canonarc_fantom_report.pdf) &rarr; [Notebooks 03](https://github.com/jovistos/canonarc/blob/main/examples/03_multi_agent_simulation.ipynb) &amp; [04](https://github.com/jovistos/canonarc/blob/main/examples/04_mystery_and_social_deduction.ipynb) |
| **Learning stateful narrative AI from first principles** | [**Textbook: *Stateful Narrative Intelligence***](https://github.com/jovistos/canonarc/blob/main/docs/textbook/index.md) *(free 12-chapter textbook with 60 solved exercises)* &rarr; [The `canonarc` Handbook](https://github.com/jovistos/canonarc/blob/main/docs/handbook.md) |

### Interactive Example Notebooks

Run all four self-contained Jupyter notebooks in [`examples/`](https://github.com/jovistos/canonarc/blob/main/examples/README.md) via `pip install -e ".[notebooks]" && jupyter lab examples/`:

| Notebook | Domain | What You'll Build |
| :--- | :--- | :--- |
| [`01_interactive_fiction_and_rpg.ipynb`](https://github.com/jovistos/canonarc/blob/main/examples/01_interactive_fiction_and_rpg.ipynb) | Interactive Fiction & RPGs | Tiers 1–6, alias coreference, anti-drift voice gate, dramatic irony, branching, diffing & undo |
| [`02_literary_translation.ipynb`](https://github.com/jovistos/canonarc/blob/main/examples/02_literary_translation.ipynb) | Literary Translation | `StepRunner` translation loop, `Vi`→`ti` register shifts, flashback safety & automated QA scorecard |
| [`03_multi_agent_simulation.ipynb`](https://github.com/jovistos/canonarc/blob/main/examples/03_multi_agent_simulation.ipynb) | Multi-Agent Simulations | Custom `WorldPolicy`, asymmetric affinity graphs, partial observability (`POVSpec`), gossip & consolidation |
| [`04_mystery_and_social_deduction.ipynb`](https://github.com/jovistos/canonarc/blob/main/examples/04_mystery_and_social_deduction.ipynb) | Mystery & Social Deduction | Disguise masking/piercing, `facade` vs. `stance`, deceived-POV vector isolation, `speculate()` & spoiler gates |

### Complete Documentation Map

Browse the [**Documentation Hub**](https://github.com/jovistos/canonarc/blob/main/docs/index.md) for the core glossary and architecture overview, or jump to any guide:

| Category | Guides |
| :--- | :--- |
| **Foundations & Books** | [5-Minute Quickstart](https://github.com/jovistos/canonarc/blob/main/docs/quickstart.md) &bull; [12-Chapter Textbook](https://github.com/jovistos/canonarc/blob/main/docs/textbook/index.md) &bull; [Practitioner's Handbook](https://github.com/jovistos/canonarc/blob/main/docs/handbook.md) &bull; [Domains of Application](https://github.com/jovistos/canonarc/blob/main/docs/domains-of-application.md) |
| **Core Engine & Memory** | [Architecture & SQLite Lineage CTE](https://github.com/jovistos/canonarc/blob/main/docs/architecture.md) &bull; [Epistemics, POV & Theory of Mind](https://github.com/jovistos/canonarc/blob/main/docs/epistemics-and-pov.md) &bull; [Causal Time Travel & Speculation](https://github.com/jovistos/canonarc/blob/main/docs/time-travel.md) &bull; [Voice Bank & Anti-Drift](https://github.com/jovistos/canonarc/blob/main/docs/voice-bank.md) &bull; [Episodic Memory & Consolidation](https://github.com/jovistos/canonarc/blob/main/docs/episodic-memory.md) |
| **Production Workflows** | [Prompt Adapters & World Policies](https://github.com/jovistos/canonarc/blob/main/docs/presets.md) &bull; [Situated Intent Synthesis](https://github.com/jovistos/canonarc/blob/main/docs/situated-intent.md) &bull; [Series Bible Bootstrap & Sync](https://github.com/jovistos/canonarc/blob/main/docs/series-bible.md) &bull; [Verification, Repair & Entity Hygiene](https://github.com/jovistos/canonarc/blob/main/docs/auditing-and-entity-hygiene.md) &bull; [Extending `canonarc`](https://github.com/jovistos/canonarc/blob/main/docs/extending-canonarc.md) |
| **Reference & Evaluation** | [API & CLI Reference](https://github.com/jovistos/canonarc/blob/main/docs/api-reference.md) &bull; [Benchmarks](https://github.com/jovistos/canonarc/blob/main/docs/benchmarks.md) &bull; [FANToM Technical Report (PDF)](https://github.com/jovistos/fantom-canonarc/blob/main/canonarc/report/_output/canonarc_fantom_report.pdf) &bull; [Troubleshooting](https://github.com/jovistos/canonarc/blob/main/docs/troubleshooting.md) &bull; [Migration Guide](https://github.com/jovistos/canonarc/blob/main/docs/migration.md) &bull; [Changelog](https://github.com/jovistos/canonarc/blob/main/CHANGELOG.md) |

---

## Used In

- [**blebel-ai-book-translator**](https://github.com/jovistos/blebel-ai-book-translator) — Long-form AI book translation system powered by `canonarc` for cross-chapter narrative memory, glossary locking, dyadic register tracking, and continuity verification.

---

## Development & Contributing

Contributions, bug reports, custom `StorageBackend` adapters, and new domain presets are welcome! Open an [issue](https://github.com/jovistos/canonarc/issues) or submit a pull request:

```bash
git clone https://github.com/jovistos/canonarc.git
cd canonarc
pip install -e ".[dev]"

ruff check src tests
mypy src tests
pytest
```

## Citation

If you use `canonarc` in academic research, narrative intelligence experiments, or multi-agent Theory-of-Mind benchmarks, please cite:

```bibtex
@software{drenovcanin2026canonarc,
  author       = {Drenov{\v{c}}anin, Jovan},
  title        = {{CanonArc}: Branchable, Spoiler-Free Narrative Memory and Epistemic World-State Engine for {LLMs}},
  year         = {2026},
  version      = {0.4.0},
  url          = {https://github.com/jovistos/canonarc},
  license      = {Apache-2.0}
}
```

## License

Licensed under the [Apache License 2.0](https://github.com/jovistos/canonarc/blob/main/LICENSE).
