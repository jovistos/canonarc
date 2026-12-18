<p align="center">
  <img src="https://raw.githubusercontent.com/jovistos/canonarc/main/docs/assets/logo.jpg" alt="canonarc — Branchable, spoiler-free narrative memory and world-state engine for LLMs" width="100%" />
</p>

<p align="center">
  <strong>Branchable, spoiler-free narrative memory &amp; world-state engine for LLM games, interactive fiction, multi-agent simulations, and localization — zero-infra SQLite out of the box, with a pluggable storage layer.</strong>
</p>

<p align="center">
  <a href="https://github.com/jovistos/canonarc/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/jovistos/canonarc/ci.yml?style=flat-square&label=CI" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/typing-PEP%20561%20py.typed-3776AB?style=flat-square" alt="PEP 561 Typed" />
  <a href="https://github.com/jovistos/canonarc/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square" alt="Apache 2.0 License" /></a>
</p>

<p align="center">
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/handbook.md"><strong>Handbook</strong></a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/architecture.md">Architecture</a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/epistemics-and-pov.md">Epistemics &amp; POV</a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/examples/README.md">Examples</a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/benchmarks.md">Benchmarks</a> &bull;
  <a href="https://github.com/jovistos/fantom-canonarc/blob/main/canonarc/report/_output/canonarc_fantom_report.pdf">Technical Report (PDF)</a> &bull;
  <a href="https://github.com/jovistos/canonarc/blob/main/docs/api-reference.md">API Reference</a>
</p>

---

## Why `canonarc`?

Most LLM memory frameworks (`mem0`, `Zep`, `LangMem`) are built for continuous wall-clock chatbots. They break down in **interactive fiction, visual novels, multi-agent simulations, and sequential localization**, where time advances in discrete causal steps (turns, scenes, ticks, or chunks):

- **No spoiler leaks:** Strict `step < current_step` queries ensure reruns never leak future state, and character POV projection redacts secrets, disguises, and unwitnessed events.
- **Zero-copy branching & undo:** Fork alternate story routes or rewind failed generations in sub-millisecond time via a copy-on-write lineage tree.
- **Anti-drift character voice:** Retrieve speaker- and register-matched dialogue anchors protected by a 2-stage ingestion gate.
- **Zero infra by default, pluggable storage:** Ships with an embedded single-file `SQLiteStore` (stdlib `sqlite3`, plus `pydantic`, `numpy`, and `rapidfuzz`) behind a clean `StorageBackend` protocol (`World(backend)`).

---

## Installation

```bash
pip install canonarc
```

Requires Python 3.11+. To install from source: `pip install git+https://github.com/jovistos/canonarc.git`.

> **Stability:** `canonarc` is currently in `0.3.x` (Beta). Core engine, timeline, retrieval, and `SQLiteStore` APIs are well-tested; minor breaking refinements may occur before `1.0`.

---

## Quickstart

### 1. Deterministic World State, POV & Prompt Rendering (No LLM Required)

```python
from canonarc import (
    EntityRecord, EpisodeInput, POVSpec, RetrievalQuery, StepDelta, VoiceExemplar, World,
)
from canonarc.models import EdgeDelta, EntityDelta
from canonarc.presets import InteractiveFictionAdapter

world = World("story_save.sqlite")  # or ":memory:"
timeline = world.timeline("main")

# Step 0: Register entities and an alias ("the old wizard" -> char_merlin)
timeline.entities.register(
    EntityRecord(entity_id="char_arthur", canonical_name="Arthur", base_attributes={"title": "King"}),
    step=0,
)
timeline.entities.register(
    EntityRecord(entity_id="char_merlin", canonical_name="Merlin", base_attributes={"title": "Court Wizard"}),
    aliases=["the old wizard"],
    step=0,
)
timeline.entities.register(
    EntityRecord(entity_id="char_mordred", canonical_name="Mordred", base_attributes={"title": "Knight"}),
    step=0,
)

# Step 10 & 15: Seed initial relationship and dialogue voice anchors
timeline.commit_step(
    step=10,
    delta=StepDelta(edges=[
        EdgeDelta(source_id="char_arthur", target_id="char_merlin", state={"register": "formal", "tone": "respectful"})
    ]),
)
timeline.voice.index(
    step=15,
    exemplars=[
        VoiceExemplar(
            speaker_id="char_arthur", step=15,
            text="Enough riddles, old man — answer me plainly or leave this hall!",
            metadata={"register": "informal", "tone": "furious"}, quality_score=9.2,
        ),
    ],
)

# Step 82: Commit a secret argument witnessed only by Arthur and Merlin
timeline.commit_step(
    step=82,
    delta=StepDelta(
        entities=[EntityDelta(
            entity_id="char_arthur", state={"mood": "furious"},
            caused_by_episode_id="ep_prophecy", reason="Discovered Merlin concealed the prophecy",
        )],
        edges=[EdgeDelta(
            source_id="char_arthur", target_id="char_merlin",
            state={"register": "informal", "tone": "furious"},
            caused_by_episode_id="ep_prophecy", reason="Concealed the dragon prophecy",
        )],
        episodes=[EpisodeInput(
            episode_id="ep_prophecy", predicate="argument",
            summary="Arthur confronted Merlin over the concealed dragon prophecy.",
            participants={"char_arthur": "actor", "char_merlin": "target"},
            witnesses=["char_arthur", "char_merlin"], salience=8.5,
        )],
    ),
)

# Step 85: Retrieve full context ("the old wizard" resolves to char_merlin)
ctx = timeline.retrieve_context(
    85,
    RetrievalQuery(
        text='Arthur glared at the old wizard while Mordred watched. "Speak truth now!"',
        mentions=("Arthur", "the old wizard", "Mordred"),
    ),
)
print(InteractiveFictionAdapter().render(ctx))
```

<details>
<summary>Rendered prompt block from <code>InteractiveFictionAdapter().render(ctx)</code></summary>

```markdown
### Active Scene Narrative Context (Step: 85)

#### Characters Present & State:
- **Arthur** (char_arthur): mood: furious [reason: Discovered Merlin concealed the prophecy]
- **Merlin** (char_merlin): mood: neutral
- **Mordred** (char_mordred): mood: neutral

#### Interpersonal Stances & Register:
- char_arthur → char_merlin: register=informal, tone=furious, trust=0.0 (because: Concealed the dragon prophecy)

#### Episodic Memory (Relevant Past Events):
- [Step 82 | argument | witnessed by: char_arthur, char_merlin] Arthur confronted Merlin over the concealed dragon prophecy.

#### Voice Bank (Historical Dialogue Anchors):
- char_arthur [informal, furious]: "Enough riddles, old man — answer me plainly or leave this hall!"
```

</details>

### 2. Automated LLM Loop (`StepRunner`)

For live LLM game loops or translation pipelines, `StepRunner` handles spoiler-free retrieval, structured delta extraction, anti-drift voice harvesting, and atomic commits (with per-stage token usage and provenance traces). Use `with timeline.step(...) as tx:` directly when you need custom pre-commit draft audits or retry loops.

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
    extractor=OpenAICompatibleExtractor.from_gemini(),  # or .from_lmstudio(), .from_deepseek()
)

query = RetrievalQuery(text=scene_text, pov=POVSpec.single("char_arthur"))
ctx = timeline.retrieve_context(85, query)
generated_scene = call_llm(adapter.render(ctx))

result = runner.run_step(85, generated_scene, query=query, harvest_voice=True)
trace = result.trace.model_dump(mode="json")
```

---

## Architecture at a Glance

### The 6-Tier World-State Model

`canonarc` unifies narrative state, dialogue voice, and episodic memory in an append-only copy-on-write lineage store (`SQLiteStore` by default, or any custom `StorageBackend`):

| Tier | Layer | What It Tracks |
| :---: | :--- | :--- |
| **1** | **Base Entity Attributes** | Immutable metadata seeded at step 0 (title, gender, declension, archetypes, exonyms). |
| **2** | **Asymmetric Dyadic Edges** | Directed relationships (`A → B ≠ B → A`): register, tone, trust, or hidden `facade` vs. `stance`. |
| **3** | **Rolling State & Trajectories** | Point-in-time entity/edge deltas with windowed history (`prior_state`, `prior_step`, `revision_count`). |
| **4** | **Temporal Versioning & Coreference** | Strict `step < current_step` resolution, 1-hop alias linking, and co-present vs. background separation. |
| **5** | **Gated Voice Bank** | Historical dialogue anchors filtered by speaker and active register/tone, guarded by a 2-stage anti-drift gate. |
| **6** | **Episodic Ledger & Epistemics** | N-ary plot events linked via `caused_by_episode_id` and per-character beliefs (`direct`, `told`, `deceived`, `forgotten`, `suppressed`). |

### Execution Loop

```text
  Scene Text / Tick
         │
         ▼
  ┌──────────────────────────────────────────────────────────┐
  │  Retrieve Tiers 1–6 strictly at (step < current)         │
  │  Project through POV lens (redact secrets & disguises)   │
  └──────────────────────────┬───────────────────────────────┘
                             │  formatted prompt block
                             ▼
                     Your LLM / Game Loop
                             │  generated scene / delta
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │  Extract StepDelta + 2-Stage Anti-Drift Voice Gate       │
  │  Atomic commit to copy-on-write lineage store            │
  └──────────────────────────────────────────────────────────┘
```

---

## Core Capabilities

### Anti-Metagaming, Higher-Order POV & Deception

Project world state through any character—or a nested belief chain (`POVSpec.nested("char_bob", "char_alice")`)—so agents never act on secrets they didn't witness ([Epistemics & POV Guide](https://github.com/jovistos/canonarc/blob/main/docs/epistemics-and-pov.md)):

```python
# Mordred was absent at Step 82 -> secret episode & causal reason are redacted
mordred_pov = timeline.retrieve_context(
    85,
    RetrievalQuery(text="Mordred observed Arthur.", mentions=("Arthur", "Merlin", "Mordred"), pov=POVSpec.single("char_mordred")),
)
assert mordred_pov.episodes == []

# Feed Mordred a cover story (believed_embedding is computed on write — zero ground-truth vector leak)
timeline.epistemics.record_belief(
    step=86, observer_chain=["char_mordred"], target_type="episode", target_key="ep_prophecy",
    source="testimony", is_deceptive=True,
    believed_payload={"summary": "Arthur reprimanded Merlin over a missing supply ledger."},
)

# Mordred recalls the cover story; compare knowledge gaps without metagaming
mordred_deceived = timeline.retrieve_context(
    87, RetrievalQuery(text="Mordred asked about the dispute.", mentions=("Mordred", "Arthur"), pov=POVSpec.single("char_mordred"))
)
diff_report = timeline.epistemics.diff("char_arthur", "char_mordred", at_step=87, perspective="subjective")
```

### Zero-Copy Branching & Fast Rollback

Fork timelines without copying rows, diff divergent states, and rewind atomically ([Causal Time Travel Guide](https://github.com/jovistos/canonarc/blob/main/docs/time-travel.md)):

```python
branch = timeline.branch(at_step=50, name="reconciliation_route")

# Inherits state up to Step 50, ignoring Step 82 on 'main'
branch_ctx = branch.retrieve_context(85, RetrievalQuery(mentions=("Arthur", "Merlin")))
diff = world.diff_timelines("main", "reconciliation_route", at_step=85)

# Delete child branch (or pass force=True) and atomically rewind 'main' to Step 10
world.delete_timeline("reconciliation_route")
timeline.rollback_to(10)
```

### CLI Timeline Inspector

Inspect saves, POV states, diffs, and glossaries directly from `.sqlite` files (pass `--json` to any subcommand for machine-readable output):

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

canonarc inspect story_save.sqlite --timeline main --step 85 --pov char_arthur
canonarc epistemic-diff story_save.sqlite char_arthur char_mordred --step 85 --perspective subjective
canonarc export story_save.sqlite bible.md --step 85 --include-state
canonarc verify story_save.sqlite --timeline main --fail-on error
```

### Domain & Pipeline Tooling

Beyond core state and retrieval, `canonarc` ships modular tooling for production pipelines:

- **Series Bible Bootstrapping & Sync (`canonarc.bible`)** — Sequentially bootstrap a Step 0 bible from chapters with conflict logging and disk caching, export to JSON / Excel CSV / Markdown, and idempotently sync human edits via `sync_if_changed()` ([Handbook](https://github.com/jovistos/canonarc/blob/main/docs/handbook.md)).
- **Dimension-Weighted Verification (`canonarc.verify`)** — Pre-commit draft checks and post-commit timeline verification for glossary leaks, register/voice alignment, script drift, placeholders, omissions, dual-POV disguise/secret spoilers, and fact/commitment ledger continuity, plus `WorldPolicy.verification` and `WorldPolicy.text` (`ignore_patterns`) ([Presets & Policies](https://github.com/jovistos/canonarc/blob/main/docs/presets.md)).
- **Pluggable Storage, Embedders, Extractors & Consolidation** — Backend-agnostic `StorageBackend` protocol (`SQLiteStore` included; custom relational/remote backends supported via `World(backend)`), zero-SDK `OfflineNgramEmbedder`, `OpenAICompatibleEmbedder`, `OllamaEmbedder`, `OpenAICompatibleExtractor` (`.from_gemini()`, `.from_deepseek()`, `.from_lmstudio()`), `CachedDeltaExtractor`, flashback-safe commits (`is_flashback=True`), and heuristic or LLM-backed episode consolidation ([Extending `canonarc`](https://github.com/jovistos/canonarc/blob/main/docs/extending-canonarc.md), [API Reference](https://github.com/jovistos/canonarc/blob/main/docs/api-reference.md)).
- **Concurrency-Safe Handles & Lifecycle Hooks** — Immutable `world.timeline(...)` handles safe across async tasks (no global active timeline), `with World(...) as world:`, and `BaseEngineHooks` for commits, rollbacks, branches, gate rejections, merges, and consolidations.

---

## How `canonarc` Compares

| Capability | Chatbot Memory (`mem0`, `Zep`, `LangMem`) | Storyworld / GraphRAG (`Graphiti`, `ComoRAG`) | `canonarc` |
| :--- | :--- | :--- | :--- |
| **Time Model** | Continuous wall-clock timestamps | Wall-clock or linear chapter order | **Discrete causal steps (`step: int`)** + flashback-safe `story_time` |
| **Branching & Rollback** | Linear history | Full subgraph copies or linear only | **Zero-copy lineage tree** (`0.09 ms` branch, `0.07 ms` undo on `SQLiteStore`) |
| **Character POV & Secrets** | Global memory queries | Global world graph | **Higher-order epistemic layer** (`chain` / `group` / `public`, deception & disguise masking) |
| **Dialogue Voice Control** | Outside scope | Unfiltered chunk retrieval | **Tier 5 Voice Bank** (2-stage anti-drift gate + dyadic register filtering) |
| **State + Event Provenance** | Flat facts or key-value dicts | Graph triples or text chunks | **Tiers 1–4 State Graph** linked to **Tier 6 Episodes** via `caused_by_episode_id` |
| **Storage & Dependencies** | Cloud APIs / Vector DB + Graph DB | Neo4j / Kuzu / FalkorDB + Vector DB | **Zero-infra `SQLiteStore` default** + pluggable `StorageBackend` (`pydantic`, `numpy`, `rapidfuzz`) |

### When to Choose Something Else

`canonarc` is intentionally scoped to storyworlds, simulations, and discrete-step pipelines (see [Domains of Application](https://github.com/jovistos/canonarc/blob/main/docs/domains-of-application.md)). Consider another tool if you need:

- **Continuous wall-clock enterprise chatbots or CRM logs:** Systems built around real-world validity timestamps (`t_valid` / `t_invalid`) like `Zep` or `Graphiti` are a better fit.
- **Million-document static corpus RAG or multi-hop analytical QA:** `canonarc` uses in-memory NumPy scoring over storyworld-scale histories and 1-hop graph expansion; dedicated vector or graph databases (e.g., Neo4j) suit massive static corpora.
- **Out-of-the-box multi-writer distributed storage:** The built-in `SQLiteStore` targets local saves, game loops, pipelines, and per-session sandboxes; horizontally scaled multi-writer deployments require plugging a server `StorageBackend` (`World(custom_backend)`, with additional backends planned).

---

## Performance & Benchmarks

Engine scaling micro-benchmarks at **1,500 steps and 120 active characters**:

| Operation | Result | Notes |
| :--- | :---: | :--- |
| **Zero-Copy `branch()`** | **`0.087 ms`** | Constant-time lineage fork |
| **1-Step Undo `rollback_to()`** | **`0.067 ms`** | `4.48 ms` for 50% deep rollback (-750 steps) |
| **`retrieve_context()` P50** | **`26.9 ms`** | **`21.3 ms`** after `timeline.episodes.consolidate()` |
| **SQLite Save File Size** | **`2.03 MB`** | **`436 KB`** (-78.5%) post-consolidation |
| **Deceived-POV Vector Isolation** | **`0%` leakage** | `100%` Recall@1 on `believed_payload['summary']`; adversarial secret queries blocked |

*Reproduce locally with `PYTHONPATH=src:tests python scripts/benchmark_engine_performance.py`. See [Benchmarks](https://github.com/jovistos/canonarc/blob/main/docs/benchmarks.md) for full scaling tables and multi-model LLM extraction evaluations, and the [Technical Report (PDF)](https://github.com/jovistos/fantom-canonarc/blob/main/canonarc/report/_output/canonarc_fantom_report.pdf) for the full `canonarc` + FANToM Theory-of-Mind evaluation paper.*

---

## Interactive Example Notebooks

Self-contained Jupyter notebooks in [`examples/`](https://github.com/jovistos/canonarc/blob/main/examples/README.md):

| Notebook | Domain | Demonstrates |
| :--- | :--- | :--- |
| [`01_interactive_fiction_and_rpg.ipynb`](https://github.com/jovistos/canonarc/blob/main/examples/01_interactive_fiction_and_rpg.ipynb) | Interactive Fiction & RPGs | Tiers 1–6, alias coreference, anti-drift `IngestionGate`, dramatic irony, branching, diffing, rollback |
| [`02_literary_translation.ipynb`](https://github.com/jovistos/canonarc/blob/main/examples/02_literary_translation.ipynb) | Literary Translation | A/B comparison, `StepRunner` pipeline, `Vi`→`ti` register propagation, voice harvesting, flashback safety, QA audit |
| [`03_multi_agent_simulation.ipynb`](https://github.com/jovistos/canonarc/blob/main/examples/03_multi_agent_simulation.ipynb) | Multi-Agent Simulations | Custom `WorldPolicy`, directed affinity edges, partial observability (`POVSpec`), gossip, episode consolidation |
| [`04_mystery_and_social_deduction.ipynb`](https://github.com/jovistos/canonarc/blob/main/examples/04_mystery_and_social_deduction.ipynb) | Mystery & Social Deduction | Disguise masking & piercing, `facade` vs. `stance` edges, `private_state` redaction, deceived-POV vector isolation, `POVSpec.public()`, `timeline.speculate()`, `trace_gaps()`, and `VerificationScorecard` |

```bash
pip install -e ".[notebooks]"
jupyter lab examples/
```

---

## Used In

- [**blebel-ai-book-translator**](https://github.com/jovistos/blebel-ai-book-translator) — AI book translation app using `canonarc` for narrative memory, glossary locking, and cross-chapter continuity.

---

## Documentation

See the full [**Documentation Hub**](https://github.com/jovistos/canonarc/blob/main/docs/index.md) for role-based reading paths and glossary, or jump directly to a guide:

- [**Quickstart (5 Minutes)**](https://github.com/jovistos/canonarc/blob/main/docs/quickstart.md) — Zero-infrastructure offline runnable example covering all 6 tiers.
- [**Textbook: *Stateful Narrative Intelligence***](https://github.com/jovistos/canonarc/blob/main/docs/textbook/index.md) — 12-chapter conceptual textbook with 60 solved exercises.
- [**The `canonarc` Handbook**](https://github.com/jovistos/canonarc/blob/main/docs/handbook.md) — End-to-end practitioner's manual covering ontology, recursive CTE lineage, anti-drift gates, POV projection, situated intent, and live LLM extraction.
- [**Architecture Guide**](https://github.com/jovistos/canonarc/blob/main/docs/architecture.md) — Deep dive into the 6-tier state superset, `StorageBackend` boundary, default SQLite schema, and windowed recursive CTE.
- [**Epistemics & POV Projection**](https://github.com/jovistos/canonarc/blob/main/docs/epistemics-and-pov.md) — Anti-metagaming, higher-order `pov_chain`, Order-2 witness/informer awareness, `trace_prefixes()`, stale watermarks, deception isolation, disguise piercing, `POVSpec.public()` / `POVSpec.reader()` audience views, `trace_gaps()` trajectory reports, and `canonarc.tom` presence cohorts, recap linking, `ConstraintSpace`, goal inversion, and commitment/facade contradiction detection.
- [**Causal Time Travel**](https://github.com/jovistos/canonarc/blob/main/docs/time-travel.md) — Lineage trees, copy-on-write branching, `ephemeral_branch()` lookahead, `timeline.speculate()` full Tier 1–6 speculative overlays (nested, promote/persist/discard), `SnapshotOverlay` in-memory rollouts, atomic rollback, flashbacks, and save-slot exports.
- [**Voice Bank & Anti-Drift**](https://github.com/jovistos/canonarc/blob/main/docs/voice-bank.md) — 2-stage ingestion gate (distinctiveness + similarity deduplication + quality scorer), direct utterance harvesting, dyadic register resolution, and embedder migration.
- [**Episodic Memory & Consolidation**](https://github.com/jovistos/canonarc/blob/main/docs/episodic-memory.md) — N-ary events, FTS5 pre-filtering, 4-signal hybrid ranker math, safe automated consolidation, and zero-LLM phase digests.
- [**Prompt Adapters & Policies**](https://github.com/jovistos/canonarc/blob/main/docs/presets.md) — `PromptAdapter` renderers, domain `WorldPolicy` factories with tailored `VerificationPolicy` defaults, and the causal vocabulary registry.
- [**Situated Intent Synthesis**](https://github.com/jovistos/canonarc/blob/main/docs/situated-intent.md) — Optional pre-generation Mind layer (`StepRunner.prepare_turn`, `LLMIntentSynthesizer`, `SituatedPromptAdapter`) and dyadic voice overrides.
- [**Series Bible**](https://github.com/jovistos/canonarc/blob/main/docs/series-bible.md) — Sequential LLM bootstrapping, CSV/JSON/Markdown export, and idempotent `sync_if_changed()`.
- [**Verification & Entity Hygiene**](https://github.com/jovistos/canonarc/blob/main/docs/auditing-and-entity-hygiene.md) — Unified `canonarc.verify` with `VerificationScorecard` dimension scoring, 14 rules (9 default + 5 opt-in, including dual-POV spoiler gates, voice alignment, ledger continuity, and an optional isolated observer probe), pre-commit repair loops, speculative best-of-`N`, fuzzy guard, and atomic entity merging.
- [**Extending `canonarc`**](https://github.com/jovistos/canonarc/blob/main/docs/extending-canonarc.md) — `WorldPlugins`, `TextProcessor` masking vs. stripping, `prev_text` halo, and custom plugin recipes.
- [**Troubleshooting & Pitfalls**](https://github.com/jovistos/canonarc/blob/main/docs/troubleshooting.md) — Exception reference, symptom → cause → fix tables, and extraction failure mitigations.
- [**Domains of Application**](https://github.com/jovistos/canonarc/blob/main/docs/domains-of-application.md) — Use cases, capability matrix, and scope boundaries.
- [**Benchmarks**](https://github.com/jovistos/canonarc/blob/main/docs/benchmarks.md) — Multi-model extraction accuracy, epistemic leak metrics, and engine scaling benchmarks.
- [**Technical Report (PDF)**](https://github.com/jovistos/fantom-canonarc/blob/main/canonarc/report/_output/canonarc_fantom_report.pdf) — Paper and technical report evaluating `canonarc` on the FANToM Theory-of-Mind benchmark.
- [**API Reference**](https://github.com/jovistos/canonarc/blob/main/docs/api-reference.md) — Complete Layer 0–3 signatures, storage protocols, extension hooks, and CLI reference.
- [**Migration Guide**](https://github.com/jovistos/canonarc/blob/main/docs/migration.md) — Upgrading from the pre-refactor `CanonArcEngine` API.
- [**Example Notebooks**](https://github.com/jovistos/canonarc/blob/main/examples/README.md) — 4 self-contained Jupyter notebooks covering IF/RPG, Literary Translation, Multi-Agent Simulation, and Mystery/Social Deduction.

---

## Development & Contributing

Contributions, bug reports, and new domain adapters are welcome—open an [issue](https://github.com/jovistos/canonarc/issues) or pull request.

```bash
git clone https://github.com/jovistos/canonarc.git
cd canonarc
pip install -e ".[dev]"

ruff check src tests
mypy src
pytest
```

## License

[Apache License 2.0](https://github.com/jovistos/canonarc/blob/main/LICENSE).
