<p align="center">
  <img src="https://raw.githubusercontent.com/jovistos/canonarc/main/docs/assets/banner.jpg" alt="canonarc — Branchable, spoiler-free narrative memory and world-state engine for LLMs" width="100%" />
</p>

<h1 align="center"><code>canonarc</code></h1>

<p align="center">
  <strong>Branchable, spoiler-free narrative memory &amp; world-state engine for LLM games, interactive fiction, localization, and multi-agent simulations — in a single SQLite file.</strong>
</p>

<p align="center">
  <a href="https://github.com/jovistos/canonarc/actions/workflows/ci.yml"><img src="https://github.com/jovistos/canonarc/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/typing-PEP%20561%20py.typed-3776AB?style=flat-square" alt="PEP 561 Typed" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="MIT License" /></a>
</p>

<p align="center">
  <a href="docs/handbook.md"><strong>Handbook</strong></a> &bull;
  <a href="docs/architecture.md">Architecture</a> &bull;
  <a href="docs/epistemics-and-pov.md">Epistemics &amp; POV</a> &bull;
  <a href="examples/README.md">Examples</a> &bull;
  <a href="docs/benchmarks.md">Benchmarks</a> &bull;
  <a href="docs/api-reference.md">API Reference</a>
</p>

---

## Why `canonarc`?

Most LLM memory frameworks (`mem0`, `Zep`, `LangMem`) are built for **conversational chatbots** running in continuous wall-clock time. They break down in **Interactive Fiction, Visual Novels (Ren'Py / Ink), Multi-Agent Simulations, Creative Writing Co-Pilots, and Sequential Localization Pipelines**, where time advances in discrete **causal steps** (turns, scenes, ticks, or chunks) and world state must be **rewindable, branchable, character-scoped, and spoiler-free**.

### The 6-Tier World-State Model

`canonarc` unifies narrative state, dialogue voice, and episodic memory inside a single append-only SQLite database (or `:memory:`):

| Tier | Layer | What It Tracks |
| :---: | :--- | :--- |
| **Tier 1** | **Base Entity Attributes** | Immutable character/item metadata seeded at step 0 (gender, declension, archetypes, exonyms). |
| **Tier 2** | **Asymmetric Dyadic Edges** | Directed relationships (`A → B ≠ B → A`) such as register, tone, trust, or hidden `facade` vs. `stance`. |
| **Tier 3** | **Rolling State & Trajectories** | Point-in-time entity/edge state deltas with windowed history (`prior_state`, `prior_step`, `revision_count`). |
| **Tier 4** | **Temporal Versioning & 1-Hop Coreference** | Strict `step < current_step` resolution, alias linking (`"the old wizard"` → `char_merlin`), and co-present vs. background separation. |
| **Tier 5** | **Gated Voice Bank** | Empirical historical dialogue anchors filtered by speaker and active register/tone, protected by a 2-stage anti-drift gate. |
| **Tier 6** | **Episodic Ledger & Epistemics** | N-ary plot events with causal provenance (`caused_by_episode_id`) and per-character knowledge (`direct`, `told`, `deceived`, `forgotten`, `suppressed`). |

### How It Fits in Your Loop

```text
  Scene Text / Tick
         │
         ▼
  ┌──────────────────────────────────────────────────────────┐
  │  Timeline.step(step, RetrievalQuery(text, pov=...))      │
  │   1. Retrieve Tiers 1–6 strictly at (step < current)     │
  │   2. Project through POV lens (redact secrets/disguises) │
  └──────────────────────────┬───────────────────────────────┘
                             │  formatted prompt block
                             ▼
                     Your LLM / Game Loop
                             │  generated scene / delta
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │  Extract StepDelta + 2-Stage Anti-Drift Voice Gate       │
  │  Atomic commit to single-file SQLite lineage tree        │
  └──────────────────────────────────────────────────────────┘
```

---

## How `canonarc` Compares

| Capability | Chatbot Memory (`mem0`, `Zep`, `LangMem`) | Storyworld / GraphRAG (`Graphiti`, `ComoRAG`) | `canonarc` |
| :--- | :--- | :--- | :--- |
| **Time Model** | Continuous wall-clock timestamps | Wall-clock or linear chapter order | **Discrete causal steps (`step: int`)** + flashback-safe `story_time` |
| **Branching & Rollback** | Linear history only | None or heavy subgraph copies | **Zero-copy SQLite lineage tree** (`0.09 ms` branch, `0.07 ms` undo) |
| **Character POV & Secrets** | Omniscient queries | Omniscient world graph | **Unified higher-order epistemic layer** (`chain` / `group` common knowledge / `public`, watermarks, deception & disguise masking) |
| **Dialogue Voice Control** | None | Unfiltered prose retrieval (prone to drift) | **Tier 5 Voice Bank** (2-stage anti-drift gate + dyadic register filtering) |
| **State + Event Provenance** | Flat facts or key-value dicts | Nodes/edges or text chunks | **Tiers 1–4 State Graph** linked to **Tier 6 Episodes** via `caused_by_episode_id` |
| **Storage & Dependencies** | Cloud APIs / Vector DB + Graph DB | Neo4j / Kuzu / FalkorDB + Vector DB | **Single `.sqlite` file** (`pydantic`, `numpy`, `rapidfuzz` only) |

### When to Choose Something Else
`canonarc` is intentionally scoped to storyworlds, simulations, and discrete-step pipelines (see [Domains of Application](docs/domains-of-application.md)). Consider another tool if you need:
- **Continuous wall-clock enterprise chatbots or CRM logs**: Systems built around real-world validity timestamps (`t_valid` / `t_invalid`) like `Zep` or `Graphiti` are a better fit.
- **Million-document static corpus RAG or multi-hop analytical QA**: `canonarc` uses in-memory NumPy scoring over storyworld-scale histories and 1-hop graph expansion; dedicated vector stores or full graph databases (e.g., Neo4j) suit massive static corpora.
- **High-concurrency multi-writer distributed backends**: Single-file SQLite excels for local saves, game loops, and per-session sandboxes, not horizontally sharded multi-tenant writes.

---

## Quickstart

### Installation

```bash
pip install canonarc
```

*(Requires Python 3.11+. Core dependencies: `pydantic>=2.0`, `numpy>=1.26`, `rapidfuzz>=3.0`, and stdlib `sqlite3`. To install from source: `pip install git+https://github.com/jovistos/canonarc.git`.)*

### 1. The Transactional LLM Loop (`Timeline.step` + `StepRunner`)

For interactive game loops, visual novels, and automated LLM pipelines, `Timeline.step()` + `StepRunner` handle spoiler-free retrieval, LLM extraction, anti-drift voice gating, and atomic commits in one block:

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

# 1. Point-in-time context (clean on reruns, zero forward spoiler leakage)
ctx = timeline.retrieve_context(85, query)
prompt = adapter.render(ctx)

# 2. Generate the next scene or dialogue with your LLM
generated_scene = call_llm(prompt)

# 3. Extract + normalize + harvest voice + commit atomically, with usage attribution
result = runner.run_step(85, generated_scene, query=query, harvest_voice=True)

# 4. Inspect the standardized per-step provenance trace (resolved mentions, staged delta,
#    voice harvest counts, committed IDs, audits, and stage usage)
trace_dict = result.trace.model_dump(mode="json")
```

### 2. Explicit World-State Walkthrough (No LLM Required)

You can also drive `canonarc` deterministically from a game engine or script:

```python
from canonarc import (
    EntityRecord, EpisodeInput, RetrievalQuery, StepDelta, VoiceExemplar, World,
)
from canonarc.models import EdgeDelta, EntityDelta
from canonarc.presets import InteractiveFictionAdapter

world = World("story_save.sqlite")  # or ":memory:"
timeline = world.timeline("main")

# Seed entities & 1-hop alias (Step 0)
timeline.entities.register(
    EntityRecord(entity_id="char_arthur", canonical_name="Arthur", base_attributes={"title": "King", "gender": "M"}),
    step=0,
)
timeline.entities.register(
    EntityRecord(entity_id="char_merlin", canonical_name="Merlin", base_attributes={"title": "Court Wizard", "gender": "M"}),
    aliases=["the old wizard"],
    step=0,
)
timeline.entities.register(
    EntityRecord(entity_id="char_mordred", canonical_name="Mordred", base_attributes={"title": "Knight", "gender": "M"}),
    step=0,
)

# Seed initial relationship (Step 10) & Voice Bank anchors (Step 15)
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
            text="I beseech your counsel, venerable wizard, for the kingdom stands upon the precipice.",
            metadata={"register": "formal", "tone": "respectful"}, quality_score=9.5,
        ),
        VoiceExemplar(
            speaker_id="char_arthur", step=15,
            text="Enough riddles, old man — answer me plainly or leave this hall!",
            metadata={"register": "informal", "tone": "furious"}, quality_score=9.2,
        ),
    ],
)

# Step 82: Argument occurs -> mood, stance, and causal episode committed together
timeline.commit_step(
    step=82,
    delta=StepDelta(
        entities=[EntityDelta(
            entity_id="char_arthur", state={"mood": "furious"},
            caused_by_episode_id="ep_step82_prophecy_dispute",
            reason="Discovered Merlin concealed the prophecy",
        )],
        edges=[EdgeDelta(
            source_id="char_arthur", target_id="char_merlin",
            state={"register": "informal", "tone": "furious"},
            caused_by_episode_id="ep_step82_prophecy_dispute",
            reason="Concealed the dragon prophecy",
        )],
        episodes=[EpisodeInput(
            episode_id="ep_step82_prophecy_dispute",
            predicate="argument",
            summary="Arthur confronted Merlin over the concealed dragon prophecy in the council chamber.",
            participants={"char_arthur": "actor", "char_merlin": "target"},
            witnesses=["char_arthur", "char_merlin"],
            salience=8.5,
        )],
    ),
)

# Step 85: Unified Tier 1–6 retrieval ("the old wizard" resolves to char_merlin)
context = timeline.retrieve_context(
    85,
    RetrievalQuery(
        text='Arthur glared at the old wizard while Mordred watched. "Speak truth now!"',
        mentions=("Arthur", "the old wizard", "Mordred"),
        top_k_voice=3,
        top_k_episodes=5,
    ),
)
print(InteractiveFictionAdapter().render(context))
```

**Rendered output of `InteractiveFictionAdapter().render(context)`:**

```markdown
### Active Scene Narrative Context (Step: 85)

#### Characters Present & State:
- **Arthur** (char_arthur): mood: furious [reason: Discovered Merlin concealed the prophecy]
- **Merlin** (char_merlin): mood: neutral
- **Mordred** (char_mordred): mood: neutral

#### Interpersonal Stances & Register:
- char_arthur → char_merlin: register=informal, tone=furious, trust=0.0 (because: Concealed the dragon prophecy)

#### Episodic Memory (Relevant Past Events):
- [Step 82 | argument | witnessed by: char_arthur, char_merlin] Arthur confronted Merlin over the concealed dragon prophecy in the council chamber.

#### Voice Bank (Historical Dialogue Anchors):
- char_arthur [informal, furious]: "Enough riddles, old man — answer me plainly or leave this hall!"
```

---

## Core Capabilities

### Anti-Metagaming, Higher-Order POV Projection & Deception

Project the entire 6-tier world state through any character's eyes — or an arbitrary-depth nested belief chain (`POVSpec.nested("char_bob", "char_alice")`) — so agents never act on secrets they didn't witness (see [Epistemic State, Common Knowledge & POV Projection](docs/epistemics-and-pov.md)):

```python
from canonarc import POVSpec, RetrievalQuery

# Query Step 85 strictly from Mordred's POV (absent at Step 82)
mordred_pov = timeline.retrieve_context(
    85,
    RetrievalQuery(
        text="Mordred observed Arthur and Merlin.",
        mentions=("Arthur", "Merlin", "Mordred"),
        pov=POVSpec.single("char_mordred"),
    ),
)
# Mordred sees Arthur is furious, but the secret episode & causal reason are redacted:
# mordred_pov.episodes == []
# arthur.reason is None

# Feed Mordred a deceptive cover story at Step 86 (zero-leak believed_embedding computed on write)
timeline.epistemics.record_belief(
    step=86,
    observer_chain=["char_mordred"],
    target_type="episode",
    target_key="ep_step82_prophecy_dispute",
    source="testimony",
    believed_payload={"summary": "Arthur reprimanded Merlin over a missing supply ledger."},
    is_deceptive=True,
)

# Mordred recalls the cover story — scored directly against believed_embedding, never the secret!
mordred_deceived = timeline.retrieve_context(
    87,
    RetrievalQuery(
        text="Mordred asked about the dispute.",
        mentions=("Mordred", "Arthur"),
        pov=POVSpec.single("char_mordred"),
    ),
)
print(mordred_deceived.episodes[0].summary)
# -> "Arthur reprimanded Merlin over a missing supply ledger."

# Inspect resolved beliefs with deterministic truth_status ('aligned' | 'stale' | 'deceived' | 'false')
beliefs = timeline.epistemics.resolve_pov(["char_mordred"], at_step=87, epistemic_default="closed")

# Detect knowledge gaps without metagaming (subjective compares [A] vs [A, B]; omniscient compares [A] vs [B])
diff_report = timeline.epistemics.diff("char_arthur", "char_mordred", at_step=87, perspective="subjective")
```

### Zero-Copy Branching & Fast Rollback

```python
from canonarc import RetrievalQuery

# Fork an alternate timeline at Step 50 (zero data copying); the returned handle is the branch
branch = timeline.branch(at_step=50, name="reconciliation_route")

# Inherits state up to Step 50, ignoring Step 82 on 'main'
branch_ctx = branch.retrieve_context(85, RetrievalQuery(mentions=("Arthur", "Merlin")))
# branch_ctx.active_edges[0].state["register"] == "formal"

# Compare divergent timelines at Step 85 (typed TimelineDiff: .changed / .only_in_a / .only_in_b)
diff = world.diff_timelines("main", "reconciliation_route", at_step=85)
print([change.subject_key for change in diff.changed])

# Atomically rewind 'main' back to Step 10 (revisions & episodes > 10 deleted).
# The branch forked at Step 50, so delete it first (or pass force=True to override the guard).
world.delete_timeline("reconciliation_route")
deleted = timeline.rollback_to(10)
```

### Series Bible Bootstrapping, Import/Export & Sync (CSV / JSON / Markdown)

Bootstrap a Step 0 Series Bible directly from raw chapters or NER-filtered evidence with `BibleBuilder` / `bootstrap_bible()` (sequential locked-entity accumulator, conflict logging, content-addressed disk cache, batched inflections, and fuzzy duplicate scan), or author/review glossaries in spreadsheets, Git-tracked JSON, and Markdown and sync changes back idempotently with diff/upsert semantics:

```python
from canonarc.bible import BibleSection, BibleService

bible = BibleService(timeline)

# Bootstrap a Series Bible sequentially from ordered sections (or raw strings)
# Inherits existing Step 0 locks (Book 2+ continuity), exports a reviewable draft,
# commits with batched inflections, and surfaces near-duplicate candidates
boot = bible.bootstrap(
    [
        BibleSection(section_id="ch_01", title="Arrival", text=ch1_evidence),
        BibleSection(section_id="ch_02", title="Clinic", text=ch2_evidence),
    ],
    client=extractor,                     # any JsonCompletionClient (OpenAICompatibleExtractor, CallableExtractor, ...)
    source_lang="en",
    target_lang="sr",                     # omit for domain-agnostic world bibles
    instructions="Transliterate names into Serbian Ekavian.",
    cache_dir=".cache/bible_build",       # content-addressed per-section cache
    export_path="bible.json",             # optional checkpoint artifact before commit
    step=0,
)
print(boot.summary())                     # draft stats, conflicts, sync diff & duplicate candidates

# Export active Series Bible at step 0 (or omit at_step for timeline head)
# CSV/MD hide auto-generated kind="inflection" aliases by default; JSON includes them for lossless round-trips
bible.export("bible.json", at_step=0)                                        # Lossless entities, aliases (incl. inflections) & edges
bible.export("glossary.csv", at_step=0, include_provenance=True, excel_bom=True)  # Excel CSV with read-only first_seen_step/source
bible.export("bible.md", include_state=True, include_provenance=True)        # Human-readable Markdown doc with First Seen column

# Sync human edits back with diff-before-write idempotency (supports upsert | merge | replace)
# Use sync_if_changed() in multi-stage pipelines to short-circuit in < 1 ms via timeline metadata SHA-256
# Read-only provenance columns (first_seen_step, first_seen_source) are automatically ignored during diffs
report = bible.sync_if_changed(
    "glossary.csv",
    step=0,
    mode="upsert",
    target_lang="sr",
    batch_size=25,
    column_map={"Source": "canonical_name", "Target": "target_name"},
    dry_run=False,
)
print(report.summary())
```

### Pluggable QA & Continuity Audit

Run fast, deterministic, zero-LLM continuity and localization checks either **pre-commit** on a draft translation inside `Timeline.step` (for automatic retry loops) or **post-commit** after each step / across an entire timeline. Built-in rules catch untranslated `canonical_name` leaks, wrong target spellings/transliterations (e.g. `"Febi"` instead of locked `"Fibi"` or `"Herkul Poaro"` instead of `"Erkil Poaro"`), missing target terms, alias-hijack/fuzzy duplicate entities, unexplained register flips, and mixed register vocabularies—plus opt-in localization rules for cross-script drift (`ScriptConsistencyRule`), verbatim placeholder preservation (`PlaceholderPreservationRule`), untranslated source echoes (`UntranslatedSourceRule`), and coarse truncation/collapse guards (`OmissionGuardRule`):

```python
from canonarc.audit import (
    AuditIssue,
    AuditService,
    CallableAuditRule,
    OmissionGuardRule,
    PlaceholderPreservationRule,
    ScriptConsistencyRule,
    UntranslatedSourceRule,
    default_audit_rules,
)

# Pre-commit draft auditing + LLM-ready repair loop inside a step transaction
# (opt-in localization rules compose into a single unified QA gate)
rules = [
    *default_audit_rules(),
    ScriptConsistencyRule(expected_script="latin"),
    PlaceholderPreservationRule(),  # defaults to COMMON_PLACEHOLDER_PATTERNS ([[...]], {var}, %s)
    UntranslatedSourceRule(),
    OmissionGuardRule(),
]
audit_svc = AuditService(timeline)
runner = StepRunner(timeline, adapter=adapter, extractor=extractor)
with timeline.step(2, RetrievalQuery(text=chunk_en, lang="sr-Latn")) as tx:
    draft = translate(chunk_en, tx.context)
    report = audit_svc.audit_draft(tx.context, draft, source_text=chunk_en, rules=rules)
    if repair := report.format_repair_instructions():
        draft = retry_translate(chunk_en, draft, repair)
    outcome = runner.extract_delta(tx.context, draft)
    tx.stage_delta(outcome.normalized_delta)

# Post-commit single-step audit (Tier 2/3 rules auto-skip under LEXICON_ONLY)
report = audit_svc.audit_step(step=2, source_text=chunk_en, target_text=chunk_sr, lang="sr")
if not report.passed:
    print(report.summary())

# Discover near-duplicate candidates across the full active roster (read-only),
# then explicitly merge approved pairs via timeline.entities.merge()
for cand in audit_svc.find_duplicate_candidates():  # defaults to head_step; pass at_step=0 post-glossary
    print(f"[{cand.score:.1f}%] {cand.duplicate_id} -> {cand.canonical_id}: {cand.reason}")
merge_report = timeline.entities.merge("char_poirot", "char_hercule_poirot")
print(merge_report.summary())

# Plug in your own custom rule alongside the built-ins
no_slang = CallableAuditRule(
    "no_slang",
    lambda ctx: [
        AuditIssue(code="slang", rule_name="no_slang", step=ctx.step, message="Modern slang detected")
    ] if "okay" in ctx.masked_target_text.lower() else [],
)
full_report = audit_svc.audit_timeline(texts={1: (en_1, sr_1), 2: (en_2, sr_2)}, rules=[no_slang])
```

#### Markup & Placeholder Stripping (`ignore_patterns`)

Localization inputs frequently contain inline placeholders or markup (`[[IMG_1]]`, `{player_name}`, `%s`, `<b>...</b>`, Markdown images `![alt](path)`). Pass `ignore_patterns` (or the vetted `COMMON_MARKUP_PATTERNS` bundle) once via `WorldPolicy.text` to mask/strip non-prose tokens automatically across lexical resolution, Gate-1/Gate-2 voice harvesting, query embeddings, and text-level audit rules while preserving exact snippet offsets. Pair with `PlaceholderPreservationRule()` (which defaults to the narrower `COMMON_PLACEHOLDER_PATTERNS` bundle so translatable Markdown alt text or HTML comments don't trigger false positives) to enforce 1:1 placeholder survival:

```python
from canonarc import World
from canonarc.policy import TextPolicy
from canonarc.presets import TranslationAdapter, translation_config
from canonarc.text_masking import COMMON_MARKUP_PATTERNS

world = World(
    "novel.sqlite",
    policy=translation_config(
        text=TextPolicy(ignore_patterns=COMMON_MARKUP_PATTERNS)  # or custom regexes
    ),
)
timeline = world.timeline("main")
adapter = TranslationAdapter()  # adapter.render(timeline.retrieve_context(...))
```

### CLI Timeline Inspector

Inspect branching timelines, POV world state, diffs, trajectories, and Series Bibles directly from `.sqlite` saves (pass `--json` to any subcommand for machine-readable output):

```bash
$ canonarc tree story_save.sqlite
main [head=86]
└─ reconciliation_route (fork@50) [head=50]

$ canonarc diff story_save.sqlite main reconciliation_route --step 85
Diff main vs reconciliation_route @ step 85:
  Changed (2):
    - char_arthur: {... 'mood': 'furious', 'reason': 'Discovered Merlin concealed the prophecy'} vs {... 'state': {}}
    - char_arthur:stance->char_merlin: {'register': 'informal', 'tone': 'furious', ...} vs {'register': 'formal', 'tone': 'respectful'}
  Identical keys: 3

# Additional commands:
canonarc inspect story_save.sqlite --timeline main --step 85 --pov char_arthur
canonarc inspect story_save.sqlite --timeline main --step 85 --pov-chain char_arthur>char_mordred
canonarc epistemic-diff story_save.sqlite char_arthur char_mordred --step 85 --perspective subjective
canonarc history story_save.sqlite char_arthur --timeline main
canonarc export story_save.sqlite bible.md --step 85 --include-state --include-provenance
canonarc import story_save.sqlite glossary.csv --step 0 --if-changed --dry-run
canonarc audit story_save.sqlite --timeline main --fail-on error
canonarc duplicates story_save.sqlite --timeline main
canonarc merge story_save.sqlite char_poirot char_hercule_poirot --dry-run
```

---

## Performance & Benchmarks at a Glance

Engine algorithmic scaling micro-benchmarks from [`scripts/benchmark_engine_performance.py`](scripts/benchmark_engine_performance.py) (see [Benchmarks](docs/benchmarks.md) for full LLM extraction & long-horizon marathon tables):

| Metric (1,500 Steps, 120 Characters) | Result | Notes |
| :--- | :---: | :--- |
| **Zero-Copy `branch()`** | **`0.087 ms`** | Constant-time lineage fork |
| **1-Step Undo `rollback_to()`** | **`0.067 ms`** | `4.48 ms` for 50% deep rollback (-750 steps) |
| **`retrieve_context()` P50** | **`26.9 ms`** | **`21.3 ms`** after `timeline.episodes.consolidate()` |
| **SQLite Save File Size** | **`2.03 MB`** | **`436 KB`** (-78.5%) post-consolidation |
| **Deceived-POV Vector Isolation** | **`0%` leakage** | `100%` Recall@1 on `believed_payload['summary']`, adversarial secret queries blocked |

---

## Interactive Example Notebooks

Self-contained Jupyter notebooks in [`examples/`](examples/README.md) walk through each primary domain:

| Notebook | Domain | Adapter | Key Capabilities Demonstrated |
| :--- | :--- | :--- | :--- |
| [`01_interactive_fiction_and_rpg.ipynb`](examples/01_interactive_fiction_and_rpg.ipynb) | Interactive Fiction, Visual Novels & RPGs | `InteractiveFictionAdapter` | Tiers 1–6, 1-hop alias coreference, 2-stage anti-drift `IngestionGate`, `prior_state` trajectory, dramatic irony (`\| ignorant:`), `branch()`, `diff_timelines()`, `rollback_to()`, `export_snapshot()` |
| [`02_literary_translation.ipynb`](examples/02_literary_translation.ipynb) | Long-Form Literary Translation | `TranslationAdapter` | Pure-English A/B comparison, transactional `Timeline.step()` + `StepRunner` pipeline, verified `Vi`→`ti` register propagation, automated Tier 5 Voice Bank harvesting & anti-drift gating, flashback safety, linguistic glosses & QA audit |
| [`03_multi_agent_simulation.ipynb`](examples/03_multi_agent_simulation.ipynb) | Multi-Agent Autonomous Simulations | `SimulationAdapter` | Custom `WorldPolicy` (`VoicePolicy` + `EpisodicPolicy`) & `EpisodicScoringPolicy`, per-tick directed affinity edges, partial observability (`POVSpec`), secondhand gossip (`EpistemicUpdate`), `timeline.episodes.consolidate()` |
| [`04_mystery_and_social_deduction.ipynb`](examples/04_mystery_and_social_deduction.ipynb) | Mystery, Espionage & Social Deduction | `InteractiveFictionAdapter` | Disguise & persona masking (alias epistemic beliefs → `masked:<id>`), `facade` vs. hidden `stance` edges, `private_state` redaction, `deceived` beliefs (`believed_payload['summary']` vector isolation), disguise piercing |

```bash
pip install -e ".[notebooks]"
jupyter lab examples/
```

---

## Used In

- [**blebel-ai-book-translator**](https://github.com/jovistos/blebel-ai-book-translator) — AI book translation app using `canonarc` for narrative memory, glossary locking, and cross-chapter translation continuity.

---

## Built-In Adapters, Timeline Handles & Lifecycle Hooks

- **Embedders (no extra SDKs required)** (`canonarc.embedders`): `OfflineNgramEmbedder` (with CJK tokenization & signed feature hashing), `CallableEmbedder`, `OpenAICompatibleEmbedder`, and `OllamaEmbedder` with `embed_batch()` and automatic embedder-mismatch detection (`on_embedder_mismatch="warn" | "raise" | "reindex" | "ignore"`).
- **Extractors & Unified JSON Clients (no extra SDKs required)** (`canonarc.extractors`): `JsonCompletionClient`, `CallableExtractor`, `OpenAICompatibleExtractor` (with `.from_lmstudio()`, `.from_gemini()`, `.from_deepseek()`), and content-addressed `CachedDeltaExtractor` with unified `TokenUsage` / `on_usage` accounting across extraction, inflections, Gate-2 voice scoring, and Tier 6 episode consolidation.
- **Tier 6 Episodic Policy & Consolidation** (`canonarc.episodic`): Tunable `EpisodicScoringPolicy`, `DefaultEpisodeRanker`, flashback-safe `StepDelta(is_flashback=True)`, `"forgotten"` / `"suppressed"` epistemic updates, manual `timeline.episodes.consolidate(...)`, and LLM-backed `timeline.episodes.consolidate_auto(...)` / `consolidate_chapter(...)` (`LLMEpisodeConsolidator`, `HeuristicEpisodeConsolidator`, `CallableEpisodeConsolidator`).
- **Concurrency-Safe Handles & Hooks** (`canonarc.hooks`): Use `with World("save.sqlite") as world:`, immutable `world.timeline("branch_a")` handles (safe to share across async tasks — there is no global active timeline), `world.with_policy(...)` / `world.with_plugins(...)` for derived immutable runtimes, and `BaseEngineHooks` (`on_before_commit`, `on_after_commit`, `on_rollback`, `on_branch`, `on_gate_rejected`, `on_entities_merged`, `on_episodes_consolidated`).

---

## Documentation

- [**The `canonarc` Handbook**](docs/handbook.md): End-to-end tutorial & architectural book covering ontology, recursive CTE lineage, anti-drift gates, epistemic POV projection, live LLM extraction, and worked examples.
- [**Architecture Guide**](docs/architecture.md): Deep dive into the 6-tier state superset, SQLite schema, and windowed recursive CTE.
- [**Epistemic State, Common Knowledge & POV Projection**](docs/epistemics-and-pov.md): Guide to anti-metagaming, unified `epistemic_states` (`chain` / `group` common knowledge / `public`), arbitrary-depth `pov_chain`, stale belief watermarks, deception vector isolation, disguise piercing, and `facade` vs. `stance` edges.
- [**Causal Time Travel**](docs/time-travel.md): Lineage trees, copy-on-write branching, atomic rollback, non-linear flashbacks, and save-slot exports.
- [**Voice Bank & Anti-Drift**](docs/voice-bank.md): The 2-stage ingestion gate, multi-party dyadic register resolution, and embedder migration.
- [**Prompt Adapters**](docs/presets.md): Layer 3 `PromptAdapter` renderers and pure `WorldPolicy` factories for Interactive Fiction, Localization, and Multi-Agent Simulations.
- [**Domains of Application**](docs/domains-of-application.md): Primary and emerging use cases, domain-to-capability matrix, and when to choose another tool.
- [**Synthetic Story & Engine Benchmarks**](docs/benchmarks.md): Multi-model extraction accuracy, epistemic leak metrics, engine scaling micro-benchmarks, and reproduction guide.
- [**API Reference**](docs/api-reference.md): Detailed reference for classes, methods, extractors, embedders, CLI commands, and Pydantic schemas.

---

## Development & Contributing

Contributions, bug reports, and new domain presets or adapters are welcome:

```bash
git clone https://github.com/jovistos/canonarc.git
cd canonarc
pip install -e ".[dev]"

# Run linter, strict type checker, and test suite
ruff check src tests
mypy src
pytest
```

---

## License

[MIT License](LICENSE). Free and open source.
