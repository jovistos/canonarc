# `canonarc` Documentation Hub

Welcome to the documentation for **`canonarc`** — a temporal, branching, and epistemic world-state engine for narrative AI, localization pipelines, and multi-agent simulations, shipping with zero-infra SQLite out of the box and a pluggable `StorageBackend` layer.

---

## 1. The 30-Second Mental Model

`canonarc` separates **pure rules**, **storage**, **world-state runtime**, and **LLM workflows** into four strict layers:

```mermaid
flowchart TB
    L3["Layer 3 — Toolkits & Workflows<br/>PromptAdapters • StepRunner • BibleService • VerificationService • ConversationalAnalysis"]
    L2["Layer 2 — Engine & Epistemics<br/>World (composition root) • Timeline handles • WritePipeline • EpistemicProjector"]
    L1["Layer 1 — Storage<br/>StorageBackend protocol • Built-in SQLiteStore (9 tables, recursive lineage CTE, FTS5)"]
    L0["Layer 0 — Pure Policy & Models<br/>WorldPolicy (frozen, JSON-serializable) • Input / Record / Projected Pydantic schemas"]

    L3 --> L2 --> L1 --> L0
```

At runtime, you interact with four core objects:

1. **`World`** — Immutable composition root owning your `StorageBackend` (`SQLiteStore` by default when given a path or `":memory:"`), `WorldPolicy`, and runtime `WorldPlugins`.
2. **`Timeline`** — Lightweight, concurrency-safe handle bound to one timeline (`world.timeline("main")`) exposing domain services (`entities`, `epistemics`, `episodes`, `voice`, `checkpoints`).
3. **`RetrievalQuery`** — Describes *what* you are reading at `step` (scene text, mentions, optional `POVSpec`, `top_k` budgets) to produce a `StepContext`.
4. **`StepDelta`** — Describes *what changed* at `step` (entities, directed edges, episodes, epistemic updates), committed atomically via `timeline.commit_step()`, `with timeline.step(...) as tx:`, or `StepRunner.run_step()`.

---

## 2. Reading Paths by Role

| If you are... | Recommended Path |
| :--- | :--- |
| **Building an RPG, visual novel, or interactive fiction app** | 1. [Domains of Application](domains-of-application.md)<br/>2. [Handbook Ch. 0–1 & Ch. 6–8](handbook.md) (motivation, 6-tier model, live loop, production guardrails, Arthur & Merlin capstone)<br/>3. [Causal Time Travel](time-travel.md) (branching, `< 1ms` rollback, save slots)<br/>4. [Notebook 01 — Interactive Fiction & RPG](../examples/01_interactive_fiction_and_rpg.ipynb) |
| **Building a literary or game localization pipeline** | 1. [Prompt Adapters & World Policies](presets.md) (`TranslationAdapter`, `TierProfile`, `max_context_chars`)<br/>2. [Series Bible](series-bible.md) (LLM bootstrapping, CSV/Excel export, `sync_if_changed`)<br/>3. [Tier 5 Voice Bank & Anti-Drift](voice-bank.md) & [Verification & Entity Hygiene](auditing-and-entity-hygiene.md)<br/>4. [Causal Time Travel §4](time-travel.md#4-checkpoints-and-resumable-pipelines-plan_resume) (`plan_resume`) & [Notebook 02](../examples/02_literary_translation.ipynb) |
| **Running multi-agent simulations or Theory-of-Mind research** | 1. [Epistemic State, Common Knowledge & POV Projection](epistemics-and-pov.md)<br/>2. [Tier 6 Episodic Memory & Consolidation](episodic-memory.md)<br/>3. [Prompt Adapters & World Policies](presets.md) (`SimulationAdapter`, `ConversationalAdapter`, `NarrativeToMAdapter`)<br/>4. [Benchmarks](benchmarks.md), [Technical Report (PDF)](https://github.com/jovistos/fantom-canonarc/blob/main/canonarc/report/_output/canonarc_fantom_report.pdf), [Notebook 03](../examples/03_multi_agent_simulation.ipynb) & [Notebook 04](../examples/04_mystery_and_social_deduction.ipynb) |
| **Studying internals or extending `canonarc`** | 1. [Architecture & Storage Philosophy](architecture.md) (Schema v3, recursive CTE, `WritePipeline`)<br/>2. [Extending `canonarc`](extending-canonarc.md) (custom `StorageBackend`, `EpisodeRanker`, `ObservabilityPolicy`, `EngineHooks`, `canonarc.keys`)<br/>3. [API Reference](api-reference.md) (Layer 0–3 contracts & extension protocols) |
| **Upgrading from the pre-refactor `CanonArcEngine` API** | 1. [Migration Guide](migration.md) |

---

## 3. Documentation Map

### Foundations & Overview
- [**Quickstart (5 Minutes)**](quickstart.md) — Install, retrieval pipeline diagram, and a 50-line offline runnable example exercising entities, stances, episodes, POV anti-metagaming, and branching.
- [**Textbook: *Stateful Narrative Intelligence***](textbook/index.md) — Bottom-up, intuition-first conceptual textbook teaching narrative time, identity, asymmetric social graphs, causality, Theory of Mind, character voice, storage internals, and production QA from first principles *(Complete 12-chapter edition with 60 solved exercises)*.
- [**Handbook (Comprehensive Study Book)**](handbook.md) — Ground-up practitioner's manual covering all 6 tiers, SQLite Schema v3 CTE trace, voice math, episodic ranker, live LLM loop, production guardrails, and the runnable Arthur & Merlin capstone.
- [**Domains of Application**](domains-of-application.md) — Primary domains, adjacent domains, capability matrix, and when *not* to use `canonarc`.

### Core Concepts & Deep Dives
- [**Architecture & Storage Philosophy**](architecture.md) — The 6-tier superset, `StorageBackend` contract, 9-table default SQLite Schema v3, recursive lineage CTE, subsystem map, and two-phase `WritePipeline`.
- [**Causal Time Travel**](time-travel.md) — Zero-copy branching, `ephemeral_branch()` lookahead branches, `timeline.speculate()` full Tier 1–6 speculative overlays (`promote()` / `persist()` / `discard()`, nested speculation), `SnapshotOverlay` (`timeline.overlay()`) in-memory rollouts, `< 1ms` rollback, branch-conflict safety, resumable `plan_resume` checkpoints, counterfactual diffs, save-slot snapshots, concurrency-safe handles, and flashbacks.
- [**Tier 5 Voice Bank & Anti-Drift**](voice-bank.md) — Two-stage anti-drift gate (composite distinctiveness + similarity deduplication + quality scorer), text masking, `timeline.voice.harvest()` / `harvest_utterance()`, `voice_speakers` scoping, multi-party dyadic voice resolution, and embedder migration.
- [**Tier 6 Episodic Memory & Consolidation**](episodic-memory.md) — N-ary events, `seq` ordering, FTS5 pre-filtering, worked 4-signal hybrid ranker math, structured queries, and safe automated consolidation.
- [**Epistemic State, Common Knowledge & POV Projection**](epistemics-and-pov.md) — Unified `epistemic_states`, $O(N)$ common knowledge, Order-2 witness/informer awareness, `trace_prefixes()` support tracing, stale watermarks, disguise piercing, deceived-POV vector isolation, `epistemic_diff`, `POVSpec.public()` / `POVSpec.reader()`, `trace_gaps()` trajectory reports, `ObservabilityPolicy`, recap/cohort helpers, `ConstraintSpace`, `infer_actor_goals`, `revise_edge_credence`, and commitment/facade contradiction detection (`canonarc.tom`).

### Production Guides & Workflows
- [**Prompt Adapters & World Policies**](presets.md) — Built-in adapters (`InteractiveFictionAdapter`, `TranslationAdapter`, `SimulationAdapter`, `ConversationalAdapter`, `NarrativeToMAdapter`, `SituatedPromptAdapter`), `WorldPolicy` tree, domain policy factories with tailored `VerificationPolicy` defaults, custom adapters, and tier profiles.
- [**Situated Intent Synthesis**](situated-intent.md) — Optional pre-generation Mind layer (`build_situated_digest`, `LLMIntentSynthesizer`, `apply_intent_to_context`, `SituatedPromptAdapter`, `StepRunner.prepare_turn`) converting POV state, causal trajectories, facade splits, and subjective bystander secrecy into behavioral intentions and dyadic Voice Bank overrides.
- [**Series Bible: Bootstrapping, Export & Sync**](series-bible.md) — Sequential LLM bootstrapping, conflict review, CSV/JSON/Markdown export with provenance & Excel BOM, and idempotent `sync_if_changed()`.
- [**Verification, Repair Loops & Entity Hygiene**](auditing-and-entity-hygiene.md) — Unified `canonarc.verify` with dimension-weighted `VerificationScorecard`, 14 rules (9 default + 5 opt-in, including dual-POV spoiler gates, voice alignment, and ledger continuity), pre-commit repair loops, speculative best-of-`N`, morphological inflections, `FuzzyEntityGuardConfig`, duplicate scanning, and atomic `entities.merge()`.
- [**Extending `canonarc`**](extending-canonarc.md) — `WorldPlugins`, canonical `canonarc.keys`, `TextProcessor` masking vs. stripping, sliding-window `prev_text` halo, and custom plugin recipes (`EpisodeRanker`, `ObservabilityPolicy`, `EngineHooks`, `StorageBackend`).
- [**Troubleshooting, Exceptions & Pitfalls**](troubleshooting.md) — Exception reference, symptom → cause → fix tables, and LLM extraction failure mitigations.

### Reference, Evaluation & Examples
- [**API Reference**](api-reference.md) — Complete Layer 0–3 signatures, storage protocols, extension hooks, and CLI reference.
- [**Benchmarks**](benchmarks.md) — 3-tier synthetic story extraction benchmarks (cloud & local models) and engine algorithmic scaling micro-benchmarks.
- [**Technical Report (PDF)**](https://github.com/jovistos/fantom-canonarc/blob/main/canonarc/report/_output/canonarc_fantom_report.pdf) — Paper and technical report evaluating `canonarc` on the FANToM Theory-of-Mind benchmark.
- [**Migration Guide**](migration.md) — Pre-refactor `CanonArcEngine` / `SchemaPolicy` / `DomainPreset` to current layered API mapping.
- [**Example Notebooks**](../examples/README.md) — 4 self-contained Jupyter notebooks covering IF/RPG, Literary Translation, Multi-Agent Simulation, and Mystery/Social Deduction.

---

## 4. Core Glossary

| Term | Meaning |
| :--- | :--- |
| **`step`** | Monotonic integer discourse cursor (`step: int`) representing a turn, scene, chunk, or simulation tick. Controls *when* facts enter the narrative timeline. |
| **`cutoff_step`** | Upper bound on visible history during retrieval. Defaults to `step - 1` (`inclusive=False`) so future spoilers cannot leak backward; `inclusive=True` sets `cutoff_step = step`. |
| **`story_time`** | Optional diegetic (in-world) timestamp (`"Day 4"`, `"10 years earlier"`), independent of `step` so flashbacks advance discourse order without rewinding present-day state. |
| **`Timeline` & `lineage`** | A `Timeline` is an immutable handle bound to one `timeline_id`. Its `lineage` is the chain of ancestor timelines walked by the recursive CTE, with each ancestor capped at the child's `fork_step`. |
| **Input / Record / Projected** | The three-tier Pydantic model split: `*Input` is a write-side payload (`EntityInput`, `EpisodeInput`); `*Record` is stored ground truth (`EntityRecord`, `EpisodeRecord`); `Projected*` is a POV-redacted/masked read view (`ProjectedEntity`, `ProjectedEpisode`). |
| **Tombstone (`is_tombstone = 1`)** | An append-only deletion marker in `graph_revisions`. Hides an entity, edge, or alias from future steps while preserving its pre-deletion history for time travel. |
| **Watermark (`as_of_step`)** | An integer pointer on an `epistemic_states` row referencing a historical `graph_revisions` step. Enables zero-duplication **stale beliefs** when ground truth later mutates while an observer is absent. |
| **POV Projection (`POVSpec`)** | Filtering the entire 6-tier world state through one observer (`POVSpec.single`), multiple observers (`POVSpec.multi`), or a higher-order chain (`POVSpec.nested("bob", "alice")`) to prevent LLM metagaming. |
| **Common Knowledge (`scope="group"`)** | Shared awareness $C_G(\varphi)$ stored in $O(N)$ rows (`epistemic_states` + `epistemic_group_members`) that automatically resolves any arbitrary-depth observer chain whose members are in $G$. |
| **`facade` vs. `stance`** | Directed Tier 2 relation layers (`GraphPolicy.edge_layer_order = ("stance", "facade")`). An outward `facade` conceals a character's private `stance` from non-self POV observers and drives outward voice selection. |
| **Causal Provenance (`caused_by_episode_id`)** | A foreign link from an entity or edge revision to the Tier 6 episode that caused the state change. Pinned during retrieval (`provenance_bonus`) and redacted from observers unaware of that episode. |
| **Salience** | Importance weight ($\in [0.0, 10.0]$) on an episode. Modulates exponential recency decay so climactic events stay memorable far longer than routine beats. |
| **Scene Partitioning** | Tier 4 split inside `StepContext` separating co-present scene entities/edges (`entities`, `active_edges`) from 1-hop off-screen neighbors (`related_entities`, `background_edges`). |
