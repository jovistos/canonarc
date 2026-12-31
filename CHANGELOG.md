# Changelog

All notable changes to `canonarc` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-31

`v0.4.0` introduces SQLite Schema v4 with first-class commitments and temporal TTLs, `InMemoryBackend` with structural sharing, full Tier 1–6 speculative timelines (`timeline.speculate()`), audience POVs and trajectory gap tracing, unified `canonarc.verify` and `canonarc.tom` Layer 3 toolkits, situated intent synthesis, the complete 12-chapter *Stateful Narrative Intelligence* textbook, Apache-2.0 relicensing, and a clean package consolidation removing legacy shims.

### Breaking Changes

- **Replaced `canonarc.audit` and `canonarc.analysis` with `canonarc.verify` and `canonarc.tom`:**
  - `canonarc.audit` (`AuditReport`, `DraftAuditTrace`, `auditor=`, `audit_draft=True`) is replaced by `canonarc.verify` (`VerificationService`, `VerificationScorecard`, `DraftVerificationTrace`, `VerificationPolicy`, `verifier=`, `verify_draft=True`, and the `canonarc verify` CLI command).
  - `canonarc.analysis` is replaced by `canonarc.tom` (`ToMService`, `ConstraintSpace`, `BeliefSpace`, `ContradictionDetector`, presence cohorts, recap linking, goal inference, and credence revision).
  - Game-theory, social-deduction, and speech-act stacks (`SocialDeductionAdapter`, `DualEpistemicSpace`, `RoundEvidenceAccumulator`, `PhaseDigestConsolidator`, `CanonicalSpeechActParser`) were extracted to the separate `counterarc` project.
- **Package Restructuring & Legacy Shim Removal:**
  - Unified `canonarc.resolver`, `canonarc.inflections`, `canonarc.normalization`, `canonarc.alias_index`, and `canonarc.lexicon` into `canonarc.lexical`.
  - Moved `CoLocationObservabilityPolicy` to `canonarc.epistemics` while keeping `canonarc.observability` in Layer 0 (`ObservabilityPolicy`, `ExplicitWitnessPolicy`).
  - Converted `canonarc.cli` into a package (`canonarc.cli:main`) with clean `CLIError` / `ValueError` exit handling.
  - Made read-side records (`EntityRecord`, `AliasRecord`, `DirectedEdgeRecord`, `EpisodeRecord`, `ResolvedBelief`) frozen Pydantic models (`ConfigDict(frozen=True)`).
  - Promoted `check_rollback_conflicts`, `resolve_watermarked_graph`, `revision_stamp`, and `list_mutation_steps` to required storage/repository contracts.
  - Replaced flat kwargs on `timeline.episodes.query(...)` with `EpisodeQuery(...)`, replaced `VoiceBank.rank_exemplars_for_targets` tuple targets with frozen `VoiceTarget`, moved scorecard formatters to pure helpers (`format_scorecard_summary`, `format_repair_instructions`), and removed retired shims/aliases (`JointAssignmentSpace`, `canonarc.presets.intent_adapter`, `PrefixSupport.order`, `PrefixSupportTrace.entries`, `commitment_is_active_at`).
  - See [docs/migration.md](docs/migration.md) for the complete migration mapping.
- **License Change:** Relicensed the project from MIT to Apache-2.0 (`LICENSE` and `NOTICE` included in distributions).

### Added

- **SQLite Schema v4, Commitments & Temporal Lifecycle:**
  - Upgraded `SQLiteStore` to Schema v4 with first-class `commitments` persistence (`CommitmentRecord`, `CommitmentStatus`), `CommitmentService` (`timeline.commitments`), write-time lifecycle triggers, and temporal TTL / expiration filtering.
- **In-Memory Backend & Ephemeral Worlds:**
  - Added `InMemoryBackend` with structural sharing, `World.ephemeral()`, `World.export_sqlite()`, and root exports (`InMemoryBackend`, `CommitmentRecord`, `CommitmentStatus`, `__version__`).
- **Full Tier 1–6 Speculative Timelines & Overlays:**
  - Added `timeline.speculate()` (`SpeculativeTimeline`) supporting backend-agnostic in-memory reads, writes, nested speculation, `discard()`, `promote()`, and `persist()` across all 6 tiers.
  - Added `SnapshotOverlay` (`timeline.overlay()`) for lightweight read-only hypothetical rollouts and `ephemeral_branch()` for lookahead branches.
- **Audience POVs, Order-2 Awareness & Trajectory Gap Tracing:**
  - Added `POVSpec.public()` and `POVSpec.reader()` audience POV views and expanded `epistemics.diff(...)` to accept arbitrary `POVSpec` or `"omniscient"`.
  - Added Order-2 witness/informer awareness tracking and `trace_prefixes()` (`PrefixSupport`, `PrefixSupportTrace`) per-prefix support tracing for nested observer chains.
  - Added trajectory-wide epistemic gap tracing (`timeline.epistemics.trace_gaps(...)`) with turning points and the `canonarc trace-gaps` CLI subcommand.
  - Added revision-stamped POV resolution caching and batch POV projection APIs.
- **Dimension-Weighted Verification Toolkit (`canonarc.verify`) & Workflow Gates:**
  - Added `VerificationService` with dimension-weighted `VerificationScorecard`, tailored `VerificationPolicy` defaults on domain presets, 14 verification rules (including dual-POV spoiler/observer probes, ledger and commitment continuity, localization, and voice alignment), morphology-aware name matching, and the `canonarc verify` CLI command.
  - Integrated `VerificationService`, `DraftSanitizer` repair loops, `VerificationBlockedError` zero-error enforcement, and speculative verified best-of-$N$ selection into `StepRunner`.
- **Theory-of-Mind Toolkit (`canonarc.tom`):**
  - Added `ToMService`, `BeliefSpace` protocol, immutable `ConstraintSpace` with Cartesian spaces and Markov label transitions, actor goal inference (`infer_actor_goals`), Bayesian edge credence revision (`revise_edge_credence`), presence cohorts & recap/overhearing linking, and say-vs-do / stance-reversal `ContradictionDetector`.
- **Situated Intent Synthesis (`canonarc.workflows.intent`):**
  - Added optional pre-generation Mind layer (`build_situated_digest`, `LLMIntentSynthesizer`, `apply_intent_to_context`, `SituatedPromptAdapter`, `StepRunner.prepare_turn`) and dyadic target voice exemplar re-ranking.
- **Voice Gating, Causal Vocabulary & Series Bible Drift Proposals:**
  - Added similarity deduplication gating, direct utterance harvesting (`harvest_utterance()`), and `voice_speakers` scoping.
  - Added opt-in causal vocabulary registry canonicalizing vocabulary tokens during delta normalization.
  - Added glossary and register drift proposal aggregation and sync in `canonarc.bible`.
- **Textbook, Documentation, Citation & Packaging:**
  - Published the complete 12-chapter textbook [*Stateful Narrative Intelligence*](docs/textbook/index.md) with 60 solved exercises and automated docs integrity tests.
  - Added [CITATION.cff](CITATION.cff), refreshed `README.md` with the CanonArc logo and BibTeX citation, and updated PyPI publishing to rewrite relative README asset URLs.

### Changed & Performance

- Scoped episode loading and open-world resolution during POV projection for lower retrieval latency.
- Consolidated SQLite row codecs, query helpers, and snapshot helpers across store repositories, and refactored `BibleService` options with `TypedDict` + `Unpack` and copy-on-write attribute updates.
- Reorganized the test suite into `tests/architecture/`, `tests/core/`, `tests/toolkits/`, and `tests/e2e/`, and refreshed benchmark snapshots and example notebooks.

### Fixed

- Preserved revision metadata, overlay epistemic group members, and `GraphPatch` write stamps during same-step overwrites.
- Added automatic connection retry on dropped keep-alive HTTP connections in built-in LLM extractors.

---

## [0.3.0] - 2026-12-08

Major architectural and epistemic milestone introducing the four-layer architecture (`World` / `Timeline` / `WorldPolicy` / stateless `PromptAdapter`), the Unified Epistemic Architecture, Conversational and NarrativeToM presets, and a complete documentation overhaul.

### Breaking Changes & Layered Architecture

- Refactored the monolithic `CanonArcEngine` / `SchemaPolicy` / `DomainPreset` facade into four test-gated layers:
  - **Layer 0 (`canonarc.policy`, `canonarc.models`):** Frozen, JSON-serializable `WorldPolicy` trees (`GraphPolicy`, `VoicePolicy`, `EpisodicPolicy`, `TextPolicy`, `FuzzyGuardPolicy`) and distinct write-side (`EntityInput`, `EpisodeInput`) vs. read-side (`EntityRecord`, `EpisodeRecord`) Pydantic models.
  - **Layer 1 (`canonarc.store`):** Pluggable `StorageBackend` protocol with typed repositories and default zero-infra `SQLiteStore` (schema v3, same-step episode `seq` ordering, snapshot export/import).
  - **Layer 2 (`canonarc.engine`, `canonarc.epistemics`):** Immutable `World` composition root, concurrency-safe `Timeline` handles, domain services (`entities`, `epistemics`, `episodes`, `voice`, `checkpoints`), and POV projection.
  - **Layer 3 (`canonarc.presets`, `canonarc.workflows`, `canonarc.bible`, `canonarc.audit`, `canonarc.analysis`):** Stateless `PromptAdapter` renderers, `StepRunner`, `BibleService`, `AuditService`, and `ConversationalAnalysisService`.
- Added automated architecture regression tests enforcing module layer boundaries and transaction boundaries.

### Added

- **Unified Epistemic Architecture & Theory of Mind:**
  - Replaced legacy `known_by` / `InformDelta` / belief-edge APIs with `EpistemicUpdate`, epistemic watermarks, `ObservabilityPolicy`, `epistemic_diff`, and the `canonarc pov-chain` CLI subcommand.
  - Promoted `is_deceptive` to a first-class `EpistemicUpdate` field with deceptive payload helpers.
  - Distinguished direct witnesses from secondhand testimony (`source="testimony"`), with relayed-summary embedding and ranking without location or verbatim leakage.
  - Added non-leaking epistemic gaps, `propagate_episode_awareness` for recaps and overhearing, inverse awareness queries (`query_awareness`, `TargetAwarenessReport`), resolved episode awareness on `StepContext`, and same-step episode `seq` ordering.
- **Presets, Extraction & Hygiene:**
  - Added `ConversationalAdapter` and `NarrativeToMAdapter`.
  - Derived extraction schemas directly from `WorldPolicy` and added near-duplicate entity name fuzzy guards.
- **Documentation & Examples:**
  - Added the documentation hub (`docs/index.md`), five-minute quickstart, migration guide (`docs/migration.md`), topic guides, FANToM technical report link, executable docs tests, and ported notebooks `01`–`04` to the layered API.

### Fixed

- Prevented pure belief overrides from leaking ground truth, preserved stale watermark revisions and tombstones in snapshot export, preserved Order-2 departure knowledge, blocked restricted destination leaks, excluded forgotten/suppressed items in open POV mode, and re-embedded epistemic belief overrides during `reindex_embeddings`.

---

## [0.2.0] - 2026-11-27

### Added

- **Series Bible I/O, Sync & Bootstrapping:** Added `render_bible`, `export_bible`, `sync_bible` (CSV/JSON/Markdown), `BibleBuilder` / `bootstrap_bible`, SHA-256 `sync_bible_if_changed`, `first_seen_step` provenance tracking, and `canonarc export` / `canonarc import` CLI subcommands.
- **QA, Continuity & Translation Auditing:** Added `audit_step`, `audit_timeline`, pre-commit `audit_draft`, `TargetTermComplianceRule`, structural and script-consistency rules (`PlaceholderPreservationRule`, `UntranslatedSourceRule`, `OmissionGuardRule`, `ScriptConsistencyRule`), duplicate discovery (`find_duplicate_candidates`), and `canonarc audit` / `canonarc duplicates` CLI subcommands.
- **Entity Merging, Bilingual Resolution & Inflections:** Added atomic `merge_entities` (`canonarc merge`), language-scoped `AliasRecord.lang`, `target_name` indexing, `LLMInflectionGenerator` / `CallableInflectionGenerator`, and `text_masking` utilities.
- **Extraction, Voice & Episodic Memory:** Added split system/user extraction messages for prefix caching, compact cast rosters, `JsonCompletionClient` with token usage callbacks, Gate-2 `VoiceQualityScorer` and `harvest_voice`, multilingual dialogue extraction, and automated `EpisodeConsolidator` (`LLM`, `Callable`, `Heuristic`).
- **Resumability, Observability & Presets:** Added `step_checkpoints`, `plan_resume`, `StepTransactionTrace`, `TierProfile` gating, and expanded `TranslationPreset` controls.

### Changed

- Split monolithic modules into focused subpackages, added the `organization` entity kind, and configured `ruff` and `mypy`.

---

## [0.1.0] - 2026-11-25

Initial public release of `canonarc` — a branchable, spoiler-free narrative memory and world-state engine for LLM games, interactive fiction, localization, and multi-agent simulations backed by a single SQLite file.

### Added

- Temporal graph and causal time-travel with branchable timelines, step transactions, and full world-state history.
- Epistemic isolation with per-character knowledge tracking to prevent NPC spoiler leaks.
- Scored episodic memory ledger and character voice bank with ingestion gates.
- Pluggable embedders and extractors (offline n-gram, Ollama, OpenAI-compatible).
- Built-in presets for interactive fiction, translation, and simulation, plus the `canonarc` CLI.

[0.4.0]: https://github.com/jovistos/canonarc/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jovistos/canonarc/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jovistos/canonarc/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jovistos/canonarc/releases/tag/v0.1.0
