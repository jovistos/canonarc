# Migrating to the Layered API

> **Who is this guide for?** Users upgrading from the pre-refactor `CanonArcEngine` / `SchemaPolicy` / `DomainPreset` facade API. If you are new to `canonarc`, start with [Documentation Hub](index.md) instead.

`canonarc` separates domain behavior into four clean layers:

1. **Layer 0 (`canonarc.policy`, `canonarc.models`):** Frozen, JSON-serializable `WorldPolicy` trees and Input / Record / Projected Pydantic schemas.
2. **Layer 1 (`canonarc.store`):** `StorageBackend` and typed repositories (`SQLiteStore`).
3. **Layer 2 (`canonarc.engine`, `canonarc.epistemics`):** Immutable `World` composition root, concurrency-safe `Timeline` handles, domain services (`entities`, `epistemics`, `episodes`, `voice`, `checkpoints`), and POV projection.
4. **Layer 3 (`canonarc.presets`, `canonarc.workflows`, `canonarc.bible`, `canonarc.verify`, `canonarc.tom`):** Stateless `PromptAdapter` renderers, `StepRunner` orchestration, Series Bible I/O, dimension-weighted verification, and Theory-of-Mind analysis.

---

## 1. Core Engine, Storage & Timeline Mapping

| Pre-refactor API | Current Layered Equivalent |
| :--- | :--- |
| `CanonArcEngine(path, preset=...)` | `World(path, policy=...).timeline("main")` + a separate `PromptAdapter` |
| `MemoryStore` / `CausalStore` | `StorageBackend` / `SQLiteStore` + typed repositories |
| `engine.<domain method>` | `timeline.<service>.<method>` (e.g., `timeline.epistemics.record_belief(...)`) |
| `engine.retrieve_context(step=, text=, mentions=, pov_entity_ids=)` | `timeline.retrieve_context(step, RetrievalQuery(text=, mentions=, pov=POVSpec.single(...)))` |
| `engine.commit_step(...)` | `timeline.commit_step(...)` |
| `engine.apply_delta(...)` | `timeline.commit_step(..., record_checkpoint=False)` |
| `engine.branch(..., switch=True)` / `engine.checkout(...)` | `timeline.branch(...)` / `world.branch(...)` returning an immutable `Timeline` handle (no global active timeline) |
| `engine.session()` / `engine.use_timeline()` | `world.timeline(timeline_id)` immutable handles |
| `engine.step_transaction()` + `tx.extract_and_commit` / `tx.harvest_voice` / `tx.to_trace_dict()` | `timeline.step()` + `canonarc.workflows.StepRunner` (`extract_delta`, `run_step`) and `StepTrace` |
| `engine.plan_resume(...)`, `is_step_committed`, `last_committed_step` | `timeline.checkpoints.plan_resume(...)`, `.is_committed(...)`, `.last_step()` |
| `engine.consolidate_episodes(...)` / `consolidate_episodes_auto(...)` | `timeline.episodes.consolidate(...)` / `timeline.episodes.consolidate_auto(...)` / `.consolidate_chapter(...)` |
| `EpisodeRecord` in write payloads | `EpisodeInput` (the engine assigns `timeline_id` and `step`; the repository assigns `seq`) |
| `EntityRecord` in write payloads | `EntityInput` (write-side base class; `EntityRecord` adds read-side trajectory fields) |

---

## 2. Policies, Presets & Prompt Adapters Mapping

| Pre-refactor API | Current Layered Equivalent |
| :--- | :--- |
| `SchemaPolicy` | `WorldPolicy` (with `graph`, `voice`, `episodic`, `text`, `fuzzy_guard`) |
| `DEFAULT_SCHEMA_POLICY` | `DEFAULT_WORLD_POLICY` (`canonarc.policy`, re-exported from `canonarc.presets`) |
| `DomainPreset` protocol | `PromptAdapter` protocol (`ContextRenderer.render` + extraction methods) |
| `InteractiveFictionPreset` | `InteractiveFictionAdapter` (+ `interactive_fiction_config()`) |
| `TranslationPreset` | `TranslationAdapter` (+ `translation_config()`) |
| `SimulationPreset` | `SimulationAdapter` (+ `simulation_config()`) |
| `ConversationalPreset` | `ConversationalAdapter` (+ `conversational_config()`) |
| `NarrativeToMPreset` | `NarrativeToMAdapter` (+ `narrative_tom_config()`) |
| `preset.policy` attribute | Adapters own **no** policy; pass `policy=` to `World(...)` |
| `engine.format_context(ctx)` / `preset.format_prompt_context(ctx)` | `adapter.render(ctx)` |
| `SchemaPolicy(profile=TierProfile.STATE_ONLY)` | `WorldPolicy.state_only()` (or `WorldPolicy(graph=GraphPolicy(profile=TierProfile.STATE_ONLY))`) |
| `SchemaPolicy.lexicon_only()` / `.state_only()` | `WorldPolicy.lexicon_only()` / `WorldPolicy.state_only()` |
| `SchemaPolicy.with_tiers(...)` | `WorldPolicy(graph=GraphPolicy.with_tiers((1, 2, 3, 4, 5)))` |
| `TierProfile` on top-level policy | `TierProfile` in `canonarc.policy`, now the `profile` field of `GraphPolicy` |
| `hard_filter_keys`, `soft_boost_weights`, `fallback_on_empty_hard_filter`, `addressee_boost`, `quality_weight` on `SchemaPolicy` | `VoicePolicy` (`WorldPolicy.voice`) |
| `edge_layer_order`, `facade_relation` on `SchemaPolicy` | `GraphPolicy` (`WorldPolicy.graph`) |
| `episodic_policy=EpisodicScoringPolicy(...)` | `episodic=EpisodicPolicy(scoring=EpisodicScoringPolicy(...))` |
| `TranslationPreset(policy=SchemaPolicy.lexicon_only())` | `World(..., policy=WorldPolicy.lexicon_only())` **plus** `TranslationAdapter(lexicon_only=True)` |

> [!IMPORTANT]
> **Tier profile vs. `TranslationAdapter` rendering:** Tier profiles are enforced by `WorldPolicy`; `TranslationAdapter(lexicon_only=True)` is strictly a rendering flag. When running a translation `World` in `LEXICON_ONLY` mode, set both — `World` never inspects or mutates the adapter.

---

## 3. Layer 3 Toolkits Mapping

| Pre-refactor API | Current Layered Equivalent |
| :--- | :--- |
| `engine.build_extraction_messages(...)` / `normalize_delta(...)` | `canonarc.workflows.extraction.build_extraction_messages_for_timeline(...)` / `normalize_delta_for_timeline(...)` |
| `extract_and_commit()` | `StepRunner.run_step(...)` or `timeline.commit_step(...)` |
| `engine.bootstrap_bible` / `export_bible` / `sync_bible(...)` | `BibleService(timeline).bootstrap(...)` / `.export(...)` / `.sync(...)` (or module functions in `canonarc.bible` taking a `Timeline`) |
| `engine.audit_*` / `find_duplicate_candidates` | `VerificationService(timeline)` (or `run_verify_*` / `find_duplicate_candidates` in `canonarc.verify`) |
| `LLMEpisodeConsolidator` in `canonarc.episodic` | `canonarc.workflows.LLMEpisodeConsolidator` |
| `LLMVoiceQualityScorer` / `LLMInflectionGenerator` | `canonarc.workflows.LLMVoiceQualityScorer` / `canonarc.workflows.inflection.LLMInflectionGenerator` |
| Conversational recap & cohort helpers on preset | `canonarc.tom` (`ToMService`, `link_recap_or_overhearing`, `get_presence_segments`, `get_absence_intervals`, `get_segment_cohort`) |

---

## 4. Layer 3 Consolidation & `counterarc` Extraction

The game-theory/social-deduction stack has been removed from the core package
and the remaining tools have been consolidated into two Layer 3 packages. The
extracted files live in the separate `counterarc` project.

| Previous (`0.3`) API | Current Equivalent |
| :--- | :--- |
| `canonarc.analysis` (presence, recap, inference, contradictions) | `canonarc.tom` (`ToMService` and module-level helpers) |
| `canonarc.analysis.contradictions` (`StatedCommitment`, say-vs-do / stance reversal) | `canonarc.tom.ContradictionDetector` over `CommitmentRecord` / `ObservedBehavior` / `ContradictionRecord` |
| `JointAssignmentSpace` | `canonarc.tom.ConstraintSpace` |
| `DualEpistemicSpace`, `RoundEvidenceAccumulator` | Removed from `canonarc` (moved to `counterarc`) |
| `canonarc.audit` (`AuditReport`, `DraftAuditTrace`, `audit_reports`, `auditor=`, `audit_draft=True`) | `canonarc.verify` (`VerificationScorecard`, `DraftVerificationTrace`, `verification_traces`, `verifier=`, `verify_draft=True`) |
| `SocialDeductionAdapter`, `social_deduction_config`, `PhaseDigestConsolidator`, `CanonicalSpeechActParser` | Removed from `canonarc` (moved to `counterarc`) |
| `Timeline.overlay()` for full POV/voice/epistemic rollouts | `timeline.speculate()` (`SpeculativeTimeline`: `promote()`, `persist()`, `discard()`, nested speculation); `SnapshotOverlay` remains for lightweight read-only snapshots |
| Single-observer `epistemics.diff(observer_a, observer_b)` | `epistemics.diff(...)` also accepts `POVSpec` (`single`, `nested`, `public`, `reader`) or `"omniscient"` |
| No trajectory-wide gap tracing | `timeline.epistemics.trace_gaps(...)` / `canonarc trace-gaps` |

---

## 5. Clean Layered Decomposition & Shim Removal (`v0.4.0`)

`v0.4.0` completes the clean layered decomposition and removes all legacy compatibility shims:

| Removed / Changed Shim | `0.4.0` Replacement |
| :--- | :--- |
| `canonarc.resolver`, `canonarc.inflections`, `canonarc.normalization`, `canonarc.alias_index`, `canonarc.lexicon` | Unified `canonarc.lexical` package |
| `canonarc.observability.CoLocationObservabilityPolicy` | `canonarc.epistemics.CoLocationObservabilityPolicy` (`canonarc.observability` stays Layer 0 with `ObservabilityPolicy` + `ExplicitWitnessPolicy`) |
| `VerificationScorecard.summary()` / `.format_repair_instructions()` | Pure formatting helpers `format_scorecard_summary(scorecard)` / `format_repair_instructions(scorecard)` in `canonarc.verify` |
| `timeline.episodes.query(participants=..., predicate=..., ...)` flat kwargs | `timeline.episodes.query(cutoff_step=..., query=EpisodeQuery(...))` |
| `JointAssignmentSpace` alias | `canonarc.tom.ConstraintSpace` |
| `ToMService.record_constraint_edges(...)` | `ToMService.apply_constraint_space(...)` |
| `canonarc.presets.intent_adapter` shim | Import directly from `canonarc.workflows.intent` (or `canonarc.presets`) |
| `WatermarkedGraphRepo`, `MutationStepIndex`, `RevisionStampedStore`, `assert_can_rollback` | Required methods on `StorageBackend` / `EpistemicRepo` / `TimelineRepo` (`check_rollback_conflicts`, `resolve_watermarked_graph`, `revision_stamp`, `list_mutation_steps`) |
| Mutable `EntityRecord`, `AliasRecord`, `DirectedEdgeRecord`, `EpisodeRecord`, `ResolvedBelief` | All five read-side records are frozen (`ConfigDict(frozen=True)`); use `.model_copy(update=...)` when deriving copies |
| `PrefixSupport.order` / `PrefixSupportTrace.entries` duplicate properties | Use `PrefixSupport.belief_order` / `PrefixSupportTrace.prefixes` |
| `canonarc.store.records.commitment_is_active_at` | `CommitmentRecord.is_active_at(step)` |
| `VoiceBank.rank_exemplars_for_targets` tuple targets | Frozen `VoiceTarget` from `canonarc.voice` |
| `canonarc.cli` single module | `canonarc.cli` package (`canonarc.cli:main`) with clean `CLIError` / `ValueError` exit handling |
