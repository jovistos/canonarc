# Troubleshooting, Exceptions & Common Pitfalls

> **Purpose:** Fast diagnosis for runtime exceptions, unexpected retrieval/POV results, embedder mismatches, and LLM extraction failure modes.

---

## 1. Core Exceptions Reference

| Exception | Module | When It Is Raised | How to Resolve |
| :--- | :--- | :--- | :--- |
| **`TimelineBranchConflictError`** | `canonarc.store` | 1. Calling `timeline.rollback_to(step)` when a child timeline has `fork_step > step`.<br/>2. Calling `timeline.episodes.consolidate*()` when a child timeline forked after the compacted episodes.<br/>3. Calling `world.delete_timeline(id)` on a branch with children (`cascade=False`).<br/>4. Calling `plan_resume(..., apply_rollback=True)` on a branch whose rollback watermark falls below its own `fork_step`. | Delete/prune child branches first (`world.delete_timeline(child, cascade=True)`), or pass `force=True` where supported. For case #4, `force=True` intentionally does **not** bypass the own-branch lineage guard — roll back or re-fork the parent timeline instead. |
| **`EmbedderMismatchError`** | `canonarc.embedders` | Opening an existing SQLite store with a different embedder ID or vector dimension when `WorldPolicy(on_embedder_mismatch="raise")` is set. | Reopen with the original embedder, switch to `on_embedder_mismatch="reindex"` to migrate automatically on startup, or call `world.reindex_embeddings(batch_size=128)` manually. |
| **`ValueError`** | stdlib | • `world.timeline("missing")` on a non-existent timeline ID.<br/>• `world.delete_timeline("main")` (primary timeline cannot be deleted).<br/>• `GraphPolicy(enabled_tiers=...)` omitting Tier 1 or containing invalid tier numbers.<br/>• `StepRunner.extract_delta()` when Tier 3 is active and no `extractor` was provided.<br/>• `EpistemicUpdate` violating scope exclusivity (e.g., `scope="group"` with `observer_chain` set). | Check the error message; create branches via `timeline.branch(...)` before accessing them, and ensure Tier 1 is always in `enabled_tiers`. |
| **`NotImplementedError`** | stdlib | Calling `timeline.export_snapshot()` or `world.reindex_embeddings()` on a custom `StorageBackend` that does not implement `SnapshotExportableRepo` / `ReindexableRepo`. | Implement the optional capability protocol on your custom backend, or use the built-in `SQLiteStore`. |

---

## 2. Symptom → Cause → Fix Table

### Retrieval & Scene Partitioning

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| **`ctx.entities` is empty** even though entities exist in SQLite. | 1. Entities were committed at `step`, and `retrieve_context(step)` defaults to `inclusive=False` (`cutoff_step = step - 1`).<br/>2. None of the entity names/aliases appeared in `query.text` or `query.mentions`, and `fallback_on_empty_mentions="pov_only"` (default) has no POV set. | Pass `step + 1` (or `inclusive=True` to inspect post-commit state), pass `mentions=(...)`, or set `fallback_on_empty_mentions="all"` for full inspection. |
| **Pronoun-heavy chunk misses characters** named in the previous chunk. | `DefaultLexicalResolver` only scans `query.text` unless `prev_text` is supplied. | Pass `RetrievalQuery(text=chunk, prev_text=prev_chunk)` to activate the sliding-window halo (triggers when `< 2` characters match in `text`). |
| **Entity appears in `ctx.related_entities` instead of `ctx.entities`.** | The entity is a 1-hop neighbor connected by an edge to a scene character, not mentioned in `text` and not sharing `location_id`. | Expected by design (Tier 4 scene partitioning). Include the entity in `mentions`, set its `location_id` to the active room, or set `include_background_edges=True` on your adapter if you want off-screen ties rendered. |

### Epistemics & POV Projection

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| **Under `epistemic_default="closed"`, a character disappears** even after piercing their disguise. | Piercing a `target_type="alias"` belief reveals the true identity, but under `"closed"` mode the underlying entity still requires an active `target_type="entity"` belief to be visible. | Record an `entity` belief (or common-knowledge watermark) for that observer, or use `epistemic_default="open"` if entities are visible by default. |
| **Testimony-only episode is missing from POV context.** | `EpisodicScoringPolicy.testimony_without_summary` defaults to `"omit"` to prevent verbatim ground-truth leakage when `source="testimony"` has `believed_payload=None`. | Provide `believed_payload={"summary": "..."}` on testimony updates, or explicitly configure `testimony_without_summary="stub"` (non-leaking placeholder) or `"verbatim"`. |
| **`AttributeError` reading `ctx.episode_gaps` or `ctx.episode_awareness`.** | Orientation metadata lives on the discriminated `ctx.view` union (`POVView` vs. `OmniscientView`), not directly on `StepContext`. | Check `if ctx.is_pov:` (or `isinstance(ctx.view, POVView)`) and read `ctx.view.episode_gaps` / `ctx.view.episode_provenance`; for omniscient contexts read `ctx.view.episode_awareness`. |
| **A character's `private_state` is `{}`.** | `private_state` is stripped for all observers except a 1st-order self-observer (`POVSpec.single(char_id)`). Higher-order chains and `POVSpec.multi(..., mode="all")` always redact `private_state`. | Expected anti-metagaming behavior. Query with `POVSpec.single(char_id)` (or omniscient mode for GM/debugging). |

### Voice Bank & Tier Profiles

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| **`timeline.voice.harvest()` or `harvest_utterance()` returns zero exemplars.** | 1. Tier 5 is disabled in `WorldPolicy.graph` (e.g., `state_only()` or `narrative_tom_config()`).<br/>2. Dialogue lines are shorter than `VoicePolicy.min_words` (default `12` units) or below `min_distinctiveness=0.40`.<br/>3. Candidate lexical similarity exceeded `VoicePolicy.max_similarity` against an existing exemplar for that speaker.<br/>4. Speaker could not be attributed in the surrounding window (`require_speaker=True` on `harvest()`). | Attach a `BaseEngineHooks` subclass overriding `on_gate_rejected(stage, text, reason, metadata)` to see exact Gate 1 (word count, distinctiveness, similarity, unresolved speaker) and Gate 2 rejection reasons. Pass `prev_text`/`next_text` to widen speaker attribution windows, or use `harvest_utterance()` for already-attributed speech. |
| **`TranslationAdapter` still renders moods/edges after setting `WorldPolicy.lexicon_only()`.** | `WorldPolicy` and `PromptAdapter` are decoupled; `World` never mutates adapters. | Set both `World(..., policy=WorldPolicy.lexicon_only())` **and** `TranslationAdapter(lexicon_only=True)`. |
| **Inline HTML/markup quotes (`class="foo"`) harvested as dialogue.** | `TextPolicy.ignore_patterns` is empty by default. | Configure `WorldPolicy(text=TextPolicy(ignore_patterns=COMMON_MARKUP_PATTERNS))`. |

### Time Travel, Checkpoints & Consolidation

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| **Flashback overwrote a character's present-day mood.** | `StepDelta(is_flashback=True)` was not set on the flashback commit. | Set `is_flashback=True` on flashback deltas (and prompt your extractor to emit it); existing entity states and edges will be protected while new entities and episodes still commit. |
| **`world.diff_timelines(tl_a, tl_b, at_step=10)` fails with a type/lookup error.** | `diff_timelines()` takes timeline **IDs** (`str`), not `Timeline` handle objects. | Pass `world.diff_timelines(tl_a.timeline_id, tl_b.timeline_id, at_step=10)`. |
| **`plan_resume()` invalidates all steps after Step 3 even though Steps 4–10 have unchanged hashes.** | In causal mode (default for `STATE_ONLY` and `FULL`), any change at Step 3 causally invalidates all downstream steps. | Expected for stateful pipelines. If your pipeline is strictly independent per chunk (e.g., glossary-only), use `WorldPolicy.lexicon_only()` or pass `causal=False`. |
| **Consolidation skipped episodes you expected to compact.** | Episodes had `salience > max_salience` (default `4.0`), were pinned by an active `caused_by_episode_id` (`preserve_provenance=True`), or carried a `"deceived"` belief (`preserve_deceived=True`). | Check eligibility first with `tl.episodes.count_consolidatable(...)` and tune `ConsolidationConfig`. |

---

## 3. Production LLM Extraction Failure Modes

Benchmarks across 3K–12K synthetic stories ([Benchmarks](benchmarks.md)) highlight four recurring LLM failure modes and their built-in mitigations:

1. **Epistemic witness leaks (absent characters added to `witnesses`):**
   - *Mitigation:* Use `CoLocationObservabilityPolicy` for spatial worlds, or run `VerificationService` / check `epistemic_leak_count` in evaluation suites.
2. **Mid-book entity splitting (off-screen minor character returns under a new epithet):**
   - *Mitigation:* Pass `known_entity_scope="characters_compact"` (or `"all_compact"`) to `StepRunner.extract_delta()` / `build_extraction_messages_for_timeline()`, enable `FuzzyEntityGuardConfig(max_edit_distance=2)`, and run periodic `canonarc duplicates` + `canonarc merge`.
3. **Long-horizon state/mood drift across 18+ chapters:**
   - *Mitigation:* Keep `timeline.step(..., rerun_clean=True)`, compact old low-salience beats with `consolidate_chapter()`, and use `CachedDeltaExtractor` + `plan_resume()` so you can re-extract from any single bad chapter cleanly.
4. **High token costs, vocabulary drift, or schema confusion on small local models (7B–14B):**
   - *Mitigation:* Prune unused schema fields via `ExtractionConfig(schema=ExtractionSchemaOptions(include_flashbacks=False, include_hierarchy=False, ...))` (see `DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS` for a minimal template), and enable the causal vocabulary registry via `ExtractionConfig(vocabulary=VocabularyConfig(mode="reuse_or_mint"))` (or `mode="fixed"` with seed tokens for strict schema `enum` constraints).

---

**Next Steps:** [Documentation Hub](index.md) · [Verification & Entity Hygiene](auditing-and-entity-hygiene.md) · [Benchmarks](benchmarks.md)
