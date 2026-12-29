[← Previous: Chapter 12](ch12-engineering-and-evaluating-at-scale.md) | [Book Home](index.md)

---

# Appendices (Complete Reference & Solutions — Chapters 1–12)

Master reference tables, interdisciplinary glossary, further reading, and full collapsible solutions for all 60 Tier A & Tier B exercises across **Chapters 1–12**.

---

## Appendix A: Summary of Conceptual Laws & Visual Legend

### All 20 Conceptual Laws (Chapters 1–12)

| Law | Chapter | Plain-English Invariant |
| :--- | :-: | :--- |
| **Law 1.1 — The No-Spoiler Cutoff** | [Ch. 1](ch01-stories-are-not-chat-logs.md#12-conceptual-foundations-the-two-clocks-of-every-story) | Context retrieval at Step $N$ defaults to `inclusive=False`, reading strictly `< N` so future revelations never leak backward. Pass `inclusive=True` only for post-commit inspection. |
| **Law 2.1 — Longest-Span Word-Boundary Priority** | [Ch. 2](ch02-identity-archetypes-and-mentions.md#22-conceptual-foundations-things-vs-names) | Surface phrases are matched longest-phrase-first on word boundaries (relaxed for CJK), preventing substring collisions (`"Art"` inside `"Artifact"`) and phrase shadowing (`"wizard"` vs. `"the old wizard"`). |
| **Law 3.1 — The 1-Hop Scene Boundary** | [Ch. 3](ch03-asymmetric-social-multigraph.md#32-conceptual-foundations-direction-masks-and-scene-boundaries) | Edges with both endpoints on-stage go into `ctx.active_edges`; edges reaching an off-screen neighbor go into `ctx.background_edges` (and that neighbor into `ctx.related_entities`); 2+-hop nodes are excluded. |
| **Law 4.1 — Causal Provenance Pinning** | [Ch. 4](ch04-change-events-and-causality.md#42-conceptual-foundations-speedometers-dashcams-and-flashback-shields) | Whenever an active scene entity or edge carries `caused_by_episode_id`, that triggering episode is automatically pinned into `ctx.episodes` so the storyteller knows *why* the current state holds. |
| **Law 5.1 — Fork Isolation & Zero-Copy Inheritance** | [Ch. 5](ch05-branching-realities-and-counterfactual-time.md#52-conceptual-foundations-tree-trunks-bookmarks-and-safe-rollbacks) | A child branch forked at `at_step = F` inherits all ancestor history at `step <= F` without copying data, shadows ancestor writes at `<= F`, and never sees ancestor writes at `step > F`. |
| **Law 5.2 — Branch-Safe Rollback** | [Ch. 5](ch05-branching-realities-and-counterfactual-time.md#52-conceptual-foundations-tree-trunks-bookmarks-and-safe-rollbacks) | `rollback_to(S)` atomically deletes every record owned by that timeline at `step > S`, and raises `TimelineBranchConflictError` if a direct child forked at `fork_step > S`. |
| **Law 6.1 — Anti-Metagaming Causal Redaction** | [Ch. 6](ch06-epistemic-logic-1-knowledge-and-stale-worlds.md#62-conceptual-foundations-vr-headsets-open-vs-closed-worlds-and-photo-bookmarks) | Under `POVSpec.single(X)`, observer `X` sees only `X`'s own `private_state`, recalls only episodes visible to `X`, and has `caused_by_episode_id` and `reason` stripped when the causing episode is unseen by `X`. |
| **Law 6.2 — Zero-Duplication Stale Watermarks** | [Ch. 6](ch06-epistemic-logic-1-knowledge-and-stale-worlds.md#62-conceptual-foundations-vr-headsets-open-vs-closed-worlds-and-photo-bookmarks) | An observation watermarked at `as_of_step = K` projects the entity or edge as it existed at Step `K` (`truth_status = "stale"` after later ground-truth changes) with zero duplicated state payloads. |
| **Law 7.1 — Disguise & Facade Shielding** | [Ch. 7](ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md#72-conceptual-foundations-masks-locked-safes-campfires-and-nested-minds) | Unpierced `"disguise"` aliases project as `masked:<id>` (`persona_name`) with real identity, attributes, and `stance` edges stripped; outward `facade` edges conceal private `stance` edges from non-self observers. |
| **Law 7.2 — Deceived-POV Vector Isolation** | [Ch. 7](ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md#72-conceptual-foundations-masks-locked-safes-campfires-and-nested-minds) | Overridden episode beliefs (`believed_payload`) substitute both summary text and `believed_embedding` **before** ranking, guaranteeing zero ground-truth leakage even under adversarial queries. |
| **Law 8.1 — Causal Dominance & Salience-Resistant Decay** | [Ch. 8](ch08-remembering-what-matters-salience-and-consolidation.md#82-conceptual-foundations-flashbulb-memories-4-pillars-and-sleep-consolidation) | Causal provenance pins (`+1.00`) dominate episodic retrieval so active causes are never crowded out, while high-salience plot events decay up to 10× slower than low-salience beats. |
| **Law 8.2 — Safe Memory Consolidation** | [Ch. 8](ch08-remembering-what-matters-salience-and-consolidation.md#82-conceptual-foundations-flashbulb-memories-4-pillars-and-sleep-consolidation) | Consolidation compacts only older low-salience episodes (`<= max_salience`), automatically preserving active causal pins, active deceived beliefs, and child-branch history while anchoring the summary at the last compacted step. |
| **Law 9.1 — Two-Stage Anti-Drift Gating** | [Ch. 9](ch09-character-voice-and-anti-drift-gates.md#92-conceptual-foundations-the-two-bouncers-and-per-dyad-voice-switching) | Dialogue enters Tier 5 only after clearing both deterministic length/vocabulary-richness bounds (Gate 1) and the quality threshold (Gate 2). |
| **Law 9.2 — Per-Dyad Hard Register Cascade** | [Ch. 9](ch09-character-voice-and-anti-drift-gates.md#92-conceptual-foundations-the-two-bouncers-and-per-dyad-voice-switching) | Voice retrieval enforces `hard_filter_keys` (`register`) per co-present `(speaker, addressee)` dyad before similarity ranking, deals anchors Round-Robin across listeners, and restricts `masked:<id>` speakers strictly to outward `facade` edges. |
| **Law 10.1 — Transactional Atomicity & Single-Pass Retrieval** | [Ch. 10](ch10-closing-the-neuro-symbolic-loop.md#102-conceptual-foundations-the-bank-vault-two-loops-six-lenses-situated-intent-and-vocabulary-control) | Any unhandled exception inside `with timeline.step(...) as tx:` aborts cleanly without modifying storage; live generation uses `with timeline.step()` to retrieve once, while `StepRunner.run_step()` ingests pre-existing text in one pass. |
| **Law 10.2 — Adapter/Policy Orthogonality & Tier Pruning** | [Ch. 10](ch10-closing-the-neuro-symbolic-loop.md#102-conceptual-foundations-the-bank-vault-two-loops-six-lenses-situated-intent-and-vocabulary-control) | `PromptAdapter`s format `StepContext` without owning world policy; `WorldPolicy` (`TierProfile`) controls active tiers and automatically prunes disabled tiers from extraction prompts and schemas. |
| **Law 11.1 — Single-Pass Lineage & Trajectory Resolution** | [Ch. 11](ch11-under-the-hood-storage-and-recursive-sql.md#112-conceptual-foundations-one-backpack-nine-tables-and-one-recursive-query) | Ancestral `fork_step` clamping, same-step `depth` deduplication, and `LEAD()` window functions resolve active state, `prior_state`, `prior_step`, and `revision_count` in one SQL pass with zero copied ancestor data. |
| **Law 11.2 — Causal Prefix Invalidation (`plan_resume`)** | [Ch. 11](ch11-under-the-hood-storage-and-recursive-sql.md#112-conceptual-foundations-one-backpack-nine-tables-and-one-recursive-query) | Because narrative state is causally cumulative, changing the `content_hash` (or required metadata) at Step $K$ invalidates Step $K$ and every committed step $> K$ along that timeline while preserving Steps $< K$ as reusable. |
| **Law 12.1 — Pre-Commit Deterministic Verification** | [Ch. 12](ch12-engineering-and-evaluating-at-scale.md#122-conceptual-foundations-showrunner-binders-prose-type-checkers--graph-hygiene) | Pure deterministic verification rules (`verify_draft`) evaluate candidate outputs against `tx.context` *before* staging, preventing exonym leaks, broken placeholders, and unexplained register flips from ever entering persistent history. |
| **Law 12.2 — Atomic Referential Merge Integrity** | [Ch. 12](ch12-engineering-and-evaluating-at-scale.md#122-conceptual-foundations-showrunner-binders-prose-type-checkers--graph-hygiene) | `timeline.entities.merge(duplicate_id, canonical_id)` atomically migrates aliases, attributes, directed edges, voice exemplars, episode participants/witnesses, and `epistemic_states` in one transaction while tombstoning the duplicate. |

### Visual Diagram Legend
- **Solid arrows (`-->`)**: Causal progression, directed relationships (`stance`, `kinship`), or provenance links (`caused_by_episode_id`).
- **Dashed arrows (`-.->`)**: Outward performed masks (`facade`) or guarded/skipped mutations (such as the `is_flashback=True` shield).

---

## Appendix B: Progressive API Unlock Map

Every `canonarc` primitive is introduced strictly when its conceptual need arises:

| Chapter | Unlocked Primitives | Primary Role |
| :-: | :--- | :--- |
| **[Chapter 1](ch01-stories-are-not-chat-logs.md)** | `World`, `Timeline` (`world.timeline`), `StepCoordinates`, `RetrievalQuery(inclusive=...)`, `timeline.commit_step()`, `timeline.retrieve_context()`, `timeline.info()`, `timeline.clone()` | World container, concurrency-safe timeline handles, discrete causal clock (`step`), and narrative coordinates (`story_time`). |
| **[Chapter 2](ch02-identity-archetypes-and-mentions.md)** | `EntityInput`, `AliasRecord`, `timeline.entities.register()`, `timeline.entities.seed()`, `RetrievalQuery(text=..., mentions=..., fallback_on_empty_mentions=...)`, `StepContext.entities`, `StepContext.resolved_mentions` | Immutable archetypes/exonyms (Tier 1), typed aliases/inflections (Tier 4), and lexical mention resolution. |
| **[Chapter 3](ch03-asymmetric-social-multigraph.md)** | `EdgeDelta`, `DirectedEdgeRecord`, `StepDelta(edges=[...])`, `RetrievalQuery(edge_types=..., location_id=...)`, `StepContext.active_edges`, `StepContext.background_edges`, `StepContext.related_entities` | Directed asymmetric multigraph edges (`stance`, `facade`, `kinship`), T–V register, co-location pull, and 1-hop scene partitioning. |
| **[Chapter 4](ch04-change-events-and-causality.md)** | `EntityDelta` (`merge_state`, `remove`), `EpisodeInput`, `EpisodeRecord`, `StepDelta` (`entities`, `episodes`, `is_flashback`, `story_time`), `prior_state`/`prior_step`/`revision_count`, `caused_by_episode_id`, `reason`, `timeline.get_history()` | Rolling state deltas, windowed emotional trajectories, N-ary plot events (Tier 6), causal pinning, tombstones, and flashback protection. |
| **[Chapter 5](ch05-branching-realities-and-counterfactual-time.md)** | `timeline.branch()` / `world.branch()`, `timeline.ephemeral_branch()`, `timeline.overlay()` (`SnapshotOverlay`), `commit_step(..., skip_embeddings=True)`, `RetrievalQuery(skip_semantic_scoring=True)`, `timeline.rollback_to()`, `TimelineBranchConflictError`, `world.list_timelines()`, `world.delete_timeline()`, `world.diff_timelines()` (`TimelineDiff`), `timeline.export_snapshot()` | Zero-copy Copy-on-Write branching, temporary zero-embedder lookahead branches, zero-SQL in-memory overlays, branch-safe `<1ms` rollback, counterfactual diffs, and flattened portable save-slot files. |
| **[Chapter 6](ch06-epistemic-logic-1-knowledge-and-stale-worlds.md)** | `POVSpec.single()`, `private_state`, `StepContext.is_pov`, `WorldPolicy(epistemic_default=...)`, `timeline.epistemics.record_belief(..., as_of_step=...)`, `timeline.epistemics.resolve_pov()`, `WorldPlugins(observability=CoLocationObservabilityPolicy(...))` | First-order point-of-view projection, private thoughts, anti-metagaming causal redaction, open vs. closed defaults, and automatic Sally–Anne stale watermarks. |
| **[Chapter 7](ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md)** | `AliasRecord(kind="disguise", persona_name=...)`, `timeline.epistemics.record_common_knowledge()`, `believed_payload`/`is_deceptive`/`status`, `propagate_episode_awareness()`, `record_presumed_observation()`, `trace_prefixes()` (`PrefixSupportTrace`), `POVSpec.nested()`, `POVSpec.multi()`, `timeline.epistemics.diff()`, `ToMService`, `get_presence_segments()`, `get_absence_intervals()`, `get_segment_cohort()`, `detect_joining_participants()`, `link_recap_or_overhearing()`, `ConstraintSpace`, `SubsetCountConstraint`, `infer_actor_goals()`, `revise_edge_credence()`, `CommitmentRecord`, `ContradictionDetector` | Scoped disguises (`masked:<id>`), facade shielding, deceived-POV vector isolation, $O(N)$ common knowledge, Order-2 witness/informer awareness, per-prefix support tracing, nested/multi POV, subjective vs. omniscient diffs, presence cohorts, automated recap linking, constraint-space inference, abductive goal inversion, and commitment/facade contradiction detection. |
| **[Chapter 8](ch08-remembering-what-matters-salience-and-consolidation.md)** | `EpisodicPolicy`, `EpisodicScoringPolicy`, `ConsolidationConfig`, `timeline.episodes` (`query`, `count_consolidatable`, `consolidate`, `consolidate_auto`, `consolidate_chapter`), `Heuristic/CallableEpisodeConsolidator`, `OfflineNgramEmbedder`, `CallableEmbedder`, `EmbedderMismatchError`, `world.reindex_embeddings()` | 4-pillar salience-modulated episodic retrieval, structured episode analytics, safe chapter compaction, and embedder migration. |
| **[Chapter 9](ch09-character-voice-and-anti-drift-gates.md)** | `VoiceExemplar`, `VoicePolicy` (`max_similarity`, `enforce_gate1_on_commit`), `IngestionGate` (`text_similarity`, `evaluate_utterance`), `VoiceBank`, `Heuristic/CallableVoiceQualityScorer`, `VoiceScoreResult`, `timeline.voice.harvest()`, `timeline.voice.harvest_utterance()`, `timeline.voice.index()`, `RetrievalQuery(top_k_voice=..., voice_constraints=..., voice_speakers=..., skip_semantic_scoring=...)` | Two-stage anti-drift dialogue gating (composite distinctiveness + similarity deduplication + quality scoring), direct utterance harvesting, and per-dyad Round-Robin voice resolution. |
| **[Chapter 10](ch10-closing-the-neuro-symbolic-loop.md)** | `timeline.step()` (`StepTransaction`), `StepRunner` (`prepare_turn`, `extract_delta`, `run_step`), `StepTrace`, `SituatedDigest`, `SituatedIntent`, `LLMIntentSynthesizer`, `apply_intent_to_context()`, `Callable/OpenAICompatible/CachedDeltaExtractor`, all 6 `PromptAdapter`s (incl. `SituatedPromptAdapter` & `ConversationalAdapter(deduplicate_voice_against_episodes=...)`) & `*_config` factories, `TierProfile`, `GraphPolicy.with_tiers()`, `ExtractionConfig`, `VocabularyConfig` | Atomic step transactions, pre-generation Situated Intent Synthesis, single-pass live vs. ingestion LLM loops, surface-name normalization, domain prompt views, tier schema pruning, and the causal vocabulary registry. |
| **[Chapter 11](ch11-under-the-hood-storage-and-recursive-sql.md)** | `StorageBackend`, `SQLiteStore`, `EpisodeQuery`, `timeline.checkpoints` (`get`, `is_committed`, `last_step`, `list_all`, `plan_resume()`), `BaseEngineHooks` / `EngineHooks`, `WorldPlugins(hooks=...)` | Pluggable 7-repo storage, SQLite Schema v3 & recursive lineage CTE, FTS5 pre-filtering, resumable crash/edit checkpoints, and telemetry hooks. |
| **[Chapter 12](ch12-engineering-and-evaluating-at-scale.md)** | `BibleService`, `BibleSection`, `BibleConflict`, `VerificationService` (14 rules: 9 default incl. `DeterministicPOVLeakRule`, `VoiceTargetAlignmentRule`, `LedgerFactConsistencyRule`, `CommitmentContinuityRule` + 5 opt-in incl. `ObserverInferenceProbeRule`, plus `CallableVerificationRule`), `TextPolicy`, `TextProcessor`, `CallableInflectionGenerator`, `FuzzyEntityGuardConfig`, `timeline.entities.merge()`, 11-command `canonarc` CLI | Series Bible bootstrap/Excel sync, pre-commit deterministic QA repair loops, offset-preserving text masking, 3-layer entity hygiene, CLI save debugging, and scientific evaluation. |

---

## Appendix C: Interdisciplinary Glossary & Further Reading

### Glossary (Complete — Chapters 1–12)

| Term | Plain-English Definition | `canonarc` Equivalent |
| :--- | :--- | :--- |
| **Abductive Goal Inversion** | Reasoning backward from observed actions and attributed beliefs to infer an actor's hidden goals or roles strictly from an observer's POV. | `infer_actor_goals()` / `ConstraintSpace` |
| **Analepsis (Flashback)** | A scene revealed later in reading order (`step`) that occurred earlier in-universe (`story_time`). | `StepDelta(is_flashback=True, story_time=...)` |
| **Atomic Entity Merge** | Rewriting every graph revision, alias, edge, voice exemplar, episode, and epistemic belief from a duplicate ID to a canonical ID in one transaction. | `timeline.entities.merge(duplicate_id, canonical_id)` |
| **Causal Prefix Invalidation** | Reusing untouched prefix checkpoints (`< K`) while atomically rolling back Step $K$ and all causally dependent tail steps (`> K`) after an edit. | `timeline.checkpoints.plan_resume(..., apply_rollback=True)` |
| **Causal Provenance** | A pointer from a current state or relationship back to the plot event that caused it. | `caused_by_episode_id` + `reason` |
| **Causal Vocabulary Registry** | Opt-in harvesting and canonicalization of active entity kinds, relation types, episode predicates, and state keys from `step - 1` without mutating the static `system_prompt`. | `ExtractionConfig(vocabulary=VocabularyConfig(...))` |
| **Common Ground** | Facts known by every member of a group who also agree on the same believed value. | `POVSpec.multi([...], mode="all")` |
| **Common Knowledge** | Shared awareness where everyone in a group knows a fact, knows everyone knows it, ad infinitum—stored in $O(N)$ rows. | `record_common_knowledge(group_members=[...])` |
| **Copy-on-Write Lineage** | Forking a branch by recording only a parent pointer + `fork_step` without copying historical records. | `timeline.branch(at_step=..., name=...)` |
| **Coreference** | Recognizing that different surface phrases (*"Merlin"*, *"the old wizard"*) refer to the same underlying entity. | `AliasRecord` + `DefaultLexicalResolver` |
| **Counterfactual Diff** | Comparing two timelines that share a common history up to a fork point to see what diverged. | `world.diff_timelines(a, b, at_step=...)` |
| **Deceived-POV Vector Isolation** | Embedding a character's false cover story separately (`believed_embedding`) and swapping it before ranking so ground truth never leaks. | `record_belief(..., believed_payload=..., is_deceptive=True)` |
| **Dramaturgy (Front/Back Stage)** | Goffman's distinction between private internal attitude and outward social performance. | `relation_type="stance"` vs. `relation_type="facade"` |
| **Episode Consolidation** | Compressing older low-salience episodes into a single chronologically anchored summary while sparing active pins and deceptions. | `timeline.episodes.consolidate_auto()` / `consolidate_chapter()` |
| **Episodic vs. Semantic Memory** | Tulving's distinction between autobiographical events anchored in time/place vs. current factual state. | Tier 6 `EpisodeRecord` vs. Tiers 1–3 `EntityRecord` / `DirectedEdgeRecord` |
| **Exonym / Target Name** | The localized form of a proper name in a target language (e.g., `"Arthur"` $\to$ `"Artur"`). | `base_attributes["target_name"]` |
| ***Fabula* vs. *Syuzhet*** | In-world chronological calendar order vs. the order the storyteller reveals scenes to the audience. | `story_time` vs. `step` |
| **FTS5 Pre-Filtering** | Using SQLite's built-in full-text inverted index to bound episode candidates in SQL before NumPy vector scoring. | `episodes_fts` + `EpisodeQuery(limit=...)` |
| **Fuzzy Entity Guard** | Write-time edit-distance guard that canonicalizes minor extractor typos to existing entity IDs while refusing ambiguous ties. | `WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(...))` |
| **Higher-Order Nested Belief** | Reasoning about what one character believes another character knows ("what Arthur thinks Merlin knows"). | `POVSpec.nested("char_arthur", "char_merlin")` |
| **Markovian Amnesia** | Losing awareness of *how* a state arrived at its current value when state is overwritten in place. | Solved by `prior_state`, `prior_step`, `revision_count` |
| **Masked Persona** | How an unpierced `"disguise"` alias appears to a fooled observer—stripping real identity and `base_attributes`. | `masked:<entity_id>` (`persona_name`) |
| **Morphological Inflection** | Case-ending variants of a proper noun in inflected languages (`"Artur"` $\to$ `"Arturu"`). | `AliasRecord(kind="inflection")` / `CallableInflectionGenerator` |
| **Neuro-Symbolic Loop** | Pairing a fluent neural LLM (prose & extraction) with a deterministic symbolic world engine (temporal, causal & epistemic invariants). | `timeline.step()` + `StepRunner` + `PromptAdapter` |
| **Open-World vs. Closed-World** | Whether unrecorded entities/edges default to visible ground truth (`"open"`) or hidden (`"closed"`). | `WorldPolicy(epistemic_default="open" | "closed")` |
| **Per-Dyad Round-Robin Voice** | Resolving voice register constraints per `(speaker, addressee)` pair and dealing exemplars turn-by-turn across co-present listeners. | `VoiceBank` (`rank_exemplars_for_targets`) |
| **Pre-Commit Deterministic QA** | Zero-LLM rule verification evaluated purely against `tx.context` before staging a delta, generating repair prompts on failure. | `VerificationService.verify_draft()` + `format_repair_instructions(card)` |
| **Recursive Lineage CTE** | Single-pass `WITH RECURSIVE` SQL query climbing ancestor timelines, clamping at `fork_step`, deduplicating same-step shadows, and computing `prior_state` via `LEAD()`. | `SQLiteStore.graph` (Schema v3) |
| **Resolve-on-Write** | Merging deltas into a complete materialized snapshot at commit time for constant-time reads. | `EntityDelta(merge_state=True)` |
| **Root Type-Token Ratio (Root-TTR)** | Guiraud's length-fair vocabulary richness index (`unique_words / sqrt(total_words)`), one weighted component of Gate 1's composite distinctiveness score (`D >= 0.40`). | `IngestionGate` (`min_distinctiveness=0.40`) |
| **Salience-Modulated Decay** | Exponential memory forgetting whose decay rate slows down as emotional importance (`salience`) rises. | `EpisodicScoringPolicy` (`base_decay_rate`, `salience_decay_resistance`) |
| **Sally–Anne / Temporal Watermark** | Holding an observer's outdated belief by pointing to a historical revision step (`truth_status="stale"`). | `record_belief(..., as_of_step=K)` / `CoLocationObservabilityPolicy` |
| **Situated Intent Synthesis** | Optional pre-generation Mind layer converting a character's POV state, causal trajectories, facade splits, and bystander secrecy into behavioral goals and dyadic voice overrides. | `StepRunner.prepare_turn()` / `LLMIntentSynthesizer` / `SituatedPromptAdapter` |
| **Self-Conditioning Voice Drift** | Autoregressive style collapse caused by naively recycling unfiltered past AI dialogue as future exemplars. | Prevented by Gate 1 + Gate 2 (`timeline.voice.harvest()`) |
| **Series Bible Sync** | Bidirectional bootstrapping, CSV/JSON/Markdown export, and SHA-256 change-aware re-import of human-edited cast glossaries. | `BibleService` (`bootstrap`, `export`, `sync_if_changed`) |
| **Signed Feature Hashing** | Deterministic CRC32 n-gram vectorization with `±1` signs canceling collision bias—zero ML runtimes required. | `OfflineNgramEmbedder(dim=128)` |
| **Subjective vs. Omniscient Diff** | Comparing `[A]` vs. `[A, B]` (anti-metagaming character view) vs. `[A]` vs. `[B]` against ground truth (GM view). | `epistemics.diff(..., perspective="subjective" | "omniscient")` |
| **T–V Distinction** | Sociolinguistic contrast between intimate/informal (`ti`, `tu`, `du`) and formal/deferential (`Vi`, `vous`, `Sie`) pronouns. | `EdgeDelta(state={"register": "Vi" | "ti"})` |
| **TierProfile** | Declarative preset (`LEXICON_ONLY`, `STATE_ONLY`, `FULL`, or custom subset) pruning unused tiers from retrieval and LLM schemas. | `WorldPolicy.lexicon_only()` / `GraphPolicy.with_tiers()` |
| **Tombstone** | An append-only deletion marker that hides a record from future steps while preserving pre-deletion history. | `EntityDelta(remove=True)` / `EdgeDelta(remove=True)` |

### Selected Further Reading (Complete)
- **Narratology:** Gérard Genette, *Narrative Discourse: An Essay in Method* (Cornell University Press, 1980).
- **Sociolinguistics & Stylometry:** Roger Brown & Albert Gilman, *"The Pronouns of Power and Solidarity"* (1960); Pierre Guiraud, *Les Caractères Statistiques du Vocabulaire* (1954).
- **Sociology / Dramaturgy:** Erving Goffman, *The Presentation of Self in Everyday Life* (1956).
- **Cognitive Psychology & Memory:** Hermann Ebbinghaus, *Memory* (1885); Endel Tulving (1972); David Premack & Guy Woodruff (1978); Simon Baron-Cohen, Alan M. Leslie & Uta Frith (1985 — Sally–Anne); Daniel Kahneman, *Thinking, Fast and Slow* (2011).
- **Databases, Epistemic Logic, IR & AI Evaluation:** Chris Okasaki, *Purely Functional Data Structures* (1998); Ronald Fagin, Joseph Y. Halpern, Yoram Moses & Moshe Y. Vardi, *Reasoning About Knowledge* (MIT Press, 1995); ISO/IEC 9075 SQL:1999 Recursive CTEs & Analytic Window Functions; Kilian Weinberger et al., *"Feature Hashing for Large Scale Multitask Learning"* (ICML, 2009); Hyunwoo Kim et al., *"FANToM: A Benchmark for Stress-Testing Machine Theory of Mind in Interactions"* (EMNLP, 2023); Ilia Shumailov et al., *"AI Models Collapse When Trained on Recursively Generated Data"* (*Nature*, 2024).

---

## Appendix D: Full Solutions to Exercises (Chapters 1–12)

### Chapter 1 Solutions

<details>
<summary><strong>Solution — Exercise 1.1 (Fabula vs. Syuzhet)</strong></summary>

The four `(step, story_time)` pairs are:
- Chapter 1: `(step=1, story_time="Tuesday night")`
- Chapter 2: `(step=2, story_time="Sunday afternoon")`
- Chapter 3: `(step=3, story_time="Wednesday morning")`
- Chapter 4: `(step=4, story_time="Tuesday afternoon")`

When generating Chapter 3 (`step=3`), the No-Spoiler Cutoff Law (`inclusive=False`) allows only `step < 3`—so **Chapters 1 and 2 are visible**, while **Chapter 4 (`step=4`) is hidden** even though Tuesday afternoon happened *before* Wednesday morning in-world!

</details>

<details>
<summary><strong>Solution — Exercise 1.2 (<code>inclusive=False</code> vs. <code>inclusive=True</code>)</strong></summary>

- **Start of Turn 10 (prompting the AI):** Use `inclusive=False` *(default)* so the AI reads strictly `step < 10` (Turns 0–9) and cannot accidentally see anything already committed at Turn 10 (especially important if re-running Turn 10!).
- **End of Turn 10 (rendering the post-turn HUD card):** Use `inclusive=True` so the HUD reflects the mutations that just committed *at* Turn 10.

</details>

<details>
<summary><strong>Solution — Exercise 1.3 (Concurrency Hazard)</strong></summary>

Suppose Request 1 calls `world.checkout("route_a")`, pauses while waiting on an LLM API response, and during that pause Request 2 calls `world.checkout("route_b")`. When Request 1 wakes up and calls `world.commit_step(...)`, the global active pointer now points to `"route_b"`, silently corrupting Player 2's storyline! Because `world.timeline("route_a")` returns an immutable handle bound strictly to `"route_a"`, Request 1 and Request 2 can never interfere with each other's timeline target.

</details>

<details>
<summary><strong>Solution — Exercise 1.4 (Step Coordinates & Head Tracking)</strong></summary>

```python
from canonarc import RetrievalQuery, StepCoordinates, World

with World(":memory:") as world:
    tl = world.timeline("main")
    for s in (10, 20, 30):
        tl.commit_step(s)

    assert tl.info().head_step == 30

    coords = StepCoordinates(
        story_time="Day 3",
        chapter_id="ch_03",
        scene_id="bridge_crossing",
    )
    ctx = tl.retrieve_context(25, RetrievalQuery(), coordinates=coords)
    assert ctx.step == 25
    assert ctx.story_time == "Day 3"
    assert ctx.chapter_id == "ch_03"
    assert ctx.scene_id == "bridge_crossing"
```

</details>

<details>
<summary><strong>Solution — Exercise 1.5 (Handle Cloning)</strong></summary>

```python
from canonarc import World

with World(":memory:") as world:
    tl_1 = world.timeline("main")
    tl_2 = tl_1.clone()

    assert tl_1 is not tl_2
    assert tl_1.timeline_id == tl_2.timeline_id == "main"

    tl_1.commit_step(1)
    assert tl_2.info().head_step == 1
```

</details>

---

### Chapter 2 Solutions

<details>
<summary><strong>Solution — Exercise 2.1 (Schema Design)</strong></summary>

- *Captain Lyra Vance* $\to$ `EntityInput(entity_id="char_lyra", kind="character", canonical_name="Lyra Vance")`
- *The Iron Admiral* $\to$ `AliasRecord(alias="the Iron Admiral", entity_id="char_lyra", kind="epithet")`
- *Starship Hyperion* $\to$ `EntityInput(entity_id="loc_hyperion", kind="location", canonical_name="Starship Hyperion")` *(or `kind="artifact"` if treated as a vessel object)*
- *Grammatical gender (`F`) and target name (`Lira`)* $\to$ `base_attributes={"gender": "F", "target_name": "Lira"}` on `char_lyra`.

</details>

<details>
<summary><strong>Solution — Exercise 2.2 (Span Resolution Trace)</strong></summary>

Under Conceptual Law 2.1 (Longest-Span Priority), `"King of the North"` (17 characters) is tested **before** `"King"` (4 characters). It claims the full span `"King of the North"` and resolves cleanly to **`char_2`**—preventing `char_1` from falsely shadowing the longer title.

</details>

<details>
<summary><strong>Solution — Exercise 2.3 (Immutable vs. Mutable)</strong></summary>

`"gender": "M"` is a standing baseline property seeded at `step=0` that almost never changes across a story, so it belongs in Tier 1 `base_attributes`. `"mood": "furious"` fluctuates scene by scene and needs trajectory tracking (`prior_state`, `prior_step`), so it belongs in mutable `state` (covered in Chapter 4).

</details>

<details>
<summary><strong>Solution — Exercise 2.4 (Multilingual Inflections)</strong></summary>

```python
from canonarc import AliasRecord, RetrievalQuery, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(
            entity_id="char_guinevere",
            canonical_name="Guinevere",
            base_attributes={"target_name": "Ginevra", "gender": "F"},
        ),
        aliases=[
            AliasRecord(alias="Ginevru", entity_id="char_guinevere", kind="inflection"),
            AliasRecord(alias="Ginevrom", entity_id="char_guinevere", kind="inflection"),
        ],
        step=0,
    )

    ctx = tl.retrieve_context(1, RetrievalQuery(text="Artur je razgovarao sa Ginevrom."))
    assert [e.entity_id for e in ctx.entities] == ["char_guinevere"]
```

</details>

<details>
<summary><strong>Solution — Exercise 2.5 (Explicit Mentions + Fallback Comparison)</strong></summary>

```python
from canonarc import RetrievalQuery, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
        ],
        step=0,
    )

    scenery = "Snow covered the courtyard."
    ctx_default = tl.retrieve_context(1, RetrievalQuery(text=scenery))
    ctx_explicit = tl.retrieve_context(1, RetrievalQuery(text=scenery, mentions=("Arthur",)))
    ctx_all = tl.retrieve_context(1, RetrievalQuery(text=scenery, fallback_on_empty_mentions="all"))

    assert len(ctx_default.entities) == 0
    assert len(ctx_explicit.entities) == 1
    assert len(ctx_all.entities) == 2
```

</details>

---

### Chapter 3 Solutions

<details>
<summary><strong>Solution — Exercise 3.1 (Spy Thriller Modeling)</strong></summary>

Three directed edges capture the full triangle cleanly without collisions:
1. `char_clara -> char_viktor`, `relation_type="stance"`, `state={"trust": -0.7, "tone": "suspicious"}` *(Clara's real back-stage attitude)*
2. `char_clara -> char_viktor`, `relation_type="facade"`, `state={"register": "Vi", "tone": "loyal"}` *(Clara's performed front-stage mask)*
3. `char_viktor -> char_clara`, `relation_type="stance"`, `state={"register": "ti", "tone": "paternal", "trust": 0.9}` *(Viktor's independent asymmetric attitude)*

</details>

<details>
<summary><strong>Solution — Exercise 3.2 (1-Hop Partition Trace)</strong></summary>

- `ctx.entities`: `{A, B}` (mentioned on-stage)
- `ctx.active_edges`: `{A -> B}` (both endpoints on-stage)
- `ctx.related_entities`: `{C, E}` (1 hop from `B` and `A` respectively)
- `ctx.background_edges`: `{B -> C, A -> E}` (one endpoint on-stage, one off-stage)
- **Omitted completely:** `D` and `C -> D` (2 hops away from the active scene).

</details>

<details>
<summary><strong>Solution — Exercise 3.3 (Edge vs. Entity Attribute)</strong></summary>

A character's general emotional state (`"mood": "furious"`) belongs on `char_arthur.state`. A targeted attitude directed specifically at one person (`"tone": "cold"` toward Mordred while remaining warm toward everyone else) belongs on the directed edge `char_arthur:stance->char_mordred`.

</details>

<details>
<summary><strong>Solution — Exercise 3.4 (Asymmetry Verification)</strong></summary>

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"tone": "suspicious", "register": "ti"}),
                EdgeDelta(source_id="char_merlin", target_id="char_arthur", relation_type="stance", state={"tone": "patient", "register": "Vi"}),
            ]
        ),
    )
    tl.commit_step(
        2,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"tone": "furious"}),
            ]
        ),
    )

    ctx = tl.retrieve_context(3, RetrievalQuery(text="Arthur met Merlin."))
    by_pair = {(e.source_id, e.target_id): e.state for e in ctx.active_edges}
    assert by_pair[("char_arthur", "char_merlin")]["tone"] == "furious"
    assert by_pair[("char_merlin", "char_arthur")] == {"tone": "patient", "register": "Vi"}
```

</details>

<details>
<summary><strong>Solution — Exercise 3.5 (Silent Roommate via <code>location_id</code>)</strong></summary>

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"location_id": "loc_tavern"}),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred", state={"location_id": "loc_tavern"}),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"location_id": "loc_tower"}),
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"tone": "respectful"})]
        ),
    )

    ctx = tl.retrieve_context(2, RetrievalQuery(text="Arthur ordered ale.", location_id="loc_tavern"))
    assert {e.entity_id for e in ctx.entities} == {"char_arthur", "char_mordred"}
    assert {e.entity_id for e in ctx.related_entities} == {"char_merlin"}
```

</details>

---

### Chapter 4 Solutions

<details>
<summary><strong>Solution — Exercise 4.1 (Decomposing a Scene into Tiers)</strong></summary>

- **Tier 1 (`base_attributes`):** Guinevere's title (`"Queen"`), Lancelot's title (`"Sir"`), Excalibur's `kind="artifact"`, Armory's `kind="location"`.
- **Tier 2 (`EdgeDelta`):** `char_guinevere --[stance]--> char_lancelot` (`trust="high"`), `char_lancelot --[holds]--> item_excalibur`.
- **Tier 3 (`EntityDelta`):** `char_lancelot` `state={"mood": "determined", "location_id": "loc_armory"}` with `caused_by_episode_id="ep_handover"`.
- **Tier 6 (`EpisodeInput`):** `ep_handover` (`predicate="item_transfer"`, `location_id="loc_armory"`, `participants={"char_guinevere": "giver", "item_excalibur": "instrument", "char_lancelot": "recipient"}`, `witnesses=["char_guinevere", "char_lancelot"]`).

</details>

<details>
<summary><strong>Solution — Exercise 4.2 (<code>merge_state=True</code> vs. <code>merge_state=False</code>)</strong></summary>

- With `merge_state=True` *(default)*: `{"mood": "wounded", "location_id": "loc_hall", "hp": 100}` — untouched keys are preserved.
- With `merge_state=False`: `{"mood": "wounded"}` — the entire state dictionary is replaced, dropping `location_id` and `hp`.

</details>

<details>
<summary><strong>Solution — Exercise 4.3 (Tombstone vs. Hard Delete)</strong></summary>

Hard-deleting the Step 0 creation row would rewrite the past: querying Step 20 (when the item or edge genuinely existed!) would falsely show it as never having existed. Appending a tombstone (`remove=True`) at Step 50 hides it from Steps $\ge 50$ while keeping Steps `0..49` 100% intact for time-travel queries and rollbacks.

</details>

<details>
<summary><strong>Solution — Exercise 4.4 (Trajectory & Exclusive Sword Transfer)</strong></summary>

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_guinevere", canonical_name="Guinevere"),
            EntityInput(entity_id="item_excalibur", kind="artifact", canonical_name="Excalibur"),
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="item_excalibur", relation_type="holds", state={"since": "coronation"}),
            ]
        ),
    )
    tl.commit_step(
        2,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="item_excalibur", relation_type="holds", remove=True),
                EdgeDelta(source_id="char_guinevere", target_id="item_excalibur", relation_type="holds", state={"since": "council"}),
            ]
        ),
    )

    # At Step 3, ONLY Guinevere holds Excalibur
    ctx_3 = tl.retrieve_context(3, RetrievalQuery(text="Arthur, Guinevere, and Excalibur."))
    holders_3 = [e.source_id for e in ctx_3.active_edges if e.relation_type == "holds"]
    assert holders_3 == ["char_guinevere"]

    # Querying Step 2 (inclusive=False -> reads step < 2) STILL shows Arthur holding Excalibur!
    ctx_2 = tl.retrieve_context(2, RetrievalQuery(text="Arthur, Guinevere, and Excalibur."))
    holders_2 = [e.source_id for e in ctx_2.active_edges if e.relation_type == "holds"]
    assert holders_2 == ["char_arthur"]
```

</details>

<details>
<summary><strong>Solution — Exercise 4.5 (Flashback Clobbering vs. Flashback Shield)</strong></summary>

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "furious"}),
        step=10,
    )
    tl.commit_step(
        20,
        delta=StepDelta(
            is_flashback=True,
            story_time="Childhood",
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "playful"})],
            episodes=[
                EpisodeInput(
                    episode_id="ep_childhood",
                    predicate="memory",
                    summary="Young Arthur chased wooden practice swords.",
                    participants={"char_arthur": "actor"},
                    witnesses=["char_arthur"],
                    salience=7.0,
                )
            ],
        ),
    )

    ctx = tl.retrieve_context(21, RetrievalQuery(text="Arthur stood silent."))
    arthur = next(e for e in ctx.entities if e.entity_id == "char_arthur")
    assert arthur.state["mood"] == "furious"  # Protected by is_flashback=True!
    assert any(ep.episode_id == "ep_childhood" for ep in ctx.episodes)
```

</details>

---

### Chapter 5 Solutions

<details>
<summary><strong>Solution — Exercise 5.1 (Three-Generation Lineage)</strong></summary>

Walk upward clamping each ancestor at the child's `fork_step`:
- `route_a2` sees `route_a` clamped at `step <= 40` $\to$ sees `route_a`'s **`step=35`** commit (and does **not** see `route_a`'s `step=50` commit!).
- `route_a` sees `main` clamped at `step <= 20` $\to$ sees `main`'s **`step=10`** commit (and does **not** see `main`'s `step=30` commit!).

So `route_a2` at `step=60` sees `main@10` followed by `route_a@35` (active revision is `route_a@35`, with `prior_step=10`).

</details>

<details>
<summary><strong>Solution — Exercise 5.2 (Conflict Guard Boundaries)</strong></summary>

- `main.rollback_to(20)` — **Succeeds** (`route_a` forked at `20`, which is not strictly `> 20`).
- `main.rollback_to(19)` — **Raises `TimelineBranchConflictError`** (`route_a.fork_step = 20 > 19`).
- `route_a.rollback_to(30)` — **Raises `TimelineBranchConflictError`** (`route_a2.fork_step = 40 > 30`).
- `route_a2.rollback_to(10)` — **Succeeds** (`route_a2` has no children; deletes only `route_a2`-owned rows at `step > 10`).

</details>

<details>
<summary><strong>Solution — Exercise 5.3 (AI Lookahead Tree)</strong></summary>

Fork three temporary sibling branches (`sim_1`, `sim_2`, `sim_3`) from `"main"` at `at_step=40` (`<0.1ms` each, zero copying). Commit each candidate turn on its own branch, inspect the resulting `StepContext` or `world.diff_timelines()`, apply the winning delta onto `"main"` (or promote that branch), and call `world.delete_timeline(name, cascade=True)` on the discarded candidates so `"main"` stays spotless.

</details>

<details>
<summary><strong>Solution — Exercise 5.4 (Three-Way Choice & Safe Cleanup)</strong></summary>

```python
from canonarc import StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    main = world.timeline("main")
    main.entities.register(
        EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}),
        step=0,
    )

    bold = main.branch(at_step=10, name="bold")
    cautious = main.branch(at_step=10, name="cautious")

    bold.commit_step(20, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "fierce"})]))
    cautious.commit_step(20, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "guarded"})]))

    diff = world.diff_timelines("bold", "cautious", at_step=30)
    assert [c.subject_key for c in diff.changed] == ["char_arthur"]

    world.delete_timeline("bold", cascade=True)
    world.delete_timeline("cautious", cascade=True)
    main.rollback_to(5)
```

</details>

<details>
<summary><strong>Solution — Exercise 5.5 (Snapshot Round-Trip)</strong></summary>

```python
import tempfile
from pathlib import Path

from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with tempfile.TemporaryDirectory() as tmp, World(":memory:") as world:
    main = world.timeline("main")
    main.entities.register(
        EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}),
        step=0,
    )

    secret = main.branch(at_step=10, name="secret_ending")
    secret.commit_step(
        20,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "triumphant"}, caused_by_episode_id="ep_crown")],
            episodes=[
                EpisodeInput(
                    episode_id="ep_crown",
                    predicate="coronation",
                    summary="Arthur reclaimed the golden crown of Camelot.",
                    participants={"char_arthur": "actor"},
                    witnesses=["char_arthur"],
                    salience=9.5,
                )
            ],
        ),
    )

    slot = Path(tmp) / "secret_slot.sqlite"
    secret.export_snapshot(slot, at_step=25)

    with World(slot) as loaded:
        tl = loaded.timeline("main")
        ctx = tl.retrieve_context(25, RetrievalQuery(text="Arthur"))
        arthur = ctx.entities[0]
        assert arthur.state["mood"] == "triumphant"
        assert arthur.prior_state["mood"] == "calm"
        assert [ep.episode_id for ep in ctx.episodes] == ["ep_crown"]
```

</details>

---

### Chapter 6 Solutions

<details>
<summary><strong>Solution — Exercise 6.1 (Observable vs. Private vs. Causal)</strong></summary>

Under `POVSpec.single("char_dana")`:
1. **Visible:** Elena's observable outward state (`mood="nervous"`).
2. **Hidden:** Elena's `private_state` (`{"plan": "flee"}` is redacted to `{}`).
3. **Hidden:** Both `ep_tamper_5` and Elena's `reason` / `caused_by_episode_id` (stripped to `None` because Dana did not witness `ep_tamper_5`).

</details>

<details>
<summary><strong>Solution — Exercise 6.2 (Open vs. Closed World)</strong></summary>

- Under `epistemic_default="open"`: Because no restricting watermark exists for `char_guard`, `item_secret_key` falls back to visible ground truth.
- Under `epistemic_default="closed"`: Because `char_guard` has never observed or heard about `item_secret_key`, it is **completely hidden** from `ctx.entities`!

</details>

<details>
<summary><strong>Solution — Exercise 6.3 (Manual Watermark Trace)</strong></summary>

At `step=12`, `char_spy`'s watermark (`as_of_step=5`) resolves `item_ring` as it existed at Step 5: **`loc_study`**, with `truth_status = "stale"` (because ground truth moved to `loc_harbor` at Step 9).

</details>

<details>
<summary><strong>Solution — Exercise 6.4 (Closed-Door Conspiracy)</strong></summary>

```python
from canonarc import EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}, private_state={"vault_code": "7741"}),
            EntityInput(entity_id="char_guinevere", canonical_name="Guinevere"),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred"),
        ],
        step=0,
    )
    tl.commit_step(
        5,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "tense"},
                    caused_by_episode_id="ep_plan_5",
                    reason="Plotted to arrest Mordred",
                )
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_plan_5",
                    predicate="conspiracy",
                    summary="Arthur and Guinevere plotted to arrest Mordred.",
                    participants={"char_arthur": "actor", "char_guinevere": "ally"},
                    witnesses=["char_arthur", "char_guinevere"],
                    salience=9.0,
                )
            ],
        ),
    )

    ctx = tl.retrieve_context(6, RetrievalQuery(text="Arthur faced Mordred.", pov=POVSpec.single("char_mordred")))
    arthur = next(e for e in ctx.entities if e.entity_id == "char_arthur")
    assert arthur.state["mood"] == "tense"
    assert arthur.private_state == {}
    assert arthur.reason is None
    assert ctx.episodes == []
```

</details>

<details>
<summary><strong>Solution — Exercise 6.5 (Manual Sally–Anne Watermark)</strong></summary>

```python
from canonarc import POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(entity_id="item_excalibur", kind="artifact", canonical_name="Excalibur", state={"location_id": "loc_stone_anvil"}),
        step=1,
    )
    tl.epistemics.record_belief(
        1,
        observer_chain=["char_mordred"],
        target_type="entity",
        target_key="item_excalibur",
        as_of_step=1,
    )
    tl.commit_step(2, delta=StepDelta(entities=[EntityDelta(entity_id="item_excalibur", state={"location_id": "loc_armory"})]))

    ctx = tl.retrieve_context(3, RetrievalQuery(mentions=("Excalibur",), pov=POVSpec.single("char_mordred")))
    assert ctx.entities[0].state["location_id"] == "loc_stone_anvil"

    beliefs = tl.epistemics.resolve_pov(["char_mordred"], at_step=2)
    sword = next(b for b in beliefs if b.target_key == "item_excalibur")
    assert sword.truth_status == "stale"
```

</details>

---

### Chapter 7 Solutions

<details>
<summary><strong>Solution — Exercise 7.1 (Secret Identity Design)</strong></summary>

1. Register `char_clark` with `AliasRecord(alias="Superman", entity_id="char_clark", kind="disguise", persona_name="Superman")` at `step=0`, plus `record_common_knowledge(step=0, group_members=["char_clark"], target_type="alias", target_key="char_clark:Superman")`.
2. At `step=20`, call `record_common_knowledge(step=20, group_members=["char_clark", "char_lois"], target_type="alias", target_key="char_clark:Superman")` (or `record_belief` for `["char_lois"]`).
3. After Step 20, Lois sees `char_clark` (pierced), while Lex still sees `masked:char_clark` (`"Superman"`) with Clark's attributes stripped!

</details>

<details>
<summary><strong>Solution — Exercise 7.2 (Subjective vs. Omniscient Diff)</strong></summary>

- `perspective="omniscient"` compares `[Arthur]` against `[Mordred]` using ground truth—so it sees Mordred's deceptive cover story and labels the gap `"deceived"`.
- `perspective="subjective"` compares `[Arthur]` against `[Arthur, Mordred]` (what Arthur *believes* Mordred knows). Because the spy lied to Mordred behind Arthur's back, Arthur has no belief that Mordred heard any rumor at all—so from Arthur's anti-metagaming perspective, Mordred is simply `"missing"` `ep_arg_82`!

</details>

<details>
<summary><strong>Solution — Exercise 7.3 (Selective Forgetting)</strong></summary>

No—recording `status="forgotten"` on `observer_chain=["char_mordred"]` at Step 30 retracts **only** Mordred's belief without touching Arthur's memory. Because `epistemic_states` is append-only by `step`, querying `POVSpec.single("char_mordred")` at Step 25 still sees `ep_secret_10` (before the spell), whereas querying at Step 35 hides it!

</details>

<details>
<summary><strong>Solution — Exercise 7.4 (Mid-Story Disguise Piercing)</strong></summary>

```python
from canonarc import AliasRecord, POVSpec, RetrievalQuery, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(entity_id="char_merlin", canonical_name="Merlin", base_attributes={"title": "Court Wizard"}),
        aliases=[AliasRecord(alias="the grey pilgrim", entity_id="char_merlin", kind="disguise", persona_name="The Grey Pilgrim")],
        step=0,
    )
    tl.entities.register(EntityInput(entity_id="char_mordred", canonical_name="Mordred"), step=0)
    tl.epistemics.record_common_knowledge(
        step=0,
        group_members=["char_merlin"],
        target_type="alias",
        target_key="char_merlin:the grey pilgrim",
    )

    # Step 5: Mordred is fooled
    ctx_before = tl.retrieve_context(5, RetrievalQuery(text="The grey pilgrim spoke.", pov=POVSpec.single("char_mordred")))
    assert [e.entity_id for e in ctx_before.entities] == ["masked:char_merlin"]

    # Step 10: Mordred pierces Merlin's disguise!
    tl.epistemics.record_belief(
        10,
        observer_chain=["char_mordred"],
        target_type="alias",
        target_key="char_merlin:the grey pilgrim",
    )

    # Step 11: Mordred now resolves the real Merlin
    ctx_after = tl.retrieve_context(11, RetrievalQuery(text="The grey pilgrim spoke.", pov=POVSpec.single("char_mordred")))
    assert [e.entity_id for e in ctx_after.entities] == ["char_merlin"]
```

</details>

<details>
<summary><strong>Solution — Exercise 7.5 (Cover Story, Common Ground & Retraction)</strong></summary>

```python
from canonarc import EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred"),
        ],
        step=0,
    )
    tl.commit_step(
        10,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_vault",
                    predicate="concealment",
                    summary="Arthur hid the ruby in the vault.",
                    participants={"char_arthur": "actor"},
                    witnesses=["char_arthur"],
                    salience=8.5,
                )
            ]
        ),
    )
    tl.epistemics.record_belief(
        12,
        observer_chain=["char_mordred"],
        target_type="episode",
        target_key="ep_vault",
        source="testimony",
        believed_payload={"summary": "Arthur donated the ruby to the abbey."},
        is_deceptive=True,
    )

    # (a) Conflicting beliefs are excluded from common ground
    ctx_common = tl.retrieve_context(15, RetrievalQuery(text="Arthur and Mordred", pov=POVSpec.multi(["char_arthur", "char_mordred"], mode="all")))
    assert ctx_common.episodes == []

    # (b) Omniscient diff flags Mordred as deceived
    diff = tl.epistemics.diff("char_arthur", "char_mordred", at_step=15, perspective="omniscient")
    assert any(g.target_key == "ep_vault" and g.gap_kind == "deceived" for g in diff.gaps)

    # (c) Retracting Mordred's belief at Step 18 hides ep_vault at Step 20
    tl.epistemics.record_belief(
        18,
        observer_chain=["char_mordred"],
        target_type="episode",
        target_key="ep_vault",
        status="forgotten",
    )
    ctx_after = tl.retrieve_context(20, RetrievalQuery(text="Arthur and Mordred", pov=POVSpec.single("char_mordred")))
    assert ctx_after.episodes == []
```

</details>

---

### Chapter 8 Solutions

<details>
<summary><strong>Solution — Exercise 8.1 (Policy Tuning)</strong></summary>

- **Fast-paced gossip sim:** Raise `base_decay_rate` (e.g., `0.15`) and lower `salience_decay_resistance` (e.g., `0.50`) so old gossip fades rapidly within ~10–15 turns.
- **1,000-turn epic saga:** Lower `base_decay_rate` (e.g., `0.015`) and keep `salience_decay_resistance` high (`0.95`) so `salience=10.0` oaths stay memorable across hundreds of turns while trivial `salience=1.0` beats still fade away.

</details>

<details>
<summary><strong>Solution — Exercise 8.2 (Consolidation Survival Audit)</strong></summary>

- **Compacted into 1 summary:** `ep_1` and `ep_2` (both older than `before_step=50`, `salience <= 4.0`, unpinned, no active deception; count `2 >= min_episodes=2`).
- **Survive untouched:**
  - `ep_3` (`salience=8.5 > max_salience=4.0`).
  - `ep_4` (spared by `preserve_provenance=True` because `char_arthur.caused_by_episode_id` still points to it).
  - `ep_5` (spared by `preserve_deceived=True` because Mordred holds an active `"deceived"` belief on it).

</details>

<details>
<summary><strong>Solution — Exercise 8.3 (<code>union</code> vs. <code>intersection</code> Merge)</strong></summary>

- Under `epistemic_merge="union"`: Mordred witnessed `ep_2` and `ep_3`, so Mordred **can see** the compacted chapter summary (risking leaking details from `ep_1` if the summary mentions it!).
- Under `epistemic_merge="intersection"`: Because Mordred did **not** witness `ep_1`, only Arthur witnessed *all three* compacted episodes—so Mordred **cannot see** the compacted summary (strict zero-leak isolation!).

</details>

<details>
<summary><strong>Solution — Exercise 8.4 (Custom Scoring Policy & Structured Query)</strong></summary>

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World, WorldPolicy
from canonarc.models import EntityInput
from canonarc.policy import EpisodicPolicy, EpisodicScoringPolicy
from canonarc.store import EpisodeQuery

policy = WorldPolicy(
    episodic=EpisodicPolicy(
        scoring=EpisodicScoringPolicy(base_decay_rate=0.10, salience_decay_resistance=0.95)
    )
)
with World(":memory:", policy=policy) as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_old_climax",
                    predicate="betrayal",
                    summary="Mordred betrayed the northern garrison.",
                    participants={"char_arthur": "victim"},
                    witnesses=["char_arthur"],
                    salience=10.0,
                )
            ]
        ),
    )
    tl.commit_step(
        40,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_mid_chatter",
                    predicate="chatter",
                    summary="Arthur commented on the afternoon wind.",
                    participants={"char_arthur": "actor"},
                    witnesses=["char_arthur"],
                    salience=1.0,
                )
            ]
        ),
    )

    ctx = tl.retrieve_context(60, RetrievalQuery(text="Arthur reflected silently.", top_k_episodes=1))
    assert [ep.episode_id for ep in ctx.episodes] == ["ep_old_climax"]

    betrayals = tl.episodes.query(query=EpisodeQuery(predicate="betrayal", min_salience=9.0))
    assert [ep.episode_id for ep in betrayals] == ["ep_old_climax"]
```

</details>

<details>
<summary><strong>Solution — Exercise 8.5 (Embedder Mismatch & Reindex Round-Trip)</strong></summary>

```python
import tempfile
from pathlib import Path

from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World, WorldPlugins, WorldPolicy
from canonarc.embedders import CallableEmbedder, EmbedderMismatchError
from canonarc.models import EntityInput

with tempfile.TemporaryDirectory() as tmp:
    db = Path(tmp) / "embed_test.sqlite"
    with World(db) as w1:
        tl = w1.timeline("main")
        tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)
        tl.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_1",
                        predicate="oath",
                        summary="Arthur swore to protect Camelot.",
                        participants={"char_arthur": "actor"},
                        witnesses=["char_arthur"],
                        salience=8.0,
                    )
                ]
            ),
        )

    new_emb = CallableEmbedder(lambda text: [0.5] * 8, embedder_id="test-8d", dim=8)
    raised = False
    try:
        World(db, policy=WorldPolicy(on_embedder_mismatch="raise"), plugins=WorldPlugins(embedder=new_emb))
    except EmbedderMismatchError:
        raised = True
    assert raised

    with World(db, policy=WorldPolicy(on_embedder_mismatch="reindex"), plugins=WorldPlugins(embedder=new_emb)) as w2:
        ctx = w2.timeline("main").retrieve_context(2, RetrievalQuery(text="Arthur"))
        assert [ep.episode_id for ep in ctx.episodes] == ["ep_1"]
```

</details>

---

### Chapter 9 Solutions

<details>
<summary><strong>Solution — Exercise 9.1 (Gate Triage)</strong></summary>

- **Line A (*"Follow me."*):** **Fails Gate 1** — only 2 words (`< min_words=12`).
- **Line B (*"We go now, we go now..."*):** **Fails Gate 1** — 18 words, yet only 3 unique words (`Root-TTR` and bigram diversity fall far below `min_distinctiveness=0.40`).
- **Line C (*"Hold the northern bridge..."*):** **Passes Gate 1** — 15 distinct, textured words clearing both length and lexical richness thresholds!

</details>

<details>
<summary><strong>Solution — Exercise 9.2 (Domain Voice Policy)</strong></summary>

- `hard_filter_keys=("channel",)`: A terse `"slack"` message must never bleed into a formal `"postmortem_email"`, so `"channel"` is a hard boundary.
- `soft_boost_weights={"urgency": 0.25, "tone": 0.15}`: Matching urgency or tone is a helpful preference, not a hard grammatical blocker.

</details>

<details>
<summary><strong>Solution — Exercise 9.3 (Preventing Voice-Bank Spoilers)</strong></summary>

Because Tier 5 `VoiceExemplar` records are filtered by `step <= cutoff_step` and dyadic register rather than `POVSpec` witness lists, harvesting verbatim dialogue naming the secret murder weapon could surface that line as a style anchor for Arthur inside an ignorant detective's POV! Instead, skip `voice.harvest()` on secret revelation scenes and collect Arthur's `furious` anchors from public or non-spoiler confrontations (e.g., scolding a captain over negligent watchtowers).

</details>

<details>
<summary><strong>Solution — Exercise 9.4 (Medieval Anti-Slang Quality Scorer)</strong></summary>

```python
from canonarc import RetrievalQuery, World
from canonarc.models import EntityInput
from canonarc.voice import CallableVoiceQualityScorer, VoiceScoreResult

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)

    anti_slang = CallableVoiceQualityScorer(
        lambda cand, meta, ctx: (
            VoiceScoreResult(score=3.0, reason="modern slang")
            if any(w in cand.text.lower() for w in ("okay", "awesome"))
            else VoiceScoreResult(score=9.2, reason="authentic")
        )
    )

    prose = (
        'Arthur grinned and said, "Okay, that sounds totally awesome, let us head straight toward the fortress gates right now." '
        'Arthur then turned gravely and declared, "Hold the northern bridge until the signal beacons ignite along the limestone ridge at dawn."'
    )
    ctx = tl.retrieve_context(2, RetrievalQuery(text=prose))
    res = tl.voice.harvest(prose, step=2, context=ctx, scorer=anti_slang)
    assert res.gate2_rejected == 1
    assert len(res.exemplars) == 1
    assert "limestone ridge" in res.exemplars[0].text
```

</details>

<details>
<summary><strong>Solution — Exercise 9.5 (Hard-Filter Sparse Fallback)</strong></summary>

```python
from canonarc import RetrievalQuery, StepDelta, VoiceExemplar, World, WorldPolicy
from canonarc.models import EdgeDelta, EntityInput
from canonarc.policy import VoicePolicy

def run_check(allow_fallback: bool):
    policy = WorldPolicy(voice=VoicePolicy(fallback_on_empty_hard_filter=allow_fallback))
    with World(":memory:", policy=policy) as world:
        tl = world.timeline("main")
        tl.entities.seed(
            [
                EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
                EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
            ],
            step=0,
        )
        tl.commit_step(
            10,
            exemplars=[
                VoiceExemplar(
                    step=10,
                    speaker_id="char_arthur",
                    addressee_id="char_merlin",
                    text="I beseech your wise counsel, venerable wizard, for the realm stands upon a razor edge.",
                    metadata={"register": "Vi", "tone": "calm"},
                    quality_score=9.4,
                )
            ],
        )
        tl.commit_step(
            12,
            delta=StepDelta(
                edges=[EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"register": "ti", "tone": "furious"})]
            ),
        )
        return tl.retrieve_context(15, RetrievalQuery(text="Arthur confronted Merlin.")).voice_exemplars

with_fallback = run_check(allow_fallback=True)
without_fallback = run_check(allow_fallback=False)
assert len(with_fallback) == 1 and "fallback_note" in with_fallback[0].metadata
assert without_fallback == []
```

</details>

---

### Chapter 10 Solutions

<details>
<summary><strong>Solution — Exercise 10.1 (Choosing the Right Loop)</strong></summary>

- **(a) Translating a finished novel:** **Pattern A (`StepRunner.run_step`)** — the source chapter text already exists before the step starts.
- **(b) Live interactive RPG turn:** **Pattern B (`with timeline.step(...) as tx:`)** — you must render `tx.context` first to generate the scene, then extract & stage inside the same transaction (zero double-retrieval!).
- **(c) Replaying a saved FANToM transcript:** **Pattern A (`StepRunner.run_step`)** — every dialogue turn already exists in the dataset.

</details>

<details>
<summary><strong>Solution — Exercise 10.2 (Matching <code>(TierProfile, PromptAdapter)</code> to Domains)</strong></summary>

- **(a) Static localization glossary checker:** `WorldPolicy.lexicon_only()` + `TranslationAdapter(lexicon_only=True)`.
- **(b) Closed-world Sally–Anne prose ToM benchmark:** `narrative_tom_config(epistemic_default="closed")` + `NarrativeToMAdapter()`.
- **(c) Tick-based multi-agent resource sim:** `simulation_config()` + `SimulationAdapter()`.

</details>

<details>
<summary><strong>Solution — Exercise 10.3 (Why <code>rerun_clean=True</code> Matters)</strong></summary>

Before committing the new Step 40 attempt, `Timeline.step(..., rerun_clean=True)` atomically rolls back to `step - 1` (Step 39) so the stale Step 40 revisions and episodes are replaced cleanly instead of stacking duplicates. If a child branch forked at Step 40 (`fork_step = 40 > 39`), entering `timeline.step(40, rerun_clean=True)` immediately raises `TimelineBranchConflictError` before touching the database!

</details>

<details>
<summary><strong>Solution — Exercise 10.4 (Crash Rollback & Clean Rerun Idempotency)</strong></summary>

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}), step=0)

    # 1. Unhandled exception aborts cleanly without modifying storage
    try:
        with tl.step(10, RetrievalQuery(text="Arthur")) as tx:
            tx.stage_delta(StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "panicked"})]))
            raise ValueError("abort")
    except ValueError:
        pass
    assert tl.retrieve_context(11, RetrievalQuery(text="Arthur")).entities[0].state["mood"] == "calm"

    # 2. Commit 'tense' at Step 10, then cleanly overwrite via rerun_clean=True with 'resolute'
    tl.commit_step(10, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "tense"})]))
    with tl.step(10, RetrievalQuery(text="Arthur"), rerun_clean=True) as tx:
        tx.stage_delta(StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "resolute"})]))

    assert tl.retrieve_context(11, RetrievalQuery(text="Arthur")).entities[0].state["mood"] == "resolute"
```

</details>

<details>
<summary><strong>Solution — Exercise 10.5 (One Context, Three Adapter Lenses)</strong></summary>

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.models import EntityInput
from canonarc.presets import ConversationalAdapter, InteractiveFictionAdapter, TranslationAdapter

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"target_name": "Artur", "gender": "M"},
            state={"mood": "calm"},
        ),
        step=0,
    )
    tl.commit_step(
        5,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_council",
                    predicate="meeting",
                    summary="Arthur opened the council session.",
                    participants={"char_arthur": "actor"},
                    witnesses=["char_arthur"],
                    salience=7.0,
                )
            ]
        ),
    )

    ctx = tl.retrieve_context(10, RetrievalQuery(text="Arthur spoke."))
    if_out = InteractiveFictionAdapter().render(ctx)
    tr_out = TranslationAdapter().render(ctx)
    conv_out = ConversationalAdapter().render(ctx)

    assert "char_arthur" in if_out
    assert "Artur" in tr_out and "char_arthur" not in tr_out
    assert "Conversation Context" in conv_out
```

</details>

---

### Chapter 11 Solutions

<details>
<summary><strong>Solution — Exercise 11.1 (CTE Tombstone Trace)</strong></summary>

- On **`alt`** at `step=20`: `alt`'s `step=15` tombstone (`depth=0, is_tombstone=1`) outranks `main`'s `step=0` creation (`depth=1, is_tombstone=0`), so `rn = 1` has `is_tombstone = 1` and is **filtered out** by `WHERE rn = 1 AND is_tombstone = 0`!
- On **`main`** at `step=20`: `main`'s `lineage` CTE contains only `main` (it never sees child branch `alt`), so `rn = 1` is still `main`'s `step=0` row (`is_tombstone = 0`) and `item_goblet` remains visible!

</details>

<details>
<summary><strong>Solution — Exercise 11.2 (<code>plan_resume</code> Classification)</strong></summary>

- `reusable_steps`: `[1]` (`"A"` matches)
- `stale_steps`: `[2]` (`"B_edited"` diverged from `"B"`, so `first_stale_step = 2`)
- `invalidated_steps`: `[3, 4]` (already committed with matching hashes, yet causally downstream of edited Step 2!)
- `missing_steps`: `[5]` (never committed)
- `rollback_to_step`: `1` (the last reusable step before Step 2)

</details>

<details>
<summary><strong>Solution — Exercise 11.3 (Composite Primary Keys)</strong></summary>

Two sibling branches forked from `"main"` (e.g., `"loyal_route"` and `"betrayal_route"`) may independently generate or edit an episode with the same logical ID (such as `"ep_act2_climax"`). A single-column `PRIMARY KEY (episode_id)` would crash with a SQLite `UNIQUE constraint failed` error; the composite `PRIMARY KEY (timeline_id, episode_id)` lets each branch own its own version cleanly.

</details>

<details>
<summary><strong>Solution — Exercise 11.4 (Lifecycle Telemetry Hook)</strong></summary>

```python
from canonarc import StepDelta, World, WorldPlugins
from canonarc.hooks import BaseEngineHooks
from canonarc.models import EntityDelta, EntityInput


class CounterHooks(BaseEngineHooks):
    def __init__(self) -> None:
        self.commits = 0
        self.branches = 0
        self.rollbacks = 0

    def on_after_commit(self, step, timeline_id, committed_episodes, indexed_exemplars):
        self.commits += 1

    def on_branch(self, timeline_info):
        self.branches += 1

    def on_rollback(self, step, timeline_id, deleted_count):
        self.rollbacks += 1


counter = CounterHooks()
with World(":memory:", plugins=WorldPlugins(hooks=(counter,))) as world:
    main = world.timeline("main")
    main.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    main.commit_step(1, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "calm"})]))
    main.commit_step(2, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "tense"})]))

    alt = main.branch(at_step=1, name="alt")
    alt.commit_step(2, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "joyful"})]))
    alt.rollback_to(1)

assert counter.commits == 4  # Includes entities.register() at Step 0 + 3 commit_step() calls
assert counter.branches == 1
assert counter.rollbacks == 1
```

</details>

<details>
<summary><strong>Solution — Exercise 11.5 (Model-Upgrade Resumable Pipeline)</strong></summary>

```python
from canonarc import StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)

    for s in range(1, 4):
        tl.commit_step(
            s,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"step": s})]),
            content_hash=f"h{s}",
            checkpoint_metadata={"prompt_v": 1},
        )

    plan = tl.checkpoints.plan_resume(
        [(1, "h1"), (2, "h2"), (3, "h3")],
        metadata_match={"prompt_v": 2},
        apply_rollback=True,
    )
    assert plan.reusable_steps == []
    assert plan.stale_steps == [1, 2, 3]
    assert plan.pending_steps == [1, 2, 3]
    assert tl.checkpoints.last_step() is None
```

</details>

---

### Chapter 12 Solutions

<details>
<summary><strong>Solution — Exercise 12.1 (Handling a <code>BibleConflict</code>)</strong></summary>

`BibleBuilder` preserves Chapter 1's earlier canonical value (`gender="F"`) and logs a structured `BibleConflict` on `report.draft.conflicts` instead of silently flipping the attribute. The human editor reviews `report.draft.conflicts`, exports the Bible to CSV (`bible.export(..., excel_bom=True)`), adjusts the cell if Chapter 9 was actually correct, and runs `bible.sync_if_changed(..., mode="upsert")` to update the database cleanly.

</details>

<details>
<summary><strong>Solution — Exercise 12.2 (Matching Bugs to Audit Rules)</strong></summary>

- (a) Dropped `{player_name}` $\to$ **`PlaceholderPreservationRule`** (`placeholder_preservation`)
- (b) Unexplained `Vi` $\to$ `ti` flip $\to$ **`UnexplainedRegisterFlipRule`** (`unexplained_register_flip`)
- (c) Untranslated `"Excalibur"` $\to$ **`ExonymLeakRule`** (`exonym_leak`) & **`TargetTermComplianceRule`** (`target_term_compliance`)
- (d) 200 words shrunk to 12 words $\to$ **`OmissionGuardRule`** (`omission_guard`)
- (e) Spoiler exposing a disguised character's real name or masked gender to a reader $\to$ **`DeterministicPOVLeakRule`** (`deterministic_pov_leak`, issue codes `disguise_real_name_leak` / `masked_gender_leak`)

</details>

<details>
<summary><strong>Solution — Exercise 12.3 (Merge Migration Scope)</strong></summary>

In one atomic transaction, `timeline.entities.merge()` migrates:
1. **Entities & Aliases (Tiers 1 & 4):** Merges `base_attributes`/`state`, moves aliases + old canonical name onto `char_merlin`, and tombstones `char_pilgrim`.
2. **Directed Edges (Tier 2):** Rewrites incoming/outgoing edges (merging colliding edges and dropping self-loops).
3. **Voice Exemplars (Tier 5):** Rewrites `speaker_id` and `addressee_id`.
4. **Episodic Ledger (Tier 6):** Rewrites `participants`, `witnesses`, and `location_id`.
5. **Epistemic States (Tier 6 POV):** Rewrites `epistemic_states` and `epistemic_group_members` references, then emits `hooks.on_entities_merged(report)`.

</details>

<details>
<summary><strong>Solution — Exercise 12.4 (Custom Anachronism Audit Rule)</strong></summary>

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.verify import (
    CallableVerificationRule,
    VerificationIssue,
    VerificationService,
    VerifyContext,
    format_repair_instructions,
)
from canonarc.models import EntityInput


def no_modern_tech(ctx: VerifyContext) -> list[VerificationIssue]:
    lower = ctx.target_text.lower()
    for banned in ("smartphone", "internet"):
        if banned in lower:
            return [
                VerificationIssue(
                    rule_id="no_modern_tech",
                    code="ANACHRONISM",
                    dimension="terminology_fidelity",
                    severity="error",
                    step=ctx.step,
                    message=f"Anachronism '{banned}' detected.",
                )
            ]
    return []


with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    verifier = VerificationService(tl, rules=[CallableVerificationRule(name="no_modern_tech", fn=no_modern_tech)])

    with tl.step(1, RetrievalQuery(text="Arthur checked the message.")) as tx:
        bad = verifier.verify_draft(tx.context, "Arthur checked his smartphone for news.")
        assert not bad.passed
        repair = format_repair_instructions(bad)
        assert "no_modern_tech" in repair or "smartphone" in repair

        good = verifier.verify_draft(tx.context, "Arthur broke the wax seal on the courier's parchment.")
        assert good.passed
        tx.stage_delta(StepDelta())
```

</details>

<details>
<summary><strong>Solution — Exercise 12.5 (End-to-End Duplicate Scan & Atomic Merge)</strong></summary>

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.verify import VerificationService
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
            EntityInput(entity_id="char_lord_merlin", canonical_name="Lord Merlin"),
        ],
        step=0,
    )
    tl.commit_step(
        2,
        delta=StepDelta(
            edges=[EdgeDelta(source_id="char_arthur", target_id="char_lord_merlin", relation_type="stance", state={"tone": "respectful"})],
            episodes=[
                EpisodeInput(
                    episode_id="ep_advice_2",
                    predicate="counsel",
                    summary="Lord Merlin advised Arthur before dawn.",
                    participants={"char_lord_merlin": "advisor", "char_arthur": "king"},
                    witnesses=["char_lord_merlin", "char_arthur"],
                    salience=7.0,
                )
            ],
        ),
    )

    dups = VerificationService(tl).find_duplicate_candidates(at_step=2, fuzzy_threshold=70.0)
    assert len(dups) == 1

    preview = tl.entities.merge("char_lord_merlin", "char_merlin", step=3, dry_run=True)
    assert preview.dry_run is True

    tl.entities.merge("char_lord_merlin", "char_merlin", step=3, conflict_strategy="canonical_wins")

    ctx = tl.retrieve_context(4, RetrievalQuery(text="Arthur and Merlin."))
    assert any(e.target_id == "char_merlin" for e in ctx.active_edges)
    ep = tl.episodes.query()[0]
    assert "char_merlin" in ep.witnesses and "char_lord_merlin" not in ep.witnesses
```

</details>

---

[← Previous: Chapter 12](ch12-engineering-and-evaluating-at-scale.md) | [Book Home](index.md)
