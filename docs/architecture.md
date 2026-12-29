# Architecture & Storage Philosophy

`canonarc` models narrative worlds as a **Tier 1–6 superset** organized along a causal timeline tree.

---

## 1. The 6-Tier Architectural Superset

```
┌─────────────────────────────────────────────────────────────┐
│ Tier 6: Episodic Event Ledger (Causal & Epistemic History)  │
├─────────────────────────────────────────────────────────────┤
│ Tier 5: Gated Voice Bank (Empirical Style & Syntax Anchors) │
├─────────────────────────────────────────────────────────────┤
│ Tier 4: Temporal Versioning & 1-Hop Alias Coreference       │
├─────────────────────────────────────────────────────────────┤
│ Tier 3: Rolling State Deltas & Windowed Trajectories        │
├─────────────────────────────────────────────────────────────┤
│ Tier 2: Pairwise Stance & Register (Asymmetric A -> B)      │
├─────────────────────────────────────────────────────────────┤
│ Tier 1: Base Entity Attributes (Immutable Archetypes/Rules) │
└─────────────────────────────────────────────────────────────┘
```

### Tier 1: Base Entity Attributes
- Fixed metadata attached to entities on creation at `step = 0`.
- Includes grammatical properties (declension class, gender), archetypes, faction affiliations, and target localized renderings.
- Immutable by default, but branch-safe if patched later.

### Tier 2: Pairwise Register & Stance
- Interpersonal relationships are **directed** (`source_id -> target_id`).
- Arthur's register toward Merlin (`informal, contemptuous`) is independent of Merlin's register toward Arthur (`formal, patient`).

### Tier 3: Rolling State Deltas & Windowed Trajectory
- Ingestion pipeline extracts JSON diffs (`StepDelta`) after each scene or chunk. `StepDelta` is the high-level write payload; before persistence its Tier 1–4 slice is projected into a backend-neutral `GraphPatch` (`StepDelta.to_graph_patch()`).
- **Resolve-on-Write**: Instead of storing unmerged deltas, `WritePipeline` resolves the active state at `step` and materializes the complete state dictionary into a new revision row.
- **Windowed Trajectory Tracking**: The query engine uses `LEAD(...) OVER` and `COUNT(*) OVER` window functions to attach `prior_state`, `prior_step`, and `revision_count` directly to active entity and edge records. State resets (e.g. Arthur's mood cooling from `"furious"` back to `"calm"`) do not erase knowledge of the prior emotional state.

### Tier 4: Temporal Versioning & 1-Hop Expansion
- All revisions are indexed by `step: int`.
- The query engine resolves active states at `step < current_step` (no future spoiler leakage).
- Evaluates 1-hop aliases (`"the old wizard" -> char_merlin`) and partitions the social graph into **co-present scene entities/edges** (`StepContext.entities`, `StepContext.active_edges`—matched in text, explicitly passed, or sharing the active `location_id`) vs. **1-hop background neighbors/edges** (`StepContext.related_entities`, `StepContext.background_edges`), preventing off-screen characters from polluting scene presence, `| ignorant:` dramatic irony tags, or causal episode pinning.

### Tier 5: Gated Voice Bank
- Stores empirical past dialogue lines.
- Filtered by active graph properties (`speaker_id`, `register`, `tone`, `step < current_step`).
- Protected by a 2-stage anti-drift gate to prevent bad generations from compounding.

### Tier 6: Episodic Event Ledger & Epistemic Visibility
- Stores discrete, N-ary plot events (betrayals, arguments, item transfers, discoveries) anchored at `step`, with optional non-linear narrative coordinates (`story_time`, `chapter_id`, `scene_id`) and flashback-safe ingestion (`StepDelta.is_flashback=True`).
- **Causal Provenance**: Entities and edges point to triggering episodes via `caused_by_episode_id` and `reason`, ensuring the LLM knows *why* a character is furious or untrusting.
- **Unified Epistemic Layer, Common Knowledge & POV Projection**:
  - Replaces legacy per-episode join tables, `belief_state` edges, and `AliasRecord.known_to` with a single append-only `epistemic_states` + `epistemic_group_members` layer supporting `scope: "chain" | "group" | "public"` across `entity`, `edge`, `alias`, and `episode` targets.
  - Supports arbitrary-depth higher-order observer chains (`observer_chain`, e.g. `["bob", "alice"]`), $O(N)$ common knowledge (`scope="group"` automatically matching any chain whose members are in the group), zero-duplication stale beliefs via temporal watermarks (`as_of_step`), selective retraction (`status="forgotten" | "suppressed"`), and deterministic `truth_status` derivation (`aligned | stale | deceived | false | unknown`).
  - When a `POVSpec` is supplied in `RetrievalQuery.pov` (`single`/`multi`/`nested`), `EpistemicProjector` resolves POV beliefs (respecting `epistemic_default="open" | "closed"`): unpierced `disguise` aliases (resolved via `target_type="alias"` beliefs) are masked to `persona_name`, `private_state` and unwitnessed/deceived causal provenance (`reason` / `caused_by_episode_id`) are redacted, watermarked/overridden states project onto entities and edges, and `facade` edges hide private `stance` edges while driving outward voice exemplar selection.
  - **Deceived & Relayed-Testimony Vector Isolation**: For overridden or relayed episodes (`believed_payload={"summary": "..."}` with `is_deceptive=False` for truthful partial recaps or `is_deceptive=True` for deceptive cover stories, or `metadata={"relayed_summary": "..."}`), `believed_embedding` is computed at write time and substituted by `EpistemicProjector.project_episodes()` into a `ProjectedEpisode` before any ranker sees the candidate, so unseen ground-truth summaries, locations, and embeddings never leak — even into custom `EpisodeRanker` plugins. `StepContext.episode_provenance` (`EpisodeEpistemicMeta`) separates direct witnessing (`source="perception"`) from secondhand testimony (`source="testimony"`), suppresses `location_id`/`location_bonus` for testimony-only views, and supports configurable `EpisodicScoringPolicy.testimony_without_summary` (`"verbatim" | "stub" | "omit"`).
  - **Epistemic Diff & Pluggable Observability**: `epistemic_diff()` compares subjective (`[A]` vs. `[A, B]`, anti-metagaming) or omniscient (`[A]` vs. `[B]`) belief states to surface `BeliefGap` reports, while pluggable `ObservabilityPolicy` write middleware (`ExplicitWitnessPolicy` default, or `CoLocationObservabilityPolicy` for spatial simulations) derives `EpistemicUpdate` rows from `StepDelta` mutations without embedding domain physics in the storage backend.
- **Hybrid 4-Signal Scorer & Compaction**: `DefaultEpisodeRanker` (configured via `EpisodicScoringPolicy`) scores pre-projected `ProjectedEpisode` candidates using causal provenance pinning, entity/location cue overlap, semantic cosine similarity over the already-redacted summary/embedding, and salience-modulated recency decay anchored at the witnessed/reported step. `EpistemicProjector` is the single owner of all `BeliefRow` reads and POV episode classification (visibility, summary/embedding substitution, common-knowledge detection, and provenance); both `project_episodes()` and `compute_episode_gaps()` share one classifier. `retrieve_context()` bounds candidate loading in SQL via `SQLiteStore.episodes.get_lineage_candidates(timeline_id, cutoff_step, EpisodeQuery(limit=...))` (combining POV filtering, pinned provenance, `participants`/`witnesses`/`location_id` cue matching, and `episodes_fts` FTS5 summary matching). Older low-salience episodes can be compacted manually via `timeline.episodes.consolidate()` or automatically via `timeline.episodes.consolidate_auto()` / `consolidate_chapter()` using pluggable `EpisodeConsolidator` implementations (`LLMEpisodeConsolidator`, `CallableEpisodeConsolidator`, `HeuristicEpisodeConsolidator`) with provenance, deceived-POV, participant-cap, chronological-anchoring, and child-branch safety guards (`consolidated_from`).

---

## 2. Storage Architecture & Default SQLite Schema (Schema v4)

`canonarc` decouples its Layer 2 runtime from persistence through the `StorageBackend` protocol (`canonarc.store.protocols`)—8 typed domain repositories (`timelines`, `graph`, `epistemics`, `episodes`, `voice`, `commitments`, `checkpoints`, `metadata`) plus atomic `transaction()`, `revision_stamp()`, `list_mutation_steps()`, and optional capability protocols (`SnapshotExportableRepo`, `ReindexableRepo`). You can pass any custom backend directly to `World(backend)` (see [Extending `canonarc`](extending-canonarc.md#45-custom-storagebackend-alternative-databases)), and additional backends can be plugged in without touching engine or epistemic logic.

Out of the box, `canonarc` ships with `SQLiteStore`, which maintains the entire temporal graph and episodic multiverse in a single zero-infrastructure `.sqlite` database (Schema v4):

```sql
-- 1. Copy-on-Write Timeline Tree
CREATE TABLE IF NOT EXISTS timelines (
    timeline_id TEXT PRIMARY KEY,
    parent_id   TEXT REFERENCES timelines(timeline_id),
    fork_step   INTEGER,
    metadata    TEXT NOT NULL DEFAULT '{}'
);

-- 2. Unified Append-Only Materialized Revisions (Typed Multigraph)
CREATE TABLE IF NOT EXISTS graph_revisions (
    revision_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    timeline_id   TEXT NOT NULL REFERENCES timelines(timeline_id),
    step          INTEGER NOT NULL,
    record_type   TEXT NOT NULL, -- 'entity' | 'edge' | 'alias'
    subject_key   TEXT NOT NULL, -- 'char_arthur', 'char_arthur:stance->char_merlin', 'char_merlin:the old wizard'
    relation_type TEXT,          -- predicate for 'edge' ('stance', 'kinship', 'debt'); NULL for entity/alias
    source_id     TEXT,          -- entity_id for entity/alias; source_id for edge
    target_id     TEXT,          -- target_id for edge
    is_tombstone  INTEGER NOT NULL DEFAULT 0,
    payload       TEXT NOT NULL  -- Full materialized JSON
);

CREATE INDEX IF NOT EXISTS idx_revisions_lookup
    ON graph_revisions(timeline_id, record_type, subject_key, step DESC, revision_id DESC);

CREATE INDEX IF NOT EXISTS idx_revisions_timeline_step
    ON graph_revisions(timeline_id, step DESC);

CREATE INDEX IF NOT EXISTS idx_revisions_edge_type
    ON graph_revisions(timeline_id, record_type, relation_type, source_id, target_id);

-- 3. Tier 5 Voice Exemplars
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
    seq          INTEGER NOT NULL DEFAULT 0, -- preserves same-step insertion order
    predicate    TEXT NOT NULL DEFAULT 'event',
    summary      TEXT NOT NULL,
    location_id  TEXT,
    salience     REAL NOT NULL DEFAULT 5.0,
    participants TEXT NOT NULL DEFAULT '{}', -- JSON map: entity_id -> role
    witnesses    TEXT NOT NULL DEFAULT '[]', -- JSON list of entity_ids
    metadata     TEXT NOT NULL DEFAULT '{}',
    embedding    BLOB NOT NULL DEFAULT X'',
    PRIMARY KEY (timeline_id, episode_id)
);

CREATE INDEX IF NOT EXISTS idx_episodes_lookup
    ON episodes(timeline_id, step DESC, seq DESC);

-- 5 & 6. Unified Epistemic States & Common-Knowledge Groups (Schema v3)
CREATE TABLE IF NOT EXISTS epistemic_states (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    timeline_id        TEXT NOT NULL REFERENCES timelines(timeline_id),
    step               INTEGER NOT NULL,
    scope              TEXT NOT NULL DEFAULT 'chain',        -- 'chain' | 'group' | 'public'
    observer_chain     TEXT NOT NULL DEFAULT '',             -- 'bob' | 'bob>alice' (when scope='chain')
    belief_order       INTEGER NOT NULL DEFAULT 1,           -- len(chain) for 'chain'; 0 for 'group'/'public'
    target_type        TEXT NOT NULL,                        -- 'entity' | 'edge' | 'alias' | 'episode'
    target_key         TEXT NOT NULL,                        -- graph_revisions.subject_key or episodes.episode_id
    status             TEXT NOT NULL DEFAULT 'active',       -- 'active' | 'forgotten' | 'suppressed'
    source             TEXT NOT NULL DEFAULT 'perception',   -- 'perception' | 'testimony' | 'inference' | 'memory' | 'imagination' | 'narration'
    representation     TEXT NOT NULL DEFAULT 'explicit',     -- 'explicit' | 'implicit'
    as_of_step         INTEGER,                              -- watermark into ground-truth history
    believed_payload   TEXT,                                 -- optional JSON override
    is_deceptive       INTEGER NOT NULL DEFAULT 0,           -- 1 if deceptive/false cover story override
    believed_embedding BLOB NOT NULL DEFAULT X'',            -- zero-leak embedding for overridden episodes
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
CREATE INDEX IF NOT EXISTS idx_epistemic_group_entity
    ON epistemic_group_members(entity_id, epistemic_id);

-- 7. FTS5 Summary Index & Sync Triggers for Bounded Candidate Pre-Filtering
CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    timeline_id UNINDEXED,
    episode_id UNINDEXED,
    summary
);

CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
    DELETE FROM episodes_fts WHERE rowid = NEW.rowid;
    INSERT INTO episodes_fts(rowid, timeline_id, episode_id, summary)
    VALUES (NEW.rowid, NEW.timeline_id, NEW.episode_id, NEW.summary);
END;

CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
    DELETE FROM episodes_fts WHERE rowid = OLD.rowid;
END;

CREATE TRIGGER IF NOT EXISTS episodes_au AFTER UPDATE OF summary ON episodes BEGIN
    DELETE FROM episodes_fts WHERE rowid = OLD.rowid;
    INSERT INTO episodes_fts(rowid, timeline_id, episode_id, summary)
    VALUES (NEW.rowid, NEW.timeline_id, NEW.episode_id, NEW.summary);
END;

-- 8. Store Metadata (Embedder Provenance, Dimension Tracking & Bible Sync Watermarks)
CREATE TABLE IF NOT EXISTS store_metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- 9. Actor Commitments Ledger (Schema v4)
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

-- 9. Lineage-Aware Step Checkpoints (for Resumable Pipelines & plan_resume)
CREATE TABLE IF NOT EXISTS step_checkpoints (
    timeline_id   TEXT NOT NULL REFERENCES timelines(timeline_id),
    step          INTEGER NOT NULL,
    content_hash  TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (timeline_id, step)
);
```

---

## 3. The Recursive CTE Lineage Engine with Windowed Trajectory

Point-in-time state resolution is executed in a single recursive CTE that simultaneously resolves active records (`rn = 1`) and extracts historical trajectory:

```sql
WITH RECURSIVE lineage(timeline_id, parent_id, max_step, depth) AS (
    SELECT timeline_id, parent_id, :cutoff_step, 0
    FROM timelines
    WHERE timeline_id = :timeline_id
    UNION ALL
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
    SELECT
        r.revision_id,
        r.timeline_id,
        r.step,
        r.record_type,
        r.subject_key,
        r.relation_type,
        r.source_id,
        r.target_id,
        r.is_tombstone,
        r.payload,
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
    SELECT
        revision_id,
        timeline_id,
        step AS valid_from_step,
        record_type,
        subject_key,
        relation_type,
        source_id,
        target_id,
        is_tombstone,
        payload,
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
SELECT
    record_type,
    subject_key,
    relation_type,
    source_id,
    target_id,
    valid_from_step,
    first_seen_step,
    payload,
    revision_count,
    prior_payload,
    prior_step,
    prior_is_tombstone
FROM ranked_revisions
WHERE rn = 1 AND is_tombstone = 0;
```

### Why this architecture is fast and robust:
1. `step_deduped` (`step_rn = 1`): If a child branch overrides a record at the exact same `step` as its parent, the parent row at that `step` is deduplicated before windowing so `prior_payload` and `revision_count` remain uncorrupted.
2. `depth ASC`: Revisions made on the child branch (`depth = 0`) strictly supersede parent revisions.
3. `r.step <= l.max_step`: Parent revisions committed *after* `fork_step` are completely invisible to the child branch.
4. `rn = 1`: Picks the latest revision for each key in sub-millisecond execution while `prior_payload` preserves the preceding state without requiring a second database query.
5. **Episodic Isolation**: Events are not forced into key-value entity states, eliminating prompt bloat and schema decay.

---

## 4. Modular Subsystem Map (`src/canonarc/`)

| Module | Responsibility |
| :--- | :--- |
| `models/` | Focused Pydantic v2 schema modules using the Input / Record / Projected split: `EntityInput` / frozen `EntityRecord` / `ProjectedEntity`, `AliasInput` / frozen `AliasRecord`, frozen `DirectedEdgeRecord`, `EpisodeInput` / frozen `EpisodeRecord` / `ProjectedEpisode`, plus internal `EntityPatch` / `EdgePatch` / `GraphPatch`, `StepDelta.to_graph_patch()`, commitment records (`CommitmentRecord`, `ObservedBehavior`, `ContradictionRecord`), and verification/scorecard models (`VerificationIssue`, `VerificationScorecard`). Ground-truth records never carry POV mask metadata. Re-exports the public model surface from `models/__init__.py`. |
| `policy.py` | Pure, JSON-serializable `WorldPolicy` tree (`GraphPolicy`, `VoicePolicy`, `EpisodicPolicy`, `VerificationPolicy`, `TextPolicy`, `FuzzyEntityGuardConfig`), `TierProfile`, and `WorldPolicy.full()/state_only()/lexicon_only()` factories. Prompt/schema configuration lives in Layer 3 `workflows/extraction.py`. |
| `observability/` | Layer 0 write-side `ObservabilityPolicy` protocol (`requires_active_state`) and `ExplicitWitnessPolicy` (default, no active-state read). Spatial `CoLocationObservabilityPolicy` lives in Layer 2 `canonarc.epistemics`. |
| `store/` | `StorageBackend` protocol with 8 typed repositories (`graph`, `epistemics`, `episodes`, `voice`, `commitments`, `timelines`, `checkpoints`, `metadata`), shared pure domain kernel (`_kernel.py`), `InMemoryBackend` (`memory.py`), SQLite implementation under `store/sqlite/` (`SQLiteStore`), and backend-agnostic `SpeculativeStoreOverlay` (`overlay.py`, used by `timeline.speculate()`). `GraphRepo` accepts only `apply_patch(GraphPatch)` (tombstones included), `EpisodeRepo` consumes `EpisodeQuery`, and POV filters use `ObserverFilter`. `WatermarkedRevisionRow.rev_state` exposes decoded state; the storage layer never imports `StepDelta`, `World`, or `Timeline`. |
| `embedders.py` | `Embedder` protocol, `OfflineNgramEmbedder` (CJK + signed hashing), `CallableEmbedder`, `OpenAICompatibleEmbedder`, `OllamaEmbedder` |
| `voice/` | `IngestionGate`, `VoiceBank`, dyadic `VoiceTarget` & `resolve_speaker_voice_targets` (`targets.py`), and `VoiceQualityScorer` (`gate`, `bank`, `scoring`) |
| `episodic.py` | `EpisodeRanker` protocol over `ProjectedEpisode`, `DefaultEpisodeRanker`, `EpisodicScoringPolicy`, and `EpisodeConsolidator` implementations |
| `lexical/` | Unified Layer 2 lexical subsystem: `MentionResolver` & `DefaultLexicalResolver` (`resolver.py`), normalization (`normalization.py`), fuzzy matching guard (`fuzzy_guard.py`), stem/suffix helpers (`stems.py`, `suffixes.py`), and morphological inflection protocol (`inflections.py`: `InflectionGenerator`, `InflectionRequest`, `CallableInflectionGenerator`, `generate_inflections_batch`). |
| `text_units.py` | Shared Unicode / CJK word-boundary matching (`has_cjk`, `tokenize_units`, `phrase_boundary_regex`, `phrase_boundary_pattern`) used across lexical resolution, voice gating, and verification. |
| `json_utils.py` | Shared JSON fence stripping (`strip_json_fences`). |
| `extractors/` | `DeltaExtractor`, `JsonCompletionClient`, `CallableExtractor`, `OpenAICompatibleExtractor`, `CachedDeltaExtractor` (atomic cache writes + thread-isolated per-miss usage capture), `call_and_parse_json`, and usage tracking (`UsageCollector`, `TokenUsage`, `record_usage`) |
| `hooks.py` | `EngineHooks` & `BaseEngineHooks` lifecycle callbacks (commit, rollback, branch, gate rejection, entity merge, episode consolidation) |
| `presets/` | Layer 3 `PromptAdapter` implementations (`InteractiveFictionAdapter`, `TranslationAdapter`, `SimulationAdapter`, `ConversationalAdapter`, `NarrativeToMAdapter`, `SituatedPromptAdapter`), plus pure `WorldPolicy` factories in `configs.py` with tailored `VerificationPolicy` defaults. Adapters own no `WorldPolicy`; call `adapter.render(ctx)` for prompt rendering and `adapter.extraction_schema(config)` for schema pruning. |
| `bible/` | Sequential LLM Series Bible bootstrapping (`builder` with `BibleBuildConfig`), lossless CSV/JSON/Markdown export, idempotent diff/upsert sync (`export`, `parsers`, `sync`, `models`), and typed drift-rule proposals (`drift.py`) aggregated from verification scorecards |
| `verify/` | Unified Layer 3 verification engine (`context`, `scorecard`, `formatting`, `runner`, `rules_localization`, `rules_script`, `rules_placeholders`, `rules_translation_qa`, `rules_register_voice`, `rules_epistemic`, `rules_epistemic_probe`, `rules_ledger`) computing dimension-weighted `VerificationScorecard`s |
| `engine/` | Immutable `World` composition root (`WorldPlugins`, `with_policy`, `with_plugins`), internal `EngineContext` bundle, `Timeline` handles with no `World` reference, `StepTransaction` (retrieval + staging + atomic commit only), immutable `TimelineSnapshot`, in-memory `SnapshotOverlay` (`timeline.overlay()`), full Tier 1–6 `SpeculativeTimeline` (`timeline.speculate()`), and the two-phase `WritePipeline` (`prepare` outside the DB transaction, `persist` inside it with optimistic revision-stamp verification) plus embeddings, seeding, merging, consolidation, resume, and services under `engine/services/`. |
| `epistemics/` | Cohesive Layer 2 POV/epistemic subsystem: `pov.py` (`POVSpec` including `public()` / `reader()` / `from_label()`, `ResolvedPOV`), `co_location.py` (`CoLocationObservabilityPolicy`), `resolver.py` (`resolve_pov`, `resolve_pov_chains`, `ChainResolution`, `AliasBeliefValue`), `diff.py` (`epistemic_diff`), `prefix_trace.py` (`trace_prefixes`, `PrefixSupportTrace`), `propagation.py`, `trajectory.py` (`trace_gap_trajectory`), `_cache.py` (`POVCache`), and `projector.py` (`EpistemicProjector` and all POV mention/graph/episode projection). `EpistemicService` lives in `engine/services/epistemics.py`. |
| `workflows/` | Layer 3 toolkits: `StepRunner`/`StepTrace`, speculative best-of-`N` (`_best_of_n.py`), verification traces, extraction prompting/schema/normalization (`extraction.py`, `_normalization.py`, `_normalization_entities.py`, `_vocabulary.py`), situated intent synthesis (`intent/`), usage/cost traces (`traces.py`), LLM episode consolidation (`consolidation.py`), LLM voice scoring (`voice.py`), and LLM inflection generation (`inflection.py`). |
| `keys.py` | Canonical key builders and parsers (`edge_subject_key`, `alias_subject_key`, `masked_entity_id`, `canonical_observer_chain`) |
| `text_masking.py` | Offset-preserving markup/placeholder masking (`mask_ignored_spans`) and prose stripping (`strip_ignored_spans`) |
| `tom/` | Layer 3 Theory-of-Mind toolkit: presence/absence cohorts (`get_presence_segments`, `get_absence_intervals`, `get_segment_cohort`, `detect_joining_participants`, `find_unobserved_episodes`), recap/overhearing linking (`link_recap_or_overhearing`), exact finite constraint spaces (`ConstraintSpace`, `SubsetCountConstraint`, `revise_edge_credence`), POV-conditioned goal inversion (`infer_actor_goals`), commitment/facade contradiction detection (`ContradictionDetector`), and the timeline-bound `ToMService` facade. |
| `cli/` | `canonarc` CLI inspector package (`tree`, `inspect`, `epistemic-diff`, `trace-gaps`, `diff`, `history`, `export`, `import`, `verify`, `duplicates`, `merge`) |

---

## 5. Unified Write Pipeline & Narrow Storage Boundaries

All Tier 1–6 writes flow through `engine.pipeline.WritePipeline` using a single
immutable `StepCommitBatch`. The pipeline is explicitly two-phase so network I/O
never runs under the storage write lock:

```text
StepDelta / episodes / exemplars / epistemics
                    │
                    ▼
        StepCommitBatch(delta=..., exemplars=...)
                    │
                    ▼
  WritePipeline.prepare(timeline_id, step, batch)   # OUTSIDE any transaction
    1. hooks.on_before_commit(...)
    2. tier gating + flashback filtering
    3. prepare episodes -> batch-embed summaries
    4. if observability.requires_active_state:
         graph.get_active_state -> derive_epistemics once
         -> batch-embed episode override summaries
    5. voice gate + batch embedding (if exemplars)
    6. project GraphPatch
    -> PreparedWriteBatch

                    │
                    ▼
  with store.transaction():                          # ONE atomic transaction
  WritePipeline.persist(prepared)
        episodes.insert(...)
        epistemics.record_updates(..., embeddings=...)
        graph.apply_patch(..., graph_patch) iff not graph_patch.is_empty
        voice.insert(...) iff exemplars
        checkpoints.record(...) iff batch.record_checkpoint
                    │
                    ▼
  WritePipeline.emit_after_commit(...)               # after clean commit
```

Consequences:

- `Timeline.commit_step()` merges `episodes` into `delta.episodes` **before** entering
  the pipeline, so a step can never apply its delta twice.
- `Timeline.episodes.index(step, episodes)` and `Timeline.epistemics.record(step, updates)`
  both construct a `StepCommitBatch` and delegate to `WritePipeline`, guaranteeing
  identical tier gating, override embedding, observability, and hook behavior.
- `EngineContext` is the internal composition root passed to timeline-bound engine
  services; it is no longer exported or reachable via `Timeline.runtime`. Layer 3
  code uses `Timeline.policy`, `Timeline.text_processor`, `Timeline.snapshot(...)`,
  and the `Timeline` services.
- Storage boundaries expose typed values (`GraphPatch`, `EpisodeQuery`,
  `ObserverFilter`) rather than engine-level write payloads.

```text
EngineContext ──► StorageBackend
   │                    ├─ GraphRepo.apply_patch(GraphPatch)
   │                    ├─ EpisodeRepo.get_lineage_candidates(tl, cutoff, EpisodeQuery)
   │                    ├─ EpistemicRepo.record_updates(...)
   │                    └─ EpisodeRepo.insert(...)
   └─ pipeline / retrieval / epistemics.projector / epistemics.service
```

`CachedDeltaExtractor` captures each cache miss inside a locally-scoped
`UsageCollector`; the collector is a `ContextVar`-backed, thread/task-isolated sink,
so concurrent misses on a shared extractor cannot observe one another's token
counts. Custom extractors that do not emit `record_usage` events fall back to
exactly one billed call measured by wall-clock latency — no shared `total_usage`
snapshot/diffing remains anywhere in the package.
