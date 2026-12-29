# API Reference

`canonarc` is organized in layers. Import order in this reference mirrors that
architecture:

| Layer | Package | Responsibility |
| :--- | :--- | :--- |
| **Layer 0** | `canonarc.policy`, `canonarc.models` | Pure, serializable policy values and Input / Record / Projected Pydantic schemas. No I/O. |
| **Layer 1** | `canonarc.store` | `StorageBackend` protocol with typed repositories, the SQLite implementation, and the backend-agnostic `SpeculativeStoreOverlay`. Never imports `World`/`Timeline`. |
| **Layer 2** | `canonarc.engine`, `canonarc.epistemics` | Immutable `World` composition root, `Timeline` handles and services, retrieval, the two-phase `WritePipeline`, snapshot API, and the POV/epistemic subsystem. |
| **Layer 3** | `canonarc.presets`, `canonarc.workflows`, `canonarc.bible`, `canonarc.verify`, `canonarc.tom` | Prompt adapters, LLM orchestration (`StepRunner`), Series Bible I/O, dimension-weighted verification, and Theory-of-Mind toolkits. |

### Contents

- [Package Root (`canonarc`)](#package-root-canonarc)
- [Layer 0 — Policy (`canonarc.policy`)](#layer-0--policy-canonarcpolicy)
- [Layer 0 — Models (`canonarc.models`)](#layer-0--models-canonarcmodels)
- [Layer 1 — Storage (`canonarc.store`)](#layer-1--storage-canonarcstore)
- [Layer 2 — Engine (`canonarc.engine`)](#layer-2--engine-canonarcengine) & [Timeline Services](#timeline-services)
- [Layer 2 — Epistemics (`canonarc.epistemics`)](#layer-2--epistemics-canonarcepistemics)
- [Layer 3 — Workflows (`canonarc.workflows`)](#layer-3--workflows-canonarcworkflows)
- [Layer 3 — Prompt Adapters (`canonarc.presets`)](#layer-3--prompt-adapters-canonarcpresets)
- [Layer 3 — Series Bible (`canonarc.bible`)](#layer-3--series-bible-canonarcbible)
- [Layer 3 — Verification (`canonarc.verify`)](#layer-3--verification-canonarcverify)
- [Layer 3 — Theory of Mind (`canonarc.tom`)](#layer-3--theory-of-mind-canonarctom)
- [Extension Protocols, Plugins & Adapters](#extension-protocols-plugins--adapters)
- [CLI Reference (`canonarc`)](#cli-reference-canonarc)

A minimal current entrypoint:

```python
from canonarc import POVSpec, RetrievalQuery, World

with World("story_save.sqlite") as world:
    timeline = world.timeline("main")
    ctx = timeline.retrieve_context(
        85,
        RetrievalQuery(text=scene_text, pov=POVSpec.single("char_arthur")),
    )
    timeline.commit_step(85, delta=my_step_delta)
```

---

## Package Root (`canonarc`)

```python
from canonarc import (
    __version__,
    # Layer 2 composition, timeline handles & overlays
    World, WorldPlugins, WorldPolicy, Timeline, TimelineSnapshot, SnapshotOverlay,
    SpeculativeTimeline, StepTransaction, POVSpec, PrefixSupport, PrefixSupportTrace,
    RetrievalQuery, StepCoordinates, TextProcessor,
    VerificationDimension, VerificationExportFormat, VerificationIssue,
    VerificationPolicy, VerificationScorecard, VerificationSeverity,
    # Layer 1 storage
    SQLiteStore, StorageBackend,
    # Model surface (Layer 0)
    AliasRecord, CommitResult, DirectedEdgeRecord, EntityRecord, EpisodeInput,
    EpisodeRecord, EpisodeEpistemicMeta, EpistemicUpdate, FuzzyEntityMatch,
    ResolvedBelief, StepContext, StepDelta, VoiceExemplar,
    # Extension protocols
    EngineHooks, ObservabilityPolicy,
)
```

The package root intentionally exposes only Layer 0–2 entrypoints. Layer 3
toolkits live in their subpackages (`canonarc.workflows`, `canonarc.presets`,
`canonarc.bible`, `canonarc.verify`, `canonarc.tom`) so importing the core
never pulls in prompt/LLM code.

---

## Layer 0 — Policy (`canonarc.policy`)

All policy objects are frozen dataclasses and JSON-serializable. They contain no
runtime plugins, no I/O, and no LLM/prompting configuration.

```python
@dataclass(frozen=True)
class WorldPolicy:
    graph: GraphPolicy = GraphPolicy()
    epistemic_default: Literal["closed", "open"] = "open"
    voice: VoicePolicy = VoicePolicy()
    episodic: EpisodicPolicy = EpisodicPolicy()
    verification: VerificationPolicy = VerificationPolicy()
    fuzzy_guard: FuzzyEntityGuardConfig = FuzzyEntityGuardConfig()
    text: TextPolicy = TextPolicy()
    on_embedder_mismatch: Literal["raise", "warn", "reindex", "ignore"] = "warn"

    @classmethod
    def full(cls, **overrides) -> WorldPolicy: ...
    @classmethod
    def state_only(cls, **overrides) -> WorldPolicy: ...
    @classmethod
    def lexicon_only(cls, **overrides) -> WorldPolicy: ...
```

- **`WorldPolicy.full()`** — Tiers 1–6 (default).
- **`WorldPolicy.state_only()`** — Tiers 1–4 (entities, aliases, edges, rolling state).
- **`WorldPolicy.lexicon_only()`** — Tiers 1 + 4 (glossary, aliases, inflections, checkpoints).
- Overrides are applied with `dataclasses.replace`, e.g.
  `WorldPolicy.full(epistemic_default="closed")`.

### `GraphPolicy`

```python
@dataclass(frozen=True)
class GraphPolicy:
    profile: TierProfile = TierProfile.FULL
    enabled_tiers: tuple[int, ...] | None = None
    edge_layer_order: tuple[str, ...] = ("stance", "facade")
    facade_relation: str = "facade"
    entity_disguise_key: str = "disguise"
    exemplar_persona_key: str = "persona"
    masked_entity_kind: str = "character"

    @property
    def active_tiers(self) -> frozenset[int]: ...
    def has_tier(self, tier: int) -> bool: ...

    @classmethod
    def full(cls, **kwargs) -> GraphPolicy: ...
    @classmethod
    def state_only(cls, **kwargs) -> GraphPolicy: ...
    @classmethod
    def lexicon_only(cls, **kwargs) -> GraphPolicy: ...
    @classmethod
    def with_tiers(cls, tiers: Iterable[int], **kwargs) -> GraphPolicy: ...
```

`TierProfile` (`canonarc.policy`) declares the built-in tier sets:

| Profile | Active tiers | Use case |
| :--- | :--- | :--- |
| `TierProfile.LEXICON_ONLY` | 1, 4 | Non-fiction / terminology glossaries |
| `TierProfile.STATE_ONLY` | 1–4 | Lightweight fiction, UI/dialogue localization |
| `TierProfile.FULL` | 1–6 | Full narrative memory |

Tier 1 must always remain active; invalid tier values raise `ValueError` at
construction time. Because the SQLite schema is unified, a database created under
`LEXICON_ONLY` can be reopened under `FULL` with no migration.

### `VoicePolicy`

```python
@dataclass(frozen=True)
class VoicePolicy:
    min_words: int = 12
    max_words: int = 60
    min_distinctiveness: float = 0.40
    min_quality: float = 8.0
    hard_filter_keys: tuple[str, ...] = ("register",)
    soft_boost_weights: tuple[tuple[str, float], ...] = (("tone", 0.15),)
    addressee_boost: float = 0.10
    quality_weight: float = 0.05
    fallback_on_empty_hard_filter: bool = True
    hard_filter_mismatch_penalty: float = 0.25
    hard_filter_fallback_note: str = "[Note: different {keys}]"
    max_similarity: float = 1.0
    enforce_gate1_on_commit: bool = False
```

`soft_boost_weights` also accepts a `Mapping[str, float]` and is normalized to a
tuple of pairs. `hard_filter_keys` is normalized to a tuple. `max_similarity`
(in `(0.0, 1.0]`, default `1.0` = disabled) enables Gate-1 lexical similarity
deduplication against a speaker's existing exemplars. `enforce_gate1_on_commit`
(default `False`) runs full Gate 1 (length, distinctiveness, and similarity) on
direct `commit_step()` / `voice.index()` writes unless `bypass_gate=True`.

### `EpisodicPolicy` & `EpisodicScoringPolicy`

```python
@dataclass(frozen=True)
class EpisodicScoringPolicy:
    provenance_bonus: float = 1.0
    multi_entity_overlap_score: float = 0.60
    single_entity_overlap_score: float = 0.30
    location_bonus: float = 0.25
    semantic_weight: float = 0.40
    salience_weight: float = 0.25
    recency_weight: float = 0.20
    base_decay_rate: float = 0.04
    salience_decay_resistance: float = 0.90
    testimony_without_summary: Literal["verbatim", "stub", "omit"] = "omit"

@dataclass(frozen=True)
class EpisodicPolicy:
    scoring: EpisodicScoringPolicy = EpisodicScoringPolicy()
    consolidation: ConsolidationConfig = ConsolidationConfig()
```

`testimony_without_summary` controls how a testimony-only episode without a
relayed summary is rendered: `"omit"` (default, drop it), `"stub"` (safe
placeholder), or `"verbatim"` (opt back into the ground-truth summary).

### `ConsolidationConfig`

```python
@dataclass(frozen=True)
class ConsolidationConfig:
    max_salience: float = 4.0
    min_episodes: int = 3
    max_episodes_per_batch: int = 30
    predicate: str = "consolidated_summary"
    salience: float | None = None
    default_salience: float = 6.0
    max_participants: int | None = 5
    preserve_provenance: bool = True
    preserve_deceived: bool = True
    epistemic_merge: Literal["union", "intersection"] = "union"
    anchor_step: Literal["last_target", "current"] = "last_target"
    force: bool = False
```

### `VerificationPolicy`

```python
@dataclass(frozen=True)
class VerificationPolicy:
    dimension_weights: Mapping[VerificationDimension, float] = {d: 1.0 for d in ...}
    fail_on: VerificationSeverity = "error"
    check_masked_morphology: bool = True
    default_observer_povs: Literal[
        "co_present", "public", "reader", "co_present_and_public"
    ] = "co_present"
    fact_predicates: tuple[str, ...] = ()
```

- `dimension_weights` weights the six verification dimensions; `weight(dimension)` reads a weight with a `1.0` fallback.
- `fail_on` is the minimum issue severity that makes `VerificationScorecard.passed` false.
- `check_masked_morphology` enables the disguised-entity morphological-agreement gate for gendered/honorific target languages.
- `default_observer_povs` selects the Dual-POV leak gate's observers when a caller does not pass `observer_povs`.
- `fact_predicates` declares domain `EpisodeRecord` predicates checked by `LedgerFactConsistencyRule`.

### `TextPolicy`

```python
@dataclass(frozen=True)
class TextPolicy:
    ignore_patterns: tuple[str, ...] = ()
```

`ignore_patterns` accepts `str` or compiled `re.Pattern` objects and is
normalized to regex **strings** so the policy stays serializable. The vetted
`COMMON_MARKUP_PATTERNS` / `COMMON_PLACEHOLDER_PATTERNS` bundles live in
`canonarc.text_masking`.

### `FuzzyEntityGuardConfig`

```python
@dataclass(frozen=True, slots=True)
class FuzzyEntityGuardConfig:
    max_edit_distance: int = 0          # 0 disables the guard
    mode: Literal["canonicalize", "warn"] = "canonicalize"
    min_length: int = 5
    same_initial: bool = True
    same_kind: bool = True
    record_alias: bool = True
```

### Module constants

- `DEFAULT_WORLD_POLICY` — `WorldPolicy()`.
- `DEFAULT_EPISODIC_POLICY` — `EpisodicScoringPolicy()`.
- `ALL_TIERS`, `PROFILE_TIERS`.

---

## Layer 0 — Models (`canonarc.models`)

Models follow an **Input / Record / Projected** split:

- **`*Input`** — write-side payloads an extractor or caller may produce.
- **`*Record`** — stored ground truth with engine-managed coordinates.
- **`*Projected`** — POV-projected views that may carry mask/annotation metadata.

Ground-truth records never carry disguise/POV mask metadata.

### Entity, alias, and edge records

```python
class EntityInput(BaseModel):
    entity_id: str
    kind: str = "character"          # 'character', 'location', 'faction', 'organization', 'artifact', 'item', 'term'
    canonical_name: str
    base_attributes: dict[str, Any] = {}
    state: dict[str, Any] = {}
    private_state: dict[str, Any] = {}
    caused_by_episode_id: str | None = None
    reason: str | None = None

class EntityRecord(EntityInput):
    valid_from_step: int = 0
    valid_to_step: int | None = None
    first_seen_step: int | None = None
    prior_state: dict[str, Any] | None = None
    prior_step: int | None = None
    revision_count: int = 1

class ProjectedEntity(EntityRecord):
    is_masked: bool = False
    masked_real_entity_id: str | None = None
    disguised_as: str | None = None      # set when the POV observer pierces a disguise

class AliasInput(BaseModel):
    alias: str
    entity_id: str
    kind: Literal["permanent", "epithet", "disguise", "title", "inflection"] = "epithet"
    lang: str | None = None
    persona_name: str | None = None

class AliasRecord(AliasInput):
    valid_from_step: int = 0
    valid_to_step: int | None = None

class DirectedEdgeRecord(BaseModel):
    source_id: str
    target_id: str
    relation_type: str = "stance"
    state: dict[str, Any] = {}
    valid_from_step: int = 0
    valid_to_step: int | None = None
    first_seen_step: int | None = None
    caused_by_episode_id: str | None = None
    reason: str | None = None
    prior_state: dict[str, Any] | None = None
    prior_step: int | None = None
    revision_count: int = 1
```

Standard ID prefixes are exported as `ENTITY_KIND_PREFIXES` / `ENTITY_KIND_HEADINGS`
(`char_`, `loc_`, `fac_`, `org_`, `item_`, `term_`).

### Episode records

```python
class EpisodeInput(BaseModel):
    episode_id: str = ""
    predicate: str = "event"
    summary: str
    participants: dict[str, str] = {}      # entity_id -> semantic role
    witnesses: list[str] = []              # compiled into group/chain epistemic rows on write
    location_id: str | None = None
    story_time: int | float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None
    salience: float = 5.0                  # [0.0, 10.0]
    metadata: dict[str, Any] = {}

class EpisodeRecord(EpisodeInput):
    timeline_id: str = "main"
    step: int = 0
    seq: int = 0                           # preserves same-step insertion order
    consolidated_from: list[str] = []
    match_score: float = 0.0               # retrieval-only annotation

@dataclass(frozen=True)
class ProjectedEpisode:
    episode: EpisodeRecord                # summary/location already substituted for POV
    embedding: bytes                      # already redacted/substituted
    recency_anchor_step: int
    suppress_location_bonus: bool = False
    provenance: EpisodeEpistemicMeta | None = None
    is_common_knowledge: bool = False
```

Because `ProjectedEpisode` is fully prepared before any ranker runs, custom
`EpisodeRanker` plugins can never observe unseen ground-truth summaries,
locations, or embeddings.

### Deltas & graph patches

```python
class EntityDelta(BaseModel):
    entity_id: str
    canonical_name: str | None = None
    kind: str | None = None
    base_attributes: dict[str, Any] = {}
    state: dict[str, Any] = {}
    private_state: dict[str, Any] = {}
    merge_state: bool = True
    add_aliases: list[str | AliasInput] = []
    remove_aliases: list[str] = []
    remove: bool = False
    caused_by_episode_id: str | None = None
    reason: str | None = None

class EdgeDelta(BaseModel):
    source_id: str
    target_id: str
    relation_type: str = "stance"
    state: dict[str, Any] = {}
    merge: bool = True
    remove: bool = False
    caused_by_episode_id: str | None = None
    reason: str | None = None

class StepDelta(BaseModel):
    entities: list[EntityDelta] = []
    edges: list[EdgeDelta] = []
    episodes: list[EpisodeInput] = []
    epistemic_updates: list[EpistemicUpdate] = []
    is_flashback: bool = False
    story_time: int | float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None

    def to_graph_patch(self) -> GraphPatch: ...
```

`EntityPatch` / `EdgePatch` are internal engine write shapes (they add
`replace_*` / tombstone semantics). `GraphPatch` is the backend-neutral Tier 1–4
mutation payload:

```python
class GraphPatch(BaseModel):
    entities: list[EntityPatch] = []
    edges: list[EdgePatch] = []

    @property
    def is_empty(self) -> bool: ...
```

### Epistemic models

```python
EpistemicScope = Literal["chain", "group", "public"]
EpistemicStatus = Literal["active", "forgotten", "suppressed"]
EpistemicSource = Literal["perception", "testimony", "inference", "memory", "imagination", "narration"]
EpistemicRepresentation = Literal["explicit", "implicit"]
TruthStatus = Literal["aligned", "stale", "deceived", "false", "unknown"]
TargetType = Literal["entity", "edge", "alias", "episode"]
RecapCompleteness = Literal["full", "partial"]

class EpistemicUpdate(BaseModel):
    scope: EpistemicScope = "chain"
    observer_chain: list[str] = []       # required for scope='chain'
    group_members: list[str] = []        # required for scope='group'
    target_type: TargetType
    target_key: str
    status: EpistemicStatus = "active"
    source: EpistemicSource = "perception"
    representation: EpistemicRepresentation = "explicit"
    as_of_step: int | None = None
    believed_payload: dict[str, Any] | None = None
    is_deceptive: bool = False
    metadata: dict[str, Any] = {}
```

`EpistemicUpdate` validates scope/field exclusivity: `chain` requires a non-empty
`observer_chain` and no `group_members`; `group` requires `group_members` and no
`observer_chain`; `public` requires both to be empty.

```python
class ResolvedBelief(BaseModel):
    observer_chain: list[str]
    belief_order: int
    scope: EpistemicScope
    target_type: TargetType
    target_key: str
    status: EpistemicStatus
    source: EpistemicSource
    representation: EpistemicRepresentation
    truth_status: TruthStatus
    as_of_step: int | None
    formed_at_step: int
    believed_value: dict[str, Any] | str
    ground_truth_value: dict[str, Any] | str | None

class BeliefGap(BaseModel):
    target_type: TargetType
    target_key: str
    gap_kind: Literal["missing", "stale", "deceived", "false", "divergent"]
    observer_a_belief: ResolvedBelief | None = None
    observer_b_belief: ResolvedBelief | None = None
    ground_truth_value: dict[str, Any] | str | None = None

class EpistemicDiffReport(BaseModel):
    timeline_id: str
    step: int
    observer_a: str
    observer_b: str
    perspective: Literal["subjective", "omniscient"]
    gaps: list[BeliefGap] = []

class TargetAwarenessReport(BaseModel):
    timeline_id: str
    step: int
    target_type: TargetType
    target_key: str
    is_public: bool = False
    direct_aware: list[str] = []
    indirect_aware: list[str] = []
    aware_by_source: dict[EpistemicSource, list[str]] = {}
    deceived: list[str] = []
    forgotten: list[str] = []
    suppressed: list[str] = []
    ignorant: list[str] = []
    has_divergent_belief: bool = False
    # Properties: .aware, .unaware
```

`extract_episode_override_summary(believed_payload, metadata=None) -> str | None`
returns `believed_payload["summary"]` or `metadata["relayed_summary"]`.

```python
EpistemicTransitionKind = Literal[
    "gap_opened", "gap_closed", "deception_started", "deception_pierced", "stale_diverged"
]

class EpistemicTurningPoint(BaseModel):
    step: int
    kind: EpistemicTransitionKind
    target_type: TargetType
    target_key: str
    status_a: str
    status_b: str
    summary_a: str | None = None
    summary_b: str | None = None
    caused_by_episode_id: str | None = None

class EpistemicTrajectoryReport(BaseModel):
    timeline_id: str
    observer_a_label: str
    observer_b_label: str
    start_step: int
    end_step: int
    turning_points: tuple[EpistemicTurningPoint, ...] = ()
    final_diff: EpistemicDiffReport
```

### Commitment, contradiction & verification models

```python
CommitmentPolarity = Literal["affirm", "deny", "include", "exclude", "promise"]

class CommitmentRecord(BaseModel):
    commitment_id: str
    actor_id: str
    predicate: str
    polarity: CommitmentPolarity
    target_ids: tuple[str, ...] = ()
    scope: str | None = None
    step: int
    episode_id: str | None = None
    metadata: dict[str, Any] = {}

class ObservedBehavior(BaseModel):
    actor_id: str
    predicate: str
    polarity: CommitmentPolarity
    target_ids: tuple[str, ...] = ()
    step: int
    episode_id: str | None = None

class ContradictionRecord(BaseModel):
    actor_id: str
    kind: Literal["commitment_breach", "facade_reversal"]
    prior_step: int
    step: int
    target_ids: tuple[str, ...]
    commitment: CommitmentRecord | None = None
    behavior: ObservedBehavior | None = None
    intervening_episode_ids: tuple[str, ...] = ()
    summary: str = ""

VerificationDimension = Literal[
    "terminology_fidelity", "script_and_structure", "register_compliance",
    "voice_similarity", "epistemic_safety", "ledger_consistency",
]
VerificationSeverity = Literal["info", "warning", "error"]

class VerificationIssue(BaseModel):
    rule_id: str
    code: str | None = None
    dimension: VerificationDimension
    severity: VerificationSeverity
    message: str
    step: int | None = None
    entity_ids: tuple[str, ...] = ()
    episode_id: str | None = None
    target_key: str | None = None
    span: str | None = None
    repair_hint: str = ""
    evidence: dict[str, Any] = {}
    timeline_id: str = "main"

class VerificationScorecard(BaseModel):
    passed: bool
    overall_score: float
    scores: dict[VerificationDimension, float]
    issues: tuple[VerificationIssue, ...] = ()
    repair_brief: str = ""
    timeline_id: str = "main"
    steps_audited: tuple[int, ...] = ()
    rules_executed: tuple[str, ...] = ()
    # error_count / warning_count / info_count, by_severity/by_code/by_dimension,
    # duplicate_candidates(); format via canonarc.verify formatting helpers:
    # format_scorecard_summary(card), format_repair_instructions(card),
    # render_scorecard(card, ...), export_scorecard(card, ...)
```

### Context models

```python
class ResolvedMention(BaseModel):
    surface_text: str
    entity_id: str
    matched_via: Literal["canonical", "alias", "fuzzy"]
    confidence: float = 1.0
    matched_source: Literal["canonical", "alias"] | None = None
    matched_phrase: str | None = None
    alias_kind: Literal["permanent", "epithet", "disguise", "title", "inflection"] | None = None
    lang: str | None = None
    is_masked: bool = False
    masked_real_entity_id: str | None = None

class POVView(BaseModel):
    mode: Literal["pov"] = "pov"
    pov_chain: list[str] = []
    pov_entity_ids: list[str] = []
    pov_mode: Literal["any", "all"] = "any"
    episode_gaps: list[EpisodeGap] = []
    common_knowledge_episode_ids: list[str] = []
    episode_provenance: dict[str, EpisodeEpistemicMeta] = {}

class OmniscientView(BaseModel):
    mode: Literal["omniscient"] = "omniscient"
    episode_awareness: dict[str, TargetAwarenessReport] = {}
    epistemic_beliefs: list[ResolvedBelief] = []

class StepContext(BaseModel):
    timeline_id: str
    step: int
    story_time: int | float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None
    resolved_mentions: list[ResolvedMention] = []
    entities: list[ProjectedEntity] = []          # co-present scene entities
    active_edges: list[DirectedEdgeRecord] = []   # edges strictly between co-present entities
    related_entities: list[ProjectedEntity] = []  # 1-hop off-screen neighbors
    background_edges: list[DirectedEdgeRecord] = []
    voice_exemplars: list[VoiceExemplar] = []
    episodes: list[EpisodeRecord] = []
    view: POVView | OmniscientView = OmniscientView()   # discriminated on .mode
    entity_names: dict[str, str] = {}
    tentative_turn_plan: str | None = None              # optional pre-computed turn plan
    board_invariants: list[str] = []                    # optional explicit board invariants

    @property
    def is_pov(self) -> bool: ...
    def to_summary(self) -> StepContextSummary: ...
```

Orientation metadata lives exclusively on `ctx.view`: use
`isinstance(ctx.view, POVView)` (or `ctx.is_pov`) before reading `episode_gaps`,
`common_knowledge_episode_ids`, or `episode_provenance`.

```python
class GapRecapRef(BaseModel):
    episode_id: str
    episode_step: int
    reported_at_step: int
    source: EpistemicSource
    completeness: RecapCompleteness | None = None

class EpisodeGap(BaseModel):
    start_step: int
    end_step: int
    count: int
    reported_episodes: list[GapRecapRef] = []

class EpisodeEpistemicMeta(BaseModel):
    source: EpistemicSource = "perception"
    formed_at_step: int = 0
    is_direct_witness: bool = True
    is_relayed_summary: bool = False
    is_deceived: bool = False
    is_common_knowledge: bool = False
    informed_by: str | None = None
    recap_completeness: RecapCompleteness | None = None

class StepContextSummary(BaseModel):
    timeline_id: str
    step: int
    story_time: int | float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None
    resolved_mentions: list[ResolvedMention] = []
    entity_ids: list[str] = []
    related_entity_ids: list[str] = []
    active_edge_keys: list[str] = []
    background_edge_keys: list[str] = []
    episode_ids: list[str] = []
    voice_exemplar_ids: list[str] = []
    counts: dict[str, int] = {}
```

### Operation models

```python
class StepCheckpoint(BaseModel):
    timeline_id: str = "main"
    step: int
    content_hash: str | None = None
    metadata: dict[str, Any] = {}

class CommitResult(BaseModel):
    timeline_id: str
    step: int
    episodes: list[EpisodeRecord] = []
    exemplars: list[VoiceExemplar] = []
    checkpoint: StepCheckpoint | None = None

class ResumePlan(BaseModel):
    timeline_id: str = "main"
    causal: bool = True
    reusable_steps: list[int] = []
    pending_steps: list[int] = []
    missing_steps: list[int] = []
    stale_steps: list[int] = []
    invalidated_steps: list[int] = []
    orphaned_steps: list[int] = []
    first_stale_step: int | None = None
    rollback_to_step: int | None = None
    fork_conflict_step: int | None = None
    rollback_applied: bool = False
    deleted_rows: int = 0
    # Properties: .steps_to_purge, .is_up_to_date, .needs_rollback

class FuzzyEntityMatch(BaseModel):
    raw_entity_id: str
    raw_name: str | None = None
    matched_entity_id: str
    matched_name: str
    matched_on: str
    edit_distance: int
    action: Literal["canonicalized", "warned", "ambiguous"]
    alias_recorded: str | None = None
    ambiguous_candidates: list[str] = []

class EntityMergeReport(BaseModel):
    timeline_id: str
    step: int
    duplicate_id: str
    canonical_id: str
    dry_run: bool = False
    aliases_added: list[str] = []
    aliases_tombstoned: list[str] = []
    base_attributes_merged: list[str] = []
    state_keys_merged: list[str] = []
    edges_migrated: list[str] = []
    edges_merged_on_collision: list[str] = []
    edges_tombstoned: list[str] = []
    self_loops_dropped: list[str] = []
    location_refs_updated: list[str] = []
    voice_exemplars_migrated: int = 0
    episodes_migrated: int = 0
    epistemics_migrated: int = 0
    warnings: list[str] = []
    # Helper: .summary()
```

### Voice models

```python
class DialogueCandidate(BaseModel):
    candidate_id: str
    text: str
    source_text: str = ""
    word_count: int
    distinctiveness_score: float
    lexical_diversity: float
    speaker_id: str | None = None
    addressee_id: str | None = None
    speaker_surface: str | None = None
    def to_voice_exemplar(self, *, step, speaker_id=None, addressee_id=None,
                          metadata=None, quality_score=10.0, timeline_id="main") -> VoiceExemplar: ...

class VoiceExemplar(BaseModel):
    exemplar_id: str = ""
    timeline_id: str = "main"
    step: int
    speaker_id: str
    addressee_id: str | None = None
    text: str
    source_text: str = ""
    metadata: dict[str, str] = {}
    quality_score: float = 10.0          # [0.0, 10.0]
    distinctiveness_score: float = 0.0
    match_score: float = 0.0             # retrieval-only annotation
```

### Situated intent models

```python
MAX_BEHAVIORAL_GOALS = 4
StanceMode = Literal["direct", "guarded", "deflecting", "concealing", "confrontational"]

class BystanderEpistemicCue(BaseModel):
    bystander_id: str
    unshared_episode_ids: list[str] = []
    divergent_targets: list[str] = []

class StateTrajectoryCue(BaseModel):
    subject_key: str
    shifts: dict[str, tuple[Any, Any]] = {}
    prior_step: int | None = None
    caused_by_episode_id: str | None = None
    caused_by_summary: str | None = None
    reason: str | None = None

class FacadeDivergenceCue(BaseModel):
    target_id: str
    inner_stance: dict[str, Any] = {}
    outer_facade: dict[str, Any] = {}

class SituatedDigest(BaseModel):
    focal_entity_id: str
    step: int
    co_present_ids: list[str] = []
    private_state: dict[str, Any] = {}
    trajectories: list[StateTrajectoryCue] = []
    facade_divergences: list[FacadeDivergenceCue] = []
    bystander_cues: list[BystanderEpistemicCue] = []
    unobserved_gap_count: int = 0
    @property
    def requires_synthesis(self) -> bool: ...

class DyadicVoiceOverride(BaseModel):
    addressee_id: str | None = None
    constraints: dict[str, str] = {}

class SituatedIntent(BaseModel):
    focal_entity_id: str
    stance_mode: StanceMode = "direct"
    appraisal: str = ""
    active_tensions: list[str] = []
    relevant_episode_ids: list[str] = []
    behavioral_goals: list[str] = []        # capped to MAX_BEHAVIORAL_GOALS
    must_conceal_or_avoid: list[str] = []
    voice_overrides: list[DyadicVoiceOverride] = []
```

`canonarc.models` also exports `ContinuityWarning` (`UserWarning` subclass emitted
by entity hygiene and normalization guards).

---

## Layer 1 — Storage (`canonarc.store`)

### `StorageBackend`

```python
class StorageBackend(Protocol):
    @property
    def timelines(self) -> TimelineRepo: ...
    @property
    def graph(self) -> GraphRepo: ...
    @property
    def epistemics(self) -> EpistemicRepo: ...
    @property
    def episodes(self) -> EpisodeRepo: ...
    @property
    def voice(self) -> VoiceRepo: ...
    @property
    def checkpoints(self) -> CheckpointRepo: ...
    @property
    def metadata(self) -> MetadataRepo: ...
    @property
    def reindex(self) -> ReindexableRepo | None: ...
    def transaction(self) -> AbstractContextManager[None]: ...
    def close(self) -> None: ...
```

`transaction()` is atomic and **non-nested** by contract: one engine write opens at
most one storage transaction, and all repository calls inside it are part of that
single unit. Engine code never relies on savepoint-like nesting.

### Repositories

| Repository | Methods |
| :--- | :--- |
| `TimelineRepo` | `create`, `get`, `list_all`, `delete`, `check_rollback_conflicts`, `rollback_to`, `delete_steps`, `diff` |
| `GraphRepo` | `get_entity`, `get_edge`, `get_edges_between`, `get_all_entities`, `get_all_edges`, `get_all_aliases`, `get_active_state`, `apply_patch(GraphPatch)`, `get_history` |
| `EpistemicRepo` | `record_updates`, `get_active_beliefs`, `resolve_watermarked_graph`, `get_known_episode_beliefs`, `migrate_entity`, `get_target_observers`, `list_observer_chains` |
| `EpisodeRepo` | `insert`, `delete`, `get`, `get_lineage_candidates`, `query`, `migrate_entity` |
| `VoiceRepo` | `insert`, `get_lineage`, `migrate_entity` |
| `CommitmentRepo` | `record`, `query`, `migrate_entity` |
| `CheckpointRepo` | `record`, `get`, `get_last_step`, `list_all` |
| `MetadataRepo` | `get`, `set`, `delete`, `delete_prefix` |

`StorageBackend` also exposes `revision_stamp()` and `list_mutation_steps(...)`
directly, and `GraphRepo` accepts only `apply_patch(GraphPatch)` for writes
(tombstones are encoded in the patch). Engine-level write payloads (`StepDelta`,
`Timeline`) never cross into the storage layer.

Optional capability protocols:

- `SnapshotExportableRepo.export_snapshot(timeline_id, target_path, *, at_step)`.
- `ReindexableRepo` — bulk embedding re-index operations.

### Storage record types (`canonarc.store.records`)

```python
@dataclass(frozen=True)
class BeliefRow:
    id: int; timeline_id: str; step: int; scope: EpistemicScope
    observer_chain: list[str]; belief_order: int
    target_type: TargetType; target_key: str
    status: EpistemicStatus; source: EpistemicSource
    representation: EpistemicRepresentation; as_of_step: int | None
    believed_payload: dict[str, Any] | None; is_deceptive: bool
    believed_embedding: bytes; metadata: dict[str, Any]
    queried_chain: list[str] = []

@dataclass(frozen=True)
class WatermarkedRevisionRow:
    # belief fields + joined graph revision
    ...; rev_step: int | None; relation_type: str | None
    source_id: str | None; target_id: str | None
    is_tombstone: bool; rev_state: dict[str, Any] | None

@dataclass(frozen=True)
class TargetObserversRow:
    is_public: bool
    public_source: EpistemicSource | None
    observers: set[str]
    observer_sources: dict[str, EpistemicSource]
    deceived_observers: set[str]
    forgotten_observers: set[str]
    suppressed_observers: set[str]
    has_divergent_belief: bool

@dataclass(frozen=True)
class ObserverFilter:
    observer_chains: tuple[tuple[str, ...], ...] = ()
    mode: Literal["any", "all"] = "any"
    @property
    def is_empty(self) -> bool: ...
    @classmethod
    def from_chains(cls, chains, *, mode="any") -> ObserverFilter: ...

@dataclass(frozen=True)
class EpisodeQuery:
    episode_ids: tuple[str, ...] | None = None
    participants: tuple[str, ...] = ()
    match_all_participants: bool = False
    predicate: str | None = None
    location_id: str | None = None
    min_salience: float = 0.0
    step_range: tuple[int, int] | None = None
    cue_entity_ids: tuple[str, ...] = ()
    pinned_episode_ids: tuple[str, ...] = ()
    query_text: str = ""
    observer_filter: ObserverFilter | None = None
    limit: int | None = None

@dataclass(frozen=True)
class HistoryEntry:
    revision_id: int; timeline_id: str; record_type: str
    valid_from_step: int; valid_to_step: int | None
    is_tombstone: bool; payload: dict[str, Any]

@dataclass(frozen=True)
class TimelineDiffChange:
    subject_key: str
    timeline_a: dict[str, Any]
    timeline_b: dict[str, Any]

@dataclass(frozen=True)
class TimelineDiff:
    only_in_a: list[str]
    only_in_b: list[str]
    changed: list[TimelineDiffChange]
    identical: list[str]
```

`WatermarkedRevisionRow.rev_state` is decoded, backend-neutral state — never raw
SQLite `_provenance` payload JSON.

### `SQLiteStore`

```python
class SQLiteStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None: ...
    @property
    def conn(self) -> sqlite3.Connection: ...     # diagnostics only
    def transaction(self) -> AbstractContextManager[None]: ...
    def close(self) -> None: ...
    # context manager supported
```

`SQLiteStore` composes the SQLite repositories (`SQLiteGraphRepo`,
`SQLiteEpistemicRepo`, `SQLiteEpisodeRepo`, `SQLiteVoiceRepo`,
`SQLiteTimelineRepo`, `SQLiteCheckpointRepo`, `SQLiteMetadataRepo`, and
`SQLiteReindexRepo` under `canonarc.store.sqlite`) from a single `SQLiteSession`. It is the default
backend constructed by `World(path)`.

`canonarc.store` also exports `TimelineBranchConflictError` (raised by
`TimelineRepo.check_rollback_conflicts` / `rollback_to` / `delete_steps` when a
child branch forks after the target step) and `InMemoryStore`.

---

## Layer 2 — Engine (`canonarc.engine`)

### `World`

`World` is the immutable composition root. It owns storage, the shared runtime
plugins, and the timeline tree; it holds no per-request mutable state.

```python
class World:
    def __init__(
        self,
        store: str | Path | StorageBackend = ":memory:",
        *,
        policy: WorldPolicy | None = None,
        plugins: WorldPlugins | None = None,
    ) -> None: ...

    # Shared services (read-only)
    @property
    def policy(self) -> WorldPolicy: ...
    @property
    def store(self) -> StorageBackend: ...
    @property
    def embedder(self) -> Embedder: ...
    @property
    def voice_bank(self) -> VoiceBank: ...
    @property
    def voice_scorer(self) -> VoiceQualityScorer: ...
    @property
    def episode_ranker(self) -> EpisodeRanker: ...
    @property
    def episode_consolidator(self) -> EpisodeConsolidator | None: ...
    @property
    def mention_resolver(self) -> MentionResolver: ...
    @property
    def inflection_generator(self) -> InflectionGenerator | None: ...
    @property
    def observability(self) -> ObservabilityPolicy: ...
    @property
    def text_normalizer(self) -> TextNormalizer | None: ...
    @property
    def ignore_patterns(self) -> tuple[re.Pattern[str], ...]: ...
    @property
    def plugins(self) -> WorldPlugins: ...

    # Derived immutable worlds (shared store)
    def with_policy(self, policy: WorldPolicy) -> World: ...
    def with_plugins(self, **overrides: Unpack[WorldPluginsOverrides]) -> World: ...

    # Timeline tree
    def timeline(self, timeline_id: str = "main") -> Timeline: ...   # raises ValueError if missing
    def branch(self, from_timeline: str, at_step: int, name: str, *,
               metadata: Mapping[str, Any] | None = None) -> Timeline: ...
    def list_timelines(self) -> list[TimelineInfo]: ...
    def delete_timeline(self, timeline_id: str, *, cascade: bool = False) -> int: ...
    def diff_timelines(self, timeline_a: str, timeline_b: str, *, at_step: int) -> TimelineDiff: ...

    # Cross-timeline utilities & lifecycle
    def reindex_embeddings(self, *, batch_size: int = 128) -> dict[str, int]: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, exc_type, exc_val, exc_tb) -> None: ...
```

`with_policy()` rebuilds policy-derived defaults (notably the ingestion gate) from
the new policy while preserving an explicitly injected custom gate.
`with_plugins()` replaces runtime plugins while sharing the same store and policy.
Neither mutates the original `World`.

```python
@dataclass(frozen=True)
class WorldPlugins:
    embedder: Embedder | None = None
    gate: IngestionGate | None = None
    episode_ranker: EpisodeRanker | None = None
    episode_consolidator: EpisodeConsolidator | None = None
    mention_resolver: MentionResolver | None = None
    inflection_generator: InflectionGenerator | None = None
    voice_scorer: VoiceQualityScorer | None = None
    observability: ObservabilityPolicy | None = None
    text_normalizer: TextNormalizer | None = None
    hooks: tuple[EngineHooks, ...] = ()
```

Runtime plugins are never serialized as policy.

```python
world = World(
    "story.sqlite",
    policy=simulation_config(),
    plugins=WorldPlugins(
        hooks=(TelemetryHooks(),),
        observability=CoLocationObservabilityPolicy(...),
        voice_scorer=LLMVoiceQualityScorer(extractor),
    ),
)
```

### `Timeline`

A `Timeline` is an immutable, concurrency-safe operational handle bound to one
`timeline_id`. It holds no reference to `World`; all dependencies flow through the
internal immutable `EngineContext` bundle.

```python
class Timeline:
    timeline_id: str
    entities: EntityService
    epistemics: EpistemicService
    episodes: EpisodeService
    voice: VoiceService
    checkpoints: CheckpointService

    def clone(self) -> Timeline: ...
    @property
    def policy(self) -> WorldPolicy: ...
    @property
    def text_processor(self) -> TextProcessor: ...
    @property
    def inflection_generator(self) -> InflectionGenerator | None: ...
    @property
    def metadata(self) -> TimelineMetadata: ...

    # Primary step loop
    def retrieve_context(self, step: int, query: RetrievalQuery | None = None, *,
                         coordinates: StepCoordinates | None = None) -> StepContext: ...
    def step(self, step: int, query: RetrievalQuery | None = None, *,
             coordinates: StepCoordinates | None = None, rerun_clean: bool = True,
             content_hash: str | None = None,
             checkpoint_metadata: Mapping[str, object] | None = None) -> StepTransaction: ...
    def commit_step(self, step: int, *, delta: StepDelta | None = None,
                    exemplars: Sequence[VoiceExemplar] = (),
                    episodes: Sequence[EpisodeInput] = (), bypass_gate: bool = False,
                    skip_embeddings: bool = False,
                    content_hash: str | None = None,
                    checkpoint_metadata: Mapping[str, Any] | None = None,
                    record_checkpoint: bool = True) -> CommitResult: ...
    def apply_graph_patch(self, step: int, patch: GraphPatch, *,
                          record_checkpoint: bool = False) -> CommitResult: ...

    # Read-only metadata & snapshot surface
    def info(self) -> TimelineInfo: ...
    def snapshot(self, at_step: int | None = None, *, include_edges: bool = True,
                 include_episodes: bool = False) -> TimelineSnapshot: ...

    # History & time travel
    def branch(self, at_step: int, name: str, *,
               metadata: Mapping[str, Any] | None = None) -> Timeline: ...
    @contextmanager
    def ephemeral_branch(self, at_step: int, *, name_prefix: str = "ephemeral",
                         metadata: Mapping[str, Any] | None = None) -> Iterator[Timeline]: ...
    def rollback_to(self, step: int, *, force: bool = False) -> int: ...
    def get_history(self, subject_key: str, *, record_type: str | None = None) -> list[HistoryEntry]: ...
    def export_snapshot(self, target_path: str | Path, *, at_step: int) -> Path: ...
    def overlay(self, at_step: int | None = None, *, include_edges: bool = True,
                include_episodes: bool = True) -> SnapshotOverlay: ...
    def speculate(self, *, at_step: int | None = None,
                  label: str | None = None) -> SpeculativeTimeline: ...
```

`commit_step()` merges `episodes` into `delta.episodes` before entering the
pipeline, so a step can never apply its delta twice. It records a checkpoint by
default; pass `record_checkpoint=False` for pure data writes, and
`skip_embeddings=True` to bypass embedder calls (storing empty embedding bytes)
on fast lookahead branches or offline replays.

`ephemeral_branch(at_step, *, name_prefix="ephemeral", metadata=None)` is a
context manager that forks a uniquely named temporary branch and deletes it
unconditionally (`cascade=True`) on exit — ideal for counterfactual lookahead
combined with `skip_embeddings=True` and `skip_semantic_scoring=True`.

`apply_graph_patch()` is the Layer 3 import/sync entrypoint: the patch is already
normalized, so tier gating and observability derivation are bypassed.

`TimelineMetadata` is the narrow key-value facade used by sync watermarks:
`get(key)`, `set(key, value)`, `delete(key)`, `delete_prefix(prefix)`.

### Retrieval query types

```python
@dataclass(frozen=True)
class RetrievalQuery:
    text: str = ""
    prev_text: str = ""
    mentions: tuple[str, ...] = ()
    pov: POVSpec | None = None
    top_k_voice: int | None = None
    top_k_episodes: int | None = None
    edge_types: tuple[str, ...] | None = None
    location_id: str | None = None
    inclusive: bool = False
    fallback_on_empty_mentions: Literal["all", "pov_only", "none"] = "pov_only"
    voice_constraints: tuple[tuple[str, str], ...] = ()
    voice_speakers: tuple[str, ...] | Literal["pov_only"] | None = None
    skip_semantic_scoring: bool = False
    lang: str | None = None

@dataclass(frozen=True, slots=True)
class StepCoordinates:
    story_time: float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None
```

Retrieval filters only on text/mentions/POV/edges/location. Narrative-time
coordinates are passed separately via `coordinates=` and copied onto the
`StepContext`; they never affect retrieval cutoffs.

- `voice_speakers`: scopes Tier 5 voice exemplar retrieval to `"pov_only"` (the
  active POV root entity) or an explicit tuple of entity IDs. Default `None`
  preserves mention-driven speaker selection.
- `skip_semantic_scoring`: when `True`, skips embedder calls during episode and
  voice ranking (ranking purely on structural, salience, recency, and metadata
  signals) for zero-embedder-call lookahead and analysis queries.

```python
query = RetrievalQuery(
    text='Arthur glared at the old wizard. "Speak truth now!"',
    mentions=("Arthur", "the old wizard"),
    pov=POVSpec.single("char_arthur", epistemic_default="closed"),
    top_k_episodes=5,
    voice_constraints=(("channel", "radio"),),
)
ctx = timeline.retrieve_context(85, query, coordinates=StepCoordinates(chapter_id="ch_4"))
```

`top_k_voice` defaults to `3` when Tier 5 is active and `0` otherwise;
`top_k_episodes` defaults to `5` when Tier 6 is active and `0` otherwise.

### `StepTransaction`

`StepTransaction` owns retrieval, mutation staging, and one atomic commit/rollback.
It deliberately contains no LLM extraction, voice harvesting, verification, or trace
bookkeeping — those live in `canonarc.workflows.StepRunner`.

```python
with timeline.step(85, query) as tx:
    ctx = tx.context                 # POV-projected StepContext
    tx.stage_delta(delta)            # composes multiple staged deltas
    tx.stage_episodes([ep_input])    # convenience for StepDelta(episodes=[...])
    tx.stage_exemplars(exemplars, bypass_gate=False)
    tx.set_checkpoint(content_hash=..., metadata={...})
# clean exit -> atomic commit; exception -> no database change
```

Read surface: `tx.context`, `tx.status` (`"open" | "committed" | "skipped" |
"rolled_back"`), `tx.result` (`CommitResult | None` after exit), `tx.error`.

With `rerun_clean=True` (default), the transaction first checks child-branch
conflict safety, retrieves at `step`, and on clean exit rolls the timeline back to
`step - 1` before persisting the new state in the same storage transaction. All
embedding/network I/O happens in `WritePipeline.prepare()` **before** the storage
transaction opens.

### `TimelineSnapshot`

```python
@dataclass(frozen=True, slots=True)
class TimelineSnapshot:
    timeline_id: str
    step: int
    entities: tuple[EntityRecord, ...]
    aliases: tuple[AliasRecord, ...]
    edges: tuple[DirectedEdgeRecord, ...]
    episodes: tuple[EpisodeRecord, ...]
    policy: WorldPolicy | None
    text_processor: TextProcessor | None
```

`timeline.snapshot(at_step, include_edges=True, include_episodes=False)` returns
an immutable read-only view for Layer 3 toolkits.

### `SnapshotOverlay`

```python
@dataclass
class SnapshotOverlay:
    timeline_id: str
    step: int
    entities: dict[str, EntityRecord] = ...
    aliases: dict[tuple[str, str], AliasRecord] = ...
    edges: dict[tuple[str, str, str], DirectedEdgeRecord] = ...
    episodes: list[EpisodeRecord] = ...
    policy: WorldPolicy | None = None
    text_processor: TextProcessor | None = None

    @classmethod
    def from_snapshot(cls, snapshot: TimelineSnapshot) -> SnapshotOverlay: ...
    def apply_delta(self, delta: StepDelta, *, step: int | None = None) -> SnapshotOverlay: ...
    def fork(self) -> SnapshotOverlay: ...
    def to_snapshot(self) -> TimelineSnapshot: ...
    def edge_state(self, source_id: str, target_id: str,
                   relation_type: str = "stance") -> dict | None: ...
    def episodes_by_predicate(self, predicate: str) -> list[EpisodeRecord]: ...
```

`timeline.overlay(at_step=None, *, include_edges=True, include_episodes=True)`
creates a copy-on-write in-memory overlay over a `TimelineSnapshot` for
zero-SQL hypothetical rollouts and action evaluation. `apply_delta()` returns
a new forked `SnapshotOverlay` with the delta applied (entities, aliases,
directed edges, tombstones, episodes) without mutating `self`; `fork()` clones
it for branching lookahead; `to_snapshot()` freezes it back into an immutable
`TimelineSnapshot`.

### `SpeculativeTimeline` (`timeline.speculate()`)

`timeline.speculate(at_step=None, label=None)` returns a `SpeculativeTimeline`
subclass of `Timeline` backed by `SpeculativeStoreOverlay` (Layer 1). It supports
the entire Tier 1–6 engine — `retrieve_context()` with POV projection,
`epistemics.diff()` / `trace_gaps()`, voice harvesting, episodes, and checkpoints —
entirely in memory:

```python
class SpeculativeTimeline(Timeline):
    def promote(self, *, force: bool = False) -> None:
        """Atomically flushes buffered speculative operations onto the parent timeline."""
    def persist(self, timeline_id: str, *, metadata: Mapping[str, Any] | None = None) -> Timeline:
        """Materializes this speculative overlay into a permanent child timeline."""
    def discard(self) -> None:
        """Drops in-memory overlay buffers without touching parent storage."""
```

- Reads below the fork step come from the parent `StorageBackend`; writes at or after
  the fork remain buffered in overlay repositories (timeline, graph, epistemic,
  episode, voice, checkpoint, metadata).
- `transaction()` snapshots the in-memory buffers and restores them on exception;
  base storage receives **zero writes and zero locks**.
- Speculation nests (`spec_branch.speculate()`), enabling multi-ply counterfactual
  rollouts completely in RAM. A `with spec:` block discards buffered state on exit
  unless the overlay was already promoted or persisted.
- `promote()`, `persist()`, and `discard()` remain available outside a context
  manager. `promote(*, force=False)` rolls the parent back to the fork step when
  needed; unrelated child branches forked after that step raise
  `TimelineBranchConflictError` unless `force=True` is explicit. `persist()` and
  `discard()` remain explicit alternatives, and `StepRunner.run_best_of_n()`
  evaluates candidates in isolated speculative branches and promotes only the
  highest-scoring clean winner.
- `TimelineSnapshot` and `SnapshotOverlay` remain the lightweight read-only
  alternatives; use `speculate()` when you need full POV/epistemic/voice semantics.

### `EngineContext` & `TextProcessor` (internal)

`EngineContext` is the immutable dependency bundle shared by `World` and every
`Timeline` handle. It is internal and no longer reachable through `Timeline`.
`TextProcessor` (`timeline.text_processor`) is the shared text helper:

```python
class TextProcessor:
    def mask(self, text: str) -> str: ...          # offset-preserving ignore-pattern masking + normalizer
    def strip(self, text: str) -> str: ...         # remove ignored spans & collapse whitespace
    def resolve_mentions(self, text, explicit_mentions, entities, aliases, *,
                         lang=None) -> list[ResolvedMention]: ...
```

`canonarc.engine` also exports `EmbeddingManager` (embedder metadata validation
and batch reindexing coordinator) and `find_fuzzy_entity_match` (re-exported
from `canonarc.lexical`).

---

## Timeline Services

### `EntityService` (`timeline.entities`)

```python
def register(self, entity: EntityInput, *, aliases: Sequence[str | AliasInput] = (),
             step: int = 0, target_lang: str | None = None,
             auto_inflect: bool = True) -> None: ...
def seed(self, entities: Sequence[EntityInput], *, step: int = 0,
         target_lang: str | None = None, auto_inflect: bool = True,
         batch_size: int = 25, apply_fuzzy_guard: bool = True) -> None: ...
def expand_inflections(self, entity_id: str, *, target_lang: str | None = None,
                       step: int | None = None) -> list[AliasRecord]: ...
def merge(self, duplicate_id: str, canonical_id: str, *, step: int | None = None,
          merge_attributes: bool = True, migrate_edges: bool = True,
          migrate_voice: bool = True, migrate_episodes: bool = True,
          conflict_strategy: Literal["canonical_wins", "duplicate_wins"] = "canonical_wins",
          allow_kind_mismatch: bool = False, reason: str | None = None,
          dry_run: bool = False) -> EntityMergeReport: ...
```

`register()` auto-registers `base_attributes["target_name"]` as a
`kind="permanent"` alias and generated forms as `kind="inflection"` aliases.
`merge()` atomically migrates aliases, attributes, edges, location references,
voice exemplars, episodes, and epistemic rows, then tombstones the duplicate.

### `EpistemicService` (`timeline.epistemics`)

```python
def record(self, step: int, updates: Sequence[EpistemicUpdate]) -> list[int]: ...

def record_belief(self, step: int, *, observer_chain: Sequence[str],
                  target_type: TargetType, target_key: str,
                  status: EpistemicStatus = "active",
                  source: EpistemicSource = "perception",
                  representation: EpistemicRepresentation = "explicit",
                  as_of_step: int | None = None,
                  believed_payload: dict[str, Any] | None = None,
                  is_deceptive: bool = False,
                  metadata: dict[str, Any] | None = None) -> list[int]: ...

def record_common_knowledge(self, step: int, *, group_members: Sequence[str] = (),
                            target_type: TargetType, target_key: str,
                            public: bool = False,
                            status: EpistemicStatus = "active",
                            source: EpistemicSource = "perception",
                            representation: EpistemicRepresentation = "explicit",
                            as_of_step: int | None = None,
                            believed_payload: dict[str, Any] | None = None,
                            is_deceptive: bool = False,
                            metadata: dict[str, Any] | None = None) -> list[int]: ...

def propagate_episode_awareness(self, step: int, *, episode_ids: Sequence[str],
                                listeners: Sequence[str],
                                source: EpistemicSource = "testimony",
                                common_knowledge: bool = True,
                                co_present: Sequence[str] = (),
                                status: EpistemicStatus = "active",
                                representation: EpistemicRepresentation = "explicit",
                                as_of_step: int | None = None,
                                believed_payload: dict[str, Any] | None = None,
                                is_deceptive: bool = False,
                                metadata: dict[str, Any] | None = None) -> list[int]: ...

def resolve_pov(self, observer_chain: Sequence[str], *, at_step: int | None = None,
                epistemic_default: Literal["closed", "open"] | None = None,
                include_ground_truth: bool = False) -> list[ResolvedBelief]: ...

ObserverArg = str | Sequence[str] | POVSpec

def diff(self, observer_a: ObserverArg, observer_b: ObserverArg, *,
         at_step: int | None = None,
         perspective: Literal["subjective", "omniscient"] = "subjective",
         target_types: Sequence[TargetType] | None = None,
         epistemic_default: Literal["closed", "open"] | None = None) -> EpistemicDiffReport: ...

def trace_gaps(self, observer_a: ObserverArg, observer_b: ObserverArg, *,
               from_step: int = 0, to_step: int | None = None,
               perspective: Literal["subjective", "omniscient"] = "subjective",
               target_types: Sequence[TargetType] | None = None,
               epistemic_default: Literal["closed", "open"] | None = None
               ) -> EpistemicTrajectoryReport: ...

def query_awareness(self, target_type: TargetType, target_key: str, *,
                    at_step: int | None = None,
                    candidate_observers: Sequence[str] | None = None,
                    agent_kinds: Sequence[str] = ("character", "agent"),
                    epistemic_default: Literal["closed", "open"] | None = None,
                    sources: Collection[EpistemicSource] | None = None) -> TargetAwarenessReport: ...

def record_presumed_observation(self, step: int, *, observer_id: str,
                                presumed_observers: Sequence[str],
                                target_type: TargetType, target_key: str,
                                status: EpistemicStatus = "active",
                                source: EpistemicSource = "perception",
                                representation: EpistemicRepresentation = "explicit",
                                as_of_step: int | None = None,
                                believed_payload: dict[str, Any] | None = None,
                                is_deceptive: bool = False,
                                metadata: dict[str, Any] | None = None) -> list[int]: ...

def trace_prefixes(self, observer_chain: Sequence[str], *,
                   at_step: int | None = None,
                   target_type: TargetType | None = None,
                   target_key: str | None = None) -> PrefixSupportTrace: ...
```

`record_belief()` and `record_common_knowledge()` compute a zero-leak
`believed_embedding` at write time when an episode override summary is present.
`propagate_episode_awareness(..., co_present=...)` records Order-2 awareness
between listeners, informers, and co-present witnesses; `record_presumed_observation()`
records that `observer_id` believes each `presumed_observer` observed the target.
`trace_prefixes()` resolves every prefix of `observer_chain` plus lower-order
shortcuts (`PrefixSupportTrace`, `PrefixSupport`).
`diff()` accepts each observer as an entity ID, an observer chain, a `POVSpec`
(`single`, `nested`, `public`, `reader`), or the literal `"omniscient"`.
`perspective="subjective"` compares `[A]` against `[A, B]` without exposing
ground truth; `perspective="omniscient"` compares `[A]` against `[B]` and
attaches `ground_truth_value`.
`trace_gaps()` samples the distinct mutation steps in `[from_step, to_step]`,
diffs the two observers after each active step, and emits
`EpistemicTurningPoint` records (`gap_opened`, `gap_closed`,
`deception_started`, `deception_pierced`, `stale_diverged`) plus the `final_diff`.

### `EpisodeService` (`timeline.episodes`)

```python
def index(self, step: int, episodes: Sequence[EpisodeInput]) -> list[EpisodeRecord]: ...

def query(self, *, cutoff_step: int | None = None,
          query: EpisodeQuery | None = None) -> list[EpisodeRecord]: ...

def count_consolidatable(self, step: int, *, before_step: int,
                         chapter_id: str | None = None,
                         config: ConsolidationConfig | None = None) -> int: ...

def consolidate(self, step: int, *, before_step: int, summary: str,
                episode_id: str | None = None, chapter_id: str | None = None,
                location_id: str | None = None,
                key_participant_ids: Sequence[str] | None = None,
                config: ConsolidationConfig | None = None) -> EpisodeRecord | None: ...

def consolidate_auto(self, step: int, *, before_step: int,
                     consolidator: EpisodeConsolidator | None = None,
                     chapter_id: str | None = None,
                     config: ConsolidationConfig | None = None) -> list[EpisodeRecord]: ...

def consolidate_chapter(self, step: int, chapter_id: str, *,
                        before_step: int | None = None,
                        consolidator: EpisodeConsolidator | None = None,
                        config: ConsolidationConfig | None = None) -> list[EpisodeRecord]: ...
```

`index()` embeds episodes (batched when the embedder supports it) and writes them
through the unified pipeline. `consolidate()` is the low-level primitive taking an
explicit summary; `consolidate_auto()`/`consolidate_chapter()` resolve a
consolidator (`explicit argument → world plugin`) and summarize in bounded
batches. All three protect causal provenance pins, deceived POV records, and child
branches (`TimelineBranchConflictError` unless `force=True` in the config).

### `VoiceService` (`timeline.voice`)

```python
def extract_candidates(self, text: str, *, source_text: str = "",
                       step: int | None = None, prev_text: str = "",
                       next_text: str = "", lang: str | None = None,
                       staged_delta: StepDelta | None = None) -> list[DialogueCandidate]: ...

def harvest(self, text: str, *, step: int, context: StepContext,
            source_text: str = "", lang: str | None = None,
            prev_text: str = "", next_text: str = "",
            staged_delta: StepDelta | None = None,
            scorer: VoiceQualityScorer | None = None,
            min_quality: float | None = None,
            require_speaker: bool = True,
            infer_addressee: bool = True,
            extra_metadata: Mapping[str, str] | None = None) -> VoiceHarvestResult: ...

def harvest_utterance(self, text: str, *, speaker_id: str, step: int,
                      context: StepContext | None = None,
                      addressee_id: str | None = None,
                      source_text: str = "",
                      staged_delta: StepDelta | None = None,
                      scorer: VoiceQualityScorer | None = None,
                      min_quality: float | None = None,
                      infer_addressee: bool = False,
                      extra_metadata: Mapping[str, str] | None = None) -> VoiceHarvestResult: ...

def index(self, step: int, exemplars: Sequence[VoiceExemplar], *,
          bypass_gate: bool = False) -> list[VoiceExemplar]: ...

def rank_for_targets(self, speaker_id: str,
                     targets: Sequence[tuple[str | None, Mapping[str, str]]], *,
                     at_step: int, query_text: str = "",
                     persona: str | None = None,
                     top_k: int = 3) -> list[VoiceExemplar]: ...
```

`VoiceHarvestResult` carries `exemplars`, `candidates_extracted`,
`gate1_rejected`, `gate2_rejected`, `requires_bypass_gate`. `harvest()` extracts
quoted dialogue from prose; `harvest_utterance()` runs Gate 1 (length,
distinctiveness, similarity against the speaker's existing lineage) and Gate 2
directly on already-attributed/unquoted speech (e.g., chat turns or dialogue
scripts). Harvesting is a zero-work no-op returning `VoiceHarvestResult(exemplars=[])` when Tier 5 is disabled.

### `CheckpointService` (`timeline.checkpoints`)

```python
def get(self, step: int) -> StepCheckpoint | None: ...
def is_committed(self, step: int, *, content_hash: str | None = None,
                 metadata_match: Mapping[str, Any] | None = None) -> bool: ...
def last_step(self) -> int | None: ...
def list_all(self, *, cutoff_step: int | None = None) -> list[StepCheckpoint]: ...
def plan_resume(self, step_hashes: Sequence[tuple[int, str]], *,
                causal: bool | None = None,
                metadata_match: Mapping[str, Any] | None = None,
                apply_rollback: bool = False, force: bool = False,
                prune_tail: bool = True) -> ResumePlan: ...
```

`plan_resume()` defaults `causal` to `True` when any stateful tier (2, 3, 5, or 6)
is active and `False` for `LEXICON_ONLY`. In causal mode the first missing or
mismatched step invalidates the suffix and computes `rollback_to_step`; in
non-causal mode steps are evaluated independently and `apply_rollback=True` purges
only exact stale/orphaned steps. `compute_step_hash(text, *, model=None,
prompt_version=None, extra=None)` is the companion helper (exported from
`canonarc.engine`).

---

## Layer 2 — Epistemics (`canonarc.epistemics`)

```python
from canonarc.epistemics import (
    POVSpec, ResolvedPOV, EpistemicProjector,
    GraphProjection, MentionProjection,
    PrefixSupport, PrefixSupportTrace,
    project_scene_for_pov, resolve_epistemic_disguises,
    resolve_pov, epistemic_diff, query_awareness, collect_omniscient_beliefs,
    trace_prefixes,
)
```

### `POVSpec` / `ResolvedPOV`

```python
@dataclass(frozen=True)
class POVSpec:
    entity_ids: tuple[str, ...] = ()
    chain: tuple[str, ...] = ()
    mode: Literal["any", "all"] = "any"
    epistemic_default: Literal["closed", "open"] | None = None
    include_epistemic_gaps: bool = False
    scope_mode: Literal["chains", "public", "reader"] = "chains"

    @classmethod
    def single(cls, entity_id, *, epistemic_default=None,
               include_epistemic_gaps=False) -> POVSpec: ...
    @classmethod
    def multi(cls, entity_ids, *, mode="any", epistemic_default=None,
              include_epistemic_gaps=False) -> POVSpec: ...
    @classmethod
    def nested(cls, *chain, epistemic_default=None,
               include_epistemic_gaps=False) -> POVSpec: ...
    @classmethod
    def public(cls, *, epistemic_default: Literal["closed", "open"] = "closed",
               include_epistemic_gaps: bool = False) -> POVSpec: ...
    @classmethod
    def reader(cls, *, reader_id: str = "__reader__",
               epistemic_default: Literal["closed", "open"] = "open",
               include_epistemic_gaps: bool = False) -> POVSpec: ...

@dataclass(frozen=True)
class ResolvedPOV:
    observer_chains: tuple[tuple[str, ...], ...]
    pov_chain: tuple[str, ...]
    pov_entity_ids: tuple[str, ...]
    pov_mode: Literal["any", "all"]
    pov_root_ids: frozenset[str]
    epistemic_default: Literal["closed", "open"]
    scope_mode: Literal["omniscient", "chains", "public", "reader"] = "omniscient"
    @property
    def is_pov(self) -> bool: ...      # scope_mode != "omniscient"
    @classmethod
    def from_spec(cls, pov, *, default_visibility) -> ResolvedPOV: ...
```

`POVSpec.nested("bob", "alice")` resolves as a single higher-order chain and
always uses `mode="all"`. Multiple first-order observers use
`POVSpec.multi([...], mode="any" | "all")`.

`POVSpec.public()` is a strictly restricted spectator view: it matches only
`scope == "public"` belief rows, always redacts `private_state`, and keeps
`disguise` aliases masked unless a public belief pierces them. Because its
`scope_mode` is `"public"`, `ResolvedPOV.is_pov` is `True` even though
`observer_chains == ()`, so it never falls through to the omniscient view.
`POVSpec.reader(reader_id="__reader__")` maps audience/reader knowledge for
localization and creative writing: public rows plus rows whose chain is exactly
`(reader_id,)`; it defaults to `epistemic_default="open"` so narrated scene
events pass through while private state and unpierced disguises stay hidden.

`epistemic_diff`, `resolve_observer_view`, and `epistemics.diff()` accept
`ObserverArg = str | Sequence[str] | POVSpec`; use `"omniscient"` for the
ground-truth side. `trace_gaps()` combines consecutive diffs into an
`EpistemicTrajectoryReport`.

### `EpistemicProjector`

`EpistemicProjector` is the single owner of all `BeliefRow` reads and POV episode
classification. It is constructed per retrieval with
`(store, timeline_id, cutoff_step, pov: ResolvedPOV, graph: GraphPolicy, episodic: EpisodicPolicy)`.

```text
def prepare(self) -> EpistemicProjector: ...
def project_mentions(self, raw_mentions, aliases) -> MentionProjection: ...
def project_graph(self, scene_entities, scene_edges, neighbor_entities,
                  background_edges, *, disguise_masks, pierced_disguises,
                  has_episodes) -> GraphProjection: ...
def project_episodes(self, candidates: Sequence[tuple[EpisodeRecord, bytes]])
    -> list[ProjectedEpisode]: ...
def compute_episode_gaps(self) -> list[EpisodeGap]: ...
def build_omniscient_view(self, active_entities, episodes) -> OmniscientView: ...
def build_pov_view(self, ranked_episodes, projected_by_id: Mapping[str, ProjectedEpisode], *,
                   include_gaps: bool) -> POVView: ...
```

All POV episode visibility, summary/embedding substitution, common-knowledge
detection, and provenance classification go through this one classifier; both
`project_episodes()` and `compute_episode_gaps()` share it. Because projection
happens before ranking, even custom `EpisodeRanker` plugins see only redacted
summaries and embeddings.

### Standalone resolver functions

```text
resolve_pov(store, timeline_id, cutoff_step, observer_chain, *,
            epistemic_default="open", include_ground_truth=False,
            include_episodes=True) -> list[ResolvedBelief]

epistemic_diff(store, timeline_id, cutoff_step, observer_a, observer_b, *,
               perspective="subjective", target_types=None,
               epistemic_default="open") -> EpistemicDiffReport

query_awareness(store, timeline_id, cutoff_step, target_type, target_key, *,
                candidate_observers=None, agent_kinds=("character", "agent"),
                epistemic_default="open", sources=None) -> TargetAwarenessReport

collect_omniscient_beliefs(store, timeline_id, cutoff_step) -> list[ResolvedBelief]

trace_prefixes(store, timeline_id, cutoff_step, observer_chain, *,
               target_type=None, target_key=None,
               include_ground_truth=False, include_episodes=True) -> PrefixSupportTrace
```

`PrefixSupportTrace` (`observer_chain`, `at_step`, `prefixes: tuple[PrefixSupport, ...]`,
`effective_order`, `target_type`, `target_key`) inspects every prefix of an
observer chain independently, flagging lower-order shortcuts (`PrefixSupport.is_shortcut`)
when a deeper chain is unsupported (`supported=False`).
The same behavior is exposed on a timeline as
`timeline.epistemics.resolve_pov(...)`, `.diff(...)`, `.query_awareness(...)`,
and `.trace_prefixes(...)`.

---

## Layer 3 — Workflows (`canonarc.workflows`)

### `StepRunner`

```python
DraftSanitizer = Callable[[StepContext, str, VerificationScorecard], str]

class VerificationBlockedError(RuntimeError):
    scorecard: VerificationScorecard
    trace: StepTrace | None

class StepRunner:
    def __init__(self, timeline: Timeline, *, adapter: PromptAdapter | None = None,
                 extractor: DeltaExtractor | None = None,
                 verifier: VerificationService | None = None,
                 extraction: ExtractionConfig | None = None,
                 intent_synthesizer: IntentSynthesizer | None = None,
                 on_verify_failure: Literal["raise", "sanitize"] = "raise",
                 sanitizer: DraftSanitizer | None = None) -> None: ...

    def extract_delta(self, ctx: StepContext, scene_text: str, *,
                      prev_text: str = "", next_text: str = "",
                      known_entity_scope: KnownEntityScope = "scene",
                      max_roster_entities: int | None = None,
                      usage: UsageCollector | None = None) -> ExtractionOutcome: ...

    def prepare_turn(self, step: int, stimulus: str = "", *,
                     query: RetrievalQuery,
                     coordinates: StepCoordinates | None = None,
                     focal_entity_id: str | None = None,
                     mode: IntentSynthesisMode = "auto",
                     prune_episodes: bool = True,
                     keep_causal_pins: bool = True,
                     rerank_voice: bool = True,
                     include_bystander_diffs: bool = True,
                     allow_omniscient: bool = False) -> PreparedTurn: ...

    def run_step(self, step: int, scene_text: str, *,
                 query: RetrievalQuery | None = None,
                 coordinates: StepCoordinates | None = None,
                 draft_text: str | None = None,
                 harvest_voice: bool = False, verify_draft: bool = False,
                 rerun_clean: bool = True, content_hash: str | None = None,
                 checkpoint_metadata: dict[str, Any] | None = None,
                 prev_text: str = "", next_text: str = "",
                 known_entity_scope: KnownEntityScope = "scene",
                 max_roster_entities: int | None = None,
                 prepared_turn: PreparedTurn | None = None,
                 digest: SituatedDigest | None = None,
                 intent: SituatedIntent | None = None) -> StepRunResult: ...

    def run_best_of_n(self, step: int, candidate_texts: Sequence[str], *,
                      query: RetrievalQuery | None = None,
                      coordinates: StepCoordinates | None = None,
                      extract_on_candidates: bool = False,
                      harvest_voice: bool = False,
                      promote_winner: bool = True,
                      prepared_turn: PreparedTurn | None = None) -> BestOfNRunResult: ...
```

`prepare_turn()` retrieves a context, builds a deterministic `SituatedDigest`,
optionally runs `intent_synthesizer` under the `"intent_synthesis"` usage stage,
projects the intent onto a copy of the context, and renders the prompt—without
writing to the timeline. `run_step()` executes retrieve → optional verification →
extract → optional voice harvest → one atomic commit, merges `prepared_turn.usage`
when provided, and returns the commit plus a `StepTrace` (explicit `digest=` /
`intent=` overrides win over `prepared_turn` for counterfactual tweaks).

**Zero-error verification gate:** with `verify_draft=True`, a failing
`VerificationScorecard` aborts the `StepTransaction` before any state, episode, or
voice writes are committed and raises `VerificationBlockedError` (carrying
`.scorecard` and `.trace`). With `on_verify_failure="sanitize"` and a `sanitizer`,
the draft is replaced by `sanitizer(ctx, draft_text, scorecard)` and re-verified;
the commit proceeds only if the sanitized draft passes.

```python
class CandidateEvaluation:
    index: int
    draft_text: str
    scorecard: VerificationScorecard
    speculative_trace: StepTrace | None

class BestOfNRunResult:
    winner_index: int | None
    winner_text: str | None
    commit: CommitResult | None
    trace: StepTrace | None
    candidates: tuple[CandidateEvaluation, ...]
```

`run_best_of_n()` evaluates each candidate in its own isolated
`timeline.speculate()` branch (no base-storage writes), filters
to `scorecard.passed == True`, and promotes the highest `overall_score` winner.
When `extract_on_candidates=True` each candidate is extracted and staged inside its
branch; otherwise extraction and voice harvesting happen only for the winner.
Losing branches are discarded, leaving zero orphan rows in SQLite.

```python
@dataclass(frozen=True, slots=True)
class ExtractionOutcome:
    raw_delta: StepDelta
    normalized_delta: StepDelta
    fuzzy_matches: tuple[FuzzyEntityMatch, ...] = ()
    skipped_by_policy: bool = False

@dataclass(frozen=True)
class PreparedTurn:
    raw_context: StepContext
    context: StepContext
    digest: SituatedDigest
    intent: SituatedIntent | None
    rendered_prompt: str
    synthesizer_invoked: bool
    usage: UsageCollector

@dataclass(frozen=True, slots=True)
class StepRunResult:
    commit: CommitResult | None
    trace: StepTrace
```

`extract_delta()` returns an empty, `skipped_by_policy=True` outcome when Tier 3
is disabled, and raises `ValueError` when no extractor is configured.

### Traces (`canonarc.workflows.traces`)

```python
KnownEntityScope = Literal["scene", "characters_compact", "all_compact"]

class VoiceHarvestTrace(BaseModel):
    candidates_extracted: int = 0
    gate1_rejected: int = 0
    gate2_rejected: int = 0
    staged_count: int = 0
    staged_exemplar_ids: list[str] = []

class DraftVerificationTrace(BaseModel):
    attempt: int
    label: str | None = None
    scorecard: VerificationScorecard
    # passed / error_count / warning_count / info_count properties delegate to scorecard

class StepTrace(BaseModel):
    schema_version: str = "1.0"
    timeline_id: str
    step: int
    lang: str | None = None
    rerun_clean: bool = True
    status: Literal["open", "committed", "skipped", "rolled_back"] = "open"
    content_hash: str | None = None
    checkpoint_metadata: dict[str, Any] = {}
    duration_ms: float | None = None
    context: StepContextSummary
    verification_traces: list[DraftVerificationTrace] = []
    extraction_skipped_by_policy: bool = False
    raw_delta: StepDelta | None = None
    staged_delta: StepDelta | None = None
    fuzzy_entity_matches: list[FuzzyEntityMatch] = []
    delta_counts: dict[str, int] = {}
    staged_extra_episodes: int = 0
    staged_extra_exemplars: int = 0
    voice_harvest: VoiceHarvestTrace
    harvested_voice_count: int = 0
    committed_episode_ids: list[str] = []
    indexed_exemplar_ids: list[str] = []
    error: str | None = None
    usage: TransactionUsageSummary
    situated_digest: SituatedDigest | None = None
    situated_intent: SituatedIntent | None = None
```

`TransactionUsageSummary` / `StageUsageSummary` aggregate token, cache, retry,
latency, and model-specific `estimated_cost_usd` metrics per stage; the rolled-up
cost sums each stage rather than re-pricing combined tokens under one model.

### Extraction configuration & helpers

```python
@dataclass(frozen=True)
class ExtractionSchemaOptions:
    include_aliases: bool = True
    include_base_attributes: bool = True
    include_entity_removal: bool = True
    include_flashbacks: bool = True
    include_hierarchy: bool = True
    include_salience: bool = True
    include_metadata: bool = False
    include_epistemic_advanced: bool = False
    compact: bool = True

@dataclass(frozen=True)
class ExtractionConfig:
    schema: ExtractionSchemaOptions = ExtractionSchemaOptions()
    fuzzy_guard: FuzzyEntityGuardConfig = FuzzyEntityGuardConfig()
    vocabulary: VocabularyConfig = VocabularyConfig()
```

#### Causal Vocabulary Registry (`canonarc.workflows`)

Opt-in controls for stabilizing extracted `entity_kinds`, `relation_types`,
`episode_predicates`, and `state_keys` without mutating the static
`system_prompt` (preserving prompt prefix-cache stability):

```python
VocabularyMode = Literal["off", "reuse_or_mint", "fixed"]

@dataclass(frozen=True, slots=True)
class VocabularyConfig:
    mode: VocabularyMode = "off"
    seed_entity_kinds: tuple[str, ...] = ()
    seed_relation_types: tuple[str, ...] = ()
    seed_episode_predicates: tuple[str, ...] = ()
    seed_state_keys: tuple[tuple[str, tuple[str, ...]], ...] = ()
    include_state_keys: bool = True
    include_episode_predicates: bool = False
    max_entity_kinds: int | None = None
    max_relation_types: int | None = None
    max_state_keys_per_kind: int | None = 20
    normalize_tokens: bool = True

    @property
    def enabled(self) -> bool: ...

@dataclass(frozen=True, slots=True)
class VocabularySnapshot:
    entity_kinds: tuple[str, ...] = ()
    relation_types: tuple[str, ...] = ()
    episode_predicates: tuple[str, ...] = ()
    state_keys_by_kind: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def to_dict(self) -> dict[str, Any]: ...
```

- `mode="off"` *(default)*: strict no-op (no extra snapshot edge/episode loads,
  no prompt or schema changes).
- `mode="reuse_or_mint"`: harvests active tokens from the causal `TimelineSnapshot`
  (ordered by `(-usage_count, token_name)` after pinned seeds), renders a terse
  active-vocabulary block in `user_prompt` only, and canonicalizes extracted
  tokens when `normalize_tokens=True`.
- `mode="fixed"`: returns only `seed_*` tokens and injects static JSON-schema
  `enum` constraints on `EntityDelta.kind`, `EdgeDelta.relation_type`, and
  `EpisodeInput.predicate` (keeping nullable branches valid).

Vocabulary helpers (exported from `canonarc.workflows`):

```text
extract_vocabulary_from_snapshot(snapshot, config, *, graph=None) -> VocabularySnapshot
format_vocabulary_block(vocab, config, *, graph=None) -> tuple[str, str] | None
canonicalize_vocabulary_token(raw: str, known: Sequence[str]) -> str
```

Timeline-bound helpers (preferred; import from `canonarc.workflows.extraction`):

```text
build_extraction_messages_for_timeline(timeline, ctx, scene_text, *,
    adapter=None, extraction=None, prev_text="", next_text="", compact_schema=None,
    known_entity_scope="scene", max_roster_entities=None) -> tuple[str, str]

build_extraction_prompt_for_timeline(timeline, ctx, scene_text, **kwargs) -> str

normalize_delta_for_timeline(timeline, delta, *, step=None,
    fuzzy_match_max_edit_distance=None, fuzzy_match_mode=None,
    fuzzy_match_record_alias=None, matches_out=None,
    vocabulary: VocabularyConfig | None = None) -> StepDelta
```

Snapshot-bound low-level helpers (for custom pipelines that already hold a
`TimelineSnapshot`):

```text
build_extraction_schema(graph: GraphPolicy | None = None,
                        extraction: ExtractionConfig | None = None) -> dict[str, Any]
build_extraction_messages_impl(snapshot, policy, ctx, scene_text, *, ...) -> tuple[str, str]
normalize_delta_impl(snapshot, delta, *, step=None, ...,
                     vocabulary: VocabularyConfig | None = None) -> StepDelta
format_compact_entity_roster(snapshot, ctx, *, seen_entity_ids, scope,
                             max_roster_entities=None) -> tuple[str, str] | None
```

`known_entity_scope="characters_compact"` appends a terse cast roster of other
active characters; `"all_compact"` includes all entity kinds. `max_roster_entities`
bounds the roster on large corpora.

### LLM workflow adapters

- `LLMEpisodeConsolidator(client: JsonCompletionClient, *, max_retries=1, max_tokens=512, temperature=0.0, min_salience=4.5, max_salience=7.5)` — Tier 6 batch summarizer.
- `LLMIntentSynthesizer(client: JsonCompletionClient, *, max_retries=1, max_tokens=512, temperature=0.0)` — pre-generation situated intent synthesizer.
- `LLMVoiceQualityScorer(extractor: JsonCompletionClient, *, batch_size=15, max_tokens=None, temperature=0.0, max_retries=1, system_prompt=..., fallback_scorer=None)` — batched Gate-2 judge.
- `LLMInflectionGenerator(extractor: JsonCompletionClient, *, cache_dir=None, max_tokens=None, temperature=0.0, max_retries=1, system_prompt=...)` — batched morphological inflections.
- `DEFAULT_EXTRACTION_INSTRUCTIONS`, `build_consolidation_prompt(...)`, `build_intent_synthesis_prompt(...)`.

All four share the `JsonCompletionClient` protocol and unified `UsageCollector` /
`record_usage` telemetry.

### Situated intent synthesis

Exported from `canonarc.workflows` (see [Situated Intent Synthesis](situated-intent.md)):

```text
IntentSynthesisMode = Literal["auto", "always", "deterministic"]

class IntentSynthesizer(Protocol):
    def synthesize(self, ctx: StepContext, digest: SituatedDigest, *,
                   stimulus: str = "") -> SituatedIntent: ...

build_situated_digest(timeline: Timeline, ctx: StepContext, *,
                      focal_entity_id: str | None = None,
                      cutoff_step: int | None = None,
                      include_bystander_diffs: bool = True,
                      allow_omniscient: bool = False) -> SituatedDigest

build_intent_synthesis_prompt(ctx: StepContext, digest: SituatedDigest, *,
                              stimulus: str = "") -> tuple[str, str]

apply_intent_to_context(timeline: Timeline, ctx: StepContext, intent: SituatedIntent, *,
                        query_text: str = "", prune_episodes: bool = True,
                        keep_causal_pins: bool = True, rerank_voice: bool = True,
                        top_k_voice: int | None = None,
                        cutoff_step: int | None = None) -> StepContext
```

---

## Layer 3 — Prompt Adapters (`canonarc.presets`)

Adapters render a `StepContext` and prune the extraction schema. They own **no**
policy; domain behavior lives in `WorldPolicy`, supplied separately.

```python
world = World("novel.sqlite", policy=translation_config())
timeline = world.timeline("main")
adapter = TranslationAdapter(show_entity_ids=False)
prompt = adapter.render(timeline.retrieve_context(step, RetrievalQuery(text=chunk)))
```

Every adapter implements:

- `render(ctx: StepContext) -> str`
- `extraction_instructions() -> str`
- `extraction_schema(config: WorldPolicy) -> dict[str, Any]`

| Adapter | Focus | Notable options |
| :--- | :--- | :--- |
| `InteractiveFictionAdapter` *(default)* | VNs, RPGs, text adventures | `include_background_edges`, `order_episodes_by`, `show_awareness`, `show_ignorant` |
| `TranslationAdapter` | Literary / game localization | `lexicon_only`, `show_entity_ids`, `include_kind`, `extra_attributes`, `max_attr_chars`, `max_voice_per_speaker`, `max_context_chars`, `entity_grouping`, `section_headers` |
| `SimulationAdapter` | Multi-agent simulations | `include_background_edges`, `order_episodes_by`, `show_awareness`, `show_ignorant` |
| `ConversationalAdapter` | Multi-party / Theory-of-Mind transcripts | `default_location_id`, `away_location_id`, `order_episodes_by="step"`, `deduplicate_voice_against_episodes=True`, epistemic-safe defaults |
| `NarrativeToMAdapter` | Prose Theory-of-Mind | slim extraction schema (see `DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS`) |
| `SituatedPromptAdapter` | Composable wrapper for any `PromptAdapter` | `include_digest_when_no_intent`, `section_header`, `render_turn(ctx, *, digest=None, intent=None)` (+ `format_situated_block`, `DEFAULT_SITUATED_SECTION_HEADER`) |

Pure policy factories (`canonarc.presets`):

```text
interactive_fiction_config(**overrides) -> WorldPolicy
translation_config(**overrides) -> WorldPolicy
simulation_config(**overrides) -> WorldPolicy
conversational_config(**overrides) -> WorldPolicy
narrative_tom_config(**overrides) -> WorldPolicy
```

Domain factories differ from `WorldPolicy.full()` through tailored
`VerificationPolicy` defaults: `translation_config()` uses a `reader` observer and
weights terminology/script/register/voice; `interactive_fiction_config()` and
`conversational_config()` use `co_present` observers; `simulation_config()` uses
`co_present_and_public` observers.

Custom adapters implement the `PromptAdapter` protocol
(`ContextRenderer.render` + `extraction_instructions` + `extraction_schema`) and
are passed to `StepRunner(timeline, adapter=...)`. Type aliases exported from
`canonarc.presets`: `EpisodeOrdering = Literal["score", "step"]`,
`EntityGrouping = Literal["flat", "cast_and_glossary", "by_kind"]`.

---

## Layer 3 — Series Bible (`canonarc.bible`)

```text
class BibleService:
    def __init__(self, timeline: Timeline) -> None: ...
    @property
    def timeline(self) -> Timeline: ...

    def bootstrap(self, sections: Sequence[BibleSection | Mapping[str, Any] | str], *,
                  client: JsonCompletionClient | None = None,
                  builder: BibleBuilder | None = None, source_lang=None,
                  target_lang=None, allowed_kinds=DEFAULT_ALLOWED_KINDS,
                  instructions="", system_prompt=None, prompt_builder=None,
                  ignore_patterns=(), max_notes_chars=300, cache_dir=None,
                  bypass_cache=False, max_tokens=None, temperature=0.0,
                  max_retries=1, step=0, mode="upsert", inherit_existing=True,
                  auto_inflect=True, batch_size=25, commit=True, dry_run=False,
                  export_path=None, export_format="auto", check_duplicates=True,
                  fuzzy_threshold=88.0, same_kind_only=True) -> BibleBootstrapReport: ...

    def export(self, path, *, format="auto", at_step=None, kinds=None,
               include_state=False, include_edges=None, include_aliases=True,
               include_inflections=None, include_provenance=False, lang=None,
               excel_bom=False) -> BibleExportResult: ...

    def render(self, *, format, at_step=None, ...) -> tuple[str, BibleExportResult]: ...

    def sync(self, path, *, format="auto", step=0, mode="upsert", target_lang=None,
             auto_inflect=True, batch_size=25, dry_run=False, column_map=None,
             ignore_columns=None) -> BibleSyncReport: ...

    def sync_if_changed(self, path, *, format="auto", step=0, mode="upsert",
                        target_lang=None, auto_inflect=True, batch_size=25,
                        dry_run=False, column_map=None, ignore_columns=None,
                        force=False) -> BibleSyncReport: ...

    @staticmethod
    def propose_drift_rules(scorecards: Sequence[VerificationScorecard], *,
                            min_occurrences: int = 2) -> BibleDriftProposal: ...
    @staticmethod
    def write_drift_proposal(proposal: BibleDriftProposal, path) -> Path: ...
```

The module-level functions `bootstrap_bible(timeline, sections, ...)`,
`export_bible(timeline, path, ...)`, `render_bible(timeline, *, format, ...)`,
`sync_bible(timeline, path, ...)`, `sync_bible_if_changed(timeline, path, ...)`, and
`propose_drift_rules(scorecards, *, min_occurrences=2)` are available from
`canonarc.bible`.

`propose_drift_rules()` aggregates repeated `terminology_fidelity` issues into
glossary/exonym lock suggestions and repeated `register_compliance` issues with
edge evidence into dyadic register edge patches. A suggestion is emitted only when
the same target/edge appears in at least `min_occurrences` distinct scorecards; the
returned `BibleDriftProposal` (`glossary`/`exonym_locks`,
`register_edges`/`edge_patches`, `summary()`, `has_changes`) can be written as a
JSON Bible patch via `write_drift_proposal()` and applied with
`BibleService.sync_if_changed(..., mode="merge")`.

Supporting types & helpers: `BibleBuildConfig`, `BibleSection`, `BibleBuilder`, `BibleDraft`,
`BibleConflict`, `BibleBootstrapReport`, `BibleExportResult`, `BibleSyncReport`,
`BibleExportFormat`, `BibleImportFormat`, `BibleSyncMode`, `BibleDriftProposal`,
`BibleGlossarySuggestion`, `BibleRegisterEdgeSuggestion`,
`infer_export_format`, `infer_import_format`, `BIBLE_SCHEMA_VERSION`,
`DEFAULT_ALLOWED_KINDS`.

`sync_if_changed()` stores the source file SHA-256 plus a sync-parameter
fingerprint in timeline metadata and short-circuits (`skipped=True`) when nothing
changed; rollback/delete operations invalidate the watermark. Read-only
provenance columns (`first_seen_step`, `first_seen_source`) are ignored during
diffs. `include_edges` defaults to whether Tier 2 is active; `include_inflections`
defaults to `True` for JSON and `False` for CSV/Markdown.

---

## Layer 3 — Verification (`canonarc.verify`)

```python
class VerificationService:
    def __init__(self, timeline: Timeline, *,
                 rules: Sequence[VerificationRule] | None = None,
                 inference_client: JsonCompletionClient | None = None,
                 observer_inference_client: JsonCompletionClient | None = None) -> None: ...

    def verify_step(self, step: int, source_text: str = "", target_text: str = "", *,
                   rules=None, include_rules=None, exclude_rules=None,
                   min_severity="info", lang=None, author_pov=None,
                   observer_povs=None, staged_facts=(), staged_commitments=(),
                   committed_commitments=(), committed_behaviors=()) -> VerificationScorecard: ...

    def verify_draft(self, ctx: StepContext, target_text: str, *,
                    source_text: str | None = None, rules=None,
                    include_rules=None, exclude_rules=None,
                    min_severity="info", lang=None,
                    include_all_timeline_entities=False,
                    author_pov=None, observer_povs=None,
                    staged_facts=(), staged_commitments=(),
                    committed_commitments=(), committed_behaviors=()) -> VerificationScorecard: ...

    def verify_timeline(self, *, from_step=0, to_step=None, texts=None,
                       text_provider=None, rules=None, include_rules=None,
                       exclude_rules=None, min_severity="info",
                       lang=None, load_episodes=None) -> VerificationScorecard: ...

    def find_duplicate_candidates(self, *, at_step=None, fuzzy_threshold=88.0,
                                  same_kind_only=True) -> list[DuplicateCandidate]: ...
```

`verify_draft()` is pure: it reads the pre-commit state (`step - 1` / the supplied
`StepContext`) and never mutates a transaction, so it can be retried inside a
`StepRunner` repair loop. `StepRunner.run_step(verify_draft=True, draft_text=...)`
records each attempt on `StepTrace.verification_traces` (full scorecards); a
failing draft raises `VerificationBlockedError` before any write unless
`on_verify_failure="sanitize"` and a sanitizer produce a passing re-verification.
`verify_timeline()` returns one scorecard for the range with `steps_audited` and
`rules_executed` populated.

Every entry point returns a dimension-weighted `VerificationScorecard`:
`scores` per `VerificationDimension`, weighted `overall_score`, `passed` against
`WorldPolicy.verification.fail_on`, structured `issues`, and `repair_brief`.
Weights, `fail_on`, `check_masked_morphology`, `fact_predicates`, and the fallback
Dual-POV observer selection (`default_observer_povs`) come from
`WorldPolicy.verification` (`VerificationPolicy`). Callers may instead pass
`author_pov` / `observer_povs` (e.g. `POVSpec.reader()`, `POVSpec.public()`, or
`POVSpec.single(entity_id)`) explicitly; `VerifyContext` precomputes
`belief_gaps`, `staged_commitments`, and `staged_facts`.

Built-in rules (9 default via `default_verification_rules()`):
`ExonymLeakRule`, `TargetTermComplianceRule`, `NearDuplicateEntityRule`,
`UnexplainedRegisterFlipRule`, `RegisterVocabularyDriftRule`,
`VoiceTargetAlignmentRule`, `DeterministicPOVLeakRule`,
`LedgerFactConsistencyRule`, and `CommitmentContinuityRule`. Opt-in rules:
`ScriptConsistencyRule`, `PlaceholderPreservationRule`,
`UntranslatedSourceRule`, `OmissionGuardRule`, and the model-assisted
`ObserverInferenceProbeRule` (requires a `JsonCompletionClient` and receives only
the isolated observer POV + draft, never `author_pov`). Rules whose
`required_tiers` are disabled by the active `GraphPolicy` are skipped
automatically. `DeterministicPOVLeakRule` checks disguise real names/aliases,
masked gender/honorific morphology, private state, and hidden episode anchors;
`LedgerFactConsistencyRule` uses schema-driven `VerificationPolicy.fact_predicates`.

Typed reports & helpers: `VerificationIssue` (with `code`, `rule_id`, `dimension`,
`severity`, `step`, `entity_ids`, `episode_id`, `target_key`, `span`,
`repair_hint`, `evidence`), `VerificationScorecard`, `DuplicateCandidate`,
`VerifyContext` (including `belief_gaps`, `staged_commitments`, `staged_facts`,
`author_pov`, `observer_povs`), `CallableVerificationRule`,
`VerificationSeverity`, `VerificationExportFormat`, `StepTextEntry`,
`StepTextProvider`, `build_verify_context`, `infer_verification_export_format`.
Export and format with `format_scorecard_summary(report)`,
`format_repair_instructions(report)`, `render_scorecard(report, "text" | "json" |
"jsonl" | "csv" | "markdown")`, or `export_scorecard(report, path, format="auto")`.

---

## Layer 3 — Theory of Mind (`canonarc.tom`)

```python
from canonarc.tom import (
    ToMService,
    detect_joining_participants, detect_recently_joined_participants,
    find_unobserved_episodes, get_presence_segments, get_absence_intervals,
    get_segment_cohort, build_recap_overhearing_prompt, link_recap_or_overhearing,
    ConstraintSpace, SubsetCountConstraint,
    revise_edge_credence, infer_actor_goals,
    CommitmentRecord, ObservedBehavior, ContradictionRecord,
    ContradictionDetector, detect_contradictions,
)
```

`canonarc.tom` is the domain-general Layer 3 Theory-of-Mind toolkit. All helpers
consume only the public `Timeline` surface (snapshots, retrieval, epistemics,
policy) and never reach into `.store`. Game-theory, speech-act, and
hidden-role/social-deduction modules live in the separate `counterarc` project.

### Presence, absence cohorts & recap linking

```text
PresenceSource = Literal["combined", "location", "witnesses"]
RecapLinkerClient = JsonCompletionClient | Callable[..., Any]

@dataclass(frozen=True)
class PresenceSegment:
    entity_id: str
    start_step: int
    end_step: int
    location_id: str = "room"

@dataclass(frozen=True)
class AbsenceInterval:
    entity_id: str
    start_step: int
    end_step: int
    location_id: str = "room"
    prior_present_step: int | None = None
    return_step: int | None = None

@dataclass(frozen=True)
class SegmentCohort:
    steps: tuple[int, ...]
    location_id: str
    always_present: tuple[str, ...]
    partially_present: tuple[str, ...]
    always_absent: tuple[str, ...]
    per_step_present: dict[int, tuple[str, ...]]

def detect_joining_participants(timeline, step, *, location_id="room",
                                speakers=(), agent_kinds=("character", "agent")) -> list[str]: ...
def detect_recently_joined_participants(timeline, step, *, window_steps=2, ...) -> list[str]: ...
def find_unobserved_episodes(timeline, participant_id, *, before_step, limit=20) -> list[EpisodeRecord]: ...
def get_presence_segments(timeline, entity_id, *, start_step=None, end_step=None,
                          location_id="room", agent_kinds=..., source="combined") -> list[PresenceSegment]: ...
def get_absence_intervals(timeline, entity_id, *, start_step=None, end_step=None,
                          location_id="room", agent_kinds=..., source="combined",
                          include_leading=False, include_trailing=True) -> list[AbsenceInterval]: ...
def get_segment_cohort(timeline, steps, *, location_id=None,
                       agent_kinds=..., source="combined") -> SegmentCohort: ...

def build_recap_overhearing_prompt(*, turn_text, joining_participants,
                                   present_participants,
                                   candidate_episodes_by_participant,
                                   prior_turns=()) -> str: ...
def link_recap_or_overhearing(timeline, step, turn_text, client, *,
                              joining_participants=None, present_participants=None,
                              location_id="room", speakers=(),
                              agent_kinds=("character", "agent"),
                              max_candidate_episodes=20, recap_window_steps=2,
                              prior_turns=(), apply=False, max_tokens=512,
                              temperature=0.0, require_testimony_summary=True) -> list[EpistemicUpdate]: ...
```

Presence/cohort helpers report *physical presence and direct episode witnesses*
on a timeline (zero LLM calls); later recaps or testimony do not alter past
`AbsenceInterval` spans. Use `find_unobserved_episodes()` or
`timeline.epistemics.resolve_pov()` for epistemic knowledge. `link_recap_or_overhearing`
runs zero LLM calls when nobody recently joined or no candidate episodes exist,
strictly validates returned episode IDs/listeners, and optionally commits the
updates (`apply=True`).

### Constraint-space inference & credence revision

`ConstraintSpace` maintains a vectorized NumPy
log-weight distribution over finite hidden-role or latent-trait assignment worlds:

```python
class ConstraintSpace:
    @classmethod
    def from_label_counts(cls, entities, label_counts, *, pinned_labels=None,
                          world_predicate=None) -> ConstraintSpace: ...
    @classmethod
    def from_assignments(cls, entities, assignments, *, prior_weights=None) -> ConstraintSpace: ...
    def copy(self) -> ConstraintSpace: ...
    def add_constraint(self, constraint: SubsetCountConstraint, *,
                       allow_empty_fallback: bool = True) -> bool: ...
    def apply_world_log_likelihoods(self, ...) -> ...: ...
    def apply_world_likelihoods(self, ..., likelihood_floor=1e-3, temperature=1.0) -> ...: ...
    def apply_entity_likelihoods(self, entity_id, label_likelihoods, ...) -> ...: ...
    def apply_evidence_log_odds(self, log_odds, *, weight=1.0,
                                max_abs_delta=None, center=True) -> ...: ...
    def conditioned_on_mask(self, valid_mask) -> ConstraintSpace: ...
    def partition_posteriors(self, partition_ids) -> dict[Hashable, ConstraintSpace]: ...
    def marginals(self) -> dict[str, dict[str, float]]: ...
    def group_marginals(self, target_labels) -> ...: ...
    def prob_subset_count(self, subset, target_labels, *, min_count=0, max_count=None) -> float: ...
    def prob_entity_label(self, entity_id, labels) -> float: ...
    def entropy(self, normalized: bool = True) -> float: ...
    def map_assignment(self) -> dict[str, str]: ...
    def support_size(self) -> int: ...
    def to_epistemic_updates(self, observer_id, *, relation_type="inferred_role",
                             group_labels=None) -> list[EpistemicUpdate]: ...

@dataclass(frozen=True)
class SubsetCountConstraint:
    entities: frozenset[str]
    target_labels: frozenset[str]
    min_count: int | None = None
    max_count: int | None = None
    reason: str = ""

def revise_edge_credence(timeline, *, observer_id, target_id, relation_type="credence",
                         likelihood_ratio=1.0, default_credence=None,
                         min_credence=0.05, max_credence=1.0, reason="",
                         apply=False, at_step=None, step=None, metadata=None) -> float: ...
```

`SubsetCountConstraint` hard-eliminates violating worlds (`-inf` log-weight);
with `allow_empty_fallback=True` a conflicting constraint preserves the
pre-conflict distribution and sets `space.conflict_detected = True`.
`to_epistemic_updates()` emits edge-targeted `source="inference"` updates so later
perceptions do not clobber inferred-role posteriors. `revise_edge_credence()`
updates an `observer_id -> target_id` edge in log-odds space and, with
`apply=True`, writes it back via the public API.

### POV-conditioned actor-goal inversion

```python
GoalInferenceClient = RecapLinkerClient

@dataclass(frozen=True)
class GoalInferenceResult:
    observer_id: str
    actor_id: str
    hypotheses: tuple[str, ...] = ()
    posterior: dict[str, float] = {}
    prior: dict[str, float] = {}
    likelihoods: dict[str, float] = {}
    entropy: float = 0.0
    normalized_entropy: float = 0.0
    map_hypothesis: str = ""
    committed: bool = False
    updates: tuple[EpistemicUpdate, ...] = ()
    evidence_episode_ids: tuple[str, ...] = ()
    attributed_belief_episode_ids: tuple[str, ...] = ()
    open_set: bool = False

def infer_actor_goals(timeline, *, observer_id, actor_id, client,
                      candidate_hypotheses=(), num_generated_hypotheses=4,
                      null_hypothesis="routine behavior / no hidden agenda",
                      max_episodes=20, prior=None, likelihood_floor=1e-3,
                      posterior_temperature=1.0, commit_entropy_threshold=0.5,
                      min_posterior=0.65, relation_type="inferred_goal",
                      apply=False, max_tokens=1024,
                      llm_temperature=0.0) -> GoalInferenceResult: ...
```

Collects observed actor actions from `POVSpec.single(observer_id,
epistemic_default="closed", include_epistemic_gaps=True)` and attributed actor
beliefs from `POVSpec.nested(observer_id, actor_id, epistemic_default="closed",
include_epistemic_gaps=True)`. Closed-set callers (with `candidate_hypotheses`)
pay one JSON LLM call; open-set callers pay two (propose + score). The Bayesian
update is exact NumPy math; when the posterior is sharp enough and `apply=True`,
an edge-targeted `inferred_goal` belief is committed.

### Commitment continuity & facade reversals

```python
class ContradictionDetector:
    def __init__(self, timeline: Timeline | None = None, *,
                 max_step_window: int | None = None, flip_threshold: float = 0.60,
                 min_prior_stance: float = 0.0,
                 require_same_predicate: bool = False,
                 facade_relation: str = "facade") -> None: ...
    def detect(self, commitments=(), behaviors=(), edges=None, *,
               actor_ids=None, timeline=None, include_commitments=True,
               include_facade=True,
               facade_edges=None) -> list[ContradictionRecord]: ...
    def intervening_episode_ids(self, *, actor_id, target_ids, prior_step, step,
                                timeline=None, exclude_episode_ids=()) -> tuple[str, ...]: ...

def detect_contradictions(...) -> list[ContradictionRecord]: ...
```

The detector compares `CommitmentRecord`s against later `ObservedBehavior`s
(opposite polarity, optionally same predicate) and abrupt Tier-2 `facade` edge
polarity flips. When bound to a timeline, every candidate breach is checked
through the **actor's own POV**; if the actor witnessed or received testimony
about an intervening episode involving the targets between `prior_step` and
`step`, the breach is suppressed. `ContradictionRecord` carries
`kind="commitment_breach" | "facade_reversal"`, the commitment/behavior records,
and `intervening_episode_ids`.

### `ToMService`

```python
class ToMService:
    def __init__(self, timeline: Timeline) -> None: ...
    def detect_joining_participants(self, step, *, location_id="room", speakers=(),
                                    agent_kinds=("character", "agent")) -> list[str]: ...
    def detect_recently_joined_participants(self, step, *, window_steps=3, ...) -> list[str]: ...
    def find_unobserved_episodes(self, participant_id, *, before_step, limit=20) -> list[EpisodeRecord]: ...
    def get_presence_segments(self, entity_id, *, ...) -> list[PresenceSegment]: ...
    def get_absence_intervals(self, entity_id, *, ...) -> list[AbsenceInterval]: ...
    def get_segment_cohort(self, steps, *, ...) -> SegmentCohort: ...
    def link_recap_or_overhearing(self, step, turn_text, client, *, apply=False,
                                  ...) -> list[EpistemicUpdate]: ...
    def infer_actor_goals(self, *, observer_id, actor_id, client, **kwargs) -> GoalInferenceResult: ...
    def revise_edge_credence(self, *, observer_id, target_id, relation_type="credence",
                             likelihood_ratio=1.0, ...) -> float: ...
    def apply_constraint_space(self, space, observer_id, *, at_step=None,
                               relation_type="inferred_role", group_labels=None,
                               apply=True) -> list[EpistemicUpdate]: ...
    def detect_contradictions(self, commitments=(), behaviors=(), *, at_step=None,
                              actor_ids=None, detector=None, edges=None,
                              max_step_window=None, flip_threshold=0.60,
                              include_facade=True) -> list[ContradictionRecord]: ...
    def detect_commitment_breaches(self, commitments, behaviors, **kwargs) -> list[ContradictionRecord]: ...
    def detect_facade_reversals(self, **kwargs) -> list[ContradictionRecord]: ...
```

`ToMService(timeline)` binds the module helpers to one timeline; `timeline` is
exposed as `.timeline`. The facade never exposes the storage backend.

---

## Extension Protocols, Plugins & Adapters

### Hooks (`canonarc.hooks`)

```python
class EngineHooks(Protocol):
    def on_before_commit(self, step, timeline_id, delta, exemplars, episodes) -> None: ...
    def on_after_commit(self, step, timeline_id, committed_episodes, indexed_exemplars) -> None: ...
    def on_rollback(self, step, timeline_id, deleted_count) -> None: ...
    def on_branch(self, timeline_info: TimelineInfo) -> None: ...
    def on_gate_rejected(self, stage, text, reason, metadata) -> None: ...
    def on_entities_merged(self, report: EntityMergeReport) -> None: ...
    def on_episodes_consolidated(self, timeline_id, step, consolidated,
                                 source_episode_ids) -> None: ...
```

`BaseEngineHooks` is the no-op base. Inject hooks with
`WorldPlugins(hooks=(...)`); they are emitted only after a clean commit (for
commit hooks) and are never called inside a storage transaction.

### Observability (`canonarc.observability` & `canonarc.epistemics`)

```python
class ObservabilityPolicy(Protocol):
    requires_active_state: bool
    def derive_epistemics(self, *, step: int, delta: StepDelta,
                          active_entities: Sequence[EntityRecord],
                          active_edges: Sequence[DirectedEdgeRecord]) -> list[EpistemicUpdate]: ...
```

- `ExplicitWitnessPolicy` *(default, `canonarc.observability`)* — `requires_active_state=False`; compiles
  episode participants/witnesses into `group`/`chain` perception updates and
  passes through explicit `delta.epistemic_updates`.
- `CoLocationObservabilityPolicy(*, restricted_rooms=None, hidden_triggers=None,
  location_state_key="location", location_relation="located_at",
  agent_kinds=("character", "agent"))` *(`canonarc.epistemics`)* — `requires_active_state=True`; emits
  common-knowledge watermarks for co-located unrestricted agents. Absent agents
  receive no update and resolve as `"stale"` on read.

### Embedders (`canonarc.embedders`)

- `Embedder` protocol: `embed_text(text) -> np.ndarray`, optional
  `embed_batch(texts)`.
- `OfflineNgramEmbedder(dim=128)` — zero-dependency, CJK-aware, signed CRC32
  feature hashing.
- `CallableEmbedder(fn, *, batch_fn=None, embedder_id=None, dim=None)`.
- `OpenAICompatibleEmbedder(*, model="text-embedding-3-small", api_key=None,
  base_url="https://api.openai.com/v1", timeout=30.0, headers=None, dim=None)`.
- `OllamaEmbedder(*, model="nomic-embed-text", base_url="http://localhost:11434",
  timeout=30.0, dim=None)`.
- `embed_texts_batch(embedder, texts)`, `get_embedder_info(embedder)`,
  `EmbedderMismatchError`.

Inject via `WorldPlugins(embedder=...)`; mismatch handling comes from
`WorldPolicy.on_embedder_mismatch` (`"warn"` default, `"raise"`, `"reindex"`,
`"ignore"`). `world.reindex_embeddings(batch_size=128)` re-embeds episodes, voice
exemplars, and epistemic override embeddings.

### Extractors & token telemetry (`canonarc.extractors`)

- `DeltaExtractor` protocol: `extract_delta(system_prompt, user_prompt, scene_text) -> StepDelta`.
- `JsonCompletionClient` protocol: `call_json_api(prompt, *, system_prompt=None,
  max_tokens=None, temperature=None) -> tuple[str, TokenUsage]`.
- `CallableExtractor(fn=None, *, messages_fn=None, model=None, system_prompt=None,
  max_retries=1, repair_fn=None, on_usage=None, ...)`.
- `OpenAICompatibleExtractor(*, model="gpt-4o-mini", ..., on_usage=None)` with
  `.from_lmstudio()`, `.from_gemini()`, `.from_deepseek()` (automatically retries
  transient HTTP status codes and dropped keep-alive connections such as
  `RemoteDisconnected`).
- `CachedDeltaExtractor(extractor, cache_dir, *, model_id=None,
  system_prompt=None, bypass_cache=False)` — content-addressed SHA-256 disk cache.
  Cache misses capture usage inside a locally scoped, `ContextVar`-backed
  `UsageCollector`, so concurrent misses on a shared extractor cannot observe one
  another's token counts. Custom extractors that do not emit `record_usage`
  events fall back to exactly one billed call measured by wall-clock latency.
- `TokenUsage`, `UsageCollector`, `UsageEvent`, `UsageInput`, `RawStepDelta`,
  `CallableReturn`, `record_usage`, `suppress_usage_recording`,
  `MODEL_PRICING_PER_1M_USD`, `get_model_pricing_per_1m_usd`, `load_dotenv`,
  `resolve_client_model`, `resolve_lmstudio_model`,
  `validate_json_completion_client`.

### Voice quality scorers & Gate 1 (`canonarc.voice`)

- `VoiceQualityScorer` protocol: `score_candidate(candidate, *, metadata,
  context=None) -> float | VoiceScoreResult`, optional
  `score_candidates_batch(...)`.
- `HeuristicVoiceQualityScorer(*, optimal_min_words=16, optimal_max_words=45,
  distinctiveness_weight=4.2, lexical_diversity_weight=2.3, length_weight=1.5,
  attribution_weight=1.2, expressiveness_weight=0.8, artifact_penalty=2.5)`.
- `CallableVoiceQualityScorer(fn)`.
- `VoiceScoreResult(score, reason="", metadata_updates={})`,
  `score_voice_candidates_batch(scorer, candidates, metadatas, *, context=None)`.
- `IngestionGate(min_words=12, max_words=60, min_distinctiveness=0.40,
  min_quality=8.0, *, max_similarity=1.0, ignore_patterns=(),
  text_normalizer=None)` and `IngestionGate.from_policy(voice, text=None, *,
  text_normalizer=None)`:
  - `text_similarity(text_a, text_b) -> float` (normalized lexical similarity in
    `[0.0, 1.0]`).
  - `extract_candidates(text, *, source_text="", prev_text="", next_text="",
    existing_texts=(), speaker_resolver=None, on_rejected=None,
    ignore_patterns=None, text_normalizer=None) -> list[DialogueCandidate]`.
  - `evaluate_utterance(text, *, speaker_id=None, addressee_id=None,
    source_text="", existing_texts=(), on_rejected=None, ignore_patterns=None,
    text_normalizer=None) -> DialogueCandidate | None` (direct Gate 1 on
    attributed/unquoted speech).
  - `passes_quality_gate(exemplar) -> bool`.
- `DIALOGUE_PATTERNS`, `VoiceTarget`, `VoiceBank(embedder=..., gate=...)`,
  `resolve_speaker_voice_targets(...)`.

### Inflections (`canonarc.lexical`)

- `InflectionRequest(name, lang, gender=None, kind="character", declension=None)`.
- `InflectionGenerator` protocol: `generate_inflections(name, lang, *, gender=None,
  kind="character", declension=None) -> list[str]`.
- `CallableInflectionGenerator(fn, *, use_cache=True)`.
- `generate_inflections_batch(generator, items, *, batch_size=25)`.
- Prompt builders `build_inflection_prompt(...)` and `build_batch_inflection_prompt(items)` live in `canonarc.workflows.inflection`.

### Episode ranking & consolidation (`canonarc.episodic`)

- `EpisodeRanker` protocol: `rank_episodes(*, current_step, query_text,
  candidates: Sequence[ProjectedEpisode], scene_entity_ids, pinned_episode_ids=None,
  policy=..., top_k=5)`.
- `DefaultEpisodeRanker(embedder=None)`.
- `EpisodeConsolidator` protocol, `ConsolidationSummary`,
  `CallableEpisodeConsolidator(fn, *, min_salience=4.5, max_salience=7.5)`,
  `HeuristicEpisodeConsolidator(*, max_chars=600, default_salience=6.0,
  max_participants=5)`.
- `LLMEpisodeConsolidator` lives in `canonarc.workflows`.

### Text masking (`canonarc.text_masking`)

`TextNormalizer`, `COMMON_MARKUP_PATTERNS`, `COMMON_PLACEHOLDER_PATTERNS`,
`compile_ignore_patterns`, `mask_ignored_spans`, `strip_ignored_spans`,
`apply_text_masking`. Audit rules and lexical resolution use offset-preserving
masking; voice harvesting and query embeddings use prose stripping.

---

## CLI Reference (`canonarc`)

Installed as a console script via `[project.scripts]` (`canonarc.cli:main`):

```bash
# Render the hierarchical timeline branch tree (pass --json for machine-readable output)
canonarc tree story_save.sqlite [--json]

# Inspect active point-in-time world state on a timeline (supports higher-order --pov-chain)
canonarc inspect story_save.sqlite [--timeline main] [--step 85] [--inclusive] [--pov char_arthur] [--pov-chain bob>alice] [--epistemic-default open|closed] [--text "scene cue"] [--json]

# Compare epistemic beliefs between two observers (subjective anti-metagaming or omniscient)
canonarc epistemic-diff story_save.sqlite char_alice char_bob [--timeline main] [--step 85] [--perspective subjective|omniscient] [--target-types entity,episode] [--epistemic-default open|closed] [--json]

# Trace epistemic alignment changes between two observers across steps
canonarc trace-gaps story_save.sqlite char_alice public [--timeline main] [--from-step 0] [--to-step 85] [--perspective subjective|omniscient] [--json]

# Diff active entities, edges, and aliases between two branches at a specific step
canonarc diff story_save.sqlite timeline_a timeline_b --step 85 [--json]

# Show causal revision trajectory (valid_from..valid_to) for an entity, edge, or alias key
canonarc history story_save.sqlite char_arthur [--timeline main] [--type entity|edge|alias] [--json]

# Export Series Bible to CSV, JSON, or Markdown (use '-' for stdout)
canonarc export story_save.sqlite bible.csv [--format auto|csv|json|md] [--timeline main] [--step N] [--kinds character,term] [--lang sr] [--include-state] [--no-edges] [--no-aliases] [--include-inflections|--exclude-inflections] [--include-provenance] [--excel-bom] [--json]

# Sync a CSV or JSON Series Bible into the database (offline; auto_inflect disabled in CLI)
canonarc import story_save.sqlite bible.csv [--format auto|csv|json] [--timeline main] [--step 0] [--mode upsert|merge|replace] [--target-lang sr] [--column-map SRC=DST] [--ignore-column COL] [--if-changed] [--force] [--dry-run] [--json]

# Run dimension-weighted deterministic verification rules (exits 1 if --fail-on threshold matched)
canonarc verify story_save.sqlite [--timeline main] [--step 2 --source s2_en.txt --target s2_sr.txt] [--from-step 0 --to-step 10] [--pairs-jsonl pairs.jsonl] [--rules exonym_leak,near_duplicate_entity] [--exclude-rules ...] [--min-severity info|warning|error] [--fail-on error|warning|none] [--format auto|text|json|jsonl|csv|markdown] [-o report.csv] [--excel-bom] [--json]

# Scan all active entities for near-duplicate merge candidates (read-only; prints ready-to-run merge hints)
canonarc duplicates story_save.sqlite [--timeline main] [--step N] [--threshold 88.0] [--allow-cross-kind] [--json]

# Atomically merge a duplicate entity into a canonical entity
canonarc merge story_save.sqlite char_poirot char_hercule_poirot [--timeline main] [--step N] [--no-attributes] [--no-edges] [--no-voice] [--no-episodes] [--conflict-strategy canonical_wins|duplicate_wins] [--allow-kind-mismatch] [--reason "..."] [--dry-run] [--json]
```

---

## Migrating from the Pre-Refactor Facade

Upgrading from the older `CanonArcEngine` / `SchemaPolicy` / `DomainPreset` API? See the dedicated [Migration Guide](migration.md).
