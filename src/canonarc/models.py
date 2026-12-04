from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


def extract_episode_override_summary(
    believed_payload: Mapping[str, Any] | None,
    metadata: Mapping[str, Any] | None = None,
) -> str | None:
    """Extracts an episode summary override from ``believed_payload['summary']`` or ``metadata['relayed_summary']``."""
    if isinstance(believed_payload, Mapping):
        raw_summary = believed_payload.get("summary")
        if isinstance(raw_summary, str) and raw_summary.strip():
            return raw_summary.strip()
    if isinstance(metadata, Mapping):
        relayed = metadata.get("relayed_summary")
        if isinstance(relayed, str) and relayed.strip():
            return relayed.strip()
    return None

EpistemicScope = Literal["chain", "group", "public"]
EpistemicStatus = Literal["active", "forgotten", "suppressed"]
EpistemicSource = Literal["perception", "testimony", "inference", "memory", "imagination", "narration"]
EpistemicRepresentation = Literal["explicit", "implicit"]
TruthStatus = Literal["aligned", "stale", "deceived", "false", "unknown"]
TargetType = Literal["entity", "edge", "alias", "episode"]
RecapCompleteness = Literal["full", "partial"]

ENTITY_KIND_PREFIXES: dict[str, str] = {
    "character": "char",
    "location": "loc",
    "artifact": "item",
    "item": "item",
    "faction": "fac",
    "organization": "org",
    "term": "term",
}

ENTITY_KIND_HEADINGS: dict[str, str] = {
    "character": "Characters",
    "location": "Locations",
    "faction": "Factions",
    "organization": "Organizations",
    "artifact": "Artifacts",
    "item": "Items",
    "term": "Terms & Glossary",
    "terminology": "Terminology",
}


class TimelineInfo(BaseModel):
    """Metadata for a timeline branch."""
    timeline_id: str
    parent_id: str | None = None
    fork_step: int | None = None
    head_step: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class StepCheckpoint(BaseModel):
    """Recorded proof that a discrete step was committed on a timeline."""
    timeline_id: str = "main"
    step: int
    content_hash: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResumePlan(BaseModel):
    """Structured resume and invalidation plan produced by CanonArcEngine.plan_resume."""
    timeline_id: str = "main"
    causal: bool = True
    reusable_steps: list[int] = Field(default_factory=list)
    pending_steps: list[int] = Field(default_factory=list)
    missing_steps: list[int] = Field(default_factory=list)
    stale_steps: list[int] = Field(default_factory=list)
    invalidated_steps: list[int] = Field(default_factory=list)
    orphaned_steps: list[int] = Field(default_factory=list)
    first_stale_step: int | None = None
    rollback_to_step: int | None = None
    fork_conflict_step: int | None = None
    rollback_applied: bool = False
    deleted_rows: int = 0

    @property
    def steps_to_purge(self) -> list[int]:
        """Sorted union of stale, causally invalidated, and orphaned steps whose external outputs should be purged."""
        return sorted(set(self.stale_steps) | set(self.invalidated_steps) | set(self.orphaned_steps))

    @property
    def is_up_to_date(self) -> bool:
        """True when all planned steps are reusable and no rollback or purge is pending."""
        return not self.pending_steps and self.rollback_to_step is None and not self.orphaned_steps

    @property
    def needs_rollback(self) -> bool:
        """True when a database rollback or targeted step purge is required and has not yet been applied."""
        if self.rollback_applied:
            return False
        if self.causal:
            return self.rollback_to_step is not None
        return bool(self.stale_steps or self.orphaned_steps)


class EntityRecord(BaseModel):
    """Unified Tier 1 (base_attributes) + Tier 3 (rolling state) entity record."""
    entity_id: str = Field(description="Canonical ID, e.g. 'char_arthur'")
    kind: str = Field(
        default="character",
        description="'character', 'faction', 'organization', 'location', 'artifact', 'term'",
    )
    canonical_name: str = Field(description="Primary display name, e.g. 'Arthur'")
    base_attributes: dict[str, Any] = Field(
        default_factory=dict,
        description="Tier 1 attributes (gender, declension, archetype, target_rendering)",
    )
    state: dict[str, Any] = Field(
        default_factory=dict,
        description="Tier 3 rolling state (e.g. {'mood': 'furious', 'disguise': 'beggar'})",
    )
    private_state: dict[str, Any] = Field(
        default_factory=dict,
        description="Internal state hidden from other observers (true intent, secret injury, guilt)",
    )
    disguised_as: str | None = Field(
        default=None,
        description="Epistemic annotation when a disguise is active and pierced by the POV observer",
    )
    valid_from_step: int = 0
    valid_to_step: int | None = None
    first_seen_step: int | None = None
    # Causal provenance (Pitfall 2) & state trajectory (Pitfall 5)
    caused_by_episode_id: str | None = None
    reason: str | None = None
    prior_state: dict[str, Any] | None = None
    prior_step: int | None = None
    revision_count: int = 1


class AliasRecord(BaseModel):
    """Tier 4: 1-hop alias / coreference / disguise mapping."""
    alias: str = Field(description="Surface string or epithet, e.g. 'the old wizard'")
    entity_id: str = Field(description="Target canonical entity_id, e.g. 'char_merlin'")
    kind: Literal["permanent", "epithet", "disguise", "title", "inflection"] = "epithet"
    lang: str | None = Field(
        default=None,
        description="Optional ISO/BCP-47 language tag (e.g. 'en', 'sr', 'ru'); None means language-neutral",
    )
    persona_name: str | None = Field(
        default=None,
        description="Surface identity shown to fooled observers when kind='disguise'",
    )
    valid_from_step: int = 0
    valid_to_step: int | None = None


class DirectedEdgeRecord(BaseModel):
    """Tier 2, 3 & 4: Directed typed relationship (source_id -[relation_type]-> target_id)."""
    source_id: str
    target_id: str
    relation_type: str = Field(
        default="stance",
        description="Predicate/category of the edge, e.g. 'stance', 'kinship', 'debt', 'allegiance'",
    )
    state: dict[str, Any] = Field(
        default_factory=dict,
        description="Materialized state for this relation_type, e.g. {'register': 'ti', 'tone': 'angry'}",
    )
    valid_from_step: int = 0
    valid_to_step: int | None = None
    first_seen_step: int | None = None
    # Causal provenance (Pitfall 2) & state trajectory (Pitfall 5)
    caused_by_episode_id: str | None = None
    reason: str | None = None
    prior_state: dict[str, Any] | None = None
    prior_step: int | None = None
    revision_count: int = 1


# --- Tier 6: Episodic Event Ledger ---

class EpisodeRecord(BaseModel):
    """Tier 6: Discrete N-ary narrative event / episode anchored at a causal step."""
    episode_id: str = ""
    timeline_id: str = "main"
    step: int = 0
    seq: int = 0
    predicate: str = Field(
        default="event",
        description="Category of episode, e.g. 'argument', 'betrayal', 'item_transfer', 'revelation'",
    )
    summary: str = Field(
        description="Concise narrative summary, e.g. 'Arthur betrayed Lancelot at the tournament'",
    )
    participants: dict[str, str] = Field(
        default_factory=dict,
        description="N-ary role map: entity_id -> semantic role (e.g. {'char_arthur': 'actor', 'char_lancelot': 'target', 'item_excalibur': 'instrument'})",
    )
    witnesses: list[str] = Field(
        default_factory=list,
        description="Entity IDs who directly witnessed the episode (compiled into group/chain epistemic updates)",
    )
    location_id: str | None = Field(
        default=None,
        description="Optional canonical location entity_id where the episode occurred",
    )
    story_time: int | float | str | None = Field(
        default=None,
        description="Optional diegetic / story-world time independent of discourse step",
    )
    chapter_id: str | None = Field(
        default=None,
        description="Optional hierarchical chapter or act identifier",
    )
    scene_id: str | None = Field(
        default=None,
        description="Optional hierarchical scene identifier",
    )
    consolidated_from: list[str] = Field(
        default_factory=list,
        description="Optional list of source episode_ids compacted into this summary episode",
    )
    salience: float = Field(
        default=5.0,
        ge=0.0,
        le=10.0,
        description="Plot importance score in [0.0, 10.0]; high-salience events resist temporal decay",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    match_score: float = 0.0


class EpistemicUpdate(BaseModel):
    """Unified epistemic belief update supporting private chains, group common knowledge, and public facts."""

    scope: EpistemicScope = "chain"
    observer_chain: list[str] = Field(
        default_factory=list,
        description="Ordered observer chain (e.g. ['bob'] or ['bob', 'alice']) when scope='chain'",
    )
    group_members: list[str] = Field(
        default_factory=list,
        description="Common-knowledge group entity IDs when scope='group'",
    )
    target_type: TargetType
    target_key: str
    status: EpistemicStatus = "active"
    source: EpistemicSource = "perception"
    representation: EpistemicRepresentation = "explicit"
    as_of_step: int | None = None
    believed_payload: dict[str, Any] | None = None
    is_deceptive: bool = Field(
        default=False,
        description=(
            "True when believed_payload represents a deceptive cover story or intentionally "
            "false belief override (False for truthful partial/relayed summaries or honest beliefs)"
        ),
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_scope_fields(self) -> EpistemicUpdate:
        clean_chain = [c.strip() for c in self.observer_chain if isinstance(c, str) and c.strip()]
        seen_members: set[str] = set()
        clean_members: list[str] = []
        for m in self.group_members:
            if isinstance(m, str) and m.strip():
                ms = m.strip()
                if ms not in seen_members:
                    seen_members.add(ms)
                    clean_members.append(ms)
        self.observer_chain = clean_chain
        self.group_members = clean_members

        if self.scope == "chain":
            if not self.observer_chain:
                raise ValueError("observer_chain must be non-empty when scope='chain'.")
            if self.group_members:
                raise ValueError("group_members must be empty when scope='chain'.")
        elif self.scope == "group":
            if not self.group_members:
                raise ValueError("group_members must be non-empty when scope='group'.")
            if self.observer_chain:
                raise ValueError("observer_chain must be empty when scope='group'.")
        elif self.scope == "public" and (self.observer_chain or self.group_members):
            raise ValueError("observer_chain and group_members must be empty when scope='public'.")
        return self


class ResolvedBelief(BaseModel):
    """Materialized belief resolved for a specific observer_chain at a cutoff step."""

    observer_chain: list[str]
    belief_order: int
    scope: EpistemicScope
    target_type: TargetType
    target_key: str
    status: EpistemicStatus
    source: EpistemicSource
    representation: EpistemicRepresentation
    truth_status: TruthStatus
    as_of_step: int | None = None
    formed_at_step: int
    believed_value: dict[str, Any] | str
    ground_truth_value: dict[str, Any] | str | None = None


class BeliefGap(BaseModel):
    """Single epistemic discrepancy between two observers (used by epistemic_diff)."""

    target_type: TargetType
    target_key: str
    gap_kind: Literal["missing", "stale", "deceived", "false", "divergent"]
    observer_a_belief: ResolvedBelief | None = None
    observer_b_belief: ResolvedBelief | None = None
    ground_truth_value: dict[str, Any] | str | None = None


class EpistemicDiffReport(BaseModel):
    """Structured report comparing epistemic states of two observers."""

    timeline_id: str
    step: int
    observer_a: str
    observer_b: str
    perspective: Literal["subjective", "omniscient"]
    gaps: list[BeliefGap] = Field(default_factory=list)


class TargetAwarenessReport(BaseModel):
    """Inverse epistemic query report: who knows (directly or indirectly), is deceived about, or is ignorant of a target."""

    timeline_id: str
    step: int
    target_type: TargetType
    target_key: str
    is_public: bool = False
    direct_aware: list[str] = Field(default_factory=list)
    indirect_aware: list[str] = Field(default_factory=list)
    aware_by_source: dict[EpistemicSource, list[str]] = Field(default_factory=dict)
    deceived: list[str] = Field(default_factory=list)
    forgotten: list[str] = Field(default_factory=list)
    suppressed: list[str] = Field(default_factory=list)
    ignorant: list[str] = Field(default_factory=list)
    has_divergent_belief: bool = False

    @property
    def aware(self) -> list[str]:
        """All non-deceived observers who currently hold an active belief (direct or indirect)."""
        return sorted(set(self.direct_aware) | set(self.indirect_aware))

    @property
    def unaware(self) -> list[str]:
        """All candidate observers who do not currently hold an active belief (ignorant, forgotten, or suppressed)."""
        return sorted(set(self.ignorant) | set(self.forgotten) | set(self.suppressed))


# --- Tier 3 Deltas (Resolved-on-Write) ---

class EntityDelta(BaseModel):
    """Mutation to an entity at a discrete step."""
    entity_id: str
    canonical_name: str | None = None
    kind: str | None = None
    base_attributes: dict[str, Any] = Field(default_factory=dict, description="Merged into base_attributes")
    state: dict[str, Any] = Field(default_factory=dict, description="Merged into rolling state")
    private_state: dict[str, Any] = Field(default_factory=dict, description="Merged into private_state")
    merge_state: bool = True
    add_aliases: list[str | AliasRecord] = Field(default_factory=list)
    remove_aliases: list[str] = Field(default_factory=list)
    remove: bool = False
    caused_by_episode_id: str | None = None
    reason: str | None = None


class EdgeDelta(BaseModel):
    """Mutation to a directed typed edge at a discrete step."""
    source_id: str
    target_id: str
    relation_type: str = Field(
        default="stance",
        description="Predicate/category of the edge to mutate",
    )
    state: dict[str, Any] = Field(default_factory=dict)
    merge: bool = Field(default=True, description="Resolved-on-write: merges with prior active state for this predicate")
    remove: bool = Field(default=False, description="Writes a tombstone closing this predicate edge at this step")
    caused_by_episode_id: str | None = None
    reason: str | None = None


class StepDelta(BaseModel):
    """Structured JSON diff applied at a discrete step."""
    entities: list[EntityDelta] = Field(default_factory=list)
    edges: list[EdgeDelta] = Field(default_factory=list)
    episodes: list[EpisodeRecord] = Field(default_factory=list)
    epistemic_updates: list[EpistemicUpdate] = Field(default_factory=list)
    is_flashback: bool = False
    story_time: int | float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None


# --- Tier 5 Voice Bank & Anti-Drift Gates ---

class DialogueCandidate(BaseModel):
    """Candidate dialogue span extracted deterministically."""
    candidate_id: str
    text: str
    source_text: str = ""
    word_count: int
    distinctiveness_score: float
    lexical_diversity: float
    speaker_id: str | None = None
    addressee_id: str | None = None
    speaker_surface: str | None = None

    def to_voice_exemplar(
        self,
        *,
        step: int,
        speaker_id: str | None = None,
        addressee_id: str | None = None,
        metadata: dict[str, str] | None = None,
        quality_score: float = 10.0,
        timeline_id: str = "main",
    ) -> VoiceExemplar:
        """Converts this candidate into a VoiceExemplar ready for index_voice_exemplars()."""
        resolved_speaker = speaker_id or self.speaker_id
        if not resolved_speaker:
            raise ValueError(
                "Cannot convert DialogueCandidate to VoiceExemplar without speaker_id."
            )
        resolved_addressee = addressee_id if addressee_id is not None else self.addressee_id
        return VoiceExemplar(
            timeline_id=timeline_id,
            step=step,
            speaker_id=resolved_speaker,
            addressee_id=resolved_addressee,
            text=self.text,
            source_text=self.source_text,
            metadata=dict(metadata) if metadata else {},
            quality_score=quality_score,
            distinctiveness_score=self.distinctiveness_score,
        )


class VoiceExemplar(BaseModel):
    """Empirical dialogue exemplar stored in the Tier 5 Voice Bank."""
    exemplar_id: str = ""
    timeline_id: str = "main"
    step: int
    speaker_id: str
    addressee_id: str | None = None
    text: str
    source_text: str = ""
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="e.g. {'register': 'ti', 'tone': 'angry'}",
    )
    quality_score: float = Field(default=10.0, ge=0.0, le=10.0)
    distinctiveness_score: float = 0.0
    match_score: float = 0.0


class ContinuityWarning(UserWarning):
    """Warning emitted when a continuity guard detects a near-duplicate or ambiguous entity."""


class FuzzyEntityMatch(BaseModel):
    """Structured record of a near-duplicate entity guard hit during normalization or registration."""

    raw_entity_id: str
    raw_name: str | None = None
    matched_entity_id: str
    matched_name: str
    matched_on: str
    edit_distance: int
    action: Literal["canonicalized", "warned", "ambiguous"]
    alias_recorded: str | None = None
    ambiguous_candidates: list[str] = Field(default_factory=list)


class ResolvedMention(BaseModel):
    """Entity mention matched in text."""
    surface_text: str
    entity_id: str
    matched_via: Literal["canonical", "alias", "fuzzy"]
    confidence: float = 1.0
    matched_source: Literal["canonical", "alias"] | None = None
    matched_phrase: str | None = None
    alias_kind: Literal["permanent", "epithet", "disguise", "title", "inflection"] | None = None
    lang: str | None = None


class StepContextSummary(BaseModel):
    """Compact, JSON-friendly provenance summary of a StepContext."""
    timeline_id: str
    step: int
    story_time: int | float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None
    resolved_mentions: list[ResolvedMention] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    related_entity_ids: list[str] = Field(default_factory=list)
    active_edge_keys: list[str] = Field(default_factory=list)
    background_edge_keys: list[str] = Field(default_factory=list)
    episode_ids: list[str] = Field(default_factory=list)
    voice_exemplar_ids: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)


class VoiceHarvestTrace(BaseModel):
    """Per-transaction summary of Tier 5 dialogue harvesting and gating."""
    candidates_extracted: int = 0
    gate1_rejected: int = 0
    gate2_rejected: int = 0
    staged_count: int = 0
    staged_exemplar_ids: list[str] = Field(default_factory=list)


class StageUsageSummary(BaseModel):
    """Token, cache, latency, and estimated USD cost metrics for a single internal stage."""
    stage: str
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_prompt_tokens: int = 0
    reasoning_tokens: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    retry_count: int = 0
    validation_errors: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class TransactionUsageSummary(BaseModel):
    """Per-stage and rolled-up LLM usage captured during a StepTransaction.

    Rolled-up ``estimated_cost_usd`` sums each stage's model-specific cost rather than
    re-pricing combined tokens under a single model.
    """
    stages: dict[str, StageUsageSummary] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_prompt_tokens: int = 0
    reasoning_tokens: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    retry_count: int = 0
    validation_errors: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class GapRecapRef(BaseModel):
    """Cross-reference to an episode inside an absence gap that was later reported via testimony/perception."""

    episode_id: str
    episode_step: int
    reported_at_step: int
    source: EpistemicSource
    completeness: RecapCompleteness | None = None


class EpisodeGap(BaseModel):
    """Non-leaking marker for a contiguous range of steps with episodes unobserved by the active POV."""

    start_step: int
    end_step: int
    count: int
    reported_episodes: list[GapRecapRef] = Field(default_factory=list)


class EpisodeEpistemicMeta(BaseModel):
    """POV-relative epistemic provenance for a retrieved episode in StepContext."""

    source: EpistemicSource = "perception"
    formed_at_step: int = 0
    is_direct_witness: bool = True
    is_relayed_summary: bool = False
    is_deceived: bool = False
    is_common_knowledge: bool = False
    informed_by: str | None = None
    recap_completeness: RecapCompleteness | None = None


class StepContext(BaseModel):
    """Unified Tier 1-6 state retrieved for a specific step."""
    timeline_id: str
    step: int
    story_time: int | float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None
    resolved_mentions: list[ResolvedMention] = Field(default_factory=list)
    entities: list[EntityRecord] = Field(default_factory=list)
    active_edges: list[DirectedEdgeRecord] = Field(default_factory=list)
    related_entities: list[EntityRecord] = Field(default_factory=list)
    background_edges: list[DirectedEdgeRecord] = Field(default_factory=list)
    voice_exemplars: list[VoiceExemplar] = Field(default_factory=list)
    episodes: list[EpisodeRecord] = Field(default_factory=list)
    episode_gaps: list[EpisodeGap] = Field(default_factory=list)
    pov_chain: list[str] = Field(default_factory=list)
    pov_entity_ids: list[str] = Field(default_factory=list)
    pov_mode: Literal["any", "all"] = "any"
    common_knowledge_episode_ids: list[str] = Field(default_factory=list)
    episode_provenance: dict[str, EpisodeEpistemicMeta] = Field(
        default_factory=dict,
        description="Optional episode_id -> POV-relative epistemic provenance (direct witnessing vs. secondhand testimony)",
    )
    episode_awareness: dict[str, TargetAwarenessReport] = Field(
        default_factory=dict,
        description="Optional episode_id -> resolved omniscient awareness report (populated only when no POV filter is active)",
    )
    epistemic_beliefs: list[ResolvedBelief] = Field(
        default_factory=list,
        description="Omniscient divergent 1st-order beliefs (false/stale/deceived) and active higher-order (2nd+ order) beliefs (populated only when no POV filter is active)",
    )
    entity_names: dict[str, str] = Field(
        default_factory=dict,
        description="Optional entity_id -> canonical_name lookup for entities referenced in edges, episodes, or voice exemplars",
    )

    def to_summary(self) -> StepContextSummary:
        """Returns a compact ID/count/mention summary suitable for per-step debug logs."""
        entity_ids = [e.entity_id for e in self.entities]
        related_entity_ids = [e.entity_id for e in self.related_entities]
        active_edge_keys = [
            f"{e.source_id}->{e.target_id}:{e.relation_type}" for e in self.active_edges
        ]
        background_edge_keys = [
            f"{e.source_id}->{e.target_id}:{e.relation_type}" for e in self.background_edges
        ]
        episode_ids = [ep.episode_id for ep in self.episodes]
        voice_exemplar_ids = [ex.exemplar_id for ex in self.voice_exemplars]
        counts: dict[str, int] = {
            "resolved_mentions": len(self.resolved_mentions),
            "entities": len(entity_ids),
            "related_entities": len(related_entity_ids),
            "active_edges": len(active_edge_keys),
            "background_edges": len(background_edge_keys),
            "episodes": len(episode_ids),
            "voice_exemplars": len(voice_exemplar_ids),
        }
        if self.episode_gaps:
            counts["episode_gaps"] = len(self.episode_gaps)
        if self.common_knowledge_episode_ids:
            counts["common_knowledge_episodes"] = len(self.common_knowledge_episode_ids)
        if self.episode_awareness:
            counts["episode_awareness"] = len(self.episode_awareness)
        if self.epistemic_beliefs:
            counts["epistemic_beliefs"] = len(self.epistemic_beliefs)
        return StepContextSummary(
            timeline_id=self.timeline_id,
            step=self.step,
            story_time=self.story_time,
            chapter_id=self.chapter_id,
            scene_id=self.scene_id,
            resolved_mentions=[m.model_copy(deep=True) for m in self.resolved_mentions],
            entity_ids=entity_ids,
            related_entity_ids=related_entity_ids,
            active_edge_keys=active_edge_keys,
            background_edge_keys=background_edge_keys,
            episode_ids=episode_ids,
            voice_exemplar_ids=voice_exemplar_ids,
            counts=counts,
        )


class EntityMergeReport(BaseModel):
    """Structured summary of an atomic entity merge operation."""
    timeline_id: str
    step: int
    duplicate_id: str
    canonical_id: str
    dry_run: bool = False
    aliases_added: list[str] = Field(default_factory=list)
    aliases_tombstoned: list[str] = Field(default_factory=list)
    base_attributes_merged: list[str] = Field(default_factory=list)
    state_keys_merged: list[str] = Field(default_factory=list)
    edges_migrated: list[str] = Field(default_factory=list)
    edges_merged_on_collision: list[str] = Field(default_factory=list)
    edges_tombstoned: list[str] = Field(default_factory=list)
    self_loops_dropped: list[str] = Field(default_factory=list)
    location_refs_updated: list[str] = Field(default_factory=list)
    voice_exemplars_migrated: int = 0
    episodes_migrated: int = 0
    epistemics_migrated: int = 0
    warnings: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        prefix = "[DRY RUN] " if self.dry_run else ""
        lines = [
            (
                f"{prefix}Merged '{self.duplicate_id}' -> '{self.canonical_id}' "
                f"(timeline={self.timeline_id}, step={self.step})"
            ),
            f"  Aliases promoted: {len(self.aliases_added)}, tombstoned: {len(self.aliases_tombstoned)}",
            f"  Attributes merged: {len(self.base_attributes_merged)}, state keys merged: {len(self.state_keys_merged)}",
            (
                f"  Edges migrated: {len(self.edges_migrated)}, merged on collision: {len(self.edges_merged_on_collision)}, "
                f"tombstoned: {len(self.edges_tombstoned)}, self-loops dropped: {len(self.self_loops_dropped)}"
            ),
        ]
        if self.location_refs_updated:
            lines.append(f"  Location refs updated: {len(self.location_refs_updated)}")
        if self.voice_exemplars_migrated or self.episodes_migrated or self.epistemics_migrated:
            lines.append(
                f"  Voice exemplars migrated: {self.voice_exemplars_migrated}, "
                f"episodes migrated: {self.episodes_migrated}, "
                f"epistemics migrated: {self.epistemics_migrated}"
            )
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)
