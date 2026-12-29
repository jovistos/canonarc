from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TimelineInfo(BaseModel):
    """Metadata for a timeline branch."""

    timeline_id: str
    parent_id: str | None = None
    fork_step: int | None = None
    head_step: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class EntityInput(BaseModel):
    """Write-side / extraction-safe entity payload.

    Contains only user- or extractor-provided fields; engine-managed storage metadata
    and POV projection annotations live on :class:`EntityRecord` / :class:`ProjectedEntity`.
    """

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
    # Causal provenance (Pitfall 2) & state trajectory (Pitfall 5)
    caused_by_episode_id: str | None = None
    reason: str | None = None


class EntityRecord(EntityInput):
    """Stored ground-truth entity record.

    Never carries POV disguise projection metadata (``is_masked`` /
    ``masked_real_entity_id`` / ``disguised_as``); those belong exclusively to
    :class:`ProjectedEntity`.
    """

    model_config = ConfigDict(frozen=True)

    valid_from_step: int = 0
    valid_to_step: int | None = None
    valid_until_step: int | None = None
    invalidated_by_predicates: tuple[str, ...] = ()
    salience_half_life: float | None = None
    first_seen_step: int | None = None
    prior_state: dict[str, Any] | None = None
    prior_step: int | None = None
    revision_count: int = 1


class ProjectedEntity(EntityRecord):
    """POV-projected entity view (a disguise mask or a pierced-disguise annotation)."""

    is_masked: bool = False
    masked_real_entity_id: str | None = None
    disguised_as: str | None = Field(
        default=None,
        description="Epistemic annotation when a disguise is active and pierced by the POV observer",
    )

    @classmethod
    def from_record(cls, record: EntityRecord) -> ProjectedEntity:
        """Projects a ground-truth :class:`EntityRecord` with no active disguise mask."""
        return cls(**record.model_dump())


class AliasInput(BaseModel):
    """Write-side / extraction-safe alias payload (no temporal storage bounds)."""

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


class AliasRecord(AliasInput):
    """Stored Tier 4 alias record with engine-managed temporal bounds."""

    model_config = ConfigDict(frozen=True)

    valid_from_step: int = 0
    valid_to_step: int | None = None


class DirectedEdgeRecord(BaseModel):
    """Tier 2, 3 & 4: Directed typed relationship (source_id -[relation_type]-> target_id)."""

    model_config = ConfigDict(frozen=True)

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
    valid_until_step: int | None = None
    invalidated_by_predicates: tuple[str, ...] = ()
    salience_half_life: float | None = None
    first_seen_step: int | None = None
    # Causal provenance (Pitfall 2) & state trajectory (Pitfall 5)
    caused_by_episode_id: str | None = None
    reason: str | None = None
    prior_state: dict[str, Any] | None = None
    prior_step: int | None = None
    revision_count: int = 1
