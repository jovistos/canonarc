from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .commitments import CommitmentRecord
from .episodes import EpisodeInput
from .epistemics import EpistemicUpdate
from .graph import AliasInput


class EntityDelta(BaseModel):
    """Mutation to an entity at a discrete step."""

    entity_id: str
    canonical_name: str | None = None
    kind: str | None = None
    base_attributes: dict[str, Any] = Field(default_factory=dict, description="Merged into base_attributes")
    state: dict[str, Any] = Field(default_factory=dict, description="Merged into rolling state")
    private_state: dict[str, Any] = Field(default_factory=dict, description="Merged into private_state")
    merge_state: bool = True
    add_aliases: list[str | AliasInput] = Field(default_factory=list)
    remove_aliases: list[str] = Field(default_factory=list)
    remove: bool = False
    caused_by_episode_id: str | None = None
    reason: str | None = None
    valid_until_step: int | None = None
    invalidated_by_predicates: tuple[str, ...] = ()
    salience_half_life: float | None = None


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
    valid_until_step: int | None = None
    invalidated_by_predicates: tuple[str, ...] = ()
    salience_half_life: float | None = None


class EntityPatch(EntityDelta):
    """Internal engine entity patch (adds replace / tombstone semantics)."""

    replace_base_attributes: bool = Field(
        default=False,
        description="Engine-managed: replace rather than merge base_attributes",
    )
    replace_state: bool = Field(
        default=False,
        description="Engine-managed: replace rather than merge state/private_state",
    )
    tombstone_payload: dict[str, Any] | None = Field(
        default=None,
        description="Engine-managed metadata stored on a removal tombstone revision",
    )


class EdgePatch(EdgeDelta):
    """Internal engine edge patch (write-side EdgeDelta plus merge/remove semantics)."""


class GraphPatch(BaseModel):
    """Graph-only internal mutation payload (Tier 1-4 entities, aliases, directed edges)."""

    entities: list[EntityPatch] = Field(default_factory=list)
    edges: list[EdgePatch] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.entities and not self.edges


class StepDelta(BaseModel):
    """Structured JSON diff applied at a discrete step.

    ``episodes`` carries write-side :class:`EpisodeInput` payloads; engine-managed
    coordinates are assigned when the delta is committed.
    """

    entities: list[EntityDelta] = Field(default_factory=list)
    edges: list[EdgeDelta] = Field(default_factory=list)
    episodes: list[EpisodeInput] = Field(default_factory=list)
    epistemic_updates: list[EpistemicUpdate] = Field(default_factory=list)
    commitments: list[CommitmentRecord] = Field(default_factory=list)
    is_flashback: bool = False
    story_time: int | float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None

    def to_graph_patch(self) -> GraphPatch:
        """Projects the Tier 1-4 graph slice into internal engine patches."""
        return GraphPatch(
            entities=[EntityPatch(**entity.model_dump()) for entity in self.entities],
            edges=[EdgePatch(**edge.model_dump()) for edge in self.edges],
        )
