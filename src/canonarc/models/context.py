from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from ..keys import edge_subject_key
from .episodes import EpisodeEpistemicMeta, EpisodeGap, EpisodeRecord
from .epistemics import ResolvedBelief, TargetAwarenessReport
from .graph import DirectedEdgeRecord, EntityRecord, ProjectedEntity
from .voice import VoiceExemplar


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
    # POV disguise projection metadata (never a storage-level ground-truth id)
    is_masked: bool = False
    masked_real_entity_id: str | None = None


class POVView(BaseModel):
    """POV-projected context metadata (mutually exclusive with :class:`OmniscientView`)."""

    mode: Literal["pov"] = "pov"
    pov_chain: list[str] = Field(default_factory=list)
    pov_entity_ids: list[str] = Field(default_factory=list)
    pov_mode: Literal["any", "all"] = "any"
    episode_gaps: list[EpisodeGap] = Field(default_factory=list)
    common_knowledge_episode_ids: list[str] = Field(default_factory=list)
    episode_provenance: dict[str, EpisodeEpistemicMeta] = Field(default_factory=dict)


class OmniscientView(BaseModel):
    """Omniscient/ground-truth context metadata (mutually exclusive with :class:`POVView`)."""

    mode: Literal["omniscient"] = "omniscient"
    episode_awareness: dict[str, TargetAwarenessReport] = Field(default_factory=dict)
    epistemic_beliefs: list[ResolvedBelief] = Field(default_factory=list)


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


class StepContext(BaseModel):
    """Unified Tier 1-6 state retrieved for a specific step.

    Orientation-specific metadata lives behind the discriminated ``view`` union:
    POV-projected contexts carry :class:`POVView`, while unfiltered contexts carry
    :class:`OmniscientView`.
    """

    timeline_id: str
    step: int
    story_time: int | float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None
    resolved_mentions: list[ResolvedMention] = Field(default_factory=list)
    entities: list[ProjectedEntity] = Field(default_factory=list)
    active_edges: list[DirectedEdgeRecord] = Field(default_factory=list)
    related_entities: list[ProjectedEntity] = Field(default_factory=list)
    background_edges: list[DirectedEdgeRecord] = Field(default_factory=list)
    voice_exemplars: list[VoiceExemplar] = Field(default_factory=list)
    episodes: list[EpisodeRecord] = Field(default_factory=list)
    view: POVView | OmniscientView = Field(default_factory=OmniscientView, discriminator="mode")
    entity_names: dict[str, str] = Field(
        default_factory=dict,
        description="Optional entity_id -> canonical_name lookup for entities referenced in edges, episodes, or voice exemplars",
    )
    tentative_turn_plan: str | None = Field(
        default=None,
        description="Optional pre-computed zero-LLM tentative plan rendered before speech",
    )
    board_invariants: list[str] = Field(
        default_factory=list,
        description="Optional explicit board invariants (slots, remaining quests, pass-rule reminders)",
    )

    @property
    def is_pov(self) -> bool:
        """True when this context was projected through a POV filter."""
        return isinstance(self.view, POVView)

    @field_validator("board_invariants", mode="before")
    @classmethod
    def _coerce_board_invariants(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, Mapping):
            return [f"{key}: {val}" for key, val in value.items()]
        if isinstance(value, str):
            return [value]
        if isinstance(value, (list, tuple, set, frozenset)):
            return [str(item) for item in value]
        return [str(value)]

    @field_validator("entities", "related_entities", mode="before")
    @classmethod
    def _coerce_projected_entities(cls, value: Any) -> Any:
        """Coerces raw :class:`EntityRecord` inputs into :class:`ProjectedEntity`."""
        if not isinstance(value, (list, tuple)):
            return value
        coerced: list[Any] = []
        for item in value:
            if isinstance(item, ProjectedEntity):
                coerced.append(item)
            elif isinstance(item, EntityRecord):
                coerced.append(ProjectedEntity.from_record(item))
            else:
                coerced.append(item)
        return coerced

    def to_summary(self) -> StepContextSummary:
        """Returns a compact ID/count/mention summary suitable for per-step debug logs."""
        entity_ids = [e.entity_id for e in self.entities]
        related_entity_ids = [e.entity_id for e in self.related_entities]
        active_edge_keys = [
            edge_subject_key(e.source_id, e.target_id, e.relation_type)
            for e in self.active_edges
        ]
        background_edge_keys = [
            edge_subject_key(e.source_id, e.target_id, e.relation_type)
            for e in self.background_edges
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
        if isinstance(self.view, POVView):
            if self.view.episode_gaps:
                counts["episode_gaps"] = len(self.view.episode_gaps)
            if self.view.common_knowledge_episode_ids:
                counts["common_knowledge_episodes"] = len(self.view.common_knowledge_episode_ids)
        else:
            if self.view.episode_awareness:
                counts["episode_awareness"] = len(self.view.episode_awareness)
            if self.view.epistemic_beliefs:
                counts["epistemic_beliefs"] = len(self.view.epistemic_beliefs)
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
