from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .types import EpistemicSource, RecapCompleteness


class EpisodeInput(BaseModel):
    """LLM-extraction / write-side episode payload.

    This model intentionally contains only fields that an extractor is allowed to
    produce. Engine-managed and retrieval-only fields live on :class:`EpisodeRecord`
    so extraction schemas never need string-level field stripping.
    """

    episode_id: str = ""
    predicate: str = Field(
        default="event",
        description="Category of episode, e.g. 'argument', 'betrayal', 'item_transfer', 'revelation'",
    )
    summary: str = Field(
        description="Concise narrative summary, e.g. 'Arthur betrayed Lancelot at the tournament'",
    )
    participants: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "N-ary role map: entity_id -> semantic role (e.g. "
            "{'char_arthur': 'actor', 'char_lancelot': 'target', 'item_excalibur': 'instrument'})"
        ),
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
    salience: float = Field(
        default=5.0,
        ge=0.0,
        le=10.0,
        description="Plot importance score in [0.0, 10.0]; high-salience events resist temporal decay",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class EpisodeRecord(EpisodeInput):
    """Stored / retrieved Tier 6 episode record.

    Adds engine-managed coordinates (``timeline_id``, ``step``, ``seq``) and
    retrieval-only annotations on top of :class:`EpisodeInput`.
    """

    model_config = ConfigDict(frozen=True)

    timeline_id: str = "main"
    step: int = 0
    seq: int = 0
    consolidated_from: list[str] = Field(
        default_factory=list,
        description="Optional list of source episode_ids compacted into this summary episode",
    )
    match_score: float = 0.0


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


@dataclass(frozen=True)
class ProjectedEpisode:
    """POV-projected (or omniscient) episode candidate ready for ranking.

    When projected through a POV, ``episode.summary``, ``episode.location_id``,
    and ``embedding`` are already redacted/substituted before any ranker sees them,
    guaranteeing zero ground-truth leakage even for custom EpisodeRanker plugins.
    """

    episode: EpisodeRecord
    embedding: bytes
    recency_anchor_step: int
    suppress_location_bonus: bool = False
    provenance: EpisodeEpistemicMeta | None = None
    is_common_knowledge: bool = False
