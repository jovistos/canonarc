from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..epistemics.pov import POVSpec
from ..policy import ConsolidationConfig, WorldPolicy

__all__ = [
    "ConsolidationConfig",
    "POVSpec",
    "RetrievalQuery",
    "StepCoordinates",
    "WorldPolicy",
]


@dataclass(frozen=True, slots=True)
class StepCoordinates:
    """Narrative-time coordinates copied onto a ``StepContext`` (never used for retrieval filtering)."""

    story_time: float | str | None = None
    chapter_id: str | None = None
    scene_id: str | None = None


@dataclass(frozen=True)
class RetrievalQuery:
    """Typed query object for Tier 1-6 context retrieval.

    Retrieval filters on text/mentions/POV/edges/location only. Narrative-time
    coordinates live on :class:`StepCoordinates` and are passed separately to
    ``Timeline.step()`` / ``Timeline.retrieve_context()``.
    """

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
    voice_constraints: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    voice_speakers: tuple[str, ...] | Literal["pov_only"] | None = None
    skip_semantic_scoring: bool = False
    lang: str | None = None
