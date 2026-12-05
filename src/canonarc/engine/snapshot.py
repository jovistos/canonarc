from __future__ import annotations

from dataclasses import dataclass, field

from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeRecord,
)
from ..policy import WorldPolicy
from .runtime import EngineContext, TextProcessor


@dataclass(frozen=True, slots=True)
class TimelineSnapshot:
    """Immutable, read-only view of a timeline's active state at a single step.

    Layer 3 toolkits (audit, bible, conversational analysis) consume this snapshot
    instead of reaching into ``timeline.world.store``.
    """

    timeline_id: str
    step: int
    entities: tuple[EntityRecord, ...] = field(default_factory=tuple)
    aliases: tuple[AliasRecord, ...] = field(default_factory=tuple)
    edges: tuple[DirectedEdgeRecord, ...] = field(default_factory=tuple)
    episodes: tuple[EpisodeRecord, ...] = field(default_factory=tuple)
    policy: WorldPolicy | None = None
    text_processor: TextProcessor | None = None

    @classmethod
    def build(
        cls,
        runtime: EngineContext,
        timeline_id: str,
        at_step: int | None,
        *,
        include_edges: bool = True,
        include_episodes: bool = False,
    ) -> TimelineSnapshot:
        if at_step is None:
            info = runtime.store.timelines.get(timeline_id)
            step = info.head_step if info is not None else 0
        else:
            step = at_step
        entities, aliases, edges = runtime.store.graph.get_active_state(
            timeline_id,
            step,
            include_edges=include_edges,
        )
        episodes: list[EpisodeRecord] = []
        if include_episodes:
            episodes = [
                ep
                for ep, _ in runtime.store.episodes.get_lineage_candidates(timeline_id, step)
            ]
        return cls(
            timeline_id=timeline_id,
            step=step,
            entities=tuple(entities),
            aliases=tuple(aliases),
            edges=tuple(edges),
            episodes=tuple(episodes),
            policy=runtime.policy,
            text_processor=runtime.text,
        )


__all__ = ["TimelineSnapshot"]
