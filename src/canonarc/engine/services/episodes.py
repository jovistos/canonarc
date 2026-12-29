"""Timeline-bound Tier 6 episode indexing, querying, and consolidation.

The consolidation primitives live in :mod:`canonarc.engine.services._consolidation`;
this module keeps the public :class:`EpisodeService` facade and re-exports every
previously available module-level name.
"""

from __future__ import annotations

from collections.abc import Sequence

from ...episodic import EpisodeConsolidator
from ...models import EpisodeInput, EpisodeRecord
from ...store import EpisodeQuery
from ..config import ConsolidationConfig
from ..mutations import index_episodes_impl
from ..runtime import EngineContext
from ._consolidation import (
    consolidate_chapter_impl,
    consolidate_episodes_auto_impl,
    consolidate_episodes_impl,
    count_consolidatable_episodes_impl,
    resolve_episode_consolidator,
)


class EpisodeService:
    """Timeline-bound Tier 6 episode indexing, querying, and consolidation."""

    def __init__(self, runtime: EngineContext, timeline_id: str) -> None:
        self._runtime = runtime
        self._timeline_id = timeline_id

    def index(self, step: int, episodes: Sequence[EpisodeInput]) -> list[EpisodeRecord]:
        return index_episodes_impl(self._runtime, self._timeline_id, step, episodes)

    def query(
        self,
        *,
        cutoff_step: int | None = None,
        query: EpisodeQuery | None = None,
    ) -> list[EpisodeRecord]:
        return self._runtime.store.episodes.query(
            self._timeline_id,
            cutoff_step=cutoff_step,
            query=query or EpisodeQuery(),
        )

    def count_consolidatable(
        self,
        step: int,
        *,
        before_step: int,
        chapter_id: str | None = None,
        config: ConsolidationConfig | None = None,
    ) -> int:
        cfg = config or self._runtime.policy.episodic.consolidation
        return count_consolidatable_episodes_impl(
            self._runtime,
            self._timeline_id,
            step,
            before_step=before_step,
            chapter_id=chapter_id,
            config=cfg,
        )

    def consolidate(
        self,
        step: int,
        *,
        before_step: int,
        summary: str,
        episode_id: str | None = None,
        chapter_id: str | None = None,
        location_id: str | None = None,
        key_participant_ids: Sequence[str] | None = None,
        config: ConsolidationConfig | None = None,
    ) -> EpisodeRecord | None:
        # Manual consolidation intentionally keeps its explicit manual-mode defaults
        # (salience=7.5, no participant cap, anchor at the current step). Pass ``config``
        # to override any of them; automatic/chapter consolidation default to
        # ``runtime.policy.episodic.consolidation``.
        cfg = config or ConsolidationConfig(
            salience=7.5, max_participants=None, anchor_step="current"
        )
        return consolidate_episodes_impl(
            self._runtime,
            self._timeline_id,
            step,
            before_step=before_step,
            summary=summary,
            episode_id=episode_id,
            chapter_id=chapter_id,
            location_id=location_id,
            key_participant_ids=key_participant_ids,
            config=cfg,
        )

    def consolidate_auto(
        self,
        step: int,
        *,
        before_step: int,
        consolidator: EpisodeConsolidator | None = None,
        chapter_id: str | None = None,
        config: ConsolidationConfig | None = None,
    ) -> list[EpisodeRecord]:
        cfg = config or self._runtime.policy.episodic.consolidation
        return consolidate_episodes_auto_impl(
            self._runtime,
            self._timeline_id,
            step,
            before_step=before_step,
            consolidator=consolidator,
            chapter_id=chapter_id,
            config=cfg,
        )

    def consolidate_chapter(
        self,
        step: int,
        chapter_id: str,
        *,
        before_step: int | None = None,
        consolidator: EpisodeConsolidator | None = None,
        config: ConsolidationConfig | None = None,
    ) -> list[EpisodeRecord]:
        cfg = config or self._runtime.policy.episodic.consolidation
        return consolidate_chapter_impl(
            self._runtime,
            self._timeline_id,
            step,
            chapter_id,
            before_step=before_step,
            consolidator=consolidator,
            config=cfg,
        )


__all__ = [
    "EpisodeService",
    "consolidate_chapter_impl",
    "consolidate_episodes_auto_impl",
    "consolidate_episodes_impl",
    "count_consolidatable_episodes_impl",
    "resolve_episode_consolidator",
]
