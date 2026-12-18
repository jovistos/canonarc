from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..models import (
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeEpistemicMeta,
    EpisodeGap,
    EpisodeRecord,
    GapRecapRef,
    OmniscientView,
    RecapCompleteness,
    ResolvedBelief,
    TargetAwarenessReport,
)
from ..store import ObserverFilter, StorageBackend
from .pov import ResolvedPOV
from .resolver import collect_omniscient_beliefs, query_awareness


@dataclass(frozen=True)
class _EpisodeClassification:
    """Internal single-pass result of episode belief classification."""

    provenance: EpisodeEpistemicMeta
    visible: bool
    summary: str
    embedding: bytes
    recency_anchor_step: int
    suppress_location_bonus: bool


def _extract_recap_completeness(metadata: Any) -> RecapCompleteness | None:
    if isinstance(metadata, Mapping):
        raw = metadata.get("recap_completeness")
        if isinstance(raw, str):
            norm = raw.strip().lower()
            if norm == "full":
                return "full"
            if norm == "partial":
                return "partial"
    return None


def _merge_recap_completeness(
    values: Sequence[RecapCompleteness | None],
) -> RecapCompleteness | None:
    if "full" in values:
        return "full"
    if "partial" in values:
        return "partial"
    return None


def build_omniscient_view(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    pov: ResolvedPOV,
    *,
    active_entities: Sequence[EntityRecord],
    episodes: Sequence[EpisodeRecord],
) -> OmniscientView:
    """Builds omniscient awareness/belief metadata for unfiltered contexts."""
    episode_awareness: dict[str, TargetAwarenessReport] = {}
    epistemic_beliefs: list[ResolvedBelief] = []
    if not pov.is_pov:
        if episodes:
            candidate_observers = [
                e.entity_id for e in active_entities if e.kind in ("character", "agent")
            ]
            for ep in episodes:
                episode_awareness[ep.episode_id] = query_awareness(
                    store,
                    timeline_id,
                    cutoff_step,
                    "episode",
                    ep.episode_id,
                    candidate_observers=candidate_observers,
                    epistemic_default=pov.epistemic_default,
                )
        epistemic_beliefs = collect_omniscient_beliefs(
            store,
            timeline_id,
            cutoff_step,
        )
    return OmniscientView(
        episode_awareness=episode_awareness,
        epistemic_beliefs=epistemic_beliefs,
    )


def collect_pov_known_episode_ids(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    pov: ResolvedPOV,
    *,
    scene_entities: Sequence[EntityRecord],
    scene_edges: Sequence[DirectedEdgeRecord],
    neighbor_entities: Sequence[EntityRecord],
    background_edges: Sequence[DirectedEdgeRecord],
) -> set[str]:
    """Returns provenance episode ids known to the POV chain(s)."""
    provenance_ep_ids = {
        eid
        for eid in (
            *(e.caused_by_episode_id for e in scene_entities),
            *(e.caused_by_episode_id for e in neighbor_entities),
            *(e.caused_by_episode_id for e in scene_edges),
            *(e.caused_by_episode_id for e in background_edges),
        )
        if eid
    }
    if not provenance_ep_ids:
        return set()
    beliefs_by_episode = store.epistemics.get_known_episode_beliefs(
        timeline_id,
        cutoff_step,
        ObserverFilter(
            observer_chains=pov.resolution_chains,
            mode=pov.pov_mode,
        ),
        episode_ids=sorted(provenance_ep_ids),
    )
    known: set[str] = set()
    for ep_id, beliefs in beliefs_by_episode.items():
        non_deceived = [b for b in beliefs if not b.is_deceptive]
        if pov.pov_mode == "all":
            if len(non_deceived) == len(pov.resolution_chains):
                known.add(ep_id)
        elif non_deceived:
            known.add(ep_id)
    return known


def build_episode_gaps(
    all_episodes: Sequence[EpisodeRecord],
    all_steps: Sequence[int],
    provenance_by_episode: Mapping[str, EpisodeEpistemicMeta],
) -> list[EpisodeGap]:
    """Builds non-leaking step-range gaps from per-episode provenance."""
    accessible_steps = {
        ep.step
        for ep in all_episodes
        if (prov := provenance_by_episode.get(ep.episode_id)) is not None
        and prov.is_direct_witness
    }

    def _build_gap(start: int, end: int, count: int) -> EpisodeGap:
        reported: list[GapRecapRef] = []
        if provenance_by_episode:
            for ep in all_episodes:
                if not (start <= ep.step <= end):
                    continue
                prov = provenance_by_episode.get(ep.episode_id)
                if prov is None or prov.is_direct_witness:
                    continue
                reported.append(
                    GapRecapRef(
                        episode_id=ep.episode_id,
                        episode_step=ep.step,
                        reported_at_step=prov.formed_at_step,
                        source=prov.source,
                        completeness=prov.recap_completeness,
                    )
                )
            reported.sort(
                key=lambda r: (r.reported_at_step, r.episode_step, r.episode_id)
            )
        return EpisodeGap(
            start_step=start,
            end_step=end,
            count=count,
            reported_episodes=reported,
        )

    gaps: list[EpisodeGap] = []
    gap_start: int | None = None
    gap_end: int | None = None
    gap_count = 0
    for s in all_steps:
        if s not in accessible_steps:
            if gap_start is None:
                gap_start = s
            gap_end = s
            gap_count += 1
        else:
            if gap_start is not None and gap_end is not None:
                gaps.append(_build_gap(gap_start, gap_end, gap_count))
                gap_start = None
                gap_end = None
                gap_count = 0
    if gap_start is not None and gap_end is not None:
        gaps.append(_build_gap(gap_start, gap_end, gap_count))
    return gaps
