"""Episode belief classification, provenance, gap synthesis, and omniscient views (Layer 2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..models import (
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeEpistemicMeta,
    EpisodeGap,
    EpisodeRecord,
    EpistemicSource,
    GapRecapRef,
    OmniscientView,
    RecapCompleteness,
    ResolvedBelief,
    TargetAwarenessReport,
    extract_episode_override_summary,
)
from ..policy import EpisodicScoringPolicy
from ..store import ObserverFilter, StorageBackend
from ..store.records import BeliefRow
from ._awareness import query_awareness
from .pov import ResolvedPOV
from .views import collect_omniscient_beliefs


@dataclass(frozen=True, slots=True)
class _ClassifiedBelief:
    row: BeliefRow
    override_summary: str | None
    is_deceptive: bool
    source: EpistemicSource
    step: int


@dataclass(frozen=True)
class EpisodeClassification:
    """Single-pass result of episode belief classification."""

    provenance: EpisodeEpistemicMeta
    visible: bool
    summary: str
    embedding: bytes
    recency_anchor_step: int
    suppress_location_bonus: bool


def _extract_informed_by(belief: BeliefRow) -> str | None:
    meta = belief.metadata
    informed_by = meta.get("informed_by") or meta.get("speaker_id")
    return str(informed_by) if informed_by else None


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


def _extract_episode_provenance(
    episode: EpisodeRecord,
    deceptive_items: Sequence[_ClassifiedBelief],
    secondhand_items: Sequence[_ClassifiedBelief],
    direct_items: Sequence[_ClassifiedBelief],
    *,
    all_deceptive: bool,
    use_secondhand: bool,
    is_common_knowledge: bool,
) -> EpisodeEpistemicMeta:
    if all_deceptive:
        chosen = deceptive_items[0]
        return EpisodeEpistemicMeta(
            source=chosen.source,
            formed_at_step=chosen.step,
            is_direct_witness=False,
            is_relayed_summary=True,
            is_deceived=True,
            is_common_knowledge=is_common_knowledge,
            informed_by=_extract_informed_by(chosen.row),
            recap_completeness=_merge_recap_completeness(
                [_extract_recap_completeness(c.row.metadata) for c in deceptive_items]
            ),
        )
    if use_secondhand:
        relayed_items = [c for c in secondhand_items if c.override_summary is not None]
        chosen = relayed_items[0] if relayed_items else secondhand_items[0]
        return EpisodeEpistemicMeta(
            source=chosen.source,
            formed_at_step=max(c.step for c in secondhand_items),
            is_direct_witness=False,
            is_relayed_summary=chosen.override_summary is not None,
            is_deceived=False,
            is_common_knowledge=is_common_knowledge,
            informed_by=_extract_informed_by(chosen.row),
            recap_completeness=_merge_recap_completeness(
                [_extract_recap_completeness(c.row.metadata) for c in secondhand_items]
            ),
        )
    formed_step = min(c.step for c in direct_items) if direct_items else episode.step
    return EpisodeEpistemicMeta(
        source="perception",
        formed_at_step=formed_step,
        is_direct_witness=True,
        is_relayed_summary=False,
        is_deceived=False,
        is_common_knowledge=is_common_knowledge,
        informed_by=None,
    )


def _project_episode_for_ranking(
    episode: EpisodeRecord,
    deceptive_items: Sequence[_ClassifiedBelief],
    secondhand_items: Sequence[_ClassifiedBelief],
    *,
    embedding: bytes,
    pov_mode: Literal["any", "all"],
    policy: EpisodicScoringPolicy,
    all_deceptive: bool,
    use_secondhand: bool,
) -> tuple[bool, str, bytes, int, bool]:
    effective_summary = episode.summary
    effective_embedding = embedding
    recency_anchor_step = episode.step
    suppress_location_bonus = False
    visible = True

    if all_deceptive:
        believed_summaries = {str(c.override_summary) for c in deceptive_items}
        if pov_mode == "all" and len(believed_summaries) > 1:
            visible = False
        chosen = deceptive_items[0]
        effective_summary = str(chosen.override_summary)
        effective_embedding = chosen.row.believed_embedding
        suppress_location_bonus = True
        if chosen.source != "perception":
            recency_anchor_step = max(episode.step, chosen.step)
    elif pov_mode == "all" and deceptive_items:
        visible = False
    elif use_secondhand:
        suppress_location_bonus = True
        relayed_items = [c for c in secondhand_items if c.override_summary is not None]
        if relayed_items:
            relayed_summaries = {str(c.override_summary) for c in relayed_items}
            if pov_mode == "all" and len(relayed_summaries) > 1:
                visible = False
            chosen = relayed_items[0]
            effective_summary = str(chosen.override_summary)
            effective_embedding = chosen.row.believed_embedding
            recency_anchor_step = max(episode.step, chosen.step)
        else:
            report_step = max(c.step for c in secondhand_items)
            recency_anchor_step = max(episode.step, report_step)
            if policy.testimony_without_summary == "omit":
                visible = False
            elif policy.testimony_without_summary == "stub":
                effective_summary = (
                    f"[Secondhand report at Turn {report_step} referencing "
                    f"Turn {episode.step}; verbatim details not witnessed]"
                )
                effective_embedding = b""

    return (
        visible,
        effective_summary,
        effective_embedding,
        recency_anchor_step,
        suppress_location_bonus,
    )


def classify_episode_beliefs(
    episode: EpisodeRecord,
    beliefs: Sequence[BeliefRow] | None,
    *,
    embedding: bytes,
    pov_mode: Literal["any", "all"],
    policy: EpisodicScoringPolicy,
    is_common_knowledge: bool,
) -> EpisodeClassification | None:
    """Single source of truth for POV episode visibility, projection, and provenance."""
    if not beliefs:
        return None

    classified = [
        _ClassifiedBelief(
            row=b,
            override_summary=extract_episode_override_summary(
                b.believed_payload, b.metadata
            ),
            is_deceptive=b.is_deceptive,
            source=b.source or "perception",
            step=b.step,
        )
        for b in beliefs
    ]

    deceptive_items = [
        c for c in classified if c.override_summary is not None and c.is_deceptive
    ]
    non_deceptive = [
        c for c in classified if not (c.override_summary is not None and c.is_deceptive)
    ]
    direct_items = [
        c for c in non_deceptive if c.source == "perception" and c.override_summary is None
    ]
    secondhand_items = [
        c
        for c in non_deceptive
        if not (c.source == "perception" and c.override_summary is None)
    ]
    use_secondhand = (
        bool(secondhand_items)
        if pov_mode == "all"
        else (not direct_items and bool(secondhand_items))
    )
    all_deceptive = len(deceptive_items) == len(classified)

    provenance = _extract_episode_provenance(
        episode,
        deceptive_items,
        secondhand_items,
        direct_items,
        all_deceptive=all_deceptive,
        use_secondhand=use_secondhand,
        is_common_knowledge=is_common_knowledge,
    )
    (
        visible,
        effective_summary,
        effective_embedding,
        recency_anchor_step,
        suppress_location_bonus,
    ) = _project_episode_for_ranking(
        episode,
        deceptive_items,
        secondhand_items,
        embedding=embedding,
        pov_mode=pov_mode,
        policy=policy,
        all_deceptive=all_deceptive,
        use_secondhand=use_secondhand,
    )

    return EpisodeClassification(
        provenance=provenance,
        visible=visible,
        summary=effective_summary,
        embedding=effective_embedding,
        recency_anchor_step=recency_anchor_step,
        suppress_location_bonus=suppress_location_bonus,
    )


def is_common_knowledge(
    beliefs: Sequence[BeliefRow] | None,
    *,
    observer_chains: Sequence[Sequence[str]],
    pov_chain: Sequence[str],
    pov_mode: Literal["any", "all"],
) -> bool:
    """True when the episode is backed by active group/public common-knowledge beliefs."""
    if not beliefs or not observer_chains:
        return False

    active_ck = [
        b for b in beliefs if b.scope in ("group", "public") and b.status == "active"
    ]
    if not active_ck:
        return False

    if pov_chain or len(observer_chains) == 1 or pov_mode == "any":
        return True

    if any(b.scope == "public" for b in active_ck):
        return True

    group_ids_by_chain: dict[tuple[str, ...], set[int]] = {}
    for b in active_ck:
        if b.scope != "group":
            continue
        qchain = tuple(b.queried_chain)
        if qchain:
            group_ids_by_chain.setdefault(qchain, set()).add(b.id)

    required_chains = [tuple(c) for c in observer_chains]
    if not all(c in group_ids_by_chain for c in required_chains):
        return False
    shared_group_ids = set.intersection(*(group_ids_by_chain[c] for c in required_chains))
    return bool(shared_group_ids)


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


__all__ = [
    "EpisodeClassification",
    "build_episode_gaps",
    "build_omniscient_view",
    "classify_episode_beliefs",
    "collect_pov_known_episode_ids",
    "is_common_knowledge",
]
