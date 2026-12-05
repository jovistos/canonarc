from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Literal

from ..keys import alias_subject_key, edge_subject_key
from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpistemicSource,
    TargetAwarenessReport,
    TargetType,
)
from ..store import StorageBackend


def query_awareness(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    target_type: TargetType,
    target_key: str,
    *,
    candidate_observers: Sequence[str] | None = None,
    agent_kinds: Collection[str] = ("character", "agent"),
    epistemic_default: Literal["closed", "open"] = "open",
    sources: Collection[EpistemicSource] | None = None,
) -> TargetAwarenessReport:
    """Inverse epistemic query: resolves who is directly/indirectly aware, deceived, forgotten, suppressed, or ignorant of a target.

    Consistent with ``resolve_pov``:
    - ``target_type="episode"`` is always closed-world (unless explicitly marked ``scope="public"``).
    - ``target_type`` in ``("entity", "edge", "alias")`` honors ``epistemic_default="open"`` for
      active ground-truth targets (excluding ``kind="disguise"`` aliases).
    - When ``sources`` is provided, ``direct_aware``, ``indirect_aware``, and ``aware_by_source``
      are filtered to those epistemic sources without misclassifying filtered-out aware observers
      as ``ignorant``.
    """
    raw = store.epistemics.get_target_observers(timeline_id, cutoff_step, target_type, target_key)
    is_public = raw.is_public
    public_source: EpistemicSource = raw.public_source or "perception"
    deceived: set[str] = set(raw.deceived_observers)
    forgotten: set[str] = set(raw.forgotten_observers)
    suppressed: set[str] = set(raw.suppressed_observers)
    has_divergent = raw.has_divergent_belief

    resolved_sources: dict[str, EpistemicSource] = {
        eid: src
        for eid, src in raw.observer_sources.items()
        if eid not in deceived
    }

    candidates, open_world_visible = _resolve_awareness_candidates(
        store,
        timeline_id,
        cutoff_step,
        target_type,
        target_key,
        candidate_observers=candidate_observers,
        agent_kinds=agent_kinds,
        epistemic_default=epistemic_default,
    )

    excluded = deceived | forgotten | suppressed
    if is_public:
        for eid in candidates - excluded:
            if eid not in resolved_sources:
                resolved_sources[eid] = public_source
    elif open_world_visible:
        for eid in candidates - excluded:
            if eid not in resolved_sources:
                resolved_sources[eid] = "perception"

    ignorant_set = candidates - set(resolved_sources) - excluded

    aware_by_source, direct_aware, indirect_aware = _group_aware_sources(
        resolved_sources, sources
    )

    return TargetAwarenessReport(
        timeline_id=timeline_id,
        step=cutoff_step,
        target_type=target_type,
        target_key=target_key,
        is_public=is_public,
        direct_aware=direct_aware,
        indirect_aware=indirect_aware,
        aware_by_source=aware_by_source,
        deceived=sorted(deceived),
        forgotten=sorted(forgotten),
        suppressed=sorted(suppressed),
        ignorant=sorted(ignorant_set),
        has_divergent_belief=has_divergent,
    )


def _resolve_awareness_candidates(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    target_type: TargetType,
    target_key: str,
    *,
    candidate_observers: Sequence[str] | None,
    agent_kinds: Collection[str],
    epistemic_default: Literal["closed", "open"],
) -> tuple[set[str], bool]:
    """Returns candidate observer ids and whether an open-world target is visible."""
    need_graph = candidate_observers is None or (
        epistemic_default == "open" and target_type != "episode"
    )
    gt_entities: list[EntityRecord] = []
    gt_aliases: list[AliasRecord] = []
    gt_edges: list[DirectedEdgeRecord] = []
    if need_graph:
        gt_entities, gt_aliases, gt_edges = store.graph.get_active_state(
            timeline_id, cutoff_step
        )

    if candidate_observers is not None:
        candidates = {
            c.strip() for c in candidate_observers if isinstance(c, str) and c.strip()
        }
    else:
        kind_set = set(agent_kinds)
        candidates = {e.entity_id for e in gt_entities if e.kind in kind_set}

    open_world_visible = False
    if epistemic_default == "open" and target_type != "episode":
        if target_type == "entity":
            open_world_visible = any(e.entity_id == target_key for e in gt_entities)
        elif target_type == "edge":
            open_world_visible = any(
                edge_subject_key(e.source_id, e.target_id, e.relation_type)
                == target_key
                for e in gt_edges
            )
        elif target_type == "alias":
            open_world_visible = any(
                alias_subject_key(a.entity_id, a.alias) == target_key
                and a.kind != "disguise"
                for a in gt_aliases
            )

    return candidates, open_world_visible


def _group_aware_sources(
    resolved_sources: Mapping[str, EpistemicSource],
    sources: Collection[EpistemicSource] | None,
) -> tuple[dict[EpistemicSource, list[str]], list[str], list[str]]:
    """Groups aware observers by source, optionally filtering to selected sources."""
    source_filter = set(sources) if sources is not None else None
    aware_by_source: dict[EpistemicSource, list[str]] = {}
    direct_aware: list[str] = []
    indirect_aware: list[str] = []

    for eid in sorted(resolved_sources):
        src = resolved_sources[eid]
        if source_filter is not None and src not in source_filter:
            continue
        aware_by_source.setdefault(src, []).append(eid)
        if src == "perception":
            direct_aware.append(eid)
        else:
            indirect_aware.append(eid)
    return aware_by_source, direct_aware, indirect_aware
