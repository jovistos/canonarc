"""Pure edge-diff and shadowing warnings for Bible sync."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..models import DirectedEdgeRecord, EdgeDelta
from .models import BibleSyncMode, BibleSyncReport, _edge_key, _ParsedBible

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


def _diff_edges(
    parsed: _ParsedBible,
    active_edges: dict[str, DirectedEdgeRecord],
    *,
    mode: BibleSyncMode,
    reason_tag: str,
    report: BibleSyncReport,
) -> tuple[list[EdgeDelta], list[str]]:
    edge_deltas: list[EdgeDelta] = []
    mutated_edge_keys: list[str] = []
    if not parsed.has_edges_section:
        return edge_deltas, mutated_edge_keys

    incoming_edge_keys: set[str] = set()
    for inc_edge in parsed.edges:
        ekey = _edge_key(inc_edge.source_id, inc_edge.target_id, inc_edge.relation_type)
        incoming_edge_keys.add(ekey)
        existing_edge = active_edges.get(ekey)
        if existing_edge is None:
            report.created_edges.append(ekey)
            edge_deltas.append(
                EdgeDelta(
                    source_id=inc_edge.source_id,
                    target_id=inc_edge.target_id,
                    relation_type=inc_edge.relation_type,
                    state=dict(inc_edge.state),
                    merge=False,
                    reason=reason_tag,
                )
            )
            continue

        if mode == "merge":
            merged_edge_state = dict(existing_edge.state)
            merged_edge_state.update(inc_edge.state)
            use_merge = True
        else:
            merged_edge_state = dict(inc_edge.state)
            use_merge = False

        if merged_edge_state != existing_edge.state:
            report.updated_edges.append(ekey)
            mutated_edge_keys.append(ekey)
            edge_deltas.append(
                EdgeDelta(
                    source_id=inc_edge.source_id,
                    target_id=inc_edge.target_id,
                    relation_type=inc_edge.relation_type,
                    state=dict(inc_edge.state),
                    merge=use_merge,
                    reason=reason_tag,
                )
            )
        else:
            report.unchanged_edges.append(ekey)

    if mode == "replace":
        for ekey, existing_edge in sorted(active_edges.items()):
            if ekey not in incoming_edge_keys:
                report.removed_edges.append(ekey)
                mutated_edge_keys.append(ekey)
                edge_deltas.append(
                    EdgeDelta(
                        source_id=existing_edge.source_id,
                        target_id=existing_edge.target_id,
                        relation_type=existing_edge.relation_type,
                        remove=True,
                        reason=reason_tag,
                    )
                )

    return edge_deltas, mutated_edge_keys


def _warn_shadowed_updates(
    timeline: Timeline,
    *,
    step: int,
    head_step: int,
    mutated_entity_ids: list[str],
    mutated_edge_keys: list[str],
    report: BibleSyncReport,
) -> None:
    if step >= head_step:
        return
    for eid in mutated_entity_ids:
        hist = timeline.get_history(eid, record_type="entity")
        later_steps = [h.valid_from_step for h in hist if h.valid_from_step > step]
        if later_steps:
            report.warnings.append(
                f"Shadowed update: entity '{eid}' has later revision(s) at step(s) {later_steps} "
                f"(head={head_step}). Syncing at step={step} will be shadowed at steps >= {min(later_steps)}; "
                f"sync at step={head_step} or roll back first."
            )
    for ekey in mutated_edge_keys:
        hist = timeline.get_history(ekey, record_type="edge")
        later_steps = [h.valid_from_step for h in hist if h.valid_from_step > step]
        if later_steps:
            report.warnings.append(
                f"Shadowed update: edge '{ekey}' has later revision(s) at step(s) {later_steps} "
                f"(head={head_step}). Syncing at step={step} will be shadowed at steps >= {min(later_steps)}."
            )
