from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from ..keys import alias_subject_key, parse_edge_subject_key
from ..models import (
    EpistemicSource,
    ResolvedBelief,
    TargetType,
    TruthStatus,
)
from ..store import StorageBackend
from ..store.records import WatermarkedRevisionRow


def _derive_truth_status(
    *,
    target_type: TargetType,
    believed_value: dict[str, Any] | str,
    ground_truth_value: dict[str, Any] | str | None,
    has_payload_override: bool,
    has_watermarked_rev: bool,
    source: EpistemicSource,
    is_deceptive: bool = False,
) -> TruthStatus:
    """Deterministically derives truth_status from believed_value vs. ground truth."""
    if ground_truth_value is None:
        if has_payload_override:
            if is_deceptive:
                return "deceived" if source == "testimony" else "false"
            if target_type == "episode":
                return "unknown"
            return "stale" if has_watermarked_rev else "false"
        if has_watermarked_rev:
            return "stale"
        return "unknown"

    if has_payload_override:
        if believed_value == ground_truth_value:
            return "aligned"
        if is_deceptive:
            return "deceived" if source == "testimony" else "false"
        if target_type == "episode":
            return "aligned"
        return "stale" if has_watermarked_rev else "false"

    if believed_value != ground_truth_value:
        return "stale"
    return "aligned"


def _classify_gap_kind(
    ba: ResolvedBelief | None,
    bb: ResolvedBelief | None,
    *,
    perspective: Literal["subjective", "omniscient"],
) -> Literal["missing", "stale", "deceived", "false", "divergent"]:
    if ba is None or bb is None:
        return "missing"

    if perspective == "omniscient":
        statuses = (ba.truth_status, bb.truth_status)
        if "deceived" in statuses:
            return "deceived"
        if "false" in statuses:
            return "false"
        if "stale" in statuses:
            return "stale"
        return "divergent"

    # Subjective (anti-metagaming): classify strictly from A's 1st-order belief (ba)
    # vs. A's 2nd-order belief about B (bb), never consulting omniscient ground truth.
    if bb.as_of_step is None:
        if bb.source == "testimony":
            return "deceived"
        if bb.source == "inference":
            return "false"
    if (
        bb.as_of_step is not None
        and ba.as_of_step is not None
        and bb.as_of_step < ba.as_of_step
    ):
        return "stale"
    if bb.formed_at_step < ba.formed_at_step and bb.source in ("perception", "memory"):
        return "stale"
    if bb.source == "testimony":
        return "deceived"
    if bb.source == "inference":
        return "false"
    return "divergent"


def _lookup_watermarked_revision(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int | None,
    *,
    target_type: TargetType,
    target_key: str,
    as_of_step: int | None,
    believed_payload: dict[str, Any] | None,
    step: int,
) -> tuple[
    dict[str, Any] | None,
    int | None,
    str | None,
    str | None,
    str | None,
]:
    """Resolves the watermarked graph revision for one belief, if one exists."""
    if as_of_step is not None:
        watermark: int | None = as_of_step
        ttl_step: int | None = as_of_step
    elif believed_payload is None:
        watermark = step
        ttl_step = cutoff_step if cutoff_step is not None else step
    else:
        watermark = None
        ttl_step = None

    rev_state: dict[str, Any] | None = None
    rev_step: int | None = None
    relation_type: str | None = None
    source_id: str | None = None
    target_id: str | None = None

    if watermark is not None:
        if target_type == "entity":
            entity = store.graph.get_entity(
                timeline_id, target_key, cutoff_step=watermark
            )
            if (
                entity is not None
                and ttl_step is not None
                and entity.valid_until_step is not None
                and ttl_step >= entity.valid_until_step
            ):
                entity = None
            if entity is not None:
                rev_state = dict(entity.state)
                rev_step = entity.valid_from_step
                source_id = entity.entity_id
        elif target_type == "edge":
            parsed = parse_edge_subject_key(target_key)
            if parsed is not None:
                edge = store.graph.get_edge(
                    timeline_id,
                    parsed.source_id,
                    parsed.target_id,
                    relation_type=parsed.relation_type,
                    cutoff_step=watermark,
                )
                if (
                    edge is not None
                    and ttl_step is not None
                    and edge.valid_until_step is not None
                    and ttl_step >= edge.valid_until_step
                ):
                    edge = None
                if edge is not None:
                    rev_state = dict(edge.state)
                    rev_step = edge.valid_from_step
                    relation_type = edge.relation_type
                    source_id = edge.source_id
                    target_id = edge.target_id
        elif target_type == "alias":
            for alias in store.graph.get_all_aliases(timeline_id, watermark):
                if alias_subject_key(alias.entity_id, alias.alias) != target_key:
                    continue
                rev_state = {
                    "alias": alias.alias,
                    "entity_id": alias.entity_id,
                    "kind": alias.kind,
                }
                if alias.persona_name is not None:
                    rev_state["persona_name"] = alias.persona_name
                rev_step = alias.valid_from_step
                source_id = alias.entity_id
                break

    return rev_state, rev_step, relation_type, source_id, target_id


def _fallback_scope_allows(
    scope: str,
    observer_chain: Sequence[str],
    *,
    scope_mode: str,
    clean_chain: Sequence[str],
) -> bool:
    if scope_mode == "public":
        return scope == "public"
    if scope_mode == "reader":
        return scope == "public" or (
            scope == "chain" and list(observer_chain) == list(clean_chain)
        )
    return True


def _resolve_watermarked_graph_fallback(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int | None,
    observer_chain: Sequence[str],
    *,
    target_types: Sequence[TargetType] = ("entity", "edge", "alias"),
    scope_mode: str = "chains",
    clean_chain: Sequence[str] | None = None,
) -> list[WatermarkedRevisionRow]:
    """Pure-API fallback for backends without :class:`WatermarkedGraphRepo`.

    Uses only ``get_active_beliefs`` plus per-watermark ``GraphRepo`` lookups, so a
    non-SQL backend never has to implement a cross-table join optimization.
    """
    effective_clean_chain = tuple(observer_chain if clean_chain is None else clean_chain)
    beliefs = store.epistemics.get_active_beliefs(
        timeline_id,
        cutoff_step,
        observer_chain,
        target_types=target_types,
        include_inactive=True,
    )
    beliefs = [
        belief
        for belief in beliefs
        if belief.status == "active"
        and _fallback_scope_allows(
            str(belief.scope),
            belief.observer_chain,
            scope_mode=scope_mode,
            clean_chain=effective_clean_chain,
        )
    ]
    rows: list[WatermarkedRevisionRow] = []
    for belief in beliefs:
        (
            rev_state,
            rev_step,
            relation_type,
            source_id,
            target_id,
        ) = _lookup_watermarked_revision(
            store,
            timeline_id,
            cutoff_step,
            target_type=belief.target_type,
            target_key=belief.target_key,
            as_of_step=belief.as_of_step,
            believed_payload=belief.believed_payload,
            step=belief.step,
        )
        rows.append(
            WatermarkedRevisionRow(
                id=belief.id,
                timeline_id=belief.timeline_id,
                formed_at_step=belief.step,
                scope=belief.scope,
                observer_chain=list(belief.observer_chain),
                belief_order=belief.belief_order,
                target_type=belief.target_type,
                target_key=belief.target_key,
                status=belief.status,
                source=belief.source,
                representation=belief.representation,
                as_of_step=belief.as_of_step,
                believed_payload=belief.believed_payload,
                is_deceptive=belief.is_deceptive,
                metadata=dict(belief.metadata),
                rev_step=rev_step,
                relation_type=relation_type,
                source_id=source_id,
                target_id=target_id,
                is_tombstone=False,
                rev_state=rev_state,
            )
        )
    return rows
