"""Epistemic belief comparison and gap classification (Layer 2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from ..models import BeliefGap, EpistemicDiffReport, ResolvedBelief, TargetType
from ..store import StorageBackend
from .views import (
    ObserverArg,
    ResolvedObserverView,
    normalize_observer_request,
    resolve_observer_view,
    simple_entity_request,
)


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


def resolve_diff_view_pair(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_a: ObserverArg,
    observer_b: ObserverArg,
    *,
    perspective: Literal["subjective", "omniscient"],
    epistemic_default: Literal["closed", "open"],
    include_episodes: bool,
) -> tuple[
    ResolvedObserverView, ResolvedObserverView, Literal["subjective", "omniscient"]
]:
    """Builds the two resolved views plus the effective diff perspective."""
    request_a = normalize_observer_request(observer_a)
    request_b = normalize_observer_request(observer_b)
    include_gt = perspective == "omniscient"

    simple_a = simple_entity_request(request_a)
    simple_b = simple_entity_request(request_b)
    if perspective == "subjective" and simple_a is not None and simple_b is not None:
        view_a = resolve_observer_view(
            store,
            timeline_id,
            cutoff_step,
            simple_a,
            epistemic_default=epistemic_default,
            include_ground_truth=False,
            include_episodes=include_episodes,
        )
        view_b = resolve_observer_view(
            store,
            timeline_id,
            cutoff_step,
            (simple_a, simple_b),
            epistemic_default=epistemic_default,
            include_ground_truth=False,
            include_episodes=include_episodes,
        )
        view_a = ResolvedObserverView(
            label=request_a.label,
            beliefs=view_a.beliefs,
            simple_entity_id=simple_a,
        )
        view_b = ResolvedObserverView(
            label=request_b.label,
            beliefs=view_b.beliefs,
        )
        return view_a, view_b, "subjective"

    view_a = resolve_observer_view(
        store,
        timeline_id,
        cutoff_step,
        observer_a,
        epistemic_default=epistemic_default,
        include_ground_truth=include_gt,
        include_episodes=include_episodes,
    )
    view_b = resolve_observer_view(
        store,
        timeline_id,
        cutoff_step,
        observer_b,
        epistemic_default=epistemic_default,
        include_ground_truth=include_gt,
        include_episodes=include_episodes,
    )
    effective: Literal["subjective", "omniscient"] = (
        "omniscient"
        if perspective == "omniscient"
        or view_a.is_omniscient
        or view_b.is_omniscient
        else "subjective"
    )
    return view_a, view_b, effective


def _beliefs_by_target(
    beliefs: Sequence[ResolvedBelief],
    allowed_types: set[TargetType] | None,
) -> dict[tuple[TargetType, str], ResolvedBelief]:
    indexed: dict[tuple[TargetType, str], ResolvedBelief] = {}
    for b in beliefs:
        if allowed_types is None or b.target_type in allowed_types:
            indexed[(b.target_type, b.target_key)] = b
    return indexed


def _build_belief_gaps(
    map_a: dict[tuple[TargetType, str], ResolvedBelief],
    map_b: dict[tuple[TargetType, str], ResolvedBelief],
    *,
    perspective: Literal["subjective", "omniscient"],
    include_ground_truth: bool,
) -> list[BeliefGap]:
    gaps: list[BeliefGap] = []
    for ttype, tkey in sorted(set(map_a.keys()) | set(map_b.keys())):
        ba = map_a.get((ttype, tkey))
        bb = map_b.get((ttype, tkey))
        if ba is not None and bb is not None and ba.believed_value == bb.believed_value:
            continue
        gap_kind = _classify_gap_kind(ba, bb, perspective=perspective)
        gt_val: dict[str, Any] | str | None = None
        if include_ground_truth:
            if ba is not None and ba.ground_truth_value is not None:
                gt_val = ba.ground_truth_value
            elif bb is not None and bb.ground_truth_value is not None:
                gt_val = bb.ground_truth_value
        gaps.append(
            BeliefGap(
                target_type=ttype,
                target_key=tkey,
                gap_kind=gap_kind,
                observer_a_belief=ba,
                observer_b_belief=bb,
                ground_truth_value=gt_val,
            )
        )
    return gaps


def epistemic_diff(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_a: ObserverArg,
    observer_b: ObserverArg,
    *,
    perspective: Literal["subjective", "omniscient"] = "subjective",
    target_types: Sequence[TargetType] | None = None,
    epistemic_default: Literal["closed", "open"] = "open",
    include_episodes: bool = True,
) -> EpistemicDiffReport:
    """Compares epistemic states between two observer specifications at cutoff_step."""
    view_a, view_b, effective_perspective = resolve_diff_view_pair(
        store,
        timeline_id,
        cutoff_step,
        observer_a,
        observer_b,
        perspective=perspective,
        epistemic_default=epistemic_default,
        include_episodes=include_episodes,
    )
    include_gt = effective_perspective == "omniscient"
    allowed_types: set[TargetType] | None = (
        set(target_types) if target_types is not None else None
    )
    map_a = _beliefs_by_target(view_a.beliefs, allowed_types)
    map_b = _beliefs_by_target(view_b.beliefs, allowed_types)
    gaps = _build_belief_gaps(
        map_a,
        map_b,
        perspective=effective_perspective,
        include_ground_truth=include_gt,
    )
    return EpistemicDiffReport(
        timeline_id=timeline_id,
        step=cutoff_step,
        observer_a=view_a.label,
        observer_b=view_b.label,
        perspective=effective_perspective,
        gaps=gaps,
    )


__all__ = ["epistemic_diff", "resolve_diff_view_pair"]
