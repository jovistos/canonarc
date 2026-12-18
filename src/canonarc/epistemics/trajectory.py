from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..keys import parse_edge_subject_key
from ..models import (
    EpistemicTrajectoryReport,
    EpistemicTransitionKind,
    EpistemicTurningPoint,
    TargetType,
)
from ..store import StorageBackend
from ..store.protocols import MutationStepIndex
from .resolver import (
    ObserverArg,
    _resolve_diff_view_pair,
    epistemic_diff,
)


@dataclass(frozen=True)
class _ObservedState:
    present: bool
    truth: str
    status: str
    value_key: str
    summary: str | None
    source: str | None


def _format_summary(value: dict[str, Any] | str) -> str:
    if isinstance(value, str):
        return value
    try:
        rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        rendered = str(value)
    return rendered[:200]


def _value_key(value: dict[str, Any] | str) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _state_map(
    beliefs: Sequence[Any],
    allowed_types: set[TargetType] | None,
) -> dict[tuple[TargetType, str], _ObservedState]:
    states: dict[tuple[TargetType, str], _ObservedState] = {}
    for belief in beliefs:
        if allowed_types is not None and belief.target_type not in allowed_types:
            continue
        states[(belief.target_type, belief.target_key)] = _ObservedState(
            present=True,
            truth=str(belief.truth_status),
            status=str(belief.status),
            value_key=_value_key(belief.believed_value),
            summary=_format_summary(belief.believed_value),
            source=belief.source,
        )
    return states


_MISSING = _ObservedState(
    present=False,
    truth="missing",
    status="missing",
    value_key="",
    summary=None,
    source=None,
)


def _equivalent(a: _ObservedState, b: _ObservedState) -> bool:
    if not a.present and not b.present:
        return True
    if a.present != b.present:
        return False
    return a.value_key == b.value_key


def _deceptive(state: _ObservedState) -> bool:
    return state.truth in ("deceived", "false")


def _became_stale(
    prev_a: _ObservedState,
    prev_b: _ObservedState,
    cur_a: _ObservedState,
    cur_b: _ObservedState,
) -> bool:
    for prev, cur in ((prev_a, cur_a), (prev_b, cur_b)):
        if cur.present and cur.truth == "stale" and prev.truth != "stale":
            return True
    return False


def _collect_steps(
    store: StorageBackend,
    timeline_id: str,
    start_step: int,
    end_step: int,
) -> list[int]:
    if end_step < start_step:
        raise ValueError("end_step must be greater than or equal to start_step.")
    if isinstance(store, MutationStepIndex):
        steps = store.list_mutation_steps(
            timeline_id, start_step=start_step, end_step=end_step
        )
    else:
        steps = list(range(start_step, end_step + 1))
    merged = {int(start_step), int(end_step), *(int(step) for step in steps)}
    return sorted(step for step in merged if start_step <= step <= end_step)


def _caused_by_episode_id(
    store: StorageBackend,
    timeline_id: str,
    step: int,
    target_type: TargetType,
    target_key: str,
) -> str | None:
    if target_type == "episode":
        return target_key
    if target_type == "entity":
        record = store.graph.get_entity(timeline_id, target_key, cutoff_step=step)
        return record.caused_by_episode_id if record is not None else None
    if target_type == "edge":
        parsed = parse_edge_subject_key(target_key)
        if parsed is None:
            return None
        edge = store.graph.get_edge(
            timeline_id,
            parsed.source_id,
            parsed.target_id,
            relation_type=parsed.relation_type,
            cutoff_step=step,
        )
        return edge.caused_by_episode_id if edge is not None else None
    return None


def _detect_transitions(
    *,
    step: int,
    prev_states: tuple[dict[tuple[TargetType, str], _ObservedState], dict[tuple[TargetType, str], _ObservedState]],
    cur_states: tuple[dict[tuple[TargetType, str], _ObservedState], dict[tuple[TargetType, str], _ObservedState]],
    store: StorageBackend,
    timeline_id: str,
) -> list[EpistemicTurningPoint]:
    prev_a_map, prev_b_map = prev_states
    cur_a_map, cur_b_map = cur_states
    targets = sorted(
        set(prev_a_map) | set(prev_b_map) | set(cur_a_map) | set(cur_b_map)
    )
    points: list[EpistemicTurningPoint] = []
    for target in targets:
        prev_a = prev_a_map.get(target, _MISSING)
        prev_b = prev_b_map.get(target, _MISSING)
        cur_a = cur_a_map.get(target, _MISSING)
        cur_b = cur_b_map.get(target, _MISSING)
        if prev_a == cur_a and prev_b == cur_b:
            continue

        prev_diff = not _equivalent(prev_a, prev_b)
        cur_diff = not _equivalent(cur_a, cur_b)
        prev_dec = _deceptive(prev_a) or _deceptive(prev_b)
        cur_dec = _deceptive(cur_a) or _deceptive(cur_b)

        kind: EpistemicTransitionKind | None
        if cur_dec and not prev_dec:
            kind = "deception_started"
        elif prev_dec and not cur_dec:
            kind = "deception_pierced"
        elif not prev_diff and cur_diff:
            kind = "gap_opened"
        elif prev_diff and not cur_diff:
            kind = "gap_closed"
        elif _became_stale(prev_a, prev_b, cur_a, cur_b) or (
            cur_a.truth == "stale" or cur_b.truth == "stale"
        ) and (cur_a.truth != prev_a.truth or cur_b.truth != prev_b.truth):
            kind = "stale_diverged"
        else:
            kind = None
        if kind is None:
            continue
        target_type, target_key = target
        points.append(
            EpistemicTurningPoint(
                step=step,
                kind=kind,
                target_type=target_type,
                target_key=target_key,
                status_a=cur_a.truth,
                status_b=cur_b.truth,
                summary_a=cur_a.summary,
                summary_b=cur_b.summary,
                caused_by_episode_id=_caused_by_episode_id(
                    store, timeline_id, step, target_type, target_key
                ),
            )
        )
    return points


def trace_gap_trajectory(
    store: StorageBackend,
    timeline_id: str,
    *,
    start_step: int,
    end_step: int,
    observer_a: ObserverArg,
    observer_b: ObserverArg,
    perspective: Literal["subjective", "omniscient"] = "subjective",
    target_types: Sequence[TargetType] | None = None,
    epistemic_default: Literal["closed", "open"] = "open",
    include_episodes: bool = True,
) -> EpistemicTrajectoryReport:
    """Diffs two observers across every relevant mutation step in a range."""
    allowed_types = set(target_types) if target_types is not None else None
    steps = _collect_steps(store, timeline_id, start_step, end_step)

    turning_points: list[EpistemicTurningPoint] = []
    previous: tuple[
        dict[tuple[TargetType, str], _ObservedState],
        dict[tuple[TargetType, str], _ObservedState],
    ] | None = None
    for step in steps:
        view_a, view_b, _ = _resolve_diff_view_pair(
            store,
            timeline_id,
            step,
            observer_a,
            observer_b,
            perspective=perspective,
            epistemic_default=epistemic_default,
            include_episodes=include_episodes,
        )
        current = (
            _state_map(view_a.beliefs, allowed_types),
            _state_map(view_b.beliefs, allowed_types),
        )
        if previous is not None:
            turning_points.extend(
                _detect_transitions(
                    step=step,
                    prev_states=previous,
                    cur_states=current,
                    store=store,
                    timeline_id=timeline_id,
                )
            )
        previous = current

    final_diff = epistemic_diff(
        store,
        timeline_id,
        end_step,
        observer_a,
        observer_b,
        perspective=perspective,
        target_types=target_types,
        epistemic_default=epistemic_default,
        include_episodes=include_episodes,
    )
    return EpistemicTrajectoryReport(
        timeline_id=timeline_id,
        observer_a_label=final_diff.observer_a,
        observer_b_label=final_diff.observer_b,
        start_step=start_step,
        end_step=end_step,
        turning_points=tuple(turning_points),
        final_diff=final_diff,
    )


__all__ = ["trace_gap_trajectory"]
