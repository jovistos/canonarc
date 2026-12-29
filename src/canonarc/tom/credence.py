"""Log-odds Bayesian edge credence revision (Layer 3)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..keys import edge_subject_key
from ..models import EpistemicUpdate

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


def revise_edge_credence(
    timeline: Timeline,
    *,
    observer_id: str,
    target_id: str,
    relation_type: str = "credence",
    likelihood_ratio: float = 1.0,
    default_credence: float | None = None,
    min_credence: float = 0.05,
    max_credence: float = 1.0,
    reason: str = "",
    apply: bool = False,
    at_step: int | None = None,
    step: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> float:
    """Revises an observer->target edge credence with a log-odds Bayesian update."""
    ratio = float(likelihood_ratio)
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("likelihood_ratio must be finite and > 0")
    lower = float(min_credence)
    upper = float(max_credence)
    if not (0.0 <= lower <= upper <= 1.0):
        raise ValueError("credence bounds must satisfy 0 <= min <= max <= 1")
    clean_observer = str(observer_id).strip()
    clean_target = str(target_id).strip()
    if not clean_observer or not clean_target:
        raise ValueError("observer_id and target_id must be non-empty")

    read_step = at_step if at_step is not None else step
    if read_step is None:
        try:
            read_step = int(timeline.info().head_step)
        except Exception:  # noqa: BLE001
            read_step = None

    if default_credence is None:
        current = 1.0 if relation_type == "credence" else 0.5
    else:
        current = float(default_credence)

    target_key = edge_subject_key(clean_observer, clean_target, relation_type)
    resolved = timeline.epistemics.resolve_pov([clean_observer], at_step=read_step)
    for belief in resolved:
        if (
            belief.target_type == "edge"
            and belief.target_key == target_key
            and isinstance(belief.believed_value, Mapping)
        ):
            raw_credence = belief.believed_value.get("credence")
            if raw_credence is not None:
                try:
                    current = float(raw_credence)
                except (TypeError, ValueError):
                    pass
            break

    current = min(max(current, 0.0), 1.0)
    lo = max(lower, 1e-6)
    hi = min(upper, 1.0)
    current_clamped = min(max(current, lo), hi)
    if math.isclose(ratio, 1.0, rel_tol=0.0, abs_tol=1e-12):
        new_credence = current_clamped
    else:
        if hi < 1.0:
            max_odds = hi / (1.0 - hi)
        else:
            max_odds = max(1.0, (1.0 - lo) / lo) if lo < 1.0 else 1.0
        if current_clamped >= 1.0:
            odds = max_odds
        else:
            odds = current_clamped / (1.0 - current_clamped)
        odds = min(max(odds, 0.0), max_odds)
        new_odds = odds * ratio
        new_credence = new_odds / (1.0 + new_odds)
    new_credence = min(max(new_credence, lower), upper)
    new_credence = round(float(new_credence), 6)

    if apply:
        commit_step = (
            int(read_step) if read_step is not None else int(timeline.info().head_step)
        )
        update_metadata = dict(metadata) if metadata else {}
        update_metadata.setdefault("method", "credence_revision")
        update_metadata.setdefault("likelihood_ratio", ratio)
        timeline.epistemics.record(
            commit_step,
            [
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=[clean_observer],
                    target_type="edge",
                    target_key=target_key,
                    status="active",
                    source="inference",
                    as_of_step=commit_step,
                    believed_payload={
                        "credence": new_credence,
                        "last_reason": str(reason or ""),
                    },
                    metadata=update_metadata,
                )
            ],
        )
    return float(new_credence)


__all__ = ["revise_edge_credence"]
