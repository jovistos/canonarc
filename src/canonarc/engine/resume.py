from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..models import ResumePlan, StepCheckpoint, TimelineInfo
from ..store import TimelineBranchConflictError
from .runtime import EngineContext


def checkpoint_matches(
    cp: StepCheckpoint | None,
    *,
    content_hash: str | None,
    metadata_match: Mapping[str, Any] | None,
) -> bool:
    if cp is None:
        return False
    if content_hash is not None and cp.content_hash != content_hash:
        return False
    if metadata_match is not None:
        for key, expected in metadata_match.items():
            if key not in cp.metadata or cp.metadata[key] != expected:
                return False
    return True


def rollback_timeline(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    *,
    force: bool = False,
    emit_hooks: bool = True,
) -> int:
    """Rolls a timeline back to ``step`` and optionally emits rollback lifecycle hooks.

    Callers that roll back inside a larger transaction should pass ``emit_hooks=False``
    and emit ``on_rollback`` only after that transaction commits cleanly.
    """
    deleted = runtime.store.timelines.rollback_to(timeline_id, step, force=force)
    if emit_hooks:
        for hook in runtime.hooks:
            hook.on_rollback(step, timeline_id, deleted)
    return deleted


def _validate_step_hashes(step_hashes: Sequence[tuple[int, str]]) -> list[tuple[int, str]]:
    normalized: list[tuple[int, str]] = []
    prev_step: int | None = None
    for raw_step, content_hash in step_hashes:
        step = int(raw_step)
        if prev_step is not None:
            if step == prev_step:
                raise ValueError(f"Duplicate step {step} in step_hashes.")
            if step < prev_step:
                raise ValueError(
                    f"step_hashes must be ordered by strictly ascending step numbers "
                    f"(got {step} after {prev_step})."
                )
        normalized.append((step, content_hash))
        prev_step = step
    return normalized


@dataclass(frozen=True)
class _StepClassification:
    reusable_steps: list[int]
    pending_steps: list[int]
    missing_steps: list[int]
    stale_steps: list[int]
    invalidated_steps: list[int]
    first_stale_step: int | None


def _classify_resume_steps(
    normalized: Sequence[tuple[int, str]],
    checkpoints: Mapping[int, StepCheckpoint],
    metadata_match: Mapping[str, Any] | None,
) -> _StepClassification:
    reusable_steps: list[int] = []
    pending_steps: list[int] = []
    missing_steps: list[int] = []
    stale_steps: list[int] = []
    invalidated_steps: list[int] = []
    first_stale_step: int | None = None

    diverged = False
    for step, content_hash in normalized:
        cp = checkpoints.get(step)
        matched = checkpoint_matches(
            cp, content_hash=content_hash, metadata_match=metadata_match
        )
        if not diverged:
            if matched:
                reusable_steps.append(step)
                continue
            diverged = True
            pending_steps.append(step)
            if cp is not None:
                stale_steps.append(step)
                first_stale_step = step
            else:
                missing_steps.append(step)
        else:
            pending_steps.append(step)
            if cp is None:
                missing_steps.append(step)
            elif matched:
                invalidated_steps.append(step)
            else:
                stale_steps.append(step)
                if first_stale_step is None:
                    first_stale_step = step

    return _StepClassification(
        reusable_steps=reusable_steps,
        pending_steps=pending_steps,
        missing_steps=missing_steps,
        stale_steps=stale_steps,
        invalidated_steps=invalidated_steps,
        first_stale_step=first_stale_step,
    )


def _compute_resume_watermark(
    classification: _StepClassification,
    normalized: Sequence[tuple[int, str]],
    orphaned_steps: Sequence[int],
) -> int | None:
    if classification.reusable_steps:
        return classification.reusable_steps[-1]
    if normalized:
        return normalized[0][0] - 1
    if orphaned_steps:
        return orphaned_steps[0] - 1
    return None


def _compute_causal_rollback_step(
    watermark: int | None,
    *,
    head_step: int | None,
    fork_step: int | None,
    normalized: Sequence[tuple[int, str]],
    prune_tail: bool,
    stale_steps: Sequence[int],
    invalidated_steps: Sequence[int],
    orphaned_steps: Sequence[int],
) -> int | None:
    if watermark is None:
        return None
    has_stale_tail = bool(stale_steps or invalidated_steps or orphaned_steps)
    has_uncheckpointed_writes = (
        head_step is not None
        and head_step > watermark
        and (watermark >= 0 or head_step > 0)
        and (fork_step is None or head_step > fork_step)
        and (prune_tail or (bool(normalized) and head_step <= normalized[-1][0]))
    )
    if has_stale_tail or has_uncheckpointed_writes:
        return watermark
    return None


def _enforce_causal_fork_boundary(
    rollback_to_step: int | None,
    *,
    fork_step: int | None,
    apply_rollback: bool,
    timeline_id: str,
    tl_info: TimelineInfo | None,
) -> int | None:
    if rollback_to_step is None or fork_step is None or rollback_to_step >= fork_step:
        return None
    if apply_rollback:
        parent_hint = (
            f" Roll back parent '{tl_info.parent_id}' or fork a new branch at step {rollback_to_step}."
            if tl_info is not None and tl_info.parent_id
            else ""
        )
        raise TimelineBranchConflictError(
            f"Cannot roll back branch '{timeline_id}' to step {rollback_to_step}: "
            f"branch forked at step {fork_step}.{parent_hint}"
        )
    return fork_step


def _apply_causal_rollback(
    runtime: EngineContext,
    timeline_id: str,
    *,
    rollback_to_step: int | None,
    apply_rollback: bool,
    force: bool,
) -> tuple[bool, int]:
    if not (apply_rollback and rollback_to_step is not None):
        return False, 0
    deleted_rows = rollback_timeline(runtime, timeline_id, rollback_to_step, force=force)
    return True, deleted_rows


def _plan_causal_resume(
    runtime: EngineContext,
    *,
    timeline_id: str,
    tl_info: TimelineInfo | None,
    normalized: Sequence[tuple[int, str]],
    checkpoints: Mapping[int, StepCheckpoint],
    orphaned_steps: list[int],
    metadata_match: Mapping[str, Any] | None,
    apply_rollback: bool,
    force: bool,
    prune_tail: bool,
) -> ResumePlan:
    classification = _classify_resume_steps(normalized, checkpoints, metadata_match)

    watermark = _compute_resume_watermark(classification, normalized, orphaned_steps)

    fork_step = tl_info.fork_step if tl_info is not None else None
    head_step = tl_info.head_step if tl_info is not None else None
    rollback_to_step = _compute_causal_rollback_step(
        watermark,
        head_step=head_step,
        fork_step=fork_step,
        normalized=normalized,
        prune_tail=prune_tail,
        stale_steps=classification.stale_steps,
        invalidated_steps=classification.invalidated_steps,
        orphaned_steps=orphaned_steps,
    )
    fork_conflict_step = _enforce_causal_fork_boundary(
        rollback_to_step,
        fork_step=fork_step,
        apply_rollback=apply_rollback,
        timeline_id=timeline_id,
        tl_info=tl_info,
    )
    rollback_applied, deleted_rows = _apply_causal_rollback(
        runtime,
        timeline_id,
        rollback_to_step=rollback_to_step,
        apply_rollback=apply_rollback,
        force=force,
    )

    return ResumePlan(
        timeline_id=timeline_id,
        causal=True,
        reusable_steps=classification.reusable_steps,
        pending_steps=classification.pending_steps,
        missing_steps=classification.missing_steps,
        stale_steps=classification.stale_steps,
        invalidated_steps=classification.invalidated_steps,
        orphaned_steps=orphaned_steps,
        first_stale_step=classification.first_stale_step,
        rollback_to_step=rollback_to_step,
        fork_conflict_step=fork_conflict_step,
        rollback_applied=rollback_applied,
        deleted_rows=deleted_rows,
    )


def _plan_non_causal_resume(
    runtime: EngineContext,
    *,
    timeline_id: str,
    normalized: Sequence[tuple[int, str]],
    checkpoints: Mapping[int, StepCheckpoint],
    orphaned_steps: list[int],
    metadata_match: Mapping[str, Any] | None,
    apply_rollback: bool,
    force: bool,
) -> ResumePlan:
    reusable_steps: list[int] = []
    pending_steps: list[int] = []
    missing_steps: list[int] = []
    stale_steps: list[int] = []
    first_stale_step: int | None = None

    for step, content_hash in normalized:
        cp = checkpoints.get(step)
        if checkpoint_matches(cp, content_hash=content_hash, metadata_match=metadata_match):
            reusable_steps.append(step)
        else:
            pending_steps.append(step)
            if cp is not None:
                stale_steps.append(step)
                if first_stale_step is None:
                    first_stale_step = step
            else:
                missing_steps.append(step)

    rollback_applied = False
    deleted_rows = 0
    if apply_rollback:
        purge_steps = sorted(set(stale_steps) | set(orphaned_steps))
        if purge_steps:
            deleted_rows = runtime.store.timelines.delete_steps(
                timeline_id, purge_steps, force=force
            )
            rollback_applied = True

    return ResumePlan(
        timeline_id=timeline_id,
        causal=False,
        reusable_steps=reusable_steps,
        pending_steps=pending_steps,
        missing_steps=missing_steps,
        stale_steps=stale_steps,
        invalidated_steps=[],
        orphaned_steps=orphaned_steps,
        first_stale_step=first_stale_step,
        rollback_to_step=None,
        fork_conflict_step=None,
        rollback_applied=rollback_applied,
        deleted_rows=deleted_rows,
    )


def plan_resume_impl(
    runtime: EngineContext,
    timeline_id: str,
    step_hashes: Sequence[tuple[int, str]],
    *,
    causal: bool | None = None,
    metadata_match: Mapping[str, Any] | None = None,
    apply_rollback: bool = False,
    force: bool = False,
    prune_tail: bool = True,
) -> ResumePlan:
    """Plans which ordered (step, content_hash) pairs can be reused vs. re-run."""
    tl = timeline_id
    is_causal = (
        bool(causal)
        if causal is not None
        else any(runtime.policy.graph.has_tier(t) for t in (2, 3, 5, 6))
    )
    normalized = _validate_step_hashes(step_hashes)
    checkpoints = {
        cp.step: cp for cp in runtime.store.checkpoints.list_all(tl)
    }
    tl_info = runtime.store.timelines.get(tl)

    if prune_tail:
        if normalized:
            max_planned = normalized[-1][0]
            orphaned_steps = sorted(s for s in checkpoints if s > max_planned)
        else:
            orphaned_steps = sorted(checkpoints.keys())
    else:
        orphaned_steps = []

    if is_causal:
        return _plan_causal_resume(
            runtime,
            timeline_id=tl,
            tl_info=tl_info,
            normalized=normalized,
            checkpoints=checkpoints,
            orphaned_steps=orphaned_steps,
            metadata_match=metadata_match,
            apply_rollback=apply_rollback,
            force=force,
            prune_tail=prune_tail,
        )
    return _plan_non_causal_resume(
        runtime,
        timeline_id=tl,
        normalized=normalized,
        checkpoints=checkpoints,
        orphaned_steps=orphaned_steps,
        metadata_match=metadata_match,
        apply_rollback=apply_rollback,
        force=force,
    )


def compute_step_hash(
    text: str,
    *,
    model: str | None = None,
    prompt_version: str | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Computes a deterministic SHA-256 hex digest for step resumability checks."""
    import hashlib
    import json

    payload: dict[str, Any] = {"text": text}
    if model is not None:
        payload["model"] = model
    if prompt_version is not None:
        payload["prompt_version"] = prompt_version
    if extra:
        payload["extra"] = extra
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "checkpoint_matches",
    "compute_step_hash",
    "plan_resume_impl",
    "rollback_timeline",
]
