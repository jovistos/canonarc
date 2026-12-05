from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ...models import ResumePlan, StepCheckpoint
from ..resume import checkpoint_matches, plan_resume_impl
from ..runtime import EngineContext


class CheckpointService:
    """Timeline-bound step checkpoint inspection and resumability planning."""

    def __init__(self, runtime: EngineContext, timeline_id: str) -> None:
        self._runtime = runtime
        self._timeline_id = timeline_id

    def get(self, step: int) -> StepCheckpoint | None:
        return self._runtime.store.checkpoints.get(self._timeline_id, step)

    def is_committed(
        self,
        step: int,
        *,
        content_hash: str | None = None,
        metadata_match: Mapping[str, Any] | None = None,
    ) -> bool:
        cp = self.get(step)
        return checkpoint_matches(cp, content_hash=content_hash, metadata_match=metadata_match)

    def last_step(self) -> int | None:
        return self._runtime.store.checkpoints.get_last_step(self._timeline_id)

    def list_all(self, *, cutoff_step: int | None = None) -> list[StepCheckpoint]:
        return self._runtime.store.checkpoints.list_all(
            self._timeline_id,
            cutoff_step=cutoff_step,
        )

    def plan_resume(
        self,
        step_hashes: Sequence[tuple[int, str]],
        *,
        causal: bool | None = None,
        metadata_match: Mapping[str, Any] | None = None,
        apply_rollback: bool = False,
        force: bool = False,
        prune_tail: bool = True,
    ) -> ResumePlan:
        return plan_resume_impl(
            self._runtime,
            self._timeline_id,
            step_hashes,
            causal=causal,
            metadata_match=metadata_match,
            apply_rollback=apply_rollback,
            force=force,
            prune_tail=prune_tail,
        )


__all__ = ["CheckpointService", "checkpoint_matches"]
