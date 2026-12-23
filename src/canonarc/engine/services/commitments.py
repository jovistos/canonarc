from __future__ import annotations

from collections.abc import Sequence

from ...models import CommitmentRecord, CommitmentStatus, StepDelta
from ...store.records import ObserverFilter
from ..pipeline import StepCommitBatch, WritePipeline
from ..runtime import EngineContext


class CommitmentService:
    """Timeline-bound service for persisting and querying actor commitments."""

    def __init__(self, runtime: EngineContext, timeline_id: str) -> None:
        self._runtime = runtime
        self._timeline_id = timeline_id

    def _resolve_step(self, at_step: int | None) -> int:
        if at_step is not None:
            return int(at_step)
        info = self._runtime.store.timelines.get(self._timeline_id)
        return int(info.head_step) if info is not None else 0

    def record(
        self,
        step: int,
        commitments: Sequence[CommitmentRecord],
    ) -> list[CommitmentRecord]:
        if not commitments:
            return []
        prepared = [
            rec if int(rec.step) == int(step) else rec.model_copy(update={"step": int(step)})
            for rec in commitments
        ]
        WritePipeline.execute(
            self._runtime,
            self._timeline_id,
            int(step),
            StepCommitBatch(
                delta=StepDelta(commitments=prepared),
                record_checkpoint=False,
            ),
        )
        return prepared

    def update_status(
        self,
        commitment_id: str,
        status: CommitmentStatus,
        *,
        at_step: int,
    ) -> CommitmentRecord | None:
        existing = self._runtime.store.commitments.get(
            self._timeline_id, commitment_id, cutoff_step=int(at_step)
        )
        if existing is None:
            return None
        updated = existing.model_copy(update={"step": int(at_step), "status": status})
        self.record(int(at_step), [updated])
        return updated

    def get(
        self,
        commitment_id: str,
        *,
        at_step: int | None = None,
    ) -> CommitmentRecord | None:
        return self._runtime.store.commitments.get(
            self._timeline_id,
            commitment_id,
            cutoff_step=self._resolve_step(at_step),
        )

    def list_active(
        self,
        *,
        at_step: int | None = None,
        actor_id: str | None = None,
        include_inactive: bool = False,
        observers: Sequence[str] | None = None,
    ) -> list[CommitmentRecord]:
        obs_filter = (
            ObserverFilter.from_chains(tuple((o,) for o in observers if o), mode="any")
            if observers
            else None
        )
        return self._runtime.store.commitments.list_active(
            self._timeline_id,
            cutoff_step=self._resolve_step(at_step),
            actor_id=actor_id,
            include_inactive=include_inactive,
            observer_filter=obs_filter,
        )


__all__ = ["CommitmentService"]
