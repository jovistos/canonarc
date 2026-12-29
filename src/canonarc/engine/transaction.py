from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal, Self

from ..models import (
    CommitResult,
    EpisodeInput,
    StepContext,
    StepDelta,
    VoiceExemplar,
)
from .config import RetrievalQuery, StepCoordinates
from .pipeline import PipelineResult, StepCommitBatch, WritePipeline
from .resume import rollback_timeline
from .retrieval import retrieve_context_impl
from .runtime import EngineContext


def _merge_deltas(base: StepDelta, incoming: StepDelta) -> StepDelta:
    """Composes two staged deltas, preserving order and latest narrative coordinates."""
    return StepDelta(
        entities=[*base.entities, *incoming.entities],
        edges=[*base.edges, *incoming.edges],
        episodes=[*base.episodes, *incoming.episodes],
        epistemic_updates=[*base.epistemic_updates, *incoming.epistemic_updates],
        commitments=[*base.commitments, *incoming.commitments],
        is_flashback=base.is_flashback or incoming.is_flashback,
        story_time=(
            incoming.story_time if incoming.story_time is not None else base.story_time
        ),
        chapter_id=incoming.chapter_id if incoming.chapter_id is not None else base.chapter_id,
        scene_id=incoming.scene_id if incoming.scene_id is not None else base.scene_id,
    )


class StepTransaction:
    """Atomic read-stage-commit context manager for a single timeline step.

    Owns retrieval, mutation staging, and one atomic commit/rollback. It deliberately
    contains no LLM extraction, voice harvesting, verification orchestration, or trace
    bookkeeping; those live in :class:`canonarc.workflows.StepRunner`.
    """

    def __init__(
        self,
        runtime: EngineContext,
        timeline_id: str,
        step: int,
        *,
        query: RetrievalQuery | None = None,
        coordinates: StepCoordinates | None = None,
        rerun_clean: bool = True,
        content_hash: str | None = None,
        checkpoint_metadata: Mapping[str, object] | None = None,
    ) -> None:
        self._runtime = runtime
        self.timeline_id = timeline_id
        self.step = step
        self.query: RetrievalQuery = query or RetrievalQuery()
        self.coordinates: StepCoordinates = coordinates or StepCoordinates()
        self.text = self.query.text
        self.prev_text = self.query.prev_text
        self.lang = self.query.lang
        self.rerun_clean = rerun_clean
        self._context: StepContext | None = None
        self._staged_delta: StepDelta | None = None
        self._staged_exemplars: list[VoiceExemplar] = []
        self._bypass_gate = False
        self._record_checkpoint = False
        self._content_hash: str | None = content_hash
        self._checkpoint_metadata: dict[str, object] | None = (
            dict(checkpoint_metadata) if checkpoint_metadata is not None else None
        )
        self._status: Literal["open", "committed", "skipped", "rolled_back"] = "open"
        self._result: CommitResult | None = None
        self._error: str | None = None

    def __enter__(self) -> Self:
        if self.rerun_clean:
            self._runtime.store.timelines.check_rollback_conflicts(
                self.timeline_id,
                self.step - 1,
            )
        effective_query = (
            replace(self.query, inclusive=False)
            if (self.rerun_clean and self.query.inclusive)
            else self.query
        )
        self._context = retrieve_context_impl(
            self._runtime,
            self.timeline_id,
            self.step,
            effective_query,
            coordinates=self.coordinates,
        )
        return self

    # --- Read surface ---

    @property
    def context(self) -> StepContext:
        if self._context is None:
            raise RuntimeError("StepTransaction is not active.")
        return self._context

    @property
    def status(self) -> Literal["open", "committed", "skipped", "rolled_back"]:
        return self._status

    @property
    def result(self) -> CommitResult | None:
        return self._result

    @property
    def error(self) -> str | None:
        return self._error

    # --- Mutation staging ---

    def stage_delta(self, delta: StepDelta) -> None:
        """Stages (and composes) a Tier 1-6 delta for the atomic commit on clean exit."""
        self._staged_delta = (
            delta
            if self._staged_delta is None
            else _merge_deltas(self._staged_delta, delta)
        )

    def stage_episodes(self, episodes: Sequence[EpisodeInput]) -> None:
        """Stages standalone Tier 6 episodes for the atomic commit on clean exit."""
        if not episodes:
            return
        self.stage_delta(StepDelta(episodes=list(episodes)))

    def stage_exemplars(
        self,
        exemplars: Sequence[VoiceExemplar],
        *,
        bypass_gate: bool = False,
    ) -> None:
        """Stages Tier 5 exemplars for the atomic commit on clean exit."""
        self._staged_exemplars.extend(exemplars)
        self._bypass_gate = self._bypass_gate or bypass_gate

    def set_checkpoint(
        self,
        *,
        content_hash: str | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Forces a step checkpoint (and commit) even when no mutations are staged."""
        self._record_checkpoint = True
        if content_hash is not None:
            self._content_hash = content_hash
        if metadata is not None:
            self._checkpoint_metadata = dict(metadata)

    # --- Commit lifecycle ---

    def _has_staged_content(self) -> bool:
        return (
            self._record_checkpoint
            or self._staged_delta is not None
            or bool(self._staged_exemplars)
        )

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if exc_type is not None:
            self._status = "rolled_back"
            exc_name = getattr(exc_type, "__name__", str(exc_type))
            self._error = f"{exc_name}: {exc_val}"
            return
        try:
            # Phase 1 of the write pipeline (hooks, tier gating, all embedding I/O)
            # must run before the DB transaction and before the rollback: after a
            # rerun-clean rollback the visible state at ``step - 1`` is identical,
            # so prepare reads that same cutoff without coupling to the rollback.
            active_state_step = self.step - 1 if self.rerun_clean else self.step
            prepared = (
                WritePipeline.prepare(
                    self._runtime,
                    self.timeline_id,
                    self.step,
                    StepCommitBatch(
                        delta=self._staged_delta or StepDelta(),
                        exemplars=tuple(self._staged_exemplars),
                        bypass_gate=self._bypass_gate,
                        record_checkpoint=True,
                        content_hash=self._content_hash,
                        checkpoint_metadata=self._checkpoint_metadata,
                    ),
                    active_state_step=active_state_step,
                )
                if self._has_staged_content()
                else None
            )

            deleted = 0
            result: PipelineResult | None = None
            with self._runtime.store.transaction():
                if self.rerun_clean:
                    deleted = rollback_timeline(
                        self._runtime,
                        self.timeline_id,
                        self.step - 1,
                        emit_hooks=False,
                    )
                if prepared is not None:
                    result = WritePipeline.persist(
                        self._runtime,
                        prepared,
                        verify_revision_stamp=not self.rerun_clean,
                    )

            # Lifecycle hooks are emitted only after the transaction commits cleanly.
            if self.rerun_clean:
                for hook in self._runtime.hooks:
                    hook.on_rollback(self.step - 1, self.timeline_id, deleted)
            if result is not None:
                WritePipeline.emit_after_commit(
                    self._runtime, self.timeline_id, self.step, result
                )
                self._result = result.to_commit_result(self.timeline_id, self.step)
                self._status = "committed"
            else:
                self._status = "skipped"
        except Exception as exc:
            self._status = "rolled_back"
            self._error = f"{type(exc).__name__}: {exc}"
            raise


__all__ = ["StepTransaction"]
