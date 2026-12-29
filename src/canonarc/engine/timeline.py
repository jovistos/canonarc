from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

from ..models import (
    CommitResult,
    EpisodeInput,
    GraphPatch,
    StepContext,
    StepDelta,
    TimelineInfo,
    VoiceExemplar,
)
from ..policy import WorldPolicy
from ..store import HistoryEntry, MetadataRepo, SnapshotExportableRepo
from ..store.overlay import SpeculativeStoreOverlay
from .config import RetrievalQuery, StepCoordinates
from .embeddings import EmbeddingManager
from .mutations import commit_step_impl
from .resume import rollback_timeline
from .retrieval import retrieve_context_impl
from .runtime import EngineContext, TextProcessor
from .services.checkpoints import CheckpointService
from .services.commitments import CommitmentService
from .services.entities import EntityService
from .services.episodes import EpisodeService
from .services.epistemics import EpistemicService
from .services.voice import VoiceService
from .snapshot import SnapshotOverlay, TimelineSnapshot
from .transaction import StepTransaction


class TimelineMetadata:
    """Narrow key-value facade over store metadata for toolkit sync watermarks.

    Exposes only the operations Layer 3 synchronizers need, keeping the full
    :class:`~canonarc.store.StorageBackend` out of the Timeline surface.
    """

    def __init__(self, repo: MetadataRepo) -> None:
        self._repo = repo

    def get(self, key: str) -> str | None:
        return self._repo.get(key)

    def set(self, key: str, value: str) -> None:
        self._repo.set(key, value)

    def delete(self, key: str) -> bool:
        return self._repo.delete(key)

    def delete_prefix(self, prefix: str) -> int:
        return self._repo.delete_prefix(prefix)


class Timeline:
    """Concurrency-safe, immutable-timeline operational handle bound to a single timeline_id.

    Holds no reference to ``World``; all dependencies flow through the immutable
    :class:`EngineContext` bundle.
    """

    def __init__(self, runtime: EngineContext, timeline_id: str) -> None:
        self._runtime = runtime
        self.timeline_id = timeline_id
        self.entities = EntityService(runtime, timeline_id)
        self.epistemics = EpistemicService(runtime, timeline_id)
        self.episodes = EpisodeService(runtime, timeline_id)
        self.voice = VoiceService(runtime, timeline_id)
        self.commitments = CommitmentService(runtime, timeline_id)
        self.checkpoints = CheckpointService(runtime, timeline_id)

    def clone(self) -> Timeline:
        """Returns a fresh handle bound to the same timeline."""
        return Timeline(self._runtime, self.timeline_id)

    @property
    def policy(self) -> WorldPolicy:
        """The immutable ``WorldPolicy`` shared by this timeline."""
        return self._runtime.policy

    @property
    def text_processor(self) -> TextProcessor:
        """The shared text masking/normalization/mention-resolution helper."""
        return self._runtime.text

    @property
    def inflection_generator(self):
        """The optional inflection generator plugged into the world."""
        return self._runtime.inflection_generator

    @property
    def metadata(self) -> TimelineMetadata:
        """A narrow key-value facade for toolkit sync watermarks."""
        return TimelineMetadata(self._runtime.store.metadata)

    # --- Primary Step Loop ---

    def retrieve_context(
        self,
        step: int,
        query: RetrievalQuery | None = None,
        *,
        coordinates: StepCoordinates | None = None,
    ) -> StepContext:
        return retrieve_context_impl(
            self._runtime,
            self.timeline_id,
            step,
            query or RetrievalQuery(),
            coordinates=coordinates,
        )

    def step(
        self,
        step: int,
        query: RetrievalQuery | None = None,
        *,
        coordinates: StepCoordinates | None = None,
        rerun_clean: bool = True,
        content_hash: str | None = None,
        checkpoint_metadata: Mapping[str, object] | None = None,
    ) -> StepTransaction:
        return StepTransaction(
            self._runtime,
            self.timeline_id,
            step,
            query=query,
            coordinates=coordinates,
            rerun_clean=rerun_clean,
            content_hash=content_hash,
            checkpoint_metadata=checkpoint_metadata,
        )

    def commit_step(
        self,
        step: int,
        *,
        delta: StepDelta | None = None,
        exemplars: Sequence[VoiceExemplar] = (),
        episodes: Sequence[EpisodeInput] = (),
        bypass_gate: bool = False,
        skip_embeddings: bool = False,
        content_hash: str | None = None,
        checkpoint_metadata: Mapping[str, Any] | None = None,
        record_checkpoint: bool = True,
    ) -> CommitResult:
        return commit_step_impl(
            self._runtime,
            self.timeline_id,
            step,
            delta=delta,
            exemplars=exemplars,
            episodes=episodes,
            bypass_gate=bypass_gate,
            skip_embeddings=skip_embeddings,
            content_hash=content_hash,
            checkpoint_metadata=checkpoint_metadata,
            record_checkpoint=record_checkpoint,
        )

    def apply_graph_patch(
        self,
        step: int,
        patch: GraphPatch,
        *,
        record_checkpoint: bool = False,
    ) -> CommitResult:
        """Applies a direct :class:`GraphPatch` through the unified write pipeline.

        The patch is already normalized, so it bypasses delta gating and
        observability derivation. Layer 3 import/sync toolkits use this instead of
        reaching into the storage backend.
        """
        return commit_step_impl(
            self._runtime,
            self.timeline_id,
            step,
            graph_patch=patch,
            record_checkpoint=record_checkpoint,
        )

    # --- Read-Only Metadata & Snapshot Surface for Layer 3 ---

    def info(self) -> TimelineInfo:
        """Returns the current ``TimelineInfo`` (head step, parent, fork step, metadata)."""
        info = self._runtime.store.timelines.get(self.timeline_id)
        if info is None:
            raise ValueError(f"Timeline '{self.timeline_id}' does not exist.")
        return info

    def snapshot(
        self,
        at_step: int | None = None,
        *,
        include_edges: bool = True,
        include_episodes: bool = False,
    ) -> TimelineSnapshot:
        """Returns an immutable read-only snapshot of this timeline at ``at_step``."""
        return TimelineSnapshot.build(
            self._runtime,
            self.timeline_id,
            at_step,
            include_edges=include_edges,
            include_episodes=include_episodes,
        )

    def overlay(
        self,
        at_step: int | None = None,
        *,
        include_edges: bool = True,
        include_episodes: bool = True,
    ) -> SnapshotOverlay:
        """Returns an in-memory, copy-on-write overlay for hypothetical rollouts."""
        snapshot = self.snapshot(
            at_step,
            include_edges=include_edges,
            include_episodes=include_episodes,
        )
        return SnapshotOverlay.from_snapshot(snapshot)

    def speculate(
        self,
        *,
        at_step: int | None = None,
        label: str | None = None,
    ) -> SpeculativeTimeline:
        """Returns a full Tier 1-6 speculative timeline backed by an in-memory overlay."""
        return SpeculativeTimeline.from_timeline(
            self, at_step=at_step, label=label
        )

    # --- Timeline-Local History & Time-Travel ---

    def branch(
        self,
        at_step: int,
        name: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Timeline:
        info = self._runtime.store.timelines.create(
            name,
            parent_id=self.timeline_id,
            fork_step=at_step,
            metadata=metadata,
        )
        for hook in self._runtime.hooks:
            hook.on_branch(info)
        return Timeline(self._runtime, info.timeline_id)

    @contextmanager
    def ephemeral_branch(
        self,
        at_step: int,
        *,
        name_prefix: str = "ephemeral",
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[Timeline]:
        """Forks a temporary branch at ``at_step`` and deletes it unconditionally on exit."""
        branch_name = f"{name_prefix}_{uuid.uuid4().hex[:8]}"
        branch = self.branch(at_step, branch_name, metadata=metadata)
        try:
            yield branch
        finally:
            self._runtime.store.timelines.delete(branch.timeline_id, cascade=True)

    def rollback_to(self, step: int, *, force: bool = False) -> int:
        return rollback_timeline(self._runtime, self.timeline_id, step, force=force)

    def get_history(
        self,
        subject_key: str,
        *,
        record_type: str | None = None,
    ) -> list[HistoryEntry]:
        return self._runtime.store.graph.get_history(
            self.timeline_id,
            subject_key,
            record_type=record_type,
        )

    def list_mutation_steps(self, start_step: int, end_step: int) -> list[int]:
        """Returns sorted steps in ``[start_step, end_step]`` that contain committed mutations."""
        return self._runtime.store.list_mutation_steps(
            self.timeline_id, start_step=int(start_step), end_step=int(end_step)
        )

    def export_snapshot(self, target_path: str | Path, *, at_step: int) -> Path:
        repo = self._runtime.store.timelines
        if not isinstance(repo, SnapshotExportableRepo):
            raise NotImplementedError(
                f"{type(repo).__name__} does not support snapshot export."
            )
        return repo.export_snapshot(
            self.timeline_id,
            target_path,
            at_step=at_step,
        )


class SpeculativeTimeline(Timeline):
    """A full Tier 1-6 timeline backed entirely by an in-memory overlay.

    The speculative handle supports the same read/write surface as
    :class:`Timeline`, including speculative commits, retrieval, voice
    harvesting, and epistemic diffing, without touching parent storage.
    """

    def __init__(
        self,
        runtime: EngineContext,
        timeline_id: str,
        *,
        overlay: SpeculativeStoreOverlay,
        root_runtime: EngineContext,
        label: str | None = None,
    ) -> None:
        super().__init__(runtime, timeline_id)
        self._overlay = overlay
        self._root_runtime = root_runtime
        self._label = label

    @classmethod
    def from_timeline(
        cls,
        timeline: Timeline,
        *,
        at_step: int | None = None,
        label: str | None = None,
    ) -> SpeculativeTimeline:
        head_step = timeline.info().head_step
        fork_step = head_step if at_step is None else int(at_step)
        if fork_step < 0:
            raise ValueError("at_step must be >= 0.")
        if fork_step > head_step:
            raise ValueError(
                f"Cannot speculate at step {fork_step}: timeline head is {head_step}."
            )
        base_store = timeline._runtime.store
        spec_id = f"{timeline.timeline_id}::spec::{uuid.uuid4().hex[:8]}"
        overlay = SpeculativeStoreOverlay(
            base_store,
            parent_timeline_id=timeline.timeline_id,
            fork_step=fork_step,
            timeline_id=spec_id,
            label=label,
        )
        spec_embeddings = EmbeddingManager(
            overlay,
            timeline._runtime.embedder,
            on_mismatch="ignore",
        )
        spec_runtime = replace(
            timeline._runtime,
            store=overlay,
            embeddings=spec_embeddings,
        )
        root_runtime = getattr(timeline, "_root_runtime", timeline._runtime)
        return cls(
            spec_runtime,
            spec_id,
            overlay=overlay,
            root_runtime=root_runtime,
            label=label,
        )

    def promote(self, *, force: bool = False) -> None:
        """Atomically flushes buffered speculative operations onto the parent timeline."""
        self._overlay.promote(force=force)

    def persist(
        self,
        timeline_id: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Timeline:
        """Materializes this speculative overlay into a permanent child timeline."""
        info = self._overlay.persist(timeline_id, metadata=metadata)
        return Timeline(self._root_runtime, info.timeline_id)

    def discard(self) -> None:
        """Drops in-memory overlay buffers without touching parent storage."""
        self._overlay.discard()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_val: object,
        exc_tb: object,
    ) -> None:
        if not self._overlay.is_finalized:
            self._overlay.discard()


__all__ = ["SpeculativeTimeline", "Timeline", "TimelineMetadata"]
