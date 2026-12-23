from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..models import (
    AliasRecord,
    CommitmentRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeRecord,
    EpistemicUpdate,
    GraphPatch,
    StepCheckpoint,
    TargetType,
    TimelineInfo,
    VoiceExemplar,
)
from .records import (
    BeliefRow,
    EpisodeQuery,
    HistoryEntry,
    ObserverFilter,
    TargetObserversRow,
    TimelineDiff,
    WatermarkedRevisionRow,
)


class TimelineBranchConflictError(RuntimeError):
    """Raised when rolling back a parent timeline would invalidate child branches."""


class TimelineRepo(Protocol):
    """Repository for copy-on-write timeline tree lifecycle, rollback, diff, and snapshot export."""

    def create(
        self,
        timeline_id: str,
        *,
        parent_id: str | None = None,
        fork_step: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TimelineInfo: ...
    def get(self, timeline_id: str) -> TimelineInfo | None: ...
    def list_all(self) -> list[TimelineInfo]: ...
    def delete(self, timeline_id: str, *, cascade: bool = False) -> int: ...
    def check_rollback_conflicts(self, timeline_id: str, target_step: int) -> None: ...
    def rollback_to(self, timeline_id: str, step: int, *, force: bool = False) -> int: ...
    def delete_steps(self, timeline_id: str, steps: Sequence[int], *, force: bool = False) -> int: ...
    def diff(self, timeline_a: str, timeline_b: str, *, at_step: int) -> TimelineDiff: ...


def assert_can_rollback(
    repo: TimelineRepo,
    timeline_id: str,
    target_step: int,
) -> None:
    """Raises ``TimelineBranchConflictError`` if rolling back would invalidate a child branch.

    ``check_rollback_conflicts`` is a required protocol method; there is no reflective
    compatibility fallback.
    """
    repo.check_rollback_conflicts(timeline_id, target_step)


class GraphRepo(Protocol):
    """Repository for Tier 1-4 materialized entity, edge, and alias revisions."""

    def get_entity(
        self,
        timeline_id: str,
        entity_id: str,
        *,
        cutoff_step: int,
    ) -> EntityRecord | None: ...
    def get_edge(
        self,
        timeline_id: str,
        source_id: str,
        target_id: str,
        *,
        relation_type: str = "stance",
        cutoff_step: int,
    ) -> DirectedEdgeRecord | None: ...
    def get_edges_between(
        self,
        timeline_id: str,
        source_id: str,
        target_id: str,
        *,
        cutoff_step: int,
    ) -> list[DirectedEdgeRecord]: ...
    def get_all_entities(self, timeline_id: str, cutoff_step: int | None) -> list[EntityRecord]: ...
    def get_all_edges(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        *,
        relation_type: str | None = None,
    ) -> list[DirectedEdgeRecord]: ...
    def get_all_aliases(self, timeline_id: str, cutoff_step: int | None) -> list[AliasRecord]: ...
    def get_active_state(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        *,
        edge_types: Sequence[str] | None = None,
        include_edges: bool = True,
    ) -> tuple[list[EntityRecord], list[AliasRecord], list[DirectedEdgeRecord]]: ...
    def apply_patch(self, timeline_id: str, step: int, patch: GraphPatch) -> None: ...
    def get_history(
        self,
        timeline_id: str,
        subject_key: str,
        *,
        record_type: str | None = None,
    ) -> list[HistoryEntry]: ...


class EpistemicRepo(Protocol):
    """Repository for Tier 6 unified epistemic belief states and common-knowledge groups."""

    def record_updates(
        self,
        timeline_id: str,
        step: int,
        updates: Sequence[EpistemicUpdate],
        *,
        embeddings: Mapping[int, bytes] | None = None,
    ) -> list[int]: ...
    def get_active_beliefs(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] | None = None,
        target_keys: Sequence[str] | None = None,
        include_inactive: bool = False,
    ) -> list[BeliefRow]: ...
    def get_known_episode_beliefs(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_filter: ObserverFilter,
        *,
        episode_ids: Sequence[str] | None = None,
    ) -> dict[str, list[BeliefRow]]: ...
    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int: ...
    def get_target_observers(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        target_type: TargetType,
        target_key: str,
    ) -> TargetObserversRow: ...
    def list_observer_chains(
        self,
        timeline_id: str,
        cutoff_step: int | None,
    ) -> list[list[str]]: ...


class EpisodeRepo(Protocol):
    """Repository for Tier 6 episodic event ledger and FTS candidate retrieval."""

    def insert(
        self,
        timeline_id: str,
        episodes: Sequence[tuple[EpisodeRecord, bytes]],
    ) -> list[EpisodeRecord]: ...
    def delete(self, timeline_id: str, episode_ids: Sequence[str]) -> int: ...
    def get(
        self,
        timeline_id: str,
        episode_id: str,
        *,
        cutoff_step: int | None = None,
    ) -> EpisodeRecord | None: ...
    def get_lineage_candidates(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        query: EpisodeQuery | None = None,
    ) -> list[tuple[EpisodeRecord, bytes]]: ...
    def query(
        self,
        timeline_id: str,
        *,
        cutoff_step: int | None = None,
        query: EpisodeQuery | None = None,
    ) -> list[EpisodeRecord]: ...
    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int: ...


class VoiceRepo(Protocol):
    """Repository for Tier 5 voice exemplars."""

    def insert(
        self,
        timeline_id: str,
        exemplars: Sequence[tuple[VoiceExemplar, bytes]],
    ) -> None: ...
    def get_lineage(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        speaker_id: str,
    ) -> list[tuple[VoiceExemplar, bytes]]: ...
    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int: ...


class CommitmentRepo(Protocol):
    """Repository for time-traveling actor commitments with POV visibility."""

    def record(
        self,
        timeline_id: str,
        commitments: Sequence[CommitmentRecord],
    ) -> list[CommitmentRecord]: ...
    def get(
        self,
        timeline_id: str,
        commitment_id: str,
        *,
        cutoff_step: int | None = None,
    ) -> CommitmentRecord | None: ...
    def list_active(
        self,
        timeline_id: str,
        cutoff_step: int | None = None,
        *,
        actor_id: str | None = None,
        include_inactive: bool = False,
        observer_filter: ObserverFilter | None = None,
    ) -> list[CommitmentRecord]: ...


class CheckpointRepo(Protocol):
    """Repository for step-level resumability checkpoints."""

    def record(
        self,
        timeline_id: str,
        step: int,
        *,
        content_hash: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> StepCheckpoint: ...
    def get(self, timeline_id: str, step: int) -> StepCheckpoint | None: ...
    def get_last_step(self, timeline_id: str) -> int | None: ...
    def list_all(
        self,
        timeline_id: str,
        *,
        cutoff_step: int | None = None,
    ) -> list[StepCheckpoint]: ...


class MetadataRepo(Protocol):
    """Repository for key-value store metadata."""

    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str) -> None: ...
    def delete(self, key: str) -> bool: ...
    def delete_prefix(self, prefix: str) -> int: ...


@runtime_checkable
class MutationStepIndex(Protocol):
    """Optional capability advertising the distinct mutation steps in a step range.

    Backends that implement this let trajectory-wide epistemic tooling avoid
    scanning a dense range of no-op steps.
    """

    def list_mutation_steps(
        self,
        timeline_id: str,
        *,
        start_step: int,
        end_step: int,
    ) -> list[int]: ...


@runtime_checkable
class RevisionStampedStore(Protocol):
    """Optional capability returning a monotonic mutation stamp for a timeline lineage."""

    def revision_stamp(self, timeline_id: str) -> int: ...


@runtime_checkable
class SnapshotExportableRepo(Protocol):
    """Optional capability for backends that can export a point-in-time snapshot."""

    def export_snapshot(
        self,
        timeline_id: str,
        target_path: str | Path,
        *,
        at_step: int,
    ) -> Path: ...


@runtime_checkable
class WatermarkedGraphRepo(Protocol):
    """Optional optimization for cross-table watermarked-belief joins.

    Backends without this capability still work; :mod:`canonarc.epistemics.resolver`
    falls back to per-watermark graph lookups.
    """

    def resolve_watermarked_graph(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] = ("entity", "edge", "alias"),
    ) -> list[WatermarkedRevisionRow]: ...


@runtime_checkable
class ReindexableRepo(Protocol):
    """Optional capability for backends supporting bulk embedding re-indexing."""

    def get_embedding_metadata(self) -> tuple[str | None, int | None]: ...
    def set_embedding_metadata(self, embedder_id: str, embedding_dim: int) -> None: ...
    def list_episodes_for_reembed(self) -> list[tuple[str, str, str]]: ...
    def list_voice_for_reembed(self) -> list[tuple[str, str, str]]: ...
    def list_epistemic_overrides_for_reembed(self) -> list[tuple[int, str]]: ...
    def update_episode_embeddings(self, updates: Sequence[tuple[str, str, bytes]]) -> int: ...
    def update_voice_embeddings(self, updates: Sequence[tuple[str, str, bytes]]) -> int: ...
    def update_epistemic_embeddings(self, updates: Sequence[tuple[int, bytes]]) -> int: ...


class StorageBackend(Protocol):
    """Root storage facade exposing atomic transactions and typed domain repositories.

    Transaction contract
    --------------------
    :meth:`transaction` is **atomic** and must be treated as **non-nested** by
    callers: a backend may either reject or transparently join a nested
    transaction, but engine code must never rely on savepoint-like nesting.
    A single engine write opens at most one storage transaction, and all
    repository calls made inside it are part of that one atomic unit.
    """

    @property
    def timelines(self) -> TimelineRepo: ...
    @property
    def graph(self) -> GraphRepo: ...
    @property
    def epistemics(self) -> EpistemicRepo: ...
    @property
    def episodes(self) -> EpisodeRepo: ...
    @property
    def voice(self) -> VoiceRepo: ...
    @property
    def commitments(self) -> CommitmentRepo: ...
    @property
    def checkpoints(self) -> CheckpointRepo: ...
    @property
    def metadata(self) -> MetadataRepo: ...
    @property
    def reindex(self) -> ReindexableRepo | None: ...

    def transaction(self) -> AbstractContextManager[None]: ...
    def close(self) -> None: ...
