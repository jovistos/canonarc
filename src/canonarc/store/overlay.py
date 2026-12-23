from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, cast

from ..keys import (
    alias_subject_key,
    canonical_observer_chain,
    edge_subject_key,
)
from ..models import (
    AliasInput,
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
from .protocols import MutationStepIndex, RevisionStampedStore, StorageBackend
from .records import (
    BeliefRow,
    EpisodeQuery,
    HistoryEntry,
    ObserverFilter,
    TargetObserversRow,
    TimelineDiff,
    TimelineDiffChange,
    commitment_is_active_at,
    commitment_visible_to,
)


@dataclass(frozen=True)
class _GraphRevision:
    sequence: int
    step: int
    record_type: str
    subject_key: str
    relation_type: str | None
    source_id: str | None
    target_id: str | None
    is_tombstone: bool
    payload: dict[str, Any]
    valid_until_step: int | None = None


@dataclass
class _EpisodeEntry:
    record: EpisodeRecord
    embedding: bytes


@dataclass
class _BeliefEntry:
    sequence: int
    id: int
    step: int
    scope: str
    observer_chain: list[str]
    belief_order: int
    target_type: TargetType
    target_key: str
    status: str
    source: str
    representation: str
    as_of_step: int | None
    believed_payload: dict[str, Any] | None
    is_deceptive: bool
    believed_embedding: bytes
    metadata: dict[str, Any]
    group_members: list[str]


@dataclass
class _VoiceEntry:
    exemplar: VoiceExemplar
    embedding: bytes


@dataclass(frozen=True)
class _WriteOp:
    kind: str
    step: int | None
    payload: Any


@dataclass(frozen=True)
class _MetadataOp:
    kind: str
    key: str
    value: str | None = None


def _apply_write_op(store: StorageBackend, timeline_id: str, op: _WriteOp) -> None:
    if op.kind == "apply_patch":
        store.graph.apply_patch(timeline_id, int(op.step or 0), op.payload)
    elif op.kind == "episodes_insert":
        store.episodes.insert(timeline_id, op.payload)
    elif op.kind == "epistemic_updates":
        step, updates, embeddings = op.payload
        store.epistemics.record_updates(
            timeline_id, int(step), updates, embeddings=embeddings
        )
    elif op.kind == "voice_insert":
        store.voice.insert(timeline_id, op.payload)
    elif op.kind == "checkpoint_record":
        step, content_hash, metadata = op.payload
        store.checkpoints.record(
            timeline_id,
            int(step),
            content_hash=content_hash,
            metadata=metadata,
        )
    elif op.kind == "episodes_delete":
        store.episodes.delete(timeline_id, op.payload)
    elif op.kind == "commitments_record":
        store.commitments.record(timeline_id, op.payload)
    else:
        raise ValueError(f"Unknown speculative write operation: {op.kind!r}")


def _apply_metadata_op(store: StorageBackend, op: _MetadataOp) -> None:
    if op.kind == "set":
        store.metadata.set(op.key, op.value or "")
    elif op.kind == "delete":
        store.metadata.delete(op.key)
    elif op.kind == "delete_prefix":
        store.metadata.delete_prefix(op.key)
    else:
        raise ValueError(f"Unknown speculative metadata operation: {op.kind!r}")


class SpeculativeStoreOverlay:
    """In-memory, backend-agnostic overlay over a parent timeline.

    Reads for the overlay's synthetic timeline combine the parent timeline at
    ``min(cutoff, fork_step)`` with buffered speculative mutations.  Writes are
    pure in-memory operations; ``transaction()`` snapshots and restores those
    buffers and never opens a base-store transaction.
    """

    def __init__(
        self,
        base: StorageBackend,
        *,
        parent_timeline_id: str,
        fork_step: int,
        timeline_id: str | None = None,
        label: str | None = None,
    ) -> None:
        self._base = base
        self._parent_timeline_id = parent_timeline_id
        self._fork_step = int(fork_step)
        self.label = label
        self.timeline_id = timeline_id or (
            f"{parent_timeline_id}::spec::{uuid.uuid4().hex[:8]}"
        )
        self._lock = threading.RLock()
        self._cap = self._fork_step
        self._graph_revisions: list[_GraphRevision] = []
        self._episodes: dict[str, _EpisodeEntry] = {}
        self._episode_order: list[str] = []
        self._deleted_episode_ids: set[str] = set()
        self._epistemics: list[_BeliefEntry] = []
        self._next_belief_id = 1_000_000_000
        self._next_belief_seq = 1
        self._next_revision_seq = 1
        self._voice: dict[str, _VoiceEntry] = {}
        self._commitments: list[CommitmentRecord] = []
        self._checkpoints: dict[int, StepCheckpoint] = {}
        self._metadata: dict[str, str] = {}
        self._metadata_deleted: set[str] = set()
        self._metadata_prefixes: list[str] = []
        self._write_ops: list[_WriteOp] = []
        self._metadata_ops: list[_MetadataOp] = []
        self._revision_version = 0
        self._transaction_stack: list[dict[str, Any]] = []
        self._promoted = False
        self._persisted = False
        self._discarded = False

        self.graph = _OverlayGraphRepo(self)
        self.epistemics = _OverlayEpistemicRepo(self)
        self.episodes = _OverlayEpisodeRepo(self)
        self.voice = _OverlayVoiceRepo(self)
        self.commitments = _OverlayCommitmentRepo(self)
        self.checkpoints = _OverlayCheckpointRepo(self)
        self.metadata = _OverlayMetadataRepo(self)
        self.timelines = _OverlayTimelineRepo(self)

    # --- Backend facade -------------------------------------------------

    @property
    def reindex(self):
        return None

    def close(self) -> None:
        """No-op: the overlay owns no storage resources and never closes its base."""

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            snapshot = self._snapshot()
            self._transaction_stack.append(snapshot)
            try:
                yield
            except BaseException:
                self._restore(self._transaction_stack.pop())
                raise
            else:
                self._transaction_stack.pop()

    # --- Snapshot/restore for transactions ------------------------------

    def _snapshot(self) -> dict[str, Any]:
        return {
            "cap": self._cap,
            "graph_revisions": list(self._graph_revisions),
            "episodes": dict(self._episodes),
            "episode_order": list(self._episode_order),
            "deleted_episode_ids": set(self._deleted_episode_ids),
            "epistemics": list(self._epistemics),
            "next_belief_id": self._next_belief_id,
            "next_belief_seq": self._next_belief_seq,
            "next_revision_seq": self._next_revision_seq,
            "voice": dict(self._voice),
            "commitments": list(self._commitments),
            "checkpoints": dict(self._checkpoints),
            "metadata": dict(self._metadata),
            "metadata_deleted": set(self._metadata_deleted),
            "metadata_prefixes": list(self._metadata_prefixes),
            "write_ops": list(self._write_ops),
            "metadata_ops": list(self._metadata_ops),
        }

    def _restore(self, snapshot: dict[str, Any]) -> None:
        self._cap = snapshot["cap"]
        self._graph_revisions = snapshot["graph_revisions"]
        self._episodes = snapshot["episodes"]
        self._episode_order = snapshot["episode_order"]
        self._deleted_episode_ids = snapshot["deleted_episode_ids"]
        self._epistemics = snapshot["epistemics"]
        self._next_belief_id = snapshot["next_belief_id"]
        self._next_belief_seq = snapshot["next_belief_seq"]
        self._next_revision_seq = snapshot["next_revision_seq"]
        self._voice = snapshot["voice"]
        self._commitments = snapshot["commitments"]
        self._checkpoints = snapshot["checkpoints"]
        self._metadata = snapshot["metadata"]
        self._metadata_deleted = snapshot["metadata_deleted"]
        self._metadata_prefixes = snapshot["metadata_prefixes"]
        self._write_ops = snapshot["write_ops"]
        self._metadata_ops = snapshot["metadata_ops"]

    # --- Cutoff helpers -------------------------------------------------

    @property
    def head_step(self) -> int:
        steps = {self._cap}
        steps.update(rev.step for rev in self._graph_revisions)
        steps.update(entry.record.step for entry in self._episodes.values())
        steps.update(entry.step for entry in self._epistemics)
        steps.update(entry.exemplar.step for entry in self._voice.values())
        steps.update(rec.step for rec in self._commitments)
        steps.update(self._checkpoints)
        return max(steps) if steps else self._cap

    def _cutoffs(self, cutoff: int | None) -> tuple[int, int]:
        effective = self.head_step if cutoff is None else int(cutoff)
        base_cutoff = min(effective, self._cap)
        return effective, base_cutoff

    def _record_write(self, op: _WriteOp) -> None:
        self._revision_version += 1
        self._write_ops.append(op)

    def revision_stamp(self, timeline_id: str) -> int:
        base_stamp = (
            self._base.revision_stamp(self._parent_timeline_id)
            if isinstance(self._base, RevisionStampedStore)
            else 0
        )
        return (self._revision_version << 32) ^ base_stamp

    def _record_metadata(self, op: _MetadataOp) -> None:
        self._metadata_ops.append(op)

    def _max_episode_seq(self, step: int) -> int:
        max_seq = 0
        base_cutoff = min(int(step), self._cap)
        for record in self._base.episodes.query(
            self._parent_timeline_id,
            cutoff_step=base_cutoff,
            query=EpisodeQuery(step_range=(int(step), int(step))),
        ):
            max_seq = max(max_seq, int(record.seq))
        for entry in self._episodes.values():
            if entry.record.step == int(step):
                max_seq = max(max_seq, int(entry.record.seq))
        return max_seq

    # --- Mutation step index capability ---------------------------------

    def list_mutation_steps(
        self,
        timeline_id: str,
        *,
        start_step: int,
        end_step: int,
    ) -> list[int]:
        if timeline_id != self.timeline_id:
            if isinstance(self._base, MutationStepIndex):
                return self._base.list_mutation_steps(
                    timeline_id, start_step=start_step, end_step=end_step
                )
            return []
        steps: set[int] = set()
        steps.update(rev.step for rev in self._graph_revisions)
        steps.update(entry.record.step for entry in self._episodes.values())
        steps.update(entry.step for entry in self._epistemics)
        steps.update(rec.step for rec in self._commitments)
        base_limit = min(int(end_step), self._cap)
        if base_limit >= start_step:
            if isinstance(self._base, MutationStepIndex):
                steps.update(
                    self._base.list_mutation_steps(
                        self._parent_timeline_id,
                        start_step=start_step,
                        end_step=base_limit,
                    )
                )
            else:
                steps.update(range(int(start_step), base_limit + 1))
        return sorted(
            step for step in steps if start_step <= step <= end_step
        )

    # --- Promotion / persistence ----------------------------------------

    def promote(self, *, force: bool = False) -> None:
        """Replays buffered speculative writes onto the parent timeline.

        When the overlay was forked before the parent head, promotion rolls the
        parent back to the fork step.  That rollback raises
        ``TimelineBranchConflictError`` if it would invalidate a child branch
        forked after the fork step unless ``force=True`` is passed explicitly.
        """
        with self._lock:
            if self._promoted:
                return
            if not self._write_ops and not self._metadata_ops:
                self._promoted = True
                return
            with self._base.transaction():
                if self._write_ops:
                    parent = self._base.timelines.get(self._parent_timeline_id)
                    if parent is None:
                        raise ValueError(
                            f"Parent timeline '{self._parent_timeline_id}' does not exist."
                        )
                    if self._cap < parent.head_step:
                        self._base.timelines.rollback_to(
                            self._parent_timeline_id, self._cap, force=force
                        )
                    for op in self._write_ops:
                        _apply_write_op(self._base, self._parent_timeline_id, op)
                for meta_op in self._metadata_ops:
                    _apply_metadata_op(self._base, meta_op)
            self._promoted = True
            self._write_ops.clear()
            self._metadata_ops.clear()

    def replay_plan(
        self,
    ) -> tuple[
        StorageBackend,
        str,
        int,
        list[_WriteOp],
        list[_MetadataOp],
    ]:
        """Returns the root base store/parent/fork plus combined operation log."""
        if isinstance(self._base, SpeculativeStoreOverlay):
            (
                root_store,
                root_parent,
                root_fork,
                base_ops,
                base_meta,
            ) = self._base.replay_plan()
            effective_fork = min(root_fork, self._cap)
            kept_ops = [
                op
                for op in base_ops
                if op.step is None or op.step <= self._cap
            ]
            return (
                root_store,
                root_parent,
                effective_fork,
                [*kept_ops, *self._write_ops],
                [*base_meta, *self._metadata_ops],
            )
        return (
            self._base,
            self._parent_timeline_id,
            self._cap,
            list(self._write_ops),
            list(self._metadata_ops),
        )

    def persist(
        self,
        timeline_id: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> TimelineInfo:
        """Materializes the overlay into a permanent child timeline."""
        root_store, root_parent, fork_step, ops, meta_ops = self.replay_plan()
        with root_store.transaction():
            info = root_store.timelines.create(
                timeline_id,
                parent_id=root_parent,
                fork_step=fork_step,
                metadata=metadata,
            )
            for op in ops:
                _apply_write_op(root_store, timeline_id, op)
            for meta_op in meta_ops:
                _apply_metadata_op(root_store, meta_op)
        self._persisted = True
        return info

    def discard(self) -> None:
        """Drops all buffered state without touching the parent store."""
        with self._lock:
            self._discarded = True
            self._graph_revisions.clear()
            self._episodes.clear()
            self._episode_order.clear()
            self._deleted_episode_ids.clear()
            self._epistemics.clear()
            self._voice.clear()
            self._commitments.clear()
            self._checkpoints.clear()
            self._metadata.clear()
            self._metadata_deleted.clear()
            self._metadata_prefixes.clear()
            self._write_ops.clear()
            self._metadata_ops.clear()
            self._revision_version += 1
            self._cap = self._fork_step

    # --- Graph helpers --------------------------------------------------

    def _latest_revision(
        self,
        record_type: str,
        subject_key: str,
        cutoff: int,
    ) -> _GraphRevision | None:
        candidates = [
            rev
            for rev in self._graph_revisions
            if rev.record_type == record_type
            and rev.subject_key == subject_key
            and rev.step <= cutoff
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda rev: (rev.step, rev.sequence))

    def _entity_from_revision(self, rev: _GraphRevision) -> EntityRecord:
        payload = rev.payload
        raw_inv = payload.get("_invalidated_by_predicates")
        inv_preds = tuple(str(x) for x in raw_inv) if isinstance(raw_inv, (list, tuple)) else ()
        raw_hl = payload.get("_salience_half_life")
        half_life = float(raw_hl) if isinstance(raw_hl, (int, float)) else None
        return EntityRecord(
            entity_id=rev.subject_key,
            kind=str(payload.get("kind", "character")),
            canonical_name=str(payload.get("canonical_name", rev.subject_key)),
            base_attributes=dict(payload.get("base_attributes", {})),
            state=dict(payload.get("state", {})),
            private_state=dict(payload.get("private_state", {})),
            valid_from_step=rev.step,
            valid_until_step=rev.valid_until_step,
            invalidated_by_predicates=inv_preds,
            salience_half_life=half_life,
            first_seen_step=rev.step,
            caused_by_episode_id=payload.get("caused_by_episode_id"),
            reason=payload.get("reason"),
            prior_state=None,
            prior_step=None,
            revision_count=1,
        )

    def _edge_from_revision(self, rev: _GraphRevision) -> DirectedEdgeRecord:
        payload = rev.payload
        raw_inv = payload.get("_invalidated_by_predicates")
        inv_preds = tuple(str(x) for x in raw_inv) if isinstance(raw_inv, (list, tuple)) else ()
        raw_hl = payload.get("_salience_half_life")
        half_life = float(raw_hl) if isinstance(raw_hl, (int, float)) else None
        return DirectedEdgeRecord(
            source_id=rev.source_id or "",
            target_id=rev.target_id or "",
            relation_type=rev.relation_type or "stance",
            state=dict(payload.get("state", {})),
            valid_from_step=rev.step,
            valid_until_step=rev.valid_until_step,
            invalidated_by_predicates=inv_preds,
            salience_half_life=half_life,
            first_seen_step=rev.step,
            caused_by_episode_id=payload.get("caused_by_episode_id"),
            reason=payload.get("reason"),
            prior_state=None,
            prior_step=None,
            revision_count=1,
        )

    def _alias_from_revision(self, rev: _GraphRevision) -> AliasRecord:
        payload = rev.payload
        return AliasRecord(
            alias=str(payload.get("alias", rev.subject_key)),
            entity_id=rev.source_id or "",
            kind=cast(Any, payload.get("kind", "epithet")),
            lang=payload.get("lang"),
            persona_name=payload.get("persona_name"),
            valid_from_step=rev.step,
        )

    def _base_tombstone_step(
        self,
        record_type: str,
        subject_key: str,
        cutoff: int,
    ) -> int | None:
        """Returns the latest base tombstone step at/before cutoff, if the last entry is one."""
        history = self._base.graph.get_history(
            self._parent_timeline_id,
            subject_key,
            record_type=record_type,
        )
        visible = [
            entry for entry in history if entry.valid_from_step <= cutoff
        ]
        if not visible:
            return None
        last = visible[-1]
        return last.valid_from_step if last.is_tombstone else None

    def _base_missing_suppresses(
        self,
        record_type: str,
        subject_key: str,
        *,
        base_cutoff: int,
        overlay_step: int,
    ) -> bool:
        """True when base has no active record because a later tombstone hides it."""
        tombstone_step = self._base_tombstone_step(
            record_type, subject_key, base_cutoff
        )
        return tombstone_step is not None and overlay_step <= tombstone_step

    def _get_entity(self, entity_id: str, cutoff: int | None) -> EntityRecord | None:
        effective, base_cutoff = self._cutoffs(cutoff)
        base_rec = self._base.graph.get_entity(
            self._parent_timeline_id, entity_id, cutoff_step=base_cutoff
        )
        rev = self._latest_revision("entity", entity_id, effective)
        if rev is None:
            return base_rec
        if base_rec is not None and base_rec.valid_from_step > rev.step:
            return base_rec
        if base_rec is None and self._base_missing_suppresses(
            "entity",
            entity_id,
            base_cutoff=base_cutoff,
            overlay_step=rev.step,
        ):
            return None
        if rev.is_tombstone:
            return None
        if rev.valid_until_step is not None and effective >= rev.valid_until_step:
            return None
        return self._entity_from_revision(rev)

    def _get_edge(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        cutoff: int | None,
    ) -> DirectedEdgeRecord | None:
        effective, base_cutoff = self._cutoffs(cutoff)
        base_rec = self._base.graph.get_edge(
            self._parent_timeline_id,
            source_id,
            target_id,
            relation_type=relation_type,
            cutoff_step=base_cutoff,
        )
        key = edge_subject_key(source_id, target_id, relation_type)
        rev = self._latest_revision("edge", key, effective)
        if rev is None:
            return base_rec
        if base_rec is not None and base_rec.valid_from_step > rev.step:
            return base_rec
        if base_rec is None and self._base_missing_suppresses(
            "edge",
            key,
            base_cutoff=base_cutoff,
            overlay_step=rev.step,
        ):
            return None
        if rev.is_tombstone:
            return None
        if rev.valid_until_step is not None and effective >= rev.valid_until_step:
            return None
        return self._edge_from_revision(rev)

    def _get_alias(
        self, entity_id: str, alias: str, cutoff: int | None
    ) -> AliasRecord | None:
        effective, base_cutoff = self._cutoffs(cutoff)
        key = alias_subject_key(entity_id, alias)
        base_rec: AliasRecord | None = None
        for candidate in self._base.graph.get_all_aliases(
            self._parent_timeline_id, base_cutoff
        ):
            if alias_subject_key(candidate.entity_id, candidate.alias) == key:
                base_rec = candidate
                break
        rev = self._latest_revision("alias", key, effective)
        if rev is None:
            return base_rec
        if base_rec is not None and base_rec.valid_from_step > rev.step:
            return base_rec
        if base_rec is None and self._base_missing_suppresses(
            "alias",
            key,
            base_cutoff=base_cutoff,
            overlay_step=rev.step,
        ):
            return None
        if rev.is_tombstone:
            return None
        return self._alias_from_revision(rev)

    def _build_active_state(
        self,
        cutoff: int | None,
        *,
        edge_types: Sequence[str] | None = None,
        include_edges: bool = True,
    ) -> tuple[list[EntityRecord], list[AliasRecord], list[DirectedEdgeRecord]]:
        effective, base_cutoff = self._cutoffs(cutoff)
        entities, aliases, edges = self._base.graph.get_active_state(
            self._parent_timeline_id,
            base_cutoff,
            edge_types=edge_types,
            include_edges=include_edges,
        )
        latest: dict[tuple[str, str], _GraphRevision] = {}
        for rev in sorted(
            self._graph_revisions, key=lambda item: (item.step, item.sequence)
        ):
            if rev.step > effective:
                continue
            latest[(rev.record_type, rev.subject_key)] = rev

        entity_map: dict[str, EntityRecord] = {
            ent.entity_id: ent for ent in entities
        }
        alias_map: dict[str, AliasRecord] = {
            alias_subject_key(alias.entity_id, alias.alias): alias
            for alias in aliases
        }
        edge_map: dict[str, DirectedEdgeRecord] = {
            edge_subject_key(edge.source_id, edge.target_id, edge.relation_type): edge
            for edge in edges
        }

        allowed_edges = set(edge_types) if edge_types is not None else None

        for (record_type, subject_key), rev in latest.items():
            if record_type == "entity":
                base_rec = entity_map.get(subject_key)
                if base_rec is not None and base_rec.valid_from_step > rev.step:
                    continue
                if base_rec is None and self._base_missing_suppresses(
                    "entity",
                    subject_key,
                    base_cutoff=base_cutoff,
                    overlay_step=rev.step,
                ):
                    continue
                if rev.is_tombstone or rev.valid_until_step is not None and effective >= rev.valid_until_step:
                    entity_map.pop(subject_key, None)
                else:
                    entity_map[subject_key] = self._entity_from_revision(rev)
            elif record_type == "alias":
                base_alias = alias_map.get(subject_key)
                if base_alias is not None and base_alias.valid_from_step > rev.step:
                    continue
                if base_alias is None and self._base_missing_suppresses(
                    "alias",
                    subject_key,
                    base_cutoff=base_cutoff,
                    overlay_step=rev.step,
                ):
                    continue
                if rev.is_tombstone:
                    alias_map.pop(subject_key, None)
                else:
                    alias_map[subject_key] = self._alias_from_revision(rev)
            elif record_type == "edge" and include_edges:
                base_edge = edge_map.get(subject_key)
                if base_edge is not None and base_edge.valid_from_step > rev.step:
                    continue
                if base_edge is None and self._base_missing_suppresses(
                    "edge",
                    subject_key,
                    base_cutoff=base_cutoff,
                    overlay_step=rev.step,
                ):
                    continue
                if rev.is_tombstone or rev.valid_until_step is not None and effective >= rev.valid_until_step:
                    edge_map.pop(subject_key, None)
                else:
                    overlay_edge = self._edge_from_revision(rev)
                    if allowed_edges is None or overlay_edge.relation_type in allowed_edges:
                        edge_map[subject_key] = overlay_edge

        return (
            list(entity_map.values()),
            list(alias_map.values()),
            list(edge_map.values()),
        )

    def _apply_entity_delta(
        self, delta: Any, *, step: int, add_revision
    ) -> None:
        if delta.remove:
            add_revision(
                record_type="entity",
                subject_key=delta.entity_id,
                relation_type=None,
                source_id=delta.entity_id,
                target_id=None,
                is_tombstone=True,
                payload=dict(getattr(delta, "tombstone_payload", None) or {}),
            )
            return

        active = self._get_entity(delta.entity_id, step)
        base_attrs = (
            {}
            if getattr(delta, "replace_base_attributes", False)
            else (dict(active.base_attributes) if active else {})
        )
        base_attrs.update(delta.base_attributes)

        if getattr(delta, "replace_state", False) or not delta.merge_state:
            current_state: dict[str, Any] = {}
            current_private: dict[str, Any] = {}
        else:
            current_state = dict(active.state) if active else {}
            current_private = dict(active.private_state) if active else {}
        current_state.update(delta.state)
        current_state = {key: value for key, value in current_state.items() if value is not None}
        current_private.update(delta.private_state)
        current_private = {
            key: value for key, value in current_private.items() if value is not None
        }

        canonical_name = delta.canonical_name or (
            active.canonical_name if active else delta.entity_id
        )
        kind = delta.kind or (active.kind if active else "character")

        has_state_mutation = bool(
            delta.state
            or delta.private_state
            or not delta.merge_state
            or getattr(delta, "replace_state", False)
        )
        caused_by = delta.caused_by_episode_id
        if caused_by is None and active and delta.merge_state and not has_state_mutation:
            caused_by = active.caused_by_episode_id
        reason = delta.reason
        if reason is None and active and delta.merge_state and not has_state_mutation:
            reason = active.reason

        inv_preds = tuple(str(x) for x in getattr(delta, "invalidated_by_predicates", ()))
        half_life = getattr(delta, "salience_half_life", None)
        valid_until = getattr(delta, "valid_until_step", None)
        if active is not None:
            if not inv_preds and delta.merge_state and not getattr(delta, "replace_state", False):
                inv_preds = active.invalidated_by_predicates
            if half_life is None and delta.merge_state and not getattr(delta, "replace_state", False):
                half_life = active.salience_half_life
            if valid_until is None and delta.merge_state and not getattr(delta, "replace_state", False):
                valid_until = active.valid_until_step

        is_noop = (
            active is not None
            and kind == active.kind
            and canonical_name == active.canonical_name
            and base_attrs == active.base_attributes
            and current_state == active.state
            and current_private == active.private_state
            and valid_until == active.valid_until_step
            and inv_preds == active.invalidated_by_predicates
            and half_life == active.salience_half_life
        )
        if not is_noop:
            payload: dict[str, Any] = {
                "kind": kind,
                "canonical_name": canonical_name,
                "base_attributes": base_attrs,
                "state": current_state,
                "private_state": current_private,
            }
            if caused_by is not None:
                payload["caused_by_episode_id"] = caused_by
            if reason is not None:
                payload["reason"] = reason
            if inv_preds:
                payload["_invalidated_by_predicates"] = list(inv_preds)
            if half_life is not None:
                payload["_salience_half_life"] = float(half_life)
            add_revision(
                record_type="entity",
                subject_key=delta.entity_id,
                relation_type=None,
                source_id=delta.entity_id,
                target_id=None,
                is_tombstone=False,
                payload=payload,
                valid_until_step=valid_until,
            )

        for raw_alias in delta.add_aliases:
            self._insert_alias_revision(
                delta.entity_id, raw_alias, step=step, add_revision=add_revision
            )
        for alias_text in delta.remove_aliases:
            alias_key = alias_subject_key(delta.entity_id, str(alias_text))
            add_revision(
                record_type="alias",
                subject_key=alias_key,
                relation_type=None,
                source_id=delta.entity_id,
                target_id=None,
                is_tombstone=True,
                payload={},
            )

    def _insert_alias_revision(
        self,
        entity_id: str,
        alias: str | AliasInput,
        *,
        step: int,
        add_revision,
    ) -> None:
        if isinstance(alias, AliasInput):
            alias_text = alias.alias.strip()
            target_entity_id = alias.entity_id or entity_id
            payload: dict[str, Any] = {
                "alias": alias_text,
                "kind": alias.kind,
            }
            if alias.lang is not None and alias.lang.strip():
                payload["lang"] = alias.lang.strip().lower()
            if alias.persona_name is not None:
                payload["persona_name"] = alias.persona_name
        else:
            alias_text = str(alias).strip()
            target_entity_id = entity_id
            payload = {"alias": alias_text, "kind": "epithet"}
        if not alias_text:
            return
        existing = self._get_alias(target_entity_id, alias_text, step)
        if existing is not None:
            if existing.kind == "disguise" and payload.get("kind") == "epithet":
                return
            existing_payload: dict[str, Any] = {
                "alias": existing.alias,
                "kind": existing.kind,
            }
            if existing.lang is not None:
                existing_payload["lang"] = existing.lang
            if existing.persona_name is not None:
                existing_payload["persona_name"] = existing.persona_name
            if existing_payload == payload:
                return
        add_revision(
            record_type="alias",
            subject_key=alias_subject_key(target_entity_id, alias_text),
            relation_type=None,
            source_id=target_entity_id,
            target_id=None,
            is_tombstone=False,
            payload=payload,
        )

    def _apply_edge_delta(
        self, delta: Any, *, step: int, add_revision
    ) -> None:
        subject_key = edge_subject_key(
            delta.source_id, delta.target_id, delta.relation_type
        )
        if delta.remove:
            add_revision(
                record_type="edge",
                subject_key=subject_key,
                relation_type=delta.relation_type,
                source_id=delta.source_id,
                target_id=delta.target_id,
                is_tombstone=True,
                payload={},
            )
            return
        active_edge = self._get_edge(
            delta.source_id, delta.target_id, delta.relation_type, step
        )
        edge_state = (
            dict(active_edge.state) if (active_edge and delta.merge) else {}
        )
        edge_state.update(delta.state)
        edge_state = {key: value for key, value in edge_state.items() if value is not None}

        has_edge_mutation = bool(delta.state or not delta.merge)
        caused_by = delta.caused_by_episode_id
        if caused_by is None and active_edge and delta.merge and not has_edge_mutation:
            caused_by = active_edge.caused_by_episode_id
        reason = delta.reason
        if reason is None and active_edge and delta.merge and not has_edge_mutation:
            reason = active_edge.reason

        inv_preds = tuple(str(x) for x in getattr(delta, "invalidated_by_predicates", ()))
        half_life = getattr(delta, "salience_half_life", None)
        valid_until = getattr(delta, "valid_until_step", None)
        if active_edge is not None and delta.merge:
            if not inv_preds:
                inv_preds = active_edge.invalidated_by_predicates
            if half_life is None:
                half_life = active_edge.salience_half_life
            if valid_until is None:
                valid_until = active_edge.valid_until_step

        if (
            active_edge is not None
            and edge_state == active_edge.state
            and valid_until == active_edge.valid_until_step
            and inv_preds == active_edge.invalidated_by_predicates
            and half_life == active_edge.salience_half_life
        ):
            return
        payload: dict[str, Any] = {"state": edge_state}
        if caused_by is not None:
            payload["caused_by_episode_id"] = caused_by
        if reason is not None:
            payload["reason"] = reason
        if inv_preds:
            payload["_invalidated_by_predicates"] = list(inv_preds)
        if half_life is not None:
            payload["_salience_half_life"] = float(half_life)
        add_revision(
            record_type="edge",
            subject_key=subject_key,
            relation_type=delta.relation_type,
            source_id=delta.source_id,
            target_id=delta.target_id,
            is_tombstone=False,
            payload=payload,
            valid_until_step=valid_until,
        )


class _OverlayGraphRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

    def get_entity(
        self,
        timeline_id: str,
        entity_id: str,
        *,
        cutoff_step: int,
    ) -> EntityRecord | None:
        if not self._own(timeline_id):
            return self._o._base.graph.get_entity(
                timeline_id, entity_id, cutoff_step=cutoff_step
            )
        return self._o._get_entity(entity_id, cutoff_step)

    def get_edge(
        self,
        timeline_id: str,
        source_id: str,
        target_id: str,
        *,
        relation_type: str = "stance",
        cutoff_step: int,
    ) -> DirectedEdgeRecord | None:
        if not self._own(timeline_id):
            return self._o._base.graph.get_edge(
                timeline_id,
                source_id,
                target_id,
                relation_type=relation_type,
                cutoff_step=cutoff_step,
            )
        return self._o._get_edge(
            source_id, target_id, relation_type, cutoff_step
        )

    def get_edges_between(
        self,
        timeline_id: str,
        source_id: str,
        target_id: str,
        *,
        cutoff_step: int,
    ) -> list[DirectedEdgeRecord]:
        if not self._own(timeline_id):
            return self._o._base.graph.get_edges_between(
                timeline_id, source_id, target_id, cutoff_step=cutoff_step
            )
        _entities, _aliases, edges = self._o._build_active_state(
            cutoff_step, include_edges=True
        )
        return [
            edge
            for edge in edges
            if edge.source_id == source_id and edge.target_id == target_id
        ]

    def get_all_entities(
        self, timeline_id: str, cutoff_step: int | None
    ) -> list[EntityRecord]:
        if not self._own(timeline_id):
            return self._o._base.graph.get_all_entities(timeline_id, cutoff_step)
        entities, _aliases, _edges = self._o._build_active_state(
            cutoff_step, include_edges=False
        )
        return entities

    def get_all_edges(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        *,
        relation_type: str | None = None,
    ) -> list[DirectedEdgeRecord]:
        if not self._own(timeline_id):
            return self._o._base.graph.get_all_edges(
                timeline_id, cutoff_step, relation_type=relation_type
            )
        _entities, _aliases, edges = self._o._build_active_state(
            cutoff_step, include_edges=True
        )
        if relation_type is None:
            return edges
        return [edge for edge in edges if edge.relation_type == relation_type]

    def get_all_aliases(
        self, timeline_id: str, cutoff_step: int | None
    ) -> list[AliasRecord]:
        if not self._own(timeline_id):
            return self._o._base.graph.get_all_aliases(timeline_id, cutoff_step)
        _entities, aliases, _edges = self._o._build_active_state(
            cutoff_step, include_edges=False
        )
        return aliases

    def get_active_state(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        *,
        edge_types: Sequence[str] | None = None,
        include_edges: bool = True,
    ) -> tuple[list[EntityRecord], list[AliasRecord], list[DirectedEdgeRecord]]:
        if not self._own(timeline_id):
            return self._o._base.graph.get_active_state(
                timeline_id,
                cutoff_step,
                edge_types=edge_types,
                include_edges=include_edges,
            )
        return self._o._build_active_state(
            cutoff_step,
            edge_types=edge_types,
            include_edges=include_edges,
        )

    def apply_patch(self, timeline_id: str, step: int, patch: GraphPatch) -> None:
        if not self._own(timeline_id):
            self._o._base.graph.apply_patch(timeline_id, step, patch)
            return
        if patch.is_empty:
            return
        overlay = self._o

        def add_revision(
            *,
            record_type: str,
            subject_key: str,
            relation_type: str | None,
            source_id: str | None,
            target_id: str | None,
            is_tombstone: bool,
            payload: dict[str, Any],
            valid_until_step: int | None = None,
        ) -> None:
            overlay._next_revision_seq += 1
            overlay._graph_revisions.append(
                _GraphRevision(
                    sequence=overlay._next_revision_seq,
                    step=int(step),
                    record_type=record_type,
                    subject_key=subject_key,
                    relation_type=relation_type,
                    source_id=source_id,
                    target_id=target_id,
                    is_tombstone=is_tombstone,
                    payload=payload,
                    valid_until_step=valid_until_step,
                )
            )

        for entity_delta in patch.entities:
            overlay._apply_entity_delta(
                entity_delta, step=int(step), add_revision=add_revision
            )
        for edge_delta in patch.edges:
            overlay._apply_edge_delta(
                edge_delta, step=int(step), add_revision=add_revision
            )
        overlay._record_write(_WriteOp("apply_patch", int(step), patch))

    def get_history(
        self,
        timeline_id: str,
        subject_key: str,
        *,
        record_type: str | None = None,
    ) -> list[HistoryEntry]:
        if not self._own(timeline_id):
            return self._o._base.graph.get_history(
                timeline_id, subject_key, record_type=record_type
            )
        base_entries = self._o._base.graph.get_history(
            self._o._parent_timeline_id, subject_key, record_type=record_type
        )
        # Overlay entries take precedence over base entries at the same step.
        by_step: dict[int, HistoryEntry] = {}
        for entry in base_entries:
            by_step[entry.valid_from_step] = entry
        seq = 0
        for rev in self._o._graph_revisions:
            if rev.subject_key != subject_key:
                continue
            if record_type is not None and rev.record_type != record_type:
                continue
            seq -= 1
            by_step[rev.step] = HistoryEntry(
                revision_id=seq,
                timeline_id=self._o.timeline_id,
                record_type=rev.record_type,
                valid_from_step=rev.step,
                valid_to_step=None,
                is_tombstone=rev.is_tombstone,
                payload=dict(rev.payload),
            )
        ordered = sorted(by_step.values(), key=lambda entry: entry.valid_from_step)
        result: list[HistoryEntry] = []
        for index, entry in enumerate(ordered):
            next_step = (
                ordered[index + 1].valid_from_step
                if index + 1 < len(ordered)
                else None
            )
            valid_to = entry.valid_from_step
            if not entry.is_tombstone and next_step is not None:
                valid_to = next_step - 1
            result.append(
                replace(entry, valid_to_step=valid_to)
            )
        return result


class _OverlayEpistemicRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

    def _matches_query(
        self,
        entry: _BeliefEntry,
        query_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] | None,
        target_keys: Sequence[str] | None,
    ) -> bool:
        if not query_chain:
            return False
        if target_types is not None and entry.target_type not in set(target_types):
            return False
        if target_keys is not None and entry.target_key not in set(target_keys):
            return False
        if entry.scope == "public":
            return True
        if entry.scope == "chain":
            return canonical_observer_chain(entry.observer_chain) == canonical_observer_chain(
                query_chain
            )
        if entry.scope == "group":
            agents = set(query_chain)
            return agents.issubset(set(entry.group_members))
        return False

    def _row_from_entry(self, entry: _BeliefEntry) -> BeliefRow:
        return BeliefRow(
            id=entry.id,
            timeline_id=self._o.timeline_id,
            step=entry.step,
            scope=entry.scope,  # type: ignore[arg-type]
            observer_chain=list(entry.observer_chain),
            belief_order=entry.belief_order,
            target_type=entry.target_type,
            target_key=entry.target_key,
            status=entry.status,  # type: ignore[arg-type]
            source=entry.source,  # type: ignore[arg-type]
            representation=entry.representation,  # type: ignore[arg-type]
            as_of_step=entry.as_of_step,
            believed_payload=(
                dict(entry.believed_payload)
                if entry.believed_payload is not None
                else None
            ),
            is_deceptive=entry.is_deceptive,
            believed_embedding=entry.believed_embedding,
            metadata=dict(entry.metadata),
        )

    def record_updates(
        self,
        timeline_id: str,
        step: int,
        updates: Sequence[EpistemicUpdate],
        *,
        embeddings: Mapping[int, bytes] | None = None,
    ) -> list[int]:
        if not self._own(timeline_id):
            return self._o._base.epistemics.record_updates(
                timeline_id, step, updates, embeddings=embeddings
            )
        if not updates:
            return []
        overlay = self._o
        ids: list[int] = []
        for index, update in enumerate(updates):
            overlay._next_belief_seq += 1
            overlay._next_belief_id += 1
            belief_id = overlay._next_belief_id
            ids.append(belief_id)
            observer_chain = list(update.observer_chain)
            overlay._epistemics.append(
                _BeliefEntry(
                    sequence=overlay._next_belief_seq,
                    id=belief_id,
                    step=int(step),
                    scope=update.scope,
                    observer_chain=observer_chain,
                    belief_order=(
                        len(observer_chain) if update.scope == "chain" else 0
                    ),
                    target_type=update.target_type,
                    target_key=update.target_key,
                    status=update.status,
                    source=update.source,
                    representation=update.representation,
                    as_of_step=update.as_of_step,
                    believed_payload=(
                        dict(update.believed_payload)
                        if update.believed_payload is not None
                        else None
                    ),
                    is_deceptive=update.is_deceptive,
                    believed_embedding=(embeddings or {}).get(index, b""),
                    metadata=dict(update.metadata),
                    group_members=list(update.group_members),
                )
            )
        overlay._record_write(
            _WriteOp(
                "epistemic_updates",
                int(step),
                (int(step), list(updates), dict(embeddings or {})),
            )
        )
        return ids

    def get_active_beliefs(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] | None = None,
        target_keys: Sequence[str] | None = None,
        include_inactive: bool = False,
    ) -> list[BeliefRow]:
        if not self._own(timeline_id):
            return self._o._base.epistemics.get_active_beliefs(
                timeline_id,
                cutoff_step,
                observer_chain,
                target_types=target_types,
                target_keys=target_keys,
                include_inactive=include_inactive,
            )
        query_chain = [
            part.strip()
            for part in observer_chain
            if isinstance(part, str) and part.strip()
        ]
        if not query_chain:
            return []
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        base_rows = self._o._base.epistemics.get_active_beliefs(
            self._o._parent_timeline_id,
            base_cutoff,
            query_chain,
            target_types=target_types,
            target_keys=target_keys,
            include_inactive=True,
        )
        chosen: dict[tuple[str, str], tuple[tuple[int, int, int], BeliefRow]] = {}
        for row in base_rows:
            if (
                row.target_type == "episode"
                and row.target_key in self._o._deleted_episode_ids
            ):
                continue
            chosen[(row.target_type, row.target_key)] = (
                (row.step, 0, 0),
                row,
            )
        for entry in self._o._epistemics:
            if entry.step > effective:
                continue
            if (
                entry.target_type == "episode"
                and entry.target_key in self._o._deleted_episode_ids
            ):
                continue
            if not self._matches_query(
                entry,
                query_chain,
                target_types=target_types,
                target_keys=target_keys,
            ):
                continue
            key = (entry.target_type, entry.target_key)
            score = (entry.step, 1, entry.sequence)
            existing = chosen.get(key)
            if existing is None or score >= existing[0]:
                chosen[key] = (score, self._row_from_entry(entry))
        rows = [row for _, row in chosen.values()]
        if not include_inactive:
            rows = [row for row in rows if row.status == "active"]
        rows.sort(key=lambda row: (row.target_type, row.target_key))
        return rows

    def get_known_episode_beliefs(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_filter: ObserverFilter,
        *,
        episode_ids: Sequence[str] | None = None,
    ) -> dict[str, list[BeliefRow]]:
        if not self._own(timeline_id):
            return self._o._base.epistemics.get_known_episode_beliefs(
                timeline_id,
                cutoff_step,
                observer_filter,
                episode_ids=episode_ids,
            )
        clean_chains = [list(chain) for chain in observer_filter.observer_chains]
        if not clean_chains:
            return {}
        if episode_ids is not None and len(episode_ids) == 0:
            return {}
        by_episode: dict[str, list[BeliefRow]] = {}
        per_chain_hits: list[set[str]] = []
        for chain in clean_chains:
            beliefs = self.get_active_beliefs(
                timeline_id,
                cutoff_step,
                chain,
                target_types=("episode",),
                target_keys=episode_ids,
            )
            hits: set[str] = set()
            for belief in beliefs:
                episode_id = belief.target_key
                hits.add(episode_id)
                by_episode.setdefault(episode_id, []).append(
                    replace(belief, queried_chain=list(chain))
                )
            per_chain_hits.append(hits)
        if observer_filter.mode == "all":
            common = set.intersection(*per_chain_hits) if per_chain_hits else set()
            return {
                episode_id: by_episode[episode_id]
                for episode_id in sorted(common)
                if episode_id in by_episode
            }
        return by_episode

    def get_target_observers(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        target_type: TargetType,
        target_key: str,
    ) -> TargetObserversRow:
        if not self._own(timeline_id):
            return self._o._base.epistemics.get_target_observers(
                timeline_id, cutoff_step, target_type, target_key
            )
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        base_row = self._o._base.epistemics.get_target_observers(
            self._o._parent_timeline_id, base_cutoff, target_type, target_key
        )
        related = sorted(
            (
                entry
                for entry in self._o._epistemics
                if entry.target_type == target_type
                and entry.target_key == target_key
                and entry.step <= effective
            ),
            key=lambda entry: (entry.step, entry.sequence),
        )
        if not related:
            return base_row
        observers = set(base_row.observers)
        observer_sources = dict(base_row.observer_sources)
        deceived = set(base_row.deceived_observers)
        forgotten = set(base_row.forgotten_observers)
        suppressed = set(base_row.suppressed_observers)
        is_public = base_row.is_public
        public_source = base_row.public_source
        has_divergent = base_row.has_divergent_belief

        def apply_observer(
            member: str, status: str, deceptive: bool, source: str
        ) -> None:
            if status == "active":
                forgotten.discard(member)
                suppressed.discard(member)
                observers.add(member)
                if deceptive:
                    deceived.add(member)
                    observer_sources.pop(member, None)
                else:
                    deceived.discard(member)
                    previous = observer_sources.get(member)
                    if not (previous == "perception" and not deceptive):
                        observer_sources[member] = source  # type: ignore[assignment]
            elif status == "forgotten":
                observers.discard(member)
                deceived.discard(member)
                observer_sources.pop(member, None)
                forgotten.add(member)
                suppressed.discard(member)
            elif status == "suppressed":
                observers.discard(member)
                deceived.discard(member)
                observer_sources.pop(member, None)
                suppressed.add(member)
                forgotten.discard(member)

        for entry in related:
            if entry.scope == "public":
                is_public = entry.status == "active"
                public_source = (
                    entry.source if entry.status == "active" else None  # type: ignore[assignment]
                )
                if entry.status == "active" and entry.is_deceptive:
                    has_divergent = True
            elif entry.scope == "group":
                for member in set(entry.group_members):
                    apply_observer(
                        member, entry.status, entry.is_deceptive, entry.source
                    )
            else:
                if len(entry.observer_chain) == 1:
                    apply_observer(
                        entry.observer_chain[0],
                        entry.status,
                        entry.is_deceptive,
                        entry.source,
                    )
                if entry.status == "active" and (
                    entry.is_deceptive
                    or entry.believed_payload is not None
                    or entry.belief_order >= 2
                ):
                    has_divergent = True
        return TargetObserversRow(
            is_public=is_public,
            public_source=public_source,
            observers=observers,
            observer_sources=observer_sources,
            deceived_observers=deceived,
            forgotten_observers=forgotten,
            suppressed_observers=suppressed,
            has_divergent_belief=has_divergent,
        )

    def list_observer_chains(
        self,
        timeline_id: str,
        cutoff_step: int | None,
    ) -> list[list[str]]:
        if not self._own(timeline_id):
            return self._o._base.epistemics.list_observer_chains(
                timeline_id, cutoff_step
            )
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        chains: set[tuple[str, ...]] = {
            tuple(chain)
            for chain in self._o._base.epistemics.list_observer_chains(
                self._o._parent_timeline_id, base_cutoff
            )
            if chain
        }
        for entry in self._o._epistemics:
            if entry.step > effective or entry.status != "active":
                continue
            if not (
                entry.belief_order >= 2
                or entry.target_type != "episode"
                or entry.is_deceptive
                or entry.believed_payload is not None
            ):
                continue
            if entry.scope == "chain" and entry.observer_chain:
                chains.add(tuple(entry.observer_chain))
            elif entry.scope == "group":
                for member in entry.group_members:
                    chains.add((member,))
        return [
            list(chain)
            for chain in sorted(chains, key=lambda chain: (len(chain), chain))
        ]

    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int:
        if not self._own(timeline_id):
            return self._o._base.epistemics.migrate_entity(
                timeline_id,
                duplicate_id,
                canonical_id,
                step=step,
                dry_run=dry_run,
            )
        return 0


class _OverlayEpisodeRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

    def insert(
        self,
        timeline_id: str,
        episodes: Sequence[tuple[EpisodeRecord, bytes]],
    ) -> list[EpisodeRecord]:
        if not self._own(timeline_id):
            return self._o._base.episodes.insert(timeline_id, episodes)
        if not episodes:
            return []
        overlay = self._o
        stored: list[EpisodeRecord] = []
        stored_pairs: list[tuple[EpisodeRecord, bytes]] = []
        for episode, embedding in episodes:
            episode_id = episode.episode_id or (
                f"ep_{episode.step}_{uuid.uuid4().hex[:8]}"
            )
            existing_overlay = overlay._episodes.get(episode_id)
            existing_base = overlay._base.episodes.get(
                overlay._parent_timeline_id,
                episode_id,
                cutoff_step=min(episode.step, overlay._cap),
            )
            existing = (
                existing_overlay.record
                if existing_overlay is not None
                else existing_base
            )
            if episode.seq > 0:
                seq = int(episode.seq)
            elif existing is not None and existing.seq > 0:
                seq = int(existing.seq)
            else:
                seq = overlay._max_episode_seq(episode.step) + 1
            record = episode.model_copy(
                update={
                    "episode_id": episode_id,
                    "timeline_id": overlay.timeline_id,
                    "seq": seq,
                }
            )
            overlay._episodes[episode_id] = _EpisodeEntry(
                record=record, embedding=bytes(embedding)
            )
            if episode_id not in overlay._episode_order:
                overlay._episode_order.append(episode_id)
            overlay._deleted_episode_ids.discard(episode_id)
            stored.append(record)
            stored_pairs.append((record, bytes(embedding)))
        overlay._record_write(
            _WriteOp("episodes_insert", None, stored_pairs)
        )
        return stored

    def delete(self, timeline_id: str, episode_ids: Sequence[str]) -> int:
        if not self._own(timeline_id):
            return self._o._base.episodes.delete(timeline_id, episode_ids)
        ids = [episode_id for episode_id in episode_ids if episode_id]
        if not ids:
            return 0
        overlay = self._o
        removed = 0
        for episode_id in ids:
            if overlay._episodes.pop(episode_id, None) is not None:
                removed += 1
            if episode_id in overlay._episode_order:
                overlay._episode_order.remove(episode_id)
            overlay._deleted_episode_ids.add(episode_id)
        overlay._record_write(_WriteOp("episodes_delete", None, ids))
        return removed

    def _visible_episode_ids(
        self,
        cutoff: int,
        observer_filter: ObserverFilter | None,
        candidate_ids: Sequence[str],
    ) -> set[str] | None:
        if observer_filter is None or not observer_filter.observer_chains:
            return None
        beliefs = self._o.epistemics.get_known_episode_beliefs(
            self._o.timeline_id,
            cutoff,
            observer_filter,
            episode_ids=candidate_ids,
        )
        return set(beliefs.keys())

    def _fetch_candidates(
        self,
        cutoff: int | None,
        query: EpisodeQuery,
    ) -> list[tuple[EpisodeRecord, bytes]]:
        overlay = self._o
        effective, base_cutoff = overlay._cutoffs(cutoff)
        base_items = overlay._base.episodes.get_lineage_candidates(
            overlay._parent_timeline_id,
            base_cutoff,
            EpisodeQuery(episode_ids=query.episode_ids),
        )
        items: dict[str, tuple[EpisodeRecord, bytes]] = {}
        for record, embedding in base_items:
            if record.episode_id in overlay._deleted_episode_ids:
                continue
            if record.episode_id in overlay._episodes:
                continue
            items[record.episode_id] = (record, embedding)
        for episode_id, entry in overlay._episodes.items():
            if entry.record.step > effective:
                continue
            if episode_id in overlay._deleted_episode_ids:
                continue
            if query.episode_ids is not None and episode_id not in set(
                query.episode_ids
            ):
                continue
            items[episode_id] = (entry.record, entry.embedding)

        if query.episode_ids is not None:
            requested = set(query.episode_ids)
            items = {
                episode_id: pair
                for episode_id, pair in items.items()
                if episode_id in requested
            }
        candidates = list(items.values())

        visible = self._visible_episode_ids(
            effective,
            query.observer_filter,
            [record.episode_id for record, _ in candidates],
        )
        if visible is not None:
            candidates = [
                pair for pair in candidates if pair[0].episode_id in visible
            ]

        if query.limit is None:
            candidates.sort(
                key=lambda pair: (pair[0].step, pair[0].seq),
                reverse=True,
            )
            return candidates

        cue_ids = set(query.cue_entity_ids)
        pinned_ids = set(query.pinned_episode_ids)
        tokens = [token for token in query.query_text.lower().split() if token]

        def _cue_match(record: EpisodeRecord) -> bool:
            if not cue_ids:
                return False
            if record.location_id in cue_ids:
                return True
            if any(participant in cue_ids for participant in record.participants):
                return True
            return any(witness in cue_ids for witness in record.witnesses)

        def _text_match(record: EpisodeRecord) -> bool:
            if not tokens:
                return False
            summary = record.summary.lower()
            return any(token in summary for token in tokens)

        candidates.sort(
            key=lambda pair: (
                1 if pair[0].episode_id in pinned_ids else 0,
                (1 if _cue_match(pair[0]) else 0) + (1 if _text_match(pair[0]) else 0),
                pair[0].salience,
                pair[0].step,
                pair[0].seq,
            ),
            reverse=True,
        )
        return candidates[: max(1, int(query.limit))]

    def get_lineage_candidates(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        query: EpisodeQuery | None = None,
    ) -> list[tuple[EpisodeRecord, bytes]]:
        if not self._own(timeline_id):
            return self._o._base.episodes.get_lineage_candidates(
                timeline_id, cutoff_step, query
            )
        q = query if query is not None else EpisodeQuery()
        if q.episode_ids is not None and len(q.episode_ids) == 0:
            return []
        return self._fetch_candidates(cutoff_step, q)

    def get(
        self,
        timeline_id: str,
        episode_id: str,
        *,
        cutoff_step: int | None = None,
    ) -> EpisodeRecord | None:
        if not self._own(timeline_id):
            return self._o._base.episodes.get(
                timeline_id, episode_id, cutoff_step=cutoff_step
            )
        items = self._fetch_candidates(
            cutoff_step, EpisodeQuery(episode_ids=(episode_id,))
        )
        if not items:
            return None
        return max(items, key=lambda pair: (pair[0].step, pair[0].seq))[0]

    def query(
        self,
        timeline_id: str,
        *,
        cutoff_step: int | None = None,
        query: EpisodeQuery | None = None,
    ) -> list[EpisodeRecord]:
        if not self._own(timeline_id):
            return self._o._base.episodes.query(
                timeline_id, cutoff_step=cutoff_step, query=query
            )
        q = query if query is not None else EpisodeQuery()
        items = self._fetch_candidates(cutoff_step, q)
        part_set = set(q.participants)
        results: list[EpisodeRecord] = []
        for record, _ in items:
            if record.salience < q.min_salience:
                continue
            if q.predicate is not None and record.predicate != q.predicate:
                continue
            if q.location_id is not None and record.location_id != q.location_id:
                continue
            if q.step_range is not None and not (
                q.step_range[0] <= record.step <= q.step_range[1]
            ):
                continue
            if part_set:
                entities = set(record.participants) | set(record.witnesses)
                if q.match_all_participants:
                    if not part_set.issubset(entities):
                        continue
                elif not (part_set & entities):
                    continue
            results.append(record)
        results.sort(
            key=lambda record: (record.step, record.seq, record.episode_id)
        )
        return results

    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int:
        if not self._own(timeline_id):
            return self._o._base.episodes.migrate_entity(
                timeline_id,
                duplicate_id,
                canonical_id,
                step=step,
                dry_run=dry_run,
            )
        return 0


class _OverlayVoiceRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

    def insert(
        self,
        timeline_id: str,
        exemplars: Sequence[tuple[VoiceExemplar, bytes]],
    ) -> None:
        if not self._own(timeline_id):
            self._o._base.voice.insert(timeline_id, exemplars)
            return
        overlay = self._o
        stored_pairs: list[tuple[VoiceExemplar, bytes]] = []
        for exemplar, embedding in exemplars:
            exemplar_id = exemplar.exemplar_id or f"vox_{uuid.uuid4().hex[:12]}"
            record = exemplar.model_copy(
                update={
                    "exemplar_id": exemplar_id,
                    "timeline_id": overlay.timeline_id,
                }
            )
            overlay._voice[exemplar_id] = _VoiceEntry(
                exemplar=record, embedding=bytes(embedding)
            )
            stored_pairs.append((record, bytes(embedding)))
        overlay._record_write(
            _WriteOp("voice_insert", None, stored_pairs)
        )

    def get_lineage(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        speaker_id: str,
    ) -> list[tuple[VoiceExemplar, bytes]]:
        if not self._own(timeline_id):
            return self._o._base.voice.get_lineage(
                timeline_id, cutoff_step, speaker_id
            )
        overlay = self._o
        effective, base_cutoff = overlay._cutoffs(cutoff_step)
        base_items = overlay._base.voice.get_lineage(
            overlay._parent_timeline_id, base_cutoff, speaker_id
        )
        by_id: dict[str, tuple[VoiceExemplar, bytes]] = {}
        for exemplar, embedding in base_items:
            by_id[exemplar.exemplar_id or ""] = (exemplar, embedding)
        for exemplar_id, entry in overlay._voice.items():
            if exemplar_id in by_id:
                # Overlay replacement shadows a same-id base row regardless of speaker.
                by_id.pop(exemplar_id, None)
            if entry.exemplar.step > effective:
                continue
            if entry.exemplar.speaker_id != speaker_id:
                continue
            by_id[exemplar_id] = (entry.exemplar, entry.embedding)
        items = list(by_id.values())
        items.sort(key=lambda pair: pair[0].step, reverse=True)
        return items

    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int:
        if not self._own(timeline_id):
            return self._o._base.voice.migrate_entity(
                timeline_id,
                duplicate_id,
                canonical_id,
                step=step,
                dry_run=dry_run,
            )
        return 0


class _OverlayCheckpointRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

    def record(
        self,
        timeline_id: str,
        step: int,
        *,
        content_hash: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> StepCheckpoint:
        if not self._own(timeline_id):
            return self._o._base.checkpoints.record(
                timeline_id, step, content_hash=content_hash, metadata=metadata
            )
        overlay = self._o
        meta = dict(metadata) if metadata else {}
        checkpoint = StepCheckpoint(
            timeline_id=overlay.timeline_id,
            step=int(step),
            content_hash=content_hash,
            metadata=meta,
        )
        overlay._checkpoints[int(step)] = checkpoint
        overlay._record_write(
            _WriteOp(
                "checkpoint_record",
                int(step),
                (int(step), content_hash, dict(meta)),
            )
        )
        return checkpoint

    def get(self, timeline_id: str, step: int) -> StepCheckpoint | None:
        if not self._own(timeline_id):
            return self._o._base.checkpoints.get(timeline_id, step)
        overlay = self._o
        checkpoint = overlay._checkpoints.get(int(step))
        if checkpoint is not None:
            return checkpoint
        if int(step) <= overlay._cap:
            return overlay._base.checkpoints.get(
                overlay._parent_timeline_id, step
            )
        return None

    def get_last_step(self, timeline_id: str) -> int | None:
        if not self._own(timeline_id):
            return self._o._base.checkpoints.get_last_step(timeline_id)
        checkpoints = self.list_all(timeline_id)
        if not checkpoints:
            return None
        return max(checkpoint.step for checkpoint in checkpoints)

    def list_all(
        self,
        timeline_id: str,
        *,
        cutoff_step: int | None = None,
    ) -> list[StepCheckpoint]:
        if not self._own(timeline_id):
            return self._o._base.checkpoints.list_all(
                timeline_id, cutoff_step=cutoff_step
            )
        overlay = self._o
        effective, base_cutoff = overlay._cutoffs(cutoff_step)
        base_items = overlay._base.checkpoints.list_all(
            overlay._parent_timeline_id, cutoff_step=base_cutoff
        )
        by_step: dict[int, StepCheckpoint] = {
            checkpoint.step: checkpoint for checkpoint in base_items
        }
        for step, checkpoint in overlay._checkpoints.items():
            if step <= effective:
                by_step[step] = checkpoint
        return [
            by_step[step] for step in sorted(by_step)
        ]


class _OverlayMetadataRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _hidden(self, key: str) -> bool:
        overlay = self._o
        if any(key.startswith(prefix) for prefix in overlay._metadata_prefixes):
            return True
        return key in overlay._metadata_deleted

    def get(self, key: str) -> str | None:
        overlay = self._o
        if key in overlay._metadata:
            return overlay._metadata[key]
        if self._hidden(key):
            return None
        return overlay._base.metadata.get(key)

    def set(self, key: str, value: str) -> None:
        overlay = self._o
        overlay._metadata[key] = value
        overlay._metadata_deleted.discard(key)
        overlay._record_metadata(_MetadataOp("set", key, value))

    def delete(self, key: str) -> bool:
        overlay = self._o
        existed = key in overlay._metadata or overlay._base.metadata.get(key) is not None
        overlay._metadata.pop(key, None)
        overlay._metadata_deleted.add(key)
        overlay._record_metadata(_MetadataOp("delete", key))
        return existed

    def delete_prefix(self, prefix: str) -> int:
        overlay = self._o
        removed = 0
        for key in [
            key for key in overlay._metadata if key.startswith(prefix)
        ]:
            overlay._metadata.pop(key, None)
            removed += 1
        overlay._metadata_prefixes.append(prefix)
        overlay._record_metadata(_MetadataOp("delete_prefix", prefix))
        return removed


class _OverlayTimelineRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

    def create(
        self,
        timeline_id: str,
        *,
        parent_id: str | None = None,
        fork_step: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TimelineInfo:
        raise NotImplementedError(
            "Speculative timelines cannot branch; use persist() to materialize "
            "a permanent child timeline."
        )

    def get(self, timeline_id: str) -> TimelineInfo | None:
        overlay = self._o
        if not self._own(timeline_id):
            return overlay._base.timelines.get(timeline_id)
        metadata: dict[str, Any] = {
            "speculative": True,
            "fork_step": overlay._fork_step,
        }
        if overlay.label:
            metadata["label"] = overlay.label
        return TimelineInfo(
            timeline_id=overlay.timeline_id,
            parent_id=overlay._parent_timeline_id,
            fork_step=overlay._fork_step,
            head_step=overlay.head_step,
            metadata=metadata,
        )

    def list_all(self) -> list[TimelineInfo]:
        overlay = self._o
        timelines = overlay._base.timelines.list_all()
        info = self.get(overlay.timeline_id)
        if info is not None:
            timelines = [
                timeline
                for timeline in timelines
                if timeline.timeline_id != overlay.timeline_id
            ]
            timelines.append(info)
        return timelines

    def delete(self, timeline_id: str, *, cascade: bool = False) -> int:
        if self._own(timeline_id):
            self._o.discard()
            return 1
        raise NotImplementedError(
            "Speculative overlays cannot delete base-store timelines."
        )

    def check_rollback_conflicts(self, timeline_id: str, target_step: int) -> None:
        if self._own(timeline_id):
            return
        self._o._base.timelines.check_rollback_conflicts(timeline_id, target_step)

    def rollback_to(
        self, timeline_id: str, step: int, *, force: bool = False
    ) -> int:
        if not self._own(timeline_id):
            raise NotImplementedError(
                "Speculative overlays cannot roll back base-store timelines."
            )
        overlay = self._o
        target = int(step)
        deleted = 0
        kept_revisions: list[_GraphRevision] = []
        for rev in overlay._graph_revisions:
            if rev.step > target:
                deleted += 1
            else:
                kept_revisions.append(rev)
        overlay._graph_revisions = kept_revisions

        kept_episodes: dict[str, _EpisodeEntry] = {}
        for episode_id, episode_entry in overlay._episodes.items():
            if episode_entry.record.step > target:
                deleted += 1
            else:
                kept_episodes[episode_id] = episode_entry
        overlay._episodes = kept_episodes
        overlay._episode_order = [
            episode_id
            for episode_id in overlay._episode_order
            if episode_id in kept_episodes
        ]

        kept_epistemics: list[_BeliefEntry] = []
        for belief_entry in overlay._epistemics:
            if belief_entry.step > target:
                deleted += 1
            else:
                kept_epistemics.append(belief_entry)
        overlay._epistemics = kept_epistemics

        kept_voice: dict[str, _VoiceEntry] = {}
        for exemplar_id, voice_entry in overlay._voice.items():
            if voice_entry.exemplar.step > target:
                deleted += 1
            else:
                kept_voice[exemplar_id] = voice_entry
        overlay._voice = kept_voice

        kept_commitments: list[CommitmentRecord] = []
        for rec in overlay._commitments:
            if rec.step > target:
                deleted += 1
            else:
                kept_commitments.append(rec)
        overlay._commitments = kept_commitments

        kept_checkpoints = {
            step_key: checkpoint
            for step_key, checkpoint in overlay._checkpoints.items()
            if step_key <= target
        }
        deleted += len(overlay._checkpoints) - len(kept_checkpoints)
        overlay._checkpoints = kept_checkpoints
        overlay._write_ops = [
            op
            for op in overlay._write_ops
            if op.step is None or op.step <= target
        ]
        overlay._cap = min(overlay._cap, target)
        return deleted

    def delete_steps(
        self,
        timeline_id: str,
        steps: Sequence[int],
        *,
        force: bool = False,
    ) -> int:
        if not self._own(timeline_id):
            raise NotImplementedError(
                "Speculative overlays cannot delete steps on base-store timelines."
            )
        overlay = self._o
        remove_steps = {int(step) for step in steps}
        if not remove_steps:
            return 0
        deleted = 0
        kept_revisions = []
        for rev in overlay._graph_revisions:
            if rev.step in remove_steps:
                deleted += 1
            else:
                kept_revisions.append(rev)
        overlay._graph_revisions = kept_revisions

        kept_episodes: dict[str, _EpisodeEntry] = {}
        for episode_id, episode_entry in overlay._episodes.items():
            if episode_entry.record.step in remove_steps:
                deleted += 1
            else:
                kept_episodes[episode_id] = episode_entry
        overlay._episodes = kept_episodes
        overlay._episode_order = [
            episode_id
            for episode_id in overlay._episode_order
            if episode_id in kept_episodes
        ]

        kept_epistemics: list[_BeliefEntry] = []
        for belief_entry in overlay._epistemics:
            if belief_entry.step in remove_steps:
                deleted += 1
            else:
                kept_epistemics.append(belief_entry)
        overlay._epistemics = kept_epistemics

        kept_voice: dict[str, _VoiceEntry] = {}
        for exemplar_id, voice_entry in overlay._voice.items():
            if voice_entry.exemplar.step in remove_steps:
                deleted += 1
            else:
                kept_voice[exemplar_id] = voice_entry
        overlay._voice = kept_voice

        kept_commitments: list[CommitmentRecord] = []
        for rec in overlay._commitments:
            if rec.step in remove_steps:
                deleted += 1
            else:
                kept_commitments.append(rec)
        overlay._commitments = kept_commitments

        kept_checkpoints = {
            step_key: checkpoint
            for step_key, checkpoint in overlay._checkpoints.items()
            if step_key not in remove_steps
        }
        deleted += len(overlay._checkpoints) - len(kept_checkpoints)
        overlay._checkpoints = kept_checkpoints
        overlay._write_ops = [
            op
            for op in overlay._write_ops
            if op.step is None or op.step not in remove_steps
        ]
        return deleted

    def diff(
        self, timeline_a: str, timeline_b: str, *, at_step: int
    ) -> TimelineDiff:
        def _state_map(timeline_id: str) -> dict[str, dict[str, Any]]:
            entities, aliases, edges = self._o._build_active_state(
                at_step, include_edges=True
            )
            result: dict[str, dict[str, Any]] = {}
            for entity in entities:
                result[entity.entity_id] = entity.model_dump()
            for alias in aliases:
                result[
                    alias_subject_key(alias.entity_id, alias.alias)
                ] = alias.model_dump()
            for edge in edges:
                result[
                    edge_subject_key(
                        edge.source_id, edge.target_id, edge.relation_type
                    )
                ] = edge.model_dump()
            return result

        revs_a = _state_map(timeline_a)
        revs_b = _state_map(timeline_b)
        all_keys = set(revs_a) | set(revs_b)
        only_in_a: list[str] = []
        only_in_b: list[str] = []
        changed: list[TimelineDiffChange] = []
        identical: list[str] = []
        for key in sorted(all_keys):
            in_a = revs_a.get(key)
            in_b = revs_b.get(key)
            if in_a is not None and in_b is None:
                only_in_a.append(key)
            elif in_b is not None and in_a is None:
                only_in_b.append(key)
            elif in_a is not None and in_b is not None:
                if in_a == in_b:
                    identical.append(key)
                else:
                    changed.append(
                        TimelineDiffChange(
                            subject_key=key,
                            timeline_a=in_a,
                            timeline_b=in_b,
                        )
                    )
        return TimelineDiff(
            only_in_a=only_in_a,
            only_in_b=only_in_b,
            changed=changed,
            identical=identical,
        )



class _OverlayCommitmentRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

    def record(
        self,
        timeline_id: str,
        commitments: Sequence[CommitmentRecord],
    ) -> list[CommitmentRecord]:
        if not self._own(timeline_id):
            return self._o._base.commitments.record(timeline_id, commitments)
        if not commitments:
            return []
        by_key = {(c.commitment_id, c.step): c for c in self._o._commitments}
        for rec in commitments:
            by_key[(rec.commitment_id, rec.step)] = rec
        self._o._commitments = list(by_key.values())
        self._o._record_write(
            _WriteOp("commitments_record", max(int(c.step) for c in commitments), list(commitments))
        )
        return list(commitments)

    def _merged_latest(self, cutoff_step: int | None) -> dict[str, CommitmentRecord]:
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        merged: dict[str, CommitmentRecord] = {
            c.commitment_id: c
            for c in self._o._base.commitments.list_active(
                self._o._parent_timeline_id,
                cutoff_step=base_cutoff,
                include_inactive=True,
            )
        }
        for rec in sorted(self._o._commitments, key=lambda item: int(item.step)):
            if int(rec.step) > effective:
                continue
            prev = merged.get(rec.commitment_id)
            if prev is None or int(rec.step) >= int(prev.step):
                merged[rec.commitment_id] = rec
        return merged

    def get(
        self,
        timeline_id: str,
        commitment_id: str,
        *,
        cutoff_step: int | None = None,
    ) -> CommitmentRecord | None:
        if not self._own(timeline_id):
            return self._o._base.commitments.get(
                timeline_id, commitment_id, cutoff_step=cutoff_step
            )
        return self._merged_latest(cutoff_step).get(commitment_id)

    def list_active(
        self,
        timeline_id: str,
        cutoff_step: int | None = None,
        *,
        actor_id: str | None = None,
        include_inactive: bool = False,
        observer_filter: ObserverFilter | None = None,
    ) -> list[CommitmentRecord]:
        if not self._own(timeline_id):
            return self._o._base.commitments.list_active(
                timeline_id,
                cutoff_step=cutoff_step,
                actor_id=actor_id,
                include_inactive=include_inactive,
                observer_filter=observer_filter,
            )
        merged = self._merged_latest(cutoff_step)
        out: list[CommitmentRecord] = []
        for rec in sorted(
            merged.values(), key=lambda c: (int(c.step), c.actor_id, c.commitment_id)
        ):
            if actor_id is not None and rec.actor_id != actor_id:
                continue
            if not include_inactive and not commitment_is_active_at(rec, cutoff_step):
                continue
            if not commitment_visible_to(rec, observer_filter):
                continue
            out.append(rec)
        return out


__all__ = ["SpeculativeStoreOverlay"]
