from __future__ import annotations

import copy
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from ..keys import alias_subject_key, edge_subject_key, parse_edge_subject_key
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
from ._kernel import (
    KernelBelief,
    KernelGraphRev,
    TimelineBucket,
    active_state_from_revisions,
    alias_from_revision_dict,
    apply_graph_patch_to_bucket,
    belief_from_row,
    belief_from_update,
    belief_to_row,
    decode_revision_state,
    diff_revision_maps,
    edge_from_revision_dict,
    entity_from_revision_dict,
    filter_active_commitments,
    filter_queried_episodes,
    invalidate_timeline_step_metadata_keys,
    pack_edge_payload,
    plan_episode_entity_migration,
    plan_epistemic_entity_migration,
    plan_voice_entity_migration,
    rank_and_limit_episode_candidates,
    reduce_active_revisions,
    reduce_history,
    reduce_known_episode_beliefs,
    reduce_observer_chains,
    reduce_target_observers,
    reduce_watermarked_graph,
    select_latest_beliefs,
)
from .protocols import StorageBackend
from .records import (
    BeliefRow,
    EpisodeQuery,
    HistoryEntry,
    ObserverFilter,
    TargetObserversRow,
    TimelineDiff,
    WatermarkedRevisionRow,
)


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
        ids = op.payload[0] if isinstance(op.payload, tuple) else op.payload
        store.episodes.delete(timeline_id, ids)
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


def _entity_to_parent_revs(entity: EntityRecord, timeline_id: str) -> list[KernelGraphRev]:
    revs: list[KernelGraphRev] = []
    has_prior = entity.prior_state is not None and entity.prior_step is not None
    rev_offset = max(0, int(entity.revision_count) - (2 if has_prior else 1))
    first_seen = (
        int(entity.first_seen_step)
        if entity.first_seen_step is not None
        else int(entity.valid_from_step)
    )
    if has_prior:
        prior_payload: dict[str, Any] = {
            "state": dict(entity.prior_state or {}),
            "_revision_count_offset": rev_offset,
            "_first_seen_step": first_seen,
        }
        revs.append(
            KernelGraphRev(
                revision_id=-2,
                timeline_id=timeline_id,
                step=int(entity.prior_step or 0),
                record_type="entity",
                subject_key=entity.entity_id,
                relation_type=None,
                source_id=entity.entity_id,
                target_id=None,
                is_tombstone=False,
                valid_until_step=None,
                payload=prior_payload,
            )
        )
    payload: dict[str, Any] = {
        "kind": entity.kind,
        "canonical_name": entity.canonical_name,
        "base_attributes": dict(entity.base_attributes),
        "state": dict(entity.state),
    }
    if not has_prior:
        payload["_revision_count_offset"] = rev_offset
        payload["_first_seen_step"] = first_seen
    if entity.private_state:
        payload["private_state"] = dict(entity.private_state)
    if entity.caused_by_episode_id is not None:
        payload["caused_by_episode_id"] = entity.caused_by_episode_id
    if entity.reason is not None:
        payload["reason"] = entity.reason
    if entity.invalidated_by_predicates:
        payload["_invalidated_by_predicates"] = list(entity.invalidated_by_predicates)
    if entity.salience_half_life is not None:
        payload["_salience_half_life"] = float(entity.salience_half_life)
    revs.append(
        KernelGraphRev(
            revision_id=-1,
            timeline_id=timeline_id,
            step=int(entity.valid_from_step),
            record_type="entity",
            subject_key=entity.entity_id,
            relation_type=None,
            source_id=entity.entity_id,
            target_id=None,
            is_tombstone=False,
            valid_until_step=entity.valid_until_step,
            payload=payload,
        )
    )
    return revs


def _edge_to_parent_revs(
    edge: DirectedEdgeRecord, timeline_id: str
) -> list[KernelGraphRev]:
    skey = edge_subject_key(edge.source_id, edge.target_id, edge.relation_type)
    revs: list[KernelGraphRev] = []
    has_prior = edge.prior_state is not None and edge.prior_step is not None
    rev_offset = max(0, int(edge.revision_count) - (2 if has_prior else 1))
    first_seen = (
        int(edge.first_seen_step)
        if edge.first_seen_step is not None
        else int(edge.valid_from_step)
    )
    if has_prior:
        prior_payload = dict(edge.prior_state or {})
        prior_payload["_revision_count_offset"] = rev_offset
        prior_payload["_first_seen_step"] = first_seen
        revs.append(
            KernelGraphRev(
                revision_id=-2,
                timeline_id=timeline_id,
                step=int(edge.prior_step or 0),
                record_type="edge",
                subject_key=skey,
                relation_type=edge.relation_type,
                source_id=edge.source_id,
                target_id=edge.target_id,
                is_tombstone=False,
                valid_until_step=None,
                payload=prior_payload,
            )
        )
    payload = pack_edge_payload(
        edge.state,
        caused_by_episode_id=edge.caused_by_episode_id,
        reason=edge.reason,
    )
    if not has_prior:
        payload["_revision_count_offset"] = rev_offset
        payload["_first_seen_step"] = first_seen
    if edge.invalidated_by_predicates:
        payload["_invalidated_by_predicates"] = list(edge.invalidated_by_predicates)
    if edge.salience_half_life is not None:
        payload["_salience_half_life"] = float(edge.salience_half_life)
    revs.append(
        KernelGraphRev(
            revision_id=-1,
            timeline_id=timeline_id,
            step=int(edge.valid_from_step),
            record_type="edge",
            subject_key=skey,
            relation_type=edge.relation_type,
            source_id=edge.source_id,
            target_id=edge.target_id,
            is_tombstone=False,
            valid_until_step=edge.valid_until_step,
            payload=payload,
        )
    )
    return revs


def _alias_to_parent_rev(alias: AliasRecord, timeline_id: str) -> KernelGraphRev:
    skey = alias_subject_key(alias.entity_id, alias.alias)
    payload: dict[str, Any] = {"alias": alias.alias, "kind": alias.kind}
    if alias.lang is not None and alias.lang.strip():
        payload["lang"] = alias.lang.strip().lower()
    if alias.persona_name is not None:
        payload["persona_name"] = alias.persona_name
    return KernelGraphRev(
        revision_id=-1,
        timeline_id=timeline_id,
        step=int(alias.valid_from_step),
        record_type="alias",
        subject_key=skey,
        relation_type=None,
        source_id=alias.entity_id,
        target_id=None,
        is_tombstone=False,
        valid_until_step=None,
        payload=payload,
    )


class SpeculativeStoreOverlay:
    """In-memory, backend-agnostic overlay over a parent timeline backed by ``store._kernel``."""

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
        self._bucket = TimelineBucket(
            timeline_id=self.timeline_id,
            parent_id=self._parent_timeline_id,
            fork_step=self._fork_step,
        )
        self._deleted_episode_ids: set[str] = set()
        self._next_belief_id = 1_000_000_000
        self._next_revision_id = 1
        self._metadata: dict[str, str] = {}
        self._metadata_deleted: set[str] = set()
        self._metadata_prefixes: list[str] = []
        self._write_ops: list[_WriteOp] = []
        self._metadata_ops: list[_MetadataOp] = []
        self._revision_version = 0
        self._transaction_stack: list[dict[str, Any]] = []
        self._promoted = False
        self._persisted = False

        self.graph = _OverlayGraphRepo(self)
        self.epistemics = _OverlayEpistemicRepo(self)
        self.episodes = _OverlayEpisodeRepo(self)
        self.voice = _OverlayVoiceRepo(self)
        self.commitments = _OverlayCommitmentRepo(self)
        self.checkpoints = _OverlayCheckpointRepo(self)
        self.metadata = _OverlayMetadataRepo(self)
        self.timelines = _OverlayTimelineRepo(self)

    @property
    def is_finalized(self) -> bool:
        return self._promoted or self._persisted

    @property
    def reindex(self) -> None:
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

    def _snapshot(self) -> dict[str, Any]:
        return {
            "cap": self._cap,
            "bucket": self._bucket.clone_shallow(),
            "deleted_episode_ids": set(self._deleted_episode_ids),
            "next_belief_id": self._next_belief_id,
            "next_revision_id": self._next_revision_id,
            "metadata": dict(self._metadata),
            "metadata_deleted": set(self._metadata_deleted),
            "metadata_prefixes": list(self._metadata_prefixes),
            "write_ops": list(self._write_ops),
            "metadata_ops": list(self._metadata_ops),
        }

    def _restore(self, snapshot: dict[str, Any]) -> None:
        self._cap = snapshot["cap"]
        self._bucket = snapshot["bucket"]
        self._deleted_episode_ids = snapshot["deleted_episode_ids"]
        self._next_belief_id = snapshot["next_belief_id"]
        self._next_revision_id = snapshot["next_revision_id"]
        self._metadata = snapshot["metadata"]
        self._metadata_deleted = snapshot["metadata_deleted"]
        self._metadata_prefixes = snapshot["metadata_prefixes"]
        self._write_ops = snapshot["write_ops"]
        self._metadata_ops = snapshot["metadata_ops"]

    @property
    def head_step(self) -> int:
        max_s = self._bucket.max_step()
        return max(self._cap, max_s) if max_s is not None else self._cap

    def _cutoffs(self, cutoff: int | None) -> tuple[int, int]:
        effective = self.head_step if cutoff is None else int(cutoff)
        return effective, min(effective, self._cap)

    def _record_write(self, op: _WriteOp) -> None:
        self._revision_version += 1
        self._write_ops.append(op)

    def _record_metadata(self, op: _MetadataOp) -> None:
        self._metadata_ops.append(op)

    def _undo_episodes_delete(
        self,
        payload: Any,
        *,
        restore_max_step: int | None = None,
        restore_if_not_in: set[int] | None = None,
    ) -> None:
        ids, removed_episodes, removed_epistemics = payload
        self._deleted_episode_ids.difference_update(ids)
        for eid, pair in removed_episodes.items():
            ep_step = int(pair[0].step)
            if restore_max_step is not None and ep_step > restore_max_step:
                continue
            if restore_if_not_in is not None and ep_step in restore_if_not_in:
                continue
            self._bucket.episodes.setdefault(eid, pair)
        for b in removed_epistemics:
            if restore_max_step is not None and b.step > restore_max_step:
                continue
            if restore_if_not_in is not None and b.step in restore_if_not_in:
                continue
            self._bucket.epistemics.append(b)

    def revision_stamp(self, timeline_id: str) -> int:
        base_stamp = self._base.revision_stamp(
            self._parent_timeline_id
            if timeline_id == self.timeline_id
            else timeline_id
        )
        return (self._revision_version << 32) ^ base_stamp

    def list_mutation_steps(
        self,
        timeline_id: str,
        *,
        start_step: int,
        end_step: int,
    ) -> list[int]:
        if timeline_id != self.timeline_id:
            return self._base.list_mutation_steps(
                timeline_id, start_step=start_step, end_step=end_step
            )
        steps: set[int] = set()
        for rev_list in self._bucket.revisions.values():
            steps.update(r.step for r in rev_list)
        steps.update(rec.step for rec, _ in self._bucket.episodes.values())
        steps.update(b.step for b in self._bucket.epistemics)
        steps.update(c.step for c in self._bucket.commitments.values())
        base_limit = min(int(end_step), self._cap)
        if base_limit >= start_step:
            steps.update(
                self._base.list_mutation_steps(
                    self._parent_timeline_id,
                    start_step=start_step,
                    end_step=base_limit,
                )
            )
        return sorted(s for s in steps if start_step <= s <= end_step)

    def promote(self, *, force: bool = False) -> None:
        """Replays buffered speculative writes (and any fork/rollback cap) onto the parent timeline."""
        with self._lock:
            if self._promoted:
                return
            parent = self._base.timelines.get(self._parent_timeline_id)
            needs_rollback = parent is not None and self._cap < parent.head_step
            if not self._write_ops and not self._metadata_ops and not needs_rollback:
                self._promoted = True
                return
            with self._base.transaction():
                if self._write_ops or needs_rollback:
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
    ) -> tuple[StorageBackend, str, int, list[_WriteOp], list[_MetadataOp]]:
        if isinstance(self._base, SpeculativeStoreOverlay):
            root_store, root_parent, root_fork, base_ops, base_meta = (
                self._base.replay_plan()
            )
            effective_fork = min(root_fork, self._cap)
            kept_ops = [
                op for op in base_ops if op.step is None or op.step <= self._cap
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
        with self._lock:
            self._bucket = TimelineBucket(
                timeline_id=self.timeline_id,
                parent_id=self._parent_timeline_id,
                fork_step=self._fork_step,
            )
            self._deleted_episode_ids.clear()
            self._metadata.clear()
            self._metadata_deleted.clear()
            self._metadata_prefixes.clear()
            self._write_ops.clear()
            self._metadata_ops.clear()
            self._revision_version += 1
            self._cap = self._fork_step

    def _parent_graph_bucket(
        self,
        base_cutoff: int,
        *,
        include_entities: bool = True,
        include_aliases: bool = True,
        include_edges: bool = True,
    ) -> TimelineBucket:
        parent = TimelineBucket(
            timeline_id=self._parent_timeline_id,
            parent_id=None,
            fork_step=None,
        )
        if include_entities and include_aliases:
            entities, aliases, edges = self._base.graph.get_active_state(
                self._parent_timeline_id,
                base_cutoff,
                include_edges=include_edges,
            )
        else:
            entities = (
                self._base.graph.get_all_entities(self._parent_timeline_id, base_cutoff)
                if include_entities
                else []
            )
            aliases = (
                self._base.graph.get_all_aliases(self._parent_timeline_id, base_cutoff)
                if include_aliases
                else []
            )
            edges = (
                self._base.graph.get_all_edges(self._parent_timeline_id, base_cutoff)
                if include_edges
                else []
            )
        for ent in entities:
            parent.revisions[("entity", ent.entity_id)] = _entity_to_parent_revs(
                ent, self._parent_timeline_id
            )
        for al in aliases:
            rev = _alias_to_parent_rev(al, self._parent_timeline_id)
            parent.revisions[("alias", rev.subject_key)] = [rev]
        for edge in edges:
            revs = _edge_to_parent_revs(edge, self._parent_timeline_id)
            parent.revisions[("edge", revs[-1].subject_key)] = revs
        return parent


class _OverlayGraphRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

    def _alloc_rev_id(self) -> int:
        rid = self._o._next_revision_id
        self._o._next_revision_id += 1
        return rid

    def get_active_revisions(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        record_type: str | None = None,
        *,
        subject_key: str | None = None,
        source_id: str | None = None,
        target_id: str | None = None,
        relation_type: str | None = None,
    ) -> list[dict[str, Any]]:
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        parent = self._o._parent_graph_bucket(
            base_cutoff,
            include_entities=record_type in (None, "entity"),
            include_aliases=record_type in (None, "alias"),
            include_edges=record_type in (None, "edge"),
        )
        lineage = [(self._o._bucket, effective, 0), (parent, base_cutoff, 1)]
        return reduce_active_revisions(
            lineage,
            effective,
            record_type=record_type,
            subject_key=subject_key,
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
        )

    def get_entity(
        self, timeline_id: str, entity_id: str, *, cutoff_step: int
    ) -> EntityRecord | None:
        if not self._own(timeline_id):
            return self._o._base.graph.get_entity(
                timeline_id, entity_id, cutoff_step=cutoff_step
            )
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        parent = TimelineBucket(
            timeline_id=self._o._parent_timeline_id, parent_id=None, fork_step=None
        )
        base_ent = self._o._base.graph.get_entity(
            self._o._parent_timeline_id, entity_id, cutoff_step=base_cutoff
        )
        if base_ent is not None:
            parent.revisions[("entity", entity_id)] = _entity_to_parent_revs(
                base_ent, self._o._parent_timeline_id
            )
        revs = reduce_active_revisions(
            [(self._o._bucket, effective, 0), (parent, base_cutoff, 1)],
            effective,
            record_type="entity",
            subject_key=entity_id,
        )
        return entity_from_revision_dict(revs[0]) if revs else None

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
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        skey = edge_subject_key(source_id, target_id, relation_type)
        parent = TimelineBucket(
            timeline_id=self._o._parent_timeline_id, parent_id=None, fork_step=None
        )
        base_edge = self._o._base.graph.get_edge(
            self._o._parent_timeline_id,
            source_id,
            target_id,
            relation_type=relation_type,
            cutoff_step=base_cutoff,
        )
        if base_edge is not None:
            parent.revisions[("edge", skey)] = _edge_to_parent_revs(
                base_edge, self._o._parent_timeline_id
            )
        revs = reduce_active_revisions(
            [(self._o._bucket, effective, 0), (parent, base_cutoff, 1)],
            effective,
            record_type="edge",
            subject_key=skey,
        )
        return (
            edge_from_revision_dict(revs[0], default_relation=relation_type)
            if revs
            else None
        )

    def get_edges_between(
        self, timeline_id: str, source_id: str, target_id: str, *, cutoff_step: int
    ) -> list[DirectedEdgeRecord]:
        if not self._own(timeline_id):
            return self._o._base.graph.get_edges_between(
                timeline_id, source_id, target_id, cutoff_step=cutoff_step
            )
        revs = self.get_active_revisions(
            timeline_id,
            cutoff_step,
            record_type="edge",
            source_id=source_id,
            target_id=target_id,
        )
        return [edge_from_revision_dict(r) for r in revs]

    def get_all_entities(
        self, timeline_id: str, cutoff_step: int | None
    ) -> list[EntityRecord]:
        if not self._own(timeline_id):
            return self._o._base.graph.get_all_entities(timeline_id, cutoff_step)
        return [
            entity_from_revision_dict(r)
            for r in self.get_active_revisions(
                timeline_id, cutoff_step, record_type="entity"
            )
        ]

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
        revs = self.get_active_revisions(
            timeline_id, cutoff_step, record_type="edge", relation_type=relation_type
        )
        return [
            edge_from_revision_dict(r, default_relation=r.get("relation_type") or "stance")
            for r in revs
        ]

    def get_all_aliases(
        self, timeline_id: str, cutoff_step: int | None
    ) -> list[AliasRecord]:
        if not self._own(timeline_id):
            return self._o._base.graph.get_all_aliases(timeline_id, cutoff_step)
        return [
            alias_from_revision_dict(r)
            for r in self.get_active_revisions(
                timeline_id, cutoff_step, record_type="alias"
            )
        ]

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
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        parent = self._o._parent_graph_bucket(
            base_cutoff, include_edges=include_edges
        )
        revs = reduce_active_revisions(
            [(self._o._bucket, effective, 0), (parent, base_cutoff, 1)],
            effective,
        )
        return active_state_from_revisions(
            revs, edge_types=edge_types, include_edges=include_edges
        )

    def apply_patch(self, timeline_id: str, step: int, patch: GraphPatch) -> None:
        if not self._own(timeline_id):
            self._o._base.graph.apply_patch(timeline_id, step, patch)
            return
        with self._o._lock:
            def _get_alias_payload(skey: str, st: int) -> dict[str, Any] | None:
                existing = self.get_active_revisions(
                    timeline_id, st, record_type="alias", subject_key=skey
                )
                return existing[0]["payload"] if existing else None

            apply_graph_patch_to_bucket(
                self._o._bucket,
                step,
                patch,
                alloc_rev_id=self._alloc_rev_id,
                get_entity=lambda eid, st: self.get_entity(
                    timeline_id, eid, cutoff_step=st
                ),
                get_edge=lambda src, tgt, rel, st: self.get_edge(
                    timeline_id, src, tgt, relation_type=rel, cutoff_step=st
                ),
                get_alias_payload=_get_alias_payload,
            )
            self._o._record_write(_WriteOp("apply_patch", int(step), patch))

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
        parent = TimelineBucket(
            timeline_id=self._o._parent_timeline_id, parent_id=None, fork_step=None
        )
        for idx, entry in enumerate(base_entries):
            if entry.valid_from_step > self._o._cap:
                continue
            parent.revisions.setdefault((entry.record_type, subject_key), []).append(
                KernelGraphRev(
                    revision_id=-(len(base_entries) - idx),
                    timeline_id=entry.timeline_id,
                    step=entry.valid_from_step,
                    record_type=entry.record_type,
                    subject_key=subject_key,
                    relation_type=None,
                    source_id=None,
                    target_id=None,
                    is_tombstone=entry.is_tombstone,
                    valid_until_step=None,
                    payload=copy.deepcopy(entry.payload),
                )
            )
        return reduce_history(
            [(self._o._bucket, None, 0), (parent, self._o._cap, 1)],
            subject_key,
            record_type=record_type,
        )


class _OverlayEpistemicRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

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
        with self._o._lock:
            ids: list[int] = []
            for idx, upd in enumerate(updates):
                self._o._next_belief_id += 1
                bid = self._o._next_belief_id
                ids.append(bid)
                self._o._bucket.epistemics.append(
                    belief_from_update(
                        bid,
                        self._o.timeline_id,
                        step,
                        upd,
                        (embeddings or {}).get(idx, b""),
                    )
                )
            self._o._record_write(
                _WriteOp(
                    "epistemic_updates",
                    int(step),
                    (int(step), list(updates), dict(embeddings or {})),
                )
            )
            return ids

    def _select_merged_beliefs(
        self,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] | None = None,
        target_keys: Sequence[str] | None = None,
        include_inactive: bool = False,
    ) -> tuple[int, int, list[KernelBelief]]:
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        base_rows = self._o._base.epistemics.get_active_beliefs(
            self._o._parent_timeline_id,
            base_cutoff,
            observer_chain,
            target_types=target_types,
            target_keys=target_keys,
            include_inactive=True,
        )
        parent = TimelineBucket(
            timeline_id=self._o._parent_timeline_id, parent_id=None, fork_step=None
        )
        parent.epistemics = [
            belief_from_row(r, matched_group_members=observer_chain)
            for r in base_rows
        ]
        beliefs = select_latest_beliefs(
            [(self._o._bucket, effective, 0), (parent, base_cutoff, 1)],
            observer_chain,
            target_types=target_types,
            target_keys=target_keys,
            include_inactive=include_inactive,
            deleted_episode_ids=self._o._deleted_episode_ids,
        )
        return effective, base_cutoff, beliefs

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
        _, _, beliefs = self._select_merged_beliefs(
            cutoff_step,
            observer_chain,
            target_types=target_types,
            target_keys=target_keys,
            include_inactive=include_inactive,
        )
        return [belief_to_row(b) for b in beliefs]

    def resolve_watermarked_graph(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] = ("entity", "edge", "alias"),
    ) -> list[WatermarkedRevisionRow]:
        if not self._own(timeline_id):
            return self._o._base.epistemics.resolve_watermarked_graph(
                timeline_id, cutoff_step, observer_chain, target_types=target_types
            )
        effective, base_cutoff, beliefs = self._select_merged_beliefs(
            cutoff_step,
            observer_chain,
            target_types=target_types,
            include_inactive=False,
        )
        if not beliefs:
            return []

        def _base_lookup(
            ttype: TargetType,
            tkey: str,
            wm: int,
            ttl_step: int | None,
        ) -> tuple[
            int | None, str | None, str | None, str | None, bool, dict[str, Any] | None
        ] | None:
            eff_wm = min(wm, base_cutoff)
            if ttype == "entity":
                ent = self._o._base.graph.get_entity(
                    self._o._parent_timeline_id, tkey, cutoff_step=eff_wm
                )
                if ent is None:
                    hist = self._o._base.graph.get_history(
                        self._o._parent_timeline_id, tkey, record_type="entity"
                    )
                    in_range = [h for h in hist if h.valid_from_step <= eff_wm]
                    if not in_range:
                        return None
                    last = in_range[-1]
                    return (last.valid_from_step, None, tkey, None, True, None)
                expired = (
                    ttl_step is not None
                    and ent.valid_until_step is not None
                    and ttl_step >= ent.valid_until_step
                )
                if expired:
                    return (ent.valid_from_step, None, tkey, None, True, None)
                return (ent.valid_from_step, None, tkey, None, False, dict(ent.state))
            if ttype == "edge":
                parsed = parse_edge_subject_key(tkey)
                if parsed is None:
                    return None
                edge = self._o._base.graph.get_edge(
                    self._o._parent_timeline_id,
                    parsed.source_id,
                    parsed.target_id,
                    relation_type=parsed.relation_type,
                    cutoff_step=eff_wm,
                )
                if edge is None:
                    hist = self._o._base.graph.get_history(
                        self._o._parent_timeline_id, tkey, record_type="edge"
                    )
                    in_range = [h for h in hist if h.valid_from_step <= eff_wm]
                    if not in_range:
                        return None
                    last = in_range[-1]
                    return (
                        last.valid_from_step,
                        parsed.relation_type,
                        parsed.source_id,
                        parsed.target_id,
                        True,
                        None,
                    )
                expired = (
                    ttl_step is not None
                    and edge.valid_until_step is not None
                    and ttl_step >= edge.valid_until_step
                )
                if expired:
                    return (
                        edge.valid_from_step,
                        edge.relation_type,
                        edge.source_id,
                        edge.target_id,
                        True,
                        None,
                    )
                return (
                    edge.valid_from_step,
                    edge.relation_type,
                    edge.source_id,
                    edge.target_id,
                    False,
                    dict(edge.state),
                )
            if ttype == "alias":
                for al in self._o._base.graph.get_all_aliases(
                    self._o._parent_timeline_id, eff_wm
                ):
                    if alias_subject_key(al.entity_id, al.alias) == tkey:
                        payload: dict[str, Any] = {
                            "alias": al.alias,
                            "kind": al.kind,
                            "persona_name": al.persona_name,
                        }
                        return (
                            al.valid_from_step,
                            None,
                            al.entity_id,
                            None,
                            False,
                            decode_revision_state("alias", payload, source_id=al.entity_id),
                        )
            return None

        return reduce_watermarked_graph(
            [(self._o._bucket, effective, 0)],
            effective,
            beliefs,
            fallback_lookup=_base_lookup,
        )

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
                timeline_id, cutoff_step, observer_filter, episode_ids=episode_ids
            )
        return reduce_known_episode_beliefs(
            lambda chain: self.get_active_beliefs(
                timeline_id,
                cutoff_step,
                chain,
                target_types=("episode",),
                target_keys=episode_ids,
            ),
            observer_filter,
            episode_ids=episode_ids,
        )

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
        overlay_rows = [
            b
            for b in self._o._bucket.epistemics
            if b.target_type == target_type
            and b.target_key == target_key
            and b.step <= effective
        ]
        base_row = self._o._base.epistemics.get_target_observers(
            self._o._parent_timeline_id, base_cutoff, target_type, target_key
        )
        if not overlay_rows:
            return base_row

        seed: list[KernelBelief] = []
        seq = -1_000_000
        if base_row.is_public:
            seq += 1
            seed.append(
                KernelBelief(
                    id=seq,
                    timeline_id=self._o._parent_timeline_id,
                    step=-1,
                    scope="public",
                    observer_chain="",
                    belief_order=0,
                    target_type=target_type,
                    target_key=target_key,
                    status="active",
                    source=base_row.public_source or "perception",
                    representation="explicit",
                    as_of_step=None,
                    believed_payload=None,
                    is_deceptive=False,
                    believed_embedding=b"",
                    metadata={},
                )
            )
        for obs in sorted(base_row.observers):
            is_dec = obs in base_row.deceived_observers
            seq += 1
            seed.append(
                KernelBelief(
                    id=seq,
                    timeline_id=self._o._parent_timeline_id,
                    step=-1,
                    scope="chain",
                    observer_chain=obs,
                    belief_order=1,
                    target_type=target_type,
                    target_key=target_key,
                    status="active",
                    source=base_row.observer_sources.get(obs, "perception"),
                    representation="explicit",
                    as_of_step=None,
                    believed_payload=None,
                    is_deceptive=is_dec,
                    believed_embedding=b"",
                    metadata={},
                )
            )
        for obs in sorted(base_row.forgotten_observers):
            seq += 1
            seed.append(
                KernelBelief(
                    id=seq,
                    timeline_id=self._o._parent_timeline_id,
                    step=-1,
                    scope="chain",
                    observer_chain=obs,
                    belief_order=1,
                    target_type=target_type,
                    target_key=target_key,
                    status="forgotten",
                    source="memory",
                    representation="explicit",
                    as_of_step=None,
                    believed_payload=None,
                    is_deceptive=False,
                    believed_embedding=b"",
                    metadata={},
                )
            )
        for obs in sorted(base_row.suppressed_observers):
            seq += 1
            seed.append(
                KernelBelief(
                    id=seq,
                    timeline_id=self._o._parent_timeline_id,
                    step=-1,
                    scope="chain",
                    observer_chain=obs,
                    belief_order=1,
                    target_type=target_type,
                    target_key=target_key,
                    status="suppressed",
                    source="memory",
                    representation="explicit",
                    as_of_step=None,
                    believed_payload=None,
                    is_deceptive=False,
                    believed_embedding=b"",
                    metadata={},
                )
            )
        if base_row.has_divergent_belief:
            for chain in self._o._base.epistemics.list_observer_chains(
                self._o._parent_timeline_id, base_cutoff
            ):
                if len(chain) < 2:
                    continue
                for br in self._o._base.epistemics.get_active_beliefs(
                    self._o._parent_timeline_id,
                    base_cutoff,
                    chain,
                    target_types=(target_type,),
                    target_keys=(target_key,),
                ):
                    if br.is_deceptive:
                        seed.append(belief_from_row(br, matched_group_members=chain))
        overlay_sorted = sorted(overlay_rows, key=lambda b: (b.step, b.id))
        return reduce_target_observers([*seed, *overlay_sorted])

    def list_observer_chains(
        self, timeline_id: str, cutoff_step: int | None
    ) -> list[list[str]]:
        if not self._own(timeline_id):
            return self._o._base.epistemics.list_observer_chains(
                timeline_id, cutoff_step
            )
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        base_chains = self._o._base.epistemics.list_observer_chains(
            self._o._parent_timeline_id, base_cutoff
        )
        overlay_beliefs = [
            b for b in self._o._bucket.epistemics if b.step <= effective
        ]
        return reduce_observer_chains(overlay_beliefs, seed_chains=base_chains)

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
                timeline_id, duplicate_id, canonical_id, step=step, dry_run=dry_run
            )
        effective, base_cutoff = self._o._cutoffs(step)
        candidate_chains: set[tuple[str, ...]] = {
            tuple(c)
            for c in self._o._base.epistemics.list_observer_chains(
                self._o._parent_timeline_id, base_cutoff
            )
            if c
        }
        for ent in self._o._base.graph.get_all_entities(
            self._o._parent_timeline_id, base_cutoff
        ):
            candidate_chains.add((ent.entity_id,))
        candidate_chains.add((duplicate_id,))
        candidate_chains.add((canonical_id,))

        base_by_id: dict[int, KernelBelief] = {}
        for chain in sorted(candidate_chains):
            for br in self._o._base.epistemics.get_active_beliefs(
                self._o._parent_timeline_id,
                base_cutoff,
                chain,
                include_inactive=True,
            ):
                existing_kb = base_by_id.get(br.id)
                if existing_kb is None:
                    base_by_id[br.id] = belief_from_row(
                        br, matched_group_members=chain
                    )
                elif br.scope == "group":
                    base_by_id[br.id] = KernelBelief(
                        id=existing_kb.id,
                        timeline_id=existing_kb.timeline_id,
                        step=existing_kb.step,
                        scope=existing_kb.scope,
                        observer_chain=existing_kb.observer_chain,
                        belief_order=existing_kb.belief_order,
                        target_type=existing_kb.target_type,
                        target_key=existing_kb.target_key,
                        status=existing_kb.status,
                        source=existing_kb.source,
                        representation=existing_kb.representation,
                        as_of_step=existing_kb.as_of_step,
                        believed_payload=existing_kb.believed_payload,
                        is_deceptive=existing_kb.is_deceptive,
                        believed_embedding=existing_kb.believed_embedding,
                        metadata=existing_kb.metadata,
                        group_members=existing_kb.group_members | frozenset(chain),
                    )
        ordered_base = sorted(base_by_id.values(), key=lambda b: (b.step, b.id))
        ordered_overlay = sorted(
            (b for b in self._o._bucket.epistemics if b.step <= effective),
            key=lambda b: (b.step, b.id),
        )
        rewrites, suppress = plan_epistemic_entity_migration(
            [*ordered_base, *ordered_overlay], duplicate_id, canonical_id
        )
        if dry_run or (not rewrites and not suppress):
            return len(rewrites)
        if rewrites:
            self.record_updates(
                timeline_id,
                step,
                [u for u, _ in rewrites],
                embeddings={i: emb for i, (_, emb) in enumerate(rewrites) if emb},
            )
        if suppress:
            self.record_updates(timeline_id, step, suppress)
        return len(rewrites)


class _OverlayEpisodeRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _own(self, timeline_id: str) -> bool:
        return timeline_id == self._o.timeline_id

    def _max_episode_seq(self, step: int) -> int:
        max_seq = 0
        base_cutoff = min(int(step), self._o._cap)
        for rec in self._o._base.episodes.query(
            self._o._parent_timeline_id,
            cutoff_step=base_cutoff,
            query=EpisodeQuery(step_range=(int(step), int(step))),
        ):
            max_seq = max(max_seq, int(rec.seq))
        for rec, _ in self._o._bucket.episodes.values():
            if rec.step == int(step):
                max_seq = max(max_seq, int(rec.seq))
        return max_seq

    def insert(
        self,
        timeline_id: str,
        episodes: Sequence[tuple[EpisodeRecord, bytes]],
    ) -> list[EpisodeRecord]:
        if not self._own(timeline_id):
            return self._o._base.episodes.insert(timeline_id, episodes)
        if not episodes:
            return []
        with self._o._lock:
            stored: list[EpisodeRecord] = []
            stored_pairs: list[tuple[EpisodeRecord, bytes]] = []
            for episode, embedding in episodes:
                episode_id = episode.episode_id or (
                    f"ep_{episode.step}_{uuid.uuid4().hex[:8]}"
                )
                existing_ov = self._o._bucket.episodes.get(episode_id)
                existing = (
                    existing_ov[0]
                    if existing_ov is not None
                    else self._o._base.episodes.get(
                        self._o._parent_timeline_id,
                        episode_id,
                        cutoff_step=min(episode.step, self._o._cap),
                    )
                )
                if episode.seq > 0:
                    seq = int(episode.seq)
                elif existing is not None and existing.seq > 0:
                    seq = int(existing.seq)
                else:
                    seq = self._max_episode_seq(episode.step) + 1
                record = episode.model_copy(
                    update={
                        "episode_id": episode_id,
                        "timeline_id": self._o.timeline_id,
                        "seq": seq,
                    }
                )
                pair = (record, bytes(embedding))
                self._o._bucket.episodes[episode_id] = pair
                self._o._deleted_episode_ids.discard(episode_id)
                stored.append(record)
                stored_pairs.append(pair)
            by_step: dict[int, list[tuple[EpisodeRecord, bytes]]] = {}
            for pair in stored_pairs:
                by_step.setdefault(int(pair[0].step), []).append(pair)
            for ep_step, step_pairs in sorted(by_step.items()):
                self._o._record_write(
                    _WriteOp("episodes_insert", ep_step, step_pairs)
                )
            return stored

    def delete(self, timeline_id: str, episode_ids: Sequence[str]) -> int:
        if not self._own(timeline_id):
            return self._o._base.episodes.delete(timeline_id, episode_ids)
        ids = [eid for eid in episode_ids if eid]
        if not ids:
            return 0
        with self._o._lock:
            id_set = set(ids)
            delete_step = self._o.head_step
            removed = 0
            removed_episodes: dict[str, tuple[EpisodeRecord, bytes]] = {}
            for eid in ids:
                existing_ov = self._o._bucket.episodes.pop(eid, None)
                if existing_ov is not None:
                    removed += 1
                    removed_episodes[eid] = existing_ov
                elif eid not in self._o._deleted_episode_ids:
                    base_ep = self._o._base.episodes.get(
                        self._o._parent_timeline_id,
                        eid,
                        cutoff_step=self._o._cap,
                    )
                    if base_ep is not None:
                        removed += 1
                self._o._deleted_episode_ids.add(eid)
            removed_epistemics = [
                b
                for b in self._o._bucket.epistemics
                if b.target_type == "episode" and b.target_key in id_set
            ]
            if removed_epistemics:
                self._o._bucket.epistemics = [
                    b
                    for b in self._o._bucket.epistemics
                    if not (b.target_type == "episode" and b.target_key in id_set)
                ]
            self._o._record_write(
                _WriteOp(
                    "episodes_delete",
                    delete_step,
                    (ids, removed_episodes, removed_epistemics),
                )
            )
            return removed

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
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        base_items = self._o._base.episodes.get_lineage_candidates(
            self._o._parent_timeline_id,
            base_cutoff,
            EpisodeQuery(episode_ids=q.episode_ids),
        )
        requested = set(q.episode_ids) if q.episode_ids is not None else None
        merged: dict[str, tuple[EpisodeRecord, bytes]] = {}
        for rec, emb in base_items:
            if rec.episode_id in self._o._deleted_episode_ids:
                continue
            if requested is not None and rec.episode_id not in requested:
                continue
            merged[rec.episode_id] = (rec, emb)
        for eid, (rec, emb) in self._o._bucket.episodes.items():
            if rec.step > effective or eid in self._o._deleted_episode_ids:
                continue
            if requested is not None and eid not in requested:
                continue
            merged[eid] = (rec, emb)

        visible: set[str] | None = None
        if q.observer_filter is not None and not q.observer_filter.is_empty:
            known = self._o.epistemics.get_known_episode_beliefs(
                self._o.timeline_id,
                effective,
                q.observer_filter,
                episode_ids=list(merged.keys()) if merged else None,
            )
            visible = set(known)
        return rank_and_limit_episode_candidates(
            list(merged.values()), q, visible_episode_ids=visible
        )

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
        items = self.get_lineage_candidates(
            timeline_id, cutoff_step, EpisodeQuery(episode_ids=(episode_id,))
        )
        return items[0][0] if items else None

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
        candidates = [
            rec
            for rec, _ in self.get_lineage_candidates(
                timeline_id,
                cutoff_step,
                EpisodeQuery(
                    episode_ids=q.episode_ids,
                    observer_filter=q.observer_filter,
                    cue_entity_ids=q.cue_entity_ids,
                    pinned_episode_ids=q.pinned_episode_ids,
                    query_text=q.query_text,
                    limit=q.limit,
                ),
            )
        ]
        return filter_queried_episodes(candidates, q)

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
                timeline_id, duplicate_id, canonical_id, step=step, dry_run=dry_run
            )
        updates = plan_episode_entity_migration(
            self.get_lineage_candidates(timeline_id, step),
            duplicate_id,
            canonical_id,
            target_timeline_id=timeline_id,
        )
        if dry_run or not updates:
            return len(updates)
        self.insert(timeline_id, updates)
        return len(updates)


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
        if not exemplars:
            return
        with self._o._lock:
            stored_pairs: list[tuple[VoiceExemplar, bytes]] = []
            for exemplar, embedding in exemplars:
                ex_id = exemplar.exemplar_id or f"vox_{uuid.uuid4().hex[:12]}"
                rec = exemplar.model_copy(
                    update={"exemplar_id": ex_id, "timeline_id": self._o.timeline_id}
                )
                pair = (rec, bytes(embedding))
                self._o._bucket.voice[ex_id] = pair
                stored_pairs.append(pair)
            by_step: dict[int, list[tuple[VoiceExemplar, bytes]]] = {}
            for pair in stored_pairs:
                by_step.setdefault(int(pair[0].step), []).append(pair)
            for ex_step, step_pairs in sorted(by_step.items()):
                self._o._record_write(_WriteOp("voice_insert", ex_step, step_pairs))

    def get_lineage(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        speaker_id: str,
    ) -> list[tuple[VoiceExemplar, bytes]]:
        if not self._own(timeline_id):
            return self._o._base.voice.get_lineage(timeline_id, cutoff_step, speaker_id)
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        by_id: dict[str, tuple[VoiceExemplar, bytes]] = {
            (ex.exemplar_id or ""): (ex, emb)
            for ex, emb in self._o._base.voice.get_lineage(
                self._o._parent_timeline_id, base_cutoff, speaker_id
            )
        }
        for ex_id, (ex, emb) in self._o._bucket.voice.items():
            by_id.pop(ex_id, None)
            if ex.step <= effective and ex.speaker_id == speaker_id:
                by_id[ex_id] = (ex, emb)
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
                timeline_id, duplicate_id, canonical_id, step=step, dry_run=dry_run
            )
        effective, base_cutoff = self._o._cutoffs(step)
        speakers = {duplicate_id}
        for ent in self._o._base.graph.get_all_entities(
            self._o._parent_timeline_id, base_cutoff
        ):
            speakers.add(ent.entity_id)
        for ex, _ in self._o._bucket.voice.values():
            speakers.add(ex.speaker_id)
        by_id: dict[str, tuple[VoiceExemplar, bytes]] = {}
        for spk in speakers:
            for ex, emb in self._o._base.voice.get_lineage(
                self._o._parent_timeline_id, base_cutoff, spk
            ):
                by_id[ex.exemplar_id or ""] = (ex, emb)
        for ex_id, (ex, emb) in self._o._bucket.voice.items():
            if ex.step <= effective:
                by_id[ex_id] = (ex, emb)
        updates = plan_voice_entity_migration(
            list(by_id.values()),
            duplicate_id,
            canonical_id,
            target_timeline_id=timeline_id,
        )
        if dry_run or not updates:
            return len(updates)
        self.insert(timeline_id, updates)
        return len(updates)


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
        with self._o._lock:
            for rec in commitments:
                self._o._bucket.commitments[(rec.commitment_id, int(rec.step))] = rec
            self._o._record_write(
                _WriteOp(
                    "commitments_record",
                    max(int(c.step) for c in commitments),
                    list(commitments),
                )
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
        for (_, step), rec in sorted(
            self._o._bucket.commitments.items(), key=lambda item: item[0][1]
        ):
            if step > effective:
                continue
            prev = merged.get(rec.commitment_id)
            if prev is None or step >= int(prev.step):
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
        return filter_active_commitments(
            self._merged_latest(cutoff_step),
            cutoff_step,
            actor_id=actor_id,
            include_inactive=include_inactive,
            observer_filter=observer_filter,
        )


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
        meta = dict(metadata) if metadata else {}
        checkpoint = StepCheckpoint(
            timeline_id=self._o.timeline_id,
            step=int(step),
            content_hash=content_hash,
            metadata=meta,
        )
        with self._o._lock:
            self._o._bucket.checkpoints[int(step)] = checkpoint
            self._o._record_write(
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
        cp = self._o._bucket.checkpoints.get(int(step))
        if cp is not None:
            return cp
        if int(step) <= self._o._cap:
            return self._o._base.checkpoints.get(self._o._parent_timeline_id, step)
        return None

    def get_last_step(self, timeline_id: str) -> int | None:
        if not self._own(timeline_id):
            return self._o._base.checkpoints.get_last_step(timeline_id)
        cps = self.list_all(timeline_id)
        return max(cp.step for cp in cps) if cps else None

    def list_all(
        self, timeline_id: str, *, cutoff_step: int | None = None
    ) -> list[StepCheckpoint]:
        if not self._own(timeline_id):
            return self._o._base.checkpoints.list_all(
                timeline_id, cutoff_step=cutoff_step
            )
        effective, base_cutoff = self._o._cutoffs(cutoff_step)
        by_step: dict[int, StepCheckpoint] = {
            cp.step: cp
            for cp in self._o._base.checkpoints.list_all(
                self._o._parent_timeline_id, cutoff_step=base_cutoff
            )
        }
        for s, cp in self._o._bucket.checkpoints.items():
            if s <= effective:
                by_step[s] = cp
        return [by_step[s] for s in sorted(by_step)]


class _OverlayMetadataRepo:
    def __init__(self, overlay: SpeculativeStoreOverlay) -> None:
        self._o = overlay

    def _hidden(self, key: str) -> bool:
        if any(key.startswith(prefix) for prefix in self._o._metadata_prefixes):
            return True
        return key in self._o._metadata_deleted

    def get(self, key: str) -> str | None:
        if key in self._o._metadata:
            return self._o._metadata[key]
        if self._hidden(key):
            return None
        return self._o._base.metadata.get(key)

    def set(self, key: str, value: str) -> None:
        with self._o._lock:
            self._o._metadata[key] = value
            self._o._metadata_deleted.discard(key)
            self._o._record_metadata(_MetadataOp("set", key, value))

    def delete(self, key: str) -> bool:
        with self._o._lock:
            existed = (
                key in self._o._metadata
                or self._o._base.metadata.get(key) is not None
            )
            self._o._metadata.pop(key, None)
            self._o._metadata_deleted.add(key)
            self._o._record_metadata(_MetadataOp("delete", key))
            return existed

    def delete_prefix(self, prefix: str) -> int:
        with self._o._lock:
            keys = [k for k in self._o._metadata if k.startswith(prefix)]
            for k in keys:
                self._o._metadata.pop(k, None)
            self._o._metadata_prefixes.append(prefix)
            self._o._record_metadata(_MetadataOp("delete_prefix", prefix))
            return len(keys)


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
        if not self._own(timeline_id):
            return self._o._base.timelines.get(timeline_id)
        meta: dict[str, Any] = {
            "speculative": True,
            "fork_step": self._o._fork_step,
        }
        if self._o.label:
            meta["label"] = self._o.label
        return TimelineInfo(
            timeline_id=self._o.timeline_id,
            parent_id=self._o._parent_timeline_id,
            fork_step=self._o._fork_step,
            head_step=self._o.head_step,
            metadata=meta,
        )

    def list_all(self) -> list[TimelineInfo]:
        timelines = [
            tl
            for tl in self._o._base.timelines.list_all()
            if tl.timeline_id != self._o.timeline_id
        ]
        info = self.get(self._o.timeline_id)
        if info is not None:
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
        if not self._own(timeline_id):
            self._o._base.timelines.check_rollback_conflicts(timeline_id, target_step)

    def _invalidate_metadata(
        self,
        *,
        gt_step: int | None = None,
        exact_steps: set[int] | None = None,
    ) -> None:
        for key in invalidate_timeline_step_metadata_keys(
            self._o._metadata.items(),
            self._o.timeline_id,
            gt_step=gt_step,
            exact_steps=exact_steps,
        ):
            self._o.metadata.delete(key)

    def rollback_to(
        self, timeline_id: str, step: int, *, force: bool = False
    ) -> int:
        if not self._own(timeline_id):
            raise NotImplementedError(
                "Speculative overlays cannot roll back base-store timelines."
            )
        target = int(step)
        with self._o._lock:
            deleted = self._o._bucket.delete_where(lambda s: s > target)
            kept_ops: list[_WriteOp] = []
            rolled_back_ops: list[_WriteOp] = []
            for op in self._o._write_ops:
                if op.step is None or op.step <= target:
                    kept_ops.append(op)
                else:
                    rolled_back_ops.append(op)
            for op in reversed(rolled_back_ops):
                if op.kind == "episodes_delete":
                    self._o._undo_episodes_delete(op.payload, restore_max_step=target)
            self._o._write_ops = kept_ops
            self._o._cap = min(self._o._cap, target)
            self._invalidate_metadata(gt_step=target)
            self._o._revision_version += 1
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
        remove_steps = {int(s) for s in steps}
        if not remove_steps:
            return 0
        with self._o._lock:
            deleted = self._o._bucket.delete_where(lambda s: s in remove_steps)
            kept_ops: list[_WriteOp] = []
            rolled_back_ops: list[_WriteOp] = []
            for op in self._o._write_ops:
                if op.step is None or op.step not in remove_steps:
                    kept_ops.append(op)
                else:
                    rolled_back_ops.append(op)
            for op in reversed(rolled_back_ops):
                if op.kind == "episodes_delete":
                    self._o._undo_episodes_delete(
                        op.payload, restore_if_not_in=remove_steps
                    )
            self._o._write_ops = kept_ops
            self._invalidate_metadata(exact_steps=remove_steps)
            self._o._revision_version += 1
            return deleted

    def diff(
        self, timeline_a: str, timeline_b: str, *, at_step: int
    ) -> TimelineDiff:
        def _payload_map(tid: str) -> dict[str, dict[str, Any]]:
            if self._own(tid):
                return {
                    r["subject_key"]: r["payload"]
                    for r in self._o.graph.get_active_revisions(tid, at_step)
                }
            entities, aliases, edges = self._o._base.graph.get_active_state(
                tid, at_step, include_edges=True
            )
            parent = TimelineBucket(timeline_id=tid, parent_id=None, fork_step=None)
            for ent in entities:
                parent.revisions[("entity", ent.entity_id)] = _entity_to_parent_revs(
                    ent, tid
                )
            for al in aliases:
                rev = _alias_to_parent_rev(al, tid)
                parent.revisions[("alias", rev.subject_key)] = [rev]
            for edge in edges:
                revs = _edge_to_parent_revs(edge, tid)
                parent.revisions[("edge", revs[-1].subject_key)] = revs
            return {
                r["subject_key"]: r["payload"]
                for r in reduce_active_revisions([(parent, at_step, 0)], at_step)
            }

        return diff_revision_maps(_payload_map(timeline_a), _payload_map(timeline_b))


__all__ = ["SpeculativeStoreOverlay"]
