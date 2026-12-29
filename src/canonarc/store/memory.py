from __future__ import annotations

import contextlib
import copy
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..keys import edge_subject_key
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
    TimelineBucket,
    active_state_from_revisions,
    alias_from_revision_dict,
    apply_graph_patch_to_bucket,
    belief_from_update,
    belief_to_row,
    diff_revision_maps,
    edge_from_revision_dict,
    entity_from_revision_dict,
    filter_active_commitments,
    filter_queried_episodes,
    invalidate_timeline_step_metadata_keys,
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
from .protocols import TimelineBranchConflictError
from .records import (
    BeliefRow,
    EpisodeQuery,
    HistoryEntry,
    ObserverFilter,
    TargetObserversRow,
    TimelineDiff,
    WatermarkedRevisionRow,
)


class _MemoryState:
    """Shared mutable state for InMemoryBackend with structural sharing & RLock."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.tx_depth = 0
        self.tx_snapshot: tuple[
            dict[str, TimelineBucket],
            dict[str, str],
            int,
            int,
        ] | None = None
        self.next_rev_id = 1
        self.next_belief_id = 1
        self.global_version = 1
        self.metadata: dict[str, str] = {"schema_version": "4"}
        self.buckets: dict[str, TimelineBucket] = {
            "main": TimelineBucket(
                timeline_id="main",
                parent_id=None,
                fork_step=None,
                metadata={"description": "Primary timeline"},
            )
        }

    def bump(self, timeline_id: str) -> None:
        self.global_version += 1
        bucket = self.buckets.get(timeline_id)
        if bucket is not None:
            bucket.version += 1

    def revision_stamp(self, timeline_id: str) -> int:
        with self.lock:
            total = 0
            cur = timeline_id
            seen: set[str] = set()
            while cur in self.buckets and cur not in seen:
                seen.add(cur)
                b = self.buckets[cur]
                total += b.version
                if b.parent_id is None:
                    break
                cur = b.parent_id
            return total

    def lineage(
        self, timeline_id: str, cutoff_step: int | None
    ) -> list[tuple[TimelineBucket, int | None, int]]:
        chain: list[tuple[TimelineBucket, int | None, int]] = []
        cur_id: str | None = timeline_id
        max_step = cutoff_step
        depth = 0
        seen: set[str] = set()
        while cur_id is not None and cur_id not in seen:
            bucket = self.buckets.get(cur_id)
            if bucket is None:
                break
            seen.add(cur_id)
            chain.append((bucket, max_step, depth))
            if bucket.parent_id is None:
                break
            if max_step is None:
                max_step = bucket.fork_step
            elif bucket.fork_step is not None:
                max_step = min(max_step, bucket.fork_step)
            cur_id = bucket.parent_id
            depth += 1
        return chain

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        with self.lock:
            is_outermost = self.tx_depth == 0
            if is_outermost:
                self.tx_snapshot = (
                    {k: v.clone_shallow() for k, v in self.buckets.items()},
                    dict(self.metadata),
                    self.next_rev_id,
                    self.next_belief_id,
                )
            self.tx_depth += 1
            try:
                yield
            except BaseException:
                self.tx_depth -= 1
                if is_outermost and self.tx_snapshot is not None:
                    buckets, meta, next_rev, next_bel = self.tx_snapshot
                    self.buckets = buckets
                    self.metadata = meta
                    self.next_rev_id = next_rev
                    self.next_belief_id = next_bel
                    self.tx_snapshot = None
                raise
            else:
                self.tx_depth -= 1
                if is_outermost:
                    self.tx_snapshot = None

    def invalidate_step_scoped_metadata(
        self,
        timeline_id: str,
        *,
        gt_step: int | None = None,
        exact_steps: set[int] | None = None,
    ) -> None:
        keys = invalidate_timeline_step_metadata_keys(
            self.metadata.items(),
            timeline_id,
            gt_step=gt_step,
            exact_steps=exact_steps,
        )
        for key in keys:
            self.metadata.pop(key, None)


class InMemoryGraphRepo:
    """Structural-sharing in-memory implementation of GraphRepo."""

    def __init__(self, state: _MemoryState) -> None:
        self._s = state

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
        with self._s.lock:
            return reduce_active_revisions(
                self._s.lineage(timeline_id, cutoff_step),
                cutoff_step,
                record_type=record_type,
                subject_key=subject_key,
                source_id=source_id,
                target_id=target_id,
                relation_type=relation_type,
            )

    def get_entity(
        self, timeline_id: str, entity_id: str, *, cutoff_step: int
    ) -> EntityRecord | None:
        revs = self.get_active_revisions(
            timeline_id, cutoff_step, record_type="entity", subject_key=entity_id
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
        subject_key = edge_subject_key(source_id, target_id, relation_type)
        revs = self.get_active_revisions(
            timeline_id, cutoff_step, record_type="edge", subject_key=subject_key
        )
        if revs:
            return edge_from_revision_dict(revs[0], default_relation=relation_type)
        if relation_type == "stance":
            legacy_revs = self.get_active_revisions(
                timeline_id,
                cutoff_step,
                record_type="edge",
                subject_key=f"{source_id}->{target_id}",
            )
            if legacy_revs:
                return edge_from_revision_dict(
                    legacy_revs[0], default_relation=relation_type
                )
        return None

    def get_edges_between(
        self, timeline_id: str, source_id: str, target_id: str, *, cutoff_step: int
    ) -> list[DirectedEdgeRecord]:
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
        return active_state_from_revisions(
            self.get_active_revisions(timeline_id, cutoff_step),
            edge_types=edge_types,
            include_edges=include_edges,
        )

    def _alloc_rev_id(self) -> int:
        rid = self._s.next_rev_id
        self._s.next_rev_id += 1
        return rid

    def apply_patch(self, timeline_id: str, step: int, patch: GraphPatch) -> None:
        with self._s.transaction():
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                raise ValueError(f"Timeline '{timeline_id}' does not exist.")

            def _get_alias_payload(skey: str, st: int) -> dict[str, Any] | None:
                existing = self.get_active_revisions(
                    timeline_id, st, record_type="alias", subject_key=skey
                )
                return existing[0]["payload"] if existing else None

            apply_graph_patch_to_bucket(
                bucket,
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
            self._s.bump(timeline_id)

    def get_history(
        self,
        timeline_id: str,
        subject_key: str,
        *,
        record_type: str | None = None,
    ) -> list[HistoryEntry]:
        with self._s.lock:
            return reduce_history(
                self._s.lineage(timeline_id, None),
                subject_key,
                record_type=record_type,
            )


class InMemoryEpistemicRepo:
    """Structural-sharing in-memory implementation of EpistemicRepo."""

    def __init__(self, state: _MemoryState) -> None:
        self._s = state

    def _insert_in_tx(
        self,
        bucket: TimelineBucket,
        step: int,
        updates: Sequence[EpistemicUpdate],
        embeddings: Mapping[int, bytes] | None = None,
    ) -> list[int]:
        ids: list[int] = []
        for idx, upd in enumerate(updates):
            bid = self._s.next_belief_id
            self._s.next_belief_id += 1
            bucket.epistemics.append(
                belief_from_update(
                    bid,
                    bucket.timeline_id,
                    step,
                    upd,
                    (embeddings or {}).get(idx, b""),
                )
            )
            ids.append(bid)
        return ids

    def record_updates(
        self,
        timeline_id: str,
        step: int,
        updates: Sequence[EpistemicUpdate],
        *,
        embeddings: Mapping[int, bytes] | None = None,
    ) -> list[int]:
        if not updates:
            return []
        with self._s.transaction():
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                raise ValueError(f"Timeline '{timeline_id}' does not exist.")
            ids = self._insert_in_tx(bucket, step, updates, embeddings)
            self._s.bump(timeline_id)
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
        with self._s.lock:
            rows = select_latest_beliefs(
                self._s.lineage(timeline_id, cutoff_step),
                observer_chain,
                target_types=target_types,
                target_keys=target_keys,
                include_inactive=include_inactive,
            )
        return [belief_to_row(b) for b in rows]

    def resolve_watermarked_graph(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] = ("entity", "edge", "alias"),
    ) -> list[WatermarkedRevisionRow]:
        with self._s.lock:
            lineage = self._s.lineage(timeline_id, cutoff_step)
            beliefs = select_latest_beliefs(
                lineage, observer_chain, target_types=target_types
            )
            return reduce_watermarked_graph(lineage, cutoff_step, beliefs)

    def get_known_episode_beliefs(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_filter: ObserverFilter,
        *,
        episode_ids: Sequence[str] | None = None,
    ) -> dict[str, list[BeliefRow]]:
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
        rows: list[tuple[int, KernelBelief]] = []
        with self._s.lock:
            for bucket, max_step, depth in self._s.lineage(timeline_id, cutoff_step):
                for b in bucket.epistemics:
                    if max_step is not None and b.step > max_step:
                        continue
                    if b.target_type == target_type and b.target_key == target_key:
                        rows.append((depth, b))
        rows.sort(key=lambda pair: (pair[1].step, -pair[0], pair[1].id))
        return reduce_target_observers([b for _, b in rows])

    def list_observer_chains(
        self, timeline_id: str, cutoff_step: int | None
    ) -> list[list[str]]:
        beliefs: list[KernelBelief] = []
        with self._s.lock:
            for bucket, max_step, _ in self._s.lineage(timeline_id, cutoff_step):
                for b in bucket.epistemics:
                    if max_step is None or b.step <= max_step:
                        beliefs.append(b)
        return reduce_observer_chains(beliefs)

    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int:
        with self._s.lock:
            all_rows: list[tuple[int, KernelBelief]] = []
            for bucket, max_step, depth in self._s.lineage(timeline_id, step):
                for b in bucket.epistemics:
                    if max_step is None or b.step <= max_step:
                        all_rows.append((depth, b))
        all_rows.sort(key=lambda pair: (pair[1].step, -pair[0], pair[1].id))
        rewrites, suppress = plan_epistemic_entity_migration(
            [b for _, b in all_rows], duplicate_id, canonical_id
        )
        if dry_run or (not rewrites and not suppress):
            return len(rewrites)
        with self._s.transaction():
            bucket = self._s.buckets[timeline_id]
            if rewrites:
                self._insert_in_tx(
                    bucket,
                    step,
                    [u for u, _ in rewrites],
                    {i: emb for i, (_, emb) in enumerate(rewrites) if emb},
                )
            if suppress:
                self._insert_in_tx(bucket, step, suppress)
            self._s.bump(timeline_id)
        return len(rewrites)


class InMemoryEpisodeRepo:
    """Structural-sharing in-memory implementation of EpisodeRepo."""

    def __init__(self, state: _MemoryState, epistemics: InMemoryEpistemicRepo) -> None:
        self._s = state
        self._epistemics = epistemics

    def insert(
        self,
        timeline_id: str,
        episodes: Sequence[tuple[EpisodeRecord, bytes]],
    ) -> list[EpisodeRecord]:
        if not episodes:
            return []
        stored: list[EpisodeRecord] = []
        with self._s.transaction():
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                raise ValueError(f"Timeline '{timeline_id}' does not exist.")
            max_seq_by_step: dict[int, int] = {}
            for ep, emb in episodes:
                ep_id = ep.episode_id or f"ep_{ep.step}_{uuid.uuid4().hex[:8]}"
                if ep.seq > 0:
                    ep_seq = ep.seq
                    if ep.step in max_seq_by_step and ep_seq > max_seq_by_step[ep.step]:
                        max_seq_by_step[ep.step] = ep_seq
                else:
                    existing = bucket.episodes.get(ep_id)
                    if existing is not None and existing[0].seq > 0:
                        ep_seq = existing[0].seq
                    else:
                        if ep.step not in max_seq_by_step:
                            max_seq_by_step[ep.step] = max(
                                (r.seq for r, _ in bucket.episodes.values() if r.step == ep.step),
                                default=0,
                            )
                        max_seq_by_step[ep.step] += 1
                        ep_seq = max_seq_by_step[ep.step]
                rec = ep.model_copy(
                    update={"episode_id": ep_id, "timeline_id": timeline_id, "seq": ep_seq}
                )
                bucket.episodes[ep_id] = (rec, emb)
                stored.append(rec)
            self._s.bump(timeline_id)
        return stored

    def delete(self, timeline_id: str, episode_ids: Sequence[str]) -> int:
        ids = {eid for eid in episode_ids if eid}
        if not ids:
            return 0
        with self._s.transaction():
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                return 0
            deleted = 0
            for eid in ids:
                if bucket.episodes.pop(eid, None) is not None:
                    deleted += 1
            kept = [
                b
                for b in bucket.epistemics
                if not (b.target_type == "episode" and b.target_key in ids)
            ]
            deleted += len(bucket.epistemics) - len(kept)
            bucket.epistemics = kept
            if deleted:
                self._s.bump(timeline_id)
            return deleted

    def get_lineage_candidates(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        query: EpisodeQuery | None = None,
    ) -> list[tuple[EpisodeRecord, bytes]]:
        q = query if query is not None else EpisodeQuery()
        if q.episode_ids is not None and len(q.episode_ids) == 0:
            return []
        ep_filter = set(q.episode_ids) if q.episode_ids is not None else None
        winners: dict[str, tuple[int, EpisodeRecord, bytes]] = {}
        with self._s.lock:
            for bucket, max_step, depth in self._s.lineage(timeline_id, cutoff_step):
                items_iter = (
                    [(eid, bucket.episodes[eid]) for eid in ep_filter if eid in bucket.episodes]
                    if ep_filter is not None
                    else list(bucket.episodes.items())
                )
                for eid, (rec, emb) in items_iter:
                    if max_step is not None and rec.step > max_step:
                        continue
                    prev = winners.get(eid)
                    rank = (depth, -rec.step, -rec.seq)
                    if prev is None or rank < (prev[0], -prev[1].step, -prev[1].seq):
                        winners[eid] = (depth, rec, emb)

        visible: set[str] | None = None
        if q.observer_filter is not None and not q.observer_filter.is_empty:
            known = self._epistemics.get_known_episode_beliefs(
                timeline_id,
                cutoff_step,
                q.observer_filter,
                episode_ids=list(winners.keys()) if winners else None,
            )
            visible = set(known)
        return rank_and_limit_episode_candidates(
            [(rec, emb) for _, rec, emb in winners.values()],
            q,
            visible_episode_ids=visible,
        )

    def get(
        self, timeline_id: str, episode_id: str, *, cutoff_step: int | None = None
    ) -> EpisodeRecord | None:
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
        q = query if query is not None else EpisodeQuery()
        candidates = [
            ep
            for ep, _ in self.get_lineage_candidates(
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
        updates = plan_episode_entity_migration(
            self.get_lineage_candidates(timeline_id, step),
            duplicate_id,
            canonical_id,
            target_timeline_id=timeline_id,
        )
        if dry_run or not updates:
            return len(updates)
        with self._s.transaction():
            bucket = self._s.buckets[timeline_id]
            for rec, emb in updates:
                bucket.episodes[rec.episode_id] = (rec, emb)
            self._s.bump(timeline_id)
        return len(updates)


class InMemoryVoiceRepo:
    """Structural-sharing in-memory implementation of VoiceRepo."""

    def __init__(self, state: _MemoryState) -> None:
        self._s = state

    def insert(
        self, timeline_id: str, exemplars: Sequence[tuple[VoiceExemplar, bytes]]
    ) -> None:
        with self._s.transaction():
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                raise ValueError(f"Timeline '{timeline_id}' does not exist.")
            for ex, emb in exemplars:
                ex_id = ex.exemplar_id or f"vox_{uuid.uuid4().hex[:12]}"
                rec = ex.model_copy(update={"exemplar_id": ex_id, "timeline_id": timeline_id})
                bucket.voice[ex_id] = (rec, emb)
            if exemplars:
                self._s.bump(timeline_id)

    def get_lineage(
        self, timeline_id: str, cutoff_step: int | None, speaker_id: str
    ) -> list[tuple[VoiceExemplar, bytes]]:
        winners: dict[str, tuple[int, VoiceExemplar, bytes]] = {}
        with self._s.lock:
            for bucket, max_step, depth in self._s.lineage(timeline_id, cutoff_step):
                for ex_id, (ex, emb) in bucket.voice.items():
                    if ex.speaker_id != speaker_id:
                        continue
                    if max_step is not None and ex.step > max_step:
                        continue
                    prev = winners.get(ex_id)
                    if prev is None or (depth, -ex.step) < (prev[0], -prev[1].step):
                        winners[ex_id] = (depth, ex, emb)
        items = [(ex, emb) for _, ex, emb in winners.values()]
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
        winners: dict[str, tuple[int, VoiceExemplar, bytes]] = {}
        with self._s.lock:
            for bucket, max_step, depth in self._s.lineage(timeline_id, step):
                for ex_id, (ex, emb) in bucket.voice.items():
                    if max_step is not None and ex.step > max_step:
                        continue
                    prev = winners.get(ex_id)
                    if prev is None or (depth, -ex.step) < (prev[0], -prev[1].step):
                        winners[ex_id] = (depth, ex, emb)
        updates = plan_voice_entity_migration(
            [(ex, emb) for _, ex, emb in winners.values()],
            duplicate_id,
            canonical_id,
            target_timeline_id=timeline_id,
        )
        if dry_run or not updates:
            return len(updates)
        with self._s.transaction():
            bucket = self._s.buckets[timeline_id]
            for rec, emb in updates:
                assert rec.exemplar_id is not None
                bucket.voice[rec.exemplar_id] = (rec, emb)
            self._s.bump(timeline_id)
        return len(updates)


class InMemoryCommitmentRepo:
    """Structural-sharing in-memory implementation of CommitmentRepo."""

    def __init__(self, state: _MemoryState) -> None:
        self._s = state

    def record(
        self, timeline_id: str, commitments: Sequence[CommitmentRecord]
    ) -> list[CommitmentRecord]:
        if not commitments:
            return []
        with self._s.transaction():
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                raise ValueError(f"Timeline '{timeline_id}' does not exist.")
            for rec in commitments:
                bucket.commitments[(rec.commitment_id, int(rec.step))] = rec
            self._s.bump(timeline_id)
        return list(commitments)

    def _latest(self, timeline_id: str, cutoff_step: int | None) -> dict[str, CommitmentRecord]:
        winners: dict[str, tuple[int, CommitmentRecord]] = {}
        with self._s.lock:
            for bucket, max_step, depth in self._s.lineage(timeline_id, cutoff_step):
                for (cid, step), rec in bucket.commitments.items():
                    if max_step is not None and step > max_step:
                        continue
                    prev = winners.get(cid)
                    if prev is None or (depth, -step) < (prev[0], -prev[1].step):
                        winners[cid] = (depth, rec)
        return {cid: rec for cid, (_, rec) in winners.items()}

    def get(
        self, timeline_id: str, commitment_id: str, *, cutoff_step: int | None = None
    ) -> CommitmentRecord | None:
        return self._latest(timeline_id, cutoff_step).get(commitment_id)

    def list_active(
        self,
        timeline_id: str,
        cutoff_step: int | None = None,
        *,
        actor_id: str | None = None,
        include_inactive: bool = False,
        observer_filter: ObserverFilter | None = None,
    ) -> list[CommitmentRecord]:
        return filter_active_commitments(
            self._latest(timeline_id, cutoff_step),
            cutoff_step,
            actor_id=actor_id,
            include_inactive=include_inactive,
            observer_filter=observer_filter,
        )


class InMemoryCheckpointRepo:
    """Structural-sharing in-memory implementation of CheckpointRepo."""

    def __init__(self, state: _MemoryState) -> None:
        self._s = state

    def record(
        self,
        timeline_id: str,
        step: int,
        *,
        content_hash: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> StepCheckpoint:
        cp = StepCheckpoint(
            timeline_id=timeline_id,
            step=int(step),
            content_hash=content_hash,
            metadata=dict(metadata) if metadata else {},
        )
        with self._s.transaction():
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                raise ValueError(f"Timeline '{timeline_id}' does not exist.")
            bucket.checkpoints[int(step)] = cp
            self._s.bump(timeline_id)
        return cp

    def get(self, timeline_id: str, step: int) -> StepCheckpoint | None:
        with self._s.lock:
            for bucket, max_step, _ in self._s.lineage(timeline_id, step):
                if max_step is not None and step > max_step:
                    continue
                if step in bucket.checkpoints:
                    return bucket.checkpoints[step]
        return None

    def get_last_step(self, timeline_id: str) -> int | None:
        steps: list[int] = []
        with self._s.lock:
            for bucket, max_step, _ in self._s.lineage(timeline_id, None):
                for s in bucket.checkpoints:
                    if max_step is None or s <= max_step:
                        steps.append(s)
        return max(steps) if steps else None

    def list_all(
        self, timeline_id: str, *, cutoff_step: int | None = None
    ) -> list[StepCheckpoint]:
        winners: dict[int, StepCheckpoint] = {}
        with self._s.lock:
            for bucket, max_step, _ in self._s.lineage(timeline_id, cutoff_step):
                for s, cp in bucket.checkpoints.items():
                    if max_step is not None and s > max_step:
                        continue
                    winners.setdefault(s, cp)
        return [winners[s] for s in sorted(winners)]


class InMemoryMetadataRepo:
    """In-memory implementation of MetadataRepo."""

    def __init__(self, state: _MemoryState) -> None:
        self._s = state

    def get(self, key: str) -> str | None:
        with self._s.lock:
            return self._s.metadata.get(key)

    def set(self, key: str, value: str) -> None:
        with self._s.transaction():
            self._s.metadata[key] = value

    def delete(self, key: str) -> bool:
        with self._s.transaction():
            return self._s.metadata.pop(key, None) is not None

    def delete_prefix(self, prefix: str) -> int:
        with self._s.transaction():
            keys = [k for k in self._s.metadata if k.startswith(prefix)]
            for k in keys:
                self._s.metadata.pop(k, None)
            return len(keys)


class InMemoryTimelineRepo:
    """Structural-sharing in-memory implementation of TimelineRepo."""

    def __init__(self, state: _MemoryState, graph: InMemoryGraphRepo) -> None:
        self._s = state
        self._graph = graph

    def create(
        self,
        timeline_id: str,
        *,
        parent_id: str | None = None,
        fork_step: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TimelineInfo:
        if parent_id is not None and fork_step is None:
            raise ValueError("fork_step is required when parent_id is specified.")
        meta = dict(metadata) if metadata else {}
        with self._s.transaction():
            if timeline_id in self._s.buckets:
                raise ValueError(f"Timeline '{timeline_id}' already exists.")
            if parent_id is not None and parent_id not in self._s.buckets:
                raise ValueError(f"Parent timeline '{parent_id}' does not exist.")
            self._s.buckets[timeline_id] = TimelineBucket(
                timeline_id=timeline_id,
                parent_id=parent_id,
                fork_step=int(fork_step) if fork_step is not None else None,
                metadata=meta,
            )
            self._s.bump(timeline_id)
        return TimelineInfo(
            timeline_id=timeline_id,
            parent_id=parent_id,
            fork_step=int(fork_step) if fork_step is not None else None,
            head_step=int(fork_step) if fork_step is not None else 0,
            metadata=meta,
        )

    def get(self, timeline_id: str) -> TimelineInfo | None:
        with self._s.lock:
            b = self._s.buckets.get(timeline_id)
            if b is None:
                return None
            max_s = b.max_step()
            head = max_s if max_s is not None else (b.fork_step if b.fork_step is not None else 0)
            return TimelineInfo(
                timeline_id=b.timeline_id,
                parent_id=b.parent_id,
                fork_step=b.fork_step,
                head_step=int(head),
                metadata=dict(b.metadata),
            )

    def list_all(self) -> list[TimelineInfo]:
        with self._s.lock:
            out: list[TimelineInfo] = []
            for b in self._s.buckets.values():
                max_s = b.max_step()
                head = max_s if max_s is not None else (b.fork_step if b.fork_step is not None else 0)
                out.append(
                    TimelineInfo(
                        timeline_id=b.timeline_id,
                        parent_id=b.parent_id,
                        fork_step=b.fork_step,
                        head_step=int(head),
                        metadata=dict(b.metadata),
                    )
                )
            return out

    def check_rollback_conflicts(self, timeline_id: str, target_step: int) -> None:
        with self._s.lock:
            for b in self._s.buckets.values():
                if (
                    b.parent_id == timeline_id
                    and b.fork_step is not None
                    and b.fork_step > target_step
                ):
                    raise TimelineBranchConflictError(
                        f"Cannot roll back '{timeline_id}' to step {target_step}: child branch "
                        f"'{b.timeline_id}' forked at step {b.fork_step}. "
                        "Pass force=True to override."
                    )

    def rollback_to(self, timeline_id: str, step: int, *, force: bool = False) -> int:
        with self._s.transaction():
            if not force:
                self.check_rollback_conflicts(timeline_id, step)
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                return 0
            deleted = bucket.delete_where(lambda s: s > step)
            self._s.invalidate_step_scoped_metadata(timeline_id, gt_step=step)
            self._s.bump(timeline_id)
            return deleted

    def delete_steps(
        self, timeline_id: str, steps: Sequence[int], *, force: bool = False
    ) -> int:
        unique_steps = sorted({int(s) for s in steps})
        if not unique_steps:
            return 0
        remove_set = set(unique_steps)
        with self._s.transaction():
            if not force:
                min_step = unique_steps[0]
                for b in self._s.buckets.values():
                    if b.parent_id == timeline_id and b.fork_step is not None and b.fork_step >= min_step:
                        raise TimelineBranchConflictError(
                            f"Cannot delete step(s) {unique_steps} on '{timeline_id}': child branch "
                            f"'{b.timeline_id}' forked at step {b.fork_step}. "
                            "Pass force=True to override."
                        )
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                return 0
            deleted = bucket.delete_where(lambda s: s in remove_set)
            self._s.invalidate_step_scoped_metadata(timeline_id, exact_steps=remove_set)
            self._s.bump(timeline_id)
            return deleted

    def delete(self, timeline_id: str, *, cascade: bool = False) -> int:
        if timeline_id == "main":
            raise ValueError("Cannot delete the primary 'main' timeline.")
        with self._s.transaction():
            if timeline_id not in self._s.buckets:
                raise ValueError(f"Timeline '{timeline_id}' does not exist.")
            direct = [
                b.timeline_id for b in self._s.buckets.values() if b.parent_id == timeline_id
            ]
            if direct and not cascade:
                raise TimelineBranchConflictError(
                    f"Cannot delete timeline '{timeline_id}': child branches exist "
                    f"({', '.join(direct)}). Pass cascade=True to delete descendants."
                )
            to_delete: list[str] = [timeline_id]
            queue = list(direct)
            while queue:
                cid = queue.pop(0)
                to_delete.append(cid)
                queue.extend(
                    b.timeline_id for b in self._s.buckets.values() if b.parent_id == cid
                )
            deleted = 0
            for tid in reversed(to_delete):
                self._s.invalidate_step_scoped_metadata(tid)
                b = self._s.buckets.pop(tid)
                deleted += (
                    sum(len(v) for v in b.revisions.values())
                    + len(b.episodes)
                    + len(b.epistemics)
                    + len(b.voice)
                    + len(b.commitments)
                    + len(b.checkpoints)
                    + 1
                )
                self._s.bump(tid)
            return deleted

    def diff(self, timeline_a: str, timeline_b: str, *, at_step: int) -> TimelineDiff:
        revs_a = {
            r["subject_key"]: r["payload"]
            for r in self._graph.get_active_revisions(timeline_a, at_step)
        }
        revs_b = {
            r["subject_key"]: r["payload"]
            for r in self._graph.get_active_revisions(timeline_b, at_step)
        }
        return diff_revision_maps(revs_a, revs_b)

    def export_snapshot(
        self,
        timeline_id: str,
        target_path: str | Path,
        *,
        at_step: int,
    ) -> Path:
        from .sqlite._export import export_memory_snapshot_to_sqlite

        with self._s.lock:
            lineage = self._s.lineage(timeline_id, at_step)
            active_revs = self._graph.get_active_revisions(timeline_id, at_step)
            lineage_commitments = InMemoryCommitmentRepo(self._s).list_active(
                timeline_id, cutoff_step=at_step, include_inactive=True
            )
            return export_memory_snapshot_to_sqlite(
                target_path,
                at_step=at_step,
                lineage=lineage,
                active_revs=active_revs,
                lineage_commitments=lineage_commitments,
            )


class InMemoryBackend:
    """Pure-Python structural-sharing StorageBackend for high-speed ephemeral simulations."""

    def __init__(self) -> None:
        self._s = _MemoryState()
        self.graph = InMemoryGraphRepo(self._s)
        self.epistemics = InMemoryEpistemicRepo(self._s)
        self.episodes = InMemoryEpisodeRepo(self._s, self.epistemics)
        self.voice = InMemoryVoiceRepo(self._s)
        self.commitments = InMemoryCommitmentRepo(self._s)
        self.checkpoints = InMemoryCheckpointRepo(self._s)
        self.metadata = InMemoryMetadataRepo(self._s)
        self.timelines = InMemoryTimelineRepo(self._s, self.graph)

    @property
    def reindex(self) -> None:
        return None

    def revision_stamp(self, timeline_id: str) -> int:
        return self._s.revision_stamp(timeline_id)

    def list_mutation_steps(
        self, timeline_id: str, *, start_step: int, end_step: int
    ) -> list[int]:
        steps: set[int] = set()
        with self._s.lock:
            for bucket, max_step, _ in self._s.lineage(timeline_id, None):
                for rev_list in bucket.revisions.values():
                    for r in rev_list:
                        if max_step is None or r.step <= max_step:
                            steps.add(r.step)
                for rec, _ in bucket.episodes.values():
                    if max_step is None or rec.step <= max_step:
                        steps.add(rec.step)
                for b in bucket.epistemics:
                    if max_step is None or b.step <= max_step:
                        steps.add(b.step)
                for c in bucket.commitments.values():
                    if max_step is None or c.step <= max_step:
                        steps.add(c.step)
        return sorted(s for s in steps if start_step <= s <= end_step)

    def transaction(self) -> contextlib.AbstractContextManager[None]:
        return self._s.transaction()

    def close(self) -> None:
        """No-op: in-memory backend holds no external resources."""

    def dump_raw(self) -> dict[str, Any]:
        """Exports the raw lineage state for SQLite serialization."""
        with self._s.lock:
            ordered_ids: list[str] = []
            visited: set[str] = set()

            def _visit(tid: str) -> None:
                if tid in visited:
                    return
                b = self._s.buckets[tid]
                if b.parent_id is not None and b.parent_id in self._s.buckets:
                    _visit(b.parent_id)
                visited.add(tid)
                ordered_ids.append(tid)

            for tid in sorted(self._s.buckets):
                _visit(tid)

            timelines_out: list[dict[str, Any]] = []
            for tid in ordered_ids:
                b = self._s.buckets[tid]
                all_revs: list[dict[str, Any]] = []
                for rev_list in b.revisions.values():
                    for r in rev_list:
                        all_revs.append(
                            {
                                "revision_id": r.revision_id,
                                "step": r.step,
                                "record_type": r.record_type,
                                "subject_key": r.subject_key,
                                "relation_type": r.relation_type,
                                "source_id": r.source_id,
                                "target_id": r.target_id,
                                "is_tombstone": int(r.is_tombstone),
                                "valid_until_step": r.valid_until_step,
                                "payload": copy.deepcopy(r.payload),
                            }
                        )
                all_revs.sort(key=lambda item: item["revision_id"])
                timelines_out.append(
                    {
                        "timeline_id": b.timeline_id,
                        "parent_id": b.parent_id,
                        "fork_step": b.fork_step,
                        "metadata": dict(b.metadata),
                        "revisions": all_revs,
                        "episodes": list(b.episodes.values()),
                        "epistemics": [
                            {
                                "id": epi.id,
                                "step": epi.step,
                                "scope": epi.scope,
                                "observer_chain": epi.observer_chain,
                                "belief_order": epi.belief_order,
                                "target_type": epi.target_type,
                                "target_key": epi.target_key,
                                "status": epi.status,
                                "source": epi.source,
                                "representation": epi.representation,
                                "as_of_step": epi.as_of_step,
                                "believed_payload": (
                                    copy.deepcopy(epi.believed_payload)
                                    if epi.believed_payload is not None
                                    else None
                                ),
                                "is_deceptive": int(epi.is_deceptive),
                                "believed_embedding": epi.believed_embedding,
                                "metadata": dict(epi.metadata),
                                "group_members": sorted(epi.group_members),
                            }
                            for epi in sorted(b.epistemics, key=lambda item: item.id)
                        ],
                        "voice": list(b.voice.values()),
                        "commitments": list(b.commitments.values()),
                        "checkpoints": list(b.checkpoints.values()),
                    }
                )
            return {
                "metadata": dict(self._s.metadata),
                "timelines": timelines_out,
            }

    def export_sqlite(self, target_path: str | Path) -> Path:
        """Serializes all timelines and history in this in-memory backend to SQLite."""
        from .sqlite._export import write_raw_dump_to_sqlite

        return write_raw_dump_to_sqlite(target_path, self.dump_raw())


__all__ = [
    "InMemoryBackend",
    "InMemoryCheckpointRepo",
    "InMemoryCommitmentRepo",
    "InMemoryEpisodeRepo",
    "InMemoryEpistemicRepo",
    "InMemoryGraphRepo",
    "InMemoryMetadataRepo",
    "InMemoryTimelineRepo",
    "InMemoryVoiceRepo",
]
