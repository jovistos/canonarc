from __future__ import annotations

import contextlib
import copy
import json
import re
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

from ..keys import (
    alias_subject_key,
    canonical_observer_chain,
    edge_subject_key,
    parse_alias_subject_key,
    parse_edge_subject_key,
    parse_observer_chain,
)
from ..models import (
    AliasInput,
    AliasRecord,
    CommitmentRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeRecord,
    EpistemicSource,
    EpistemicUpdate,
    GraphPatch,
    StepCheckpoint,
    TargetType,
    TimelineInfo,
    VoiceExemplar,
)
from .protocols import TimelineBranchConflictError
from .records import (
    BeliefRow,
    EpisodeQuery,
    HistoryEntry,
    ObserverFilter,
    TargetObserversRow,
    TimelineDiff,
    TimelineDiffChange,
    WatermarkedRevisionRow,
    commitment_is_active_at,
    commitment_visible_to,
)


@dataclass(frozen=True, slots=True)
class _MemGraphRev:
    revision_id: int
    timeline_id: str
    step: int
    record_type: str
    subject_key: str
    relation_type: str | None
    source_id: str | None
    target_id: str | None
    is_tombstone: bool
    valid_until_step: int | None
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _MemBelief:
    id: int
    timeline_id: str
    step: int
    scope: str
    observer_chain: str
    belief_order: int
    target_type: TargetType
    target_key: str
    status: str
    source: EpistemicSource
    representation: str
    as_of_step: int | None
    believed_payload: dict[str, Any] | None
    is_deceptive: bool
    believed_embedding: bytes
    metadata: dict[str, Any]
    group_members: frozenset[str] = frozenset()


@dataclass
class _TimelineBucket:
    timeline_id: str
    parent_id: str | None
    fork_step: int | None
    metadata: dict[str, Any] = field(default_factory=dict)
    revisions: dict[tuple[str, str], list[_MemGraphRev]] = field(default_factory=dict)
    episodes: dict[str, tuple[EpisodeRecord, bytes]] = field(default_factory=dict)
    epistemics: list[_MemBelief] = field(default_factory=list)
    voice: dict[str, tuple[VoiceExemplar, bytes]] = field(default_factory=dict)
    commitments: dict[tuple[str, int], CommitmentRecord] = field(default_factory=dict)
    checkpoints: dict[int, StepCheckpoint] = field(default_factory=dict)
    version: int = 0

    def clone_shallow(self) -> _TimelineBucket:
        return _TimelineBucket(
            timeline_id=self.timeline_id,
            parent_id=self.parent_id,
            fork_step=self.fork_step,
            metadata=dict(self.metadata),
            revisions={k: list(v) for k, v in self.revisions.items()},
            episodes=dict(self.episodes),
            epistemics=list(self.epistemics),
            voice=dict(self.voice),
            commitments=dict(self.commitments),
            checkpoints=dict(self.checkpoints),
            version=self.version,
        )

    def max_step(self) -> int | None:
        steps: list[int] = []
        for rev_list in self.revisions.values():
            if rev_list:
                steps.append(max(r.step for r in rev_list))
        if self.episodes:
            steps.append(max(ep.step for ep, _ in self.episodes.values()))
        if self.epistemics:
            steps.append(max(b.step for b in self.epistemics))
        if self.voice:
            steps.append(max(ex.step for ex, _ in self.voice.values()))
        if self.commitments:
            steps.append(max(c.step for c in self.commitments.values()))
        if self.checkpoints:
            steps.append(max(self.checkpoints))
        return max(steps) if steps else None


def _fast_copy(value: Any) -> Any:
    """Fast copy for JSON-like dicts/lists without copy.deepcopy dispatch overhead."""
    if type(value) is dict:
        return {k: _fast_copy(v) for k, v in value.items()}
    if type(value) is list:
        return [_fast_copy(v) for v in value]
    return value


def _pack_edge_payload(
    state: dict[str, Any],
    *,
    caused_by_episode_id: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    payload = dict(state)
    if caused_by_episode_id is not None or reason is not None:
        payload["_provenance"] = {
            "caused_by_episode_id": caused_by_episode_id,
            "reason": reason,
        }
    return payload


def _unpack_edge_payload(
    raw_payload: dict[str, Any],
) -> tuple[dict[str, Any], str | None, str | None]:
    state = dict(raw_payload)
    prov = state.pop("_provenance", None)
    if isinstance(prov, dict):
        return state, prov.get("caused_by_episode_id"), prov.get("reason")
    return state, None, None


def _decode_revision_state(
    record_type: str,
    payload: dict[str, Any],
    *,
    source_id: str | None = None,
) -> dict[str, Any]:
    if record_type == "entity":
        state = payload.get("state", {})
        return dict(state) if isinstance(state, dict) else {}
    if record_type == "edge":
        state, _, _ = _unpack_edge_payload(payload)
        state.pop("_invalidated_by_predicates", None)
        state.pop("_salience_half_life", None)
        return state
    if record_type == "alias":
        out: dict[str, Any] = {
            "alias": payload.get("alias"),
            "entity_id": source_id,
            "kind": payload.get("kind", "epithet"),
        }
        if payload.get("persona_name") is not None:
            out["persona_name"] = payload.get("persona_name")
        return out
    return dict(payload)


def _remap_target_key(
    target_type: str,
    target_key: str,
    dup_id: str,
    canon_id: str,
) -> str | None:
    if target_type == "entity":
        return canon_id if target_key == dup_id else None
    if target_type == "edge":
        parsed = parse_edge_subject_key(target_key)
        if parsed is None:
            return None
        new_src = canon_id if parsed.source_id == dup_id else parsed.source_id
        new_tgt = canon_id if parsed.target_id == dup_id else parsed.target_id
        if new_src == parsed.source_id and new_tgt == parsed.target_id:
            return None
        return edge_subject_key(new_src, new_tgt, parsed.relation_type)
    if target_type == "alias":
        parsed_a = parse_alias_subject_key(target_key)
        if parsed_a is None or parsed_a.entity_id != dup_id:
            return None
        return alias_subject_key(canon_id, parsed_a.alias)
    return None


def _query_tokens(text: str, *, max_terms: int = 12) -> set[str]:
    if not text:
        return set()
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9_]{2,}", text):
        low = tok.lower()
        if low in seen:
            continue
        seen.add(low)
        tokens.append(low)
        if len(tokens) >= max_terms:
            break
    return set(tokens)


def _belief_matches_chain(
    b: _MemBelief,
    chain_str: str,
    unique_agents: set[str],
) -> bool:
    if b.scope == "chain":
        return b.observer_chain == chain_str
    if b.scope == "public":
        return True
    if b.scope == "group":
        return unique_agents.issubset(b.group_members)
    return False


def _merge_observer_state(
    prev: tuple[str, bool, EpistemicSource] | None,
    st: str,
    deceptive: bool,
    src: EpistemicSource,
) -> tuple[str, bool, EpistemicSource]:
    if (
        prev is not None
        and prev[0] == "active"
        and not prev[1]
        and prev[2] == "perception"
        and st == "active"
        and not deceptive
    ):
        return (st, deceptive, "perception")
    return (st, deceptive, src)


class _MemoryState:
    """Shared mutable state for InMemoryBackend with structural sharing & RLock."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.tx_depth = 0
        self.tx_snapshot: tuple[
            dict[str, _TimelineBucket],
            dict[str, str],
            int,
            int,
        ] | None = None
        self.next_rev_id = 1
        self.next_belief_id = 1
        self.global_version = 1
        self.metadata: dict[str, str] = {"schema_version": "4"}
        self.buckets: dict[str, _TimelineBucket] = {
            "main": _TimelineBucket(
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
    ) -> list[tuple[_TimelineBucket, int | None, int]]:
        chain: list[tuple[_TimelineBucket, int | None, int]] = []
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

    def invalidate_bible_sync_metadata(
        self,
        timeline_id: str,
        *,
        gt_step: int | None = None,
        exact_steps: set[int] | None = None,
    ) -> None:
        prefix = f"bible_sync:{timeline_id}:"
        to_delete: list[str] = []
        for k, val in self.metadata.items():
            if not k.startswith(prefix):
                continue
            if gt_step is None and exact_steps is None:
                to_delete.append(k)
                continue
            try:
                data = json.loads(val)
                synced_step = int(data.get("step", 0))
            except (ValueError, TypeError, AttributeError):
                to_delete.append(k)
                continue
            if (gt_step is not None and synced_step > gt_step) or (
                exact_steps is not None and synced_step in exact_steps
            ):
                to_delete.append(k)
        for k in to_delete:
            self.metadata.pop(k, None)


class InMemoryGraphRepo:
    """Structural-sharing in-memory implementation of GraphRepo."""

    def __init__(self, state: _MemoryState) -> None:
        self._s = state

    def _active_revision_dicts(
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
            lineage = self._s.lineage(timeline_id, cutoff_step)
            if not lineage:
                return []
            # Collect per-(record_type, subject_key) all visible revisions with their depth.
            grouped: dict[tuple[str, str], list[tuple[int, _MemGraphRev]]] = {}
            for bucket, max_step, depth in lineage:
                if record_type is not None and subject_key is not None:
                    rev_list = bucket.revisions.get((record_type, subject_key))
                    if not rev_list:
                        continue
                    candidates_iter = [((record_type, subject_key), rev_list)]
                else:
                    candidates_iter = list(bucket.revisions.items())
                for (rtype, skey), rev_list in candidates_iter:
                    if record_type is not None and rtype != record_type:
                        continue
                    if subject_key is not None and skey != subject_key:
                        continue
                    for rev in rev_list:
                        if max_step is not None and rev.step > max_step:
                            continue
                        if source_id is not None and rev.source_id != source_id:
                            continue
                        if target_id is not None and rev.target_id != target_id:
                            continue
                        if relation_type is not None:
                            if relation_type == "stance":
                                if rev.relation_type not in ("stance", None):
                                    continue
                            elif rev.relation_type != relation_type:
                                continue
                        grouped.setdefault((rtype, skey), []).append((depth, rev))

        results: list[dict[str, Any]] = []
        for (rtype, skey), items in grouped.items():
            # Step deduplication: per step, lowest depth wins, then highest revision_id.
            by_step: dict[int, tuple[int, _MemGraphRev]] = {}
            for depth, rev in items:
                prev = by_step.get(rev.step)
                if prev is None or (depth, -rev.revision_id) < (prev[0], -prev[1].revision_id):
                    by_step[rev.step] = (depth, rev)
            deduped = list(by_step.values())
            deduped.sort(key=lambda pair: (pair[0], -pair[1].step, -pair[1].revision_id))
            winner = deduped[0][1]
            if winner.is_tombstone:
                continue
            if (
                cutoff_step is not None
                and winner.valid_until_step is not None
                and cutoff_step >= winner.valid_until_step
            ):
                continue

            non_tomb_steps = [rev.step for _, rev in deduped if not rev.is_tombstone]
            computed_first_seen = min(non_tomb_steps) if non_tomb_steps else winner.step
            payload_dict = _fast_copy(winner.payload)
            rev_offset = 0
            raw_offset = payload_dict.pop("_revision_count_offset", 0)
            if isinstance(raw_offset, (int, float)):
                rev_offset = int(raw_offset)
            stored_first_seen = payload_dict.pop("_first_seen_step", None)
            if isinstance(stored_first_seen, (int, float)):
                eff_first_seen = min(int(computed_first_seen), int(stored_first_seen))
            else:
                eff_first_seen = int(computed_first_seen)

            prior_payload: dict[str, Any] | None = None
            prior_step: int | None = None
            if len(deduped) > 1:
                prior_rev = deduped[1][1]
                if not prior_rev.is_tombstone:
                    prior_payload = _fast_copy(prior_rev.payload)
                    prior_payload.pop("_revision_count_offset", None)
                    prior_payload.pop("_first_seen_step", None)
                    prior_step = prior_rev.step

            results.append(
                {
                    "record_type": rtype,
                    "subject_key": skey,
                    "relation_type": winner.relation_type,
                    "source_id": winner.source_id,
                    "target_id": winner.target_id,
                    "valid_from_step": winner.step,
                    "valid_until_step": winner.valid_until_step,
                    "first_seen_step": eff_first_seen,
                    "payload": payload_dict,
                    "revision_count": len(deduped) + rev_offset,
                    "prior_payload": prior_payload,
                    "prior_step": prior_step,
                }
            )
        return results

    def _to_entity(self, rev: dict[str, Any]) -> EntityRecord:
        p = rev["payload"]
        prior_p = rev.get("prior_payload")
        prior_state = prior_p.get("state") if isinstance(prior_p, dict) else None
        raw_inv = p.get("_invalidated_by_predicates")
        inv_preds = tuple(str(x) for x in raw_inv) if isinstance(raw_inv, (list, tuple)) else ()
        raw_hl = p.get("_salience_half_life")
        half_life = float(raw_hl) if isinstance(raw_hl, (int, float)) else None
        return EntityRecord.model_construct(
            entity_id=rev["subject_key"],
            kind=p.get("kind", "character"),
            canonical_name=p.get("canonical_name", rev["subject_key"]),
            base_attributes=dict(p.get("base_attributes", {})),
            state=dict(p.get("state", {})),
            private_state=dict(p.get("private_state", {})),
            valid_from_step=rev["valid_from_step"],
            valid_to_step=None,
            valid_until_step=rev.get("valid_until_step"),
            invalidated_by_predicates=inv_preds,
            salience_half_life=half_life,
            first_seen_step=rev.get("first_seen_step", rev["valid_from_step"]),
            caused_by_episode_id=p.get("caused_by_episode_id"),
            reason=p.get("reason"),
            prior_state=dict(prior_state) if isinstance(prior_state, dict) else None,
            prior_step=rev.get("prior_step") if prior_state is not None else None,
            revision_count=rev.get("revision_count", 1),
        )

    def _to_edge(self, rev: dict[str, Any], default_relation: str = "stance") -> DirectedEdgeRecord:
        state, caused_by, reason = _unpack_edge_payload(rev["payload"])
        raw_inv = state.pop("_invalidated_by_predicates", None)
        inv_preds = tuple(str(x) for x in raw_inv) if isinstance(raw_inv, (list, tuple)) else ()
        raw_hl = state.pop("_salience_half_life", None)
        half_life = float(raw_hl) if isinstance(raw_hl, (int, float)) else None
        prior_p = rev.get("prior_payload")
        prior_state = None
        if isinstance(prior_p, dict):
            prior_state, _, _ = _unpack_edge_payload(prior_p)
            prior_state.pop("_invalidated_by_predicates", None)
            prior_state.pop("_salience_half_life", None)
        return DirectedEdgeRecord.model_construct(
            source_id=rev["source_id"],
            target_id=rev["target_id"],
            relation_type=rev.get("relation_type") or default_relation,
            state=state,
            valid_from_step=rev["valid_from_step"],
            valid_to_step=None,
            valid_until_step=rev.get("valid_until_step"),
            invalidated_by_predicates=inv_preds,
            salience_half_life=half_life,
            first_seen_step=rev.get("first_seen_step", rev["valid_from_step"]),
            caused_by_episode_id=caused_by,
            reason=reason,
            prior_state=prior_state,
            prior_step=rev.get("prior_step") if prior_state is not None else None,
            revision_count=rev.get("revision_count", 1),
        )

    def _to_alias(self, rev: dict[str, Any]) -> AliasRecord:
        p = rev["payload"]
        return AliasRecord(
            alias=p.get("alias") or rev["subject_key"],
            entity_id=rev["source_id"],
            kind=cast(Any, p.get("kind", "epithet")),
            lang=p.get("lang"),
            persona_name=p.get("persona_name"),
            valid_from_step=rev["valid_from_step"],
        )

    def get_entity(
        self, timeline_id: str, entity_id: str, *, cutoff_step: int
    ) -> EntityRecord | None:
        revs = self._active_revision_dicts(
            timeline_id, cutoff_step, record_type="entity", subject_key=entity_id
        )
        return self._to_entity(revs[0]) if revs else None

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
        revs = self._active_revision_dicts(
            timeline_id, cutoff_step, record_type="edge", subject_key=subject_key
        )
        if revs:
            return self._to_edge(revs[0], default_relation=relation_type)
        if relation_type == "stance":
            legacy_revs = self._active_revision_dicts(
                timeline_id, cutoff_step, record_type="edge", subject_key=f"{source_id}->{target_id}"
            )
            if legacy_revs:
                return self._to_edge(legacy_revs[0], default_relation=relation_type)
        return None

    def get_edges_between(
        self, timeline_id: str, source_id: str, target_id: str, *, cutoff_step: int
    ) -> list[DirectedEdgeRecord]:
        revs = self._active_revision_dicts(
            timeline_id,
            cutoff_step,
            record_type="edge",
            source_id=source_id,
            target_id=target_id,
        )
        return [self._to_edge(r) for r in revs]

    def get_all_entities(self, timeline_id: str, cutoff_step: int | None) -> list[EntityRecord]:
        return [
            self._to_entity(r)
            for r in self._active_revision_dicts(timeline_id, cutoff_step, record_type="entity")
        ]

    def get_all_edges(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        *,
        relation_type: str | None = None,
    ) -> list[DirectedEdgeRecord]:
        revs = self._active_revision_dicts(
            timeline_id, cutoff_step, record_type="edge", relation_type=relation_type
        )
        return [self._to_edge(r, default_relation=r.get("relation_type") or "stance") for r in revs]

    def get_all_aliases(self, timeline_id: str, cutoff_step: int | None) -> list[AliasRecord]:
        return [
            self._to_alias(r)
            for r in self._active_revision_dicts(timeline_id, cutoff_step, record_type="alias")
        ]

    def get_active_state(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        *,
        edge_types: Sequence[str] | None = None,
        include_edges: bool = True,
    ) -> tuple[list[EntityRecord], list[AliasRecord], list[DirectedEdgeRecord]]:
        revs = self._active_revision_dicts(timeline_id, cutoff_step)
        entities: list[EntityRecord] = []
        aliases: list[AliasRecord] = []
        edges: list[DirectedEdgeRecord] = []
        allowed = set(edge_types) if edge_types is not None else None
        for r in revs:
            rtype = r["record_type"]
            if rtype == "entity":
                entities.append(self._to_entity(r))
            elif rtype == "alias":
                aliases.append(self._to_alias(r))
            elif rtype == "edge" and include_edges:
                rel = r.get("relation_type") or "stance"
                if allowed is None or rel in allowed:
                    edges.append(self._to_edge(r, default_relation=rel))
        return entities, aliases, edges

    def _append_rev(
        self,
        bucket: _TimelineBucket,
        *,
        step: int,
        record_type: str,
        subject_key: str,
        relation_type: str | None,
        source_id: str | None,
        target_id: str | None,
        is_tombstone: bool,
        valid_until_step: int | None,
        payload: dict[str, Any],
    ) -> None:
        rev = _MemGraphRev(
            revision_id=self._s.next_rev_id,
            timeline_id=bucket.timeline_id,
            step=int(step),
            record_type=record_type,
            subject_key=subject_key,
            relation_type=relation_type,
            source_id=source_id,
            target_id=target_id,
            is_tombstone=is_tombstone,
            valid_until_step=int(valid_until_step) if valid_until_step is not None else None,
            payload=_fast_copy(payload),
        )
        self._s.next_rev_id += 1
        bucket.revisions.setdefault((record_type, subject_key), []).append(rev)

    def _insert_alias_rev(
        self,
        bucket: _TimelineBucket,
        *,
        step: int,
        entity_id: str,
        alias: str | AliasInput,
        default_kind: str = "epithet",
    ) -> None:
        if isinstance(alias, AliasInput):
            alias_str = alias.alias.strip()
            target_entity_id = alias.entity_id or entity_id
            alias_payload: dict[str, Any] = {"alias": alias_str, "kind": alias.kind}
            if alias.lang is not None and alias.lang.strip():
                alias_payload["lang"] = alias.lang.strip().lower()
            if alias.persona_name is not None:
                alias_payload["persona_name"] = alias.persona_name
        else:
            alias_str = alias.strip()
            target_entity_id = entity_id
            alias_payload = {"alias": alias_str, "kind": default_kind}
        subject_key = alias_subject_key(target_entity_id, alias_str)
        existing = self._active_revision_dicts(
            bucket.timeline_id, step, record_type="alias", subject_key=subject_key
        )
        if existing:
            ep = existing[0]["payload"]
            if ep.get("kind") == "disguise" and alias_payload.get("kind") == "epithet":
                return
            if ep == alias_payload:
                return
        self._append_rev(
            bucket,
            step=step,
            record_type="alias",
            subject_key=subject_key,
            relation_type=None,
            source_id=target_entity_id,
            target_id=None,
            is_tombstone=False,
            valid_until_step=None,
            payload=alias_payload,
        )

    def apply_patch(self, timeline_id: str, step: int, patch: GraphPatch) -> None:
        with self._s.transaction():
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                raise ValueError(f"Timeline '{timeline_id}' does not exist.")
            for ed in patch.entities:
                if ed.remove:
                    self._append_rev(
                        bucket,
                        step=step,
                        record_type="entity",
                        subject_key=ed.entity_id,
                        relation_type=None,
                        source_id=ed.entity_id,
                        target_id=None,
                        is_tombstone=True,
                        valid_until_step=None,
                        payload=dict(ed.tombstone_payload) if ed.tombstone_payload else {},
                    )
                    continue
                active = self.get_entity(timeline_id, ed.entity_id, cutoff_step=step)
                base_attrs = (
                    {} if ed.replace_base_attributes else (dict(active.base_attributes) if active else {})
                )
                base_attrs.update(ed.base_attributes)
                current_state = (
                    {} if (ed.replace_state or not ed.merge_state) else (dict(active.state) if active else {})
                )
                current_state.update(ed.state)
                current_state = {k: v for k, v in current_state.items() if v is not None}
                current_private = (
                    {}
                    if (ed.replace_state or not ed.merge_state)
                    else (dict(active.private_state) if active else {})
                )
                current_private.update(ed.private_state)
                current_private = {k: v for k, v in current_private.items() if v is not None}
                canonical_name = ed.canonical_name or (active.canonical_name if active else ed.entity_id)
                kind = ed.kind or (active.kind if active else "character")
                has_state_mutation = bool(
                    ed.state or ed.private_state or not ed.merge_state or ed.replace_state
                )
                caused_by = ed.caused_by_episode_id
                if caused_by is None and active and ed.merge_state and not has_state_mutation:
                    caused_by = active.caused_by_episode_id
                reason = ed.reason
                if reason is None and active and ed.merge_state and not has_state_mutation:
                    reason = active.reason
                inv_preds = tuple(str(x) for x in ed.invalidated_by_predicates)
                half_life = ed.salience_half_life
                valid_until = ed.valid_until_step
                if active is not None and ed.merge_state and not ed.replace_state:
                    if not inv_preds:
                        inv_preds = active.invalidated_by_predicates
                    if half_life is None:
                        half_life = active.salience_half_life
                    if valid_until is None:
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
                    }
                    if current_private:
                        payload["private_state"] = current_private
                    if caused_by is not None:
                        payload["caused_by_episode_id"] = caused_by
                    if reason is not None:
                        payload["reason"] = reason
                    if inv_preds:
                        payload["_invalidated_by_predicates"] = list(inv_preds)
                    if half_life is not None:
                        payload["_salience_half_life"] = float(half_life)
                    self._append_rev(
                        bucket,
                        step=step,
                        record_type="entity",
                        subject_key=ed.entity_id,
                        relation_type=None,
                        source_id=ed.entity_id,
                        target_id=None,
                        is_tombstone=False,
                        valid_until_step=valid_until,
                        payload=payload,
                    )
                for alias in ed.add_aliases:
                    self._insert_alias_rev(bucket, step=step, entity_id=ed.entity_id, alias=alias)
                for alias in ed.remove_aliases:
                    self._append_rev(
                        bucket,
                        step=step,
                        record_type="alias",
                        subject_key=alias_subject_key(ed.entity_id, alias),
                        relation_type=None,
                        source_id=ed.entity_id,
                        target_id=None,
                        is_tombstone=True,
                        valid_until_step=None,
                        payload={},
                    )

            for rd in patch.edges:
                skey = edge_subject_key(rd.source_id, rd.target_id, rd.relation_type)
                if rd.remove:
                    self._append_rev(
                        bucket,
                        step=step,
                        record_type="edge",
                        subject_key=skey,
                        relation_type=rd.relation_type,
                        source_id=rd.source_id,
                        target_id=rd.target_id,
                        is_tombstone=True,
                        valid_until_step=None,
                        payload={},
                    )
                    continue
                active_edge = self.get_edge(
                    timeline_id,
                    rd.source_id,
                    rd.target_id,
                    relation_type=rd.relation_type,
                    cutoff_step=step,
                )
                edge_state = dict(active_edge.state) if (active_edge and rd.merge) else {}
                edge_state.update(rd.state)
                edge_state = {k: v for k, v in edge_state.items() if v is not None}
                has_edge_mutation = bool(rd.state or not rd.merge)
                caused_by = rd.caused_by_episode_id
                if caused_by is None and active_edge and rd.merge and not has_edge_mutation:
                    caused_by = active_edge.caused_by_episode_id
                reason = rd.reason
                if reason is None and active_edge and rd.merge and not has_edge_mutation:
                    reason = active_edge.reason
                inv_preds = tuple(str(x) for x in rd.invalidated_by_predicates)
                half_life = rd.salience_half_life
                valid_until = rd.valid_until_step
                if active_edge is not None and rd.merge:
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
                    continue
                edge_payload = _pack_edge_payload(
                    edge_state, caused_by_episode_id=caused_by, reason=reason
                )
                if inv_preds:
                    edge_payload["_invalidated_by_predicates"] = list(inv_preds)
                if half_life is not None:
                    edge_payload["_salience_half_life"] = float(half_life)
                self._append_rev(
                    bucket,
                    step=step,
                    record_type="edge",
                    subject_key=skey,
                    relation_type=rd.relation_type,
                    source_id=rd.source_id,
                    target_id=rd.target_id,
                    is_tombstone=False,
                    valid_until_step=valid_until,
                    payload=edge_payload,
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
            lineage = self._s.lineage(timeline_id, None)
            grouped: dict[tuple[str, int], tuple[int, _MemGraphRev]] = {}
            for bucket, max_step, depth in lineage:
                for (rtype, skey), rev_list in bucket.revisions.items():
                    if skey != subject_key:
                        continue
                    if record_type is not None and rtype != record_type:
                        continue
                    for rev in rev_list:
                        if max_step is not None and rev.step > max_step:
                            continue
                        key = (rtype, rev.step)
                        prev = grouped.get(key)
                        if prev is None or (depth, -rev.revision_id) < (prev[0], -prev[1].revision_id):
                            grouped[key] = (depth, rev)
        by_type: dict[str, list[_MemGraphRev]] = {}
        for (_, rev) in grouped.values():
            by_type.setdefault(rev.record_type, []).append(rev)
        entries: list[HistoryEntry] = []
        for rtype, revs in by_type.items():
            revs.sort(key=lambda r: (r.step, r.revision_id))
            for idx, rev in enumerate(revs):
                next_step = revs[idx + 1].step - 1 if idx + 1 < len(revs) else None
                valid_to = rev.step if rev.is_tombstone else next_step
                entries.append(
                    HistoryEntry(
                        revision_id=rev.revision_id,
                        timeline_id=rev.timeline_id,
                        record_type=rtype,
                        valid_from_step=rev.step,
                        valid_to_step=valid_to,
                        is_tombstone=rev.is_tombstone,
                        payload=copy.deepcopy(rev.payload),
                    )
                )
        entries.sort(key=lambda e: (e.valid_from_step, e.revision_id))
        return entries


class InMemoryEpistemicRepo:
    """Structural-sharing in-memory implementation of EpistemicRepo + WatermarkedGraphRepo."""

    def __init__(self, state: _MemoryState, graph: InMemoryGraphRepo) -> None:
        self._s = state
        self._graph = graph

    def _insert_in_tx(
        self,
        bucket: _TimelineBucket,
        step: int,
        updates: Sequence[EpistemicUpdate],
        embeddings: Mapping[int, bytes] | None = None,
    ) -> list[int]:
        ids: list[int] = []
        for idx, upd in enumerate(updates):
            if upd.scope == "chain":
                chain_str = canonical_observer_chain(upd.observer_chain)
                belief_order = len(upd.observer_chain)
            else:
                chain_str = ""
                belief_order = 0
            bid = self._s.next_belief_id
            self._s.next_belief_id += 1
            bucket.epistemics.append(
                _MemBelief(
                    id=bid,
                    timeline_id=bucket.timeline_id,
                    step=int(step),
                    scope=upd.scope,
                    observer_chain=chain_str,
                    belief_order=belief_order,
                    target_type=upd.target_type,
                    target_key=upd.target_key,
                    status=upd.status,
                    source=upd.source,
                    representation=upd.representation,
                    as_of_step=upd.as_of_step,
                    believed_payload=(
                        copy.deepcopy(upd.believed_payload)
                        if upd.believed_payload is not None
                        else None
                    ),
                    is_deceptive=bool(upd.is_deceptive),
                    believed_embedding=(embeddings or {}).get(idx, b""),
                    metadata=dict(upd.metadata) if upd.metadata else {},
                    group_members=(
                        frozenset(upd.group_members)
                        if upd.scope == "group" and upd.group_members
                        else frozenset()
                    ),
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

    def _select_latest_beliefs(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] | None = None,
        target_keys: Sequence[str] | None = None,
        include_inactive: bool = False,
    ) -> list[_MemBelief]:
        clean_chain = [c.strip() for c in observer_chain if isinstance(c, str) and c.strip()]
        if not clean_chain:
            return []
        chain_str = canonical_observer_chain(clean_chain)
        unique_agents = set(clean_chain)
        type_set = set(target_types) if target_types is not None else None
        if type_set is not None and not type_set:
            return []
        key_set = set(target_keys) if target_keys is not None else None
        if key_set is not None and not key_set:
            return []

        winners: dict[tuple[str, str], tuple[int, _MemBelief]] = {}
        with self._s.lock:
            for bucket, max_step, depth in self._s.lineage(timeline_id, cutoff_step):
                for b in bucket.epistemics:
                    if max_step is not None and b.step > max_step:
                        continue
                    if type_set is not None and b.target_type not in type_set:
                        continue
                    if key_set is not None and b.target_key not in key_set:
                        continue
                    if not _belief_matches_chain(b, chain_str, unique_agents):
                        continue
                    tkey = (b.target_type, b.target_key)
                    prev = winners.get(tkey)
                    rank = (depth, -b.step, -b.id)
                    if prev is None or rank < (prev[0], -prev[1].step, -prev[1].id):
                        winners[tkey] = (depth, b)

        rows = [b for _, b in winners.values() if include_inactive or b.status == "active"]
        rows.sort(key=lambda b: (b.target_type, b.target_key))
        return rows

    @staticmethod
    def _to_belief_row(b: _MemBelief) -> BeliefRow:
        return BeliefRow(
            id=b.id,
            timeline_id=b.timeline_id,
            step=b.step,
            scope=cast(Any, b.scope),
            observer_chain=parse_observer_chain(b.observer_chain),
            belief_order=b.belief_order,
            target_type=b.target_type,
            target_key=b.target_key,
            status=cast(Any, b.status),
            source=b.source,
            representation=cast(Any, b.representation),
            as_of_step=b.as_of_step,
            believed_payload=(
                copy.deepcopy(b.believed_payload) if b.believed_payload is not None else None
            ),
            is_deceptive=b.is_deceptive,
            believed_embedding=b.believed_embedding,
            metadata=dict(b.metadata),
        )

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
        rows = self._select_latest_beliefs(
            timeline_id,
            cutoff_step,
            observer_chain,
            target_types=target_types,
            target_keys=target_keys,
            include_inactive=include_inactive,
        )
        return [self._to_belief_row(b) for b in rows]

    def resolve_watermarked_graph(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] = ("entity", "edge", "alias"),
    ) -> list[WatermarkedRevisionRow]:
        beliefs = self._select_latest_beliefs(
            timeline_id, cutoff_step, observer_chain, target_types=target_types
        )
        if not beliefs:
            return []
        with self._s.lock:
            lineage = self._s.lineage(timeline_id, cutoff_step)
            out: list[WatermarkedRevisionRow] = []
            for b in beliefs:
                wm: int | None
                ttl_step: int | None
                if b.as_of_step is not None:
                    wm = b.as_of_step
                    ttl_step = b.as_of_step
                elif b.believed_payload is None:
                    wm = b.step
                    ttl_step = cutoff_step if cutoff_step is not None else b.step
                else:
                    wm = None
                    ttl_step = None
                best_rev: tuple[int, _MemGraphRev] | None = None
                if wm is not None:
                    for bucket, max_step, depth in lineage:
                        rev_list = bucket.revisions.get((b.target_type, b.target_key))
                        if not rev_list:
                            continue
                        eff_max = wm if max_step is None else min(wm, max_step)
                        for rev in rev_list:
                            if rev.step > eff_max:
                                continue
                            rank = (depth, -rev.step, -rev.revision_id)
                            if best_rev is None or rank < (
                                best_rev[0],
                                -best_rev[1].step,
                                -best_rev[1].revision_id,
                            ):
                                best_rev = (depth, rev)
                rev_state: dict[str, Any] | None = None
                rev_step: int | None = None
                relation_type: str | None = None
                source_id: str | None = None
                target_id: str | None = None
                is_tombstone = False
                if best_rev is not None:
                    rv = best_rev[1]
                    rev_step = rv.step
                    relation_type = rv.relation_type
                    source_id = rv.source_id
                    target_id = rv.target_id
                    is_expired = (
                        ttl_step is not None
                        and rv.valid_until_step is not None
                        and ttl_step >= rv.valid_until_step
                    )
                    is_tombstone = rv.is_tombstone or is_expired
                    if not is_tombstone:
                        raw_p = copy.deepcopy(rv.payload)
                        raw_p.pop("_revision_count_offset", None)
                        raw_p.pop("_first_seen_step", None)
                        rev_state = _decode_revision_state(
                            rv.record_type, raw_p, source_id=rv.source_id
                        )
                out.append(
                    WatermarkedRevisionRow(
                        id=b.id,
                        timeline_id=b.timeline_id,
                        formed_at_step=b.step,
                        scope=cast(Any, b.scope),
                        observer_chain=parse_observer_chain(b.observer_chain),
                        belief_order=b.belief_order,
                        target_type=b.target_type,
                        target_key=b.target_key,
                        status=cast(Any, b.status),
                        source=b.source,
                        representation=cast(Any, b.representation),
                        as_of_step=b.as_of_step,
                        believed_payload=(
                            copy.deepcopy(b.believed_payload)
                            if b.believed_payload is not None
                            else None
                        ),
                        is_deceptive=b.is_deceptive,
                        metadata=dict(b.metadata),
                        rev_step=rev_step,
                        relation_type=relation_type,
                        source_id=source_id,
                        target_id=target_id,
                        is_tombstone=is_tombstone,
                        rev_state=rev_state,
                    )
                )
        return out

    def get_known_episode_beliefs(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_filter: ObserverFilter,
        *,
        episode_ids: Sequence[str] | None = None,
    ) -> dict[str, list[BeliefRow]]:
        clean_chains = [list(chain) for chain in observer_filter.observer_chains]
        if not clean_chains or (episode_ids is not None and len(episode_ids) == 0):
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
            for b in beliefs:
                hits.add(b.target_key)
                by_episode.setdefault(b.target_key, []).append(replace(b, queried_chain=list(chain)))
            per_chain_hits.append(hits)
        if observer_filter.mode == "all":
            common = set.intersection(*per_chain_hits) if per_chain_hits else set()
            return {eid: by_episode[eid] for eid in sorted(common) if eid in by_episode}
        return by_episode

    def get_target_observers(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        target_type: TargetType,
        target_key: str,
    ) -> TargetObserversRow:
        rows: list[tuple[int, _MemBelief]] = []
        with self._s.lock:
            for bucket, max_step, depth in self._s.lineage(timeline_id, cutoff_step):
                for b in bucket.epistemics:
                    if max_step is not None and b.step > max_step:
                        continue
                    if b.target_type == target_type and b.target_key == target_key:
                        rows.append((depth, b))
        rows.sort(key=lambda pair: (pair[1].step, -pair[0], pair[1].id))

        is_public = False
        public_divergent = False
        public_source: EpistemicSource | None = None
        entity_state: dict[str, tuple[str, bool, EpistemicSource]] = {}
        chain_state: dict[str, tuple[str, bool]] = {}
        for _, r in rows:
            status = r.status
            deceptive = r.is_deceptive
            src = r.source
            if r.scope == "public":
                if (
                    is_public
                    and not public_divergent
                    and public_source == "perception"
                    and status == "active"
                    and not deceptive
                ):
                    public_source = "perception"
                else:
                    public_source = src if status == "active" else None
                is_public = status == "active"
                public_divergent = status == "active" and deceptive
            elif r.scope == "group":
                members = sorted(r.group_members)
                for eid in members:
                    entity_state[eid] = _merge_observer_state(
                        entity_state.get(eid), status, deceptive, src
                    )
                if members:
                    chain_state["group:" + ",".join(members)] = (status, deceptive)
            elif r.scope == "chain":
                chain_state[r.observer_chain] = (status, deceptive)
                if r.belief_order == 1 and r.observer_chain:
                    entity_state[r.observer_chain] = _merge_observer_state(
                        entity_state.get(r.observer_chain), status, deceptive, src
                    )
        return TargetObserversRow(
            is_public=is_public,
            public_source=public_source,
            observers={eid for eid, (st, _, _) in entity_state.items() if st == "active"},
            observer_sources={
                eid: src
                for eid, (st, dec, src) in entity_state.items()
                if st == "active" and not dec
            },
            deceived_observers={
                eid for eid, (st, dec, _) in entity_state.items() if st == "active" and dec
            },
            forgotten_observers={
                eid for eid, (st, _, _) in entity_state.items() if st == "forgotten"
            },
            suppressed_observers={
                eid for eid, (st, _, _) in entity_state.items() if st == "suppressed"
            },
            has_divergent_belief=public_divergent
            or any(st == "active" and dec for st, dec in chain_state.values()),
        )

    def list_observer_chains(
        self, timeline_id: str, cutoff_step: int | None
    ) -> list[list[str]]:
        chains: set[tuple[str, ...]] = set()
        with self._s.lock:
            for bucket, max_step, _ in self._s.lineage(timeline_id, cutoff_step):
                for b in bucket.epistemics:
                    if max_step is not None and b.step > max_step:
                        continue
                    if b.status != "active":
                        continue
                    if not (
                        b.belief_order >= 2
                        or b.target_type != "episode"
                        or b.is_deceptive
                        or b.believed_payload is not None
                    ):
                        continue
                    if b.scope == "chain":
                        parsed = parse_observer_chain(b.observer_chain)
                        if parsed:
                            chains.add(tuple(parsed))
                    elif b.scope == "group":
                        for eid in b.group_members:
                            if eid.strip():
                                chains.add((eid.strip(),))
        return [list(c) for c in sorted(chains, key=lambda c: (len(c), c))]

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
            lineage = self._s.lineage(timeline_id, step)
            all_rows: list[tuple[int, _MemBelief]] = []
            for bucket, max_step, depth in lineage:
                for b in bucket.epistemics:
                    if max_step is not None and b.step > max_step:
                        continue
                    all_rows.append((depth, b))
        all_rows.sort(key=lambda pair: (pair[0], -pair[1].step, -pair[1].id))

        rewrites: list[tuple[EpistemicUpdate, bytes]] = []
        suppress: list[EpistemicUpdate] = []
        seen_slots: set[tuple[str, str, str, str, tuple[str, ...]]] = set()
        for _, b in all_rows:
            slot = (
                b.scope,
                b.observer_chain,
                b.target_type,
                b.target_key,
                tuple(sorted(b.group_members)),
            )
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
            if b.status != "active":
                continue
            new_chain = parse_observer_chain(b.observer_chain)
            chain_changed = False
            if b.scope == "chain" and duplicate_id in new_chain:
                mapped: list[str] = []
                for part in new_chain:
                    m = canonical_id if part == duplicate_id else part
                    if not mapped or mapped[-1] != m:
                        mapped.append(m)
                new_chain = mapped
                chain_changed = True
            new_members = sorted(b.group_members)
            members_changed = False
            if b.scope == "group" and duplicate_id in b.group_members:
                new_members = sorted({canonical_id if m == duplicate_id else m for m in b.group_members})
                members_changed = True
            remapped_key = _remap_target_key(b.target_type, b.target_key, duplicate_id, canonical_id)
            key_changed = remapped_key is not None
            if not (chain_changed or members_changed or key_changed):
                continue
            rewrites.append(
                (
                    EpistemicUpdate(
                        scope=cast(Any, b.scope),
                        observer_chain=new_chain if b.scope == "chain" else [],
                        group_members=new_members if b.scope == "group" else [],
                        target_type=b.target_type,
                        target_key=remapped_key if remapped_key is not None else b.target_key,
                        status="active",
                        source=b.source,
                        representation=cast(Any, b.representation),
                        as_of_step=b.as_of_step,
                        believed_payload=(
                            copy.deepcopy(b.believed_payload)
                            if b.believed_payload is not None
                            else None
                        ),
                        is_deceptive=b.is_deceptive,
                        metadata=dict(b.metadata),
                    ),
                    b.believed_embedding,
                )
            )
            if chain_changed or key_changed:
                suppress.append(
                    EpistemicUpdate(
                        scope=cast(Any, b.scope),
                        observer_chain=parse_observer_chain(b.observer_chain) if b.scope == "chain" else [],
                        group_members=sorted(b.group_members) if b.scope == "group" else [],
                        target_type=b.target_type,
                        target_key=b.target_key,
                        status="suppressed",
                        source=b.source,
                    )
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

        candidates = list(winners.values())
        if q.observer_filter is not None and not q.observer_filter.is_empty:
            known = self._epistemics.get_known_episode_beliefs(
                timeline_id,
                cutoff_step,
                q.observer_filter,
                episode_ids=list(winners.keys()) if winners else None,
            )
            candidates = [c for c in candidates if c[1].episode_id in known]

        if q.limit is not None:
            lim = max(1, int(q.limit))
            pinned = set(q.pinned_episode_ids or ())
            cues = set(q.cue_entity_ids or ())
            q_tokens = _query_tokens(q.query_text)

            def _sort_key(item: tuple[int, EpisodeRecord, bytes]) -> tuple[Any, ...]:
                rec = item[1]
                pin_score = 1 if rec.episode_id in pinned else 0
                cue_score = 0
                if cues and (
                    rec.location_id in cues
                    or any(k in cues for k in rec.participants)
                    or any(w in cues for w in rec.witnesses)
                ):
                    cue_score += 1
                if q_tokens and (_query_tokens(rec.summary) & q_tokens):
                    cue_score += 1
                return (-pin_score, -cue_score, -rec.salience, -rec.step, -rec.seq)

            candidates.sort(key=_sort_key)
            candidates = candidates[:lim]

        result = [(rec, emb) for _, rec, emb in candidates]
        result.sort(key=lambda pair: (pair[0].step, pair[0].seq), reverse=True)
        return result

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
        all_eps = [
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
        part_set = set(q.participants)
        results: list[EpisodeRecord] = []
        for ep in all_eps:
            if ep.salience < q.min_salience:
                continue
            if q.predicate is not None and ep.predicate != q.predicate:
                continue
            if q.location_id is not None and ep.location_id != q.location_id:
                continue
            if q.step_range is not None and not (q.step_range[0] <= ep.step <= q.step_range[1]):
                continue
            if part_set:
                ep_entities = set(ep.participants) | set(ep.witnesses)
                if q.match_all_participants:
                    if not part_set.issubset(ep_entities):
                        continue
                elif not (part_set & ep_entities):
                    continue
            results.append(ep)
        results.sort(key=lambda e: (e.step, e.seq, e.episode_id))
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
        items = self.get_lineage_candidates(timeline_id, step)
        updates: list[tuple[EpisodeRecord, bytes]] = []
        for ep, emb in items:
            changed = False
            new_participants = dict(ep.participants)
            if duplicate_id in new_participants:
                role = new_participants.pop(duplicate_id)
                new_participants.setdefault(canonical_id, role)
                changed = True
            new_witnesses: list[str] = []
            seen_w: set[str] = set()
            w_changed = False
            for w in ep.witnesses:
                mapped = canonical_id if w == duplicate_id else w
                if mapped != w:
                    w_changed = True
                if mapped not in seen_w:
                    seen_w.add(mapped)
                    new_witnesses.append(mapped)
            if w_changed:
                changed = True
            new_loc = canonical_id if ep.location_id == duplicate_id else ep.location_id
            if new_loc != ep.location_id:
                changed = True
            if changed:
                updates.append(
                    (
                        ep.model_copy(
                            update={
                                "participants": new_participants,
                                "witnesses": new_witnesses,
                                "location_id": new_loc,
                            }
                        ),
                        emb,
                    )
                )
        if dry_run or not updates:
            return len(updates)
        with self._s.transaction():
            bucket = self._s.buckets[timeline_id]
            for rec, emb in updates:
                bucket.episodes[rec.episode_id] = (
                    rec.model_copy(update={"timeline_id": timeline_id}),
                    emb,
                )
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
                    if ex.speaker_id != duplicate_id and ex.addressee_id != duplicate_id:
                        continue
                    if max_step is not None and ex.step > max_step:
                        continue
                    prev = winners.get(ex_id)
                    if prev is None or (depth, -ex.step) < (prev[0], -prev[1].step):
                        winners[ex_id] = (depth, ex, emb)
        if dry_run or not winners:
            return len(winners)
        with self._s.transaction():
            bucket = self._s.buckets[timeline_id]
            for ex_id, (_, ex, emb) in winners.items():
                new_speaker = canonical_id if ex.speaker_id == duplicate_id else ex.speaker_id
                new_addressee = (
                    canonical_id if ex.addressee_id == duplicate_id else ex.addressee_id
                )
                if new_addressee == new_speaker:
                    new_addressee = None
                bucket.voice[ex_id] = (
                    ex.model_copy(
                        update={
                            "timeline_id": timeline_id,
                            "speaker_id": new_speaker,
                            "addressee_id": new_addressee,
                        }
                    ),
                    emb,
                )
            self._s.bump(timeline_id)
        return len(winners)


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
        latest = self._latest(timeline_id, cutoff_step)
        results: list[CommitmentRecord] = []
        for rec in sorted(
            latest.values(), key=lambda c: (int(c.step), c.actor_id, c.commitment_id)
        ):
            if actor_id is not None and rec.actor_id != actor_id:
                continue
            if not include_inactive and not commitment_is_active_at(rec, cutoff_step):
                continue
            if not commitment_visible_to(rec, observer_filter):
                continue
            results.append(rec)
        return results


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
            self._s.buckets[timeline_id] = _TimelineBucket(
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

    def _delete_where(self, bucket: _TimelineBucket, predicate: Any) -> int:
        deleted = 0
        for key in list(bucket.revisions):
            orig = bucket.revisions[key]
            kept = [r for r in orig if not predicate(r.step)]
            deleted += len(orig) - len(kept)
            if kept:
                bucket.revisions[key] = kept
            else:
                del bucket.revisions[key]
        for eid in [k for k, (rec, _) in bucket.episodes.items() if predicate(rec.step)]:
            del bucket.episodes[eid]
            deleted += 1
        kept_epi = [b for b in bucket.epistemics if not predicate(b.step)]
        deleted += len(bucket.epistemics) - len(kept_epi)
        bucket.epistemics = kept_epi
        for xid in [k for k, (ex, _) in bucket.voice.items() if predicate(ex.step)]:
            del bucket.voice[xid]
            deleted += 1
        for ck in [k for k, c in bucket.commitments.items() if predicate(c.step)]:
            del bucket.commitments[ck]
            deleted += 1
        for s in [s for s in bucket.checkpoints if predicate(s)]:
            del bucket.checkpoints[s]
            deleted += 1
        return deleted

    def rollback_to(self, timeline_id: str, step: int, *, force: bool = False) -> int:
        with self._s.transaction():
            if not force:
                self.check_rollback_conflicts(timeline_id, step)
            bucket = self._s.buckets.get(timeline_id)
            if bucket is None:
                return 0
            deleted = self._delete_where(bucket, lambda s: s > step)
            self._s.invalidate_bible_sync_metadata(timeline_id, gt_step=step)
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
            deleted = self._delete_where(bucket, lambda s: s in remove_set)
            self._s.invalidate_bible_sync_metadata(timeline_id, exact_steps=remove_set)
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
                self._s.invalidate_bible_sync_metadata(tid)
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
        revs_a = {r["subject_key"]: r for r in self._graph._active_revision_dicts(timeline_a, at_step)}
        revs_b = {r["subject_key"]: r for r in self._graph._active_revision_dicts(timeline_b, at_step)}
        only_in_a: list[str] = []
        only_in_b: list[str] = []
        changed: list[TimelineDiffChange] = []
        identical: list[str] = []
        for k in sorted(set(revs_a) | set(revs_b)):
            a = revs_a.get(k)
            b = revs_b.get(k)
            if a and not b:
                only_in_a.append(k)
            elif b and not a:
                only_in_b.append(k)
            elif a and b:
                if a["payload"] == b["payload"]:
                    identical.append(k)
                else:
                    changed.append(
                        TimelineDiffChange(
                            subject_key=k,
                            timeline_a=a["payload"],
                            timeline_b=b["payload"],
                        )
                    )
        return TimelineDiff(
            only_in_a=only_in_a,
            only_in_b=only_in_b,
            changed=changed,
            identical=identical,
        )

    @staticmethod
    def _mem_rev_to_snapshot_dict(rev: _MemGraphRev) -> dict[str, Any]:
        payload_obj = copy.deepcopy(rev.payload)
        payload_obj.pop("_revision_count_offset", None)
        payload_obj.pop("_first_seen_step", None)
        return {
            "step": int(rev.step),
            "record_type": str(rev.record_type),
            "subject_key": str(rev.subject_key),
            "relation_type": rev.relation_type,
            "source_id": rev.source_id,
            "target_id": rev.target_id,
            "is_tombstone": int(rev.is_tombstone),
            "valid_until_step": rev.valid_until_step,
            "payload": payload_obj,
        }

    def _collect_snapshot_watermark_revisions(
        self,
        lineage: Sequence[tuple[_TimelineBucket, int | None, int]],
        at_step: int,
        epistemic_rows: Sequence[tuple[dict[str, Any], list[str]]],
        active_revs: Sequence[dict[str, Any]],
    ) -> dict[tuple[str, str], list[dict[str, Any]]]:
        exported_steps: set[tuple[str, str, int]] = set()
        active_subjects: set[tuple[str, str]] = set()
        for r in active_revs:
            key = (str(r["record_type"]), str(r["subject_key"]))
            active_subjects.add(key)
            exported_steps.add((key[0], key[1], int(r["valid_from_step"])))
            if r.get("prior_payload") is not None and r.get("prior_step") is not None:
                exported_steps.add((key[0], key[1], int(r["prior_step"])))

        wm_targets: set[tuple[str, str, int]] = set()
        for row, _ in epistemic_rows:
            ttype = str(row["target_type"])
            if ttype not in ("entity", "edge", "alias"):
                continue
            tkey = str(row["target_key"])
            if row["as_of_step"] is not None:
                wm_step = min(int(row["as_of_step"]), at_step)
            elif row["believed_payload"] is None:
                wm_step = min(int(row["step"]), at_step)
            else:
                continue
            wm_targets.add((ttype, tkey, wm_step))

        if not wm_targets:
            return {}

        def _latest_rev(rtype: str, skey: str, cap: int) -> _MemGraphRev | None:
            best: tuple[int, _MemGraphRev] | None = None
            for bucket, max_step, depth in lineage:
                rev_list = bucket.revisions.get((rtype, skey))
                if not rev_list:
                    continue
                eff_max = cap if max_step is None else min(cap, max_step)
                for rev in rev_list:
                    if rev.step > eff_max:
                        continue
                    rank = (depth, -rev.step, -rev.revision_id)
                    if best is None or rank < (best[0], -best[1].step, -best[1].revision_id):
                        best = (depth, rev)
            return best[1] if best is not None else None

        extra_by_subject: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
        for rtype, skey, wm_step in sorted(wm_targets):
            rev = _latest_rev(rtype, skey, wm_step)
            if rev is None:
                continue
            if (rtype, skey, int(rev.step)) in exported_steps:
                continue
            subj_bucket = extra_by_subject.setdefault((rtype, skey), {})
            if int(rev.step) not in subj_bucket:
                subj_bucket[int(rev.step)] = self._mem_rev_to_snapshot_dict(rev)

            if (rtype, skey) not in active_subjects and not rev.is_tombstone:
                latest_rev = _latest_rev(rtype, skey, at_step)
                if latest_rev is not None and int(latest_rev.step) not in subj_bucket:
                    subj_bucket[int(latest_rev.step)] = self._mem_rev_to_snapshot_dict(latest_rev)

        return {
            subj: [bucket[s] for s in sorted(bucket)]
            for subj, bucket in extra_by_subject.items()
        }

    def export_snapshot(
        self,
        timeline_id: str,
        target_path: str | Path,
        *,
        at_step: int,
    ) -> Path:
        """Exports a flattened, standalone SQLite save-slot representing active state and episodes at at_step."""
        from .sqlite._timeline_snapshots import (
            snapshot_has_invalidation_triggers,
            write_snapshot_checkpoints,
            write_snapshot_commitments,
            write_snapshot_episodes,
            write_snapshot_epistemics,
            write_snapshot_graph_revisions,
        )
        from .sqlite.session import SQLiteSession
        from .sqlite.voice import SQLiteVoiceRepo

        path = Path(target_path)
        if path.exists():
            path.unlink()

        export_store = SQLiteSession(path)
        with self._s.lock:
            lineage = self._s.lineage(timeline_id, at_step)
            active_revs = self._graph._active_revision_dicts(timeline_id, at_step)

            ep_winners: dict[str, tuple[int, EpisodeRecord, bytes]] = {}
            for bucket, max_step, depth in lineage:
                for eid, (rec, emb) in bucket.episodes.items():
                    if max_step is not None and rec.step > max_step:
                        continue
                    prev = ep_winners.get(eid)
                    rank = (depth, -rec.step, -rec.seq)
                    if prev is None or rank < (prev[0], -prev[1].step, -prev[1].seq):
                        ep_winners[eid] = (depth, rec, emb)
            lineage_episodes = [(rec, emb) for _, rec, emb in ep_winners.values()]

            cp_winners: dict[int, StepCheckpoint] = {}
            for bucket, max_step, _ in lineage:
                for s, cp in bucket.checkpoints.items():
                    if max_step is not None and s > max_step:
                        continue
                    cp_winners.setdefault(s, cp)
            lineage_checkpoints = [cp_winners[s] for s in sorted(cp_winners)]

            lineage_commitments = InMemoryCommitmentRepo(self._s).list_active(
                timeline_id, cutoff_step=at_step, include_inactive=True
            )

            epi_candidates: list[tuple[int, _MemBelief]] = []
            for bucket, max_step, depth in lineage:
                for epi in bucket.epistemics:
                    if max_step is not None and epi.step > max_step:
                        continue
                    epi_candidates.append((depth, epi))
            epi_candidates.sort(key=lambda pair: (pair[1].step, -pair[0], pair[1].id))
            epistemic_rows: list[tuple[dict[str, Any], list[str]]] = [
                (
                    {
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
                            json.dumps(epi.believed_payload)
                            if epi.believed_payload is not None
                            else None
                        ),
                        "is_deceptive": int(epi.is_deceptive),
                        "believed_embedding": epi.believed_embedding,
                        "metadata": json.dumps(epi.metadata),
                    },
                    sorted(epi.group_members),
                )
                for _, epi in epi_candidates
            ]

            lineage_exemplars: list[tuple[VoiceExemplar, bytes]] = []
            seen_exemplar_ids: set[str] = set()
            for bucket, max_step, _ in lineage:
                for ex_id, (ex, emb) in sorted(
                    bucket.voice.items(), key=lambda item: item[1][0].step
                ):
                    if max_step is not None and ex.step > max_step:
                        continue
                    if ex_id in seen_exemplar_ids:
                        continue
                    seen_exemplar_ids.add(ex_id)
                    lineage_exemplars.append(
                        (ex.model_copy(update={"timeline_id": "main"}), emb)
                    )

            extra_watermark_revs = self._collect_snapshot_watermark_revisions(
                lineage, at_step, epistemic_rows, active_revs
            )

        with export_store.conn:
            write_snapshot_graph_revisions(
                export_store.conn, active_revs, extra_revs_by_subject=extra_watermark_revs
            )
            write_snapshot_episodes(export_store.conn, lineage_episodes)
            write_snapshot_epistemics(export_store.conn, epistemic_rows)
            if lineage_exemplars:
                SQLiteVoiceRepo(export_store).insert("main", lineage_exemplars)
            if lineage_commitments:
                write_snapshot_commitments(export_store.conn, lineage_commitments)
            write_snapshot_checkpoints(export_store.conn, lineage_checkpoints)
            if snapshot_has_invalidation_triggers(active_revs, lineage_commitments):
                export_store.conn.execute(
                    "INSERT OR REPLACE INTO store_metadata (key, value) VALUES ('_has_invalidation_triggers', '1')"
                )
        export_store.close()
        return path


class InMemoryBackend:
    """Pure-Python structural-sharing StorageBackend for high-speed ephemeral simulations."""

    def __init__(self) -> None:
        self._s = _MemoryState()
        self.graph = InMemoryGraphRepo(self._s)
        self.epistemics = InMemoryEpistemicRepo(self._s, self.graph)
        self.episodes = InMemoryEpisodeRepo(self._s, self.epistemics)
        self.voice = InMemoryVoiceRepo(self._s)
        self.commitments = InMemoryCommitmentRepo(self._s)
        self.checkpoints = InMemoryCheckpointRepo(self._s)
        self.metadata = InMemoryMetadataRepo(self._s)
        self.timelines = InMemoryTimelineRepo(self._s, self.graph)

    @property
    def reindex(self):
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
        """Exports the raw lineage state for serialization (e.g. World.export_sqlite)."""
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


# Helper type check reference
_CHECK_LITERAL: Literal["open"] = "open"
del _CHECK_LITERAL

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
