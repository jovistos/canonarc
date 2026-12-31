"""Pure in-memory storage kernel shared across InMemoryBackend, SpeculativeStoreOverlay,
SnapshotOverlay, and SQLite repositories.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

from ..keys import (
    alias_subject_key,
    canonical_observer_chain,
    edge_subject_key,
    parse_edge_subject_key,
    parse_observer_chain,
)
from ..models import (
    AliasInput,
    AliasRecord,
    CommitmentRecord,
    DirectedEdgeRecord,
    EdgePatch,
    EntityPatch,
    EntityRecord,
    EpisodeRecord,
    EpistemicSource,
    EpistemicUpdate,
    GraphPatch,
    StepCheckpoint,
    TargetType,
    VoiceExemplar,
)
from .records import (
    BeliefRow,
    EpisodeQuery,
    HistoryEntry,
    ObserverFilter,
    TargetObserversRow,
    TimelineDiff,
    TimelineDiffChange,
    WatermarkedRevisionRow,
    commitment_visible_to,
)


def fast_copy(value: Any) -> Any:
    """Fast copy for JSON-like dicts/lists without copy.deepcopy dispatch overhead."""
    if type(value) is dict:
        return {k: fast_copy(v) for k, v in value.items()}
    if type(value) is list:
        return [fast_copy(v) for v in value]
    return value


def pack_edge_payload(
    state: Mapping[str, Any],
    *,
    caused_by_episode_id: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Packs clean edge state plus optional provenance into a storage payload."""
    payload = dict(state)
    if caused_by_episode_id is not None or reason is not None:
        payload["_provenance"] = {
            "caused_by_episode_id": caused_by_episode_id,
            "reason": reason,
        }
    return payload


def unpack_edge_payload(
    raw_payload: Mapping[str, Any],
) -> tuple[dict[str, Any], str | None, str | None]:
    """Separates edge state from embedded ``_provenance`` metadata."""
    state = dict(raw_payload)
    prov = state.pop("_provenance", None)
    if isinstance(prov, dict):
        return state, prov.get("caused_by_episode_id"), prov.get("reason")
    return state, None, None


def decode_revision_state(
    record_type: str,
    payload: Mapping[str, Any],
    *,
    source_id: str | None = None,
) -> dict[str, Any]:
    """Decodes a stored graph revision payload into a storage-neutral comparable state."""
    if record_type == "entity":
        state = payload.get("state", {})
        return dict(state) if isinstance(state, Mapping) else {}
    if record_type == "edge":
        state, _, _ = unpack_edge_payload(payload)
        state.pop("_invalidated_by_predicates", None)
        state.pop("_salience_half_life", None)
        state.pop("_revision_count_offset", None)
        state.pop("_first_seen_step", None)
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
    cleaned = dict(payload)
    cleaned.pop("_revision_count_offset", None)
    cleaned.pop("_first_seen_step", None)
    return cleaned


# ---------------------------------------------------------------------------
# Pure Graph Patch Materializers & Record Decoders
# ---------------------------------------------------------------------------


def materialize_alias_patch(
    alias: str | AliasInput,
    entity_id: str,
    existing_payload: Mapping[str, Any] | None = None,
    *,
    default_kind: str = "epithet",
) -> tuple[str, str, dict[str, Any]] | None:
    """Normalizes one alias patch and enforces disguise-downgrade & duplicate guards."""
    if isinstance(alias, AliasInput):
        alias_str = alias.alias.strip()
        if not alias_str:
            return None
        target_entity_id = alias.entity_id or entity_id
        alias_payload: dict[str, Any] = {"alias": alias_str, "kind": alias.kind}
        if alias.lang is not None and alias.lang.strip():
            alias_payload["lang"] = alias.lang.strip().lower()
        if alias.persona_name is not None:
            alias_payload["persona_name"] = alias.persona_name
    else:
        alias_str = str(alias).strip()
        if not alias_str:
            return None
        target_entity_id = entity_id
        alias_payload = {"alias": alias_str, "kind": default_kind}

    subject_key = alias_subject_key(target_entity_id, alias_str)
    if existing_payload is not None:
        if (
            existing_payload.get("kind") == "disguise"
            and alias_payload.get("kind") == "epithet"
        ):
            return None
        if dict(existing_payload) == alias_payload:
            return None
    return subject_key, target_entity_id, alias_payload


def materialize_entity_patch(
    ed: EntityPatch,
    active: EntityRecord | None,
) -> tuple[bool, int | None, dict[str, Any]] | None:
    """Materializes an ``EntityPatch`` against active state.

    Returns ``(is_tombstone, valid_until_step, payload)`` or ``None`` if no-op.
    """
    if ed.remove:
        tombstone_payload = dict(ed.tombstone_payload) if ed.tombstone_payload else {}
        return True, None, tombstone_payload

    base_attrs = (
        {}
        if ed.replace_base_attributes
        else (dict(active.base_attributes) if active is not None else {})
    )
    base_attrs.update(ed.base_attributes)
    base_attrs = {k: v for k, v in base_attrs.items() if v is not None}

    current_state = (
        {}
        if (ed.replace_state or not ed.merge_state)
        else (dict(active.state) if active is not None else {})
    )
    current_state.update(ed.state)
    current_state = {k: v for k, v in current_state.items() if v is not None}

    current_private = (
        {}
        if (ed.replace_state or not ed.merge_state)
        else (dict(active.private_state) if active is not None else {})
    )
    current_private.update(ed.private_state)
    current_private = {k: v for k, v in current_private.items() if v is not None}

    canonical_name = ed.canonical_name or (
        active.canonical_name if active is not None else ed.entity_id
    )
    kind = ed.kind or (active.kind if active is not None else "character")

    has_state_mutation = bool(
        ed.state or ed.private_state or not ed.merge_state or ed.replace_state
    )
    caused_by = ed.caused_by_episode_id
    if (
        caused_by is None
        and active is not None
        and ed.merge_state
        and not has_state_mutation
    ):
        caused_by = active.caused_by_episode_id
    reason = ed.reason
    if (
        reason is None
        and active is not None
        and ed.merge_state
        and not has_state_mutation
    ):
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
    if is_noop:
        return None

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
    return False, valid_until, payload


def materialize_edge_patch(
    rd: EdgePatch,
    active_edge: DirectedEdgeRecord | None,
) -> tuple[str, bool, int | None, dict[str, Any]] | None:
    """Materializes an ``EdgePatch`` against active state.

    Returns ``(subject_key, is_tombstone, valid_until_step, payload)`` or ``None`` if no-op.
    """
    subject_key = edge_subject_key(rd.source_id, rd.target_id, rd.relation_type)
    if rd.remove:
        return subject_key, True, None, {}

    edge_state = (
        dict(active_edge.state) if (active_edge is not None and rd.merge) else {}
    )
    edge_state.update(rd.state)
    edge_state = {k: v for k, v in edge_state.items() if v is not None}

    has_edge_mutation = bool(rd.state or not rd.merge)
    caused_by = rd.caused_by_episode_id
    if (
        caused_by is None
        and active_edge is not None
        and rd.merge
        and not has_edge_mutation
    ):
        caused_by = active_edge.caused_by_episode_id
    reason = rd.reason
    if (
        reason is None
        and active_edge is not None
        and rd.merge
        and not has_edge_mutation
    ):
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
        return None

    edge_payload = pack_edge_payload(
        edge_state,
        caused_by_episode_id=caused_by,
        reason=reason,
    )
    if inv_preds:
        edge_payload["_invalidated_by_predicates"] = list(inv_preds)
    if half_life is not None:
        edge_payload["_salience_half_life"] = float(half_life)
    return subject_key, False, valid_until, edge_payload


def entity_from_revision_dict(rev: Mapping[str, Any]) -> EntityRecord:
    p = rev["payload"]
    prior_p = rev.get("prior_payload")
    prior_state = prior_p.get("state") if isinstance(prior_p, Mapping) else None
    raw_inv = p.get("_invalidated_by_predicates")
    inv_preds = (
        tuple(str(x) for x in raw_inv) if isinstance(raw_inv, (list, tuple)) else ()
    )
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
        prior_state=dict(prior_state) if isinstance(prior_state, Mapping) else None,
        prior_step=rev.get("prior_step") if prior_state is not None else None,
        revision_count=rev.get("revision_count", 1),
    )


def edge_from_revision_dict(
    rev: Mapping[str, Any], default_relation: str = "stance"
) -> DirectedEdgeRecord:
    state, caused_by, reason = unpack_edge_payload(rev["payload"])
    raw_inv = state.pop("_invalidated_by_predicates", None)
    inv_preds = (
        tuple(str(x) for x in raw_inv) if isinstance(raw_inv, (list, tuple)) else ()
    )
    raw_hl = state.pop("_salience_half_life", None)
    half_life = float(raw_hl) if isinstance(raw_hl, (int, float)) else None
    prior_p = rev.get("prior_payload")
    prior_state = None
    if isinstance(prior_p, Mapping):
        prior_state, _, _ = unpack_edge_payload(prior_p)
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


def alias_from_revision_dict(rev: Mapping[str, Any]) -> AliasRecord:
    p = rev["payload"]
    return AliasRecord(
        alias=p.get("alias") or rev["subject_key"],
        entity_id=rev["source_id"],
        kind=cast(Any, p.get("kind", "epithet")),
        lang=p.get("lang"),
        persona_name=p.get("persona_name"),
        valid_from_step=rev["valid_from_step"],
    )


def active_state_from_revisions(
    revs: Sequence[Mapping[str, Any]],
    *,
    edge_types: Sequence[str] | None = None,
    include_edges: bool = True,
) -> tuple[list[EntityRecord], list[AliasRecord], list[DirectedEdgeRecord]]:
    entities: list[EntityRecord] = []
    aliases: list[AliasRecord] = []
    edges: list[DirectedEdgeRecord] = []
    allowed = set(edge_types) if edge_types is not None else None
    for r in revs:
        rtype = r["record_type"]
        if rtype == "entity":
            entities.append(entity_from_revision_dict(r))
        elif rtype == "alias":
            aliases.append(alias_from_revision_dict(r))
        elif rtype == "edge" and include_edges:
            rel = r.get("relation_type") or "stance"
            if allowed is None or rel in allowed:
                edges.append(edge_from_revision_dict(r, default_relation=rel))
    return entities, aliases, edges


def apply_graph_patch_to_bucket(
    bucket: TimelineBucket,
    step: int,
    patch: GraphPatch,
    *,
    alloc_rev_id: Callable[[], int],
    get_entity: Callable[[str, int], EntityRecord | None],
    get_edge: Callable[[str, str, str, int], DirectedEdgeRecord | None],
    get_alias_payload: Callable[[str, int], dict[str, Any] | None],
) -> None:
    """Applies a ``GraphPatch`` to a ``TimelineBucket`` using shared materializers."""

    def _append(
        *,
        record_type: str,
        subject_key: str,
        relation_type: str | None,
        source_id: str | None,
        target_id: str | None,
        is_tombstone: bool,
        valid_until_step: int | None,
        payload: dict[str, Any],
    ) -> None:
        rev = KernelGraphRev(
            revision_id=alloc_rev_id(),
            timeline_id=bucket.timeline_id,
            step=int(step),
            record_type=record_type,
            subject_key=subject_key,
            relation_type=relation_type,
            source_id=source_id,
            target_id=target_id,
            is_tombstone=is_tombstone,
            valid_until_step=(
                int(valid_until_step) if valid_until_step is not None else None
            ),
            payload=fast_copy(payload),
        )
        bucket.revisions.setdefault((record_type, subject_key), []).append(rev)

    for ed in patch.entities:
        active = None if ed.remove else get_entity(ed.entity_id, step)
        mat = materialize_entity_patch(ed, active)
        if ed.remove:
            assert mat is not None
            _, _, tombstone_payload = mat
            _append(
                record_type="entity",
                subject_key=ed.entity_id,
                relation_type=None,
                source_id=ed.entity_id,
                target_id=None,
                is_tombstone=True,
                valid_until_step=None,
                payload=tombstone_payload,
            )
            continue
        if mat is not None:
            _, valid_until, payload = mat
            _append(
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
            raw_text = (
                alias.alias.strip()
                if isinstance(alias, AliasInput)
                else str(alias).strip()
            )
            if not raw_text:
                continue
            target_entity_id = (
                (alias.entity_id or ed.entity_id)
                if isinstance(alias, AliasInput)
                else ed.entity_id
            )
            skey = alias_subject_key(target_entity_id, raw_text)
            alias_mat = materialize_alias_patch(
                alias, ed.entity_id, get_alias_payload(skey, step)
            )
            if alias_mat is not None:
                skey, target_entity_id, alias_payload = alias_mat
                _append(
                    record_type="alias",
                    subject_key=skey,
                    relation_type=None,
                    source_id=target_entity_id,
                    target_id=None,
                    is_tombstone=False,
                    valid_until_step=None,
                    payload=alias_payload,
                )
        for alias in ed.remove_aliases:
            _append(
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
        active_edge = (
            None
            if rd.remove
            else get_edge(rd.source_id, rd.target_id, rd.relation_type, step)
        )
        edge_mat = materialize_edge_patch(rd, active_edge)
        if edge_mat is None:
            continue
        skey, is_tombstone, valid_until, edge_payload = edge_mat
        _append(
            record_type="edge",
            subject_key=skey,
            relation_type=rd.relation_type,
            source_id=rd.source_id,
            target_id=rd.target_id,
            is_tombstone=is_tombstone,
            valid_until_step=valid_until,
            payload=edge_payload,
        )


# ---------------------------------------------------------------------------
# Shared In-Memory Bucket & Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KernelGraphRev:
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
class KernelBelief:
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
class TimelineBucket:
    timeline_id: str
    parent_id: str | None
    fork_step: int | None
    metadata: dict[str, Any] = field(default_factory=dict)
    revisions: dict[tuple[str, str], list[KernelGraphRev]] = field(default_factory=dict)
    episodes: dict[str, tuple[EpisodeRecord, bytes]] = field(default_factory=dict)
    epistemics: list[KernelBelief] = field(default_factory=list)
    voice: dict[str, tuple[VoiceExemplar, bytes]] = field(default_factory=dict)
    commitments: dict[tuple[str, int], CommitmentRecord] = field(default_factory=dict)
    checkpoints: dict[int, StepCheckpoint] = field(default_factory=dict)
    version: int = 0

    def clone_shallow(self) -> TimelineBucket:
        return TimelineBucket(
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

    def delete_where(self, predicate: Callable[[int], bool]) -> int:
        deleted = 0
        for key in list(self.revisions):
            orig = self.revisions[key]
            kept = [r for r in orig if not predicate(r.step)]
            deleted += len(orig) - len(kept)
            if kept:
                self.revisions[key] = kept
            else:
                del self.revisions[key]
        for eid in [k for k, (rec, _) in self.episodes.items() if predicate(rec.step)]:
            del self.episodes[eid]
            deleted += 1
        kept_epi = [b for b in self.epistemics if not predicate(b.step)]
        deleted += len(self.epistemics) - len(kept_epi)
        self.epistemics = kept_epi
        for xid in [k for k, (ex, _) in self.voice.items() if predicate(ex.step)]:
            del self.voice[xid]
            deleted += 1
        for ck in [k for k, c in self.commitments.items() if predicate(c.step)]:
            del self.commitments[ck]
            deleted += 1
        for s in [s for s in self.checkpoints if predicate(s)]:
            del self.checkpoints[s]
            deleted += 1
        return deleted


LineageSlice = Sequence[tuple[TimelineBucket, int | None, int]]


# ---------------------------------------------------------------------------
# Graph & History Lineage Reducers
# ---------------------------------------------------------------------------


def reduce_active_revisions(
    lineage: LineageSlice,
    cutoff_step: int | None,
    record_type: str | None = None,
    *,
    subject_key: str | None = None,
    source_id: str | None = None,
    target_id: str | None = None,
    relation_type: str | None = None,
) -> list[dict[str, Any]]:
    if not lineage:
        return []
    grouped: dict[tuple[str, str], list[tuple[int, KernelGraphRev]]] = {}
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
        by_step: dict[int, tuple[int, KernelGraphRev]] = {}
        for depth, rev in items:
            prev = by_step.get(rev.step)
            if prev is None or (depth, -rev.revision_id) < (
                prev[0],
                -prev[1].revision_id,
            ):
                by_step[rev.step] = (depth, rev)
        deduped = list(by_step.values())
        deduped.sort(
            key=lambda pair: (pair[0], -pair[1].step, -pair[1].revision_id)
        )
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
        payload_dict = fast_copy(winner.payload)
        payload_dict.pop("_revision_count_offset", None)
        payload_dict.pop("_first_seen_step", None)
        offset_by_step: dict[int, int] = {}
        stored_first_seens: list[int] = []
        for _, rev in items:
            raw_off = rev.payload.get("_revision_count_offset")
            if isinstance(raw_off, (int, float)):
                off_val = int(raw_off)
                prev_off = offset_by_step.get(rev.step, 0)
                if off_val > prev_off:
                    offset_by_step[rev.step] = off_val
            raw_fs = rev.payload.get("_first_seen_step")
            if isinstance(raw_fs, (int, float)):
                stored_first_seens.append(int(raw_fs))
        rev_offset = sum(offset_by_step.values())
        if stored_first_seens:
            eff_first_seen = min(int(computed_first_seen), *stored_first_seens)
        else:
            eff_first_seen = int(computed_first_seen)

        prior_payload: dict[str, Any] | None = None
        prior_step: int | None = None
        if len(deduped) > 1:
            prior_rev = deduped[1][1]
            if not prior_rev.is_tombstone:
                prior_payload = fast_copy(prior_rev.payload)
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


def reduce_history(
    lineage: LineageSlice,
    subject_key: str,
    *,
    record_type: str | None = None,
) -> list[HistoryEntry]:
    grouped: dict[tuple[str, int], tuple[int, KernelGraphRev]] = {}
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
                if prev is None or (depth, -rev.revision_id) < (
                    prev[0],
                    -prev[1].revision_id,
                ):
                    grouped[key] = (depth, rev)
    by_type: dict[str, list[KernelGraphRev]] = {}
    for _, rev in grouped.values():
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


# ---------------------------------------------------------------------------
# Epistemic Reducers & Migration Planner
# ---------------------------------------------------------------------------


def belief_from_update(
    belief_id: int,
    timeline_id: str,
    step: int,
    upd: EpistemicUpdate,
    embedding: bytes = b"",
) -> KernelBelief:
    if upd.scope == "chain":
        chain_str = canonical_observer_chain(upd.observer_chain)
        belief_order = len(upd.observer_chain)
    else:
        chain_str = ""
        belief_order = 0
    return KernelBelief(
        id=belief_id,
        timeline_id=timeline_id,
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
        believed_embedding=bytes(embedding),
        metadata=dict(upd.metadata) if upd.metadata else {},
        group_members=(
            frozenset(upd.group_members)
            if upd.scope == "group" and upd.group_members
            else frozenset()
        ),
    )


def belief_from_row(
    row: BeliefRow,
    *,
    matched_group_members: Sequence[str] | None = None,
) -> KernelBelief:
    chain_str = (
        canonical_observer_chain(row.observer_chain)
        if row.scope == "chain"
        else ""
    )
    if row.scope == "group":
        if row.group_members:
            members = frozenset(row.group_members)
        elif matched_group_members:
            members = frozenset(
                m.strip() for m in matched_group_members if isinstance(m, str) and m.strip()
            )
        else:
            members = frozenset()
    else:
        members = frozenset()
    return KernelBelief(
        id=row.id,
        timeline_id=row.timeline_id,
        step=row.step,
        scope=row.scope,
        observer_chain=chain_str,
        belief_order=row.belief_order,
        target_type=row.target_type,
        target_key=row.target_key,
        status=row.status,
        source=row.source,
        representation=row.representation,
        as_of_step=row.as_of_step,
        believed_payload=(
            copy.deepcopy(row.believed_payload)
            if row.believed_payload is not None
            else None
        ),
        is_deceptive=row.is_deceptive,
        believed_embedding=row.believed_embedding,
        metadata=dict(row.metadata),
        group_members=members,
    )


def belief_to_row(b: KernelBelief) -> BeliefRow:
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
            copy.deepcopy(b.believed_payload)
            if b.believed_payload is not None
            else None
        ),
        is_deceptive=b.is_deceptive,
        believed_embedding=b.believed_embedding,
        metadata=dict(b.metadata),
        group_members=b.group_members,
    )


def belief_matches_chain(
    b: KernelBelief,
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


def select_latest_beliefs(
    lineage: LineageSlice,
    observer_chain: Sequence[str],
    *,
    target_types: Sequence[TargetType] | None = None,
    target_keys: Sequence[str] | None = None,
    include_inactive: bool = False,
    deleted_episode_ids: set[str] | None = None,
) -> list[KernelBelief]:
    clean_chain = [
        c.strip() for c in observer_chain if isinstance(c, str) and c.strip()
    ]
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

    winners: dict[tuple[str, str], tuple[int, KernelBelief]] = {}
    for bucket, max_step, depth in lineage:
        for b in bucket.epistemics:
            if max_step is not None and b.step > max_step:
                continue
            if (
                deleted_episode_ids
                and b.target_type == "episode"
                and b.target_key in deleted_episode_ids
            ):
                continue
            if type_set is not None and b.target_type not in type_set:
                continue
            if key_set is not None and b.target_key not in key_set:
                continue
            if not belief_matches_chain(b, chain_str, unique_agents):
                continue
            tkey = (b.target_type, b.target_key)
            prev = winners.get(tkey)
            rank = (depth, -b.step, -b.id)
            if prev is None or rank < (prev[0], -prev[1].step, -prev[1].id):
                winners[tkey] = (depth, b)

    rows = [b for _, b in winners.values() if include_inactive or b.status == "active"]
    rows.sort(key=lambda item: (item.target_type, item.target_key))
    return rows


FallbackRevisionLookup = Callable[
    [TargetType, str, int, int | None],
    tuple[int | None, str | None, str | None, str | None, bool, dict[str, Any] | None] | None,
]


def reduce_watermarked_graph(
    lineage: LineageSlice,
    cutoff_step: int | None,
     beliefs: Sequence[KernelBelief],
    *,
    fallback_lookup: FallbackRevisionLookup | None = None,
) -> list[WatermarkedRevisionRow]:
    if not beliefs:
        return []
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

        best_rev: tuple[int, KernelGraphRev] | None = None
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
                rev_state = decode_revision_state(
                    rv.record_type, rv.payload, source_id=rv.source_id
                )
        elif wm is not None and fallback_lookup is not None:
            fb = fallback_lookup(b.target_type, b.target_key, wm, ttl_step)
            if fb is not None:
                rev_step, relation_type, source_id, target_id, is_tombstone, rev_state = fb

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


def reduce_known_episode_beliefs(
    get_active_fn: Callable[[Sequence[str]], list[BeliefRow]],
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
        beliefs = get_active_fn(chain)
        hits: set[str] = set()
        for b in beliefs:
            hits.add(b.target_key)
            by_episode.setdefault(b.target_key, []).append(
                replace(b, queried_chain=list(chain))
            )
        per_chain_hits.append(hits)
    if observer_filter.mode == "all":
        common = set.intersection(*per_chain_hits) if per_chain_hits else set()
        return {eid: by_episode[eid] for eid in sorted(common) if eid in by_episode}
    return by_episode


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


def reduce_target_observers(
    ordered_rows: Sequence[KernelBelief],
) -> TargetObserversRow:
    """Reduces chronologically ordered (oldest -> newest) beliefs for one target."""
    is_public = False
    public_divergent = False
    public_source: EpistemicSource | None = None
    entity_state: dict[str, tuple[str, bool, EpistemicSource]] = {}
    chain_state: dict[str, tuple[str, bool]] = {}
    for r in ordered_rows:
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


def reduce_observer_chains(
    beliefs: Iterable[KernelBelief],
    *,
    seed_chains: Iterable[Sequence[str]] = (),
) -> list[list[str]]:
    chains: set[tuple[str, ...]] = {tuple(c) for c in seed_chains if c}
    for b in beliefs:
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


def remap_epistemic_target_key(
    target_type: str,
    target_key: str,
    dup_id: str,
    canon_id: str,
) -> str | None:
    """Remaps ``dup_id`` inside an epistemic target_key.

    Returns ``None`` if and only if an edge target collapses to a self-loop
    (``new_src == new_tgt``); returns the original ``target_key`` if unchanged.
    """
    if target_type == "entity":
        return canon_id if target_key == dup_id else target_key
    if target_type == "alias":
        prefix = f"{dup_id}:"
        if target_key.startswith(prefix):
            return f"{canon_id}:{target_key[len(prefix):]}"
        return target_key
    if target_type == "edge":
        parsed = parse_edge_subject_key(target_key)
        if parsed is not None:
            new_src = canon_id if parsed.source_id == dup_id else parsed.source_id
            new_tgt = canon_id if parsed.target_id == dup_id else parsed.target_id
            if new_src == new_tgt:
                return None
            return edge_subject_key(new_src, new_tgt, parsed.relation_type)
    return target_key


def plan_epistemic_entity_migration(
    ordered_beliefs_oldest_first: Sequence[KernelBelief],
    duplicate_id: str,
    canonical_id: str,
) -> tuple[list[tuple[EpistemicUpdate, bytes]], list[EpistemicUpdate]]:
    """Lineage-safe epistemic entity merge planner shared across all storage backends."""
    rewrites: list[tuple[EpistemicUpdate, bytes]] = []
    suppress: list[EpistemicUpdate] = []
    seen_migrated_keys: set[tuple[str, str, str, str]] = set()

    for b in reversed(ordered_beliefs_oldest_first):
        scope = b.scope
        raw_chain = parse_observer_chain(b.observer_chain)
        raw_members = sorted(b.group_members)
        target_type = b.target_type
        target_key = b.target_key

        chain_has_dup = duplicate_id in raw_chain
        group_has_dup = duplicate_id in raw_members
        remapped_target = remap_epistemic_target_key(
            target_type, target_key, duplicate_id, canonical_id
        )
        target_changed = remapped_target != target_key
        if not (chain_has_dup or group_has_dup or target_changed):
            continue

        if scope == "chain":
            new_chain = [canonical_id if c == duplicate_id else c for c in raw_chain]
            dedup_key = (
                scope,
                canonical_observer_chain(new_chain),
                target_type,
                remapped_target or "",
            )
            new_members: list[str] = []
        elif scope == "group":
            new_members = sorted(
                {canonical_id if m == duplicate_id else m for m in raw_members}
            )
            dedup_key = (
                scope,
                ",".join(new_members),
                target_type,
                remapped_target or "",
            )
            new_chain = []
        else:
            new_chain = []
            new_members = []
            dedup_key = (scope, "", target_type, remapped_target or "")

        if dedup_key in seen_migrated_keys:
            continue
        seen_migrated_keys.add(dedup_key)

        if b.status == "active" and remapped_target is not None:
            rewrites.append(
                (
                    EpistemicUpdate(
                        scope=cast(Any, scope),
                        observer_chain=new_chain if scope == "chain" else [],
                        group_members=new_members if scope == "group" else [],
                        target_type=target_type,
                        target_key=remapped_target,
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

        if scope == "chain" and chain_has_dup:
            suppress.append(
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=raw_chain,
                    target_type=target_type,
                    target_key=target_key,
                    status="suppressed",
                    source=b.source,
                )
            )

    return rewrites, suppress


# ---------------------------------------------------------------------------
# Episode, Voice, Commitment, Diff & Metadata Reducers
# ---------------------------------------------------------------------------


def query_tokens(text: str, *, max_terms: int = 12) -> set[str]:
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


def rank_and_limit_episode_candidates(
    candidates: Sequence[tuple[EpisodeRecord, bytes]],
    query: EpisodeQuery,
    *,
    visible_episode_ids: set[str] | None = None,
) -> list[tuple[EpisodeRecord, bytes]]:
    filtered = (
        [pair for pair in candidates if pair[0].episode_id in visible_episode_ids]
        if visible_episode_ids is not None
        else list(candidates)
    )
    if query.limit is not None:
        lim = max(1, int(query.limit))
        pinned = set(query.pinned_episode_ids or ())
        cues = set(query.cue_entity_ids or ())
        q_tokens = query_tokens(query.query_text)

        def _sort_key(item: tuple[EpisodeRecord, bytes]) -> tuple[Any, ...]:
            rec = item[0]
            pin_score = 1 if rec.episode_id in pinned else 0
            cue_score = 0
            if cues and (
                rec.location_id in cues
                or any(k in cues for k in rec.participants)
                or any(w in cues for w in rec.witnesses)
            ):
                cue_score += 1
            if q_tokens and (query_tokens(rec.summary) & q_tokens):
                cue_score += 1
            return (-pin_score, -cue_score, -rec.salience, -rec.step, -rec.seq)

        filtered.sort(key=_sort_key)
        filtered = filtered[:lim]

    filtered.sort(key=lambda pair: (pair[0].step, pair[0].seq), reverse=True)
    return filtered


def filter_queried_episodes(
    episodes: Sequence[EpisodeRecord],
    query: EpisodeQuery,
) -> list[EpisodeRecord]:
    part_set = set(query.participants)
    results: list[EpisodeRecord] = []
    for ep in episodes:
        if ep.salience < query.min_salience:
            continue
        if query.predicate is not None and ep.predicate != query.predicate:
            continue
        if query.location_id is not None and ep.location_id != query.location_id:
            continue
        if query.step_range is not None and not (
            query.step_range[0] <= ep.step <= query.step_range[1]
        ):
            continue
        if part_set:
            ep_entities = set(ep.participants) | set(ep.witnesses)
            if query.match_all_participants:
                if not part_set.issubset(ep_entities):
                    continue
            elif not (part_set & ep_entities):
                continue
        results.append(ep)
    results.sort(key=lambda e: (e.step, e.seq, e.episode_id))
    return results


def plan_episode_entity_migration(
    candidates: Sequence[tuple[EpisodeRecord, bytes]],
    duplicate_id: str,
    canonical_id: str,
    *,
    target_timeline_id: str,
) -> list[tuple[EpisodeRecord, bytes]]:
    updates: list[tuple[EpisodeRecord, bytes]] = []
    for ep, emb in candidates:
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
                            "timeline_id": target_timeline_id,
                            "participants": new_participants,
                            "witnesses": new_witnesses,
                            "location_id": new_loc,
                        }
                    ),
                    emb,
                )
            )
    return updates


def plan_voice_entity_migration(
    candidates: Sequence[tuple[VoiceExemplar, bytes]],
    duplicate_id: str,
    canonical_id: str,
    *,
    target_timeline_id: str,
) -> list[tuple[VoiceExemplar, bytes]]:
    updates: list[tuple[VoiceExemplar, bytes]] = []
    for ex, emb in candidates:
        if ex.speaker_id != duplicate_id and ex.addressee_id != duplicate_id:
            continue
        new_speaker = canonical_id if ex.speaker_id == duplicate_id else ex.speaker_id
        new_addressee = (
            canonical_id if ex.addressee_id == duplicate_id else ex.addressee_id
        )
        if new_addressee == new_speaker:
            new_addressee = None
        updates.append(
            (
                ex.model_copy(
                    update={
                        "timeline_id": target_timeline_id,
                        "speaker_id": new_speaker,
                        "addressee_id": new_addressee,
                    }
                ),
                emb,
            )
        )
    return updates


def filter_active_commitments(
    latest: Mapping[str, CommitmentRecord],
    cutoff_step: int | None,
    *,
    actor_id: str | None = None,
    include_inactive: bool = False,
    observer_filter: ObserverFilter | None = None,
) -> list[CommitmentRecord]:
    results: list[CommitmentRecord] = []
    for rec in sorted(
        latest.values(), key=lambda c: (int(c.step), c.actor_id, c.commitment_id)
    ):
        if actor_id is not None and rec.actor_id != actor_id:
            continue
        if not include_inactive and not rec.is_active_at(cutoff_step):
            continue
        if not commitment_visible_to(rec, observer_filter):
            continue
        results.append(rec)
    return results


def diff_revision_maps(
    revs_a: Mapping[str, dict[str, Any]],
    revs_b: Mapping[str, dict[str, Any]],
) -> TimelineDiff:
    only_in_a: list[str] = []
    only_in_b: list[str] = []
    changed: list[TimelineDiffChange] = []
    identical: list[str] = []
    for key in sorted(set(revs_a) | set(revs_b)):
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


def invalidate_timeline_step_metadata_keys(
    items: Iterable[tuple[str, str]],
    timeline_id: str,
    *,
    gt_step: int | None = None,
    exact_steps: set[int] | None = None,
) -> list[str]:
    """Selects step-scoped metadata keys for ``timeline_id`` invalidated by rollback/delete.

    Decouples Layer 1 storage from specific Layer 3 toolkit prefixes by matching any
    colon-namespaced key ``<namespace>:<timeline_id>:<key>`` storing JSON ``{"step": ...}``.
    """
    marker = f":{timeline_id}:"
    to_delete: list[str] = []
    for key, raw_value in items:
        if marker not in key:
            continue
        if gt_step is None and exact_steps is None:
            to_delete.append(key)
            continue
        try:
            data = json.loads(raw_value)
            synced_step = int(data.get("step", 0))
        except (ValueError, TypeError, AttributeError):
            to_delete.append(key)
            continue
        if (gt_step is not None and synced_step > gt_step) or (
            exact_steps is not None and synced_step in exact_steps
        ):
            to_delete.append(key)
    return to_delete
