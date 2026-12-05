from __future__ import annotations

import json
import sqlite3

from ...keys import (
    canonical_observer_chain,
    edge_subject_key,
    parse_edge_subject_key,
    parse_observer_chain,
)
from ...models import EpistemicUpdate
from .schema import LINEAGE_CTE_SQL


def load_epistemic_rows(
    conn: sqlite3.Connection,
    timeline_id: str,
    step: int,
) -> tuple[list[sqlite3.Row], dict[int, list[str]]]:
    epistemic_query = (
        LINEAGE_CTE_SQL
        + """
        SELECT es.id, es.timeline_id, es.step, es.scope, es.observer_chain, es.belief_order,
               es.target_type, es.target_key, es.status, es.source, es.representation,
               es.as_of_step, es.believed_payload, es.is_deceptive, es.believed_embedding, es.metadata
        FROM epistemic_states es
        JOIN lineage l
          ON es.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR es.step <= l.max_step)
        ORDER BY es.step ASC, l.depth DESC, es.id ASC;
        """
    )
    epistemic_rows = conn.execute(
        epistemic_query, {"timeline_id": timeline_id, "cutoff_step": step}
    ).fetchall()
    group_ids = [int(r["id"]) for r in epistemic_rows if r["scope"] == "group"]
    group_members_map: dict[int, list[str]] = {}
    if group_ids:
        placeholders = ",".join("?" for _ in group_ids)
        gm_rows = conn.execute(
            f"SELECT epistemic_id, entity_id FROM epistemic_group_members WHERE epistemic_id IN ({placeholders})",
            group_ids,
        ).fetchall()
        for gmr in gm_rows:
            group_members_map.setdefault(int(gmr["epistemic_id"]), []).append(
                str(gmr["entity_id"])
            )
    return epistemic_rows, group_members_map


def _remap_target_key(
    target_type: str,
    target_key: str,
    dup_id: str,
    canon_id: str,
) -> str | None:
    """Remaps duplicate_id inside an epistemic target_key; returns None if an edge collapses to a self-loop."""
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


def _plan_migrated_row(
    row: sqlite3.Row,
    raw_members: list[str],
    duplicate_id: str,
    canonical_id: str,
) -> tuple[str, tuple[str, str, str, str], list[str], list[str], str, str, str | None] | None:
    scope = str(row["scope"])
    raw_chain = parse_observer_chain(str(row["observer_chain"]))
    target_type = str(row["target_type"])
    target_key = str(row["target_key"])

    chain_has_dup = duplicate_id in raw_chain
    group_has_dup = duplicate_id in raw_members
    remapped_target = _remap_target_key(target_type, target_key, duplicate_id, canonical_id)
    target_changed = remapped_target != target_key

    if not (chain_has_dup or group_has_dup or target_changed):
        return None

    if scope == "chain":
        new_chain = [canonical_id if c == duplicate_id else c for c in raw_chain]
        dedup_key = (scope, canonical_observer_chain(new_chain), target_type, remapped_target or "")
        new_members: list[str] = []
    elif scope == "group":
        new_members = []
        seen_m: set[str] = set()
        for m in raw_members:
            mapped = canonical_id if m == duplicate_id else m
            if mapped not in seen_m:
                seen_m.add(mapped)
                new_members.append(mapped)
        dedup_key = (
            scope,
            ",".join(sorted(new_members)),
            target_type,
            remapped_target or "",
        )
        new_chain = []
    else:
        new_chain = []
        new_members = []
        dedup_key = (scope, "", target_type, remapped_target or "")
    return scope, dedup_key, new_chain, new_members, target_type, target_key, remapped_target


def _migrated_update(
    row: sqlite3.Row,
    scope: str,
    new_chain: list[str],
    new_members: list[str],
    target_type: str,
    remapped_target: str,
) -> tuple[EpistemicUpdate, bytes]:
    payload = (
        json.loads(row["believed_payload"]) if row["believed_payload"] is not None else None
    )
    meta = json.loads(row["metadata"]) if row["metadata"] else {}
    upd = EpistemicUpdate(
        scope=scope,  # type: ignore[arg-type]
        observer_chain=new_chain if scope == "chain" else [],
        group_members=new_members if scope == "group" else [],
        target_type=target_type,  # type: ignore[arg-type]
        target_key=remapped_target,
        status="active",
        source=row["source"],
        representation=row["representation"],
        as_of_step=row["as_of_step"],
        believed_payload=payload,
        is_deceptive=bool(row["is_deceptive"]),
        metadata=meta,
    )
    embedding = bytes(row["believed_embedding"]) if row["believed_embedding"] else b""
    return upd, embedding


def _suppressed_update(
    row: sqlite3.Row,
    target_type: str,
    target_key: str,
) -> EpistemicUpdate:
    return EpistemicUpdate(
        scope="chain",
        observer_chain=parse_observer_chain(str(row["observer_chain"])),
        target_type=target_type,  # type: ignore[arg-type]
        target_key=target_key,
        status="suppressed",
        source=row["source"],
    )


def plan_entity_migration(
    epistemic_rows: list[sqlite3.Row],
    group_members_map: dict[int, list[str]],
    duplicate_id: str,
    canonical_id: str,
) -> tuple[list[tuple[EpistemicUpdate, bytes]], list[EpistemicUpdate]]:
    epistemic_rewrites: list[tuple[EpistemicUpdate, bytes]] = []
    suppress_updates: list[EpistemicUpdate] = []
    seen_migrated_keys: set[tuple[str, str, str, str]] = set()

    for row in reversed(epistemic_rows):
        raw_members = group_members_map.get(int(row["id"]), [])
        plan = _plan_migrated_row(row, raw_members, duplicate_id, canonical_id)
        if plan is None:
            continue
        scope, dedup_key, new_chain, new_members, target_type, target_key, remapped_target = plan
        if dedup_key in seen_migrated_keys:
            continue
        seen_migrated_keys.add(dedup_key)

        if row["status"] == "active" and remapped_target is not None:
            epistemic_rewrites.append(
                _migrated_update(
                    row, scope, new_chain, new_members, target_type, remapped_target
                )
            )

        if scope == "chain" and duplicate_id in parse_observer_chain(str(row["observer_chain"])):
            suppress_updates.append(_suppressed_update(row, target_type, target_key))

    return epistemic_rewrites, suppress_updates
