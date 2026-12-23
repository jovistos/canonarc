from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

from ...keys import canonical_observer_chain, parse_observer_chain
from ...models import EpistemicSource, TargetType
from ..records import BeliefRow, TargetObserversRow, WatermarkedRevisionRow
from .codec import decode_revision_state
from .schema import LINEAGE_CTE_SQL, _bind_in_clause


def build_matching_beliefs_cte(
    *,
    observer_chain: Sequence[str],
    params: dict[str, Any],
    target_types: Sequence[TargetType] | None = None,
    target_keys: Sequence[str] | None = None,
) -> str | None:
    clean_chain = [c.strip() for c in observer_chain if isinstance(c, str) and c.strip()]
    if not clean_chain:
        return None

    params["chain_str"] = canonical_observer_chain(clean_chain)
    unique_agents = sorted(set(clean_chain))
    params["u_count"] = len(unique_agents)
    u_in = _bind_in_clause("u", unique_agents, params)

    extra_filters: list[str] = []
    if target_types is not None:
        t_list = sorted({t for t in target_types if t})
        if not t_list:
            return None
        t_in = _bind_in_clause("tt", t_list, params)
        extra_filters.append(f"es.target_type IN ({t_in})")
    if target_keys is not None:
        k_list = sorted({k for k in target_keys if k})
        if not k_list:
            return None
        k_in = _bind_in_clause("tk", k_list, params)
        extra_filters.append(f"es.target_key IN ({k_in})")

    extra_sql = (" AND " + " AND ".join(extra_filters)) if extra_filters else ""

    return f"""matching_beliefs AS (
            SELECT
                es.id,
                es.timeline_id,
                es.step,
                es.scope,
                es.observer_chain,
                es.belief_order,
                es.target_type,
                es.target_key,
                es.status,
                es.source,
                es.representation,
                es.as_of_step,
                es.believed_payload,
                es.is_deceptive,
                es.believed_embedding,
                es.metadata,
                l.depth,
                ROW_NUMBER() OVER (
                    PARTITION BY es.target_type, es.target_key
                    ORDER BY l.depth ASC, es.step DESC, es.id DESC
                ) AS rn
            FROM epistemic_states es
            JOIN lineage l
              ON es.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR es.step <= l.max_step)
            WHERE (
                (es.scope = 'chain' AND es.observer_chain = :chain_str)
                OR (es.scope = 'public')
                OR (es.scope = 'group' AND (
                    SELECT COUNT(*)
                    FROM epistemic_group_members gm
                    WHERE gm.epistemic_id = es.id
                      AND gm.entity_id IN ({u_in})
                ) = :u_count)
            )
            {extra_sql}
        ),
        active_beliefs AS (
            SELECT * FROM matching_beliefs
            WHERE rn = 1 AND status = 'active'
        )"""


def row_to_belief(row: sqlite3.Row) -> BeliefRow:
    raw_payload = row["believed_payload"]
    raw_meta = row["metadata"]
    return BeliefRow(
        id=int(row["id"]),
        timeline_id=str(row["timeline_id"]),
        step=int(row["step"]),
        scope=row["scope"],
        observer_chain=parse_observer_chain(row["observer_chain"]),
        belief_order=int(row["belief_order"]),
        target_type=row["target_type"],
        target_key=str(row["target_key"]),
        status=row["status"],
        source=row["source"],
        representation=row["representation"],
        as_of_step=row["as_of_step"],
        believed_payload=json.loads(raw_payload) if raw_payload is not None else None,
        is_deceptive=bool(row["is_deceptive"]),
        believed_embedding=bytes(row["believed_embedding"]) if row["believed_embedding"] else b"",
        metadata=json.loads(raw_meta) if raw_meta else {},
    )


def watermarked_revisions_query(cte: str) -> str:
    return (
        LINEAGE_CTE_SQL
        + ",\n        "
        + cte
        + """,
        watermarked_revs AS (
            SELECT
                b.id,
                b.timeline_id,
                b.step AS formed_at_step,
                b.scope,
                b.observer_chain,
                b.belief_order,
                b.target_type,
                b.target_key,
                b.status,
                b.source,
                b.representation,
                b.as_of_step,
                b.believed_payload,
                b.is_deceptive,
                b.metadata AS belief_metadata,
                r.revision_id,
                r.step AS rev_step,
                r.relation_type,
                r.source_id,
                r.target_id,
                r.is_tombstone,
                r.valid_until_step AS rev_valid_until_step,
                r.payload AS rev_payload,
                ROW_NUMBER() OVER (
                    PARTITION BY b.target_type, b.target_key
                    ORDER BY
                        CASE WHEN r.revision_id IS NULL THEN 1 ELSE 0 END ASC,
                        rl.depth ASC,
                        r.step DESC,
                        r.revision_id DESC
                ) AS rev_rn
            FROM active_beliefs b
            LEFT JOIN lineage rl ON 1 = 1
            LEFT JOIN graph_revisions r
              ON r.timeline_id = rl.timeline_id
             AND r.record_type = b.target_type
             AND r.subject_key = b.target_key
             AND (rl.max_step IS NULL OR r.step <= rl.max_step)
             AND (
                 (b.as_of_step IS NOT NULL AND r.step <= b.as_of_step)
                 OR (b.as_of_step IS NULL AND b.believed_payload IS NULL AND r.step <= b.step)
             )
        )
        SELECT *
        FROM watermarked_revs
        WHERE rev_rn = 1
        ORDER BY target_type ASC, target_key ASC;
        """
    )


def watermarked_row_to_result(
    r: sqlite3.Row,
    *,
    cutoff_step: int | None = None,
) -> WatermarkedRevisionRow:
    raw_valid_until = r["rev_valid_until_step"]
    is_expired = False
    if r["revision_id"] is not None and raw_valid_until is not None:
        if r["as_of_step"] is not None:
            ttl_step: int | None = int(r["as_of_step"])
        elif r["believed_payload"] is None:
            ttl_step = int(cutoff_step) if cutoff_step is not None else int(r["formed_at_step"])
        else:
            ttl_step = None
        if ttl_step is not None and ttl_step >= int(raw_valid_until):
            is_expired = True
    is_tombstone = (bool(r["is_tombstone"]) or is_expired) if r["revision_id"] is not None else False
    rev_state: dict[str, Any] | None = None
    if r["rev_payload"] is not None and not is_tombstone:
        raw_payload = json.loads(r["rev_payload"])
        if isinstance(raw_payload, dict):
            raw_payload.pop("_revision_count_offset", None)
            raw_payload.pop("_first_seen_step", None)
            rev_state = decode_revision_state(
                str(r["target_type"]),
                raw_payload,
                source_id=r["source_id"],
            )
    return WatermarkedRevisionRow(
        id=int(r["id"]),
        timeline_id=str(r["timeline_id"]),
        formed_at_step=int(r["formed_at_step"]),
        scope=r["scope"],
        observer_chain=parse_observer_chain(r["observer_chain"]),
        belief_order=int(r["belief_order"]),
        target_type=r["target_type"],
        target_key=str(r["target_key"]),
        status=r["status"],
        source=r["source"],
        representation=r["representation"],
        as_of_step=r["as_of_step"],
        believed_payload=(
            json.loads(r["believed_payload"]) if r["believed_payload"] is not None else None
        ),
        is_deceptive=bool(r["is_deceptive"]),
        metadata=json.loads(r["belief_metadata"]) if r["belief_metadata"] else {},
        rev_step=r["rev_step"],
        relation_type=r["relation_type"],
        source_id=r["source_id"],
        target_id=r["target_id"],
        is_tombstone=is_tombstone,
        rev_state=rev_state,
    )


def target_observers_query() -> str:
    return (
        LINEAGE_CTE_SQL
        + """
        SELECT es.id, es.step, es.scope, es.observer_chain, es.belief_order,
               es.status, es.source, es.is_deceptive, l.depth
        FROM epistemic_states es
        JOIN lineage l
          ON es.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR es.step <= l.max_step)
        WHERE es.target_type = :target_type
          AND es.target_key = :target_key
        ORDER BY es.step ASC, l.depth DESC, es.id ASC;
        """
    )


def fetch_target_observer_rows(
    conn: sqlite3.Connection,
    timeline_id: str,
    cutoff_step: int | None,
    target_type: TargetType,
    target_key: str,
) -> tuple[list[sqlite3.Row], dict[int, list[str]]]:
    rows = conn.execute(
        target_observers_query(),
        {
            "timeline_id": timeline_id,
            "cutoff_step": cutoff_step,
            "target_type": target_type,
            "target_key": target_key,
        },
    ).fetchall()

    group_ids = [r["id"] for r in rows if r["scope"] == "group"]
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
    return rows, group_members_map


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


def _target_observers_row(
    is_public: bool,
    public_source: EpistemicSource | None,
    public_divergent: bool,
    entity_state: Mapping[str, tuple[str, bool, EpistemicSource]],
    chain_state: Mapping[str, tuple[str, bool]],
) -> TargetObserversRow:
    observers = {eid for eid, (st, _, _) in entity_state.items() if st == "active"}
    deceived_observers = {
        eid for eid, (st, has_p, _) in entity_state.items() if st == "active" and has_p
    }
    observer_sources: dict[str, EpistemicSource] = {
        eid: src
        for eid, (st, has_p, src) in entity_state.items()
        if st == "active" and not has_p
    }
    forgotten_observers = {
        eid for eid, (st, _, _) in entity_state.items() if st == "forgotten"
    }
    suppressed_observers = {
        eid for eid, (st, _, _) in entity_state.items() if st == "suppressed"
    }
    has_divergent = public_divergent or any(
        st == "active" and has_p for st, has_p in chain_state.values()
    )
    return TargetObserversRow(
        is_public=is_public,
        public_source=public_source,
        observers=observers,
        observer_sources=observer_sources,
        deceived_observers=deceived_observers,
        forgotten_observers=forgotten_observers,
        suppressed_observers=suppressed_observers,
        has_divergent_belief=has_divergent,
    )


def reduce_target_observer_state(
    rows: Sequence[sqlite3.Row],
    group_members_map: Mapping[int, list[str]],
) -> TargetObserversRow:
    is_public = False
    public_divergent = False
    public_source: EpistemicSource | None = None
    entity_state: dict[str, tuple[str, bool, EpistemicSource]] = {}
    chain_state: dict[str, tuple[str, bool]] = {}

    for r in rows:
        status = str(r["status"])
        has_deceptive_payload = bool(r["is_deceptive"])
        source: EpistemicSource = r["source"] or "perception"
        scope = str(r["scope"])
        if scope == "public":
            if (
                is_public
                and not public_divergent
                and public_source == "perception"
                and status == "active"
                and not has_deceptive_payload
            ):
                public_source = "perception"
            else:
                public_source = source if status == "active" else None
            is_public = status == "active"
            public_divergent = status == "active" and has_deceptive_payload
        elif scope == "group":
            members = group_members_map.get(int(r["id"]), [])
            for eid in members:
                entity_state[eid] = _merge_observer_state(
                    entity_state.get(eid), status, has_deceptive_payload, source
                )
            if members:
                group_key = "group:" + ",".join(sorted(members))
                chain_state[group_key] = (status, has_deceptive_payload)
        elif scope == "chain":
            chain_str = str(r["observer_chain"])
            chain_state[chain_str] = (status, has_deceptive_payload)
            if int(r["belief_order"]) == 1 and chain_str:
                entity_state[chain_str] = _merge_observer_state(
                    entity_state.get(chain_str), status, has_deceptive_payload, source
                )

    return _target_observers_row(
        is_public, public_source, public_divergent, entity_state, chain_state
    )
