from __future__ import annotations

import json
import sqlite3
from typing import Any, cast

from ...models import EpistemicUpdate
from .._kernel import (
    KernelBelief,
    plan_epistemic_entity_migration,
    remap_epistemic_target_key,
)
from .codec import fetch_group_members_map
from .schema import LINEAGE_CTE_SQL


def load_epistemic_beliefs_for_merge(
    conn: sqlite3.Connection,
    timeline_id: str,
    step: int,
) -> list[KernelBelief]:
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
    rows = conn.execute(
        epistemic_query, {"timeline_id": timeline_id, "cutoff_step": step}
    ).fetchall()
    group_ids = [int(r["id"]) for r in rows if r["scope"] == "group"]
    group_members_map = fetch_group_members_map(conn, group_ids)

    out: list[KernelBelief] = []
    for row in rows:
        payload = (
            json.loads(row["believed_payload"])
            if row["believed_payload"] is not None
            else None
        )
        meta = json.loads(row["metadata"]) if row["metadata"] else {}
        out.append(
            KernelBelief(
                id=int(row["id"]),
                timeline_id=str(row["timeline_id"]),
                step=int(row["step"]),
                scope=str(row["scope"]),
                observer_chain=str(row["observer_chain"]),
                belief_order=int(row["belief_order"]),
                target_type=cast(Any, str(row["target_type"])),
                target_key=str(row["target_key"]),
                status=str(row["status"]),
                source=cast(Any, str(row["source"])),
                representation=str(row["representation"]),
                as_of_step=(
                    int(row["as_of_step"]) if row["as_of_step"] is not None else None
                ),
                believed_payload=payload,
                is_deceptive=bool(row["is_deceptive"]),
                believed_embedding=(
                    bytes(row["believed_embedding"])
                    if row["believed_embedding"]
                    else b""
                ),
                metadata=meta,
                group_members=frozenset(group_members_map.get(int(row["id"]), ())),
            )
        )
    return out


def plan_entity_migration(
    ordered_beliefs: list[KernelBelief],
    duplicate_id: str,
    canonical_id: str,
) -> tuple[list[tuple[EpistemicUpdate, bytes]], list[EpistemicUpdate]]:
    return plan_epistemic_entity_migration(ordered_beliefs, duplicate_id, canonical_id)


__all__ = [
    "load_epistemic_beliefs_for_merge",
    "plan_entity_migration",
    "remap_epistemic_target_key",
]
