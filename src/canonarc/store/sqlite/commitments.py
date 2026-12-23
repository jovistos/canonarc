from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from typing import Any

from ...models import CommitmentRecord
from ..records import ObserverFilter, commitment_is_active_at, commitment_visible_to
from .schema import LINEAGE_CTE_SQL
from .session import SQLiteSession


def _row_to_commitment(row: sqlite3.Row) -> CommitmentRecord:
    return CommitmentRecord(
        commitment_id=str(row["commitment_id"]),
        actor_id=str(row["actor_id"]),
        predicate=str(row["predicate"]),
        polarity=row["polarity"],
        target_ids=tuple(json.loads(row["target_ids"])),
        addressee_ids=tuple(json.loads(row["addressee_ids"])),
        scope=row["scope"],
        condition_text=row["condition_text"],
        valid_until_step=int(row["valid_until_step"]) if row["valid_until_step"] is not None else None,
        invalidated_by_predicates=tuple(json.loads(row["invalidated_by_predicates"])),
        status=row["status"],
        step=int(row["step"]),
        episode_id=row["episode_id"],
        metadata=json.loads(row["metadata"]) if row["metadata"] else {},
    )


class SQLiteCommitmentRepo:
    """SQLite implementation of CommitmentRepo."""

    def __init__(self, session: SQLiteSession) -> None:
        self._session = session

    def record(
        self,
        timeline_id: str,
        commitments: Sequence[CommitmentRecord],
    ) -> list[CommitmentRecord]:
        if not commitments:
            return []
        stored: list[CommitmentRecord] = []
        with self._session.transaction():
            for rec in commitments:
                self._session.conn.execute(
                    """
                    INSERT OR REPLACE INTO commitments (
                        commitment_id, timeline_id, step, actor_id, predicate, polarity,
                        target_ids, addressee_ids, scope, condition_text, valid_until_step,
                        invalidated_by_predicates, status, episode_id, metadata
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.commitment_id,
                        timeline_id,
                        int(rec.step),
                        rec.actor_id,
                        rec.predicate,
                        rec.polarity,
                        json.dumps(list(rec.target_ids)),
                        json.dumps(list(rec.addressee_ids)),
                        rec.scope,
                        rec.condition_text,
                        int(rec.valid_until_step) if rec.valid_until_step is not None else None,
                        json.dumps(list(rec.invalidated_by_predicates)),
                        rec.status,
                        rec.episode_id,
                        json.dumps(dict(rec.metadata)),
                    ),
                )
                stored.append(rec)
        return stored

    def get(
        self,
        timeline_id: str,
        commitment_id: str,
        *,
        cutoff_step: int | None = None,
    ) -> CommitmentRecord | None:
        query = (
            LINEAGE_CTE_SQL
            + """
        SELECT c.*
        FROM commitments c
        JOIN lineage l
          ON c.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR c.step <= l.max_step)
        WHERE c.commitment_id = :commitment_id
        ORDER BY l.depth ASC, c.step DESC
        LIMIT 1;
        """
        )
        with self._session.lock:
            row = self._session.conn.execute(
                query,
                {
                    "timeline_id": timeline_id,
                    "cutoff_step": cutoff_step,
                    "commitment_id": commitment_id,
                },
            ).fetchone()
        return _row_to_commitment(row) if row is not None else None

    def list_active(
        self,
        timeline_id: str,
        cutoff_step: int | None = None,
        *,
        actor_id: str | None = None,
        include_inactive: bool = False,
        observer_filter: ObserverFilter | None = None,
    ) -> list[CommitmentRecord]:
        actor_sql = "WHERE c.actor_id = :actor_id" if actor_id is not None else ""
        params: dict[str, Any] = {
            "timeline_id": timeline_id,
            "cutoff_step": cutoff_step,
        }
        if actor_id is not None:
            params["actor_id"] = actor_id
        query = (
            LINEAGE_CTE_SQL
            + f""",
        ranked_commitments AS (
            SELECT
                c.*,
                ROW_NUMBER() OVER (
                    PARTITION BY c.commitment_id
                    ORDER BY l.depth ASC, c.step DESC
                ) AS rn
            FROM commitments c
            JOIN lineage l
              ON c.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR c.step <= l.max_step)
            {actor_sql}
        )
        SELECT *
        FROM ranked_commitments
        WHERE rn = 1
        ORDER BY step ASC, actor_id ASC, commitment_id ASC;
        """
        )
        with self._session.lock:
            rows = self._session.conn.execute(query, params).fetchall()
        results: list[CommitmentRecord] = []
        for row in rows:
            rec = _row_to_commitment(row)
            if not include_inactive and not commitment_is_active_at(rec, cutoff_step):
                continue
            if not commitment_visible_to(rec, observer_filter):
                continue
            results.append(rec)
        return results


__all__ = ["SQLiteCommitmentRepo"]
