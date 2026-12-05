from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ...models import StepCheckpoint
from .schema import LINEAGE_CTE_SQL
from .session import SQLiteSession


class SQLiteCheckpointRepo:
    """SQLite implementation of CheckpointRepo."""

    def __init__(self, session: SQLiteSession) -> None:
        self._session = session

    def record(
        self,
        timeline_id: str,
        step: int,
        *,
        content_hash: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> StepCheckpoint:
        meta = dict(metadata) if metadata else {}
        with self._session.transaction():
            self._session.conn.execute(
                """
                INSERT OR REPLACE INTO step_checkpoints (timeline_id, step, content_hash, metadata_json)
                VALUES (?, ?, ?, ?)
                """,
                (timeline_id, step, content_hash, json.dumps(meta)),
            )
        return StepCheckpoint(
            timeline_id=timeline_id,
            step=step,
            content_hash=content_hash,
            metadata=meta,
        )

    def get(self, timeline_id: str, step: int) -> StepCheckpoint | None:
        query = (
            LINEAGE_CTE_SQL
            + """
        SELECT c.timeline_id, c.step, c.content_hash, c.metadata_json
        FROM step_checkpoints c
        JOIN lineage l
          ON c.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR c.step <= l.max_step)
        WHERE c.step = :step
        ORDER BY l.depth ASC
        LIMIT 1;
        """
        )
        with self._session.lock:
            row = self._session.conn.execute(
                query,
                {"timeline_id": timeline_id, "cutoff_step": step, "step": step},
            ).fetchone()
        if not row:
            return None
        return StepCheckpoint(
            timeline_id=row["timeline_id"],
            step=int(row["step"]),
            content_hash=row["content_hash"],
            metadata=json.loads(row["metadata_json"]),
        )

    def get_last_step(self, timeline_id: str) -> int | None:
        query = (
            LINEAGE_CTE_SQL
            + """
        SELECT MAX(c.step) AS last_step
        FROM step_checkpoints c
        JOIN lineage l
          ON c.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR c.step <= l.max_step);
        """
        )
        with self._session.lock:
            row = self._session.conn.execute(
                query,
                {"timeline_id": timeline_id, "cutoff_step": None},
            ).fetchone()
        if not row or row["last_step"] is None:
            return None
        return int(row["last_step"])

    def list_all(
        self,
        timeline_id: str,
        *,
        cutoff_step: int | None = None,
    ) -> list[StepCheckpoint]:
        query = (
            LINEAGE_CTE_SQL
            + """,
        ranked_checkpoints AS (
            SELECT
                c.timeline_id,
                c.step,
                c.content_hash,
                c.metadata_json,
                ROW_NUMBER() OVER (
                    PARTITION BY c.step
                    ORDER BY l.depth ASC
                ) AS rn
            FROM step_checkpoints c
            JOIN lineage l
              ON c.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR c.step <= l.max_step)
        )
        SELECT timeline_id, step, content_hash, metadata_json
        FROM ranked_checkpoints
        WHERE rn = 1
        ORDER BY step ASC;
        """
        )
        with self._session.lock:
            rows = self._session.conn.execute(
                query,
                {"timeline_id": timeline_id, "cutoff_step": cutoff_step},
            ).fetchall()
        return [
            StepCheckpoint(
                timeline_id=row["timeline_id"],
                step=int(row["step"]),
                content_hash=row["content_hash"],
                metadata=json.loads(row["metadata_json"]),
            )
            for row in rows
        ]
