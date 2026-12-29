from __future__ import annotations

import sqlite3
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Self

from ._export import backup_sqlite_connection
from .checkpoints import SQLiteCheckpointRepo
from .commitments import SQLiteCommitmentRepo
from .episodes import SQLiteEpisodeRepo
from .epistemics import SQLiteEpistemicRepo
from .graph import SQLiteGraphRepo
from .metadata import SQLiteMetadataRepo, SQLiteReindexRepo
from .schema import LINEAGE_CTE_SQL
from .session import SQLiteSession
from .timelines import SQLiteTimelineRepo
from .voice import SQLiteVoiceRepo


class SQLiteStore:
    """SQLite StorageBackend composed from domain repositories sharing a single SQLiteSession."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._session = SQLiteSession(db_path)
        self.db_path: str = self._session.db_path
        self.metadata = SQLiteMetadataRepo(self._session)
        self.reindex = SQLiteReindexRepo(self._session)
        self.checkpoints = SQLiteCheckpointRepo(self._session)
        self.graph = SQLiteGraphRepo(self._session)
        self.epistemics = SQLiteEpistemicRepo(self._session)
        self.episodes = SQLiteEpisodeRepo(self._session)
        self.voice = SQLiteVoiceRepo(self._session)
        self.commitments = SQLiteCommitmentRepo(self._session)
        self.timelines = SQLiteTimelineRepo(
            self._session,
            self.graph,
            self.episodes,
            self.checkpoints,
        )

    def list_mutation_steps(
        self,
        timeline_id: str,
        *,
        start_step: int,
        end_step: int,
    ) -> list[int]:
        """Returns distinct active mutation steps in [start_step, end_step] along the lineage."""
        query = (
            LINEAGE_CTE_SQL
            + """
        SELECT DISTINCT step FROM (
            SELECT r.step AS step
            FROM graph_revisions r
            JOIN lineage l
              ON r.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR r.step <= l.max_step)
            UNION
            SELECT e.step AS step
            FROM episodes e
            JOIN lineage l
              ON e.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR e.step <= l.max_step)
            UNION
            SELECT es.step AS step
            FROM epistemic_states es
            JOIN lineage l
              ON es.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR es.step <= l.max_step)
            UNION
            SELECT c.step AS step
            FROM commitments c
            JOIN lineage l
              ON c.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR c.step <= l.max_step)
        )
        WHERE step >= :start_step AND step <= :end_step
        ORDER BY step ASC;
        """
        )
        params: dict[str, Any] = {
            "timeline_id": timeline_id,
            "cutoff_step": None,
            "start_step": int(start_step),
            "end_step": int(end_step),
        }
        with self._session.lock:
            rows = self._session.conn.execute(query, params).fetchall()
        return [int(row["step"]) for row in rows]

    @property
    def conn(self) -> sqlite3.Connection:
        """Underlying SQLite connection (for diagnostics and low-level inspection)."""
        return self._session.conn

    def revision_stamp(self, timeline_id: str) -> int:
        """Returns a monotonic mutation stamp covering writes and rollbacks."""
        with self._session.lock:
            return int(self._session.conn.total_changes) + int(self._session.version)

    def export_sqlite(self, target_path: str | Path) -> Path:
        """Backs up the entire SQLite database to ``target_path``."""
        with self._session.lock:
            return backup_sqlite_connection(self._session.conn, target_path)

    def transaction(self) -> AbstractContextManager[None]:
        return self._session.transaction()

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


__all__ = [
    "SQLiteCheckpointRepo",
    "SQLiteCommitmentRepo",
    "SQLiteEpisodeRepo",
    "SQLiteEpistemicRepo",
    "SQLiteGraphRepo",
    "SQLiteMetadataRepo",
    "SQLiteReindexRepo",
    "SQLiteSession",
    "SQLiteStore",
    "SQLiteTimelineRepo",
    "SQLiteVoiceRepo",
]
