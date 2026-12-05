from __future__ import annotations

import sqlite3
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Self

from .checkpoints import SQLiteCheckpointRepo
from .episodes import SQLiteEpisodeRepo
from .epistemics import SQLiteEpistemicRepo
from .graph import SQLiteGraphRepo
from .metadata import SQLiteMetadataRepo, SQLiteReindexRepo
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
        self.timelines = SQLiteTimelineRepo(
            self._session,
            self.graph,
            self.episodes,
            self.checkpoints,
        )

    @property
    def conn(self) -> sqlite3.Connection:
        """Underlying SQLite connection (for diagnostics and low-level inspection)."""
        return self._session.conn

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
