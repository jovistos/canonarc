from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path

from .schema import SCHEMA_SQL, SCHEMA_VERSION, run_schema_migrations


class SQLiteSession:
    """Owns the SQLite connection, RLock, reentrant transactions, and schema bootstrap."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._version = 0
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def version(self) -> int:
        return self._version

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        """Reentrant atomic SQLite transaction guarded by an RLock."""
        with self._lock:
            is_outermost = self._tx_depth == 0
            changes_before = self.conn.total_changes if is_outermost else 0
            if is_outermost and not self.conn.in_transaction:
                self.conn.execute("BEGIN")
            self._tx_depth += 1
            try:
                yield
            except BaseException:
                self._tx_depth -= 1
                if is_outermost:
                    if self.conn.total_changes != changes_before:
                        self._version += 1
                    if self.conn.in_transaction:
                        self.conn.rollback()
                raise
            else:
                self._tx_depth -= 1
                if is_outermost and self.conn.in_transaction:
                    if self.conn.total_changes != changes_before:
                        self._version += 1
                    self.conn.commit()

    def _init_db(self) -> None:
        self.conn.execute("PRAGMA foreign_keys = ON;")
        if self.db_path != ":memory:" and not self.db_path.startswith("file::memory:"):
            self.conn.execute("PRAGMA journal_mode = WAL;")
            self.conn.execute("PRAGMA busy_timeout = 5000;")
        has_meta = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'store_metadata'"
        ).fetchone()
        stored_version: int | None = None
        if has_meta is not None:
            ver_row = self.conn.execute(
                "SELECT value FROM store_metadata WHERE key = 'schema_version'"
            ).fetchone()
            if ver_row is not None:
                try:
                    stored_version = int(ver_row["value"])
                except (TypeError, ValueError):
                    stored_version = None
            if stored_version is not None and stored_version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {stored_version} is newer than supported "
                    f"schema version {SCHEMA_VERSION}."
                )
        with self.conn:
            self.conn.executescript(SCHEMA_SQL)
            if stored_version != SCHEMA_VERSION:
                run_schema_migrations(self.conn)
                self.conn.execute(
                    "INSERT OR REPLACE INTO store_metadata (key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
                if not self.conn.execute("SELECT 1 FROM episodes_fts LIMIT 1").fetchone():
                    self.conn.execute(
                        "INSERT INTO episodes_fts(rowid, timeline_id, episode_id, summary) "
                        "SELECT rowid, timeline_id, episode_id, summary FROM episodes"
                    )
            cursor = self.conn.cursor()
            cursor.execute("SELECT 1 FROM timelines WHERE timeline_id = 'main'")
            if not cursor.fetchone():
                cursor.execute(
                    "INSERT INTO timelines (timeline_id, parent_id, fork_step, metadata) VALUES (?, NULL, NULL, ?)",
                    ("main", json.dumps({"description": "Primary timeline"})),
                )

    def close(self) -> None:
        with self._lock:
            self.conn.close()
