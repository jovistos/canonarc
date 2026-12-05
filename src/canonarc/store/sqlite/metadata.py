from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ...models import extract_episode_override_summary
from .session import SQLiteSession


class SQLiteMetadataRepo:
    """SQLite implementation of MetadataRepo."""

    def __init__(self, session: SQLiteSession) -> None:
        self._session = session

    def get(self, key: str) -> str | None:
        with self._session.lock:
            row = self._session.conn.execute(
                "SELECT value FROM store_metadata WHERE key = ?",
                (key,),
            ).fetchone()
            return str(row["value"]) if row is not None else None

    def set(self, key: str, value: str) -> None:
        with self._session.transaction():
            self._session.conn.execute(
                "INSERT OR REPLACE INTO store_metadata (key, value) VALUES (?, ?)",
                (key, value),
            )

    def delete(self, key: str) -> bool:
        with self._session.transaction():
            cur = self._session.conn.execute("DELETE FROM store_metadata WHERE key = ?", (key,))
            return cur.rowcount > 0

    def delete_prefix(self, prefix: str) -> int:
        with self._session.transaction():
            cur = self._session.conn.execute(
                "DELETE FROM store_metadata WHERE key >= ? AND key < ?",
                (prefix, prefix + "\uffff"),
            )
            return int(cur.rowcount)


class SQLiteReindexRepo:
    """SQLite implementation of ReindexableRepo."""

    def __init__(self, session: SQLiteSession) -> None:
        self._session = session

    def get_embedding_metadata(self) -> tuple[str | None, int | None]:
        with self._session.lock:
            rows = self._session.conn.execute(
                "SELECT key, value FROM store_metadata WHERE key IN ('embedder_id', 'embedding_dim')"
            ).fetchall()
            meta = {row["key"]: row["value"] for row in rows}
            embedder_id = meta.get("embedder_id")
            raw_dim = meta.get("embedding_dim")
            if raw_dim is not None:
                return embedder_id, int(raw_dim)

            for table in ("episodes", "voice_exemplars"):
                row = self._session.conn.execute(
                    f"SELECT length(embedding) AS byte_len FROM {table} WHERE length(embedding) > 0 LIMIT 1"
                ).fetchone()
                if row and row["byte_len"]:
                    return embedder_id, int(row["byte_len"]) // 4
            return embedder_id, None

    def set_embedding_metadata(self, embedder_id: str, embedding_dim: int) -> None:
        with self._session.transaction():
            self._session.conn.execute(
                "INSERT OR REPLACE INTO store_metadata (key, value) VALUES ('embedder_id', ?)",
                (embedder_id,),
            )
            self._session.conn.execute(
                "INSERT OR REPLACE INTO store_metadata (key, value) VALUES ('embedding_dim', ?)",
                (str(int(embedding_dim)),),
            )

    def list_episodes_for_reembed(self) -> list[tuple[str, str, str]]:
        with self._session.lock:
            rows = self._session.conn.execute(
                "SELECT timeline_id, episode_id, summary FROM episodes"
            ).fetchall()
            return [(row["timeline_id"], row["episode_id"], row["summary"]) for row in rows]

    def list_voice_for_reembed(self) -> list[tuple[str, str, str]]:
        with self._session.lock:
            rows = self._session.conn.execute(
                "SELECT timeline_id, exemplar_id, text FROM voice_exemplars"
            ).fetchall()
            return [(row["timeline_id"], row["exemplar_id"], row["text"]) for row in rows]

    def list_epistemic_overrides_for_reembed(self) -> list[tuple[int, str]]:
        with self._session.lock:
            rows = self._session.conn.execute(
                "SELECT id, believed_payload, metadata FROM epistemic_states "
                "WHERE target_type = 'episode' AND (believed_payload IS NOT NULL OR metadata IS NOT NULL)"
            ).fetchall()
        results: list[tuple[int, str]] = []
        for row in rows:
            payload: dict[str, Any] | None = None
            meta: dict[str, Any] | None = None
            if row["believed_payload"] is not None:
                try:
                    parsed = json.loads(row["believed_payload"])
                    if isinstance(parsed, dict):
                        payload = parsed
                except (TypeError, ValueError):
                    pass
            if row["metadata"] is not None:
                try:
                    parsed_m = json.loads(row["metadata"])
                    if isinstance(parsed_m, dict):
                        meta = parsed_m
                except (TypeError, ValueError):
                    pass
            summary = extract_episode_override_summary(payload, meta)
            if summary:
                results.append((int(row["id"]), summary))
        return results

    def update_episode_embeddings(self, updates: Sequence[tuple[str, str, bytes]]) -> int:
        if not updates:
            return 0
        with self._session.transaction():
            self._session.conn.executemany(
                "UPDATE episodes SET embedding = ? WHERE timeline_id = ? AND episode_id = ?",
                [(emb, tl, eid) for tl, eid, emb in updates],
            )
            return len(updates)

    def update_voice_embeddings(self, updates: Sequence[tuple[str, str, bytes]]) -> int:
        if not updates:
            return 0
        with self._session.transaction():
            self._session.conn.executemany(
                "UPDATE voice_exemplars SET embedding = ? WHERE timeline_id = ? AND exemplar_id = ?",
                [(emb, tl, xid) for tl, xid, emb in updates],
            )
            return len(updates)

    def update_epistemic_embeddings(self, updates: Sequence[tuple[int, bytes]]) -> int:
        if not updates:
            return 0
        with self._session.transaction():
            self._session.conn.executemany(
                "UPDATE epistemic_states SET believed_embedding = ? WHERE id = ?",
                [(emb, eid) for eid, emb in updates],
            )
            return len(updates)
