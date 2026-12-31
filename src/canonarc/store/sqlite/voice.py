from __future__ import annotations

import uuid
from collections.abc import Sequence

from ...models import VoiceExemplar
from .._kernel import plan_voice_entity_migration
from .codec import insert_voice_exemplar_row, row_to_voice_exemplar
from .schema import LINEAGE_CTE_SQL
from .session import SQLiteSession

_RANKED_VOICE_SQL = (
    LINEAGE_CTE_SQL
    + """
        , ranked AS (
            SELECT v.exemplar_id, v.timeline_id, v.step, v.speaker_id, v.addressee_id,
                   v.text, v.source_text, v.metadata, v.quality_score, v.distinctiveness_score, v.embedding,
                   ROW_NUMBER() OVER (
                       PARTITION BY v.exemplar_id
                       ORDER BY l.depth ASC, v.step DESC
                   ) AS rn
            FROM voice_exemplars v
            JOIN lineage l
              ON v.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR v.step <= l.max_step)
            {where_sql}
        )
        SELECT exemplar_id, timeline_id, step, speaker_id, addressee_id,
               text, source_text, metadata, quality_score, distinctiveness_score, embedding
        FROM ranked
        WHERE rn = 1
        ORDER BY step DESC;
    """
)


class SQLiteVoiceRepo:
    """SQLite implementation of VoiceRepo."""

    def __init__(self, session: SQLiteSession) -> None:
        self._session = session

    def insert(
        self,
        timeline_id: str,
        exemplars: Sequence[tuple[VoiceExemplar, bytes]],
    ) -> None:
        with self._session.transaction():
            for ex, emb_bytes in exemplars:
                ex_id = ex.exemplar_id or f"vox_{uuid.uuid4().hex[:12]}"
                insert_voice_exemplar_row(
                    self._session.conn,
                    timeline_id=timeline_id,
                    exemplar=ex,
                    embedding=emb_bytes,
                    exemplar_id=ex_id,
                )

    def get_lineage(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        speaker_id: str,
    ) -> list[tuple[VoiceExemplar, bytes]]:
        query = _RANKED_VOICE_SQL.format(where_sql="WHERE v.speaker_id = :speaker_id")
        with self._session.lock:
            rows = self._session.conn.execute(
                query,
                {"timeline_id": timeline_id, "cutoff_step": cutoff_step, "speaker_id": speaker_id},
            ).fetchall()
        return [row_to_voice_exemplar(row) for row in rows]

    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int:
        query = _RANKED_VOICE_SQL.format(
            where_sql="WHERE v.speaker_id = :dup_id OR v.addressee_id = :dup_id"
        )
        with self._session.lock:
            rows = self._session.conn.execute(
                query,
                {"timeline_id": timeline_id, "cutoff_step": step, "dup_id": duplicate_id},
            ).fetchall()
        updates = plan_voice_entity_migration(
            [row_to_voice_exemplar(row) for row in rows],
            duplicate_id,
            canonical_id,
            target_timeline_id=timeline_id,
        )
        if dry_run or not updates:
            return len(updates)
        with self._session.transaction():
            for updated_ex, emb_bytes in updates:
                insert_voice_exemplar_row(
                    self._session.conn,
                    timeline_id=timeline_id,
                    exemplar=updated_ex,
                    embedding=emb_bytes,
                )
        return len(updates)
