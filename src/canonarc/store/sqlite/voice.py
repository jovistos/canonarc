from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Sequence

from ...models import VoiceExemplar
from .schema import LINEAGE_CTE_SQL
from .session import SQLiteSession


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
                self._session.conn.execute(
                    """
                    INSERT OR REPLACE INTO voice_exemplars
                    (exemplar_id, timeline_id, step, speaker_id, addressee_id, text, source_text, metadata, quality_score, distinctiveness_score, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ex_id,
                        timeline_id,
                        ex.step,
                        ex.speaker_id,
                        ex.addressee_id,
                        ex.text,
                        ex.source_text,
                        json.dumps(ex.metadata),
                        ex.quality_score,
                        ex.distinctiveness_score,
                        emb_bytes,
                    ),
                )

    def get_lineage(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        speaker_id: str,
    ) -> list[tuple[VoiceExemplar, bytes]]:
        query = (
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
            WHERE v.speaker_id = :speaker_id
        )
        SELECT exemplar_id, timeline_id, step, speaker_id, addressee_id,
               text, source_text, metadata, quality_score, distinctiveness_score, embedding
        FROM ranked
        WHERE rn = 1
        ORDER BY step DESC;
        """
        )
        with self._session.lock:
            rows = self._session.conn.execute(
                query,
                {"timeline_id": timeline_id, "cutoff_step": cutoff_step, "speaker_id": speaker_id},
            ).fetchall()
        return [
            (
                VoiceExemplar(
                    exemplar_id=row["exemplar_id"],
                    timeline_id=row["timeline_id"],
                    step=row["step"],
                    speaker_id=row["speaker_id"],
                    addressee_id=row["addressee_id"],
                    text=row["text"],
                    source_text=row["source_text"],
                    metadata=json.loads(row["metadata"]),
                    quality_score=row["quality_score"],
                    distinctiveness_score=row["distinctiveness_score"],
                ),
                bytes(row["embedding"]),
            )
            for row in rows
        ]

    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int:
        query = (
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
            WHERE v.speaker_id = :dup_id OR v.addressee_id = :dup_id
        )
        SELECT exemplar_id, timeline_id, step, speaker_id, addressee_id,
               text, source_text, metadata, quality_score, distinctiveness_score, embedding
        FROM ranked
        WHERE rn = 1
        ORDER BY step DESC;
        """
        )
        with self._session.lock:
            targets: list[sqlite3.Row] = self._session.conn.execute(
                query,
                {"timeline_id": timeline_id, "cutoff_step": step, "dup_id": duplicate_id},
            ).fetchall()

        if dry_run or not targets:
            return len(targets)

        with self._session.transaction():
            for row in targets:
                new_speaker = canonical_id if row["speaker_id"] == duplicate_id else row["speaker_id"]
                new_addressee = (
                    canonical_id if row["addressee_id"] == duplicate_id else row["addressee_id"]
                )
                if new_addressee == new_speaker:
                    new_addressee = None
                if row["timeline_id"] == timeline_id:
                    self._session.conn.execute(
                        """
                        UPDATE voice_exemplars
                        SET speaker_id = ?, addressee_id = ?
                        WHERE timeline_id = ? AND exemplar_id = ?
                        """,
                        (new_speaker, new_addressee, timeline_id, row["exemplar_id"]),
                    )
                else:
                    self._session.conn.execute(
                        """
                        INSERT OR REPLACE INTO voice_exemplars
                        (exemplar_id, timeline_id, step, speaker_id, addressee_id, text, source_text, metadata, quality_score, distinctiveness_score, embedding)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["exemplar_id"],
                            timeline_id,
                            row["step"],
                            new_speaker,
                            new_addressee,
                            row["text"],
                            row["source_text"],
                            row["metadata"],
                            row["quality_score"],
                            row["distinctiveness_score"],
                            row["embedding"],
                        ),
                    )
        return len(targets)
