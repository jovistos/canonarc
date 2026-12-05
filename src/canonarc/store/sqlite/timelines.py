from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ...models import TimelineInfo, VoiceExemplar
from ..protocols import TimelineBranchConflictError
from ..records import TimelineDiff, TimelineDiffChange
from .checkpoints import SQLiteCheckpointRepo
from .episodes import SQLiteEpisodeRepo
from .graph import SQLiteGraphRepo
from .schema import LINEAGE_CTE_SQL, TIMELINE_OWNED_TABLES, _pack_episode_metadata
from .session import SQLiteSession
from .voice import SQLiteVoiceRepo


class SQLiteTimelineRepo:
    """SQLite implementation of TimelineRepo."""

    def __init__(
        self,
        session: SQLiteSession,
        graph: SQLiteGraphRepo,
        episodes: SQLiteEpisodeRepo,
        checkpoints: SQLiteCheckpointRepo,
    ) -> None:
        self._session = session
        self._graph = graph
        self._episodes = episodes
        self._checkpoints = checkpoints

    def _invalidate_bible_sync_metadata_in_tx(
        self,
        timeline_id: str,
        *,
        gt_step: int | None = None,
        exact_steps: set[int] | None = None,
    ) -> None:
        """Invalidates cached bible_sync metadata entries affected by rollback/step deletion."""
        prefix = f"bible_sync:{timeline_id}:"
        if gt_step is None and exact_steps is None:
            self._session.conn.execute(
                "DELETE FROM store_metadata WHERE key >= ? AND key < ?",
                (prefix, prefix + "\uffff"),
            )
            return
        rows = self._session.conn.execute(
            "SELECT key, value FROM store_metadata WHERE key >= ? AND key < ?",
            (prefix, prefix + "\uffff"),
        ).fetchall()
        keys_to_delete: list[str] = []
        for row in rows:
            try:
                data = json.loads(row["value"])
                synced_step = int(data.get("step", 0))
            except (ValueError, TypeError, AttributeError):
                keys_to_delete.append(row["key"])
                continue
            if (gt_step is not None and synced_step > gt_step) or (
                exact_steps is not None and synced_step in exact_steps
            ):
                keys_to_delete.append(row["key"])
        if keys_to_delete:
            self._session.conn.executemany(
                "DELETE FROM store_metadata WHERE key = ?",
                [(k,) for k in keys_to_delete],
            )

    def _compute_head_step(self, timeline_id: str, fork_step: int | None) -> int:
        unions = "\n                UNION ALL\n                ".join(
            f"SELECT MAX(step) AS s FROM {table} WHERE timeline_id = ?"
            for table in TIMELINE_OWNED_TABLES
        )
        row = self._session.conn.execute(
            f"SELECT MAX(s) AS max_step FROM ({unions})",
            tuple(timeline_id for _ in TIMELINE_OWNED_TABLES),
        ).fetchone()
        max_step = row["max_step"] if row else None
        if max_step is not None:
            return int(max_step)
        return int(fork_step) if fork_step is not None else 0

    def create(
        self,
        timeline_id: str,
        *,
        parent_id: str | None = None,
        fork_step: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TimelineInfo:
        if parent_id is not None and fork_step is None:
            raise ValueError("fork_step is required when parent_id is specified.")
        meta = dict(metadata) if metadata else {}
        with self._session.transaction():
            self._session.conn.execute(
                "INSERT INTO timelines (timeline_id, parent_id, fork_step, metadata) VALUES (?, ?, ?, ?)",
                (timeline_id, parent_id, fork_step, json.dumps(meta)),
            )
        return TimelineInfo(
            timeline_id=timeline_id,
            parent_id=parent_id,
            fork_step=fork_step,
            head_step=fork_step if fork_step is not None else 0,
            metadata=meta,
        )

    def get(self, timeline_id: str) -> TimelineInfo | None:
        with self._session.lock:
            cursor = self._session.conn.cursor()
            cursor.execute(
                "SELECT timeline_id, parent_id, fork_step, metadata FROM timelines WHERE timeline_id = ?",
                (timeline_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return TimelineInfo(
                timeline_id=row["timeline_id"],
                parent_id=row["parent_id"],
                fork_step=row["fork_step"],
                head_step=self._compute_head_step(row["timeline_id"], row["fork_step"]),
                metadata=json.loads(row["metadata"]),
            )

    def list_all(self) -> list[TimelineInfo]:
        unions = "\n                    UNION ALL\n                    ".join(
            f"SELECT timeline_id, MAX(step) AS max_step FROM {table} GROUP BY timeline_id"
            for table in TIMELINE_OWNED_TABLES
        )
        with self._session.lock:
            cursor = self._session.conn.cursor()
            cursor.execute(
                f"""
                WITH all_steps AS (
                    {unions}
                ),
                head_steps AS (
                    SELECT timeline_id, MAX(max_step) AS head_step
                    FROM all_steps
                    GROUP BY timeline_id
                )
                SELECT t.timeline_id, t.parent_id, t.fork_step, t.metadata,
                       COALESCE(h.head_step, t.fork_step, 0) AS head_step
                FROM timelines t
                LEFT JOIN head_steps h ON h.timeline_id = t.timeline_id
                """
            )
            return [
                TimelineInfo(
                    timeline_id=row["timeline_id"],
                    parent_id=row["parent_id"],
                    fork_step=row["fork_step"],
                    head_step=int(row["head_step"]),
                    metadata=json.loads(row["metadata"]),
                )
                for row in cursor.fetchall()
            ]

    def _rollback_conflict_for(
        self,
        timeline_id: str,
        target_step: int,
    ) -> sqlite3.Row | None:
        return self._session.conn.execute(
            "SELECT timeline_id, fork_step FROM timelines WHERE parent_id = ? AND fork_step > ?",
            (timeline_id, target_step),
        ).fetchone()

    def check_rollback_conflicts(self, timeline_id: str, target_step: int) -> None:
        """Raises if a child branch forked after ``target_step`` would be invalidated."""
        with self._session.lock:
            conflict = self._rollback_conflict_for(timeline_id, target_step)
        if conflict:
            raise TimelineBranchConflictError(
                f"Cannot roll back '{timeline_id}' to step {target_step}: child branch "
                f"'{conflict['timeline_id']}' forked at step {conflict['fork_step']}. "
                "Pass force=True to override."
            )

    def rollback_to(self, timeline_id: str, step: int, *, force: bool = False) -> int:
        """Atomic rollback: deletes all revisions, exemplars, and episodes at > step for this timeline."""
        with self._session.transaction():
            if not force:
                self.check_rollback_conflicts(timeline_id, step)
            deleted = 0
            for table in TIMELINE_OWNED_TABLES:
                cur = self._session.conn.execute(
                    f"DELETE FROM {table} WHERE timeline_id = ? AND step > ?",
                    (timeline_id, step),
                )
                deleted += cur.rowcount
            self._invalidate_bible_sync_metadata_in_tx(timeline_id, gt_step=step)
            return deleted

    def delete_steps(
        self,
        timeline_id: str,
        steps: Sequence[int],
        *,
        force: bool = False,
    ) -> int:
        """Atomically deletes all records owned by `timeline_id` at the specified exact `steps`."""
        unique_steps = sorted({int(s) for s in steps})
        if not unique_steps:
            return 0
        placeholders = ", ".join("?" for _ in unique_steps)
        with self._session.transaction():
            if not force:
                min_step = unique_steps[0]
                conflict = self._session.conn.execute(
                    "SELECT timeline_id, fork_step FROM timelines WHERE parent_id = ? AND fork_step >= ?",
                    (timeline_id, min_step),
                ).fetchone()
                if conflict:
                    raise TimelineBranchConflictError(
                        f"Cannot delete step(s) {unique_steps} on '{timeline_id}': child branch "
                        f"'{conflict['timeline_id']}' forked at step {conflict['fork_step']}. "
                        "Pass force=True to override."
                    )
            params: tuple[Any, ...] = (timeline_id, *unique_steps)
            deleted = 0
            for table in TIMELINE_OWNED_TABLES:
                cur = self._session.conn.execute(
                    f"DELETE FROM {table} WHERE timeline_id = ? AND step IN ({placeholders})",
                    params,
                )
                deleted += cur.rowcount
            self._invalidate_bible_sync_metadata_in_tx(timeline_id, exact_steps=set(unique_steps))
            return deleted

    def delete(self, timeline_id: str, *, cascade: bool = False) -> int:
        """Deletes a timeline branch and all of its owned records."""
        if timeline_id == "main":
            raise ValueError("Cannot delete the primary 'main' timeline.")
        with self._session.transaction():
            exists = self._session.conn.execute(
                "SELECT 1 FROM timelines WHERE timeline_id = ?",
                (timeline_id,),
            ).fetchone()
            if not exists:
                raise ValueError(f"Timeline '{timeline_id}' does not exist.")

            direct_children = [
                row["timeline_id"]
                for row in self._session.conn.execute(
                    "SELECT timeline_id FROM timelines WHERE parent_id = ?",
                    (timeline_id,),
                ).fetchall()
            ]
            if direct_children and not cascade:
                raise TimelineBranchConflictError(
                    f"Cannot delete timeline '{timeline_id}': child branches exist "
                    f"({', '.join(direct_children)}). Pass cascade=True to delete descendants."
                )

            to_delete: list[str] = [timeline_id]
            queue: list[str] = list(direct_children)
            while queue:
                cid = queue.pop(0)
                to_delete.append(cid)
                sub_children = [
                    row["timeline_id"]
                    for row in self._session.conn.execute(
                        "SELECT timeline_id FROM timelines WHERE parent_id = ?",
                        (cid,),
                    ).fetchall()
                ]
                queue.extend(sub_children)

            deleted_rows = 0
            for tid in reversed(to_delete):
                self._invalidate_bible_sync_metadata_in_tx(tid)
                for table in (*TIMELINE_OWNED_TABLES, "timelines"):
                    cur = self._session.conn.execute(
                        f"DELETE FROM {table} WHERE timeline_id = ?",
                        (tid,),
                    )
                    deleted_rows += cur.rowcount
            return deleted_rows

    def diff(
        self,
        timeline_a: str,
        timeline_b: str,
        *,
        at_step: int,
    ) -> TimelineDiff:
        """Compares active world states between two timelines at at_step."""
        revs_a = {r["subject_key"]: r for r in self._graph.get_active_revisions(timeline_a, at_step)}
        revs_b = {r["subject_key"]: r for r in self._graph.get_active_revisions(timeline_b, at_step)}

        all_keys = set(revs_a.keys()) | set(revs_b.keys())
        only_in_a: list[str] = []
        only_in_b: list[str] = []
        changed: list[TimelineDiffChange] = []
        identical: list[str] = []

        for k in sorted(all_keys):
            in_a = revs_a.get(k)
            in_b = revs_b.get(k)
            if in_a and not in_b:
                only_in_a.append(k)
            elif in_b and not in_a:
                only_in_b.append(k)
            elif in_a and in_b:
                if in_a["payload"] == in_b["payload"]:
                    identical.append(k)
                else:
                    changed.append(
                        TimelineDiffChange(
                            subject_key=k,
                            timeline_a=in_a["payload"],
                            timeline_b=in_b["payload"],
                        )
                    )
        return TimelineDiff(
            only_in_a=only_in_a,
            only_in_b=only_in_b,
            changed=changed,
            identical=identical,
        )

    def _collect_snapshot_epistemics_and_voice(
        self,
        timeline_id: str,
        at_step: int,
    ) -> tuple[list[tuple[sqlite3.Row, list[str]]], list[tuple[VoiceExemplar, bytes]]]:
        epistemic_query = (
            LINEAGE_CTE_SQL
            + """
        SELECT
            es.id,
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
            l.depth
        FROM epistemic_states es
        JOIN lineage l
          ON es.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR es.step <= l.max_step)
        ORDER BY es.step ASC, l.depth DESC, es.id ASC;
        """
        )
        epistemic_rows = self._session.conn.execute(
            epistemic_query, {"timeline_id": timeline_id, "cutoff_step": at_step}
        ).fetchall()

        group_ids = [int(r["id"]) for r in epistemic_rows if r["scope"] == "group"]
        group_members_map: dict[int, list[str]] = {}
        if group_ids:
            placeholders = ",".join("?" for _ in group_ids)
            gm_rows = self._session.conn.execute(
                f"SELECT epistemic_id, entity_id FROM epistemic_group_members WHERE epistemic_id IN ({placeholders})",
                group_ids,
            ).fetchall()
            for gmr in gm_rows:
                group_members_map.setdefault(int(gmr["epistemic_id"]), []).append(
                    str(gmr["entity_id"])
                )

        epistemic_entries = [
            (row, group_members_map.get(int(row["id"]), [])) for row in epistemic_rows
        ]

        voice_query = (
            LINEAGE_CTE_SQL
            + """
        SELECT v.exemplar_id, v.step, v.speaker_id, v.addressee_id,
               v.text, v.source_text, v.metadata, v.quality_score, v.distinctiveness_score, v.embedding
        FROM voice_exemplars v
        JOIN lineage l
          ON v.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR v.step <= l.max_step)
        ORDER BY l.depth ASC, v.step ASC;
        """
        )
        voice_rows = self._session.conn.execute(
            voice_query, {"timeline_id": timeline_id, "cutoff_step": at_step}
        ).fetchall()

        lineage_exemplars: list[tuple[VoiceExemplar, bytes]] = []
        seen_exemplar_ids: set[str] = set()
        for row in voice_rows:
            ex_id = row["exemplar_id"]
            if ex_id in seen_exemplar_ids:
                continue
            seen_exemplar_ids.add(ex_id)
            lineage_exemplars.append(
                (
                    VoiceExemplar(
                        exemplar_id=ex_id,
                        timeline_id="main",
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
            )
        return epistemic_entries, lineage_exemplars

    def _collect_snapshot_watermark_revisions(
        self,
        timeline_id: str,
        at_step: int,
        epistemic_rows: Sequence[tuple[sqlite3.Row, list[str]]],
        active_revs: Sequence[dict[str, Any]],
    ) -> dict[tuple[str, str], list[dict[str, Any]]]:
        """Collects historical graph_revisions needed to preserve stale epistemic watermarks."""
        exported_steps: set[tuple[str, str, int]] = set()
        active_subjects: set[tuple[str, str]] = set()
        for r in active_revs:
            key = (str(r["record_type"]), str(r["subject_key"]))
            active_subjects.add(key)
            exported_steps.add((key[0], key[1], int(r["valid_from_step"])))
            if r.get("prior_payload") is not None and r.get("prior_step") is not None:
                exported_steps.add((key[0], key[1], int(r["prior_step"])))

        wm_targets: set[tuple[str, str, int]] = set()
        for row, _ in epistemic_rows:
            ttype = str(row["target_type"])
            if ttype not in ("entity", "edge", "alias"):
                continue
            tkey = str(row["target_key"])
            if row["as_of_step"] is not None:
                wm_step = min(int(row["as_of_step"]), at_step)
            elif row["believed_payload"] is None:
                wm_step = min(int(row["step"]), at_step)
            else:
                continue
            wm_targets.add((ttype, tkey, wm_step))

        if not wm_targets:
            return {}

        rev_query = (
            LINEAGE_CTE_SQL
            + """
        SELECT r.step, r.record_type, r.subject_key, r.relation_type,
               r.source_id, r.target_id, r.is_tombstone, r.payload
        FROM graph_revisions r
        JOIN lineage l
          ON r.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR r.step <= l.max_step)
        WHERE r.record_type = :record_type
          AND r.subject_key = :subject_key
          AND r.step <= :wm_step
        ORDER BY l.depth ASC, r.step DESC, r.revision_id DESC
        LIMIT 1;
        """
        )

        extra_by_subject: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}

        def _row_to_rev(rev_row: sqlite3.Row) -> dict[str, Any]:
            payload_obj = json.loads(rev_row["payload"]) if rev_row["payload"] is not None else {}
            if isinstance(payload_obj, dict):
                payload_obj.pop("_revision_count_offset", None)
                payload_obj.pop("_first_seen_step", None)
            return {
                "step": int(rev_row["step"]),
                "record_type": str(rev_row["record_type"]),
                "subject_key": str(rev_row["subject_key"]),
                "relation_type": rev_row["relation_type"],
                "source_id": rev_row["source_id"],
                "target_id": rev_row["target_id"],
                "is_tombstone": int(rev_row["is_tombstone"]),
                "payload": payload_obj,
            }

        for rtype, skey, wm_step in sorted(wm_targets):
            rev_row = self._session.conn.execute(
                rev_query,
                {
                    "timeline_id": timeline_id,
                    "cutoff_step": at_step,
                    "record_type": rtype,
                    "subject_key": skey,
                    "wm_step": wm_step,
                },
            ).fetchone()
            if not rev_row:
                continue
            rev_step = int(rev_row["step"])
            if (rtype, skey, rev_step) in exported_steps:
                continue
            subj_bucket = extra_by_subject.setdefault((rtype, skey), {})
            if rev_step not in subj_bucket:
                subj_bucket[rev_step] = _row_to_rev(rev_row)

            # If this subject was tombstoned by at_step (not in active_revs), also export
            # its latest revision (tombstone) so ground truth at at_step stays tombstoned.
            if (rtype, skey) not in active_subjects and not rev_row["is_tombstone"]:
                latest_row = self._session.conn.execute(
                    rev_query,
                    {
                        "timeline_id": timeline_id,
                        "cutoff_step": at_step,
                        "record_type": rtype,
                        "subject_key": skey,
                        "wm_step": at_step,
                    },
                ).fetchone()
                if latest_row:
                    latest_step = int(latest_row["step"])
                    if latest_step not in subj_bucket:
                        subj_bucket[latest_step] = _row_to_rev(latest_row)

        return {
            subj: [bucket[s] for s in sorted(bucket)]
            for subj, bucket in extra_by_subject.items()
        }

    @staticmethod
    def _write_snapshot_graph_revisions(
        conn: sqlite3.Connection,
        active_revs: Sequence[dict[str, Any]],
        extra_revs_by_subject: Mapping[tuple[str, str], Sequence[dict[str, Any]]] | None = None,
    ) -> None:
        insert_sql = """
            INSERT INTO graph_revisions (timeline_id, step, record_type, subject_key, relation_type, source_id, target_id, is_tombstone, payload)
            VALUES ('main', ?, ?, ?, ?, ?, ?, ?, ?)
        """
        extra_map = extra_revs_by_subject or {}
        active_subjects: set[tuple[str, str]] = set()
        for r in active_revs:
            subj_key = (str(r["record_type"]), str(r["subject_key"]))
            active_subjects.add(subj_key)
            extras = list(extra_map.get(subj_key, ()))
            has_prior = r.get("prior_payload") is not None and r.get("prior_step") is not None
            exported_rows = len(extras) + (2 if has_prior else 1)
            rev_offset = max(0, int(r.get("revision_count", 1)) - exported_rows)
            payload_to_export = dict(r["payload"])
            if rev_offset > 0:
                payload_to_export["_revision_count_offset"] = rev_offset
            orig_first_seen = r.get("first_seen_step")
            candidate_steps = [int(r["valid_from_step"])]
            if has_prior:
                candidate_steps.append(int(r["prior_step"]))
            candidate_steps.extend(int(ex["step"]) for ex in extras)
            min_exported_step = min(candidate_steps)
            if orig_first_seen is not None and int(orig_first_seen) < int(min_exported_step):
                payload_to_export["_first_seen_step"] = int(orig_first_seen)

            rows_to_write: list[tuple[int, int, tuple[Any, ...]]] = []
            for ex in extras:
                rows_to_write.append(
                    (
                        int(ex["step"]),
                        0,
                        (
                            int(ex["step"]),
                            ex["record_type"],
                            ex["subject_key"],
                            ex.get("relation_type"),
                            ex["source_id"],
                            ex["target_id"],
                            int(ex["is_tombstone"]),
                            json.dumps(ex["payload"]),
                        ),
                    )
                )
            if has_prior:
                rows_to_write.append(
                    (
                        int(r["prior_step"]),
                        1,
                        (
                            r["prior_step"],
                            r["record_type"],
                            r["subject_key"],
                            r.get("relation_type"),
                            r["source_id"],
                            r["target_id"],
                            0,
                            json.dumps(r["prior_payload"]),
                        ),
                    )
                )
            rows_to_write.append(
                (
                    int(r["valid_from_step"]),
                    2,
                    (
                        r["valid_from_step"],
                        r["record_type"],
                        r["subject_key"],
                        r.get("relation_type"),
                        r["source_id"],
                        r["target_id"],
                        0,
                        json.dumps(payload_to_export),
                    ),
                )
            )
            rows_to_write.sort(key=lambda item: (item[0], item[1]))
            for _, _, params in rows_to_write:
                conn.execute(insert_sql, params)

        # Write watermarked revisions (and their tombstones) for subjects not active at at_step
        for subj_key, orphan_extras in extra_map.items():
            if subj_key in active_subjects:
                continue
            for ex in sorted(orphan_extras, key=lambda item: int(item["step"])):
                conn.execute(
                    insert_sql,
                    (
                        int(ex["step"]),
                        ex["record_type"],
                        ex["subject_key"],
                        ex.get("relation_type"),
                        ex["source_id"],
                        ex["target_id"],
                        int(ex["is_tombstone"]),
                        json.dumps(ex["payload"]),
                    ),
                )

    def export_snapshot(
        self,
        timeline_id: str,
        target_path: str | Path,
        *,
        at_step: int,
    ) -> Path:
        """Exports a flattened, standalone SQLite save-slot representing active state and episodes at at_step."""
        path = Path(target_path)
        if path.exists():
            path.unlink()

        export_store = SQLiteSession(path)
        with self._session.lock:
            active_revs = self._graph.get_active_revisions(timeline_id, at_step)
            lineage_episodes = self._episodes.get_lineage_candidates(timeline_id, at_step)
            lineage_checkpoints = self._checkpoints.list_all(
                timeline_id, cutoff_step=at_step
            )
            epistemic_rows, lineage_exemplars = self._collect_snapshot_epistemics_and_voice(
                timeline_id, at_step
            )
            extra_watermark_revs = self._collect_snapshot_watermark_revisions(
                timeline_id, at_step, epistemic_rows, active_revs
            )

        with export_store.conn:
            self._write_snapshot_graph_revisions(
                export_store.conn, active_revs, extra_revs_by_subject=extra_watermark_revs
            )
            for ep, emb_bytes in lineage_episodes:
                export_store.conn.execute(
                    """
                    INSERT OR REPLACE INTO episodes
                    (episode_id, timeline_id, step, seq, predicate, summary, location_id, salience, participants, witnesses, metadata, embedding)
                    VALUES (?, 'main', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ep.episode_id,
                        ep.step,
                        ep.seq,
                        ep.predicate,
                        ep.summary,
                        ep.location_id,
                        ep.salience,
                        json.dumps(ep.participants),
                        json.dumps(ep.witnesses),
                        json.dumps(_pack_episode_metadata(ep)),
                        emb_bytes,
                    ),
                )
            for row, members in epistemic_rows:
                cur = export_store.conn.execute(
                    """
                    INSERT INTO epistemic_states (
                        timeline_id, step, scope, observer_chain, belief_order,
                        target_type, target_key, status, source, representation,
                        as_of_step, believed_payload, is_deceptive, believed_embedding, metadata
                    )
                    VALUES ('main', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["step"],
                        row["scope"],
                        row["observer_chain"],
                        row["belief_order"],
                        row["target_type"],
                        row["target_key"],
                        row["status"],
                        row["source"],
                        row["representation"],
                        row["as_of_step"],
                        row["believed_payload"],
                        row["is_deceptive"],
                        row["believed_embedding"],
                        row["metadata"],
                    ),
                )
                new_id = int(cur.lastrowid or 0)
                if members:
                    export_store.conn.executemany(
                        "INSERT OR IGNORE INTO epistemic_group_members (epistemic_id, entity_id) VALUES (?, ?)",
                        [(new_id, m) for m in members],
                    )
            if lineage_exemplars:
                SQLiteVoiceRepo(export_store).insert("main", lineage_exemplars)
            for cp in lineage_checkpoints:
                export_store.conn.execute(
                    """
                    INSERT OR REPLACE INTO step_checkpoints (timeline_id, step, content_hash, metadata_json)
                    VALUES ('main', ?, ?, ?)
                    """,
                    (cp.step, cp.content_hash, json.dumps(cp.metadata)),
                )
        export_store.close()
        return path
