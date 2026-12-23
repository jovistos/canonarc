from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ...models import TimelineInfo, VoiceExemplar
from ..protocols import TimelineBranchConflictError
from ..records import TimelineDiff, TimelineDiffChange
from ._timeline_snapshots import (
    collect_snapshot_epistemics_and_voice,
    collect_snapshot_watermark_revisions,
    snapshot_has_invalidation_triggers,
    write_snapshot_checkpoints,
    write_snapshot_commitments,
    write_snapshot_episodes,
    write_snapshot_epistemics,
    write_snapshot_graph_revisions,
)
from .checkpoints import SQLiteCheckpointRepo
from .commitments import SQLiteCommitmentRepo
from .episodes import SQLiteEpisodeRepo
from .graph import SQLiteGraphRepo
from .schema import (  # noqa: F401
    LINEAGE_CTE_SQL,
    TIMELINE_OWNED_TABLES,
    _pack_episode_metadata,
)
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
        return collect_snapshot_epistemics_and_voice(
            self._session.conn, timeline_id, at_step
        )

    def _collect_snapshot_watermark_revisions(
        self,
        timeline_id: str,
        at_step: int,
        epistemic_rows: Sequence[tuple[sqlite3.Row, list[str]]],
        active_revs: Sequence[dict[str, Any]],
    ) -> dict[tuple[str, str], list[dict[str, Any]]]:
        """Collects historical graph_revisions needed to preserve stale epistemic watermarks."""
        return collect_snapshot_watermark_revisions(
            self._session.conn, timeline_id, at_step, epistemic_rows, active_revs
        )

    @staticmethod
    def _write_snapshot_graph_revisions(
        conn: sqlite3.Connection,
        active_revs: Sequence[dict[str, Any]],
        extra_revs_by_subject: Mapping[tuple[str, str], Sequence[dict[str, Any]]] | None = None,
    ) -> None:
        write_snapshot_graph_revisions(
            conn, active_revs, extra_revs_by_subject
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
            lineage_commitments = SQLiteCommitmentRepo(self._session).list_active(
                timeline_id, cutoff_step=at_step, include_inactive=True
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
            write_snapshot_episodes(export_store.conn, lineage_episodes)
            write_snapshot_epistemics(export_store.conn, epistemic_rows)
            if lineage_exemplars:
                SQLiteVoiceRepo(export_store).insert("main", lineage_exemplars)
            if lineage_commitments:
                write_snapshot_commitments(export_store.conn, lineage_commitments)
            write_snapshot_checkpoints(export_store.conn, lineage_checkpoints)
            if snapshot_has_invalidation_triggers(active_revs, lineage_commitments):
                export_store.conn.execute(
                    "INSERT OR REPLACE INTO store_metadata (key, value) VALUES ('_has_invalidation_triggers', '1')"
                )
        export_store.close()
        return path
