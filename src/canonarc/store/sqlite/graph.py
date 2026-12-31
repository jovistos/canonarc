from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ...keys import alias_subject_key, edge_subject_key
from ...models import (
    AliasInput,
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    GraphPatch,
)
from .._kernel import (
    active_state_from_revisions,
    alias_from_revision_dict,
    edge_from_revision_dict,
    entity_from_revision_dict,
    materialize_alias_patch,
    materialize_edge_patch,
    materialize_entity_patch,
)
from ..records import HistoryEntry
from .codec import insert_graph_revision_row
from .schema import (
    LINEAGE_ACTIVE_REVISIONS_CTE,
    LINEAGE_CTE_SQL,
)
from .session import SQLiteSession


class SQLiteGraphRepo:
    """SQLite implementation of GraphRepo."""

    def __init__(self, session: SQLiteSession) -> None:
        self._session = session

    # --- Lineage Queries ---

    def get_active_revisions(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        record_type: str | None = None,
        *,
        subject_key: str | None = None,
        source_id: str | None = None,
        target_id: str | None = None,
        relation_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Returns the winning (latest) non-tombstone revision for every subject_key along the lineage."""
        filters: list[str] = []
        params: dict[str, Any] = {"timeline_id": timeline_id, "cutoff_step": cutoff_step}
        if record_type:
            filters.append("r.record_type = :record_type")
            params["record_type"] = record_type
        if subject_key is not None:
            filters.append("r.subject_key = :subject_key")
            params["subject_key"] = subject_key
        if source_id is not None:
            filters.append("r.source_id = :source_id")
            params["source_id"] = source_id
        if target_id is not None:
            filters.append("r.target_id = :target_id")
            params["target_id"] = target_id
        if relation_type is not None:
            if relation_type == "stance":
                filters.append("(r.relation_type = :relation_type OR r.relation_type IS NULL)")
            else:
                filters.append("r.relation_type = :relation_type")
            params["relation_type"] = relation_type

        extra_sql = f"WHERE {' AND '.join(filters)}" if filters else ""
        query = LINEAGE_ACTIVE_REVISIONS_CTE.replace("/*EXTRA_FILTERS*/", extra_sql)

        with self._session.lock:
            cursor = self._session.conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
        results = []
        for row in rows:
            payload_dict = json.loads(row["payload"])
            if isinstance(payload_dict, dict):
                payload_dict.pop("_revision_count_offset", None)
                payload_dict.pop("_first_seen_step", None)
            rev_offset = int(row["total_rev_offset"] or 0)
            raw_min_first = row["min_stored_first_seen"]
            stored_first_seen: int | None = (
                int(raw_min_first) if raw_min_first is not None else None
            )
            prior_payload = None
            prior_step = None
            if row["prior_payload"] is not None and not row["prior_is_tombstone"]:
                prior_payload = json.loads(row["prior_payload"])
                if isinstance(prior_payload, dict):
                    prior_payload.pop("_revision_count_offset", None)
                    prior_payload.pop("_first_seen_step", None)
                prior_step = row["prior_step"]
            computed_first_seen = row["first_seen_step"]
            if stored_first_seen is not None and computed_first_seen is not None:
                eff_first_seen: int | None = min(int(computed_first_seen), stored_first_seen)
            elif stored_first_seen is not None:
                eff_first_seen = stored_first_seen
            elif computed_first_seen is not None:
                eff_first_seen = int(computed_first_seen)
            else:
                eff_first_seen = row["valid_from_step"]
            results.append(
                {
                    "record_type": row["record_type"],
                    "subject_key": row["subject_key"],
                    "relation_type": row["relation_type"],
                    "source_id": row["source_id"],
                    "target_id": row["target_id"],
                    "valid_from_step": row["valid_from_step"],
                    "valid_until_step": row["valid_until_step"],
                    "first_seen_step": eff_first_seen,
                    "payload": payload_dict,
                    "revision_count": row["revision_count"] + rev_offset,
                    "prior_payload": prior_payload,
                    "prior_step": prior_step,
                }
            )
        return results

    def get_entity(
        self,
        timeline_id: str,
        entity_id: str,
        *,
        cutoff_step: int,
    ) -> EntityRecord | None:
        revisions = self.get_active_revisions(
            timeline_id, cutoff_step, record_type="entity", subject_key=entity_id
        )
        return entity_from_revision_dict(revisions[0]) if revisions else None

    def get_edge(
        self,
        timeline_id: str,
        source_id: str,
        target_id: str,
        *,
        relation_type: str = "stance",
        cutoff_step: int,
    ) -> DirectedEdgeRecord | None:
        subject_key = edge_subject_key(source_id, target_id, relation_type)
        revisions = self.get_active_revisions(
            timeline_id, cutoff_step, record_type="edge", subject_key=subject_key
        )
        if revisions:
            return edge_from_revision_dict(revisions[0], default_relation=relation_type)
        if relation_type == "stance":
            legacy_key = f"{source_id}->{target_id}"
            legacy_revs = self.get_active_revisions(
                timeline_id, cutoff_step, record_type="edge", subject_key=legacy_key
            )
            if legacy_revs:
                return edge_from_revision_dict(legacy_revs[0], default_relation=relation_type)
        return None

    def get_edges_between(
        self,
        timeline_id: str,
        source_id: str,
        target_id: str,
        *,
        cutoff_step: int,
    ) -> list[DirectedEdgeRecord]:
        revisions = self.get_active_revisions(
            timeline_id,
            cutoff_step,
            record_type="edge",
            source_id=source_id,
            target_id=target_id,
        )
        return [edge_from_revision_dict(rev) for rev in revisions]

    def get_all_entities(
        self,
        timeline_id: str,
        cutoff_step: int | None,
    ) -> list[EntityRecord]:
        revs = self.get_active_revisions(timeline_id, cutoff_step, record_type="entity")
        return [entity_from_revision_dict(r) for r in revs]

    def get_all_edges(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        *,
        relation_type: str | None = None,
    ) -> list[DirectedEdgeRecord]:
        revs = self.get_active_revisions(
            timeline_id,
            cutoff_step,
            record_type="edge",
            relation_type=relation_type,
        )
        return [
            edge_from_revision_dict(r, default_relation=r.get("relation_type") or "stance")
            for r in revs
        ]

    def get_all_aliases(
        self,
        timeline_id: str,
        cutoff_step: int | None,
    ) -> list[AliasRecord]:
        revs = self.get_active_revisions(timeline_id, cutoff_step, record_type="alias")
        return [alias_from_revision_dict(r) for r in revs]

    def get_active_state(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        *,
        edge_types: Sequence[str] | None = None,
        include_edges: bool = True,
    ) -> tuple[list[EntityRecord], list[AliasRecord], list[DirectedEdgeRecord]]:
        """Single-pass CTE retrieval of all active entities, aliases, and edges."""
        return active_state_from_revisions(
            self.get_active_revisions(timeline_id, cutoff_step),
            edge_types=edge_types,
            include_edges=include_edges,
        )

    # --- Write-Time State Materialization (Resolve-on-Write) ---

    def _insert_alias_revision(
        self,
        *,
        timeline_id: str,
        step: int,
        entity_id: str,
        alias: str | AliasInput,
        default_kind: str = "epithet",
    ) -> None:
        """Inserts an alias revision preserving kind, lang, and persona_name."""
        raw_text = alias.alias.strip() if isinstance(alias, AliasInput) else str(alias).strip()
        if not raw_text:
            return
        target_entity_id = (
            (alias.entity_id or entity_id) if isinstance(alias, AliasInput) else entity_id
        )
        subject_key = alias_subject_key(target_entity_id, raw_text)
        existing_revs = self.get_active_revisions(
            timeline_id, step, record_type="alias", subject_key=subject_key
        )
        existing_payload = existing_revs[0]["payload"] if existing_revs else None
        materialized = materialize_alias_patch(
            alias,
            entity_id,
            existing_payload,
            default_kind=default_kind,
        )
        if materialized is None:
            return
        subject_key, target_entity_id, alias_payload = materialized
        insert_graph_revision_row(
            self._session.conn,
            timeline_id=timeline_id,
            step=step,
            record_type="alias",
            subject_key=subject_key,
            relation_type=None,
            source_id=target_entity_id,
            target_id=None,
            is_tombstone=False,
            valid_until_step=None,
            payload=alias_payload,
        )

    def _apply_entity_delta_in_tx(
        self,
        ed: Any,
        *,
        step: int,
        timeline_id: str,
    ) -> None:
        active = None if ed.remove else self.get_entity(timeline_id, ed.entity_id, cutoff_step=step)
        materialized = materialize_entity_patch(ed, active)
        if ed.remove:
            assert materialized is not None
            _, _, tombstone_payload = materialized
            insert_graph_revision_row(
                self._session.conn,
                timeline_id=timeline_id,
                step=step,
                record_type="entity",
                subject_key=ed.entity_id,
                relation_type=None,
                source_id=ed.entity_id,
                target_id=None,
                is_tombstone=True,
                valid_until_step=None,
                payload=tombstone_payload,
            )
            return

        if materialized is not None:
            _, valid_until, payload = materialized
            insert_graph_revision_row(
                self._session.conn,
                timeline_id=timeline_id,
                step=step,
                record_type="entity",
                subject_key=ed.entity_id,
                relation_type=None,
                source_id=ed.entity_id,
                target_id=None,
                is_tombstone=False,
                valid_until_step=valid_until,
                payload=payload,
            )

        for alias in ed.add_aliases:
            self._insert_alias_revision(
                timeline_id=timeline_id,
                step=step,
                entity_id=ed.entity_id,
                alias=alias,
                default_kind="epithet",
            )

        for alias in ed.remove_aliases:
            insert_graph_revision_row(
                self._session.conn,
                timeline_id=timeline_id,
                step=step,
                record_type="alias",
                subject_key=alias_subject_key(ed.entity_id, alias),
                relation_type=None,
                source_id=ed.entity_id,
                target_id=None,
                is_tombstone=True,
                valid_until_step=None,
                payload="{}",
            )

    def _apply_edge_delta_in_tx(
        self,
        rd: Any,
        *,
        step: int,
        timeline_id: str,
    ) -> None:
        active_edge = (
            None
            if rd.remove
            else self.get_edge(
                timeline_id,
                rd.source_id,
                rd.target_id,
                relation_type=rd.relation_type,
                cutoff_step=step,
            )
        )
        materialized = materialize_edge_patch(rd, active_edge)
        if materialized is None:
            return
        subject_key, is_tombstone, valid_until, edge_payload = materialized
        insert_graph_revision_row(
            self._session.conn,
            timeline_id=timeline_id,
            step=step,
            record_type="edge",
            subject_key=subject_key,
            relation_type=rd.relation_type,
            source_id=rd.source_id,
            target_id=rd.target_id,
            is_tombstone=is_tombstone,
            valid_until_step=None if is_tombstone else valid_until,
            payload="{}" if is_tombstone else edge_payload,
        )

    def apply_patch(
        self,
        timeline_id: str,
        step: int,
        patch: GraphPatch,
    ) -> None:
        """Applies entity and edge mutations from a graph patch by writing materialized revisions."""
        with self._session.transaction():
            for ed in patch.entities:
                self._apply_entity_delta_in_tx(ed, step=step, timeline_id=timeline_id)
            for rd in patch.edges:
                self._apply_edge_delta_in_tx(rd, step=step, timeline_id=timeline_id)

    def get_history(
        self,
        timeline_id: str,
        subject_key: str,
        *,
        record_type: str | None = None,
    ) -> list[HistoryEntry]:
        """Returns the full chronological interval history of a subject_key along the lineage."""
        type_filter = "AND r.record_type = :record_type" if record_type is not None else ""
        query = (
            LINEAGE_CTE_SQL
            + f""",
        visible_revs AS (
            SELECT
                r.*,
                ROW_NUMBER() OVER (
                    PARTITION BY r.record_type, r.step
                    ORDER BY l.depth ASC, r.revision_id DESC
                ) AS step_rn
            FROM graph_revisions r
            JOIN lineage l
              ON r.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR r.step <= l.max_step)
            WHERE r.subject_key = :subject_key
            {type_filter}
        ),
        projected AS (
            SELECT
                revision_id,
                timeline_id,
                record_type,
                step AS valid_from_step,
                LEAD(step - 1) OVER (
                    PARTITION BY record_type
                    ORDER BY step ASC, revision_id ASC
                ) AS valid_to_step,
                is_tombstone,
                payload
            FROM visible_revs
            WHERE step_rn = 1
        )
        SELECT * FROM projected ORDER BY valid_from_step ASC, revision_id ASC;
        """
        )
        params: dict[str, Any] = {
            "timeline_id": timeline_id,
            "cutoff_step": None,
            "subject_key": subject_key,
        }
        if record_type is not None:
            params["record_type"] = record_type
        with self._session.lock:
            cursor = self._session.conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
        results: list[HistoryEntry] = []
        for r in rows:
            is_tombstone = bool(r["is_tombstone"])
            valid_to = r["valid_to_step"]
            if is_tombstone:
                valid_to = r["valid_from_step"]
            results.append(
                HistoryEntry(
                    revision_id=int(r["revision_id"]),
                    timeline_id=str(r["timeline_id"]),
                    record_type=str(r["record_type"]),
                    valid_from_step=int(r["valid_from_step"]),
                    valid_to_step=int(valid_to) if valid_to is not None else None,
                    is_tombstone=is_tombstone,
                    payload=json.loads(r["payload"]),
                )
            )
        return results
