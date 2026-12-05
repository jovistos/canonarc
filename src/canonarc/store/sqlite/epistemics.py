from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ...keys import (
    canonical_observer_chain,
    edge_subject_key,
    parse_edge_subject_key,
    parse_observer_chain,
)
from ...models import EpistemicSource, EpistemicUpdate, TargetType
from ..records import BeliefRow, ObserverFilter, TargetObserversRow, WatermarkedRevisionRow
from .codec import decode_revision_state
from .schema import LINEAGE_CTE_SQL, _bind_in_clause
from .session import SQLiteSession


class SQLiteEpistemicRepo:
    """SQLite implementation of EpistemicRepo."""

    def __init__(self, session: SQLiteSession) -> None:
        self._session = session

    def _insert_epistemic_updates_in_tx(
        self,
        updates: Sequence[EpistemicUpdate],
        *,
        step: int,
        timeline_id: str = "main",
        embeddings: Mapping[int, bytes] | None = None,
    ) -> list[int]:
        """Inserts EpistemicUpdate rows and group member rows within an active transaction."""
        inserted_ids: list[int] = []
        cursor = self._session.conn.cursor()
        for idx, upd in enumerate(updates):
            if upd.scope == "chain":
                chain_str = canonical_observer_chain(upd.observer_chain)
                belief_order = len(upd.observer_chain)
            else:
                chain_str = ""
                belief_order = 0

            payload_json = (
                json.dumps(upd.believed_payload) if upd.believed_payload is not None else None
            )
            emb_bytes = (embeddings or {}).get(idx, b"")
            meta_json = json.dumps(upd.metadata) if upd.metadata else "{}"

            cursor.execute(
                """
                INSERT INTO epistemic_states (
                    timeline_id, step, scope, observer_chain, belief_order,
                    target_type, target_key, status, source, representation,
                    as_of_step, believed_payload, is_deceptive, believed_embedding, metadata
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timeline_id,
                    step,
                    upd.scope,
                    chain_str,
                    belief_order,
                    upd.target_type,
                    upd.target_key,
                    upd.status,
                    upd.source,
                    upd.representation,
                    upd.as_of_step,
                    payload_json,
                    1 if upd.is_deceptive else 0,
                    emb_bytes,
                    meta_json,
                ),
            )
            row_id = int(cursor.lastrowid or 0)
            inserted_ids.append(row_id)

            if upd.scope == "group" and upd.group_members:
                cursor.executemany(
                    """
                    INSERT OR IGNORE INTO epistemic_group_members (epistemic_id, entity_id)
                    VALUES (?, ?)
                    """,
                    [(row_id, member_id) for member_id in upd.group_members],
                )
        return inserted_ids

    def record_updates(
        self,
        timeline_id: str,
        step: int,
        updates: Sequence[EpistemicUpdate],
        *,
        embeddings: Mapping[int, bytes] | None = None,
    ) -> list[int]:
        """Atomically inserts epistemic_states rows and corresponding epistemic_group_members rows."""
        if not updates:
            return []
        with self._session.transaction():
            return self._insert_epistemic_updates_in_tx(
                updates, step=step, timeline_id=timeline_id, embeddings=embeddings
            )

    @staticmethod
    def _build_matching_beliefs_cte(
        *,
        observer_chain: Sequence[str],
        params: dict[str, Any],
        target_types: Sequence[TargetType] | None = None,
        target_keys: Sequence[str] | None = None,
    ) -> str | None:
        clean_chain = [c.strip() for c in observer_chain if isinstance(c, str) and c.strip()]
        if not clean_chain:
            return None

        params["chain_str"] = canonical_observer_chain(clean_chain)
        unique_agents = sorted(set(clean_chain))
        params["u_count"] = len(unique_agents)
        u_in = _bind_in_clause("u", unique_agents, params)

        extra_filters: list[str] = []
        if target_types is not None:
            t_list = sorted({t for t in target_types if t})
            if not t_list:
                return None
            t_in = _bind_in_clause("tt", t_list, params)
            extra_filters.append(f"es.target_type IN ({t_in})")
        if target_keys is not None:
            k_list = sorted({k for k in target_keys if k})
            if not k_list:
                return None
            k_in = _bind_in_clause("tk", k_list, params)
            extra_filters.append(f"es.target_key IN ({k_in})")

        extra_sql = (" AND " + " AND ".join(extra_filters)) if extra_filters else ""

        return f"""matching_beliefs AS (
            SELECT
                es.id,
                es.timeline_id,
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
                l.depth,
                ROW_NUMBER() OVER (
                    PARTITION BY es.target_type, es.target_key
                    ORDER BY l.depth ASC, es.step DESC, es.id DESC
                ) AS rn
            FROM epistemic_states es
            JOIN lineage l
              ON es.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR es.step <= l.max_step)
            WHERE (
                (es.scope = 'chain' AND es.observer_chain = :chain_str)
                OR (es.scope = 'public')
                OR (es.scope = 'group' AND (
                    SELECT COUNT(*)
                    FROM epistemic_group_members gm
                    WHERE gm.epistemic_id = es.id
                      AND gm.entity_id IN ({u_in})
                ) = :u_count)
            )
            {extra_sql}
        ),
        active_beliefs AS (
            SELECT * FROM matching_beliefs
            WHERE rn = 1 AND status = 'active'
        )"""

    @staticmethod
    def _row_to_belief(row: sqlite3.Row) -> BeliefRow:
        raw_payload = row["believed_payload"]
        raw_meta = row["metadata"]
        return BeliefRow(
            id=int(row["id"]),
            timeline_id=str(row["timeline_id"]),
            step=int(row["step"]),
            scope=row["scope"],
            observer_chain=parse_observer_chain(row["observer_chain"]),
            belief_order=int(row["belief_order"]),
            target_type=row["target_type"],
            target_key=str(row["target_key"]),
            status=row["status"],
            source=row["source"],
            representation=row["representation"],
            as_of_step=row["as_of_step"],
            believed_payload=json.loads(raw_payload) if raw_payload is not None else None,
            is_deceptive=bool(row["is_deceptive"]),
            believed_embedding=bytes(row["believed_embedding"]) if row["believed_embedding"] else b"",
            metadata=json.loads(raw_meta) if raw_meta else {},
        )

    def get_active_beliefs(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] | None = None,
        target_keys: Sequence[str] | None = None,
        include_inactive: bool = False,
    ) -> list[BeliefRow]:
        """Returns the latest active (or all latest if include_inactive) beliefs for observer_chain."""
        params: dict[str, Any] = {"timeline_id": timeline_id, "cutoff_step": cutoff_step}
        cte = self._build_matching_beliefs_cte(
            observer_chain=observer_chain,
            params=params,
            target_types=target_types,
            target_keys=target_keys,
        )
        if cte is None:
            return []

        from_clause = "FROM matching_beliefs WHERE rn = 1" if include_inactive else "FROM active_beliefs"
        query = (
            LINEAGE_CTE_SQL
            + ",\n        "
            + cte
            + f"""
        SELECT id, timeline_id, step, scope, observer_chain, belief_order,
               target_type, target_key, status, source, representation,
               as_of_step, believed_payload, is_deceptive, believed_embedding, metadata
        {from_clause}
        ORDER BY target_type ASC, target_key ASC;
        """
        )
        with self._session.lock:
            rows = self._session.conn.execute(query, params).fetchall()
        return [self._row_to_belief(r) for r in rows]

    def resolve_watermarked_graph(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_chain: Sequence[str],
        *,
        target_types: Sequence[TargetType] = ("entity", "edge", "alias"),
    ) -> list[WatermarkedRevisionRow]:
        """Resolves active graph beliefs joined against graph_revisions at each belief's watermark."""
        params: dict[str, Any] = {"timeline_id": timeline_id, "cutoff_step": cutoff_step}
        cte = self._build_matching_beliefs_cte(
            observer_chain=observer_chain,
            params=params,
            target_types=target_types,
        )
        if cte is None:
            return []

        query = (
            LINEAGE_CTE_SQL
            + ",\n        "
            + cte
            + """,
        watermarked_revs AS (
            SELECT
                b.id,
                b.timeline_id,
                b.step AS formed_at_step,
                b.scope,
                b.observer_chain,
                b.belief_order,
                b.target_type,
                b.target_key,
                b.status,
                b.source,
                b.representation,
                b.as_of_step,
                b.believed_payload,
                b.is_deceptive,
                b.metadata AS belief_metadata,
                r.revision_id,
                r.step AS rev_step,
                r.relation_type,
                r.source_id,
                r.target_id,
                r.is_tombstone,
                r.payload AS rev_payload,
                ROW_NUMBER() OVER (
                    PARTITION BY b.target_type, b.target_key
                    ORDER BY
                        CASE WHEN r.revision_id IS NULL THEN 1 ELSE 0 END ASC,
                        rl.depth ASC,
                        r.step DESC,
                        r.revision_id DESC
                ) AS rev_rn
            FROM active_beliefs b
            LEFT JOIN lineage rl ON 1 = 1
            LEFT JOIN graph_revisions r
              ON r.timeline_id = rl.timeline_id
             AND r.record_type = b.target_type
             AND r.subject_key = b.target_key
             AND (rl.max_step IS NULL OR r.step <= rl.max_step)
             AND (
                 (b.as_of_step IS NOT NULL AND r.step <= b.as_of_step)
                 OR (b.as_of_step IS NULL AND b.believed_payload IS NULL AND r.step <= b.step)
             )
        )
        SELECT *
        FROM watermarked_revs
        WHERE rev_rn = 1
        ORDER BY target_type ASC, target_key ASC;
        """
        )
        with self._session.lock:
            rows = self._session.conn.execute(query, params).fetchall()

        results: list[WatermarkedRevisionRow] = []
        for r in rows:
            rev_state: dict[str, Any] | None = None
            if r["rev_payload"] is not None and not r["is_tombstone"]:
                raw_payload = json.loads(r["rev_payload"])
                if isinstance(raw_payload, dict):
                    raw_payload.pop("_revision_count_offset", None)
                    raw_payload.pop("_first_seen_step", None)
                    rev_state = decode_revision_state(
                        str(r["target_type"]),
                        raw_payload,
                        source_id=r["source_id"],
                    )
            results.append(
                WatermarkedRevisionRow(
                    id=int(r["id"]),
                    timeline_id=str(r["timeline_id"]),
                    formed_at_step=int(r["formed_at_step"]),
                    scope=r["scope"],
                    observer_chain=parse_observer_chain(r["observer_chain"]),
                    belief_order=int(r["belief_order"]),
                    target_type=r["target_type"],
                    target_key=str(r["target_key"]),
                    status=r["status"],
                    source=r["source"],
                    representation=r["representation"],
                    as_of_step=r["as_of_step"],
                    believed_payload=(
                        json.loads(r["believed_payload"])
                        if r["believed_payload"] is not None
                        else None
                    ),
                    is_deceptive=bool(r["is_deceptive"]),
                    metadata=json.loads(r["belief_metadata"]) if r["belief_metadata"] else {},
                    rev_step=r["rev_step"],
                    relation_type=r["relation_type"],
                    source_id=r["source_id"],
                    target_id=r["target_id"],
                    is_tombstone=bool(r["is_tombstone"]) if r["revision_id"] is not None else False,
                    rev_state=rev_state,
                )
            )
        return results

    def get_known_episode_beliefs(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        observer_filter: ObserverFilter,
        *,
        episode_ids: Sequence[str] | None = None,
    ) -> dict[str, list[BeliefRow]]:
        """Returns active episode beliefs keyed by episode_id across the observer filter."""
        clean_chains = [list(chain) for chain in observer_filter.observer_chains]
        if not clean_chains:
            return {}
        if episode_ids is not None and len(episode_ids) == 0:
            return {}

        by_episode: dict[str, list[BeliefRow]] = {}
        per_chain_hits: list[set[str]] = []

        for chain in clean_chains:
            beliefs = self.get_active_beliefs(
                timeline_id,
                cutoff_step,
                chain,
                target_types=("episode",),
                target_keys=episode_ids,
            )
            hits: set[str] = set()
            for b in beliefs:
                ep_id = b.target_key
                hits.add(ep_id)
                by_episode.setdefault(ep_id, []).append(
                    replace(b, queried_chain=list(chain))
                )
            per_chain_hits.append(hits)

        if observer_filter.mode == "all":
            common_ids = set.intersection(*per_chain_hits) if per_chain_hits else set()
            return {eid: by_episode[eid] for eid in sorted(common_ids) if eid in by_episode}
        return by_episode

    def get_target_observers(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        target_type: TargetType,
        target_key: str,
    ) -> TargetObserversRow:
        """Resolves active 1st-order observers and divergence flags for a specific target."""
        query = (
            LINEAGE_CTE_SQL
            + """
        SELECT es.id, es.step, es.scope, es.observer_chain, es.belief_order,
               es.status, es.source, es.is_deceptive, l.depth
        FROM epistemic_states es
        JOIN lineage l
          ON es.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR es.step <= l.max_step)
        WHERE es.target_type = :target_type
          AND es.target_key = :target_key
        ORDER BY es.step ASC, l.depth DESC, es.id ASC;
        """
        )
        with self._session.lock:
            rows = self._session.conn.execute(
                query,
                {
                    "timeline_id": timeline_id,
                    "cutoff_step": cutoff_step,
                    "target_type": target_type,
                    "target_key": target_key,
                },
            ).fetchall()

            group_ids = [r["id"] for r in rows if r["scope"] == "group"]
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

        is_public = False
        public_divergent = False
        public_source: EpistemicSource | None = None
        entity_state: dict[str, tuple[str, bool, EpistemicSource]] = {}
        chain_state: dict[str, tuple[str, bool]] = {}

        def _merge_state(
            prev: tuple[str, bool, EpistemicSource] | None,
            st: str,
            deceptive: bool,
            src: EpistemicSource,
        ) -> tuple[str, bool, EpistemicSource]:
            if (
                prev is not None
                and prev[0] == "active"
                and not prev[1]
                and prev[2] == "perception"
                and st == "active"
                and not deceptive
            ):
                return (st, deceptive, "perception")
            return (st, deceptive, src)

        for r in rows:
            status = str(r["status"])
            has_deceptive_payload = bool(r["is_deceptive"])
            source: EpistemicSource = r["source"] or "perception"
            scope = str(r["scope"])
            if scope == "public":
                if (
                    is_public
                    and not public_divergent
                    and public_source == "perception"
                    and status == "active"
                    and not has_deceptive_payload
                ):
                    public_source = "perception"
                else:
                    public_source = source if status == "active" else None
                is_public = status == "active"
                public_divergent = status == "active" and has_deceptive_payload
            elif scope == "group":
                members = group_members_map.get(int(r["id"]), [])
                for eid in members:
                    entity_state[eid] = _merge_state(
                        entity_state.get(eid), status, has_deceptive_payload, source
                    )
                if members:
                    group_key = "group:" + ",".join(sorted(members))
                    chain_state[group_key] = (status, has_deceptive_payload)
            elif scope == "chain":
                chain_str = str(r["observer_chain"])
                chain_state[chain_str] = (status, has_deceptive_payload)
                if int(r["belief_order"]) == 1 and chain_str:
                    entity_state[chain_str] = _merge_state(
                        entity_state.get(chain_str), status, has_deceptive_payload, source
                    )

        observers = {eid for eid, (st, _, _) in entity_state.items() if st == "active"}
        deceived_observers = {
            eid for eid, (st, has_p, _) in entity_state.items() if st == "active" and has_p
        }
        observer_sources: dict[str, EpistemicSource] = {
            eid: src
            for eid, (st, has_p, src) in entity_state.items()
            if st == "active" and not has_p
        }
        forgotten_observers = {
            eid for eid, (st, _, _) in entity_state.items() if st == "forgotten"
        }
        suppressed_observers = {
            eid for eid, (st, _, _) in entity_state.items() if st == "suppressed"
        }
        has_divergent = public_divergent or any(
            st == "active" and has_p for st, has_p in chain_state.values()
        )
        return TargetObserversRow(
            is_public=is_public,
            public_source=public_source,
            observers=observers,
            observer_sources=observer_sources,
            deceived_observers=deceived_observers,
            forgotten_observers=forgotten_observers,
            suppressed_observers=suppressed_observers,
            has_divergent_belief=has_divergent,
        )

    def list_observer_chains(
        self,
        timeline_id: str,
        cutoff_step: int | None,
    ) -> list[list[str]]:
        """Returns distinct observer chains that have non-trivial epistemic rows in lineage.

        Filters to chains with at least one higher-order row (``belief_order >= 2``),
        graph-target belief (``target_type != 'episode'``), deceptive flag, or payload
        override so stories with only plain episode witnessing return ``[]`` cheaply.
        """
        query = (
            LINEAGE_CTE_SQL
            + """
        SELECT DISTINCT es.id, es.scope, es.observer_chain
        FROM epistemic_states es
        JOIN lineage l
          ON es.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR es.step <= l.max_step)
        WHERE es.status = 'active'
          AND (
              es.belief_order >= 2
              OR es.target_type != 'episode'
              OR es.is_deceptive = 1
              OR es.believed_payload IS NOT NULL
          );
        """
        )
        with self._session.lock:
            rows = self._session.conn.execute(
                query,
                {"timeline_id": timeline_id, "cutoff_step": cutoff_step},
            ).fetchall()

            chains: set[tuple[str, ...]] = set()
            group_ids: list[int] = []
            for r in rows:
                scope = str(r["scope"])
                if scope == "chain":
                    parsed = parse_observer_chain(r["observer_chain"])
                    if parsed:
                        chains.add(tuple(parsed))
                elif scope == "group":
                    group_ids.append(int(r["id"]))

            if group_ids:
                placeholders = ",".join("?" for _ in group_ids)
                gm_rows = self._session.conn.execute(
                    f"SELECT DISTINCT entity_id FROM epistemic_group_members WHERE epistemic_id IN ({placeholders})",
                    group_ids,
                ).fetchall()
                for gmr in gm_rows:
                    eid = str(gmr["entity_id"]).strip()
                    if eid:
                        chains.add((eid,))

        return [list(c) for c in sorted(chains, key=lambda c: (len(c), c))]

    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int:
        """Lineage-safely rewrites epistemic observer chains, groups, and target keys.

        This repository mutates **only** ``epistemic_states`` and
        ``epistemic_group_members``; episode rows are migrated separately by the
        episode repository and orchestrated by the engine inside one transaction.
        """
        epistemic_query = (
            LINEAGE_CTE_SQL
            + """
        SELECT es.id, es.timeline_id, es.step, es.scope, es.observer_chain, es.belief_order,
               es.target_type, es.target_key, es.status, es.source, es.representation,
               es.as_of_step, es.believed_payload, es.is_deceptive, es.believed_embedding, es.metadata
        FROM epistemic_states es
        JOIN lineage l
          ON es.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR es.step <= l.max_step)
        ORDER BY es.step ASC, l.depth DESC, es.id ASC;
        """
        )
        with self._session.lock:
            epistemic_rows = self._session.conn.execute(
                epistemic_query, {"timeline_id": timeline_id, "cutoff_step": step}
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

        epistemic_rewrites: list[tuple[EpistemicUpdate, bytes]] = []
        suppress_updates: list[EpistemicUpdate] = []
        seen_migrated_keys: set[tuple[str, str, str, str]] = set()

        for row in reversed(epistemic_rows):
            scope = str(row["scope"])
            raw_chain = parse_observer_chain(str(row["observer_chain"]))
            raw_members = group_members_map.get(int(row["id"]), [])
            target_type = str(row["target_type"])
            target_key = str(row["target_key"])

            chain_has_dup = duplicate_id in raw_chain
            group_has_dup = duplicate_id in raw_members
            remapped_target = _remap_target_key(
                target_type, target_key, duplicate_id, canonical_id
            )
            target_changed = remapped_target != target_key

            if not (chain_has_dup or group_has_dup or target_changed):
                continue

            if scope == "chain":
                new_chain = [canonical_id if c == duplicate_id else c for c in raw_chain]
                dedup_key = (
                    scope,
                    canonical_observer_chain(new_chain),
                    target_type,
                    remapped_target or "",
                )
                new_members: list[str] = []
            elif scope == "group":
                new_members = []
                seen_m: set[str] = set()
                for m in raw_members:
                    mapped = canonical_id if m == duplicate_id else m
                    if mapped not in seen_m:
                        seen_m.add(mapped)
                        new_members.append(mapped)
                dedup_key = (
                    scope,
                    ",".join(sorted(new_members)),
                    target_type,
                    remapped_target or "",
                )
                new_chain = []
            else:
                new_chain = []
                new_members = []
                dedup_key = (scope, "", target_type, remapped_target or "")

            if dedup_key in seen_migrated_keys:
                continue
            seen_migrated_keys.add(dedup_key)

            if row["status"] == "active" and remapped_target is not None:
                payload = (
                    json.loads(row["believed_payload"])
                    if row["believed_payload"] is not None
                    else None
                )
                meta = json.loads(row["metadata"]) if row["metadata"] else {}
                upd = EpistemicUpdate(
                    scope=scope,  # type: ignore[arg-type]
                    observer_chain=new_chain if scope == "chain" else [],
                    group_members=new_members if scope == "group" else [],
                    target_type=target_type,  # type: ignore[arg-type]
                    target_key=remapped_target,
                    status="active",
                    source=row["source"],
                    representation=row["representation"],
                    as_of_step=row["as_of_step"],
                    believed_payload=payload,
                    is_deceptive=bool(row["is_deceptive"]),
                    metadata=meta,
                )
                epistemic_rewrites.append(
                    (
                        upd,
                        bytes(row["believed_embedding"])
                        if row["believed_embedding"]
                        else b"",
                    )
                )

            if scope == "chain" and chain_has_dup:
                suppress_updates.append(
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=raw_chain,
                        target_type=target_type,  # type: ignore[arg-type]
                        target_key=target_key,
                        status="suppressed",
                        source=row["source"],
                    )
                )

        migrated_epistemics = len(epistemic_rewrites)
        if dry_run:
            return migrated_epistemics

        if epistemic_rewrites or suppress_updates:
            with self._session.transaction():
                if epistemic_rewrites:
                    upds = [u for u, _ in epistemic_rewrites]
                    embs = {i: emb for i, (_, emb) in enumerate(epistemic_rewrites) if emb}
                    self._insert_epistemic_updates_in_tx(
                        upds, step=step, timeline_id=timeline_id, embeddings=embs
                    )
                if suppress_updates:
                    self._insert_epistemic_updates_in_tx(
                        suppress_updates, step=step, timeline_id=timeline_id
                    )
        return migrated_epistemics


def _remap_target_key(
    target_type: str,
    target_key: str,
    dup_id: str,
    canon_id: str,
) -> str | None:
    """Remaps duplicate_id inside an epistemic target_key; returns None if an edge collapses to a self-loop."""
    if target_type == "entity":
        return canon_id if target_key == dup_id else target_key
    if target_type == "alias":
        prefix = f"{dup_id}:"
        if target_key.startswith(prefix):
            return f"{canon_id}:{target_key[len(prefix):]}"
        return target_key
    if target_type == "edge":
        parsed = parse_edge_subject_key(target_key)
        if parsed is not None:
            new_src = canon_id if parsed.source_id == dup_id else parsed.source_id
            new_tgt = canon_id if parsed.target_id == dup_id else parsed.target_id
            if new_src == new_tgt:
                return None
            return edge_subject_key(new_src, new_tgt, parsed.relation_type)
    return target_key
