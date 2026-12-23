from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ...keys import (  # noqa: F401  (edge helpers re-exported for compatibility)
    canonical_observer_chain,
    edge_subject_key,
    parse_edge_subject_key,
    parse_observer_chain,
)
from ...models import EpistemicSource, EpistemicUpdate, TargetType  # noqa: F401
from ..records import BeliefRow, ObserverFilter, TargetObserversRow, WatermarkedRevisionRow
from ._epistemic_migration import (
    _remap_target_key as _remap_target_key_impl,
)
from ._epistemic_migration import (
    load_epistemic_rows,
    plan_entity_migration,
)
from ._epistemic_queries import (
    build_matching_beliefs_cte,
    fetch_target_observer_rows,
    reduce_target_observer_state,
    row_to_belief,
    watermarked_revisions_query,
    watermarked_row_to_result,
)
from .codec import decode_revision_state  # noqa: F401  (re-exported for compatibility)
from .schema import LINEAGE_CTE_SQL, _bind_in_clause  # noqa: F401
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
        return build_matching_beliefs_cte(
            observer_chain=observer_chain,
            params=params,
            target_types=target_types,
            target_keys=target_keys,
        )

    @staticmethod
    def _row_to_belief(row: sqlite3.Row) -> BeliefRow:
        return row_to_belief(row)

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

        query = watermarked_revisions_query(cte)
        with self._session.lock:
            rows = self._session.conn.execute(query, params).fetchall()
        return [watermarked_row_to_result(r, cutoff_step=cutoff_step) for r in rows]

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
        with self._session.lock:
            rows, group_members_map = fetch_target_observer_rows(
                self._session.conn,
                timeline_id,
                cutoff_step,
                target_type,
                target_key,
            )
        return reduce_target_observer_state(rows, group_members_map)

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
        with self._session.lock:
            epistemic_rows, group_members_map = load_epistemic_rows(
                self._session.conn, timeline_id, step
            )
        epistemic_rewrites, suppress_updates = plan_entity_migration(
            epistemic_rows, group_members_map, duplicate_id, canonical_id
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
    """Remaps duplicate_id inside an epistemic target_key."""
    return _remap_target_key_impl(target_type, target_key, dup_id, canon_id)
