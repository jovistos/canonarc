from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Sequence
from typing import Any

from ...keys import canonical_observer_chain
from ...models import EpisodeRecord
from ..records import EpisodeQuery, ObserverFilter
from .codec import (
    pack_episode_metadata as _pack_episode_metadata,
)
from .codec import (
    unpack_episode_metadata as _unpack_episode_metadata,
)
from .schema import (
    LINEAGE_CTE_SQL,
    _bind_in_clause,
    _build_fts_query,
)
from .session import SQLiteSession


def _single_chain_pov_ctes(
    clean_chain: Sequence[str],
    params: dict[str, Any],
) -> tuple[list[str], str]:
    params["pov_chain_str"] = canonical_observer_chain(clean_chain)
    u_agents = sorted(set(clean_chain))
    params["pov_u_count"] = len(u_agents)
    u_in = _bind_in_clause("pov_u", u_agents, params)
    ctes = [
        f"""latest_epistemics AS (
            SELECT es.target_key AS episode_id, es.status,
                   ROW_NUMBER() OVER (
                       PARTITION BY es.target_key
                       ORDER BY l.depth ASC, es.step DESC, es.id DESC
                   ) AS ep_rn
            FROM epistemic_states es
            JOIN lineage l
              ON es.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR es.step <= l.max_step)
            WHERE es.target_type = 'episode'
              AND (
                  (es.scope = 'chain' AND es.observer_chain = :pov_chain_str)
                  OR (es.scope = 'public')
                  OR (es.scope = 'group' AND (
                      SELECT COUNT(*)
                      FROM epistemic_group_members gm
                      WHERE gm.epistemic_id = es.id
                        AND gm.entity_id IN ({u_in})
                  ) = :pov_u_count)
              )
        )""",
        """pov_visible AS (
            SELECT episode_id
            FROM latest_epistemics
            WHERE ep_rn = 1 AND status = 'active'
        )""",
    ]
    return ctes, "AND episode_id IN (SELECT episode_id FROM pov_visible)"


def _multi_pov_ctes(
    pov_list: Sequence[str],
    eff_mode: str,
    params: dict[str, Any],
) -> tuple[list[str], str]:
    agent_values: list[str] = []
    for idx, pid in enumerate(pov_list):
        key = f"pov_{idx}"
        params[key] = pid
        agent_values.append(f"(:{key})")
    ctes = [
        f"pov_agents(agent_id) AS (VALUES {', '.join(agent_values)})",
        """latest_epistemics AS (
            SELECT es.target_key AS episode_id, pa.agent_id, es.status,
                   ROW_NUMBER() OVER (
                       PARTITION BY es.target_key, pa.agent_id
                       ORDER BY l.depth ASC, es.step DESC, es.id DESC
                   ) AS ep_rn
            FROM epistemic_states es
            JOIN lineage l
              ON es.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR es.step <= l.max_step)
            JOIN pov_agents pa
              ON (es.scope = 'chain' AND es.observer_chain = pa.agent_id)
              OR (es.scope = 'public')
              OR (es.scope = 'group' AND EXISTS (
                  SELECT 1 FROM epistemic_group_members gm
                  WHERE gm.epistemic_id = es.id AND gm.entity_id = pa.agent_id
              ))
            WHERE es.target_type = 'episode'
        )""",
    ]
    if eff_mode == "all":
        params["pov_count"] = len(pov_list)
        ctes.append(
            """pov_visible AS (
            SELECT episode_id
            FROM latest_epistemics
            WHERE ep_rn = 1 AND status = 'active'
            GROUP BY episode_id
            HAVING COUNT(DISTINCT agent_id) = :pov_count
        )"""
        )
    else:
        ctes.append(
            """pov_visible AS (
            SELECT DISTINCT episode_id
            FROM latest_epistemics
            WHERE ep_rn = 1 AND status = 'active'
        )"""
        )
    return ctes, "AND episode_id IN (SELECT episode_id FROM pov_visible)"


def _build_observer_filter_ctes(
    observer_filter: ObserverFilter | None,
    params: dict[str, Any],
) -> tuple[list[str], str]:
    chains = observer_filter.observer_chains if observer_filter is not None else ()
    eff_mode = observer_filter.mode if observer_filter is not None else "any"
    clean_chain = list(chains[0]) if len(chains) == 1 and len(chains[0]) > 1 else []
    pov_list = sorted({pid for chain in chains for pid in chain}) if not clean_chain else []
    if clean_chain:
        return _single_chain_pov_ctes(clean_chain, params)
    if pov_list:
        return _multi_pov_ctes(pov_list, eff_mode, params)
    return [], ""


def _deduped_episodes_cte(ep_where_sql: str) -> str:
    return f"""deduped_episodes AS (
            SELECT e.episode_id, e.timeline_id, e.step, e.seq, e.predicate, e.summary,
                   e.location_id, e.salience, e.participants, e.witnesses, e.metadata, e.embedding,
                   l.depth,
                   ROW_NUMBER() OVER (
                       PARTITION BY e.episode_id
                       ORDER BY l.depth ASC, e.step DESC, e.seq DESC
                   ) AS rn
            FROM episodes e
            JOIN lineage l
              ON e.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR e.step <= l.max_step)
            {ep_where_sql}
        )"""


def _build_order_limit_sql(
    *,
    limit: int | None,
    pinned_episode_ids: Sequence[str] | None,
    cue_entity_ids: Sequence[str] | None,
    fts_query: str,
    params: dict[str, Any],
) -> str:
    if limit is None:
        return "ORDER BY depth ASC, step DESC, seq DESC"
    params["ep_limit"] = max(1, int(limit))
    order_terms: list[str] = []
    pinned_list = sorted({pid for pid in (pinned_episode_ids or ()) if pid})
    if pinned_list:
        pin_in = _bind_in_clause("pin", pinned_list, params)
        order_terms.append(f"(CASE WHEN episode_id IN ({pin_in}) THEN 1 ELSE 0 END) DESC")

    cue_list = sorted({cid for cid in (cue_entity_ids or ()) if cid})
    match_terms: list[str] = []
    if cue_list:
        cue_in = _bind_in_clause("cue", cue_list, params)
        match_terms.append(
            f"(CASE WHEN location_id IN ({cue_in}) "
            f"OR EXISTS (SELECT 1 FROM json_each(participants) WHERE key IN ({cue_in})) "
            f"OR EXISTS (SELECT 1 FROM json_each(witnesses) WHERE value IN ({cue_in})) "
            f"THEN 1 ELSE 0 END)"
        )
    if fts_query:
        match_terms.append(
            "(CASE WHEN episode_id IN (SELECT episode_id FROM fts_matches) THEN 1 ELSE 0 END)"
        )
    if match_terms:
        order_terms.append(f"({' + '.join(match_terms)}) DESC")

    order_terms.extend(["salience DESC", "step DESC", "seq DESC"])
    return f"ORDER BY {', '.join(order_terms)} LIMIT :ep_limit"


def _write_migrated_episode(
    conn: sqlite3.Connection,
    timeline_id: str,
    updated_ep: EpisodeRecord,
    emb_bytes: bytes,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO episodes
        (episode_id, timeline_id, step, seq, predicate, summary, location_id, salience, participants, witnesses, metadata, embedding)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            updated_ep.episode_id,
            timeline_id,
            updated_ep.step,
            updated_ep.seq,
            updated_ep.predicate,
            updated_ep.summary,
            updated_ep.location_id,
            updated_ep.salience,
            json.dumps(updated_ep.participants),
            json.dumps(updated_ep.witnesses),
            json.dumps(_pack_episode_metadata(updated_ep)),
            emb_bytes,
        ),
    )


class SQLiteEpisodeRepo:
    """SQLite implementation of EpisodeRepo."""

    def __init__(self, session: SQLiteSession) -> None:
        self._session = session

    def insert(
        self,
        timeline_id: str,
        episodes: Sequence[tuple[EpisodeRecord, bytes]],
    ) -> list[EpisodeRecord]:
        if not episodes:
            return []
        stored: list[EpisodeRecord] = []
        with self._session.transaction():
            max_seq_by_step: dict[int, int] = {}
            for ep, emb_bytes in episodes:
                ep_id = ep.episode_id or f"ep_{ep.step}_{uuid.uuid4().hex[:8]}"
                if ep.seq > 0:
                    ep_seq = ep.seq
                    if ep.step in max_seq_by_step and ep_seq > max_seq_by_step[ep.step]:
                        max_seq_by_step[ep.step] = ep_seq
                else:
                    existing = self._session.conn.execute(
                        "SELECT seq FROM episodes WHERE timeline_id = ? AND episode_id = ?",
                        (timeline_id, ep_id),
                    ).fetchone()
                    if existing is not None and int(existing["seq"]) > 0:
                        ep_seq = int(existing["seq"])
                    else:
                        if ep.step not in max_seq_by_step:
                            row = self._session.conn.execute(
                                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM episodes WHERE timeline_id = ? AND step = ?",
                                (timeline_id, ep.step),
                            ).fetchone()
                            max_seq_by_step[ep.step] = int(row["max_seq"]) if row is not None else 0
                        max_seq_by_step[ep.step] += 1
                        ep_seq = max_seq_by_step[ep.step]
                self._session.conn.execute(
                    """
                    INSERT OR REPLACE INTO episodes
                    (episode_id, timeline_id, step, seq, predicate, summary, location_id, salience, participants, witnesses, metadata, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ep_id,
                        timeline_id,
                        ep.step,
                        ep_seq,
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
                stored.append(
                    ep.model_copy(
                        update={"episode_id": ep_id, "timeline_id": timeline_id, "seq": ep_seq}
                    )
                )
        return stored

    def delete(
        self,
        timeline_id: str,
        episode_ids: Sequence[str],
    ) -> int:
        """Deletes specific episodes and their epistemic records on a timeline (used for consolidation)."""
        ids = [eid for eid in episode_ids if eid]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._session.transaction():
            c1 = self._session.conn.execute(
                f"DELETE FROM episodes WHERE timeline_id = ? AND episode_id IN ({placeholders})",
                (timeline_id, *ids),
            )
            c2 = self._session.conn.execute(
                f"DELETE FROM epistemic_states WHERE timeline_id = ? AND target_type = 'episode' AND target_key IN ({placeholders})",
                (timeline_id, *ids),
            )
            return c1.rowcount + c2.rowcount

    @staticmethod
    def _build_lineage_episodes_query(
        *,
        timeline_id: str,
        cutoff_step: int | None,
        episode_ids: Sequence[str] | None,
        limit: int | None,
        observer_filter: ObserverFilter | None,
        cue_entity_ids: Sequence[str] | None,
        pinned_episode_ids: Sequence[str] | None,
        query_text: str,
    ) -> tuple[str, dict[str, Any]] | None:
        params: dict[str, Any] = {"timeline_id": timeline_id, "cutoff_step": cutoff_step}
        ep_where_sql = ""
        if episode_ids is not None:
            ep_list = sorted({eid for eid in episode_ids if eid})
            if not ep_list:
                return None
            ep_in = _bind_in_clause("req_ep", ep_list, params)
            ep_where_sql = f"WHERE e.episode_id IN ({ep_in})"

        ctes, pov_filter_sql = _build_observer_filter_ctes(observer_filter, params)

        fts_query = _build_fts_query(query_text) if limit is not None else ""
        if fts_query:
            params["fts_query"] = fts_query
            ctes.append(
                """fts_matches AS (
            SELECT DISTINCT episode_id
            FROM episodes_fts
            WHERE episodes_fts MATCH :fts_query
        )"""
            )

        ctes.append(_deduped_episodes_cte(ep_where_sql))

        order_limit_sql = _build_order_limit_sql(
            limit=limit,
            pinned_episode_ids=pinned_episode_ids,
            cue_entity_ids=cue_entity_ids,
            fts_query=fts_query,
            params=params,
        )

        ep_query = (
            LINEAGE_CTE_SQL
            + ",\n        "
            + ",\n        ".join(ctes)
            + f"""
        SELECT episode_id, timeline_id, step, seq, predicate, summary,
               location_id, salience, participants, witnesses, metadata, embedding
        FROM deduped_episodes
        WHERE rn = 1 {pov_filter_sql}
        {order_limit_sql};
        """
        )
        return ep_query, params

    def get_lineage_candidates(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        query: EpisodeQuery | None = None,
    ) -> list[tuple[EpisodeRecord, bytes]]:
        """Retrieves episodes visible along the lineage with step <= cutoff_step."""
        q = query if query is not None else EpisodeQuery()
        if q.episode_ids is not None and len(q.episode_ids) == 0:
            return []

        built = self._build_lineage_episodes_query(
            timeline_id=timeline_id,
            cutoff_step=cutoff_step,
            episode_ids=q.episode_ids,
            limit=q.limit,
            observer_filter=q.observer_filter,
            cue_entity_ids=q.cue_entity_ids,
            pinned_episode_ids=q.pinned_episode_ids,
            query_text=q.query_text,
        )
        if built is None:
            return []
        ep_query, params = built

        with self._session.lock:
            cursor = self._session.conn.cursor()
            cursor.execute(ep_query, params)
            ep_rows = cursor.fetchall()
            if not ep_rows:
                return []

        items: list[tuple[EpisodeRecord, bytes]] = []
        seen_ids: set[str] = set()
        for row in ep_rows:
            ep_id = row["episode_id"]
            if ep_id in seen_ids:
                continue
            seen_ids.add(ep_id)
            meta, story_time, chapter_id, scene_id, consolidated_from = _unpack_episode_metadata(
                json.loads(row["metadata"])
            )
            rec = EpisodeRecord(
                episode_id=ep_id,
                timeline_id=row["timeline_id"],
                step=row["step"],
                seq=row["seq"],
                predicate=row["predicate"],
                summary=row["summary"],
                location_id=row["location_id"],
                story_time=story_time,
                chapter_id=chapter_id,
                scene_id=scene_id,
                consolidated_from=consolidated_from,
                salience=row["salience"],
                participants=json.loads(row["participants"]),
                witnesses=json.loads(row["witnesses"]),
                metadata=meta,
            )
            items.append((rec, bytes(row["embedding"])))
        items.sort(key=lambda item: (item[0].step, item[0].seq), reverse=True)
        return items

    def get(
        self,
        timeline_id: str,
        episode_id: str,
        *,
        cutoff_step: int | None = None,
    ) -> EpisodeRecord | None:
        items = self.get_lineage_candidates(
            timeline_id,
            cutoff_step,
            EpisodeQuery(episode_ids=(episode_id,)),
        )
        return items[0][0] if items else None

    def query(
        self,
        timeline_id: str,
        *,
        cutoff_step: int | None = None,
        query: EpisodeQuery | None = None,
    ) -> list[EpisodeRecord]:
        """Structured episodic query over the unified :class:`EpisodeQuery` object.

        ``observer_filter`` is optionally pushed down to the lineage SQL; every other
        predicate is applied engine-side so alternative backends can share behavior.
        """
        q = query if query is not None else EpisodeQuery()
        all_eps = [
            ep
            for ep, _ in self.get_lineage_candidates(
                timeline_id,
                cutoff_step,
                EpisodeQuery(
                    episode_ids=q.episode_ids,
                    observer_filter=q.observer_filter,
                    cue_entity_ids=q.cue_entity_ids,
                    pinned_episode_ids=q.pinned_episode_ids,
                    query_text=q.query_text,
                    limit=q.limit,
                ),
            )
        ]
        results: list[EpisodeRecord] = []
        part_set = set(q.participants)

        for ep in all_eps:
            if ep.salience < q.min_salience:
                continue
            if q.predicate is not None and ep.predicate != q.predicate:
                continue
            if q.location_id is not None and ep.location_id != q.location_id:
                continue
            if q.step_range is not None and not (
                q.step_range[0] <= ep.step <= q.step_range[1]
            ):
                continue
            if part_set:
                ep_entities = set(ep.participants.keys()) | set(ep.witnesses)
                if q.match_all_participants:
                    if not part_set.issubset(ep_entities):
                        continue
                elif not (part_set & ep_entities):
                    continue
            results.append(ep)

        results.sort(key=lambda e: (e.step, e.seq, e.episode_id))
        return results

    def migrate_entity(
        self,
        timeline_id: str,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        dry_run: bool = False,
    ) -> int:
        """Lineage-safely migrates episode participants/witnesses/locations.

        This repository mutates **only** the ``episodes`` table. Epistemic rows are
        migrated by :meth:`SQLiteEpistemicRepo.migrate_entity`; engine orchestration
        composes both inside one transaction.
        """
        ep_items = self.get_lineage_candidates(timeline_id, step)
        ep_updates: list[tuple[EpisodeRecord, bytes]] = []

        for ep, emb_bytes in ep_items:
            ep_changed = False
            new_participants = dict(ep.participants)
            if duplicate_id in new_participants:
                dup_role = new_participants.pop(duplicate_id)
                new_participants.setdefault(canonical_id, dup_role)
                ep_changed = True

            new_witnesses: list[str] = []
            seen_w: set[str] = set()
            witnesses_changed = False
            for w in ep.witnesses:
                mapped = canonical_id if w == duplicate_id else w
                if mapped != w:
                    witnesses_changed = True
                if mapped not in seen_w:
                    seen_w.add(mapped)
                    new_witnesses.append(mapped)
            if witnesses_changed:
                ep_changed = True

            new_location = canonical_id if ep.location_id == duplicate_id else ep.location_id
            if new_location != ep.location_id:
                ep_changed = True

            if ep_changed:
                updated_ep = ep.model_copy(
                    update={
                        "participants": new_participants,
                        "witnesses": new_witnesses,
                        "location_id": new_location,
                    }
                )
                ep_updates.append((updated_ep, emb_bytes))

        if dry_run:
            return len(ep_updates)

        if ep_updates:
            with self._session.transaction():
                for updated_ep, emb_bytes in ep_updates:
                    _write_migrated_episode(
                        self._session.conn, timeline_id, updated_ep, emb_bytes
                    )
        return len(ep_updates)
