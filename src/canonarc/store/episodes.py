from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, Literal

from ..models import EpisodeRecord, EpistemicUpdate, VoiceExemplar
from .epistemics import canonical_observer_chain
from .schema import (
    LINEAGE_CTE_SQL,
    _bind_in_clause,
    _build_fts_query,
    _pack_episode_metadata,
    _unpack_episode_metadata,
)


class _EpisodeStoreMixin:
    """Tier 5 voice exemplar and Tier 6 episodic ledger storage and lineage retrieval."""

    if TYPE_CHECKING:
        conn: sqlite3.Connection
        _lock: threading.RLock

        def transaction(self) -> AbstractContextManager[None]: ...
        def _insert_epistemic_updates_in_tx(
            self,
            updates: Sequence[EpistemicUpdate],
            *,
            step: int,
            timeline_id: str = "main",
            embeddings: Mapping[int, bytes] | None = None,
        ) -> list[int]: ...
        def get_known_episode_beliefs(
            self,
            timeline_id: str,
            cutoff_step: int | None,
            observer_chains: Sequence[Sequence[str]],
            *,
            pov_mode: Literal["any", "all"] = "any",
            episode_ids: Sequence[str] | None = None,
        ) -> dict[str, list[dict[str, Any]]]: ...

    # --- Tier 6: Episodic Event Ledger Storage & Retrieval ---

    def _insert_episodes_in_tx(
        self,
        episodes: Sequence[tuple[EpisodeRecord, bytes]],
        *,
        timeline_id: str = "main",
        auto_witness_epistemics: bool = True,
    ) -> list[EpisodeRecord]:
        stored: list[EpisodeRecord] = []
        max_seq_by_step: dict[int, int] = {}
        for ep, emb_bytes in episodes:
            ep_id = ep.episode_id or f"ep_{ep.step}_{uuid.uuid4().hex[:8]}"
            if ep.seq > 0:
                ep_seq = ep.seq
                if ep.step in max_seq_by_step and ep_seq > max_seq_by_step[ep.step]:
                    max_seq_by_step[ep.step] = ep_seq
            else:
                existing = self.conn.execute(
                    "SELECT seq FROM episodes WHERE timeline_id = ? AND episode_id = ?",
                    (timeline_id, ep_id),
                ).fetchone()
                if existing is not None and int(existing["seq"]) > 0:
                    ep_seq = int(existing["seq"])
                else:
                    if ep.step not in max_seq_by_step:
                        row = self.conn.execute(
                            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM episodes WHERE timeline_id = ? AND step = ?",
                            (timeline_id, ep.step),
                        ).fetchone()
                        max_seq_by_step[ep.step] = int(row["max_seq"]) if row is not None else 0
                    max_seq_by_step[ep.step] += 1
                    ep_seq = max_seq_by_step[ep.step]
            self.conn.execute(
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
            if not auto_witness_epistemics:
                continue
            direct_witnesses = sorted(
                {eid for eid in (*ep.participants.keys(), *ep.witnesses) if eid}
            )
            if len(direct_witnesses) >= 2:
                self._insert_epistemic_updates_in_tx(
                    [
                        EpistemicUpdate(
                            scope="group",
                            group_members=direct_witnesses,
                            target_type="episode",
                            target_key=ep_id,
                            status="active",
                            source="perception",
                            as_of_step=ep.step,
                        )
                    ],
                    step=ep.step,
                    timeline_id=timeline_id,
                )
            elif len(direct_witnesses) == 1:
                self._insert_epistemic_updates_in_tx(
                    [
                        EpistemicUpdate(
                            scope="chain",
                            observer_chain=direct_witnesses,
                            target_type="episode",
                            target_key=ep_id,
                            status="active",
                            source="perception",
                            as_of_step=ep.step,
                        )
                    ],
                    step=ep.step,
                    timeline_id=timeline_id,
                )
        return stored

    def insert_episodes(
        self,
        episodes: Sequence[tuple[EpisodeRecord, bytes]],
        *,
        timeline_id: str = "main",
    ) -> None:
        with self.transaction():
            self._insert_episodes_in_tx(episodes, timeline_id=timeline_id)

    def delete_episodes(
        self,
        episode_ids: Sequence[str],
        *,
        timeline_id: str = "main",
    ) -> int:
        """Deletes specific episodes and their epistemic records on a timeline (used for consolidation)."""
        ids = [eid for eid in episode_ids if eid]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self.transaction():
            c1 = self.conn.execute(
                f"DELETE FROM episodes WHERE timeline_id = ? AND episode_id IN ({placeholders})",
                (timeline_id, *ids),
            )
            c2 = self.conn.execute(
                f"DELETE FROM epistemic_states WHERE timeline_id = ? AND target_type = 'episode' AND target_key IN ({placeholders})",
                (timeline_id, *ids),
            )
            return c1.rowcount + c2.rowcount

    @staticmethod
    def _bind_in_clause(
        prefix: str, values: Sequence[str], params: dict[str, Any]
    ) -> str:
        return _bind_in_clause(prefix, values, params)

    @staticmethod
    def _build_fts_query(query_text: str, *, max_terms: int = 12) -> str:
        return _build_fts_query(query_text, max_terms=max_terms)

    def get_known_episode_ids(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        pov_entity_ids: Sequence[str],
        *,
        pov_chain: Sequence[str] | None = None,
        pov_mode: Literal["any", "all"] = "any",
        episode_ids: Sequence[str] | None = None,
    ) -> set[str]:
        """Returns the subset of episode_ids actively and truthfully known to the observer(s)."""
        if pov_chain:
            chains: list[list[str]] = [[c.strip() for c in pov_chain if c and c.strip()]]
            eff_mode: Literal["any", "all"] = "all"
        else:
            pov_list = sorted({pid for pid in pov_entity_ids if pid})
            if not pov_list:
                return set()
            chains = [[pid] for pid in pov_list]
            eff_mode = pov_mode

        beliefs_by_ep = self.get_known_episode_beliefs(
            timeline_id,
            cutoff_step,
            chains,
            pov_mode=eff_mode,
            episode_ids=episode_ids,
        )
        known: set[str] = set()
        for ep_id, beliefs in beliefs_by_ep.items():
            # Exclude deceived/overridden beliefs from true provenance knowledge,
            # while allowing non-deceptive relayed testimony summaries.
            non_deceived = [
                b for b in beliefs if not b.get("is_deceptive", False)
            ]
            if eff_mode == "all":
                if len(non_deceived) == len(chains):
                    known.add(ep_id)
            elif non_deceived:
                known.add(ep_id)
        return known

    @staticmethod
    def _build_lineage_episodes_query(
        *,
        timeline_id: str,
        cutoff_step: int | None,
        episode_id: str | None,
        episode_ids: Sequence[str] | None,
        limit: int | None,
        pov_entity_ids: Sequence[str] | None,
        pov_chain: Sequence[str] | None,
        pov_mode: Literal["any", "all"],
        cue_entity_ids: Sequence[str] | None,
        pinned_episode_ids: Sequence[str] | None,
        query_text: str,
    ) -> tuple[str, dict[str, Any]] | None:
        params: dict[str, Any] = {"timeline_id": timeline_id, "cutoff_step": cutoff_step}
        ep_where_clauses: list[str] = []
        if episode_id is not None:
            params["episode_id"] = episode_id
            ep_where_clauses.append("e.episode_id = :episode_id")
        if episode_ids is not None:
            ep_list = sorted({eid for eid in episode_ids if eid})
            if not ep_list:
                return None
            ep_in = _bind_in_clause("req_ep", ep_list, params)
            ep_where_clauses.append(f"e.episode_id IN ({ep_in})")

        ep_where_sql = ("WHERE " + " AND ".join(ep_where_clauses)) if ep_where_clauses else ""

        ctes: list[str] = []
        clean_chain = [c.strip() for c in (pov_chain or ()) if isinstance(c, str) and c.strip()]
        pov_list = sorted({pid for pid in (pov_entity_ids or ()) if pid})
        pov_filter_sql = ""

        if clean_chain:
            params["pov_chain_str"] = canonical_observer_chain(clean_chain)
            u_agents = sorted(set(clean_chain))
            params["pov_u_count"] = len(u_agents)
            u_in = _bind_in_clause("pov_u", u_agents, params)
            ctes.append(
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
        )"""
            )
            ctes.append(
                """pov_visible AS (
            SELECT episode_id
            FROM latest_epistemics
            WHERE ep_rn = 1 AND status = 'active'
        )"""
            )
            pov_filter_sql = "AND episode_id IN (SELECT episode_id FROM pov_visible)"
        elif pov_list:
            agent_values: list[str] = []
            for idx, pid in enumerate(pov_list):
                key = f"pov_{idx}"
                params[key] = pid
                agent_values.append(f"(:{key})")
            ctes.append(f"pov_agents(agent_id) AS (VALUES {', '.join(agent_values)})")
            ctes.append(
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
        )"""
            )
            if pov_mode == "all":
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
            pov_filter_sql = "AND episode_id IN (SELECT episode_id FROM pov_visible)"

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

        ctes.append(
            f"""deduped_episodes AS (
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
        )

        if limit is not None:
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
            order_limit_sql = f"ORDER BY {', '.join(order_terms)} LIMIT :ep_limit"
        else:
            order_limit_sql = "ORDER BY depth ASC, step DESC, seq DESC"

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

    def get_lineage_episodes(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        *,
        episode_id: str | None = None,
        episode_ids: Sequence[str] | None = None,
        limit: int | None = None,
        pov_entity_ids: Sequence[str] | None = None,
        pov_chain: Sequence[str] | None = None,
        pov_mode: Literal["any", "all"] = "any",
        cue_entity_ids: Sequence[str] | None = None,
        pinned_episode_ids: Sequence[str] | None = None,
        query_text: str = "",
    ) -> list[tuple[EpisodeRecord, bytes]]:
        """Retrieves episodes visible along the lineage with step <= cutoff_step."""
        if episode_ids is not None and len(episode_ids) == 0:
            return []

        built = self._build_lineage_episodes_query(
            timeline_id=timeline_id,
            cutoff_step=cutoff_step,
            episode_id=episode_id,
            episode_ids=episode_ids,
            limit=limit,
            pov_entity_ids=pov_entity_ids,
            pov_chain=pov_chain,
            pov_mode=pov_mode,
            cue_entity_ids=cue_entity_ids,
            pinned_episode_ids=pinned_episode_ids,
            query_text=query_text,
        )
        if built is None:
            return []
        ep_query, params = built

        with self._lock:
            cursor = self.conn.cursor()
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

    def get_episode(
        self,
        episode_id: str,
        *,
        timeline_id: str = "main",
        cutoff_step: int | None = None,
    ) -> EpisodeRecord | None:
        items = self.get_lineage_episodes(timeline_id, cutoff_step, episode_id=episode_id)
        return items[0][0] if items else None

    def query_episodes(
        self,
        *,
        timeline_id: str = "main",
        cutoff_step: int | None = None,
        participants: Sequence[str] = (),
        match_all_participants: bool = False,
        predicate: str | None = None,
        location_id: str | None = None,
        known_to: Sequence[str] = (),
        min_salience: float = 0.0,
        step_range: tuple[int, int] | None = None,
    ) -> list[EpisodeRecord]:
        """Structured episodic query supporting participant co-occurrence, epistemic filters, and step intervals."""
        known_list = sorted({eid for eid in known_to if eid})
        all_eps = [
            ep
            for ep, _ in self.get_lineage_episodes(
                timeline_id,
                cutoff_step,
                pov_entity_ids=known_list if known_list else None,
                pov_mode="any",
            )
        ]
        results: list[EpisodeRecord] = []
        part_set = set(participants)

        for ep in all_eps:
            if ep.salience < min_salience:
                continue
            if predicate is not None and ep.predicate != predicate:
                continue
            if location_id is not None and ep.location_id != location_id:
                continue
            if step_range is not None and not (step_range[0] <= ep.step <= step_range[1]):
                continue
            if part_set:
                ep_entities = set(ep.participants.keys()) | set(ep.witnesses)
                if match_all_participants:
                    if not part_set.issubset(ep_entities):
                        continue
                else:
                    if not (part_set & ep_entities):
                        continue
            results.append(ep)

        results.sort(key=lambda e: (e.step, e.seq, e.episode_id))
        return results

    # --- Voice Exemplars Storage ---

    def insert_voice_exemplars(
        self,
        exemplars: Sequence[tuple[VoiceExemplar, bytes]],
        *,
        timeline_id: str = "main",
    ) -> None:
        with self.transaction():
            for ex, emb_bytes in exemplars:
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO voice_exemplars
                    (exemplar_id, timeline_id, step, speaker_id, addressee_id, text, source_text, metadata, quality_score, distinctiveness_score, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ex.exemplar_id,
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

    def get_lineage_voice_exemplars(
        self,
        timeline_id: str,
        cutoff_step: int | None,
        speaker_id: str,
    ) -> list[tuple[VoiceExemplar, bytes]]:
        """Retrieves voice exemplars for speaker_id visible along the lineage with step <= cutoff_step."""
        query = (
            LINEAGE_CTE_SQL
            + """
        SELECT v.exemplar_id, v.timeline_id, v.step, v.speaker_id, v.addressee_id,
               v.text, v.source_text, v.metadata, v.quality_score, v.distinctiveness_score, v.embedding
        FROM voice_exemplars v
        JOIN lineage l
          ON v.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR v.step <= l.max_step)
        WHERE v.speaker_id = :speaker_id
        ORDER BY l.depth ASC, v.step DESC;
        """
        )
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(query, {"timeline_id": timeline_id, "cutoff_step": cutoff_step, "speaker_id": speaker_id})
            rows = cursor.fetchall()
        items: list[tuple[VoiceExemplar, bytes]] = []
        seen_ids: set[str] = set()
        for row in rows:
            ex_id = row["exemplar_id"]
            if ex_id in seen_ids:
                continue
            seen_ids.add(ex_id)
            ex = VoiceExemplar(
                exemplar_id=ex_id,
                timeline_id=row["timeline_id"],
                step=row["step"],
                speaker_id=row["speaker_id"],
                addressee_id=row["addressee_id"],
                text=row["text"],
                source_text=row["source_text"],
                metadata=json.loads(row["metadata"]),
                quality_score=row["quality_score"],
                distinctiveness_score=row["distinctiveness_score"],
            )
            items.append((ex, bytes(row["embedding"])))
        items.sort(key=lambda item: item[0].step, reverse=True)
        return items
