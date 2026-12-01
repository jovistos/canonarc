from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Literal

from ..models import EpisodeRecord, EpistemicUpdate
from .epistemics import canonical_observer_chain, parse_observer_chain
from .schema import LINEAGE_CTE_SQL, _pack_episode_metadata


def run_schema_migrations(conn: sqlite3.Connection) -> None:
    """Applies idempotent SQLite schema migrations to bring older databases up to SCHEMA_VERSION."""
    cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(epistemic_states)").fetchall()
    }
    if "is_deceptive" not in cols:
        conn.execute(
            "ALTER TABLE epistemic_states ADD COLUMN is_deceptive INTEGER NOT NULL DEFAULT 0"
        )
    ep_cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(episodes)").fetchall()
    }
    if "seq" not in ep_cols:
        conn.execute(
            "ALTER TABLE episodes ADD COLUMN seq INTEGER NOT NULL DEFAULT 0"
        )


def _remap_target_key(target_type: str, target_key: str, dup_id: str, canon_id: str) -> str | None:
    """Remaps duplicate_id inside an epistemic target_key; returns None if an edge collapses to a self-loop."""
    if target_type == "entity":
        return canon_id if target_key == dup_id else target_key
    if target_type == "alias":
        prefix = f"{dup_id}:"
        if target_key.startswith(prefix):
            return f"{canon_id}:{target_key[len(prefix):]}"
        return target_key
    if target_type == "edge" and "->" in target_key:
        left, tgt = target_key.rsplit("->", 1)
        if ":" in left:
            src, rel = left.split(":", 1)
            new_src = canon_id if src == dup_id else src
            new_tgt = canon_id if tgt == dup_id else tgt
            if new_src == new_tgt:
                return None
            return f"{new_src}:{rel}->{new_tgt}"
        new_src = canon_id if left == dup_id else left
        new_tgt = canon_id if tgt == dup_id else tgt
        if new_src == new_tgt:
            return None
        return f"{new_src}->{new_tgt}"
    return target_key


class _MigrationStoreMixin:
    """Lineage-safe entity merge migration helpers for voice exemplars and episodes."""

    if TYPE_CHECKING:
        conn: sqlite3.Connection
        _lock: threading.RLock

        def transaction(self) -> AbstractContextManager[None]: ...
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
        ) -> list[tuple[EpisodeRecord, bytes]]: ...

    def migrate_entity_voice_exemplars(
        self,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        timeline_id: str = "main",
        dry_run: bool = False,
    ) -> int:
        """Lineage-safely rebinds voice exemplars referencing duplicate_id to canonical_id."""
        query = (
            LINEAGE_CTE_SQL
            + """
        SELECT v.exemplar_id, v.timeline_id, v.step, v.speaker_id, v.addressee_id,
               v.text, v.source_text, v.metadata, v.quality_score, v.distinctiveness_score, v.embedding,
               l.depth
        FROM voice_exemplars v
        JOIN lineage l
          ON v.timeline_id = l.timeline_id
         AND (l.max_step IS NULL OR v.step <= l.max_step)
        WHERE v.speaker_id = :dup_id OR v.addressee_id = :dup_id
        ORDER BY l.depth ASC, v.step DESC;
        """
        )
        with self._lock:
            rows = self.conn.execute(
                query,
                {"timeline_id": timeline_id, "cutoff_step": step, "dup_id": duplicate_id},
            ).fetchall()

        seen_ids: set[str] = set()
        targets: list[sqlite3.Row] = []
        for row in rows:
            ex_id = row["exemplar_id"]
            if ex_id in seen_ids:
                continue
            seen_ids.add(ex_id)
            targets.append(row)

        if dry_run or not targets:
            return len(targets)

        with self.transaction():
            for row in targets:
                new_speaker = canonical_id if row["speaker_id"] == duplicate_id else row["speaker_id"]
                new_addressee = (
                    canonical_id if row["addressee_id"] == duplicate_id else row["addressee_id"]
                )
                if new_addressee == new_speaker:
                    new_addressee = None
                if row["timeline_id"] == timeline_id:
                    self.conn.execute(
                        """
                        UPDATE voice_exemplars
                        SET speaker_id = ?, addressee_id = ?
                        WHERE timeline_id = ? AND exemplar_id = ?
                        """,
                        (new_speaker, new_addressee, timeline_id, row["exemplar_id"]),
                    )
                else:
                    # Shadow inherited parent exemplar on child branch without mutating parent timeline
                    self.conn.execute(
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

    def migrate_entity_episodes(
        self,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int,
        timeline_id: str = "main",
        dry_run: bool = False,
    ) -> tuple[int, int]:
        """Lineage-safely migrates episode participants/witnesses/locations and epistemic_states."""
        ep_items = self.get_lineage_episodes(timeline_id, step)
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

        # Lineage-safely migrate epistemic_states and epistemic_group_members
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
        with self._lock:
            epistemic_rows = self.conn.execute(
                epistemic_query, {"timeline_id": timeline_id, "cutoff_step": step}
            ).fetchall()
            group_ids = [int(r["id"]) for r in epistemic_rows if r["scope"] == "group"]
            group_members_map: dict[int, list[str]] = {}
            if group_ids:
                placeholders = ",".join("?" for _ in group_ids)
                gm_rows = self.conn.execute(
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
            remapped_target = _remap_target_key(target_type, target_key, duplicate_id, canonical_id)
            target_changed = remapped_target != target_key

            if not (chain_has_dup or group_has_dup or target_changed):
                continue

            if scope == "chain":
                new_chain = [canonical_id if c == duplicate_id else c for c in raw_chain]
                dedup_key = (scope, canonical_observer_chain(new_chain), target_type, remapped_target or "")
            elif scope == "group":
                new_members: list[str] = []
                seen_m: set[str] = set()
                for m in raw_members:
                    mapped = canonical_id if m == duplicate_id else m
                    if mapped not in seen_m:
                        seen_m.add(mapped)
                        new_members.append(mapped)
                dedup_key = (scope, ",".join(sorted(new_members)), target_type, remapped_target or "")
            else:
                new_chain = []
                new_members = []
                dedup_key = (scope, "", target_type, remapped_target or "")

            if dedup_key in seen_migrated_keys:
                continue
            seen_migrated_keys.add(dedup_key)

            if row["status"] == "active" and remapped_target is not None:
                payload = json.loads(row["believed_payload"]) if row["believed_payload"] is not None else None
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
                epistemic_rewrites.append((upd, bytes(row["believed_embedding"]) if row["believed_embedding"] else b""))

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
            return len(ep_updates), migrated_epistemics

        if ep_updates or epistemic_rewrites or suppress_updates:
            with self.transaction():
                for updated_ep, emb_bytes in ep_updates:
                    self.conn.execute(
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
                insert_fn = getattr(self, "_insert_epistemic_updates_in_tx", None)
                if callable(insert_fn):
                    if epistemic_rewrites:
                        upds = [u for u, _ in epistemic_rewrites]
                        embs = {i: emb for i, (_, emb) in enumerate(epistemic_rewrites) if emb}
                        insert_fn(upds, step=step, timeline_id=timeline_id, embeddings=embs)
                    if suppress_updates:
                        insert_fn(suppress_updates, step=step, timeline_id=timeline_id)
        return len(ep_updates), migrated_epistemics
