from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

from ...models import CommitmentRecord, EpisodeRecord, StepCheckpoint, VoiceExemplar
from .codec import (
    fetch_group_members_map,
    insert_epistemic_state_row,
    insert_graph_revision_row,
)
from .codec import pack_episode_metadata as _pack_episode_metadata
from .schema import LINEAGE_CTE_SQL


def _snapshot_epistemic_entries(
    conn: sqlite3.Connection,
    timeline_id: str,
    at_step: int,
) -> list[tuple[sqlite3.Row, list[str]]]:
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
    epistemic_rows = conn.execute(
        epistemic_query, {"timeline_id": timeline_id, "cutoff_step": at_step}
    ).fetchall()

    group_ids = [int(r["id"]) for r in epistemic_rows if r["scope"] == "group"]
    group_members_map = fetch_group_members_map(conn, group_ids)
    return [(row, group_members_map.get(int(row["id"]), [])) for row in epistemic_rows]


def _snapshot_voice_exemplars(
    conn: sqlite3.Connection,
    timeline_id: str,
    at_step: int,
) -> list[tuple[VoiceExemplar, bytes]]:
    voice_query = (
        LINEAGE_CTE_SQL
        + """
        , ranked AS (
            SELECT v.exemplar_id, v.step, v.speaker_id, v.addressee_id,
                   v.text, v.source_text, v.metadata, v.quality_score, v.distinctiveness_score, v.embedding,
                   ROW_NUMBER() OVER (
                       PARTITION BY v.exemplar_id
                       ORDER BY l.depth ASC, v.step DESC
                   ) AS rn
            FROM voice_exemplars v
            JOIN lineage l
              ON v.timeline_id = l.timeline_id
             AND (l.max_step IS NULL OR v.step <= l.max_step)
        )
        SELECT exemplar_id, step, speaker_id, addressee_id,
               text, source_text, metadata, quality_score, distinctiveness_score, embedding
        FROM ranked
        WHERE rn = 1
        ORDER BY step DESC;
        """
    )
    voice_rows = conn.execute(
        voice_query, {"timeline_id": timeline_id, "cutoff_step": at_step}
    ).fetchall()

    return [
        (
            VoiceExemplar(
                exemplar_id=row["exemplar_id"],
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
        for row in voice_rows
    ]


def collect_snapshot_epistemics_and_voice(
    conn: sqlite3.Connection,
    timeline_id: str,
    at_step: int,
) -> tuple[list[tuple[sqlite3.Row, list[str]]], list[tuple[VoiceExemplar, bytes]]]:
    epistemic_entries = _snapshot_epistemic_entries(conn, timeline_id, at_step)
    lineage_exemplars = _snapshot_voice_exemplars(conn, timeline_id, at_step)
    return epistemic_entries, lineage_exemplars


def _exported_graph_steps(
    active_revs: Sequence[dict[str, Any]],
) -> tuple[set[tuple[str, str, int]], set[tuple[str, str]]]:
    exported_steps: set[tuple[str, str, int]] = set()
    active_subjects: set[tuple[str, str]] = set()
    for r in active_revs:
        key = (str(r["record_type"]), str(r["subject_key"]))
        active_subjects.add(key)
        exported_steps.add((key[0], key[1], int(r["valid_from_step"])))
        if r.get("prior_payload") is not None and r.get("prior_step") is not None:
            exported_steps.add((key[0], key[1], int(r["prior_step"])))
    return exported_steps, active_subjects


def _watermark_targets(
    epistemic_rows: Sequence[tuple[sqlite3.Row, list[str]]],
    at_step: int,
) -> set[tuple[str, str, int]]:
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
    return wm_targets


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
        "valid_until_step": rev_row["valid_until_step"],
        "payload": payload_obj,
    }


def _fetch_watermark_rev(
    conn: sqlite3.Connection,
    rev_query: str,
    timeline_id: str,
    at_step: int,
    rtype: str,
    skey: str,
    wm_step: int,
) -> sqlite3.Row | None:
    return conn.execute(
        rev_query,
        {
            "timeline_id": timeline_id,
            "cutoff_step": at_step,
            "record_type": rtype,
            "subject_key": skey,
            "wm_step": wm_step,
        },
    ).fetchone()


def collect_snapshot_watermark_revisions(
    conn: sqlite3.Connection,
    timeline_id: str,
    at_step: int,
    epistemic_rows: Sequence[tuple[sqlite3.Row, list[str]]],
    active_revs: Sequence[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Collects historical graph_revisions needed to preserve stale epistemic watermarks."""
    exported_steps, active_subjects = _exported_graph_steps(active_revs)
    wm_targets = _watermark_targets(epistemic_rows, at_step)
    if not wm_targets:
        return {}

    rev_query = (
        LINEAGE_CTE_SQL
        + """
        SELECT r.step, r.record_type, r.subject_key, r.relation_type,
               r.source_id, r.target_id, r.is_tombstone, r.valid_until_step, r.payload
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
    for rtype, skey, wm_step in sorted(wm_targets):
        rev_row = _fetch_watermark_rev(
            conn, rev_query, timeline_id, at_step, rtype, skey, wm_step
        )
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
            latest_row = _fetch_watermark_rev(
                conn, rev_query, timeline_id, at_step, rtype, skey, at_step
            )
            if latest_row:
                latest_step = int(latest_row["step"])
                if latest_step not in subj_bucket:
                    subj_bucket[latest_step] = _row_to_rev(latest_row)

    return {
        subj: [bucket[s] for s in sorted(bucket)]
        for subj, bucket in extra_by_subject.items()
    }


def _active_revision_write_rows(
    r: dict[str, Any],
    extras: Sequence[dict[str, Any]],
) -> list[tuple[int, int, tuple[Any, ...]]]:
    has_prior = r.get("prior_payload") is not None and r.get("prior_step") is not None
    exported_rows = len(extras) + (2 if has_prior else 1)
    rev_offset = max(0, int(r.get("revision_count", 1)) - exported_rows)
    payload_to_export = dict(r["payload"])
    orig_first_seen = r.get("first_seen_step")
    candidate_steps = [int(r["valid_from_step"])]
    if has_prior:
        candidate_steps.append(int(r["prior_step"]))
    candidate_steps.extend(int(ex["step"]) for ex in extras)
    min_exported_step = min(candidate_steps)
    markers: dict[str, int] = {}
    if rev_offset > 0:
        markers["_revision_count_offset"] = rev_offset
    if orig_first_seen is not None and int(orig_first_seen) < int(min_exported_step):
        markers["_first_seen_step"] = int(orig_first_seen)

    # Place continuity markers on the earliest exported row so a same-step overwrite
    # at valid_from_step / at_step cannot drop _revision_count_offset or _first_seen_step.
    prior_payload_to_export = dict(r["prior_payload"]) if has_prior else None
    extras_to_export = [dict(ex) for ex in extras]
    if markers:
        if has_prior and prior_payload_to_export is not None:
            prior_payload_to_export.update(markers)
        elif extras_to_export:
            ex_payload = dict(extras_to_export[0]["payload"])
            ex_payload.update(markers)
            extras_to_export[0]["payload"] = ex_payload
        else:
            payload_to_export.update(markers)

    rows_to_write: list[tuple[int, int, tuple[Any, ...]]] = []
    for ex in extras_to_export:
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
                    ex.get("valid_until_step"),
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
                    None,
                    json.dumps(prior_payload_to_export),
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
                r.get("valid_until_step"),
                json.dumps(payload_to_export),
            ),
        )
    )
    rows_to_write.sort(key=lambda item: (item[0], item[1]))
    return rows_to_write


def _orphan_revision_params(ex: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(ex["step"]),
        ex["record_type"],
        ex["subject_key"],
        ex.get("relation_type"),
        ex["source_id"],
        ex["target_id"],
        int(ex["is_tombstone"]),
        ex.get("valid_until_step"),
        json.dumps(ex["payload"]),
    )


def write_snapshot_graph_revisions(
    conn: sqlite3.Connection,
    active_revs: Sequence[dict[str, Any]],
    extra_revs_by_subject: Mapping[tuple[str, str], Sequence[dict[str, Any]]] | None = None,
) -> None:
    extra_map = extra_revs_by_subject or {}
    active_subjects: set[tuple[str, str]] = set()
    for r in active_revs:
        subj_key = (str(r["record_type"]), str(r["subject_key"]))
        active_subjects.add(subj_key)
        extras = list(extra_map.get(subj_key, ()))
        for _, _, params in _active_revision_write_rows(r, extras):
            insert_graph_revision_row(
                conn,
                timeline_id="main",
                step=params[0],
                record_type=params[1],
                subject_key=params[2],
                relation_type=params[3],
                source_id=params[4],
                target_id=params[5],
                is_tombstone=params[6],
                valid_until_step=params[7],
                payload=params[8],
            )

    # Write watermarked revisions (and their tombstones) for subjects not active at at_step
    for subj_key, orphan_extras in extra_map.items():
        if subj_key in active_subjects:
            continue
        for ex in sorted(orphan_extras, key=lambda item: int(item["step"])):
            params = _orphan_revision_params(ex)
            insert_graph_revision_row(
                conn,
                timeline_id="main",
                step=params[0],
                record_type=params[1],
                subject_key=params[2],
                relation_type=params[3],
                source_id=params[4],
                target_id=params[5],
                is_tombstone=params[6],
                valid_until_step=params[7],
                payload=params[8],
            )


def write_snapshot_episodes(
    conn: sqlite3.Connection,
    lineage_episodes: Sequence[tuple[EpisodeRecord, bytes]],
) -> None:
    for ep, emb_bytes in lineage_episodes:
        conn.execute(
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


def snapshot_has_invalidation_triggers(
    active_revs: Sequence[dict[str, Any]],
    commitments: Sequence[CommitmentRecord],
) -> bool:
    """Returns True if any exported active record declares invalidated_by_predicates."""
    for rev in active_revs:
        payload = rev.get("payload")
        if isinstance(payload, Mapping) and payload.get("_invalidated_by_predicates"):
            return True
    return any(bool(rec.invalidated_by_predicates) for rec in commitments)


def write_snapshot_epistemics(
    conn: sqlite3.Connection,
    epistemic_rows: Sequence[tuple[sqlite3.Row | Mapping[str, Any], list[str]]],
) -> None:
    for row, members in epistemic_rows:
        insert_epistemic_state_row(
            conn,
            timeline_id="main",
            step=row["step"],
            scope=row["scope"],
            observer_chain=row["observer_chain"],
            belief_order=row["belief_order"],
            target_type=row["target_type"],
            target_key=row["target_key"],
            status=row["status"],
            source=row["source"],
            representation=row["representation"],
            as_of_step=row["as_of_step"],
            believed_payload=row["believed_payload"],
            is_deceptive=row["is_deceptive"],
            believed_embedding=row["believed_embedding"],
            metadata=row["metadata"],
            group_members=members,
        )


def write_snapshot_checkpoints(
    conn: sqlite3.Connection,
    lineage_checkpoints: Sequence[StepCheckpoint],
) -> None:
    for cp in lineage_checkpoints:
        conn.execute(
            """
            INSERT OR REPLACE INTO step_checkpoints (timeline_id, step, content_hash, metadata_json)
            VALUES ('main', ?, ?, ?)
            """,
            (cp.step, cp.content_hash, json.dumps(cp.metadata)),
        )


def write_snapshot_commitments(
    conn: sqlite3.Connection,
    commitments: Sequence[CommitmentRecord],
) -> None:
    for rec in commitments:
        conn.execute(
            """
            INSERT OR REPLACE INTO commitments (
                commitment_id, timeline_id, step, actor_id, predicate, polarity,
                target_ids, addressee_ids, scope, condition_text, valid_until_step,
                invalidated_by_predicates, status, episode_id, metadata
            )
            VALUES (?, 'main', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.commitment_id,
                int(rec.step),
                rec.actor_id,
                rec.predicate,
                rec.polarity,
                json.dumps(list(rec.target_ids)),
                json.dumps(list(rec.addressee_ids)),
                rec.scope,
                rec.condition_text,
                int(rec.valid_until_step) if rec.valid_until_step is not None else None,
                json.dumps(list(rec.invalidated_by_predicates)),
                rec.status,
                rec.episode_id,
                json.dumps(dict(rec.metadata)),
            ),
        )
