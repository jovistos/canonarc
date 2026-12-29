from __future__ import annotations

import copy
import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ...models import CommitmentRecord, EpisodeRecord, StepCheckpoint, VoiceExemplar
from .._kernel import KernelBelief, KernelGraphRev, TimelineBucket
from ._timeline_snapshots import (
    snapshot_has_invalidation_triggers,
    write_snapshot_checkpoints,
    write_snapshot_commitments,
    write_snapshot_episodes,
    write_snapshot_epistemics,
    write_snapshot_graph_revisions,
)
from .checkpoints import SQLiteCheckpointRepo
from .codec import insert_epistemic_state_row, insert_graph_revision_row
from .commitments import SQLiteCommitmentRepo
from .episodes import SQLiteEpisodeRepo
from .session import SQLiteSession
from .voice import SQLiteVoiceRepo


def backup_sqlite_connection(conn: sqlite3.Connection, target_path: str | Path) -> Path:
    """Atomically backs up an active SQLite connection to ``target_path``."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    dest = sqlite3.connect(str(target))
    try:
        conn.backup(dest)
    finally:
        dest.close()
    return target


def write_raw_dump_to_sqlite(
    target_path: str | Path,
    raw: Mapping[str, Any],
) -> Path:
    """Materializes an ``InMemoryBackend.dump_raw()`` dictionary into a SQLite database."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    session = SQLiteSession(target)
    episodes_repo = SQLiteEpisodeRepo(session)
    voice_repo = SQLiteVoiceRepo(session)
    commitments_repo = SQLiteCommitmentRepo(session)
    checkpoints_repo = SQLiteCheckpointRepo(session)
    try:
        with session.transaction():
            conn = session.conn
            for key, val in raw["metadata"].items():
                conn.execute(
                    "INSERT OR REPLACE INTO store_metadata (key, value) VALUES (?, ?)",
                    (key, val),
                )
            for tl in raw["timelines"]:
                tid = tl["timeline_id"]
                if tid != "main":
                    conn.execute(
                        "INSERT INTO timelines (timeline_id, parent_id, fork_step, metadata) "
                        "VALUES (?, ?, ?, ?)",
                        (
                            tid,
                            tl["parent_id"],
                            tl["fork_step"],
                            json.dumps(tl["metadata"]),
                        ),
                    )
                else:
                    conn.execute(
                        "UPDATE timelines SET metadata = ? WHERE timeline_id = 'main'",
                        (json.dumps(tl["metadata"]),),
                    )
                for rev in tl["revisions"]:
                    insert_graph_revision_row(
                        conn,
                        timeline_id=tid,
                        step=rev["step"],
                        record_type=rev["record_type"],
                        subject_key=rev["subject_key"],
                        relation_type=rev["relation_type"],
                        source_id=rev["source_id"],
                        target_id=rev["target_id"],
                        is_tombstone=rev["is_tombstone"],
                        valid_until_step=rev["valid_until_step"],
                        payload=rev["payload"],
                    )
                if tl["episodes"]:
                    episodes_repo.insert(tid, tl["episodes"])
                for epi in tl["epistemics"]:
                    insert_epistemic_state_row(
                        conn,
                        timeline_id=tid,
                        step=epi["step"],
                        scope=epi["scope"],
                        observer_chain=epi["observer_chain"],
                        belief_order=epi["belief_order"],
                        target_type=epi["target_type"],
                        target_key=epi["target_key"],
                        status=epi["status"],
                        source=epi["source"],
                        representation=epi["representation"],
                        as_of_step=epi["as_of_step"],
                        believed_payload=epi["believed_payload"],
                        is_deceptive=epi["is_deceptive"],
                        believed_embedding=epi["believed_embedding"],
                        metadata=epi["metadata"],
                        group_members=epi["group_members"],
                    )
                if tl["voice"]:
                    voice_repo.insert(tid, tl["voice"])
                if tl["commitments"]:
                    commitments_repo.record(tid, tl["commitments"])
                for cp in tl["checkpoints"]:
                    checkpoints_repo.record(
                        tid,
                        cp.step,
                        content_hash=cp.content_hash,
                        metadata=cp.metadata,
                    )
    finally:
        session.close()
    return target


def _mem_rev_to_snapshot_dict(rev: KernelGraphRev) -> dict[str, Any]:
    payload_obj = copy.deepcopy(rev.payload)
    payload_obj.pop("_revision_count_offset", None)
    payload_obj.pop("_first_seen_step", None)
    return {
        "step": int(rev.step),
        "record_type": str(rev.record_type),
        "subject_key": str(rev.subject_key),
        "relation_type": rev.relation_type,
        "source_id": rev.source_id,
        "target_id": rev.target_id,
        "is_tombstone": int(rev.is_tombstone),
        "valid_until_step": rev.valid_until_step,
        "payload": payload_obj,
    }


def _collect_memory_watermark_revisions(
    lineage: Sequence[tuple[TimelineBucket, int | None, int]],
    at_step: int,
    epistemic_rows: Sequence[tuple[dict[str, Any], list[str]]],
    active_revs: Sequence[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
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

    def _latest_rev(rtype: str, skey: str, cap: int) -> KernelGraphRev | None:
        best: tuple[int, KernelGraphRev] | None = None
        for bucket, max_step, depth in lineage:
            rev_list = bucket.revisions.get((rtype, skey))
            if not rev_list:
                continue
            eff_max = cap if max_step is None else min(cap, max_step)
            for rev in rev_list:
                if rev.step > eff_max:
                    continue
                rank = (depth, -rev.step, -rev.revision_id)
                if best is None or rank < (best[0], -best[1].step, -best[1].revision_id):
                    best = (depth, rev)
        return best[1] if best is not None else None

    extra_by_subject: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for rtype, skey, wm_step in sorted(wm_targets):
        rev = _latest_rev(rtype, skey, wm_step)
        if rev is None or (rtype, skey, int(rev.step)) in exported_steps:
            continue
        subj_bucket = extra_by_subject.setdefault((rtype, skey), {})
        if int(rev.step) not in subj_bucket:
            subj_bucket[int(rev.step)] = _mem_rev_to_snapshot_dict(rev)
        if (rtype, skey) not in active_subjects and not rev.is_tombstone:
            latest_rev = _latest_rev(rtype, skey, at_step)
            if latest_rev is not None and int(latest_rev.step) not in subj_bucket:
                subj_bucket[int(latest_rev.step)] = _mem_rev_to_snapshot_dict(
                    latest_rev
                )

    return {
        subj: [bucket[s] for s in sorted(bucket)]
        for subj, bucket in extra_by_subject.items()
    }


def export_memory_snapshot_to_sqlite(
    target_path: str | Path,
    *,
    at_step: int,
    lineage: Sequence[tuple[TimelineBucket, int | None, int]],
    active_revs: Sequence[dict[str, Any]],
    lineage_commitments: Sequence[CommitmentRecord],
) -> Path:
    """Flattens an in-memory timeline lineage at ``at_step`` into a standalone SQLite DB."""
    path = Path(target_path)
    if path.exists():
        path.unlink()

    ep_winners: dict[str, tuple[int, EpisodeRecord, bytes]] = {}
    for bucket, max_step, depth in lineage:
        for eid, (rec, emb) in bucket.episodes.items():
            if max_step is not None and rec.step > max_step:
                continue
            prev = ep_winners.get(eid)
            rank = (depth, -rec.step, -rec.seq)
            if prev is None or rank < (prev[0], -prev[1].step, -prev[1].seq):
                ep_winners[eid] = (depth, rec, emb)
    lineage_episodes = [(rec, emb) for _, rec, emb in ep_winners.values()]

    cp_winners: dict[int, StepCheckpoint] = {}
    for bucket, max_step, _ in lineage:
        for s, cp in bucket.checkpoints.items():
            if max_step is not None and s > max_step:
                continue
            cp_winners.setdefault(s, cp)
    lineage_checkpoints = [cp_winners[s] for s in sorted(cp_winners)]

    epi_candidates: list[tuple[int, KernelBelief]] = []
    for bucket, max_step, depth in lineage:
        for epi in bucket.epistemics:
            if max_step is not None and epi.step > max_step:
                continue
            epi_candidates.append((depth, epi))
    epi_candidates.sort(key=lambda pair: (pair[1].step, -pair[0], pair[1].id))
    epistemic_rows: list[tuple[dict[str, Any], list[str]]] = [
        (
            {
                "step": epi.step,
                "scope": epi.scope,
                "observer_chain": epi.observer_chain,
                "belief_order": epi.belief_order,
                "target_type": epi.target_type,
                "target_key": epi.target_key,
                "status": epi.status,
                "source": epi.source,
                "representation": epi.representation,
                "as_of_step": epi.as_of_step,
                "believed_payload": (
                    json.dumps(epi.believed_payload)
                    if epi.believed_payload is not None
                    else None
                ),
                "is_deceptive": int(epi.is_deceptive),
                "believed_embedding": epi.believed_embedding,
                "metadata": json.dumps(epi.metadata),
            },
            sorted(epi.group_members),
        )
        for _, epi in epi_candidates
    ]

    lineage_exemplars: list[tuple[VoiceExemplar, bytes]] = []
    seen_exemplar_ids: set[str] = set()
    for bucket, max_step, _ in lineage:
        for ex_id, (ex, emb) in sorted(
            bucket.voice.items(), key=lambda item: item[1][0].step, reverse=True
        ):
            if max_step is not None and ex.step > max_step:
                continue
            if ex_id in seen_exemplar_ids:
                continue
            seen_exemplar_ids.add(ex_id)
            lineage_exemplars.append(
                (ex.model_copy(update={"timeline_id": "main"}), emb)
            )

    extra_watermark_revs = _collect_memory_watermark_revisions(
        lineage, at_step, epistemic_rows, active_revs
    )

    export_store = SQLiteSession(path)
    try:
        with export_store.conn:
            write_snapshot_graph_revisions(
                export_store.conn,
                active_revs,
                extra_revs_by_subject=extra_watermark_revs,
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
    finally:
        export_store.close()
    return path
