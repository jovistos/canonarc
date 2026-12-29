from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

from ...models import EpisodeRecord
from .._kernel import decode_revision_state, pack_edge_payload, unpack_edge_payload

_SQLITE_CHUNK_SIZE = 900

INSERT_GRAPH_REVISION_SQL = """
INSERT INTO graph_revisions (
    timeline_id, step, record_type, subject_key, relation_type,
    source_id, target_id, is_tombstone, valid_until_step, payload
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

INSERT_EPISTEMIC_STATE_SQL = """
INSERT INTO epistemic_states (
    timeline_id, step, scope, observer_chain, belief_order,
    target_type, target_key, status, source, representation,
    as_of_step, believed_payload, is_deceptive, believed_embedding, metadata
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def insert_graph_revision_row(
    conn: sqlite3.Connection,
    *,
    timeline_id: str,
    step: int,
    record_type: str,
    subject_key: str,
    relation_type: str | None,
    source_id: str | None,
    target_id: str | None,
    is_tombstone: int | bool,
    valid_until_step: int | None,
    payload: Mapping[str, Any] | str,
) -> None:
    payload_json = payload if isinstance(payload, str) else json.dumps(payload)
    conn.execute(
        INSERT_GRAPH_REVISION_SQL,
        (
            timeline_id,
            int(step),
            record_type,
            subject_key,
            relation_type,
            source_id,
            target_id,
            int(bool(is_tombstone)),
            int(valid_until_step) if valid_until_step is not None else None,
            payload_json,
        ),
    )


def insert_epistemic_state_row(
    conn: sqlite3.Connection,
    *,
    timeline_id: str,
    step: int,
    scope: str,
    observer_chain: str,
    belief_order: int,
    target_type: str,
    target_key: str,
    status: str,
    source: str,
    representation: str,
    as_of_step: int | None,
    believed_payload: Mapping[str, Any] | str | None,
    is_deceptive: int | bool,
    believed_embedding: bytes,
    metadata: Mapping[str, Any] | str,
    group_members: Sequence[str] = (),
) -> int:
    believed_json = (
        believed_payload
        if (believed_payload is None or isinstance(believed_payload, str))
        else json.dumps(believed_payload)
    )
    meta_json = metadata if isinstance(metadata, str) else json.dumps(metadata)
    cur = conn.execute(
        INSERT_EPISTEMIC_STATE_SQL,
        (
            timeline_id,
            int(step),
            scope,
            observer_chain,
            int(belief_order),
            target_type,
            target_key,
            status,
            source,
            representation,
            int(as_of_step) if as_of_step is not None else None,
            believed_json,
            int(bool(is_deceptive)),
            believed_embedding,
            meta_json,
        ),
    )
    new_id = int(cur.lastrowid or 0)
    if group_members:
        conn.executemany(
            "INSERT OR IGNORE INTO epistemic_group_members (epistemic_id, entity_id) VALUES (?, ?)",
            [(new_id, member_id) for member_id in group_members],
        )
    return new_id


def pack_episode_metadata(ep: EpisodeRecord) -> dict[str, Any]:
    """Serializes optional narrative-time and consolidation attributes into episode metadata."""
    meta = dict(ep.metadata)
    if ep.story_time is not None:
        meta["_story_time"] = ep.story_time
    if ep.chapter_id is not None:
        meta["_chapter_id"] = ep.chapter_id
    if ep.scene_id is not None:
        meta["_scene_id"] = ep.scene_id
    if ep.consolidated_from:
        meta["_consolidated_from"] = list(ep.consolidated_from)
    return meta


def unpack_episode_metadata(
    raw_meta: Mapping[str, Any],
) -> tuple[dict[str, Any], int | float | str | None, str | None, str | None, list[str]]:
    """Extracts narrative-time and consolidation fields from stored episode metadata."""
    meta = dict(raw_meta)
    story_time = meta.pop("_story_time", None)
    chapter_id = meta.pop("_chapter_id", None)
    scene_id = meta.pop("_scene_id", None)
    consolidated_from = meta.pop("_consolidated_from", None) or []
    return meta, story_time, chapter_id, scene_id, list(consolidated_from)


def fetch_group_members_map(
    conn: sqlite3.Connection,
    group_ids: Sequence[int],
) -> dict[int, list[str]]:
    """Hydrates ``epistemic_group_members`` in safe parameter-bounded chunks."""
    if not group_ids:
        return {}
    group_members_map: dict[int, list[str]] = {}
    unique_ids = [int(gid) for gid in dict.fromkeys(group_ids)]
    for offset in range(0, len(unique_ids), _SQLITE_CHUNK_SIZE):
        chunk = unique_ids[offset : offset + _SQLITE_CHUNK_SIZE]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT epistemic_id, entity_id FROM epistemic_group_members WHERE epistemic_id IN ({placeholders})",
            chunk,
        ).fetchall()
        for row in rows:
            group_members_map.setdefault(int(row["epistemic_id"]), []).append(
                str(row["entity_id"])
            )
    return group_members_map


__all__ = [
    "INSERT_EPISTEMIC_STATE_SQL",
    "INSERT_GRAPH_REVISION_SQL",
    "decode_revision_state",
    "fetch_group_members_map",
    "insert_epistemic_state_row",
    "insert_graph_revision_row",
    "pack_edge_payload",
    "pack_episode_metadata",
    "unpack_edge_payload",
    "unpack_episode_metadata",
]
