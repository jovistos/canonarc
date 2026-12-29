"""Sync human-editable CSV/JSON Series Bibles into the causal store."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..lexical import generate_inflections_batch
from ..models import (
    AliasRecord,
    EdgeDelta,
    EdgePatch,
    EntityDelta,
    EntityPatch,
    EntityRecord,
    GraphPatch,
)
from .models import (
    BibleImportFormat,
    BibleSyncMode,
    BibleSyncReport,
    _edge_key,
    _ParsedBible,
    infer_import_format,
)
from .parsers import _parse_csv_bible, _parse_json_bible
from .sync_diff import _diff_edges, _warn_shadowed_updates
from .sync_plan import (
    _emit_entity_sync_deltas,
    _plan_entity_syncs,
)

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


def _check_incoming_alias_collisions(parsed: _ParsedBible, report: BibleSyncReport) -> None:
    incoming_alias_owners: dict[str, list[str]] = {}
    for entry in parsed.entries:
        for al in entry.aliases:
            if al.kind == "disguise":
                continue
            incoming_alias_owners.setdefault(al.alias.strip().lower(), []).append(entry.entity.entity_id)
    for al_lower, owners in sorted(incoming_alias_owners.items()):
        unique_owners = sorted(set(owners))
        if len(unique_owners) > 1:
            report.warnings.append(
                f"Alias collision: '{al_lower}' is assigned to multiple entities ({', '.join(unique_owners)})."
            )


def _bible_sync_metadata_key(timeline_id: str, src_path: Path) -> str:
    resolved = str(src_path.resolve())
    path_digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    return f"bible_sync:{timeline_id}:{path_digest}"


def _build_sync_fingerprint(
    *,
    sha256: str,
    timeline_id: str,
    step: int,
    mode: BibleSyncMode,
    eff_format: Literal["csv", "json"],
    target_lang: str | None,
    auto_inflect: bool,
    has_inflector: bool,
    column_map: dict[str, str] | None,
    ignore_columns: Sequence[str] | None,
) -> dict[str, Any]:
    norm_col_map = (
        sorted([k.strip(), v.strip()] for k, v in column_map.items())
        if column_map
        else None
    )
    norm_ignore = (
        sorted({c.strip().lower() for c in ignore_columns if c and c.strip()})
        if ignore_columns
        else None
    )
    return {
        "sha256": sha256,
        "timeline_id": timeline_id,
        "step": step,
        "mode": mode,
        "format": eff_format,
        "target_lang": target_lang,
        "auto_inflect": auto_inflect,
        "has_inflector": has_inflector,
        "column_map": norm_col_map,
        "ignore_columns": norm_ignore,
    }


def _record_sync_metadata(
    timeline: Timeline,
    *,
    src_path: Path,
    fingerprint: dict[str, Any],
) -> None:
    payload = dict(fingerprint)
    payload["path"] = str(src_path.resolve())
    payload["synced_at"] = datetime.now(UTC).isoformat()
    timeline.metadata.set(
        _bible_sync_metadata_key(timeline.timeline_id, src_path),
        json.dumps(payload, sort_keys=True),
    )



def _sync_parsed_bible(
    timeline: Timeline,
    parsed: _ParsedBible,
    *,
    source: str,
    eff_format: BibleImportFormat,
    reason_tag: str,
    step: int = 0,
    mode: BibleSyncMode = "upsert",
    target_lang: str | None = None,
    auto_inflect: bool = True,
    batch_size: int = 25,
    dry_run: bool = False,
    content_hash: str | None = None,
    active_entities: dict[str, EntityRecord] | None = None,
    snapshot: Any | None = None,
) -> BibleSyncReport:
    """Commits an already-parsed Bible into the causal store with diff/upsert and batched inflections."""
    tl = timeline.timeline_id
    tl_info = timeline.info()

    (
        eff_active_entities,
        active_aliases_by_ent,
        active_edges,
    ) = _load_active_sync_state(timeline, step, active_entities, snapshot=snapshot)

    report = BibleSyncReport(
        source=source,
        format=eff_format,
        timeline_id=tl,
        step=step,
        mode=mode,
        dry_run=dry_run,
        content_hash=content_hash,
        warnings=list(parsed.warnings),
    )
    _check_incoming_alias_collisions(parsed, report)

    (
        planned_entries,
        incoming_entity_ids,
        pending_inflect_indices,
        pending_inflect_requests,
    ) = _plan_entity_syncs(
        timeline,
        parsed,
        eff_active_entities,
        mode=mode,
        reason_tag=reason_tag,
        target_lang=target_lang,
        auto_inflect=auto_inflect,
        dry_run=dry_run,
    )

    prefetched_forms_by_idx = _prefetch_inflections(
        timeline,
        pending_inflect_indices,
        pending_inflect_requests,
        batch_size=batch_size,
    )

    entities_to_register, entity_deltas, mutated_entity_ids = _emit_entity_sync_deltas(
        timeline,
        planned_entries,
        active_aliases_by_ent,
        prefetched_forms_by_idx,
        eff_format=eff_format,
        mode=mode,
        reason_tag=reason_tag,
        target_lang=target_lang,
        report=report,
    )

    if mode == "replace":
        _plan_replace_removals(
            eff_active_entities,
            incoming_entity_ids,
            reason_tag=reason_tag,
            report=report,
            entity_deltas=entity_deltas,
            mutated_entity_ids=mutated_entity_ids,
        )

    edge_deltas, mutated_edge_keys = _diff_edges(
        parsed, active_edges, mode=mode, reason_tag=reason_tag, report=report
    )
    _warn_shadowed_updates(
        timeline,
        step=step,
        head_step=tl_info.head_step,
        mutated_entity_ids=mutated_entity_ids,
        mutated_edge_keys=mutated_edge_keys,
        report=report,
    )

    if dry_run or not report.has_changes:
        return report

    _apply_sync_patch(
        timeline,
        step=step,
        reason_tag=reason_tag,
        entities_to_register=entities_to_register,
        entity_deltas=entity_deltas,
        edge_deltas=edge_deltas,
    )

    return report


def _load_active_sync_state(
    timeline: Timeline,
    step: int,
    active_entities: dict[str, EntityRecord] | None,
    *,
    snapshot: Any | None = None,
) -> tuple[dict[str, EntityRecord], dict[str, dict[str, AliasRecord]], dict[str, Any]]:
    snap = snapshot if snapshot is not None else timeline.snapshot(step)
    eff_active_entities = (
        active_entities
        if active_entities is not None
        else {e.entity_id: e for e in snap.entities}
    )
    active_aliases_by_ent: dict[str, dict[str, AliasRecord]] = {}
    for a in snap.aliases:
        active_aliases_by_ent.setdefault(a.entity_id, {})[a.alias.strip().lower()] = a
    active_edges = {
        _edge_key(ed.source_id, ed.target_id, ed.relation_type): ed
        for ed in snap.edges
    }
    return eff_active_entities, active_aliases_by_ent, active_edges


def _prefetch_inflections(
    timeline: Timeline,
    pending_inflect_indices: Sequence[int],
    pending_inflect_requests: Sequence[Any],
    *,
    batch_size: int,
) -> dict[int, list[str]]:
    prefetched_forms_by_idx: dict[int, list[str]] = {}
    if pending_inflect_requests and timeline.inflection_generator is not None:
        batched_forms = generate_inflections_batch(
            timeline.inflection_generator,
            pending_inflect_requests,
            batch_size=batch_size,
        )
        for idx, forms in zip(pending_inflect_indices, batched_forms):
            prefetched_forms_by_idx[idx] = forms
    return prefetched_forms_by_idx


def _plan_replace_removals(
    eff_active_entities: dict[str, EntityRecord],
    incoming_entity_ids: set[str],
    *,
    reason_tag: str,
    report: BibleSyncReport,
    entity_deltas: list[EntityDelta],
    mutated_entity_ids: list[str],
) -> None:
    for eid in sorted(eff_active_entities.keys()):
        if eid not in incoming_entity_ids:
            report.removed_entities.append(eid)
            mutated_entity_ids.append(eid)
            entity_deltas.append(EntityDelta(entity_id=eid, remove=True, reason=reason_tag))


def _apply_sync_patch(
    timeline: Timeline,
    *,
    step: int,
    reason_tag: str,
    entities_to_register: Sequence[EntityRecord],
    entity_deltas: Sequence[EntityDelta],
    edge_deltas: Sequence[EdgeDelta],
) -> None:
    merged_entities: dict[str, EntityDelta] = {}
    for ent in entities_to_register:
        merged_entities[ent.entity_id] = EntityPatch(
            entity_id=ent.entity_id,
            canonical_name=ent.canonical_name,
            kind=ent.kind,
            base_attributes=dict(ent.base_attributes),
            state=dict(ent.state),
            private_state=dict(ent.private_state),
            replace_base_attributes=True,
            replace_state=True,
            caused_by_episode_id=ent.caused_by_episode_id,
            reason=reason_tag,
        )
    for ed in entity_deltas:
        existing = merged_entities.get(ed.entity_id)
        if existing is None:
            merged_entities[ed.entity_id] = ed
        else:
            merged_entities[ed.entity_id] = existing.model_copy(
                update={
                    "add_aliases": [*existing.add_aliases, *ed.add_aliases],
                    "remove_aliases": [*existing.remove_aliases, *ed.remove_aliases],
                    "reason": ed.reason or existing.reason,
                }
            )
    if merged_entities or edge_deltas:
        patch = GraphPatch(
            entities=[
                ed if isinstance(ed, EntityPatch) else EntityPatch(**ed.model_dump())
                for ed in merged_entities.values()
            ],
            edges=[
                ed if isinstance(ed, EdgePatch) else EdgePatch(**ed.model_dump())
                for ed in edge_deltas
            ],
        )
        timeline.apply_graph_patch(step, patch, record_checkpoint=False)


def sync_bible(
    timeline: Timeline,
    path: str | Path,
    *,
    format: Literal["auto", "csv", "json"] = "auto",
    step: int = 0,
    mode: BibleSyncMode = "upsert",
    target_lang: str | None = None,
    auto_inflect: bool = True,
    batch_size: int = 25,
    dry_run: bool = False,
    column_map: dict[str, str] | None = None,
    ignore_columns: Sequence[str] | None = None,
) -> BibleSyncReport:
    """Syncs a human-editable CSV or JSON Series Bible into the causal store with diff/upsert semantics."""
    src_path = Path(path)
    eff_format = infer_import_format(src_path, format)
    encoding = "utf-8-sig" if eff_format == "csv" else "utf-8"
    raw_bytes = src_path.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    raw_text = raw_bytes.decode(encoding)

    snap = timeline.snapshot(step)
    active_entities = {e.entity_id: e for e in snap.entities}
    parsed = _parse_bible_source(
        raw_text,
        eff_format=eff_format,
        active_entities=active_entities,
        column_map=column_map,
        ignore_columns=ignore_columns,
    )

    report = _sync_parsed_bible(
        timeline,
        parsed,
        source=str(src_path),
        eff_format=eff_format,
        reason_tag=f"bible_sync:{src_path.name}",
        step=step,
        mode=mode,
        target_lang=target_lang,
        auto_inflect=auto_inflect,
        batch_size=batch_size,
        dry_run=dry_run,
        content_hash=content_hash,
        active_entities=active_entities,
        snapshot=snap,
    )

    if not dry_run:
        _record_sync_success(
            timeline,
            src_path=src_path,
            content_hash=content_hash,
            step=step,
            mode=mode,
            eff_format=eff_format,
            target_lang=target_lang,
            auto_inflect=auto_inflect,
            column_map=column_map,
            ignore_columns=ignore_columns,
        )

    return report


def _parse_bible_source(
    raw_text: str,
    *,
    eff_format: BibleImportFormat,
    active_entities: dict[str, EntityRecord],
    column_map: dict[str, str] | None,
    ignore_columns: Sequence[str] | None,
) -> _ParsedBible:
    if eff_format == "csv":
        return _parse_csv_bible(
            raw_text,
            column_map=column_map,
            ignore_columns=ignore_columns,
            existing_ids=set(active_entities.keys()),
        )
    return _parse_json_bible(raw_text, existing_ids=set(active_entities.keys()))


def _record_sync_success(
    timeline: Timeline,
    *,
    src_path: Path,
    content_hash: str,
    step: int,
    mode: BibleSyncMode,
    eff_format: BibleImportFormat,
    target_lang: str | None,
    auto_inflect: bool,
    column_map: dict[str, str] | None,
    ignore_columns: Sequence[str] | None,
) -> None:
    fingerprint = _build_sync_fingerprint(
        sha256=content_hash,
        timeline_id=timeline.timeline_id,
        step=step,
        mode=mode,
        eff_format=eff_format,
        target_lang=target_lang,
        auto_inflect=auto_inflect,
        has_inflector=timeline.inflection_generator is not None,
        column_map=column_map,
        ignore_columns=ignore_columns,
    )
    _record_sync_metadata(timeline, src_path=src_path, fingerprint=fingerprint)


def sync_bible_if_changed(
    timeline: Timeline,
    path: str | Path,
    *,
    format: Literal["auto", "csv", "json"] = "auto",
    step: int = 0,
    mode: BibleSyncMode = "upsert",
    target_lang: str | None = None,
    auto_inflect: bool = True,
    batch_size: int = 25,
    dry_run: bool = False,
    column_map: dict[str, str] | None = None,
    ignore_columns: Sequence[str] | None = None,
    force: bool = False,
) -> BibleSyncReport:
    """Change-aware wrapper around sync_bible() that short-circuits via store_metadata SHA-256.

    Note: This detects edits to the source file (and sync parameters) since the last sync;
    it does not detect out-of-band database mutations. Pass `force=True` to bypass the cache.
    """
    tl = timeline.timeline_id

    src_path = Path(path)
    eff_format = infer_import_format(src_path, format)
    raw_bytes = src_path.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    if not force:
        cached = _load_cached_sync(timeline, tl, src_path)
        if cached is not None:
            expected = _build_sync_fingerprint(
                sha256=content_hash,
                timeline_id=tl,
                step=step,
                mode=mode,
                eff_format=eff_format,
                target_lang=target_lang,
                auto_inflect=auto_inflect,
                has_inflector=timeline.inflection_generator is not None,
                column_map=column_map,
                ignore_columns=ignore_columns,
            )
            if all(cached.get(k) == v for k, v in expected.items()):
                return BibleSyncReport(
                    source=str(src_path),
                    format=eff_format,
                    timeline_id=tl,
                    step=step,
                    mode=mode,
                    dry_run=dry_run,
                    skipped=True,
                    content_hash=content_hash,
                )

    return sync_bible(
        timeline,
        src_path,
        format=eff_format,
        step=step,
        mode=mode,
        target_lang=target_lang,
        auto_inflect=auto_inflect,
        batch_size=batch_size,
        dry_run=dry_run,
        column_map=column_map,
        ignore_columns=ignore_columns,
    )


def _load_cached_sync(
    timeline: Timeline, timeline_id: str, src_path: Path
) -> dict[str, Any] | None:
    raw_cached = timeline.metadata.get(_bible_sync_metadata_key(timeline_id, src_path))
    if not raw_cached:
        return None
    try:
        cached = json.loads(raw_cached)
    except json.JSONDecodeError:
        return None
    return cached if isinstance(cached, dict) else None
