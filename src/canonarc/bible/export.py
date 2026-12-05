from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..models import AliasRecord, DirectedEdgeRecord, EntityRecord
from .models import (
    _CSV_CORE_COLS,
    _CSV_PROVENANCE_COLS,
    _CSV_READONLY_COLS,
    _CSV_RESERVED_COLS,
    _CSV_STANDARD_ATTR_COLS,
    _KIND_HEADINGS,
    _PROVENANCE_METADATA_KEYS,
    BIBLE_SCHEMA_VERSION,
    BibleExportFormat,
    BibleExportResult,
    _escape_md_cell,
    _serialize_csv_value,
    infer_export_format,
)

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


def _resolve_entity_provenance(
    timeline: Timeline,
    *,
    at_step: int,
    entities: Sequence[EntityRecord],
) -> dict[str, tuple[int | None, str | None]]:
    """Bulk-resolves (first_seen_step, first_seen_source) for entities without N+1 queries."""
    if not entities:
        return {}

    step_source_map: dict[int, str] = {}
    for cp in timeline.checkpoints.list_all(cutoff_step=at_step):
        meta = cp.metadata or {}
        for key in _PROVENANCE_METADATA_KEYS:
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                step_source_map[cp.step] = val.strip()
                break

    needs_episode_fallback = any(
        (e.first_seen_step if e.first_seen_step is not None else e.valid_from_step)
        not in step_source_map
        for e in entities
    )
    ep_chapter_by_id: dict[str, str] = {}
    ep_chapter_by_step: dict[int, str] = {}
    if needs_episode_fallback:
        for ep in timeline.snapshot(at_step, include_episodes=True).episodes:
            if ep.chapter_id and ep.chapter_id.strip():
                ch = ep.chapter_id.strip()
                if ep.episode_id:
                    ep_chapter_by_id[ep.episode_id] = ch
                ep_chapter_by_step.setdefault(ep.step, ch)

    provenance: dict[str, tuple[int | None, str | None]] = {}
    for e in entities:
        first_step = e.first_seen_step if e.first_seen_step is not None else e.valid_from_step
        source: str | None = step_source_map.get(first_step) if first_step is not None else None
        if source is None and e.caused_by_episode_id:
            source = ep_chapter_by_id.get(e.caused_by_episode_id)
        if source is None and first_step is not None:
            source = ep_chapter_by_step.get(first_step)
        provenance[e.entity_id] = (first_step, source)
    return provenance


def _select_export_entities(
    snapshot: Any, kinds: Sequence[str] | None
) -> tuple[list[EntityRecord], set[str] | None]:
    entities = list(snapshot.entities)
    kind_filter = {k.strip().lower() for k in kinds if k.strip()} if kinds else None
    if kind_filter is not None:
        entities = [e for e in entities if e.kind.lower() in kind_filter]
    entities.sort(key=lambda e: (e.kind.lower(), e.entity_id))
    return entities, kind_filter


def _collect_export_aliases(
    snapshot: Any,
    entities: Sequence[EntityRecord],
    *,
    include_aliases: bool,
    include_inflections: bool,
    lang: str | None,
) -> tuple[dict[str, list[AliasRecord]], int]:
    kept_entity_ids = {e.entity_id for e in entities}
    aliases_by_entity: dict[str, list[AliasRecord]] = {e.entity_id: [] for e in entities}
    total_aliases = 0
    if not include_aliases:
        return aliases_by_entity, total_aliases

    lang_filter = lang.strip().lower() if lang and lang.strip() else None
    for a in list(snapshot.aliases):
        if a.entity_id not in kept_entity_ids:
            continue
        if not include_inflections and a.kind == "inflection":
            continue
        if lang_filter is not None and (a.lang or "").lower() != lang_filter:
            continue
        aliases_by_entity[a.entity_id].append(a)
    for al_list in aliases_by_entity.values():
        al_list.sort(key=lambda a: (a.alias.lower(), a.kind, a.lang or ""))
        total_aliases += len(al_list)
    return aliases_by_entity, total_aliases


def _collect_export_edges(
    snapshot: Any,
    kept_entity_ids: set[str],
    *,
    include_edges: bool,
    format: BibleExportFormat,
    kind_filter: set[str] | None,
) -> list[DirectedEdgeRecord]:
    if not (include_edges and format in ("json", "md")):
        return []
    raw_edges = list(snapshot.edges)
    if kind_filter is not None:
        edges = [
            ed
            for ed in raw_edges
            if ed.source_id in kept_entity_ids and ed.target_id in kept_entity_ids
        ]
    else:
        edges = list(raw_edges)
    edges.sort(key=lambda ed: (ed.source_id, ed.relation_type, ed.target_id))
    return edges


def render_bible(
    timeline: Timeline,
    *,
    format: BibleExportFormat,
    at_step: int | None = None,
    kinds: Sequence[str] | None = None,
    include_state: bool = False,
    include_edges: bool | None = None,
    include_aliases: bool = True,
    include_inflections: bool | None = None,
    include_provenance: bool = False,
    lang: str | None = None,
) -> tuple[str, BibleExportResult]:
    """Renders the active world Bible at `(timeline.timeline_id, at_step)` into CSV, JSON, or Markdown."""
    eff_include_edges = (
        timeline.policy.graph.has_tier(2) if include_edges is None else include_edges
    )
    eff_include_inflections = (
        (format == "json") if include_inflections is None else include_inflections
    )
    tl = timeline.timeline_id
    tl_info = timeline.info()
    eff_step = tl_info.head_step if at_step is None else at_step

    snapshot = timeline.snapshot(eff_step, include_edges=eff_include_edges)
    entities, kind_filter = _select_export_entities(snapshot, kinds)
    kept_entity_ids = {e.entity_id for e in entities}

    aliases_by_entity, total_aliases = _collect_export_aliases(
        snapshot,
        entities,
        include_aliases=include_aliases,
        include_inflections=eff_include_inflections,
        lang=lang,
    )
    edges = _collect_export_edges(
        snapshot,
        kept_entity_ids,
        include_edges=eff_include_edges,
        format=format,
        kind_filter=kind_filter,
    )

    provenance_by_entity: dict[str, tuple[int | None, str | None]] = (
        _resolve_entity_provenance(
            timeline,
            at_step=eff_step,
            entities=entities,
        )
        if include_provenance
        else {}
    )

    if format == "json":
        content = _render_json(
            timeline_id=tl,
            at_step=eff_step,
            entities=entities,
            aliases_by_entity=aliases_by_entity,
            edges=edges,
            include_state=include_state,
            include_aliases=include_aliases,
            include_edges=eff_include_edges,
            include_provenance=include_provenance,
            provenance_by_entity=provenance_by_entity,
        )
    elif format == "csv":
        content = _render_csv(
            entities=entities,
            aliases_by_entity=aliases_by_entity,
            include_state=include_state,
            include_provenance=include_provenance,
            provenance_by_entity=provenance_by_entity,
        )
    elif format == "md":
        content = _render_markdown(
            timeline_id=tl,
            at_step=eff_step,
            entities=entities,
            aliases_by_entity=aliases_by_entity,
            edges=edges,
            include_state=include_state,
            include_aliases=include_aliases,
            include_edges=eff_include_edges,
            include_provenance=include_provenance,
            provenance_by_entity=provenance_by_entity,
        )
    else:
        raise ValueError(f"Unsupported export format: {format!r}")

    result = BibleExportResult(
        path=None,
        format=format,
        timeline_id=tl,
        at_step=eff_step,
        entity_count=len(entities),
        alias_count=total_aliases,
        edge_count=len(edges),
    )
    return content, result


def _render_json(
    *,
    timeline_id: str,
    at_step: int,
    entities: Sequence[EntityRecord],
    aliases_by_entity: dict[str, list[AliasRecord]],
    edges: Sequence[DirectedEdgeRecord],
    include_state: bool,
    include_aliases: bool,
    include_edges: bool,
    include_provenance: bool = False,
    provenance_by_entity: dict[str, tuple[int | None, str | None]] | None = None,
) -> str:
    ent_payloads: list[dict[str, Any]] = []
    prov_map = provenance_by_entity or {}
    for e in entities:
        item: dict[str, Any] = {
            "entity_id": e.entity_id,
            "kind": e.kind,
            "canonical_name": e.canonical_name,
            "base_attributes": dict(e.base_attributes),
        }
        if include_state:
            item["state"] = dict(e.state)
            if e.private_state:
                item["private_state"] = dict(e.private_state)
        if include_aliases:
            item["aliases"] = [
                {
                    k: v
                    for k, v in {
                        "alias": a.alias,
                        "kind": a.kind,
                        "lang": a.lang,
                        "persona_name": a.persona_name,
                    }.items()
                    if v is not None
                }
                for a in aliases_by_entity.get(e.entity_id, ())
            ]
        if include_provenance:
            first_step, first_source = prov_map.get(
                e.entity_id,
                (e.first_seen_step if e.first_seen_step is not None else e.valid_from_step, None),
            )
            item["provenance"] = {
                "first_seen_step": first_step,
                "first_seen_source": first_source,
                "valid_from_step": e.valid_from_step,
            }
        ent_payloads.append(item)

    doc: dict[str, Any] = {
        "schema_version": BIBLE_SCHEMA_VERSION,
        "timeline_id": timeline_id,
        "at_step": at_step,
        "entities": ent_payloads,
    }
    if include_edges:
        doc["edges"] = [
            {
                "source_id": ed.source_id,
                "target_id": ed.target_id,
                "relation_type": ed.relation_type,
                "state": dict(ed.state),
            }
            for ed in edges
        ]
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def _render_csv(
    *,
    entities: Sequence[EntityRecord],
    aliases_by_entity: dict[str, list[AliasRecord]],
    include_state: bool,
    include_provenance: bool = False,
    provenance_by_entity: dict[str, tuple[int | None, str | None]] | None = None,
) -> str:
    extra_attr_keys: set[str] = set()
    any_private_state = False
    for e in entities:
        for k in e.base_attributes:
            if (
                k not in _CSV_STANDARD_ATTR_COLS
                and k not in _CSV_RESERVED_COLS
                and k not in _CSV_READONLY_COLS
            ):
                extra_attr_keys.add(k)
        if include_state and e.private_state:
            any_private_state = True

    fieldnames: list[str] = [*_CSV_CORE_COLS, *sorted(extra_attr_keys)]
    if include_state:
        fieldnames.append("state")
        if any_private_state:
            fieldnames.append("private_state")
    if include_provenance:
        fieldnames.extend(_CSV_PROVENANCE_COLS)

    prov_map = provenance_by_entity or {}
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for e in entities:
        row: dict[str, str] = {
            "entity_id": e.entity_id,
            "kind": e.kind,
            "canonical_name": e.canonical_name,
            "aliases": "; ".join(a.alias for a in aliases_by_entity.get(e.entity_id, ())),
        }
        for col in _CSV_STANDARD_ATTR_COLS:
            row[col] = _serialize_csv_value(e.base_attributes.get(col))
        for col in sorted(extra_attr_keys):
            row[col] = _serialize_csv_value(e.base_attributes.get(col))
        if include_state:
            row["state"] = json.dumps(e.state, ensure_ascii=False, separators=(",", ":")) if e.state else ""
            if any_private_state:
                row["private_state"] = (
                    json.dumps(e.private_state, ensure_ascii=False, separators=(",", ":"))
                    if e.private_state
                    else ""
                )
        if include_provenance:
            first_step, first_source = prov_map.get(
                e.entity_id,
                (e.first_seen_step if e.first_seen_step is not None else e.valid_from_step, None),
            )
            row["first_seen_step"] = "" if first_step is None else str(first_step)
            row["first_seen_source"] = first_source or ""
        writer.writerow(row)
    return buf.getvalue()


def _render_markdown(
    *,
    timeline_id: str,
    at_step: int,
    entities: Sequence[EntityRecord],
    aliases_by_entity: dict[str, list[AliasRecord]],
    edges: Sequence[DirectedEdgeRecord],
    include_state: bool,
    include_aliases: bool,
    include_edges: bool,
    include_provenance: bool = False,
    provenance_by_entity: dict[str, tuple[int | None, str | None]] | None = None,
) -> str:
    lines: list[str] = [f"# Series Bible — `{timeline_id}` (Step {at_step})", ""]
    prov_map = provenance_by_entity or {}

    if not entities and not edges:
        lines.append("_No active entities or relationships at this step._")
        return "\n".join(lines) + "\n"

    grouped: dict[str, list[EntityRecord]] = {}
    for e in entities:
        grouped.setdefault(e.kind.lower(), []).append(e)

    kind_order = list(_KIND_HEADINGS.keys()) + sorted(k for k in grouped if k not in _KIND_HEADINGS)
    for kind_key in kind_order:
        group = grouped.get(kind_key)
        if not group:
            continue
        heading = _KIND_HEADINGS.get(kind_key, kind_key.replace("_", " ").title())
        lines.append(f"## {heading}")
        lines.append("")

        headers = ["ID", "Canonical Name", "Attributes"]
        if include_aliases:
            headers.append("Aliases")
        if include_state:
            headers.append("State")
        if include_provenance:
            headers.append("First Seen")

        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")

        for e in group:
            attr_str = ", ".join(f"`{k}`={v}" for k, v in e.base_attributes.items()) or "—"
            cells = [
                f"`{_escape_md_cell(e.entity_id)}`",
                _escape_md_cell(e.canonical_name),
                _escape_md_cell(attr_str),
            ]
            if include_aliases:
                al_parts: list[str] = []
                for a in aliases_by_entity.get(e.entity_id, ()):
                    tags = [t for t in (a.kind if a.kind != "permanent" else None, a.lang) if t]
                    suffix = f" ({', '.join(tags)})" if tags else ""
                    al_parts.append(f"{a.alias}{suffix}")
                cells.append(_escape_md_cell("; ".join(al_parts) or "—"))
            if include_state:
                state_parts = [f"`{k}`={v}" for k, v in e.state.items()]
                if e.private_state:
                    priv = ", ".join(f"{k}={v}" for k, v in e.private_state.items())
                    state_parts.append(f"private: {priv}")
                cells.append(_escape_md_cell(", ".join(state_parts) or "—"))
            if include_provenance:
                first_step, first_source = prov_map.get(
                    e.entity_id,
                    (e.first_seen_step if e.first_seen_step is not None else e.valid_from_step, None),
                )
                if first_source and first_step is not None:
                    cells.append(f"`{_escape_md_cell(first_source)}` (step {first_step})")
                elif first_source:
                    cells.append(f"`{_escape_md_cell(first_source)}`")
                elif first_step is not None:
                    cells.append(f"step {first_step}")
                else:
                    cells.append("—")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    if include_edges and edges:
        lines.append("## Relationships & Registers")
        lines.append("")
        for ed in edges:
            pairs = ", ".join(f"`{k}`={v}" for k, v in ed.state.items()) or "active"
            lines.append(f"- `{ed.source_id}` → `{ed.target_id}` [`{ed.relation_type}`]: {pairs}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def export_bible(
    timeline: Timeline,
    path: str | Path,
    *,
    format: Literal["auto", "csv", "json", "md"] = "auto",
    at_step: int | None = None,
    kinds: Sequence[str] | None = None,
    include_state: bool = False,
    include_edges: bool | None = None,
    include_aliases: bool = True,
    include_inflections: bool | None = None,
    include_provenance: bool = False,
    lang: str | None = None,
    excel_bom: bool = False,
) -> BibleExportResult:
    """Exports the active world Bible at `(timeline.timeline_id, at_step)` to CSV, JSON, or Markdown."""
    eff_format = infer_export_format(path, format)
    content, result = render_bible(
        timeline,
        format=eff_format,
        at_step=at_step,
        kinds=kinds,
        include_state=include_state,
        include_edges=include_edges,
        include_aliases=include_aliases,
        include_inflections=include_inflections,
        include_provenance=include_provenance,
        lang=lang,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if (eff_format == "csv" and excel_bom) else "utf-8"
    out_path.write_text(content, encoding=encoding)
    return result.model_copy(update={"path": str(out_path)})
