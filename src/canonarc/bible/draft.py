"""Draft value objects, rendering, and section-payload parsing for Series Bible building."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..extractors import TokenUsage, _strip_json_fences
from ..models import AliasRecord, EntityRecord
from ..verify.models import DuplicateCandidate
from .export import _render_csv, _render_json
from .models import (
    BibleSyncReport,
    _ParsedBible,
    _ParsedEntityEntry,
    infer_import_format,
)


class BibleSection(BaseModel):
    """A single ordered chunk of source text or NER-filtered evidence fed to BibleBuilder."""

    section_id: str
    text: str
    title: str | None = None


class BibleConflict(BaseModel):
    """Records a contradiction between a locked entity field and a later section's proposal."""

    section_id: str
    entity_id: str
    canonical_name: str
    field: str
    locked_value: Any
    proposed_value: Any
    resolution: Literal["kept_locked", "updated"] = "kept_locked"


class BibleDraft(BaseModel):
    """In-memory Series Bible draft produced by BibleBuilder before or alongside Step 0 commit."""

    entities: list[EntityRecord] = Field(default_factory=list)
    aliases: dict[str, list[AliasRecord]] = Field(default_factory=dict)
    conflicts: list[BibleConflict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    sections_processed: int = 0
    cache_hits: int = 0
    api_calls: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)

    def to_parsed_bible(self) -> _ParsedBible:
        """Converts this draft into the internal _ParsedBible structure accepted by sync_bible."""
        parsed_entries = [
            _ParsedEntityEntry(
                entity=ent.model_copy(deep=True),
                aliases=[a.model_copy(deep=True) for a in self.aliases.get(ent.entity_id, ())],
                has_state=bool(ent.state),
                has_private_state=bool(ent.private_state),
            )
            for ent in self.entities
        ]
        return _ParsedBible(
            entries=parsed_entries,
            edges=[],
            has_edges_section=False,
            warnings=list(self.warnings),
        )

    def render_json(self, *, timeline_id: str = "main", at_step: int = 0) -> str:
        """Renders this draft in CanonArc's canonical JSON bible format (round-trip with sync_bible)."""
        sorted_entities = sorted(self.entities, key=lambda e: (e.kind.lower(), e.entity_id))
        aliases_map = {
            e.entity_id: sorted(
                self.aliases.get(e.entity_id, ()),
                key=lambda a: (a.alias.lower(), a.kind, a.lang or ""),
            )
            for e in sorted_entities
        }
        return _render_json(
            timeline_id=timeline_id,
            at_step=at_step,
            entities=sorted_entities,
            aliases_by_entity=aliases_map,
            edges=[],
            include_state=False,
            include_aliases=True,
            include_edges=False,
        )

    def render_csv(self) -> str:
        """Renders this draft in CanonArc's canonical CSV glossary format (round-trip with sync_bible)."""
        sorted_entities = sorted(self.entities, key=lambda e: (e.kind.lower(), e.entity_id))
        aliases_map = {
            e.entity_id: sorted(
                self.aliases.get(e.entity_id, ()),
                key=lambda a: (a.alias.lower(), a.kind, a.lang or ""),
            )
            for e in sorted_entities
        }
        return _render_csv(
            entities=sorted_entities,
            aliases_by_entity=aliases_map,
            include_state=False,
        )

    def export(
        self,
        path: str | Path,
        *,
        format: Literal["auto", "csv", "json"] = "auto",
        timeline_id: str = "main",
        at_step: int = 0,
        excel_bom: bool = False,
    ) -> Path:
        """Writes this draft to a JSON or CSV file compatible with sync_bible()."""
        out_path = Path(path)
        eff_format = infer_import_format(out_path, format)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if eff_format == "json":
            content = self.render_json(timeline_id=timeline_id, at_step=at_step)
            out_path.write_text(content, encoding="utf-8")
        else:
            content = self.render_csv()
            encoding = "utf-8-sig" if excel_bom else "utf-8"
            out_path.write_text(content, encoding=encoding)
        return out_path

    def summary(self) -> str:
        total_aliases = sum(len(v) for v in self.aliases.values())
        parts = [
            (
                f"BibleDraft: {len(self.entities)} entities, {total_aliases} aliases "
                f"({self.sections_processed} sections, {self.api_calls} API calls, {self.cache_hits} cache hits)"
            ),
        ]
        if self.conflicts:
            parts.append(f"  Conflicts ({len(self.conflicts)}):")
            for c in self.conflicts:
                parts.append(
                    f"    - [{c.section_id}] {c.canonical_name} ({c.entity_id}).{c.field}: "
                    f"kept {c.locked_value!r} over {c.proposed_value!r}"
                )
        if self.warnings:
            parts.append(f"  Warnings ({len(self.warnings)}):")
            for w in self.warnings:
                parts.append(f"    - {w}")
        return "\n".join(parts)


class BibleBootstrapReport(BaseModel):
    """Combined result of bootstrap_bible(): draft + optional Step 0 sync + duplicate candidates."""

    draft: BibleDraft
    sync_report: BibleSyncReport | None = None
    duplicate_candidates: list[DuplicateCandidate] = Field(default_factory=list)
    export_path: str | None = None

    def summary(self) -> str:
        lines = [self.draft.summary()]
        if self.export_path:
            lines.append(f"  Exported draft: {self.export_path}")
        if self.sync_report is not None:
            lines.append(self.sync_report.summary())
        if self.duplicate_candidates:
            lines.append(f"  Duplicate candidates ({len(self.duplicate_candidates)}):")
            for cand in self.duplicate_candidates:
                lines.append(
                    f"    - {cand.duplicate_name} ({cand.duplicate_id}) <-> "
                    f"{cand.canonical_name} ({cand.canonical_id}) [score={cand.score:.1f}]"
                )
        return "\n".join(lines)


def _coerce_section(item: BibleSection | Mapping[str, Any] | str, idx: int) -> BibleSection:
    if isinstance(item, BibleSection):
        return item
    if isinstance(item, str):
        return BibleSection(section_id=f"section_{idx + 1:03d}", text=item)
    if isinstance(item, Mapping):
        section_id = str(item.get("section_id") or f"section_{idx + 1:03d}").strip()
        text = str(item.get("text") or "")
        raw_title = item.get("title")
        title = str(raw_title).strip() if raw_title is not None and str(raw_title).strip() else None
        return BibleSection(section_id=section_id, text=text, title=title)
    raise TypeError(f"Unsupported BibleSection item type: {type(item).__name__}")


def _format_locked_ledger(
    entities: Sequence[EntityRecord],
    aliases_by_entity: Mapping[str, Sequence[AliasRecord]],
) -> str:
    """Renders a compact one-line-per-entity locked ledger for forward propagation."""
    if not entities:
        return "(none yet)"
    lines: list[str] = []
    for ent in entities:
        parts = [f"- {ent.entity_id} | {ent.canonical_name} [{ent.kind}]"]
        target_name = ent.base_attributes.get("target_name")
        if isinstance(target_name, str) and target_name.strip():
            parts.append(f" -> '{target_name.strip()}'")
        meta: list[str] = []
        gender = ent.base_attributes.get("gender")
        if isinstance(gender, str) and gender.strip():
            meta.append(gender.strip())
        decl = ent.base_attributes.get("declension")
        if isinstance(decl, str) and decl.strip():
            meta.append(decl.strip())
        if meta:
            parts.append(f" ({', '.join(meta)})")
        ent_aliases = [
            a.alias
            for a in aliases_by_entity.get(ent.entity_id, ())
            if a.kind != "inflection" and a.alias.strip()
        ]
        if ent_aliases:
            parts.append(f" | aliases: {', '.join(ent_aliases[:8])}")
        lines.append("".join(parts))
    return "\n".join(lines)


def _parse_builder_response(raw: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parses a section extraction JSON payload into (entities, alias_updates)."""
    cleaned = _strip_json_fences(raw).strip()
    if not cleaned.startswith(("{", "[")):
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1]
    parsed = json.loads(cleaned)
    if isinstance(parsed, list):
        entities = [item for item in parsed if isinstance(item, dict)]
        return entities, []
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object or list from BibleBuilder, got {type(parsed).__name__}.")
    raw_entities = parsed.get("entities")
    if raw_entities is None:
        raw_entities = parsed.get("entries") or parsed.get("items") or []
    if not isinstance(raw_entities, list):
        raise ValueError("BibleBuilder JSON field 'entities' must be a list.")
    raw_updates = parsed.get("alias_updates") or []
    if not isinstance(raw_updates, list):
        raise ValueError("BibleBuilder JSON field 'alias_updates' must be a list.")
    entities = [item for item in raw_entities if isinstance(item, dict)]
    updates = [item for item in raw_updates if isinstance(item, dict)]
    return entities, updates


def _merge_notes(existing: str, incoming: str, *, max_chars: int) -> str:
    clean_existing = existing.strip()
    clean_incoming = incoming.strip()
    if not clean_incoming:
        return clean_existing
    if not clean_existing:
        return clean_incoming[:max_chars] if max_chars > 0 else clean_incoming
    if clean_incoming.lower() in clean_existing.lower():
        return clean_existing
    if clean_existing.lower() in clean_incoming.lower():
        merged = clean_incoming
    else:
        merged = f"{clean_existing}; {clean_incoming}"
    if max_chars > 0 and len(merged) > max_chars:
        return merged[: max_chars - 1].rstrip() + "…"
    return merged


__all__ = [
    "BibleBootstrapReport",
    "BibleConflict",
    "BibleDraft",
    "BibleSection",
]
