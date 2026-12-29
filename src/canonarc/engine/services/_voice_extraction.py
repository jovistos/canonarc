"""Dialogue candidate extraction for voice harvesting (Gate 1)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from ...models import AliasInput, AliasRecord, DialogueCandidate, EntityRecord, StepDelta
from ..runtime import EngineContext


def _resolve_extraction_cutoff(
    runtime: EngineContext, timeline_id: str, step: int | None
) -> int:
    if step is not None:
        return step
    tl_info = runtime.store.timelines.get(timeline_id)
    return tl_info.head_step if tl_info is not None else 0


def _overlay_staged_delta_entities(
    active_entities: list[EntityRecord],
    active_aliases: list[AliasRecord],
    staged_delta: StepDelta | None,
) -> tuple[list[EntityRecord], list[AliasRecord]]:
    """Applies staged entity/alias mutations on top of the committed graph view."""
    if staged_delta is None or not staged_delta.entities:
        return active_entities, active_aliases

    aliases = list(active_aliases)
    ent_by_id = {e.entity_id: e for e in active_entities}
    for ed in staged_delta.entities:
        if ed.remove:
            ent_by_id.pop(ed.entity_id, None)
            continue
        existing = ent_by_id.get(ed.entity_id)
        if existing is None:
            clean_base = {k: v for k, v in ed.base_attributes.items() if v is not None}
            clean_state = {k: v for k, v in ed.state.items() if v is not None}
            ent_by_id[ed.entity_id] = EntityRecord(
                entity_id=ed.entity_id,
                canonical_name=ed.canonical_name or ed.entity_id,
                kind=ed.kind or "character",
                base_attributes=clean_base,
                state=clean_state,
            )
        else:
            merged_base = {
                k: v
                for k, v in {**existing.base_attributes, **ed.base_attributes}.items()
                if v is not None
            }
            raw_state = (
                {**existing.state, **ed.state} if ed.merge_state else dict(ed.state)
            )
            merged_state = {k: v for k, v in raw_state.items() if v is not None}
            ent_by_id[ed.entity_id] = existing.model_copy(
                update={
                    "canonical_name": ed.canonical_name or existing.canonical_name,
                    "kind": ed.kind or existing.kind,
                    "base_attributes": merged_base,
                    "state": merged_state,
                }
            )
        if ed.remove_aliases:
            removed_norm = {a.strip().lower() for a in ed.remove_aliases if a.strip()}
            aliases = [
                a
                for a in aliases
                if not (
                    a.entity_id == ed.entity_id
                    and a.alias.strip().lower() in removed_norm
                )
            ]
        for alias_item in ed.add_aliases:
            if isinstance(alias_item, AliasRecord):
                aliases.append(alias_item)
            elif isinstance(alias_item, AliasInput):
                if alias_item.alias.strip():
                    aliases.append(
                        AliasRecord(
                            alias=alias_item.alias.strip(),
                            entity_id=ed.entity_id,
                            kind=alias_item.kind,
                            lang=alias_item.lang,
                            persona_name=alias_item.persona_name,
                        )
                    )
            elif isinstance(alias_item, str) and alias_item.strip():
                aliases.append(
                    AliasRecord(alias=alias_item.strip(), entity_id=ed.entity_id)
                )
    return list(ent_by_id.values()), aliases


def _split_speaker_entities(
    active_entities: Sequence[EntityRecord], active_aliases: Sequence[AliasRecord]
) -> tuple[list[EntityRecord], list[AliasRecord]]:
    speaker_entities = [
        e for e in active_entities if e.kind not in ("location", "artifact", "item", "term")
    ]
    speaker_entity_ids = {e.entity_id for e in speaker_entities}
    speaker_aliases = [
        a for a in active_aliases if not speaker_entity_ids or a.entity_id in speaker_entity_ids
    ]
    return speaker_entities, speaker_aliases


def _resolve_mentions_in_segment(
    runtime: EngineContext,
    segment: str,
    *,
    speaker_entities: Sequence[EntityRecord],
    speaker_aliases: Sequence[AliasRecord],
    lang: str | None,
) -> tuple[str | None, str | None, str | None]:
    mentions = runtime.text.resolve_mentions(
        text=segment,
        explicit_mentions=(),
        entities=speaker_entities,
        aliases=speaker_aliases,
        lang=lang,
    )
    if not mentions:
        return None, None, None
    seg_lower = segment.lower()
    ordered = sorted(
        mentions,
        key=lambda m: (
            idx if (idx := seg_lower.find(m.surface_text.lower())) != -1 else len(seg_lower)
        ),
    )
    speaker_id = ordered[0].entity_id
    speaker_surface = ordered[0].surface_text
    addressee_id = next(
        (m.entity_id for m in ordered[1:] if m.entity_id != speaker_id),
        None,
    )
    return speaker_id, addressee_id, speaker_surface


def _make_speaker_resolver(
    runtime: EngineContext,
    *,
    speaker_entities: Sequence[EntityRecord],
    speaker_aliases: Sequence[AliasRecord],
    lang: str | None,
) -> Any:
    def resolve_in_segment(segment: str) -> tuple[str | None, str | None, str | None]:
        return _resolve_mentions_in_segment(
            runtime,
            segment,
            speaker_entities=speaker_entities,
            speaker_aliases=speaker_aliases,
            lang=lang,
        )

    def resolve_speaker(
        before_win: str, after_win: str
    ) -> tuple[str | None, str | None, str | None]:
        if not speaker_entities and not speaker_aliases:
            return None, None, None
        if before_win:
            immediate_clause = re.split(r"[.!?]\s+", before_win.strip())[-1]
            if immediate_clause and immediate_clause != before_win.strip():
                spk, addr, surf = resolve_in_segment(immediate_clause)
                if spk is not None:
                    return spk, addr, surf
            spk, addr, surf = resolve_in_segment(before_win)
            if spk is not None:
                return spk, addr, surf
        if after_win:
            spk, addr, surf = resolve_in_segment(after_win)
            if spk is not None:
                return spk, addr, surf
        return None, None, None

    return resolve_speaker


def _make_gate1_rejector(runtime: EngineContext) -> Any:
    if not runtime.hooks:
        return None

    def on_rejected(span: str, reason: str, meta: dict[str, Any]) -> None:
        for hook in runtime.hooks:
            hook.on_gate_rejected("gate1", span, reason, meta)

    return on_rejected


def extract_dialogue_candidates_with_delta(
    runtime: EngineContext,
    timeline_id: str,
    text: str,
    *,
    source_text: str = "",
    step: int | None = None,
    prev_text: str = "",
    next_text: str = "",
    lang: str | None = None,
    staged_delta: StepDelta | None = None,
) -> list[DialogueCandidate]:
    cutoff_step = _resolve_extraction_cutoff(runtime, timeline_id, step)

    active_entities = list(runtime.store.graph.get_all_entities(timeline_id, cutoff_step))
    active_aliases = list(runtime.store.graph.get_all_aliases(timeline_id, cutoff_step))
    active_entities, active_aliases = _overlay_staged_delta_entities(
        active_entities, active_aliases, staged_delta
    )

    speaker_entities, speaker_aliases = _split_speaker_entities(active_entities, active_aliases)
    speaker_resolver = _make_speaker_resolver(
        runtime,
        speaker_entities=speaker_entities,
        speaker_aliases=speaker_aliases,
        lang=lang,
    )

    return runtime.voice_bank.gate.extract_candidates(
        text,
        source_text=source_text,
        prev_text=prev_text,
        next_text=next_text,
        speaker_resolver=speaker_resolver,
        on_rejected=_make_gate1_rejector(runtime),
        ignore_patterns=runtime.text.ignore_patterns,
        text_normalizer=runtime.text.normalizer,
    )


