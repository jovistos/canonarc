"""Shared observer-awareness, masking, and morphology helpers for epistemic verification (Layer 3)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..engine.config import RetrievalQuery
from ..epistemics import POVSpec
from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeRecord,
    StepContext,
)
from ..text_masking import mask_ignored_spans
from ..text_units import phrase_boundary_pattern, phrase_boundary_regex
from .models import VerifyContext

_SECRET_METADATA_KEYS: tuple[str, ...] = (
    "forbidden_public_terms",
    "protected_terms",
    "secret_tokens",
    "secret_terms",
    "leak_terms",
)

_DEFAULT_GENDER_MARKERS: dict[str, dict[str, tuple[str, ...]]] = {
    "sr": {
        "F": ("gospođa", "gospođo", "gospođice", "gospođicu", "gospođom"),
        "M": ("gospodin", "gospodine", "gospodina", "gospodinom"),
    },
    "hr": {
        "F": ("gospođa", "gospođo", "gospođe", "gospođom"),
        "M": ("gospodin", "gospodine", "gospodina", "gospodinom"),
    },
    "bs": {
        "F": ("gospođa", "gospođo", "gospođe", "gospođom"),
        "M": ("gospodin", "gospodine", "gospodina", "gospodinom"),
    },
    "ru": {
        "F": ("госпожа", "госпожи", "госпожу", "госпожой", "госпожою"),
        "M": ("господин", "господина", "господину", "господином"),
    },
    "uk": {
        "F": ("пані", "паній", "панно"),
        "M": ("пан", "пана", "пану", "паном"),
    },
    "pl": {"F": ("pani", "panią"), "M": ("pan", "pana", "panu", "panem")},
    "cs": {"F": ("paní", "dáma"), "M": ("pan", "pán")},
    "sk": {"F": ("pani", "dáma"), "M": ("pán", "pane")},
    "sl": {"F": ("gospa", "gospa"), "M": ("gospod", "gospod")},
    "bg": {
        "F": ("госпожа", "госпожо"),
        "M": ("господин", "господине"),
    },
    "mk": {
        "F": ("госпоѓа", "госпоѓо"),
        "M": ("господин", "господине"),
    },
    "es": {
        "F": ("señora", "señorita", "doña", "dama"),
        "M": ("señor", "señorito", "don", "caballero"),
    },
    "pt": {
        "F": ("senhora", "senhorita", "dona"),
        "M": ("senhor", "senhorito", "dom"),
    },
    "it": {
        "F": ("signora", "signorina", "donna"),
        "M": ("signore", "signorino", "uomo"),
    },
    "fr": {
        "F": ("madame", "mademoiselle", "dame"),
        "M": ("monsieur", "sieur"),
    },
    "ro": {
        "F": ("doamnă", "doamna", "domnișoară"),
        "M": ("domn", "domnul", "domnule"),
    },
    "de": {"F": ("frau", "dame"), "M": ("herr", "junker")},
}

_SLAVIC_LANGS: frozenset[str] = frozenset(
    {"sr", "hr", "bs", "ru", "uk", "pl", "cs", "sk", "sl", "bg", "mk"}
)
_ROMANCE_LANGS: frozenset[str] = frozenset(
    {"es", "pt", "it", "fr", "ro", "ca", "gl"}
)


@dataclass(frozen=True)
class _ObserverAwareness:
    label: str
    pov: POVSpec
    masked: dict[str, AliasRecord]
    known_entity_ids: frozenset[str]
    known_episode_ids: frozenset[str]
    known_edges: frozenset[tuple[str, str, str]]
    context: StepContext | None


def _ground_entities(ctx: VerifyContext) -> Sequence[EntityRecord]:
    return ctx.snapshot.entities if ctx.snapshot is not None else ctx.entities


def _ground_aliases(ctx: VerifyContext) -> Sequence[AliasRecord]:
    return ctx.snapshot.aliases if ctx.snapshot is not None else ctx.aliases


def _ground_edges(ctx: VerifyContext) -> Sequence[DirectedEdgeRecord]:
    return ctx.snapshot.edges if ctx.snapshot is not None else ctx.edges


def _ground_episodes(ctx: VerifyContext) -> Sequence[EpisodeRecord]:
    if ctx.snapshot is not None and ctx.snapshot.episodes:
        return ctx.snapshot.episodes
    return ctx.all_episodes or ctx.episodes


def _language_code(lang: str | None) -> str | None:
    if not lang or not lang.strip():
        return None
    return re.split(r"[-_]", lang.strip().lower())[0]


def _iter_secret_strings(value: Any, *, min_chars: int) -> list[str]:
    found: list[str] = []

    def _walk(item: Any) -> None:
        if isinstance(item, str):
            clean = item.strip()
            if len(clean) >= min_chars:
                found.append(clean)
        elif isinstance(item, Mapping):
            for inner in item.values():
                _walk(inner)
        elif isinstance(item, (list, tuple, set, frozenset)):
            for inner in item:
                _walk(inner)

    _walk(value)
    return list(dict.fromkeys(found))


def _literal_pattern(phrase: str) -> re.Pattern[str]:
    clean = phrase.strip()
    if "_" in clean:
        return re.compile(
            phrase_boundary_regex(clean).replace("\\_", "\\s*[ _-]?\\s*"),
            re.IGNORECASE,
        )
    return phrase_boundary_pattern(clean)


def _mask_phrases(text: str, phrases: Sequence[str]) -> str:
    patterns = tuple(
        _literal_pattern(phrase)
        for phrase in sorted(
            {item.strip() for item in phrases if item and item.strip()},
            key=len,
            reverse=True,
        )
    )
    if not patterns:
        return text
    return mask_ignored_spans(text, patterns)


def _pov_sees_private_state(pov: POVSpec, entity_id: str) -> bool:
    if pov.scope_mode in ("public", "reader"):
        return False
    if pov.chain:
        return len(pov.chain) == 1 and pov.chain[0] == entity_id
    if pov.entity_ids:
        if pov.mode == "all" and len(pov.entity_ids) > 1:
            return False
        return entity_id in pov.entity_ids
    return True


def _query_observer_context(
    ctx: VerifyContext,
    pov: POVSpec,
    *,
    text: str,
    include_episodes: bool,
) -> StepContext | None:
    timeline = ctx.timeline
    if timeline is None:
        return None
    try:
        return timeline.retrieve_context(
            ctx.step,
            RetrievalQuery(
                text=text,
                pov=pov,
                top_k_episodes=1000 if include_episodes else 0,
                fallback_on_empty_mentions="pov_only",
                skip_semantic_scoring=True,
            ),
        )
    except (KeyError, ValueError):
        return None


def _awareness_for_observer(
    ctx: VerifyContext,
    pov: POVSpec,
    *,
    disguise_text: str,
) -> _ObserverAwareness:
    label = pov.to_label()
    structural = _query_observer_context(
        ctx, pov, text=disguise_text, include_episodes=False
    )
    episode_context = (
        _query_observer_context(ctx, pov, text=ctx.target_text, include_episodes=True)
        if ctx.timeline is not None and ctx.target_text.strip()
        else None
    )

    masked: dict[str, AliasRecord] = {}
    known_entity_ids: set[str] = set()
    known_episode_ids: set[str] = set()
    known_edges: set[tuple[str, str, str]] = set()

    if structural is not None:
        for entity in structural.entities:
            known_entity_ids.add(entity.entity_id)
            if entity.is_masked and entity.masked_real_entity_id:
                alias = next(
                    (
                        candidate
                        for candidate in _ground_aliases(ctx)
                        if candidate.entity_id == entity.masked_real_entity_id
                        and candidate.kind == "disguise"
                    ),
                    None,
                )
                if alias is not None:
                    masked[entity.masked_real_entity_id] = alias
        for edge in [*structural.active_edges, *structural.background_edges]:
            known_edges.add((edge.source_id, edge.target_id, edge.relation_type))

    if episode_context is not None:
        known_episode_ids.update(
            episode.episode_id for episode in episode_context.episodes
        )
        for entity in episode_context.entities:
            known_entity_ids.add(entity.entity_id)
            if entity.is_masked and entity.masked_real_entity_id:
                alias = next(
                    (
                        candidate
                        for candidate in _ground_aliases(ctx)
                        if candidate.entity_id == entity.masked_real_entity_id
                        and candidate.kind == "disguise"
                    ),
                    None,
                )
                if alias is not None:
                    masked.setdefault(entity.masked_real_entity_id, alias)
        for edge in [*episode_context.active_edges, *episode_context.background_edges]:
            known_edges.add((edge.source_id, edge.target_id, edge.relation_type))

    if structural is None:
        gap_report = ctx.belief_gaps.get(label)
        if gap_report is not None:
            for gap in gap_report.gaps:
                if gap.target_type != "entity":
                    continue
                observer_belief = gap.observer_b_belief
                believed = (
                    observer_belief.believed_value
                    if observer_belief is not None
                    else None
                )
                hidden = (
                    observer_belief is None
                    or (isinstance(believed, Mapping) and bool(believed.get("masked")))
                    or str(getattr(observer_belief, "truth_status", ""))
                    in {"deceived", "false"}
                )
                if not hidden:
                    continue
                for alias in _ground_aliases(ctx):
                    if alias.entity_id == gap.target_key and alias.kind == "disguise":
                        masked[gap.target_key] = alias
        if not masked:
            for alias in _ground_aliases(ctx):
                if alias.kind != "disguise":
                    continue
                if not _pov_sees_private_state(pov, alias.entity_id):
                    masked.setdefault(alias.entity_id, alias)
        known_entity_ids.update(
            entity.entity_id
            for entity in _ground_entities(ctx)
            if not any(entity.entity_id == real for real in masked)
        )
        if pov.entity_ids:
            pov_ids = set(pov.entity_ids)
            for episode in _ground_episodes(ctx):
                if pov_ids.intersection(episode.witnesses) or pov_ids.intersection(
                    episode.participants
                ):
                    known_episode_ids.add(episode.episode_id)
            known_edges.update(
                (edge.source_id, edge.target_id, edge.relation_type)
                for edge in _ground_edges(ctx)
                if edge.source_id in pov_ids or edge.target_id in pov_ids
            )

    return _ObserverAwareness(
        label=label,
        pov=pov,
        masked=masked,
        known_entity_ids=frozenset(known_entity_ids),
        known_episode_ids=frozenset(known_episode_ids),
        known_edges=frozenset(known_edges),
        context=episode_context,
    )


def _disguise_probe_text(ctx: VerifyContext) -> str:
    labels: list[str] = []
    for alias in _ground_aliases(ctx):
        if alias.kind != "disguise":
            continue
        labels.append(alias.alias)
        if alias.persona_name:
            labels.append(alias.persona_name)
    return " ".join(dict.fromkeys(label for label in labels if label.strip()))


def _masked_entity(ctx: VerifyContext, real_id: str) -> EntityRecord | None:
    for entity in _ground_entities(ctx):
        if entity.entity_id == real_id:
            return entity
    return None


def _persona_labels(alias: AliasRecord) -> list[str]:
    values = [alias.alias]
    if alias.persona_name:
        values.append(alias.persona_name)
    return [value.strip() for value in values if value and value.strip()]


def _near_any(
    span: tuple[int, int], anchors: Sequence[tuple[int, int]], radius: int = 80
) -> bool:
    start, end = span
    for anchor_start, anchor_end in anchors:
        if start <= anchor_end + radius and end >= anchor_start - radius:
            return True
    return False


def _past_tense_markers(
    text: str, language: str | None, gender: str
) -> list[tuple[str, int, int]]:
    if language not in _SLAVIC_LANGS:
        return []
    if gender == "F":
        pattern = re.compile(r"[^\W\d_]+(?:la|ła|ла)\b", re.UNICODE | re.IGNORECASE)
    else:
        pattern = re.compile(r"[^\W\d_]+(?:ao|io|eo|ł|л)\b", re.UNICODE | re.IGNORECASE)
    return [
        (match.group(0), match.start(), match.end()) for match in pattern.finditer(text)
    ]


def _romance_markers(
    text: str, language: str | None, gender: str
) -> list[tuple[str, int, int]]:
    if language not in _ROMANCE_LANGS:
        return []
    copula = r"(?:est[áa]|es|era|fue|parece|se\s+ve|è|era|sembra|est|était|semble|este|é|foi)"
    if gender == "F":
        pattern = re.compile(
            rf"\b{copula}\s+[^\W\d_]+(?:a|as|ada|ida|osa|ée|ive|euse)\b",
            re.UNICODE | re.IGNORECASE,
        )
    else:
        pattern = re.compile(
            rf"\b{copula}\s+[^\W\d_]+(?:o|os|ado|ido|oso|é|if|eux)\b",
            re.UNICODE | re.IGNORECASE,
        )
    return [
        (match.group(0), match.start(), match.end()) for match in pattern.finditer(text)
    ]
