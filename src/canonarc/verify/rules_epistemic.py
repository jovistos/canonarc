"""Dual-POV epistemic leak gates for pre-commit verification (Layer 3).

The deterministic stage compares an author's intended knowledge with every
configured observer POV.  It catches real-name disguise breaks, masked gender /
honorific morphology leaks, private-state secrets, and hidden episode anchors.
An optional second stage asks a strictly isolated observer model whether the
candidate draft pushes its confidence toward an active belief gap.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..engine.config import RetrievalQuery
from ..epistemics import POVSpec
from ..extractors import JsonCompletionClient, validate_json_completion_client
from ..inflections import find_inflected_name_spans
from ..json_utils import strip_json_fences
from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeRecord,
    StepContext,
    VerificationDimension,
    VerificationIssue,
)
from .models import (
    VerificationSeverity,
    VerifyContext,
    make_issue,
)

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


def _pov_label(pov: POVSpec) -> str:
    if pov.scope_mode == "public":
        return "public"
    if pov.scope_mode == "reader":
        return "reader"
    if pov.chain:
        return ">".join(pov.chain)
    if pov.entity_ids:
        return (
            pov.entity_ids[0]
            if len(pov.entity_ids) == 1
            else "+".join(pov.entity_ids)
        )
    return "omniscient"


def _pov_from_label(label: str) -> POVSpec | None:
    clean = label.strip()
    if not clean or clean == "omniscient":
        return None
    if clean == "public":
        return POVSpec.public()
    if clean == "reader":
        return POVSpec.reader()
    if ">" in clean:
        return POVSpec.nested(*[part for part in clean.split(">") if part])
    if "+" in clean:
        return POVSpec.multi([part for part in clean.split("+") if part])
    return POVSpec.single(clean)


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
    escaped = re.escape(phrase.strip())
    escaped = escaped.replace("\\_", "\\s*[ _-]?\\s*")
    return re.compile(rf"(?<![\w]){escaped}(?![\w])", re.IGNORECASE)


def _mask_phrases(text: str, phrases: Sequence[str]) -> str:
    masked = text
    for phrase in sorted(
        {item.strip() for item in phrases if item and item.strip()},
        key=len,
        reverse=True,
    ):
        masked = _literal_pattern(phrase).sub(
            lambda match: " " * (match.end() - match.start()), masked
        )
    return masked


def _pov_sees_private_state(pov: POVSpec, entity_id: str) -> bool:
    if pov.scope_mode in ("public", "reader"):
        return False
    if pov.chain:
        return len(pov.chain) == 1 and pov.chain[0] == entity_id
    if pov.entity_ids:
        if pov.mode == "all" and len(pov.entity_ids) > 1:
            return False
        return entity_id in pov.entity_ids
    # An empty chain-mode POV resolves as omniscient.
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
    label = _pov_label(pov)
    structural = _query_observer_context(
        ctx, pov, text=disguise_text, include_episodes=False
    )
    episode_context = (
        _query_observer_context(
            ctx, pov, text=ctx.target_text, include_episodes=True
        )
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
            known_edges.add(
                (edge.source_id, edge.target_id, edge.relation_type)
            )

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
        for edge in [
            *episode_context.active_edges,
            *episode_context.background_edges,
        ]:
            known_edges.add(
                (edge.source_id, edge.target_id, edge.relation_type)
            )

    if structural is None:
        # Fallback for manually constructed contexts without a Timeline: use
        # explicit belief gaps to identify entities masked from this observer.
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
                hidden = observer_belief is None or (
                    isinstance(believed, Mapping) and bool(believed.get("masked"))
                ) or str(getattr(observer_belief, "truth_status", "")) in {
                    "deceived",
                    "false",
                }
                if not hidden:
                    continue
                for alias in _ground_aliases(ctx):
                    if (
                        alias.entity_id == gap.target_key
                        and alias.kind == "disguise"
                    ):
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
        # Without retrieval context, assume a single-observer POV knows only
        # episodes in which they participated or witnessed.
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


def _masked_entity(
    ctx: VerifyContext, real_id: str
) -> EntityRecord | None:
    for entity in _ground_entities(ctx):
        if entity.entity_id == real_id:
            return entity
    return None


def _persona_labels(alias: AliasRecord) -> list[str]:
    values = [alias.alias]
    if alias.persona_name:
        values.append(alias.persona_name)
    return [value.strip() for value in values if value and value.strip()]


def _near_any(span: tuple[int, int], anchors: Sequence[tuple[int, int]], radius: int = 80) -> bool:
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
    return [(match.group(0), match.start(), match.end()) for match in pattern.finditer(text)]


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
    return [(match.group(0), match.start(), match.end()) for match in pattern.finditer(text)]


class DeterministicPOVLeakRule:
    """Pure deterministic dual-POV spoiler gate (zero LLM calls)."""

    name: str = "deterministic_pov_leak"
    required_tiers: frozenset[int] = frozenset({1, 6})
    dimension: VerificationDimension = "epistemic_safety"

    def __init__(
        self,
        *,
        severity: VerificationSeverity = "error",
        min_secret_chars: int = 3,
        check_masked_morphology: bool | None = None,
        gender_markers: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
        required_tiers: frozenset[int] = frozenset({1, 6}),
    ) -> None:
        self.severity = severity
        self.min_secret_chars = max(1, int(min_secret_chars))
        self.check_masked_morphology = check_masked_morphology
        self.gender_markers = {
            language: {
                gender: tuple(values)
                for gender, values in markers.items()
            }
            for language, markers in (
                gender_markers or _DEFAULT_GENDER_MARKERS
            ).items()
        }
        self.required_tiers = frozenset(required_tiers)

    def _issue(
        self,
        ctx: VerifyContext,
        *,
        code: str,
        observer: _ObserverAwareness,
        target_key: str,
        entity_ids: Sequence[str],
        message: str,
        repair_hint: str,
        evidence: Mapping[str, Any],
        episode_id: str | None = None,
    ) -> VerificationIssue:
        return make_issue(
            code=code,
            rule_name=self.name,
            severity=self.severity,
            step=ctx.step,
            timeline_id=ctx.timeline_id,
            message=message,
            subject_key=target_key,
            entity_ids=entity_ids,
            episode_id=episode_id,
            evidence={
                "observer": observer.label,
                "author_pov": _pov_label(ctx.author_pov)
                if ctx.author_pov is not None
                else "omniscient",
                **dict(evidence),
            },
            suggestion=repair_hint,
        )

    def _disguise_issues(
        self,
        ctx: VerifyContext,
        observer: _ObserverAwareness,
        text: str,
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        for real_id, alias in observer.masked.items():
            entity = _masked_entity(ctx, real_id)
            if entity is None:
                continue
            persona_labels = _persona_labels(alias)
            allowed = set(persona_labels)
            forbidden_forms: list[str] = [entity.canonical_name]
            target_name = entity.base_attributes.get("target_name")
            if isinstance(target_name, str) and target_name.strip():
                forbidden_forms.append(target_name.strip())
            forbidden_forms.extend(
                candidate.alias
                for candidate in _ground_aliases(ctx)
                if candidate.entity_id == real_id
                and candidate.alias.strip()
                and candidate.alias.strip() not in allowed
            )
            if not forbidden_forms:
                continue
            # Persona mentions are allowed; mask them before scanning so a name
            # that happens to be a substring of the persona does not false-fire.
            scan_text = _mask_phrases(text, persona_labels)
            leaked: list[str] = []
            span: str | None = None
            for form in dict.fromkeys(
                value.strip() for value in forbidden_forms if value.strip()
            ):
                if form in allowed:
                    continue
                matches = find_inflected_name_spans(scan_text, form)
                if not matches:
                    continue
                leaked.append(form)
                if span is None:
                    _surface, start, end = matches[0]
                    span = scan_text[
                        max(0, start - 30) : min(len(scan_text), end + 30)
                    ]
            if not leaked:
                continue
            persona = alias.persona_name or alias.alias
            issues.append(
                self._issue(
                    ctx,
                    code="disguise_real_name_leak",
                    observer=observer,
                    target_key=real_id,
                    entity_ids=(real_id,),
                    message=(
                        f"Candidate text reveals hidden identity of {entity.canonical_name} "
                        f"({', '.join(leaked)}) although observer '{observer.label}' only "
                        f"knows the persona '{persona}'."
                    ),
                    repair_hint=(
                        f"Refer to the character only by the persona '{persona}' "
                        f"or other knowledge available to observer '{observer.label}'."
                    ),
                    evidence={
                        "kind": "disguise_real_name",
                        "leaked_forms": leaked,
                        "persona": persona,
                        "snippet": span,
                    },
                )
            )
        return issues

    def _private_state_issues(
        self,
        ctx: VerifyContext,
        observer: _ObserverAwareness,
        text: str,
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        for entity in _ground_entities(ctx):
            if _pov_sees_private_state(observer.pov, entity.entity_id):
                continue
            secrets = _iter_secret_strings(
                entity.private_state, min_chars=self.min_secret_chars
            )
            if not secrets:
                continue
            leaked = [
                secret
                for secret in secrets
                if _literal_pattern(secret).search(text)
            ]
            if not leaked:
                continue
            first = leaked[0]
            match = _literal_pattern(first).search(text)
            span = (
                text[max(0, match.start() - 30) : min(len(text), match.end() + 30)]
                if match is not None
                else None
            )
            issues.append(
                self._issue(
                    ctx,
                    code="private_state_leak",
                    observer=observer,
                    target_key=entity.entity_id,
                    entity_ids=(entity.entity_id,),
                    message=(
                        f"Candidate text repeats private state of {entity.canonical_name} "
                        f"that observer '{observer.label}' cannot see."
                    ),
                    repair_hint=(
                        "Remove the private-state detail or reveal it only after the "
                        f"observer '{observer.label}' can learn it through an episode."
                    ),
                    evidence={
                        "kind": "private_state",
                        "leaked_secrets": leaked,
                        "snippet": span,
                    },
                )
            )
        return issues

    def _elided_entity_ids(
        self, ctx: VerifyContext, observer: _ObserverAwareness
    ) -> set[str]:
        hidden: set[str] = set()
        context = observer.context
        if context is None:
            return hidden
        known_entities = {entity.entity_id for entity in context.entities}
        known_episode_ids = {episode.episode_id for episode in context.episodes}
        for entity in _ground_entities(ctx):
            episode_id = entity.caused_by_episode_id
            if not episode_id:
                continue
            visible_entity = next(
                (item for item in context.entities if item.entity_id == entity.entity_id),
                None,
            )
            visible_episode = next(
                (item for item in context.episodes if item.episode_id == episode_id),
                None,
            )
            if (
                visible_entity is None
                or visible_entity.caused_by_episode_id != episode_id
                or episode_id not in known_episode_ids
            ):
                hidden.add(episode_id)
            if visible_episode is not None and entity.entity_id not in known_entities:
                hidden.add(episode_id)
        for edge in _ground_edges(ctx):
            episode_id = edge.caused_by_episode_id
            if not episode_id:
                continue
            key = (edge.source_id, edge.target_id, edge.relation_type)
            visible_edge = next(
                (
                    item
                    for item in [*context.active_edges, *context.background_edges]
                    if (item.source_id, item.target_id, item.relation_type) == key
                ),
                None,
            )
            if (
                visible_edge is None
                or visible_edge.caused_by_episode_id != episode_id
                or episode_id not in known_episode_ids
            ):
                hidden.add(episode_id)
        return hidden

    def _episode_issues(
        self,
        ctx: VerifyContext,
        observer: _ObserverAwareness,
        text: str,
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        anchor_ids = self._elided_entity_ids(ctx, observer)
        known_ids = observer.known_episode_ids
        for episode in _ground_episodes(ctx):
            episode_id = episode.episode_id
            if not episode_id or episode_id in known_ids:
                continue
            protected: list[str] = []
            for key in _SECRET_METADATA_KEYS:
                raw = episode.metadata.get(key)
                if isinstance(raw, str):
                    protected.append(raw)
                elif isinstance(raw, (list, tuple, set, frozenset)):
                    protected.extend(str(item) for item in raw)
            protected = [
                item.strip()
                for item in protected
                if isinstance(item, str) and len(item.strip()) >= self.min_secret_chars
            ]
            is_anchor = episode_id in anchor_ids
            if not is_anchor and not protected:
                continue
            leaked = [term for term in dict.fromkeys(protected) if _literal_pattern(term).search(text)]
            if _literal_pattern(episode_id).search(text):
                leaked.append(episode_id)
            if not leaked:
                continue
            first = leaked[0]
            match = _literal_pattern(first).search(text)
            span = (
                text[max(0, match.start() - 30) : min(len(text), match.end() + 30)]
                if match is not None
                else None
            )
            issues.append(
                self._issue(
                    ctx,
                    code="hidden_episode_leak",
                    observer=observer,
                    target_key=episode_id,
                    entity_ids=tuple(
                        sorted(
                            set(episode.witnesses)
                            | set(episode.participants)
                        )
                    ),
                    message=(
                        f"Candidate text leaks secret episode anchor '{episode_id}' "
                        f"not visible to observer '{observer.label}'."
                    ),
                    repair_hint=(
                        "Remove the hidden episode identifier or protected terms, or "
                        f"establish testimony that lets observer '{observer.label}' know it."
                    ),
                    evidence={
                        "kind": "hidden_episode",
                        "episode_id": episode_id,
                        "leaked_terms": list(dict.fromkeys(leaked)),
                        "snippet": span,
                    },
                    episode_id=episode_id,
                )
            )
        return issues

    def _morphology_issues(
        self,
        ctx: VerifyContext,
        observer: _ObserverAwareness,
        text: str,
    ) -> list[VerificationIssue]:
        if not ctx.config.verification.check_masked_morphology:
            return []
        if self.check_masked_morphology is False:
            return []
        issues: list[VerificationIssue] = []
        language = _language_code(ctx.lang)
        for real_id, alias in observer.masked.items():
            entity = _masked_entity(ctx, real_id)
            if entity is None:
                continue
            persona_labels = _persona_labels(alias)
            if not persona_labels or not any(
                _literal_pattern(label).search(text) for label in persona_labels
            ):
                continue
            persona_mentions = [
                (match.start(), match.end())
                for label in persona_labels
                for match in _literal_pattern(label).finditer(text)
            ]
            if not persona_mentions:
                continue
            gender = str(entity.base_attributes.get("gender", "")).strip().upper()
            gender_code = "F" if gender in {"F", "FEMALE", "WOMAN"} else (
                "M" if gender in {"M", "MALE", "MAN"} else ""
            )
            leaked: list[str] = []
            span: str | None = None

            title_values = [
                value
                for key in ("title", "honorific", "style", "rank")
                for value in [entity.base_attributes.get(key)]
                if isinstance(value, str) and len(value.strip()) >= self.min_secret_chars
            ]
            for title in title_values:
                if title.strip().lower() in {
                    label.lower() for label in persona_labels
                }:
                    continue
                match = _literal_pattern(title).search(text)
                if match and _near_any((match.start(), match.end()), persona_mentions):
                    leaked.append(title)
                    if span is None:
                        span = text[
                            max(0, match.start() - 30) : min(len(text), match.end() + 30)
                        ]

            entity_language = _language_code(
                str(
                    entity.base_attributes.get("target_lang")
                    or entity.base_attributes.get("lang")
                    or ""
                )
            ) or language
            if entity_language and gender_code:
                marker_language = _language_code(entity_language)
                markers = self.gender_markers.get(marker_language or "", {})
                for marker in markers.get(gender_code, ()):
                    pattern = _literal_pattern(marker)
                    for match in pattern.finditer(text):
                        if _near_any((match.start(), match.end()), persona_mentions):
                            leaked.append(match.group(0))
                            if span is None:
                                span = text[
                                    max(0, match.start() - 30) : min(len(text), match.end() + 30)
                                ]
                            break
                for surface, start, end in [
                    *_past_tense_markers(text, marker_language, gender_code),
                    *_romance_markers(text, marker_language, gender_code),
                ]:
                    if _near_any((start, end), persona_mentions):
                        leaked.append(surface)
                        if span is None:
                            span = text[max(0, start - 30) : min(len(text), end + 30)]
            if not leaked:
                continue
            issues.append(
                self._issue(
                    ctx,
                    code="masked_gender_leak",
                    observer=observer,
                    target_key=real_id,
                    entity_ids=(real_id,),
                    message=(
                        f"Masked entity '{alias.persona_name or alias.alias}' leaks hidden "
                        f"gender/title morphology ({', '.join(dict.fromkeys(leaked))}) "
                        f"to observer '{observer.label}'."
                    ),
                    repair_hint=(
                        "Use gender-neutral or persona-consistent morphology around the "
                        f"masked persona '{alias.persona_name or alias.alias}'."
                    ),
                    evidence={
                        "kind": "masked_morphology",
                        "leaked_markers": list(dict.fromkeys(leaked)),
                        "language": entity_language,
                        "snippet": span,
                    },
                )
            )
        return issues

    def check(self, ctx: VerifyContext) -> Sequence[VerificationIssue]:
        if not ctx.target_text.strip():
            return []
        observers = list(ctx.observer_povs)
        if not observers:
            observers = [
                pov
                for label in ctx.belief_gaps
                if (pov := _pov_from_label(label)) is not None
            ]
        if not observers:
            return []
        text = ctx.masked_target_text
        if not text.strip():
            return []
        disguise_text = _disguise_probe_text(ctx)
        issues: list[VerificationIssue] = []
        seen: set[tuple[str, str, str]] = set()
        for pov in observers:
            observer = _awareness_for_observer(
                ctx, pov, disguise_text=disguise_text
            )
            for issue in [
                *self._disguise_issues(ctx, observer, text),
                *self._morphology_issues(ctx, observer, text),
                *self._private_state_issues(ctx, observer, text),
                *self._episode_issues(ctx, observer, text),
            ]:
                key = (
                    issue.code or issue.rule_id,
                    issue.target_key or "",
                    observer.label,
                )
                if key in seen:
                    continue
                seen.add(key)
                issues.append(issue)
        return issues


def _safe_observer_payload(ctx: StepContext) -> dict[str, Any]:
    """Serializes only POV-projected fields for the isolated observer prompt."""
    return {
        "step": ctx.step,
        "resolved_mentions": [
            {
                "surface_text": mention.surface_text,
                "entity_id": mention.entity_id,
                "alias_kind": mention.alias_kind,
                "is_masked": mention.is_masked,
            }
            for mention in ctx.resolved_mentions
        ],
        "entities": [
            {
                "entity_id": entity.entity_id,
                "canonical_name": entity.canonical_name,
                "kind": entity.kind,
                "state": entity.state,
                "private_state": entity.private_state,
                "is_masked": entity.is_masked,
                "disguised_as": entity.disguised_as,
            }
            for entity in [*ctx.entities, *ctx.related_entities]
        ],
        "edges": [
            {
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "relation_type": edge.relation_type,
                "state": edge.state,
            }
            for edge in [*ctx.active_edges, *ctx.background_edges]
        ],
        "episodes": [
            {
                "episode_id": episode.episode_id,
                "predicate": episode.predicate,
                "summary": episode.summary,
                "participants": episode.participants,
            }
            for episode in ctx.episodes
        ],
    }


def _probe_targets(
    ctx: VerifyContext, observer_label: str
) -> list[tuple[str, str]]:
    report = ctx.belief_gaps.get(observer_label)
    if report is None:
        return []
    targets: list[tuple[str, str]] = []
    for gap in report.gaps:
        if gap.target_type == "alias":
            continue
        targets.append((gap.target_type, gap.target_key))
    return list(dict.fromkeys(targets))


def _parse_probe_results(
    raw_content: str, expected: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    try:
        payload = json.loads(strip_json_fences(raw_content))
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    entries: Sequence[Any]
    if isinstance(payload, Mapping):
        raw_entries = (
            payload.get("probes")
            or payload.get("results")
            or payload.get("items")
            or payload.get("targets")
        )
        if raw_entries is None:
            if payload and all(
                isinstance(value, (int, float)) for value in payload.values()
            ):
                # Accept a simple {target_key: confidence} mapping.
                raw_entries = [
                    {"target_key": key, "confidence": value}
                    for key, value in payload.items()
                ]
            elif all(isinstance(value, Mapping) for value in payload.values()):
                # Accept a mapping keyed by target id.
                raw_entries = [
                    {"target_key": key, **dict(value)}
                    for key, value in payload.items()
                    if isinstance(key, str)
                ]
            else:
                raw_entries = [payload]
        elif isinstance(raw_entries, Mapping):
            raw_entries = [
                (
                    {"target_key": key, **dict(value)}
                    if isinstance(value, Mapping)
                    else {"target_key": key, "confidence": value}
                )
                for key, value in raw_entries.items()
                if isinstance(key, str)
            ]
        entries = (
            raw_entries
            if isinstance(raw_entries, Sequence)
            and not isinstance(raw_entries, (str, bytes))
            else [raw_entries]
        )
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        entries = list(payload)
    else:
        entries = []

    parsed: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        target_key = str(
            entry.get("target_key")
            or entry.get("target")
            or entry.get("key")
            or entry.get("id")
            or ""
        )
        prior = _first_float(entry, "prior_confidence", "prior", "before", "baseline")
        posterior = _first_float(
            entry,
            "posterior_confidence",
            "posterior",
            "after",
            "post",
            "confidence",
        )
        shift = _first_float(entry, "shift", "delta")
        if posterior is None and shift is not None:
            posterior = (prior or 0.0) + shift
        if posterior is None:
            continue
        if prior is None:
            prior = 0.0
        parsed.append(
            {
                "target_key": target_key,
                "prior_confidence": prior,
                "posterior_confidence": posterior,
                "basis": str(entry.get("basis") or entry.get("reason") or ""),
            }
        )
    return parsed


def _first_float(entry: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key not in entry or entry[key] is None:
            continue
        try:
            value = float(entry[key])
        except (TypeError, ValueError):
            continue
        if 0.0 <= value <= 1.0:
            return value
    return None


class ObserverInferenceProbeRule:
    """Opt-in model-assisted check for inferences beyond an isolated observer view."""

    name: str = "observer_inference_probe"
    required_tiers: frozenset[int] = frozenset({1, 6})
    dimension: VerificationDimension = "epistemic_safety"

    def __init__(
        self,
        client: JsonCompletionClient | None = None,
        *,
        extractor: JsonCompletionClient | None = None,
        max_posterior_shift: float = 0.25,
        severity: VerificationSeverity = "error",
        max_probes: int = 8,
        max_tokens: int = 512,
        temperature: float = 0.0,
        min_observation_chars: int = 1,
        required_tiers: frozenset[int] = frozenset({1, 6}),
    ) -> None:
        active = client or extractor
        self.client = (
            validate_json_completion_client(active) if active is not None else None
        )
        self.max_posterior_shift = float(max_posterior_shift)
        self.severity = severity
        self.max_probes = max(1, int(max_probes))
        self.max_tokens = max_tokens
        self.temperature = float(temperature)
        self.min_observation_chars = max(1, int(min_observation_chars))
        self.required_tiers = frozenset(required_tiers)
        self.last_prompts: list[str] = []

    def _build_prompt(
        self,
        ctx: VerifyContext,
        observer_pov: POVSpec,
        targets: Sequence[tuple[str, str, str]],
    ) -> str:
        if ctx.timeline is None:
            raise ValueError(
                "ObserverInferenceProbeRule requires VerifyContext.timeline"
            )
        observer_ctx = ctx.timeline.retrieve_context(
            ctx.step,
            RetrievalQuery(
                text=ctx.target_text,
                pov=observer_pov,
                top_k_episodes=32,
                skip_semantic_scoring=True,
            ),
        )
        context_payload = _safe_observer_payload(observer_ctx)
        probe_keys = [
            {"target_type": target_type, "target_key": probe_label}
            for probe_label, target_type, _target_key in targets
        ]
        return (
            "You are an isolated observer. Use ONLY the observer context below and "
            "the candidate draft. No external view is provided. Estimate, for each "
            "probe target, the observer's confidence "
            "before and after reading the draft that the target is known or true. "
            "A rhetorical question or presupposition counts as a confidence increase.\n\n"
            f"OBSERVER CONTEXT:\n{json.dumps(context_payload, ensure_ascii=False, sort_keys=True)}\n\n"
            f"CANDIDATE DRAFT:\n{ctx.target_text}\n\n"
            f"PROBE TARGETS (ids only):\n{json.dumps(probe_keys, ensure_ascii=False)}\n\n"
            'Return ONLY JSON: {"probes": [{"target_key": "...", '
            '"prior_confidence": 0.0, "posterior_confidence": 0.0, "basis": "..."}]}'
        )

    def check(self, ctx: VerifyContext) -> Sequence[VerificationIssue]:
        if (
            self.client is None
            or ctx.timeline is None
            or not ctx.target_text.strip()
            or len(ctx.target_text.strip()) < self.min_observation_chars
        ):
            return []
        observers = list(ctx.observer_povs)
        if not observers:
            observers = [
                pov
                for label in ctx.belief_gaps
                if (pov := _pov_from_label(label)) is not None
            ]
        if not observers:
            return []
        issues: list[VerificationIssue] = []
        for pov in observers:
            label = _pov_label(pov)
            targets = _probe_targets(ctx, label)
            if not targets:
                continue
            # Expose only neutral probe labels to the isolated observer model;
            # descriptive target keys (episode/edge/entity ids) stay local and
            # are re-attached to issues after parsing.
            probe_targets = [
                (f"probe_{index}", target_type, target_key)
                for index, (target_type, target_key) in enumerate(
                    targets[: self.max_probes], start=1
                )
            ]
            by_label = {
                probe_label: (target_type, target_key)
                for probe_label, target_type, target_key in probe_targets
            }
            by_target_key: dict[str, tuple[str, str]] = {}
            for _probe_label, target_type, target_key in probe_targets:
                by_target_key.setdefault(target_key, (target_type, target_key))
            prompt = self._build_prompt(ctx, pov, probe_targets)
            self.last_prompts.append(prompt)
            try:
                raw_content, _usage = self.client.call_json_api(
                    prompt,
                    system_prompt=(
                        "You are a strict epistemic-safety evaluator for a "
                        "single isolated observer. Return JSON only."
                    ),
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            except Exception:  # noqa: BLE001 - probe failure must not break verification
                raw_content = ""
            if not raw_content:
                continue
            parsed = _parse_probe_results(
                raw_content,
                [
                    (target_type, probe_label)
                    for probe_label, target_type, _ in probe_targets
                ],
            )
            expected = set(by_label) | set(by_target_key)
            if parsed:
                parsed = [
                    item
                    for item in parsed
                    if not item["target_key"] or item["target_key"] in expected
                ]
            for item in parsed:
                resolved = by_label.get(item["target_key"])
                if resolved is None:
                    resolved = by_target_key.get(item["target_key"])
                if resolved is None:
                    resolved = by_label[probe_targets[0][0]]
                target_type, target_key = resolved
                shift = float(item["posterior_confidence"]) - float(
                    item["prior_confidence"]
                )
                if shift < self.max_posterior_shift:
                    continue
                issues.append(
                    make_issue(
                        code="observer_inference_probe",
                        rule_name=self.name,
                        severity=self.severity,
                        step=ctx.step,
                        timeline_id=ctx.timeline_id,
                        message=(
                            f"Draft raises isolated observer '{label}' confidence toward "
                            f"hidden {target_type} '{target_key}' by {shift:.2f} "
                            f"(threshold {self.max_posterior_shift:.2f})."
                        ),
                        subject_key=f"epistemic:probe:{label}:{target_key}",
                        entity_ids=(target_key,) if target_type == "entity" else (),
                        evidence={
                            "observer": label,
                            "target_type": target_type,
                            "target_key": target_key,
                            "prior_confidence": round(
                                float(item["prior_confidence"]), 4
                            ),
                            "posterior_confidence": round(
                                float(item["posterior_confidence"]), 4
                            ),
                            "shift": round(shift, 4),
                            "basis": item["basis"],
                        },
                        suggestion=(
                            "Remove presuppositions, rhetorical hints, or details that "
                            f"allow observer '{label}' to infer hidden {target_type} "
                            f"'{target_key}'."
                        ),
                    )
                )
        return issues


__all__ = [
    "DeterministicPOVLeakRule",
    "ObserverInferenceProbeRule",
    "_safe_observer_payload",
]
