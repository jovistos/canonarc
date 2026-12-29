"""Deterministic dual-POV epistemic leak gate (Layer 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..epistemics import POVSpec
from ..lexical import find_inflected_name_spans
from ..models import VerificationDimension, VerificationIssue
from ._epistemic_awareness import (
    _DEFAULT_GENDER_MARKERS,
    _SECRET_METADATA_KEYS,
    _awareness_for_observer,
    _disguise_probe_text,
    _ground_aliases,
    _ground_edges,
    _ground_entities,
    _ground_episodes,
    _iter_secret_strings,
    _language_code,
    _literal_pattern,
    _mask_phrases,
    _masked_entity,
    _near_any,
    _ObserverAwareness,
    _past_tense_markers,
    _persona_labels,
    _pov_sees_private_state,
    _romance_markers,
)
from .models import VerificationSeverity, VerifyContext, make_issue


class DeterministicPOVLeakRule:
    """Pure deterministic dual-POV spoiler gate (zero LLM calls)."""

    name: str = "deterministic_pov_leak"
    required_tiers: frozenset[int] = frozenset({1, 6})
    dimension: VerificationDimension = "epistemic_safety"
    needs_belief_gaps: bool = True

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
            language: {gender: tuple(values) for gender, values in markers.items()}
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
                "author_pov": (
                    ctx.author_pov.to_label()
                    if ctx.author_pov is not None
                    else "omniscient"
                ),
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
                secret for secret in secrets if _literal_pattern(secret).search(text)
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
                (
                    item
                    for item in context.entities
                    if item.entity_id == entity.entity_id
                ),
                None,
            )
            visible_episode = next(
                (
                    item
                    for item in context.episodes
                    if item.episode_id == episode_id
                ),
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
            leaked = [
                term
                for term in dict.fromkeys(protected)
                if _literal_pattern(term).search(text)
            ]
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
                        sorted(set(episode.witnesses) | set(episode.participants))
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
            gender_code = (
                "F"
                if gender in {"F", "FEMALE", "WOMAN"}
                else ("M" if gender in {"M", "MALE", "MAN"} else "")
            )
            leaked: list[str] = []
            span: str | None = None

            title_values = [
                value
                for key in ("title", "honorific", "style", "rank")
                for value in [entity.base_attributes.get(key)]
                if isinstance(value, str)
                and len(value.strip()) >= self.min_secret_chars
            ]
            for title in title_values:
                if title.strip().lower() in {label.lower() for label in persona_labels}:
                    continue
                match = _literal_pattern(title).search(text)
                if match and _near_any((match.start(), match.end()), persona_mentions):
                    leaked.append(title)
                    if span is None:
                        span = text[
                            max(0, match.start() - 30) : min(
                                len(text), match.end() + 30
                            )
                        ]

            entity_language = (
                _language_code(
                    str(
                        entity.base_attributes.get("target_lang")
                        or entity.base_attributes.get("lang")
                        or ""
                    )
                )
                or language
            )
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
                                    max(0, match.start() - 30) : min(
                                        len(text), match.end() + 30
                                    )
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
                if (pov := POVSpec.from_label(label)) is not None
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
            observer = _awareness_for_observer(ctx, pov, disguise_text=disguise_text)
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


__all__ = ["DeterministicPOVLeakRule"]
