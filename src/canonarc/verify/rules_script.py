"""Script consistency and mixed-script homoglyph verification rule (Layer 3)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .models import (
    VerificationDimension,
    VerificationIssue,
    VerificationSeverity,
    VerifyContext,
    make_issue,
)
from .text_utils import (
    _LETTER_TOKEN_RE,
    _MARKUP_OR_PLACEHOLDER_RE,
    _ROMAN_NUMERAL_RE,
    _URL_OR_EMAIL_RE,
    _char_script,
    _extract_snippet,
    _infer_scripts_from_lang,
    _mask_spans,
    _normalize_script_name,
    _phrase_pattern,
)


class ScriptConsistencyRule:
    """Detects unexpected script drift and mixed-script homoglyphs in target_text."""

    name: str = "script_consistency"
    required_tiers: frozenset[int] = frozenset({1})
    dimension: VerificationDimension = "script_and_structure"

    def __init__(
        self,
        expected_script: str | Sequence[str] | None = None,
        *,
        severity: VerificationSeverity = "error",
        mixed_script_severity: VerificationSeverity = "error",
        allowed_tokens: Sequence[str] | None = None,
        allowed_patterns: Sequence[str | re.Pattern[str]] | None = None,
        allow_entity_names: bool = True,
        allow_roman_numerals: bool = True,
        ignore_urls: bool = True,
        ignore_markup_and_placeholders: bool = True,
        skip_exonym_leaks: bool = True,
        snippet_radius: int = 30,
    ) -> None:
        if expected_script is None:
            self.expected_scripts: frozenset[str] | None = None
        elif isinstance(expected_script, str):
            self.expected_scripts = frozenset({_normalize_script_name(expected_script)})
        else:
            normalized = frozenset(
                _normalize_script_name(s) for s in expected_script if s.strip()
            )
            if not normalized:
                raise ValueError(
                    "expected_script sequence must contain at least one script name."
                )
            self.expected_scripts = normalized

        self.severity: VerificationSeverity = severity
        self.mixed_script_severity: VerificationSeverity = mixed_script_severity
        self.allowed_tokens: tuple[str, ...] = tuple(
            t.strip() for t in (allowed_tokens or ()) if t and t.strip()
        )
        self.allowed_patterns: tuple[re.Pattern[str], ...] = tuple(
            p if isinstance(p, re.Pattern) else re.compile(p)
            for p in (allowed_patterns or ())
        )
        self.allow_entity_names = allow_entity_names
        self.allow_roman_numerals = allow_roman_numerals
        self.ignore_urls = ignore_urls
        self.ignore_markup_and_placeholders = ignore_markup_and_placeholders
        self.skip_exonym_leaks = skip_exonym_leaks
        self.snippet_radius = snippet_radius

    def _resolve_expected_scripts(self, ctx: VerifyContext) -> frozenset[str] | None:
        if self.expected_scripts is not None:
            return self.expected_scripts
        return _infer_scripts_from_lang(ctx.lang)

    def _mask_exempt_regions(self, ctx: VerifyContext, text: str) -> str:
        masked = text
        if self.ignore_urls:
            masked = _mask_spans(masked, _URL_OR_EMAIL_RE)
        if self.ignore_markup_and_placeholders:
            masked = _mask_spans(masked, _MARKUP_OR_PLACEHOLDER_RE)
        for pat in self.allowed_patterns:
            masked = _mask_spans(masked, pat)

        if self.allowed_tokens:
            for phrase in sorted(self.allowed_tokens, key=len, reverse=True):
                masked = _mask_spans(
                    masked, re.compile(_phrase_pattern(phrase), re.IGNORECASE)
                )

        if self.allow_entity_names and ctx.entities:
            exempt_phrases: set[str] = set()
            ctx_lang = (
                ctx.lang.strip().lower() if ctx.lang and ctx.lang.strip() else None
            )
            for entity in ctx.entities:
                raw_target = entity.base_attributes.get("target_name")
                if isinstance(raw_target, str) and raw_target.strip():
                    exempt_phrases.add(raw_target.strip())
                if (
                    entity.base_attributes.get("allow_source_name")
                    and entity.canonical_name.strip()
                ):
                    exempt_phrases.add(entity.canonical_name.strip())
            for al in ctx.aliases:
                al_str = al.alias.strip()
                if not al_str:
                    continue
                al_lang = (
                    al.lang.strip().lower() if al.lang and al.lang.strip() else None
                )
                if al.kind == "inflection" or (
                    ctx_lang is not None and al_lang == ctx_lang
                ):
                    exempt_phrases.add(al_str)
            for phrase in sorted(exempt_phrases, key=len, reverse=True):
                masked = _mask_spans(
                    masked, re.compile(_phrase_pattern(phrase), re.IGNORECASE)
                )

        if self.skip_exonym_leaks and ctx.entities:
            aliases_by_entity: dict[str, list[str]] = {}
            for a in ctx.aliases:
                if a.alias.strip():
                    aliases_by_entity.setdefault(a.entity_id, []).append(
                        a.alias.strip()
                    )
            source_text = ctx.masked_source_text
            has_source = bool(source_text.strip())
            for entity in ctx.entities:
                if entity.base_attributes.get("allow_source_name"):
                    continue
                canonical = entity.canonical_name.strip()
                raw_target = entity.base_attributes.get("target_name")
                if (
                    not canonical
                    or not isinstance(raw_target, str)
                    or not raw_target.strip()
                ):
                    continue
                target_name = raw_target.strip()
                if canonical.lower() == target_name.lower():
                    continue
                if re.search(_phrase_pattern(canonical), target_name, re.IGNORECASE):
                    continue
                if has_source:
                    cues = [canonical, *aliases_by_entity.get(entity.entity_id, ())]
                    if not any(
                        re.search(_phrase_pattern(cue), source_text, re.IGNORECASE)
                        for cue in cues
                        if cue
                    ):
                        continue
                masked = _mask_spans(masked, re.compile(_phrase_pattern(canonical)))

        return masked

    def _scan_tokens(
        self,
        masked: str,
        expected: frozenset[str],
    ) -> tuple[
        dict[str, list[tuple[str, int, int, int]]],
        list[tuple[str, int, int, list[str]]],
    ]:
        by_script: dict[str, list[tuple[str, int, int, int]]] = {}
        mixed_hits: list[tuple[str, int, int, list[str]]] = []

        for match in _LETTER_TOKEN_RE.finditer(masked):
            tok = match.group(0)
            scripts_in_tok: list[str] = []
            seen_in_tok: set[str] = set()
            unexpected_char_count = 0
            for ch in tok:
                sc = _char_script(ch)
                if sc is None:
                    continue
                if sc not in seen_in_tok:
                    seen_in_tok.add(sc)
                    scripts_in_tok.append(sc)
                if sc not in expected:
                    unexpected_char_count += 1

            if unexpected_char_count == 0 or not scripts_in_tok:
                continue

            if (
                self.allow_roman_numerals
                and seen_in_tok == {"latin"}
                and tok.isupper()
                and _ROMAN_NUMERAL_RE.match(tok) is not None
            ):
                continue

            start, end = match.start(), match.end()
            if len(seen_in_tok) >= 2:
                mixed_hits.append((tok, start, end, sorted(seen_in_tok)))
            else:
                found_script = scripts_in_tok[0]
                by_script.setdefault(found_script, []).append(
                    (tok, start, end, unexpected_char_count)
                )

        return by_script, mixed_hits

    def _build_mixed_script_issue(
        self,
        ctx: VerifyContext,
        mixed_hits: Sequence[tuple[str, int, int, list[str]]],
        expected_sorted: Sequence[str],
        expected_label: str,
        snippet_text: str,
    ) -> VerificationIssue:
        _first_tok, first_start, first_end, _ = mixed_hits[0]
        unique_tokens = list(dict.fromkeys(tok for tok, _, _, _ in mixed_hits))
        scripts_by_tok: dict[str, list[str]] = {}
        for tok, _, _, scs in mixed_hits:
            if tok not in scripts_by_tok and len(scripts_by_tok) < 10:
                scripts_by_tok[tok] = scs
        sample_str = ", ".join(repr(t) for t in unique_tokens[:5])
        return make_issue(
            code="mixed_script_token",
            rule_name=self.name,
            severity=self.mixed_script_severity,
            step=ctx.step,
            timeline_id=ctx.timeline_id,
            subject_key="script:mixed",
            message=(
                f"Detected {len(mixed_hits)} mixed-script token(s) in target_text "
                f"({sample_str}); expected only {expected_label} script."
            ),
            evidence={
                "expected_scripts": expected_sorted,
                "mixed_tokens": unique_tokens[:10],
                "mixed_scripts_by_token": scripts_by_tok,
                "offending_token_count": len(mixed_hits),
                "snippet": _extract_snippet(
                    snippet_text, first_start, first_end, self.snippet_radius
                ),
            },
            suggestion=(
                f"Fix mixed-script homoglyph characters in {sample_str} so all letters "
                f"use {expected_label} script."
            ),
        )

    def _build_script_drift_issue(
        self,
        ctx: VerifyContext,
        found_script: str,
        hits: Sequence[tuple[str, int, int, int]],
        expected_sorted: Sequence[str],
        expected_label: str,
        snippet_text: str,
    ) -> VerificationIssue:
        _, first_start, first_end, _ = hits[0]
        unique_tokens = list(dict.fromkeys(tok for tok, _, _, _ in hits))
        total_chars = sum(c for _, _, _, c in hits)
        sample_str = ", ".join(repr(t) for t in unique_tokens[:5])
        return make_issue(
            code="script_drift",
            rule_name=self.name,
            severity=self.severity,
            step=ctx.step,
            timeline_id=ctx.timeline_id,
            subject_key=f"script:{found_script}",
            message=(
                f"Unexpected {found_script} script detected in target_text "
                f"({len(hits)} token(s), {total_chars} char(s): {sample_str}); "
                f"expected {expected_label}."
            ),
            evidence={
                "expected_scripts": expected_sorted,
                "found_script": found_script,
                "offending_tokens": unique_tokens[:10],
                "offending_token_count": len(hits),
                "offending_char_count": total_chars,
                "snippet": _extract_snippet(
                    snippet_text, first_start, first_end, self.snippet_radius
                ),
            },
            suggestion=(
                f"Rewrite the unexpected {found_script} text ({sample_str}) "
                f"in {expected_label} script."
            ),
        )

    def check(self, ctx: VerifyContext) -> list[VerificationIssue]:
        target_text = ctx.masked_target_text
        if not target_text.strip():
            return []

        expected = self._resolve_expected_scripts(ctx)
        if not expected:
            return []

        masked = self._mask_exempt_regions(ctx, target_text)
        snippet_text = ctx.target_snippet_text
        expected_sorted = sorted(expected)
        expected_label = "/".join(expected_sorted)

        by_script, mixed_hits = self._scan_tokens(masked, expected)

        issues: list[VerificationIssue] = []

        if mixed_hits:
            issues.append(
                self._build_mixed_script_issue(
                    ctx, mixed_hits, expected_sorted, expected_label, snippet_text
                )
            )

        for found_script in sorted(by_script.keys()):
            issues.append(
                self._build_script_drift_issue(
                    ctx,
                    found_script,
                    by_script[found_script],
                    expected_sorted,
                    expected_label,
                    snippet_text,
                )
            )

        return issues


__all__ = ["ScriptConsistencyRule"]
