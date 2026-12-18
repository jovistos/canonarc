from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from rapidfuzz import fuzz

from ..text_masking import (
    COMMON_PLACEHOLDER_PATTERNS,
    compile_ignore_patterns,
    mask_ignored_spans,
    strip_ignored_spans,
)
from .models import VerificationDimension, VerificationIssue, VerificationSeverity, VerifyContext, make_issue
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
            normalized = frozenset(_normalize_script_name(s) for s in expected_script if s.strip())
            if not normalized:
                raise ValueError("expected_script sequence must contain at least one script name.")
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
                masked = _mask_spans(masked, re.compile(_phrase_pattern(phrase), re.IGNORECASE))

        if self.allow_entity_names and ctx.entities:
            exempt_phrases: set[str] = set()
            ctx_lang = ctx.lang.strip().lower() if ctx.lang and ctx.lang.strip() else None
            for entity in ctx.entities:
                raw_target = entity.base_attributes.get("target_name")
                if isinstance(raw_target, str) and raw_target.strip():
                    exempt_phrases.add(raw_target.strip())
                if entity.base_attributes.get("allow_source_name") and entity.canonical_name.strip():
                    exempt_phrases.add(entity.canonical_name.strip())
            for al in ctx.aliases:
                al_str = al.alias.strip()
                if not al_str:
                    continue
                al_lang = al.lang.strip().lower() if al.lang and al.lang.strip() else None
                if al.kind == "inflection" or (ctx_lang is not None and al_lang == ctx_lang):
                    exempt_phrases.add(al_str)
            for phrase in sorted(exempt_phrases, key=len, reverse=True):
                masked = _mask_spans(masked, re.compile(_phrase_pattern(phrase), re.IGNORECASE))

        if self.skip_exonym_leaks and ctx.entities:
            aliases_by_entity: dict[str, list[str]] = {}
            for a in ctx.aliases:
                if a.alias.strip():
                    aliases_by_entity.setdefault(a.entity_id, []).append(a.alias.strip())
            source_text = ctx.masked_source_text
            has_source = bool(source_text.strip())
            for entity in ctx.entities:
                if entity.base_attributes.get("allow_source_name"):
                    continue
                canonical = entity.canonical_name.strip()
                raw_target = entity.base_attributes.get("target_name")
                if not canonical or not isinstance(raw_target, str) or not raw_target.strip():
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
        """Buckets unexpected-script tokens by script and collects mixed-script tokens."""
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


_DIGITS_RE = re.compile(r"\d+")


def _extract_placeholder_hits(
    text: str,
    patterns: Sequence[re.Pattern[str]],
) -> list[tuple[str, int, int, int]]:
    """Extracts (token, pattern_idx, start, end) broadest-first without double-counting nested spans."""
    if not text or not patterns:
        return []
    remaining = text
    hits: list[tuple[str, int, int, int]] = []
    for pat_idx, pat in enumerate(patterns):
        for match in pat.finditer(remaining):
            hits.append((match.group(0), pat_idx, match.start(), match.end()))
        remaining = mask_ignored_spans(remaining, (pat,))
    hits.sort(key=lambda item: (item[2], item[3]))
    return hits


def _mutation_pair_score(src_tok: str, tgt_tok: str) -> float:
    src_nums = _DIGITS_RE.findall(src_tok)
    tgt_nums = _DIGITS_RE.findall(tgt_tok)
    num_bonus = 0.0
    if src_nums and tgt_nums:
        num_bonus = 40.0 if src_nums == tgt_nums else -20.0
    return num_bonus + float(fuzz.ratio(src_tok.lower(), tgt_tok.lower()))


class PlaceholderPreservationRule:
    """Deterministic rule verifying that placeholders in source_text appear verbatim with identical multiplicity in target_text.

    Inspects unmasked ``ctx.source_text`` and ``ctx.target_text``. Defaults to
    ``COMMON_PLACEHOLDER_PATTERNS`` (``[[...]]``, ``{var}``, printf ``%s``) rather than
    inheriting ``ctx.ignore_patterns`` automatically, avoiding false positives on
    translatable markup such as Markdown image alt text or HTML comments. Pass
    ``patterns=...`` or ``use_context_ignore_patterns=True`` to customize.
    """

    name: str = "placeholder_preservation"
    required_tiers: frozenset[int] = frozenset({1})
    dimension: VerificationDimension = "script_and_structure"

    def __init__(
        self,
        *,
        patterns: Sequence[str | re.Pattern[str]] | None = None,
        use_context_ignore_patterns: bool = False,
        check_order: bool = False,
        missing_severity: VerificationSeverity = "error",
        unexpected_severity: VerificationSeverity = "error",
        duplicated_severity: VerificationSeverity = "error",
        order_severity: VerificationSeverity = "warning",
        snippet_radius: int = 30,
    ) -> None:
        self._explicit_patterns: tuple[re.Pattern[str], ...] | None = (
            compile_ignore_patterns(patterns) if patterns is not None else None
        )
        self.use_context_ignore_patterns = use_context_ignore_patterns
        self.check_order = check_order
        self.missing_severity: VerificationSeverity = missing_severity
        self.unexpected_severity: VerificationSeverity = unexpected_severity
        self.duplicated_severity: VerificationSeverity = duplicated_severity
        self.order_severity: VerificationSeverity = order_severity
        self.snippet_radius = snippet_radius

    def _resolve_patterns(self, ctx: VerifyContext) -> tuple[re.Pattern[str], ...]:
        if self._explicit_patterns is not None:
            return self._explicit_patterns
        if self.use_context_ignore_patterns:
            return ctx.ignore_patterns
        return COMMON_PLACEHOLDER_PATTERNS

    def _pair_mutated_placeholders(
        self,
        ctx: VerifyContext,
        *,
        missing: Counter[str],
        extra: Counter[str],
        src_counts: Counter[str],
        tgt_counts: Counter[str],
        src_pat_by_tok: dict[str, int],
        tgt_pat_by_tok: dict[str, int],
        tgt_first_span: dict[str, tuple[int, int]],
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        novel_extras = [tok for tok in extra if src_counts[tok] == 0]
        candidate_pairs: list[tuple[float, str, str]] = []
        for s_tok in missing:
            s_pat = src_pat_by_tok[s_tok]
            for t_tok in novel_extras:
                if tgt_pat_by_tok[t_tok] == s_pat:
                    candidate_pairs.append((_mutation_pair_score(s_tok, t_tok), s_tok, t_tok))
        candidate_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

        for _, s_tok, t_tok in candidate_pairs:
            paired = min(missing[s_tok], extra[t_tok])
            if paired <= 0:
                continue
            missing[s_tok] -= paired
            extra[t_tok] -= paired
            t_start, t_end = tgt_first_span[t_tok]
            issues.append(
                make_issue(
                    code="placeholder_mutated",
                    rule_name=self.name,
                    severity=self.missing_severity,
                    step=ctx.step,
                    timeline_id=ctx.timeline_id,
                    subject_key=f"placeholder:{s_tok}",
                    message=(
                        f"Placeholder '{s_tok}' appears to have been altered or translated to "
                        f"'{t_tok}' ({paired} occurrence(s))."
                    ),
                    evidence={
                        "token": s_tok,
                        "suspected_replacement": t_tok,
                        "expected_count": src_counts[s_tok],
                        "actual_count": tgt_counts[s_tok],
                        "mutated_count": paired,
                        "snippet": _extract_snippet(
                            ctx.target_text, t_start, t_end, self.snippet_radius
                        ),
                    },
                    suggestion=f"Restore exact placeholder '{s_tok}' in place of '{t_tok}'.",
                )
            )
        return issues

    def _missing_placeholder_issues(
        self,
        ctx: VerifyContext,
        *,
        missing: Counter[str],
        src_counts: Counter[str],
        tgt_counts: Counter[str],
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        for tok, count in missing.items():
            if count <= 0:
                continue
            issues.append(
                make_issue(
                    code="placeholder_missing",
                    rule_name=self.name,
                    severity=self.missing_severity,
                    step=ctx.step,
                    timeline_id=ctx.timeline_id,
                    subject_key=f"placeholder:{tok}",
                    message=(
                        f"Placeholder '{tok}' is missing in target_text "
                        f"(expected {src_counts[tok]}, found {tgt_counts[tok]})."
                    ),
                    evidence={
                        "token": tok,
                        "expected_count": src_counts[tok],
                        "actual_count": tgt_counts[tok],
                        "missing_count": count,
                    },
                    suggestion=(
                        f"Restore missing placeholder '{tok}' "
                        f"(expected {src_counts[tok]} occurrence(s), found {tgt_counts[tok]})."
                    ),
                )
            )
        return issues

    def _emit_extra_placeholder_issues(
        self,
        ctx: VerifyContext,
        *,
        extra: Counter[str],
        src_counts: Counter[str],
        tgt_counts: Counter[str],
        tgt_first_span: dict[str, tuple[int, int]],
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        for tok, count in extra.items():
            if count <= 0:
                continue
            t_start, t_end = tgt_first_span[tok]
            snippet = _extract_snippet(ctx.target_text, t_start, t_end, self.snippet_radius)
            if src_counts[tok] > 0:
                issues.append(
                    make_issue(
                        code="placeholder_duplicated",
                        rule_name=self.name,
                        severity=self.duplicated_severity,
                        step=ctx.step,
                        timeline_id=ctx.timeline_id,
                        subject_key=f"placeholder:{tok}",
                        message=(
                            f"Placeholder '{tok}' is duplicated in target_text "
                            f"(expected {src_counts[tok]}, found {tgt_counts[tok]})."
                        ),
                        evidence={
                            "token": tok,
                            "expected_count": src_counts[tok],
                            "actual_count": tgt_counts[tok],
                            "extra_count": count,
                            "snippet": snippet,
                        },
                        suggestion=(
                            f"Remove extra duplicate of placeholder '{tok}' "
                            f"(expected {src_counts[tok]} occurrence(s), found {tgt_counts[tok]})."
                        ),
                    )
                )
            else:
                issues.append(
                    make_issue(
                        code="placeholder_unexpected",
                        rule_name=self.name,
                        severity=self.unexpected_severity,
                        step=ctx.step,
                        timeline_id=ctx.timeline_id,
                        subject_key=f"placeholder:{tok}",
                        message=(
                            f"Unexpected placeholder '{tok}' in target_text "
                            f"({tgt_counts[tok]} occurrence(s)) not present in source_text."
                        ),
                        evidence={
                            "token": tok,
                            "expected_count": 0,
                            "actual_count": tgt_counts[tok],
                            "snippet": snippet,
                        },
                        suggestion=f"Remove unexpected placeholder '{tok}' not present in source_text.",
                    )
                )
        return issues

    def _order_mismatch_issue(
        self,
        ctx: VerifyContext,
        src_hits: Sequence[tuple[str, int, int, int]],
        tgt_hits: Sequence[tuple[str, int, int, int]],
    ) -> VerificationIssue | None:
        src_seq = [tok for tok, _, _, _ in src_hits]
        tgt_seq = [tok for tok, _, _, _ in tgt_hits]
        if src_seq == tgt_seq:
            return None
        return make_issue(
            code="placeholder_order_mismatch",
            rule_name=self.name,
            severity=self.order_severity,
            step=ctx.step,
            timeline_id=ctx.timeline_id,
            subject_key="placeholder:order",
            message=(
                f"Placeholder order changed in target_text: "
                f"expected {src_seq}, found {tgt_seq}."
            ),
            evidence={
                "expected_order": src_seq,
                "actual_order": tgt_seq,
            },
            suggestion=f"Keep positional placeholders in source order: {src_seq}.",
        )

    def check(self, ctx: VerifyContext) -> list[VerificationIssue]:
        if not ctx.source_text.strip() or not ctx.target_text.strip():
            return []

        patterns = self._resolve_patterns(ctx)
        if not patterns:
            return []

        src_hits = _extract_placeholder_hits(ctx.source_text, patterns)
        tgt_hits = _extract_placeholder_hits(ctx.target_text, patterns)
        if not src_hits and not tgt_hits:
            return []

        src_counts: Counter[str] = Counter(tok for tok, _, _, _ in src_hits)
        tgt_counts: Counter[str] = Counter(tok for tok, _, _, _ in tgt_hits)
        src_pat_by_tok: dict[str, int] = {}
        for tok, pat_idx, _, _ in src_hits:
            src_pat_by_tok.setdefault(tok, pat_idx)

        tgt_pat_by_tok: dict[str, int] = {}
        tgt_first_span: dict[str, tuple[int, int]] = {}
        for tok, pat_idx, start, end in tgt_hits:
            tgt_pat_by_tok.setdefault(tok, pat_idx)
            tgt_first_span.setdefault(tok, (start, end))

        missing: Counter[str] = src_counts - tgt_counts
        extra: Counter[str] = tgt_counts - src_counts

        issues = self._pair_mutated_placeholders(
            ctx,
            missing=missing,
            extra=extra,
            src_counts=src_counts,
            tgt_counts=tgt_counts,
            src_pat_by_tok=src_pat_by_tok,
            tgt_pat_by_tok=tgt_pat_by_tok,
            tgt_first_span=tgt_first_span,
        )

        issues.extend(
            self._missing_placeholder_issues(
                ctx,
                missing=missing,
                src_counts=src_counts,
                tgt_counts=tgt_counts,
            )
        )

        issues.extend(
            self._emit_extra_placeholder_issues(
                ctx,
                extra=extra,
                src_counts=src_counts,
                tgt_counts=tgt_counts,
                tgt_first_span=tgt_first_span,
            )
        )

        if self.check_order and not issues:
            order_issue = self._order_mismatch_issue(ctx, src_hits, tgt_hits)
            if order_issue is not None:
                issues.append(order_issue)

        return issues


_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_SENTENCE_END_RE = re.compile(r"(?:[.!?…]+(?=\s|$)|[。！？]+)")
_EDGE_PUNCT_STRIP = " \t\r\n\"'“”‘’„«»()[]{}.,;:!?—–-"


def _normalize_for_echo(text: str) -> str:
    collapsed = _WHITESPACE_RE.sub(" ", text).strip().lower()
    return collapsed.strip(_EDGE_PUNCT_STRIP)


def _letter_word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _count_sentences(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(_SENTENCE_END_RE.findall(stripped)))


class UntranslatedSourceRule:
    """Opt-in heuristic rule flagging verbatim or near-verbatim source_text echoes in target_text.

    Complements ``ScriptConsistencyRule`` for same-script language pairs (e.g., EN -> SR-Latn/DE/FR).
    Operates on masked text and optionally exempts locked entity names that are intentionally
    identical between source and target. Intended as a coarse guardrail; disable or raise
    thresholds when source-language quotes/lyrics are expected verbatim.
    """

    name: str = "untranslated_source"
    required_tiers: frozenset[int] = frozenset({1})
    dimension: VerificationDimension = "script_and_structure"

    def __init__(
        self,
        *,
        severity: VerificationSeverity = "error",
        paragraph_severity: VerificationSeverity = "error",
        similarity_threshold: float = 92.0,
        min_chars: int = 25,
        min_words: int = 5,
        check_paragraphs: bool = True,
        min_paragraph_words: int = 6,
        exempt_entity_names: bool = True,
        snippet_radius: int = 40,
    ) -> None:
        self.severity: VerificationSeverity = severity
        self.paragraph_severity: VerificationSeverity = paragraph_severity
        self.similarity_threshold = similarity_threshold
        self.min_chars = min_chars
        self.min_words = min_words
        self.check_paragraphs = check_paragraphs
        self.min_paragraph_words = min_paragraph_words
        self.exempt_entity_names = exempt_entity_names
        self.snippet_radius = snippet_radius

    def _exempt_phrases(self, ctx: VerifyContext) -> list[str]:
        if not self.exempt_entity_names or not ctx.entities:
            return []
        phrases: set[str] = set()
        for entity in ctx.entities:
            canonical = entity.canonical_name.strip()
            if not canonical:
                continue
            raw_target = entity.base_attributes.get("target_name")
            target_name = raw_target.strip() if isinstance(raw_target, str) else ""
            if entity.base_attributes.get("allow_source_name") or (
                target_name and canonical.lower() == target_name.lower()
            ):
                phrases.add(canonical)
        return sorted(phrases, key=len, reverse=True)

    @staticmethod
    def _mask_phrases(text: str, phrases: Sequence[str]) -> str:
        masked = text
        for phrase in phrases:
            masked = _mask_spans(masked, re.compile(_phrase_pattern(phrase), re.IGNORECASE))
        return masked

    def _build_echo_issue(self, ctx: VerifyContext, sim: float, norm_src: str) -> VerificationIssue:
        snippet_src = ctx.target_snippet_text
        return make_issue(
            code="untranslated_source_echo",
            rule_name=self.name,
            severity=self.severity,
            step=ctx.step,
            timeline_id=ctx.timeline_id,
            subject_key="structural:untranslated_source",
            message=(
                f"Target text appears to echo source_text untranslated "
                f"(similarity {sim:.1f}% >= {self.similarity_threshold:.1f}%)."
            ),
            evidence={
                "similarity": round(sim, 2),
                "threshold": self.similarity_threshold,
                "source_chars": len(norm_src),
                "snippet": _extract_snippet(
                    snippet_src, 0, min(len(snippet_src), 80), self.snippet_radius
                ),
            },
            suggestion=(
                "Translate the source text into the target language instead of "
                "echoing the original text verbatim."
            ),
        )

    @staticmethod
    def _target_paragraph_spans(masked_tgt: str) -> list[tuple[str, int, int]]:
        tgt_para_spans: list[tuple[str, int, int]] = []
        cursor = 0
        for match in _PARAGRAPH_SPLIT_RE.finditer(masked_tgt):
            seg = masked_tgt[cursor : match.start()]
            if seg.strip():
                tgt_para_spans.append((seg, cursor, match.start()))
            cursor = match.end()
        tail = masked_tgt[cursor:]
        if tail.strip():
            tgt_para_spans.append((tail, cursor, len(masked_tgt)))
        return tgt_para_spans

    def _paragraph_echo_issues(
        self,
        ctx: VerifyContext,
        src_paras: Sequence[str],
        norm_tgt_paras: Sequence[tuple[str, int, int]],
        snippet_text: str,
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        flagged_tgt_indices: set[int] = set()

        for sp_idx, sp in enumerate(src_paras):
            norm_sp = _normalize_for_echo(sp)
            if len(norm_sp) < self.min_chars or _letter_word_count(norm_sp) < self.min_paragraph_words:
                continue
            for tp_idx, (norm_tp, t_start, t_end) in enumerate(norm_tgt_paras):
                if tp_idx in flagged_tgt_indices or not norm_tp:
                    continue
                sim = float(fuzz.ratio(norm_sp, norm_tp))
                is_contained = len(norm_sp) >= self.min_chars and norm_sp in norm_tp
                if sim >= self.similarity_threshold or is_contained:
                    flagged_tgt_indices.add(tp_idx)
                    eff_sim = 100.0 if is_contained and sim < 100.0 else sim
                    issues.append(
                        make_issue(
                            code="untranslated_paragraph_echo",
                            rule_name=self.name,
                            severity=self.paragraph_severity,
                            step=ctx.step,
                            timeline_id=ctx.timeline_id,
                            subject_key=f"structural:untranslated_paragraph:{sp_idx}",
                            message=(
                                f"Paragraph {sp_idx + 1} of source_text appears untranslated "
                                f"in target_text (similarity {eff_sim:.1f}%)."
                            ),
                            evidence={
                                "source_paragraph_index": sp_idx,
                                "target_paragraph_index": tp_idx,
                                "similarity": round(eff_sim, 2),
                                "snippet": _extract_snippet(
                                    snippet_text,
                                    t_start,
                                    min(t_end, t_start + 80),
                                    self.snippet_radius,
                                ),
                            },
                            suggestion=(
                                "Translate the untranslated source paragraph into the target "
                                "language rather than leaving it in the source language."
                            ),
                        )
                    )
                    break

        return issues

    def check(self, ctx: VerifyContext) -> list[VerificationIssue]:
        masked_src = ctx.masked_source_text
        masked_tgt = ctx.masked_target_text
        if not masked_src.strip() or not masked_tgt.strip():
            return []

        exempt = self._exempt_phrases(ctx)
        if exempt:
            masked_src = self._mask_phrases(masked_src, exempt)
            masked_tgt = self._mask_phrases(masked_tgt, exempt)

        norm_src = _normalize_for_echo(masked_src)
        norm_tgt = _normalize_for_echo(masked_tgt)
        if not norm_src or not norm_tgt:
            return []

        if len(norm_src) >= self.min_chars and _letter_word_count(norm_src) >= self.min_words:
            sim = float(fuzz.ratio(norm_src, norm_tgt))
            if sim >= self.similarity_threshold:
                return [self._build_echo_issue(ctx, sim, norm_src)]

        if not self.check_paragraphs:
            return []

        src_paras = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(masked_src) if p.strip()]
        if len(src_paras) < 2:
            return []

        tgt_para_spans = self._target_paragraph_spans(masked_tgt)
        if not tgt_para_spans:
            return []

        norm_tgt_paras = [(_normalize_for_echo(seg), start, end) for seg, start, end in tgt_para_spans]
        snippet_text = ctx.target_snippet_text
        return self._paragraph_echo_issues(ctx, src_paras, norm_tgt_paras, snippet_text)


class OmissionGuardRule:
    """Opt-in coarse structural guardrail catching empty translations, severe truncation, or structure collapse.

    Operates on masked/stripped text so markup and placeholders do not skew ratios.
    Softer structural signals (bloat, paragraph/sentence collapse) default to ``"warning"``
    so automated repair loops do not thrash on natural literary restructuring. Tune
    ``min_length_ratio`` / ``max_length_ratio`` for cross-script pairs (e.g., EN <-> CJK).
    """

    name: str = "omission_guard"
    required_tiers: frozenset[int] = frozenset({1})
    dimension: VerificationDimension = "script_and_structure"

    def __init__(
        self,
        *,
        min_length_ratio: float | None = 0.45,
        max_length_ratio: float | None = 2.5,
        min_source_chars: int = 80,
        min_paragraph_ratio: float | None = 0.5,
        min_source_paragraphs: int = 3,
        min_sentence_ratio: float | None = 0.45,
        min_source_sentences: int = 4,
        empty_severity: VerificationSeverity = "error",
        truncation_severity: VerificationSeverity = "error",
        bloat_severity: VerificationSeverity = "warning",
        structure_severity: VerificationSeverity = "warning",
    ) -> None:
        self.min_length_ratio = min_length_ratio
        self.max_length_ratio = max_length_ratio
        self.min_source_chars = min_source_chars
        self.min_paragraph_ratio = min_paragraph_ratio
        self.min_source_paragraphs = min_source_paragraphs
        self.min_sentence_ratio = min_sentence_ratio
        self.min_source_sentences = min_source_sentences
        self.empty_severity: VerificationSeverity = empty_severity
        self.truncation_severity: VerificationSeverity = truncation_severity
        self.bloat_severity: VerificationSeverity = bloat_severity
        self.structure_severity: VerificationSeverity = structure_severity

    def _build_empty_issue(self, ctx: VerifyContext, src_len: int) -> VerificationIssue:
        return make_issue(
            code="empty_translation",
            rule_name=self.name,
            severity=self.empty_severity,
            step=ctx.step,
            timeline_id=ctx.timeline_id,
            subject_key="structural:empty",
            message=(
                f"Target text is empty while source_text contains {src_len} character(s)."
            ),
            evidence={
                "source_chars": src_len,
                "target_chars": 0,
            },
            suggestion="Provide a complete translation of the source text.",
        )

    def _length_issues(
        self,
        ctx: VerifyContext,
        *,
        src_len: int,
        tgt_len: int,
        length_ratio: float,
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        if src_len >= self.min_source_chars:
            if self.min_length_ratio is not None and length_ratio < self.min_length_ratio:
                issues.append(
                    make_issue(
                        code="translation_truncated",
                        rule_name=self.name,
                        severity=self.truncation_severity,
                        step=ctx.step,
                        timeline_id=ctx.timeline_id,
                        subject_key="structural:length_low",
                        message=(
                            f"Target text is severely shorter than source_text "
                            f"({tgt_len} vs {src_len} chars, ratio {length_ratio:.2f} < "
                            f"{self.min_length_ratio:.2f}); possible omission or truncation."
                        ),
                        evidence={
                            "source_chars": src_len,
                            "target_chars": tgt_len,
                            "length_ratio": round(length_ratio, 3),
                            "min_length_ratio": self.min_length_ratio,
                        },
                        suggestion=(
                            "Check for omitted sentences or truncated ending and translate "
                            "all content from the source text."
                        ),
                    )
                )
            elif self.max_length_ratio is not None and length_ratio > self.max_length_ratio:
                issues.append(
                    make_issue(
                        code="translation_bloated",
                        rule_name=self.name,
                        severity=self.bloat_severity,
                        step=ctx.step,
                        timeline_id=ctx.timeline_id,
                        subject_key="structural:length_high",
                        message=(
                            f"Target text is unusually longer than source_text "
                            f"({tgt_len} vs {src_len} chars, ratio {length_ratio:.2f} > "
                            f"{self.max_length_ratio:.2f}); possible repetition or hallucination."
                        ),
                        evidence={
                            "source_chars": src_len,
                            "target_chars": tgt_len,
                            "length_ratio": round(length_ratio, 3),
                            "max_length_ratio": self.max_length_ratio,
                        },
                        suggestion=(
                            "Remove duplicated or hallucinated text not present in the source text."
                        ),
                    )
                )
        return issues

    def _paragraph_issues(
        self, ctx: VerifyContext, src_clean: str, tgt_clean: str
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        if self.min_paragraph_ratio is not None:
            src_paras = [p for p in _PARAGRAPH_SPLIT_RE.split(src_clean) if p.strip()]
            tgt_paras = [p for p in _PARAGRAPH_SPLIT_RE.split(tgt_clean) if p.strip()]
            if len(src_paras) >= self.min_source_paragraphs:
                para_ratio = len(tgt_paras) / len(src_paras)
                if para_ratio < self.min_paragraph_ratio:
                    issues.append(
                        make_issue(
                            code="paragraph_collapse",
                            rule_name=self.name,
                            severity=self.structure_severity,
                            step=ctx.step,
                            timeline_id=ctx.timeline_id,
                            subject_key="structural:paragraphs",
                            message=(
                                f"Paragraph count collapsed from {len(src_paras)} in source_text "
                                f"to {len(tgt_paras)} in target_text (ratio {para_ratio:.2f} < "
                                f"{self.min_paragraph_ratio:.2f})."
                            ),
                            evidence={
                                "source_paragraphs": len(src_paras),
                                "target_paragraphs": len(tgt_paras),
                                "paragraph_ratio": round(para_ratio, 3),
                                "min_paragraph_ratio": self.min_paragraph_ratio,
                            },
                            suggestion=(
                                "Preserve the paragraph structure of the source text and verify "
                                "no paragraphs were omitted."
                            ),
                        )
                    )
        return issues

    def _sentence_issues(
        self, ctx: VerifyContext, src_clean: str, tgt_clean: str
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        if self.min_sentence_ratio is not None:
            src_sents = _count_sentences(src_clean)
            tgt_sents = _count_sentences(tgt_clean)
            if src_sents >= self.min_source_sentences:
                sent_ratio = tgt_sents / src_sents
                if sent_ratio < self.min_sentence_ratio:
                    issues.append(
                        make_issue(
                            code="sentence_collapse",
                            rule_name=self.name,
                            severity=self.structure_severity,
                            step=ctx.step,
                            timeline_id=ctx.timeline_id,
                            subject_key="structural:sentences",
                            message=(
                                f"Sentence count collapsed from {src_sents} in source_text "
                                f"to {tgt_sents} in target_text (ratio {sent_ratio:.2f} < "
                                f"{self.min_sentence_ratio:.2f})."
                            ),
                            evidence={
                                "source_sentences": src_sents,
                                "target_sentences": tgt_sents,
                                "sentence_ratio": round(sent_ratio, 3),
                                "min_sentence_ratio": self.min_sentence_ratio,
                            },
                            suggestion=(
                                "Verify that no sentences were omitted or overly condensed "
                                "compared to the source text."
                            ),
                        )
                    )
        return issues

    def check(self, ctx: VerifyContext) -> list[VerificationIssue]:
        src_clean = strip_ignored_spans(
            ctx.source_text, ctx.ignore_patterns, normalizer=ctx.text_normalizer
        ).strip()
        if not src_clean:
            return []

        tgt_clean = strip_ignored_spans(
            ctx.target_text, ctx.ignore_patterns, normalizer=ctx.text_normalizer
        ).strip()
        if not tgt_clean:
            return [self._build_empty_issue(ctx, len(src_clean))]

        src_len = len(src_clean)
        tgt_len = len(tgt_clean)
        length_ratio = tgt_len / src_len
        issues = self._length_issues(
            ctx, src_len=src_len, tgt_len=tgt_len, length_ratio=length_ratio
        )
        issues.extend(self._paragraph_issues(ctx, src_clean, tgt_clean))
        issues.extend(self._sentence_issues(ctx, src_clean, tgt_clean))
        return issues
