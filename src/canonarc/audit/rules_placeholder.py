from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from rapidfuzz import fuzz

from ..text_masking import (
    COMMON_PLACEHOLDER_PATTERNS,
    compile_ignore_patterns,
    mask_ignored_spans,
)
from .models import AuditContext, AuditIssue, AuditSeverity
from .text_utils import _extract_snippet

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

    def __init__(
        self,
        *,
        patterns: Sequence[str | re.Pattern[str]] | None = None,
        use_context_ignore_patterns: bool = False,
        check_order: bool = False,
        missing_severity: AuditSeverity = "error",
        unexpected_severity: AuditSeverity = "error",
        duplicated_severity: AuditSeverity = "error",
        order_severity: AuditSeverity = "warning",
        snippet_radius: int = 30,
    ) -> None:
        self._explicit_patterns: tuple[re.Pattern[str], ...] | None = (
            compile_ignore_patterns(patterns) if patterns is not None else None
        )
        self.use_context_ignore_patterns = use_context_ignore_patterns
        self.check_order = check_order
        self.missing_severity: AuditSeverity = missing_severity
        self.unexpected_severity: AuditSeverity = unexpected_severity
        self.duplicated_severity: AuditSeverity = duplicated_severity
        self.order_severity: AuditSeverity = order_severity
        self.snippet_radius = snippet_radius

    def _resolve_patterns(self, ctx: AuditContext) -> tuple[re.Pattern[str], ...]:
        if self._explicit_patterns is not None:
            return self._explicit_patterns
        if self.use_context_ignore_patterns:
            return ctx.ignore_patterns
        return COMMON_PLACEHOLDER_PATTERNS

    def _pair_mutated_placeholders(
        self,
        ctx: AuditContext,
        *,
        missing: Counter[str],
        extra: Counter[str],
        src_counts: Counter[str],
        tgt_counts: Counter[str],
        src_pat_by_tok: dict[str, int],
        tgt_pat_by_tok: dict[str, int],
        tgt_first_span: dict[str, tuple[int, int]],
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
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
                AuditIssue(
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
        ctx: AuditContext,
        *,
        missing: Counter[str],
        src_counts: Counter[str],
        tgt_counts: Counter[str],
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
        for tok, count in missing.items():
            if count <= 0:
                continue
            issues.append(
                AuditIssue(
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
        ctx: AuditContext,
        *,
        extra: Counter[str],
        src_counts: Counter[str],
        tgt_counts: Counter[str],
        tgt_first_span: dict[str, tuple[int, int]],
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
        for tok, count in extra.items():
            if count <= 0:
                continue
            t_start, t_end = tgt_first_span[tok]
            snippet = _extract_snippet(ctx.target_text, t_start, t_end, self.snippet_radius)
            if src_counts[tok] > 0:
                issues.append(
                    AuditIssue(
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
                    AuditIssue(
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
        ctx: AuditContext,
        src_hits: Sequence[tuple[str, int, int, int]],
        tgt_hits: Sequence[tuple[str, int, int, int]],
    ) -> AuditIssue | None:
        src_seq = [tok for tok, _, _, _ in src_hits]
        tgt_seq = [tok for tok, _, _, _ in tgt_hits]
        if src_seq == tgt_seq:
            return None
        return AuditIssue(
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

    def check(self, ctx: AuditContext) -> list[AuditIssue]:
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
