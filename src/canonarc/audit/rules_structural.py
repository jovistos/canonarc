from __future__ import annotations

import re
from collections import Counter  # noqa: F401  (re-exported for compatibility)
from collections.abc import Sequence

from rapidfuzz import fuzz

from ..text_masking import (  # noqa: F401  (re-exported for compatibility)
    COMMON_PLACEHOLDER_PATTERNS,
    compile_ignore_patterns,
    mask_ignored_spans,
    strip_ignored_spans,
)
from .models import AuditContext, AuditIssue, AuditSeverity
from .rules_placeholder import (  # noqa: F401  (re-exported for compatibility)
    _DIGITS_RE,
    PlaceholderPreservationRule,
    _extract_placeholder_hits,
    _mutation_pair_score,
)
from .text_utils import _extract_snippet, _mask_spans, _phrase_pattern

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

    def __init__(
        self,
        *,
        severity: AuditSeverity = "error",
        paragraph_severity: AuditSeverity = "error",
        similarity_threshold: float = 92.0,
        min_chars: int = 25,
        min_words: int = 5,
        check_paragraphs: bool = True,
        min_paragraph_words: int = 6,
        exempt_entity_names: bool = True,
        snippet_radius: int = 40,
    ) -> None:
        self.severity: AuditSeverity = severity
        self.paragraph_severity: AuditSeverity = paragraph_severity
        self.similarity_threshold = similarity_threshold
        self.min_chars = min_chars
        self.min_words = min_words
        self.check_paragraphs = check_paragraphs
        self.min_paragraph_words = min_paragraph_words
        self.exempt_entity_names = exempt_entity_names
        self.snippet_radius = snippet_radius

    def _exempt_phrases(self, ctx: AuditContext) -> list[str]:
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

    def _build_echo_issue(self, ctx: AuditContext, sim: float, norm_src: str) -> AuditIssue:
        snippet_src = ctx.target_snippet_text
        return AuditIssue(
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
        ctx: AuditContext,
        src_paras: Sequence[str],
        norm_tgt_paras: Sequence[tuple[str, int, int]],
        snippet_text: str,
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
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
                        AuditIssue(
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

    def check(self, ctx: AuditContext) -> list[AuditIssue]:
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
        empty_severity: AuditSeverity = "error",
        truncation_severity: AuditSeverity = "error",
        bloat_severity: AuditSeverity = "warning",
        structure_severity: AuditSeverity = "warning",
    ) -> None:
        self.min_length_ratio = min_length_ratio
        self.max_length_ratio = max_length_ratio
        self.min_source_chars = min_source_chars
        self.min_paragraph_ratio = min_paragraph_ratio
        self.min_source_paragraphs = min_source_paragraphs
        self.min_sentence_ratio = min_sentence_ratio
        self.min_source_sentences = min_source_sentences
        self.empty_severity: AuditSeverity = empty_severity
        self.truncation_severity: AuditSeverity = truncation_severity
        self.bloat_severity: AuditSeverity = bloat_severity
        self.structure_severity: AuditSeverity = structure_severity

    def _build_empty_issue(self, ctx: AuditContext, src_len: int) -> AuditIssue:
        return AuditIssue(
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
        ctx: AuditContext,
        *,
        src_len: int,
        tgt_len: int,
        length_ratio: float,
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
        if src_len >= self.min_source_chars:
            if self.min_length_ratio is not None and length_ratio < self.min_length_ratio:
                issues.append(
                    AuditIssue(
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
                    AuditIssue(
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
        self, ctx: AuditContext, src_clean: str, tgt_clean: str
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
        if self.min_paragraph_ratio is not None:
            src_paras = [p for p in _PARAGRAPH_SPLIT_RE.split(src_clean) if p.strip()]
            tgt_paras = [p for p in _PARAGRAPH_SPLIT_RE.split(tgt_clean) if p.strip()]
            if len(src_paras) >= self.min_source_paragraphs:
                para_ratio = len(tgt_paras) / len(src_paras)
                if para_ratio < self.min_paragraph_ratio:
                    issues.append(
                        AuditIssue(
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
        self, ctx: AuditContext, src_clean: str, tgt_clean: str
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
        if self.min_sentence_ratio is not None:
            src_sents = _count_sentences(src_clean)
            tgt_sents = _count_sentences(tgt_clean)
            if src_sents >= self.min_source_sentences:
                sent_ratio = tgt_sents / src_sents
                if sent_ratio < self.min_sentence_ratio:
                    issues.append(
                        AuditIssue(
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

    def check(self, ctx: AuditContext) -> list[AuditIssue]:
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
