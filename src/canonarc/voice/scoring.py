from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..models import DialogueCandidate, StepContext

_ARTIFACT_RE = re.compile(r"(\[[^\]]*\]|\{[^}]*\}|<[^>]*>|https?://|\b(?:TODO|FIXME|TBD)\b)", re.IGNORECASE)
_EXCESSIVE_PUNCT_RE = re.compile(r"([!?]{3,}|\.{4,})")
_EXPRESSIVE_PUNCT_RE = re.compile(r"[!?—…;:！？]")
_CLAUSE_PUNCT_RE = re.compile(r"[,،、;:]|[.!?。！？]\s+\S")


@dataclass(frozen=True)
class VoiceScoreResult:
    """Structured result returned by a Gate-2 VoiceQualityScorer."""

    score: float
    reason: str = ""
    metadata_updates: dict[str, str] = field(default_factory=dict)


class VoiceQualityScorer(Protocol):
    """Protocol for Gate-2 voice exemplar quality scoring (0.0 to 10.0)."""

    def score_candidate(
        self,
        candidate: DialogueCandidate,
        *,
        metadata: dict[str, str],
        context: StepContext | None = None,
    ) -> float | VoiceScoreResult: ...


def _coerce_voice_score_result(raw: float | VoiceScoreResult) -> VoiceScoreResult:
    if isinstance(raw, VoiceScoreResult):
        clamped = round(max(0.0, min(10.0, float(raw.score))), 3)
        clean_updates = {
            str(k).strip(): str(v).strip()
            for k, v in raw.metadata_updates.items()
            if str(k).strip() and str(v).strip()
        }
        return VoiceScoreResult(
            score=clamped,
            reason=str(raw.reason or "").strip(),
            metadata_updates=clean_updates,
        )
    if isinstance(raw, (int, float)):
        clamped = round(max(0.0, min(10.0, float(raw))), 3)
        return VoiceScoreResult(score=clamped)
    raise TypeError(f"VoiceQualityScorer must return float or VoiceScoreResult, got {type(raw).__name__}")


def score_voice_candidates_batch(
    scorer: VoiceQualityScorer,
    candidates: Sequence[DialogueCandidate],
    metadatas: Sequence[dict[str, str]],
    *,
    context: StepContext | None = None,
) -> list[VoiceScoreResult]:
    """Dispatches to `scorer.score_candidates_batch()` when available, with per-item fallback."""
    if not candidates:
        return []
    if len(candidates) != len(metadatas):
        raise ValueError("candidates and metadatas must have the same length.")
    batch_fn = getattr(scorer, "score_candidates_batch", None)
    if callable(batch_fn):
        raw_results = batch_fn(candidates, metadatas, context=context)
        return [_coerce_voice_score_result(r) for r in raw_results]
    return [
        _coerce_voice_score_result(
            scorer.score_candidate(cand, metadata=meta, context=context)
        )
        for cand, meta in zip(candidates, metadatas)
    ]


class HeuristicVoiceQualityScorer:
    """Zero-LLM deterministic Gate-2 voice quality scorer (0.0 to 10.0)."""

    def __init__(
        self,
        *,
        optimal_min_words: int = 16,
        optimal_max_words: int = 45,
        distinctiveness_weight: float = 4.2,
        lexical_diversity_weight: float = 2.3,
        length_weight: float = 1.5,
        attribution_weight: float = 1.2,
        expressiveness_weight: float = 0.8,
        artifact_penalty: float = 2.5,
    ) -> None:
        self.optimal_min_words = optimal_min_words
        self.optimal_max_words = optimal_max_words
        self.distinctiveness_weight = distinctiveness_weight
        self.lexical_diversity_weight = lexical_diversity_weight
        self.length_weight = length_weight
        self.attribution_weight = attribution_weight
        self.expressiveness_weight = expressiveness_weight
        self.artifact_penalty = artifact_penalty

    def _length_score(self, word_count: int) -> float:
        if self.optimal_min_words <= word_count <= self.optimal_max_words:
            return self.length_weight
        if word_count < self.optimal_min_words:
            floor_words = max(1, self.optimal_min_words - 4)
            ratio = max(0.0, (word_count - floor_words) / max(1, self.optimal_min_words - floor_words))
            return self.length_weight * (0.60 + 0.40 * ratio)
        excess = word_count - self.optimal_max_words
        taper = max(0.55, 1.0 - (excess / max(1, self.optimal_max_words)) * 0.45)
        return self.length_weight * taper

    def score_candidate(
        self,
        candidate: DialogueCandidate,
        *,
        metadata: dict[str, str],
        context: StepContext | None = None,
    ) -> VoiceScoreResult:
        del context
        reasons: list[str] = []

        dist = max(0.0, min(1.0, float(candidate.distinctiveness_score)))
        norm_dist = max(0.0, min(1.0, (dist - 0.30) / 0.45))
        lex = max(0.0, min(1.0, float(candidate.lexical_diversity)))
        score = norm_dist * self.distinctiveness_weight + lex * self.lexical_diversity_weight
        score += self._length_score(candidate.word_count)

        attr_frac = 0.0
        if candidate.speaker_id:
            attr_frac += 0.50
        else:
            reasons.append("missing_speaker")
        if candidate.addressee_id:
            attr_frac += 0.35
        if any(str(v).strip() for v in metadata.values()):
            attr_frac += 0.15
        score += attr_frac * self.attribution_weight

        text = candidate.text.strip()
        expr_frac = 0.0
        if _EXPRESSIVE_PUNCT_RE.search(text):
            expr_frac += 0.50
        if _CLAUSE_PUNCT_RE.search(text):
            expr_frac += 0.50
        score += expr_frac * self.expressiveness_weight

        if _ARTIFACT_RE.search(text):
            score -= self.artifact_penalty
            reasons.append("template_or_markup_artifact")
        if _EXCESSIVE_PUNCT_RE.search(text):
            score -= 0.8
            reasons.append("excessive_punctuation")
        if "\n" in text:
            score -= 0.6
            reasons.append("multiline_span")

        clamped = round(max(0.0, min(10.0, score)), 3)
        return VoiceScoreResult(
            score=clamped,
            reason=", ".join(reasons) if reasons else "heuristic_score",
        )


class CallableVoiceQualityScorer:
    """Adapter turning any Python callable into a Gate-2 VoiceQualityScorer."""

    def __init__(
        self,
        fn: Callable[..., float | int | VoiceScoreResult],
    ) -> None:
        self.fn = fn
        self._params = list(inspect.signature(fn).parameters.values())

    def score_candidate(
        self,
        candidate: DialogueCandidate,
        *,
        metadata: dict[str, str],
        context: StepContext | None = None,
    ) -> VoiceScoreResult:
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in self._params)
        accepts_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in self._params)
        positional = [
            p
            for p in self._params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        param_names = {p.name for p in self._params}

        if accepts_kwargs:
            raw = self.fn(candidate, metadata=metadata, context=context)
        elif accepts_varargs or len(positional) >= 3:
            raw = self.fn(candidate, metadata, context)
        elif len(positional) == 2:
            raw = self.fn(candidate, metadata)
        elif len(positional) == 1:
            kwargs: dict[str, Any] = {}
            if "metadata" in param_names:
                kwargs["metadata"] = metadata
            if "context" in param_names:
                kwargs["context"] = context
            raw = self.fn(candidate, **kwargs)
        else:
            raw = self.fn(candidate)
        return _coerce_voice_score_result(raw)
