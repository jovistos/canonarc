"""Layer 3 LLM-backed Gate-2 voice quality scoring.

Layer 2 owns the ``VoiceQualityScorer`` protocol and deterministic scoring helpers;
the ``JsonCompletionClient`` adapter lives here so ``canonarc.voice`` never imports
``extractors``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ..extractors import (
    JsonCompletionClient,
    TokenUsage,
    call_and_parse_json,
    strip_json_fences,
    validate_json_completion_client,
)
from ..models import DialogueCandidate, StepContext
from ..voice import (
    VoiceQualityScorer,
    VoiceScoreResult,
    coerce_voice_score_result,
    score_voice_candidates_batch,
)


def _parse_llm_voice_scores(
    raw: str | dict[str, Any] | list[Any],
    candidates: Sequence[DialogueCandidate],
) -> dict[str, VoiceScoreResult]:
    """Parses a batched LLM JSON response into candidate_id -> VoiceScoreResult."""
    parsed: Any = raw
    if isinstance(raw, str):
        cleaned = strip_json_fences(raw).strip()
        parsed = json.loads(cleaned)

    if isinstance(parsed, dict):
        container: Any = (
            parsed.get("items")
            or parsed.get("scores")
            or parsed.get("results")
            or next((v for v in parsed.values() if isinstance(v, list)), [])
        )
    elif isinstance(parsed, list):
        container = parsed
    else:
        raise ValueError(f"Unsupported LLM voice score payload: {type(parsed).__name__}")

    valid_ids = {c.candidate_id for c in candidates}
    results: dict[str, VoiceScoreResult] = {}
    if not isinstance(container, list):
        return results

    for pos, entry in enumerate(container):
        if not isinstance(entry, dict):
            continue
        cid_raw = entry.get("candidate_id")
        if isinstance(cid_raw, str) and cid_raw in valid_ids:
            cid = cid_raw
        elif isinstance(entry.get("id"), int) and 0 <= entry["id"] < len(candidates):
            cid = candidates[entry["id"]].candidate_id
        elif pos < len(candidates) and candidates[pos].candidate_id not in results:
            cid = candidates[pos].candidate_id
        else:
            continue

        raw_score = entry.get("score")
        if not isinstance(raw_score, (int, float)):
            continue
        reason = str(entry.get("reason") or "").strip()
        raw_updates = entry.get("metadata_updates") or entry.get("metadata") or {}
        updates: dict[str, str] = {}
        if isinstance(raw_updates, Mapping):
            for k, v in raw_updates.items():
                ks, vs = str(k).strip(), str(v).strip()
                if ks and vs:
                    updates[ks] = vs
        for direct_key in ("tone", "register"):
            val = entry.get(direct_key)
            if isinstance(val, str) and val.strip() and direct_key not in updates:
                updates[direct_key] = val.strip()

        results[cid] = coerce_voice_score_result(
            VoiceScoreResult(score=float(raw_score), reason=reason, metadata_updates=updates)
        )
    return results


class LLMVoiceQualityScorer:
    """Optional LLM-backed Gate-2 voice quality judge backed by any JsonCompletionClient."""

    DEFAULT_SYSTEM_PROMPT = (
        "You are a strict literary voice-bank curator performing Gate-2 quality scoring. "
        "Grade each dialogue candidate from 0.0 to 10.0 on: (1) distinctive character voice "
        "and natural phrasing, (2) adherence to the expected interpersonal register/tone, and "
        "(3) fidelity if source_text is provided. Reserve scores >= 8.0 for strong, reusable "
        "voice anchors free of artifacts or register errors. "
        'Respond ONLY with valid JSON: {"items": [{"candidate_id": "...", "score": 8.5, '
        '"reason": "short justification", "metadata_updates": {}}]}.'
    )

    def __init__(
        self,
        extractor: JsonCompletionClient,
        *,
        batch_size: int = 15,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        max_retries: int = 1,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        fallback_scorer: VoiceQualityScorer | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        self.extractor: JsonCompletionClient = validate_json_completion_client(extractor)
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max(0, max_retries)
        self.system_prompt = system_prompt
        self.fallback_scorer = fallback_scorer
        self.api_calls: int = 0
        self.last_usage: TokenUsage = TokenUsage()
        self.total_usage: TokenUsage = TokenUsage()

    def _build_batch_prompt(
        self,
        candidates: Sequence[DialogueCandidate],
        metadatas: Sequence[dict[str, str]],
    ) -> str:
        payload = [
            {
                "candidate_id": c.candidate_id,
                "speaker_id": c.speaker_id,
                "addressee_id": c.addressee_id,
                "expected_metadata": meta,
                "text": c.text,
                **({"source_text": c.source_text} if c.source_text else {}),
            }
            for c, meta in zip(candidates, metadatas)
        ]
        return (
            "Score each dialogue candidate below from 0.0 to 10.0. "
            "Preserve every candidate_id exactly.\n"
            f"Candidates:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

    def score_candidates_batch(
        self,
        candidates: Sequence[DialogueCandidate],
        metadatas: Sequence[dict[str, str]],
        *,
        context: StepContext | None = None,
    ) -> list[VoiceScoreResult]:
        if not candidates:
            return []
        if len(candidates) != len(metadatas):
            raise ValueError("candidates and metadatas must have the same length.")

        resolved: dict[str, VoiceScoreResult] = {}
        for start in range(0, len(candidates), self.batch_size):
            chunk_cands = candidates[start : start + self.batch_size]
            chunk_metas = metadatas[start : start + self.batch_size]
            prompt = self._build_batch_prompt(chunk_cands, chunk_metas)

            def _parse_chunk(
                content: str,
                *,
                cands: Sequence[DialogueCandidate] = chunk_cands,
            ) -> dict[str, VoiceScoreResult]:
                return _parse_llm_voice_scores(content, cands)

            def _on_attempt(attempt_usage: TokenUsage) -> None:
                self.api_calls += 1
                self.last_usage = attempt_usage
                self.total_usage.add(attempt_usage)

            try:
                parsed_chunk, _, _ = call_and_parse_json(
                    self.extractor,
                    prompt,
                    _parse_chunk,
                    system_prompt=self.system_prompt,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    max_retries=self.max_retries,
                    append_error_feedback=False,
                    on_attempt=_on_attempt,
                )
            except Exception:
                if self.fallback_scorer is not None:
                    fallback_res = score_voice_candidates_batch(
                        self.fallback_scorer, chunk_cands, chunk_metas, context=context
                    )
                    for c, res in zip(chunk_cands, fallback_res):
                        resolved[c.candidate_id] = res
                    continue
                raise
            resolved.update(parsed_chunk)

        out: list[VoiceScoreResult] = []
        for cand, meta in zip(candidates, metadatas):
            if cand.candidate_id in resolved:
                out.append(resolved[cand.candidate_id])
            elif self.fallback_scorer is not None:
                out.append(
                    coerce_voice_score_result(
                        self.fallback_scorer.score_candidate(cand, metadata=meta, context=context)
                    )
                )
            else:
                out.append(VoiceScoreResult(score=0.0, reason="missing_from_llm_response"))
        return out

    def score_candidate(
        self,
        candidate: DialogueCandidate,
        *,
        metadata: dict[str, str],
        context: StepContext | None = None,
    ) -> VoiceScoreResult:
        return self.score_candidates_batch([candidate], [metadata], context=context)[0]
