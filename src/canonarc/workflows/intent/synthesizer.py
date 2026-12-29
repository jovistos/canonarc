"""LLM-backed situated intent synthesizer (Layer 3)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Literal, Protocol, runtime_checkable

from ...extractors import (
    JsonCompletionClient,
    TokenUsage,
    call_and_parse_json,
    coerce_json_content,
    strip_json_fences,
    validate_json_completion_client,
)
from ...models import SituatedDigest, SituatedIntent, StepContext
from .digest import find_context_entity

IntentSynthesisMode = Literal["auto", "always", "deterministic"]

_INTENT_SYNTHESIS_SYSTEM_PROMPT = (
    "You are a precise narrative intent synthesizer for a single focal character. "
    "Given that character's private state, causal state shifts, facade splits, and "
    "subjective beliefs about what co-present bystanders do and do not know, infer "
    "the character's behavioral stance for the incoming turn.\n"
    "Rules:\n"
    "1. Use ONLY the provided evidence. Never invent events, motives, secrets, or "
    "hidden hostility that the state does not support.\n"
    "2. If the stimulus is routine and no active tension, secrecy, or facade conflict "
    "applies, set stance_mode='direct', active_tensions=[], and "
    "must_conceal_or_avoid=[]. Never invent hidden hostility or subtext unsupported "
    "by the provided state.\n"
    "3. Express behavioral_goals as concise tactical/emotional directives, never "
    "quoted dialogue lines.\n"
    "4. relevant_episode_ids may only contain episode IDs listed in the prompt.\n"
    "5. voice_overrides carry dyadic register/tone constraints (e.g. register='Vi', "
    "tone='cold') and must be deduplicated by addressee_id.\n"
    "6. Return ONLY a valid JSON object with schema:\n"
    '{"focal_entity_id": "<id>", "stance_mode": '
    '"direct|guarded|deflecting|concealing|confrontational", '
    '"appraisal": "<short first-person appraisal>", "active_tensions": ["..."], '
    '"relevant_episode_ids": ["<episode_id>", ...], "behavioral_goals": ["..."], '
    '"must_conceal_or_avoid": ["..."], '
    '"voice_overrides": [{"addressee_id": "<id or null>", '
    '"constraints": {"register": "<value>", "tone": "<value>"}}]}'
)


@runtime_checkable
class IntentSynthesizer(Protocol):
    """Protocol for any component that turns a situated digest into an intent."""

    def synthesize(
        self,
        ctx: StepContext,
        digest: SituatedDigest,
        *,
        stimulus: str = "",
    ) -> SituatedIntent: ...


def _format_mapping(value: Mapping[str, Any]) -> str:
    if not value:
        return "{}"
    return json.dumps(dict(value), ensure_ascii=False, default=str, sort_keys=True)


def _format_bystander_gap_lines(digest: SituatedDigest) -> list[str]:
    lines: list[str] = []
    for cue in digest.bystander_cues:
        for episode_id in cue.unshared_episode_ids:
            lines.append(
                f"- {cue.bystander_id} does not know episode {episode_id} "
                "(do not reveal its content)."
            )
        for target in cue.divergent_targets:
            lines.append(
                f"- {cue.bystander_id} holds a stale/divergent belief about {target} "
                "(do not assume they know the truth)."
            )
    return lines


def build_intent_synthesis_prompt(
    ctx: StepContext,
    digest: SituatedDigest,
    *,
    stimulus: str = "",
) -> tuple[str, str]:
    """Builds a prefix-cache-friendly (system_prompt, user_prompt) pair."""
    focal = find_context_entity(ctx, digest.focal_entity_id)
    lines: list[str] = [
        f"Focal entity: {digest.focal_entity_id}",
        f"Step: {digest.step}",
    ]
    if focal is not None:
        if focal.canonical_name:
            lines.append(f"Canonical name: {focal.canonical_name}")
        lines.append(f"Observable state: {_format_mapping(focal.state)}")
        lines.append(
            f"Private internal state (only the focal character knows this): "
            f"{_format_mapping(focal.private_state)}"
        )
    else:
        lines.append(
            "Observable state: (focal entity not present in the retrieved context)"
        )
        lines.append(f"Private internal state: {_format_mapping(digest.private_state)}")
    if digest.co_present_ids:
        lines.append(f"Co-present observers: {', '.join(digest.co_present_ids)}")
    else:
        lines.append("Co-present observers: none")

    lines.append("\nCausal state shifts:")
    if digest.trajectories:
        for cue in digest.trajectories:
            shift_text = ", ".join(
                f"{key}: {prior!r} -> {current!r}"
                for key, (prior, current) in cue.shifts.items()
            )
            meta: list[str] = []
            if cue.prior_step is not None:
                meta.append(f"prior step {cue.prior_step}")
            if cue.caused_by_episode_id:
                meta.append(f"caused by {cue.caused_by_episode_id}")
            if cue.reason:
                meta.append(f"reason: {cue.reason}")
            if cue.caused_by_summary:
                meta.append(f"episode summary: {cue.caused_by_summary}")
            suffix = f" [{'; '.join(meta)}]" if meta else ""
            lines.append(f"- {cue.subject_key}: {shift_text}{suffix}")
    else:
        lines.append("- none")

    lines.append("\nInner stance vs. outer facade:")
    if digest.facade_divergences:
        for facade_cue in digest.facade_divergences:
            lines.append(
                f"- toward {facade_cue.target_id}: "
                f"inner {_format_mapping(facade_cue.inner_stance)} "
                f"vs. outer facade {_format_mapping(facade_cue.outer_facade)}"
            )
    else:
        lines.append("- none")

    lines.append(
        "\nBystander epistemic gaps (subjective; the focal character believes "
        "these observers do not know or believe differently; never reveal):"
    )
    gap_lines = _format_bystander_gap_lines(digest)
    lines.extend(gap_lines or ["- none"])
    lines.append(f"\nUnobserved narrative gaps: {digest.unobserved_gap_count}")

    lines.append("\nRetrieved episodes:")
    if ctx.episodes:
        for ep in ctx.episodes:
            lines.append(f"- {ep.episode_id} (step {ep.step}): {ep.summary.strip()}")
    else:
        lines.append("- none")

    lines.append("\nIncoming stimulus:")
    lines.append(stimulus.strip() or "(none)")
    lines.append("\nReturn ONLY valid JSON.")
    return _INTENT_SYNTHESIS_SYSTEM_PROMPT, "\n".join(lines)


def _sanitize_intent(
    intent: SituatedIntent,
    ctx: StepContext,
    digest: SituatedDigest,
) -> SituatedIntent:
    valid_episode_ids = {ep.episode_id for ep in ctx.episodes}
    deduped_episode_ids: list[str] = []
    for episode_id in intent.relevant_episode_ids:
        if episode_id in valid_episode_ids and episode_id not in deduped_episode_ids:
            deduped_episode_ids.append(episode_id)

    seen_addressees: set[str | None] = set()
    deduped_overrides = []
    for override in intent.voice_overrides:
        if override.addressee_id in seen_addressees:
            continue
        seen_addressees.add(override.addressee_id)
        deduped_overrides.append(override)

    return intent.model_copy(
        update={
            "focal_entity_id": digest.focal_entity_id,
            "relevant_episode_ids": deduped_episode_ids,
            "voice_overrides": deduped_overrides,
        }
    )


class LLMIntentSynthesizer:
    """LLM-backed ``IntentSynthesizer`` reusing any ``JsonCompletionClient``."""

    def __init__(
        self,
        client: JsonCompletionClient,
        *,
        max_retries: int = 1,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.client: JsonCompletionClient = validate_json_completion_client(client)
        self.max_retries = max(0, int(max_retries))
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.last_usage: TokenUsage = TokenUsage()
        self.total_usage: TokenUsage = TokenUsage()

    def synthesize(
        self,
        ctx: StepContext,
        digest: SituatedDigest,
        *,
        stimulus: str = "",
    ) -> SituatedIntent:
        system_prompt, base_user_prompt = build_intent_synthesis_prompt(
            ctx, digest, stimulus=stimulus
        )

        def _parse(raw_content: Any) -> SituatedIntent:
            cleaned = strip_json_fences(coerce_json_content(raw_content))
            payload = json.loads(cleaned)
            if not isinstance(payload, Mapping):
                raise ValueError("Intent synthesis JSON must be an object.")
            intent = SituatedIntent.model_validate(payload)
            return _sanitize_intent(intent, ctx, digest)

        intent, session_usage, _ = call_and_parse_json(
            self.client,
            base_user_prompt,
            _parse,
            system_prompt=system_prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            max_retries=self.max_retries,
            retry_instruction="Return ONLY valid JSON matching the intent schema.",
        )
        self.last_usage = session_usage
        self.total_usage.add(session_usage)
        return intent


__all__ = [
    "IntentSynthesisMode",
    "IntentSynthesizer",
    "LLMIntentSynthesizer",
    "build_intent_synthesis_prompt",
]
