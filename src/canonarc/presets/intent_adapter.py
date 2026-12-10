"""Layer 3 composable prompt adapter that appends situated intent directives.

``SituatedPromptAdapter`` wraps any existing ``PromptAdapter`` without changing
the ``ContextRenderer.render(ctx)`` contract. Callers opt into the richer
``render_turn(...)`` method when they have a digest/intent to project.
"""

from __future__ import annotations

from typing import Any

from ..models import SituatedDigest, SituatedIntent, StepContext
from ..policy import WorldPolicy
from ..workflows.extraction import PromptAdapter
from .adapters import ContextRenderer

DEFAULT_SITUATED_SECTION_HEADER = "#### Situated Subtext & Response Directives:"


def _compact(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}={_compact(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_compact(v) for v in value) + "]"
    return str(value)


def _format_trajectory_lines(digest: SituatedDigest) -> list[str]:
    lines: list[str] = []
    for cue in digest.trajectories:
        shift_text = ", ".join(
            f"{key}: {_compact(prior)} -> {_compact(current)}"
            for key, (prior, current) in cue.shifts.items()
        )
        detail: list[str] = []
        if cue.prior_step is not None:
            detail.append(f"at step {cue.prior_step}")
        if cue.caused_by_episode_id:
            caused = cue.caused_by_episode_id
            if cue.caused_by_summary:
                caused += f" ({cue.caused_by_summary})"
            detail.append(f"caused by {caused}")
        elif cue.caused_by_summary:
            detail.append(cue.caused_by_summary)
        if cue.reason:
            detail.append(f"because {cue.reason}")
        suffix = f" [{'; '.join(detail)}]" if detail else ""
        lines.append(f"- {cue.subject_key}: {shift_text}{suffix}")
    return lines


def _format_facade_lines(digest: SituatedDigest) -> list[str]:
    return [
        f"- toward {cue.target_id}: inner stance {_compact(cue.inner_stance)} "
        f"vs. outer facade {_compact(cue.outer_facade)}"
        for cue in digest.facade_divergences
    ]


def _format_bystander_lines(digest: SituatedDigest) -> list[str]:
    lines: list[str] = []
    for cue in digest.bystander_cues:
        for episode_id in cue.unshared_episode_ids:
            lines.append(
                f"- {cue.bystander_id} does not know episode {episode_id} "
                "— do not reveal it."
            )
        for target in cue.divergent_targets:
            lines.append(
                f"- {cue.bystander_id} holds a stale/divergent belief about {target} "
                "— do not assume they know the truth."
            )
    return lines


def _format_digest_body(digest: SituatedDigest) -> list[str]:
    lines: list[str] = [f"- Perspective: **{digest.focal_entity_id}** (step {digest.step})"]
    if digest.co_present_ids:
        lines.append(f"- Co-present: {', '.join(digest.co_present_ids)}")
    if digest.private_state:
        lines.append(f"- Private internal state (do not reveal): {_compact(digest.private_state)}")

    trajectory_lines = _format_trajectory_lines(digest)
    if trajectory_lines:
        lines.append("- Recent state shifts:")
        lines.extend(f"  {line}" for line in trajectory_lines)

    facade_lines = _format_facade_lines(digest)
    if facade_lines:
        lines.append("- Inner stance vs. outer facade:")
        lines.extend(f"  {line}" for line in facade_lines)

    bystander_lines = _format_bystander_lines(digest)
    if bystander_lines:
        lines.append("- Bystander awareness warnings:")
        lines.extend(f"  {line}" for line in bystander_lines)

    if digest.unobserved_gap_count:
        lines.append(f"- Unobserved gaps: {digest.unobserved_gap_count}")
    return lines


def _format_intent_body(intent: SituatedIntent) -> list[str]:
    lines: list[str] = [
        f"- Perspective: **{intent.focal_entity_id}**",
        f"- Stance Mode: **{intent.stance_mode}**",
        f"- Appraisal: {intent.appraisal.strip() or '(none)'}",
    ]
    if intent.active_tensions:
        lines.append(f"- Active Tensions: {'; '.join(intent.active_tensions)}")
    if intent.behavioral_goals:
        lines.append("- Behavioral Goals:")
        lines.extend(f"  - {goal}" for goal in intent.behavioral_goals)
    if intent.must_conceal_or_avoid:
        lines.append("- Do Not Reveal / Avoid:")
        lines.extend(f"  - {item}" for item in intent.must_conceal_or_avoid)
    return lines


def format_situated_block(
    *,
    digest: SituatedDigest | None = None,
    intent: SituatedIntent | None = None,
    section_header: str = DEFAULT_SITUATED_SECTION_HEADER,
    include_digest_when_no_intent: bool = True,
) -> str:
    """Renders a compact directive block, or ``""`` when there is nothing actionable."""
    if intent is not None:
        body = _format_intent_body(intent)
    elif digest is not None and include_digest_when_no_intent:
        # "Routine" means no private state, trajectory, facade split, bystander
        # secrecy, and no unobserved gaps. Co-presence alone is not actionable.
        if not (digest.requires_synthesis or digest.unobserved_gap_count):
            return ""
        body = _format_digest_body(digest)
    else:
        return ""
    return section_header + "\n" + "\n".join(body)


class SituatedPromptAdapter:
    """Composable ``PromptAdapter`` decorator appending situated digest / intent directives."""

    def __init__(
        self,
        base: PromptAdapter,
        *,
        include_digest_when_no_intent: bool = True,
        section_header: str = DEFAULT_SITUATED_SECTION_HEADER,
    ) -> None:
        self.base = base
        self.include_digest_when_no_intent = include_digest_when_no_intent
        self.section_header = section_header

    def extraction_instructions(self) -> str:
        return self.base.extraction_instructions()

    def extraction_schema(self, config: WorldPolicy) -> dict[str, Any]:
        return self.base.extraction_schema(config)

    def render(self, ctx: StepContext) -> str:
        """Pure ``ContextRenderer`` conformance: delegates without extra sections."""
        return self.base.render(ctx)

    def render_turn(
        self,
        ctx: StepContext,
        *,
        digest: SituatedDigest | None = None,
        intent: SituatedIntent | None = None,
    ) -> str:
        base_text = self.base.render(ctx)
        block = format_situated_block(
            digest=digest,
            intent=intent,
            section_header=self.section_header,
            include_digest_when_no_intent=self.include_digest_when_no_intent,
        )
        if not block:
            return base_text
        if not base_text:
            return block
        return f"{base_text}\n\n{block}"


__all__ = [
    "DEFAULT_SITUATED_SECTION_HEADER",
    "ContextRenderer",
    "PromptAdapter",
    "SituatedPromptAdapter",
    "format_situated_block",
]
