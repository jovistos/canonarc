"""Layer 0 value objects for situated intent synthesis.

These models are pure, JSON-serializable Pydantic objects. They describe what a
single focal character privately perceives at a step (the ``SituatedDigest``) and
the behavioral intentions distilled from it (the ``SituatedIntent``). Layer 0 has
no dependencies on retrieval, storage, prompting, or LLM clients.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MAX_BEHAVIORAL_GOALS = 4

StanceMode = Literal["direct", "guarded", "deflecting", "concealing", "confrontational"]


class BystanderEpistemicCue(BaseModel):
    """Subjective second-order secrecy warnings about one co-present bystander.

    Derived exclusively from ``timeline.epistemics.diff(focal, bystander,
    perspective="subjective")``; never from raw witnesses or omniscient awareness.
    """

    bystander_id: str
    unshared_episode_ids: list[str] = Field(
        default_factory=list,
        description="Retrieved episodes the focal character believes the bystander does not know",
    )
    divergent_targets: list[str] = Field(
        default_factory=list,
        description="Entity/edge/episode targets where the focal character believes the bystander is stale, false, deceived, or divergent",
    )


class StateTrajectoryCue(BaseModel):
    """A deterministic state shift (entity or outgoing edge) with causal provenance."""

    subject_key: str = Field(
        description="Entity ID or canonical edge key source_id:relation_type->target_id",
    )
    shifts: dict[str, tuple[Any, Any]] = Field(
        default_factory=dict,
        description="Changed keys mapped to (prior_value, current_value)",
    )
    prior_step: int | None = None
    caused_by_episode_id: str | None = None
    caused_by_summary: str | None = None
    reason: str | None = None


class FacadeDivergenceCue(BaseModel):
    """A target for whom the focal character's inner stance diverges from its outer facade."""

    target_id: str
    inner_stance: dict[str, Any] = Field(default_factory=dict)
    outer_facade: dict[str, Any] = Field(default_factory=dict)


class SituatedDigest(BaseModel):
    """Deterministic, POV-safe summary of everything situationally salient at a step."""

    focal_entity_id: str
    step: int
    co_present_ids: list[str] = Field(default_factory=list)
    private_state: dict[str, Any] = Field(default_factory=dict)
    trajectories: list[StateTrajectoryCue] = Field(default_factory=list)
    facade_divergences: list[FacadeDivergenceCue] = Field(default_factory=list)
    bystander_cues: list[BystanderEpistemicCue] = Field(default_factory=list)
    unobserved_gap_count: int = 0

    @property
    def requires_synthesis(self) -> bool:
        """Deterministic gate: True only when there is something worth synthesizing."""
        return bool(
            self.private_state
            or self.trajectories
            or self.facade_divergences
            or self.bystander_cues
        )


class DyadicVoiceOverride(BaseModel):
    """Register/tone constraints for one addressee (e.g. Vi/cold vs ti/furious)."""

    addressee_id: str | None = None
    constraints: dict[str, str] = Field(default_factory=dict)


class SituatedIntent(BaseModel):
    """LLM-synthesized (or deterministically supplied) behavioral intention for one turn."""

    focal_entity_id: str
    stance_mode: StanceMode = "direct"
    appraisal: str = ""
    active_tensions: list[str] = Field(default_factory=list)
    relevant_episode_ids: list[str] = Field(default_factory=list)
    behavioral_goals: list[str] = Field(
        default_factory=list,
        description="Concise tactical/emotional directives, never quoted dialogue lines",
    )
    must_conceal_or_avoid: list[str] = Field(default_factory=list)
    voice_overrides: list[DyadicVoiceOverride] = Field(default_factory=list)

    @field_validator("behavioral_goals")
    @classmethod
    def _cap_behavioral_goals(cls, value: list[str]) -> list[str]:
        return value[:MAX_BEHAVIORAL_GOALS]


__all__ = [
    "MAX_BEHAVIORAL_GOALS",
    "BystanderEpistemicCue",
    "DyadicVoiceOverride",
    "FacadeDivergenceCue",
    "SituatedDigest",
    "SituatedIntent",
    "StanceMode",
    "StateTrajectoryCue",
]
