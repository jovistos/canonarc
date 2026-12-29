from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .types import (
    EpistemicRepresentation,
    EpistemicScope,
    EpistemicSource,
    EpistemicStatus,
    TargetType,
    TruthStatus,
)


def extract_episode_override_summary(
    believed_payload: Mapping[str, Any] | None,
    metadata: Mapping[str, Any] | None = None,
) -> str | None:
    """Extracts an episode summary override from ``believed_payload['summary']`` or ``metadata['relayed_summary']``."""
    if isinstance(believed_payload, Mapping):
        raw_summary = believed_payload.get("summary")
        if isinstance(raw_summary, str) and raw_summary.strip():
            return raw_summary.strip()
    if isinstance(metadata, Mapping):
        relayed = metadata.get("relayed_summary")
        if isinstance(relayed, str) and relayed.strip():
            return relayed.strip()
    return None


class EpistemicUpdate(BaseModel):
    """Unified epistemic belief update supporting private chains, group common knowledge, and public facts."""

    scope: EpistemicScope = "chain"
    observer_chain: list[str] = Field(
        default_factory=list,
        description="Ordered observer chain (e.g. ['bob'] or ['bob', 'alice']) when scope='chain'",
    )
    group_members: list[str] = Field(
        default_factory=list,
        description="Common-knowledge group entity IDs when scope='group'",
    )
    target_type: TargetType
    target_key: str
    status: EpistemicStatus = "active"
    source: EpistemicSource = "perception"
    representation: EpistemicRepresentation = "explicit"
    as_of_step: int | None = None
    believed_payload: dict[str, Any] | None = None
    is_deceptive: bool = Field(
        default=False,
        description=(
            "True when believed_payload represents a deceptive cover story or intentionally "
            "false belief override (False for truthful partial/relayed summaries or honest beliefs)"
        ),
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_scope_fields(self) -> EpistemicUpdate:
        clean_chain = [c.strip() for c in self.observer_chain if isinstance(c, str) and c.strip()]
        seen_members: set[str] = set()
        clean_members: list[str] = []
        for m in self.group_members:
            if isinstance(m, str) and m.strip():
                ms = m.strip()
                if ms not in seen_members:
                    seen_members.add(ms)
                    clean_members.append(ms)
        self.observer_chain = clean_chain
        self.group_members = clean_members

        if self.scope == "chain":
            if not self.observer_chain:
                raise ValueError("observer_chain must be non-empty when scope='chain'.")
            if self.group_members:
                raise ValueError("group_members must be empty when scope='chain'.")
        elif self.scope == "group":
            if not self.group_members:
                raise ValueError("group_members must be non-empty when scope='group'.")
            if self.observer_chain:
                raise ValueError("observer_chain must be empty when scope='group'.")
        elif self.scope == "public" and (self.observer_chain or self.group_members):
            raise ValueError("observer_chain and group_members must be empty when scope='public'.")
        return self


class ResolvedBelief(BaseModel):
    """Materialized belief resolved for a specific observer_chain at a cutoff step."""

    model_config = ConfigDict(frozen=True)

    observer_chain: list[str]
    belief_order: int
    scope: EpistemicScope
    target_type: TargetType
    target_key: str
    status: EpistemicStatus
    source: EpistemicSource
    representation: EpistemicRepresentation
    truth_status: TruthStatus
    as_of_step: int | None = None
    formed_at_step: int
    believed_value: dict[str, Any] | str
    ground_truth_value: dict[str, Any] | str | None = None


class BeliefGap(BaseModel):
    """Single epistemic discrepancy between two observers (used by epistemic_diff)."""

    target_type: TargetType
    target_key: str
    gap_kind: Literal["missing", "stale", "deceived", "false", "divergent"]
    observer_a_belief: ResolvedBelief | None = None
    observer_b_belief: ResolvedBelief | None = None
    ground_truth_value: dict[str, Any] | str | None = None


class EpistemicDiffReport(BaseModel):
    """Structured report comparing epistemic states of two observers."""

    timeline_id: str
    step: int
    observer_a: str
    observer_b: str
    perspective: Literal["subjective", "omniscient"]
    gaps: list[BeliefGap] = Field(default_factory=list)


EpistemicTransitionKind = Literal[
    "gap_opened",
    "gap_closed",
    "deception_started",
    "deception_pierced",
    "stale_diverged",
]


class EpistemicTurningPoint(BaseModel):
    """Single point where two observers' epistemic alignment changes."""

    model_config = ConfigDict(frozen=True)

    step: int
    kind: EpistemicTransitionKind
    target_type: TargetType
    target_key: str
    status_a: str
    status_b: str
    summary_a: str | None = None
    summary_b: str | None = None
    caused_by_episode_id: str | None = None


class EpistemicTrajectoryReport(BaseModel):
    """Trajectory-wide epistemic diff between two observers."""

    model_config = ConfigDict(frozen=True)

    timeline_id: str
    observer_a_label: str
    observer_b_label: str
    start_step: int
    end_step: int
    turning_points: tuple[EpistemicTurningPoint, ...] = ()
    final_diff: EpistemicDiffReport


class TargetAwarenessReport(BaseModel):
    """Inverse epistemic query report: who knows (directly or indirectly), is deceived about, or is ignorant of a target."""

    timeline_id: str
    step: int
    target_type: TargetType
    target_key: str
    is_public: bool = False
    direct_aware: list[str] = Field(default_factory=list)
    indirect_aware: list[str] = Field(default_factory=list)
    aware_by_source: dict[EpistemicSource, list[str]] = Field(default_factory=dict)
    deceived: list[str] = Field(default_factory=list)
    forgotten: list[str] = Field(default_factory=list)
    suppressed: list[str] = Field(default_factory=list)
    ignorant: list[str] = Field(default_factory=list)
    has_divergent_belief: bool = False

    @property
    def aware(self) -> list[str]:
        """All non-deceived observers who currently hold an active belief (direct or indirect)."""
        return sorted(set(self.direct_aware) | set(self.indirect_aware))

    @property
    def unaware(self) -> list[str]:
        """All candidate observers who do not currently hold an active belief (ignorant, forgotten, or suppressed)."""
        return sorted(set(self.ignorant) | set(self.forgotten) | set(self.suppressed))
