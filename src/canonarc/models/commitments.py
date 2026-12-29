"""Domain-general commitment, observed-behavior, and contradiction records (Layer 0)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CommitmentPolarity = Literal["affirm", "deny", "include", "exclude", "promise"]
CommitmentStatus = Literal["open", "fulfilled", "breached", "retracted", "expired"]


class CommitmentRecord(BaseModel):
    """An explicit public or private commitment made by an actor at a step."""

    model_config = ConfigDict(frozen=True)

    commitment_id: str
    actor_id: str
    predicate: str
    polarity: CommitmentPolarity
    target_ids: tuple[str, ...] = ()
    addressee_ids: tuple[str, ...] = ()
    scope: str | None = None
    condition_text: str | None = None
    valid_until_step: int | None = None
    invalidated_by_predicates: tuple[str, ...] = ()
    status: CommitmentStatus = "open"
    step: int
    episode_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def is_active_at(self, cutoff_step: int | None) -> bool:
        """Returns True when this commitment is open and not expired at ``cutoff_step``."""
        if self.status != "open":
            return False
        if cutoff_step is not None and self.valid_until_step is not None:
            return int(cutoff_step) < int(self.valid_until_step)
        return True


class ObservedBehavior(BaseModel):
    """A later observable behavior that can fulfill or breach a commitment."""

    model_config = ConfigDict(frozen=True)

    actor_id: str
    predicate: str
    polarity: CommitmentPolarity
    target_ids: tuple[str, ...] = ()
    step: int
    episode_id: str | None = None


class ContradictionRecord(BaseModel):
    """A domain-general commitment breach or abrupt public facade reversal."""

    model_config = ConfigDict(frozen=True)

    actor_id: str
    kind: Literal["commitment_breach", "facade_reversal"]
    prior_step: int
    step: int
    target_ids: tuple[str, ...]
    commitment: CommitmentRecord | None = None
    behavior: ObservedBehavior | None = None
    intervening_episode_ids: tuple[str, ...] = ()
    summary: str = ""


__all__ = [
    "CommitmentPolarity",
    "CommitmentRecord",
    "CommitmentStatus",
    "ContradictionRecord",
    "ObservedBehavior",
]
