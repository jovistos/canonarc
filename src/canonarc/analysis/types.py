"""Value types shared by the conversational analysis helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ..extractors import JsonCompletionClient

RecapLinkerClient = JsonCompletionClient | Callable[..., Any]
PresenceSource = Literal["combined", "location", "witnesses"]


@dataclass(frozen=True)
class PresenceSegment:
    """Contiguous range of steps during which an entity was physically present at ``location_id``."""

    entity_id: str
    start_step: int
    end_step: int
    location_id: str = "room"

    @property
    def steps(self) -> tuple[int, ...]:
        return tuple(range(self.start_step, self.end_step + 1))

    @property
    def length(self) -> int:
        return self.end_step - self.start_step + 1


@dataclass(frozen=True)
class AbsenceInterval:
    """Contiguous range of steps during which an entity was absent from ``location_id``."""

    entity_id: str
    start_step: int
    end_step: int
    location_id: str = "room"
    prior_present_step: int | None = None
    return_step: int | None = None

    @property
    def steps(self) -> tuple[int, ...]:
        return tuple(range(self.start_step, self.end_step + 1))

    @property
    def length(self) -> int:
        return self.end_step - self.start_step + 1


@dataclass(frozen=True)
class SegmentCohort:
    """Physical presence/witness cohort breakdown across a sequence of steps.

    Note: Reflects physical presence and direct episode witnesses, not downstream epistemic
    propagation (e.g., later recaps or testimony). Use ``engine.resolve_pov()`` or
    ``find_unobserved_episodes()`` for epistemic knowledge queries.
    """

    steps: tuple[int, ...]
    location_id: str
    always_present: tuple[str, ...]
    partially_present: tuple[str, ...]
    always_absent: tuple[str, ...]
    per_step_present: dict[int, tuple[str, ...]]


__all__ = [
    "AbsenceInterval",
    "PresenceSegment",
    "PresenceSource",
    "RecapLinkerClient",
    "SegmentCohort",
]
