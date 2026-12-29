from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from ..models import (
    DirectedEdgeRecord,
    EntityRecord,
    EpistemicUpdate,
    StepDelta,
    TargetType,
)


@runtime_checkable
class ObservabilityPolicy(Protocol):
    """Write-side middleware that derives EpistemicUpdate rows from a StepDelta."""

    requires_active_state: bool

    def derive_epistemics(
        self,
        *,
        step: int,
        delta: StepDelta,
        active_entities: Sequence[EntityRecord],
        active_edges: Sequence[DirectedEdgeRecord],
    ) -> list[EpistemicUpdate]: ...


def compile_witness_update(
    *,
    observers: Sequence[str],
    target_type: TargetType,
    target_key: str,
    step: int | None,
    believed_payload: Mapping[str, object] | None = None,
) -> EpistemicUpdate | None:
    unique = sorted(
        {obs.strip() for obs in observers if isinstance(obs, str) and obs.strip()}
    )
    if not unique:
        return None
    payload = dict(believed_payload) if believed_payload is not None else None
    if len(unique) >= 2:
        return EpistemicUpdate(
            scope="group",
            group_members=unique,
            target_type=target_type,
            target_key=target_key,
            status="active",
            source="perception",
            as_of_step=step,
            believed_payload=payload,
        )
    return EpistemicUpdate(
        scope="chain",
        observer_chain=unique,
        target_type=target_type,
        target_key=target_key,
        status="active",
        source="perception",
        as_of_step=step,
        believed_payload=payload,
    )


class ExplicitWitnessPolicy:
    """Default observability policy: compiles episode participants/witnesses and passes through explicit updates."""

    requires_active_state: bool = False

    def derive_epistemics(
        self,
        *,
        step: int,
        delta: StepDelta,
        active_entities: Sequence[EntityRecord],
        active_edges: Sequence[DirectedEdgeRecord],
    ) -> list[EpistemicUpdate]:
        derived: list[EpistemicUpdate] = []
        for ep in delta.episodes:
            if not ep.episode_id:
                continue
            direct_witnesses = sorted(
                {eid for eid in (*ep.participants.keys(), *ep.witnesses) if eid}
            )
            upd = compile_witness_update(
                observers=direct_witnesses,
                target_type="episode",
                target_key=ep.episode_id,
                step=step,
            )
            if upd is not None:
                derived.append(upd)
        # Explicit updates come after derived witness updates so overrides/suppressions win at the same step.
        derived.extend(delta.epistemic_updates)
        return derived


__all__ = [
    "ExplicitWitnessPolicy",
    "ObservabilityPolicy",
    "compile_witness_update",
]
