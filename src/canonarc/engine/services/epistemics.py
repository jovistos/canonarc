from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any, Literal

from ...epistemics.resolver import epistemic_diff, query_awareness, resolve_pov
from ...models import (
    EpistemicDiffReport,
    EpistemicRepresentation,
    EpistemicSource,
    EpistemicStatus,
    EpistemicUpdate,
    ResolvedBelief,
    StepDelta,
    TargetAwarenessReport,
    TargetType,
)
from ..pipeline import StepCommitBatch, WritePipeline
from ..runtime import EngineContext


class EpistemicService:
    """Timeline-bound Tier 6 epistemic belief recording, POV resolution, and awareness queries."""

    def __init__(self, runtime: EngineContext, timeline_id: str) -> None:
        self._runtime = runtime
        self._timeline_id = timeline_id

    def _resolve_step(self, at_step: int | None) -> int:
        if at_step is not None:
            return at_step
        info = self._runtime.store.timelines.get(self._timeline_id)
        return info.head_step if info is not None else 0

    def record(self, step: int, updates: Sequence[EpistemicUpdate]) -> list[int]:
        if not updates:
            return []
        result = WritePipeline.execute(
            self._runtime,
            self._timeline_id,
            step,
            StepCommitBatch(
                delta=StepDelta(epistemic_updates=list(updates)),
                record_checkpoint=False,
            ),
        )
        return list(result.epistemic_ids)

    def record_belief(
        self,
        step: int,
        *,
        observer_chain: Sequence[str],
        target_type: TargetType,
        target_key: str,
        status: EpistemicStatus = "active",
        source: EpistemicSource = "perception",
        representation: EpistemicRepresentation = "explicit",
        as_of_step: int | None = None,
        believed_payload: dict[str, Any] | None = None,
        is_deceptive: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> list[int]:
        upd = EpistemicUpdate(
            scope="chain",
            observer_chain=list(observer_chain),
            target_type=target_type,
            target_key=target_key,
            status=status,
            source=source,
            representation=representation,
            as_of_step=as_of_step,
            believed_payload=believed_payload,
            is_deceptive=is_deceptive,
            metadata=dict(metadata) if metadata else {},
        )
        return self.record(step, [upd])

    def record_common_knowledge(
        self,
        step: int,
        *,
        group_members: Sequence[str] = (),
        target_type: TargetType,
        target_key: str,
        public: bool = False,
        status: EpistemicStatus = "active",
        source: EpistemicSource = "perception",
        representation: EpistemicRepresentation = "explicit",
        as_of_step: int | None = None,
        believed_payload: dict[str, Any] | None = None,
        is_deceptive: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> list[int]:
        upd = EpistemicUpdate(
            scope="public" if public else "group",
            group_members=[] if public else list(group_members),
            target_type=target_type,
            target_key=target_key,
            status=status,
            source=source,
            representation=representation,
            as_of_step=as_of_step,
            believed_payload=believed_payload,
            is_deceptive=is_deceptive,
            metadata=dict(metadata) if metadata else {},
        )
        return self.record(step, [upd])

    def propagate_episode_awareness(
        self,
        step: int,
        *,
        episode_ids: Sequence[str],
        listeners: Sequence[str],
        source: EpistemicSource = "testimony",
        common_knowledge: bool = True,
        co_present: Sequence[str] = (),
        status: EpistemicStatus = "active",
        representation: EpistemicRepresentation = "explicit",
        as_of_step: int | None = None,
        believed_payload: dict[str, Any] | None = None,
        is_deceptive: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> list[int]:
        clean_episodes = list(
            dict.fromkeys(e.strip() for e in episode_ids if isinstance(e, str) and e.strip())
        )
        clean_listeners = list(
            dict.fromkeys(
                listener.strip()
                for listener in listeners
                if isinstance(listener, str) and listener.strip()
            )
        )
        if not clean_episodes or not clean_listeners:
            return []

        clean_co_present = list(
            dict.fromkeys(c.strip() for c in co_present if isinstance(c, str) and c.strip())
        )
        meta_copy = dict(metadata) if metadata else {}
        updates: list[EpistemicUpdate] = []

        if common_knowledge:
            group = list(dict.fromkeys([*clean_listeners, *clean_co_present]))
            if len(group) >= 2:
                for ep_id in clean_episodes:
                    updates.append(
                        EpistemicUpdate(
                            scope="group",
                            group_members=group,
                            target_type="episode",
                            target_key=ep_id,
                            status=status,
                            source=source,
                            representation=representation,
                            as_of_step=as_of_step,
                            believed_payload=believed_payload,
                            is_deceptive=is_deceptive,
                            metadata=dict(meta_copy),
                        )
                    )
            else:
                for ep_id in clean_episodes:
                    updates.append(
                        EpistemicUpdate(
                            scope="chain",
                            observer_chain=group,
                            target_type="episode",
                            target_key=ep_id,
                            status=status,
                            source=source,
                            representation=representation,
                            as_of_step=as_of_step,
                            believed_payload=believed_payload,
                            is_deceptive=is_deceptive,
                            metadata=dict(meta_copy),
                        )
                    )
        else:
            for ep_id in clean_episodes:
                for listener in clean_listeners:
                    updates.append(
                        EpistemicUpdate(
                            scope="chain",
                            observer_chain=[listener],
                            target_type="episode",
                            target_key=ep_id,
                            status=status,
                            source=source,
                            representation=representation,
                            as_of_step=as_of_step,
                            believed_payload=believed_payload,
                            is_deceptive=is_deceptive,
                            metadata=dict(meta_copy),
                        )
                    )
        return self.record(step, updates)

    def resolve_pov(
        self,
        observer_chain: Sequence[str],
        *,
        at_step: int | None = None,
        epistemic_default: Literal["closed", "open"] | None = None,
        include_ground_truth: bool = False,
    ) -> list[ResolvedBelief]:
        eff_default = (
            epistemic_default
            if epistemic_default is not None
            else self._runtime.policy.epistemic_default
        )
        return resolve_pov(
            self._runtime.store,
            self._timeline_id,
            self._resolve_step(at_step),
            observer_chain,
            epistemic_default=eff_default,
            include_ground_truth=include_ground_truth,
            include_episodes=self._runtime.policy.graph.has_tier(6),
        )

    def diff(
        self,
        observer_a: str,
        observer_b: str,
        *,
        at_step: int | None = None,
        perspective: Literal["subjective", "omniscient"] = "subjective",
        target_types: Sequence[TargetType] | None = None,
        epistemic_default: Literal["closed", "open"] | None = None,
    ) -> EpistemicDiffReport:
        eff_default = (
            epistemic_default
            if epistemic_default is not None
            else self._runtime.policy.epistemic_default
        )
        return epistemic_diff(
            self._runtime.store,
            self._timeline_id,
            self._resolve_step(at_step),
            observer_a,
            observer_b,
            perspective=perspective,
            target_types=target_types,
            epistemic_default=eff_default,
        )

    def query_awareness(
        self,
        target_type: TargetType,
        target_key: str,
        *,
        at_step: int | None = None,
        candidate_observers: Sequence[str] | None = None,
        agent_kinds: Sequence[str] = ("character", "agent"),
        epistemic_default: Literal["closed", "open"] | None = None,
        sources: Collection[EpistemicSource] | None = None,
    ) -> TargetAwarenessReport:
        eff_default = (
            epistemic_default
            if epistemic_default is not None
            else self._runtime.policy.epistemic_default
        )
        return query_awareness(
            self._runtime.store,
            self._timeline_id,
            self._resolve_step(at_step),
            target_type,
            target_key,
            candidate_observers=candidate_observers,
            agent_kinds=agent_kinds,
            epistemic_default=eff_default,
            sources=sources,
        )


__all__ = ["EpistemicService"]
