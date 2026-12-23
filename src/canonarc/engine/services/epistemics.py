from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any, Literal

from ...epistemics.resolver import (
    ObserverArg,
    PrefixSupportTrace,
    epistemic_diff,
    query_awareness,
    resolve_pov,
    resolve_pov_batch,
)
from ...epistemics.resolver import trace_prefixes as trace_prefixes_impl
from ...epistemics.trajectory import trace_gap_trajectory
from ...models import (
    EpistemicDiffReport,
    EpistemicRepresentation,
    EpistemicSource,
    EpistemicStatus,
    EpistemicTrajectoryReport,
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

    def record_presumed_observation(
        self,
        step: int,
        *,
        observer_id: str,
        presumed_observers: Sequence[str],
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
        """Records ``observer -> presumed observer`` Order-2 beliefs.

        The presumed observer's own Order-1 belief is deliberately untouched:
        for example, Alice may believe Bob witnessed the vault opening without
        Bob ever having been there.
        """
        clean_observer = observer_id.strip() if isinstance(observer_id, str) else ""
        if not clean_observer:
            return []
        presumed = list(
            dict.fromkeys(
                candidate.strip()
                for candidate in presumed_observers
                if isinstance(candidate, str)
                and candidate.strip()
                and candidate.strip() != clean_observer
            )
        )
        if not presumed:
            return []
        meta_copy = dict(metadata) if metadata else {}
        updates = [
            EpistemicUpdate(
                scope="chain",
                observer_chain=[clean_observer, presumed_id],
                target_type=target_type,
                target_key=target_key,
                status=status,
                source=source,
                representation=representation,
                as_of_step=as_of_step,
                believed_payload=believed_payload,
                is_deceptive=is_deceptive,
                metadata=dict(meta_copy),
            )
            for presumed_id in presumed
        ]
        return self.record(step, updates)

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
        listener_set = set(clean_listeners)
        peer_observers = [
            peer for peer in clean_co_present if peer not in listener_set
        ]
        meta_copy = dict(metadata) if metadata else {}
        informer = ""
        if source == "testimony":
            raw_informer = meta_copy.get("informed_by") or meta_copy.get(
                "speaker_id"
            )
            if isinstance(raw_informer, str):
                informer = raw_informer.strip()
            elif raw_informer is not None:
                informer = str(raw_informer).strip()
        updates: list[EpistemicUpdate] = []
        seen_chains: set[tuple[str, tuple[str, ...]]] = set()

        def add_chain(ep_id: str, chain: list[str]) -> None:
            cleaned = [member for member in chain if member]
            if not cleaned:
                return
            key = (ep_id, tuple(cleaned))
            if key in seen_chains:
                return
            seen_chains.add(key)
            updates.append(
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=cleaned,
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

        if common_knowledge:
            if is_deceptive and peer_observers:
                # A public lie told in front of direct witnesses must not
                # overwrite the witnesses' truth with the liar's cover story.
                # Listeners receive the lie at Order-1; both directions of the
                # Order-2 chain record who told whom in front of whom.
                for ep_id in clean_episodes:
                    for listener in clean_listeners:
                        add_chain(ep_id, [listener])
                    for listener in clean_listeners:
                        for peer in peer_observers:
                            add_chain(ep_id, [peer, listener])
                            add_chain(ep_id, [listener, peer])
            else:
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
                    add_chain(ep_id, [listener])
                    for peer in peer_observers:
                        add_chain(ep_id, [listener, peer])
                    if informer and informer != listener:
                        add_chain(ep_id, [informer, listener])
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

    def resolve_pov_batch(
        self,
        observer_chains: Sequence[Sequence[str]],
        *,
        at_step: int | None = None,
        epistemic_default: Literal["closed", "open"] | None = None,
        include_ground_truth: bool = False,
    ) -> dict[tuple[str, ...], list[ResolvedBelief]]:
        eff_default = (
            epistemic_default
            if epistemic_default is not None
            else self._runtime.policy.epistemic_default
        )
        return resolve_pov_batch(
            self._runtime.store,
            self._timeline_id,
            self._resolve_step(at_step),
            observer_chains,
            epistemic_default=eff_default,
            include_ground_truth=include_ground_truth,
            include_episodes=self._runtime.policy.graph.has_tier(6),
        )

    def trace_prefixes(
        self,
        observer_chain: Sequence[str],
        *,
        at_step: int | None = None,
        target_type: TargetType | None = None,
        target_key: str | None = None,
    ) -> PrefixSupportTrace:
        """Resolves every prefix of ``observer_chain`` plus lower-order shortcuts."""
        return trace_prefixes_impl(
            self._runtime.store,
            self._timeline_id,
            self._resolve_step(at_step),
            observer_chain,
            target_type=target_type,
            target_key=target_key,
            include_episodes=self._runtime.policy.graph.has_tier(6),
        )

    def diff(
        self,
        observer_a: ObserverArg,
        observer_b: ObserverArg,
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
            include_episodes=self._runtime.policy.graph.has_tier(6),
        )

    def trace_gaps(
        self,
        observer_a: ObserverArg,
        observer_b: ObserverArg,
        *,
        from_step: int = 0,
        to_step: int | None = None,
        perspective: Literal["subjective", "omniscient"] = "subjective",
        target_types: Sequence[TargetType] | None = None,
        epistemic_default: Literal["closed", "open"] | None = None,
    ) -> EpistemicTrajectoryReport:
        """Traces epistemic alignment changes between two observers across a step range."""
        eff_default = (
            epistemic_default
            if epistemic_default is not None
            else self._runtime.policy.epistemic_default
        )
        return trace_gap_trajectory(
            self._runtime.store,
            self._timeline_id,
            start_step=int(from_step),
            end_step=self._resolve_step(to_step),
            observer_a=observer_a,
            observer_b=observer_b,
            perspective=perspective,
            target_types=target_types,
            epistemic_default=eff_default,
            include_episodes=self._runtime.policy.graph.has_tier(6),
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
