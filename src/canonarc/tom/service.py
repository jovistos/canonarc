"""Timeline-bound Theory-of-Mind facade (Layer 3)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..models import (
    CommitmentRecord,
    ContradictionRecord,
    DirectedEdgeRecord,
    EpisodeRecord,
    EpistemicUpdate,
    ObservedBehavior,
)
from .commitments import ContradictionDetector
from .constraints import ConstraintSpace, revise_edge_credence
from .goals import GoalInferenceClient, GoalInferenceResult, infer_actor_goals
from .presence import (
    detect_joining_participants,
    detect_recently_joined_participants,
    find_unobserved_episodes,
    get_absence_intervals,
    get_presence_segments,
    get_segment_cohort,
)
from .recap import link_recap_or_overhearing
from .types import (
    AbsenceInterval,
    PresenceSegment,
    PresenceSource,
    RecapLinkerClient,
    SegmentCohort,
)

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


class ToMService:
    """Layer 3 Theory-of-Mind analysis facade bound to a single timeline.

    Consumes ``timeline.snapshot(...)``, ``timeline.retrieve_context(...)``,
    ``timeline.policy``, and the timeline's public services; it never reaches
    into the storage backend.
    """

    def __init__(self, timeline: Timeline) -> None:
        self.timeline = timeline

    # -- Physical presence / absence cohorts ------------------------------
    def detect_joining_participants(
        self,
        step: int,
        *,
        location_id: str = "room",
        speakers: Sequence[str] = (),
        agent_kinds: Collection[str] = ("character", "agent"),
    ) -> list[str]:
        return detect_joining_participants(
            self.timeline,
            step,
            location_id=location_id,
            speakers=speakers,
            agent_kinds=agent_kinds,
        )

    def detect_recently_joined_participants(
        self,
        step: int,
        *,
        window_steps: int = 3,
        location_id: str = "room",
        speakers: Sequence[str] = (),
        agent_kinds: Collection[str] = ("character", "agent"),
    ) -> list[str]:
        return detect_recently_joined_participants(
            self.timeline,
            step,
            window_steps=window_steps,
            location_id=location_id,
            speakers=speakers,
            agent_kinds=agent_kinds,
        )

    def find_unobserved_episodes(
        self,
        participant_id: str,
        *,
        before_step: int,
        limit: int = 20,
    ) -> list[EpisodeRecord]:
        return find_unobserved_episodes(
            self.timeline,
            participant_id,
            before_step=before_step,
            limit=limit,
        )

    def get_presence_segments(
        self,
        entity_id: str,
        *,
        start_step: int | None = None,
        end_step: int | None = None,
        location_id: str = "room",
        agent_kinds: Collection[str] = ("character", "agent"),
        source: PresenceSource = "combined",
    ) -> list[PresenceSegment]:
        return get_presence_segments(
            self.timeline,
            entity_id,
            start_step=start_step,
            end_step=end_step,
            location_id=location_id,
            agent_kinds=agent_kinds,
            source=source,
        )

    def get_absence_intervals(
        self,
        entity_id: str,
        *,
        start_step: int | None = None,
        end_step: int | None = None,
        location_id: str = "room",
        agent_kinds: Collection[str] = ("character", "agent"),
        source: PresenceSource = "combined",
        include_leading: bool = False,
        include_trailing: bool = True,
    ) -> list[AbsenceInterval]:
        return get_absence_intervals(
            self.timeline,
            entity_id,
            start_step=start_step,
            end_step=end_step,
            location_id=location_id,
            agent_kinds=agent_kinds,
            source=source,
            include_leading=include_leading,
            include_trailing=include_trailing,
        )

    def get_segment_cohort(
        self,
        steps: Sequence[int] | AbsenceInterval | PresenceSegment,
        *,
        location_id: str | None = None,
        agent_kinds: Collection[str] = ("character", "agent"),
        source: PresenceSource = "combined",
    ) -> SegmentCohort:
        return get_segment_cohort(
            self.timeline,
            steps,
            location_id=location_id,
            agent_kinds=agent_kinds,
            source=source,
        )

    def link_recap_or_overhearing(
        self,
        step: int,
        turn_text: str,
        client: RecapLinkerClient,
        *,
        joining_participants: Sequence[str] | None = None,
        present_participants: Sequence[str] | None = None,
        location_id: str = "room",
        speakers: Sequence[str] = (),
        agent_kinds: Collection[str] = ("character", "agent"),
        max_candidate_episodes: int = 20,
        recap_window_steps: int = 2,
        prior_turns: Sequence[str] = (),
        apply: bool = False,
        max_tokens: int | None = 512,
        temperature: float | None = 0.0,
        require_testimony_summary: bool = True,
    ) -> list[EpistemicUpdate]:
        return link_recap_or_overhearing(
            self.timeline,
            step,
            turn_text,
            client,
            joining_participants=joining_participants,
            present_participants=present_participants,
            location_id=location_id,
            speakers=speakers,
            agent_kinds=agent_kinds,
            max_candidate_episodes=max_candidate_episodes,
            recap_window_steps=recap_window_steps,
            prior_turns=prior_turns,
            apply=apply,
            max_tokens=max_tokens,
            temperature=temperature,
            require_testimony_summary=require_testimony_summary,
        )

    # -- Abductive inversion / credence / constraints ----------------------
    def infer_actor_goals(
        self,
        *,
        observer_id: str,
        actor_id: str,
        client: GoalInferenceClient,
        **kwargs: Any,
    ) -> GoalInferenceResult:
        return infer_actor_goals(
            self.timeline,
            observer_id=observer_id,
            actor_id=actor_id,
            client=client,
            **kwargs,
        )

    def revise_edge_credence(
        self,
        *,
        observer_id: str,
        target_id: str,
        relation_type: str = "credence",
        likelihood_ratio: float = 1.0,
        default_credence: float | None = None,
        min_credence: float = 0.05,
        max_credence: float = 1.0,
        reason: str = "",
        apply: bool = False,
        at_step: int | None = None,
        step: int | None = None,
        metadata: Any = None,
    ) -> float:
        return revise_edge_credence(
            self.timeline,
            observer_id=observer_id,
            target_id=target_id,
            relation_type=relation_type,
            likelihood_ratio=likelihood_ratio,
            default_credence=default_credence,
            min_credence=min_credence,
            max_credence=max_credence,
            reason=reason,
            apply=apply,
            at_step=at_step,
            step=step,
            metadata=metadata,
        )

    def record_constraint_edges(
        self,
        space: ConstraintSpace,
        observer_id: str,
        *,
        at_step: int | None = None,
        relation_type: str = "inferred_role",
        group_labels: Mapping[str, Collection[str]] | None = None,
        apply: bool = True,
    ) -> list[EpistemicUpdate]:
        """Writes a ``ConstraintSpace`` marginal posterior back as edge beliefs."""
        updates = space.to_epistemic_updates(
            observer_id,
            relation_type=relation_type,
            group_labels=group_labels,
        )
        if apply and updates:
            commit_step = (
                int(self.timeline.info().head_step)
                if at_step is None
                else int(at_step)
            )
            self.timeline.epistemics.record(commit_step, updates)
        return updates

    def record_constraint_space(
        self,
        space: ConstraintSpace,
        observer_id: str,
        *,
        at_step: int | None = None,
        relation_type: str = "inferred_role",
        group_labels: Mapping[str, Collection[str]] | None = None,
        apply: bool = True,
    ) -> list[EpistemicUpdate]:
        """Alias for :meth:`record_constraint_edges`."""
        return self.record_constraint_edges(
            space,
            observer_id,
            at_step=at_step,
            relation_type=relation_type,
            group_labels=group_labels,
            apply=apply,
        )

    def write_constraint_edges(
        self,
        space: ConstraintSpace,
        observer_id: str,
        *,
        at_step: int | None = None,
        relation_type: str = "inferred_role",
        group_labels: Mapping[str, Collection[str]] | None = None,
        apply: bool = True,
    ) -> list[EpistemicUpdate]:
        """Alias for :meth:`record_constraint_edges`."""
        return self.record_constraint_edges(
            space,
            observer_id,
            at_step=at_step,
            relation_type=relation_type,
            group_labels=group_labels,
            apply=apply,
        )

    def apply_constraint_space(
        self,
        space: ConstraintSpace,
        observer_id: str,
        *,
        at_step: int | None = None,
        relation_type: str = "inferred_role",
        group_labels: Mapping[str, Collection[str]] | None = None,
    ) -> list[EpistemicUpdate]:
        """Alias for :meth:`record_constraint_edges` with write-back enabled."""
        return self.record_constraint_edges(
            space,
            observer_id,
            at_step=at_step,
            relation_type=relation_type,
            group_labels=group_labels,
            apply=True,
        )

    # -- Commitment continuity / facade reversals --------------------------
    def detect_contradictions(
        self,
        commitments: Sequence[CommitmentRecord] = (),
        behaviors: Sequence[ObservedBehavior] = (),
        *,
        at_step: int | None = None,
        actor_ids: Sequence[str] | None = None,
        detector: ContradictionDetector | None = None,
        edges: Sequence[DirectedEdgeRecord] | None = None,
        max_step_window: int | None = None,
        flip_threshold: float = 0.60,
        include_facade: bool = True,
    ) -> list[ContradictionRecord]:
        """Detects commitment breaches and facade reversals on this timeline.

        Intervening evidence is checked strictly through each actor's own POV,
        so information the actor never received does not excuse a breach.
        """
        cutoff = (
            int(self.timeline.info().head_step)
            if at_step is None
            else int(at_step)
        )
        commitment_list = [
            commitment
            for commitment in commitments
            if int(commitment.step) <= cutoff
        ]
        behavior_list = [
            behavior for behavior in behaviors if int(behavior.step) <= cutoff
        ]
        if edges is None:
            edge_list = (
                list(self.timeline.snapshot(cutoff).edges)
                if include_facade
                else []
            )
        else:
            edge_list = [
                edge
                for edge in edges
                if int(getattr(edge, "valid_from_step", 0) or 0) <= cutoff
            ]
        active_detector = detector or ContradictionDetector(
            timeline=self.timeline,
            max_step_window=max_step_window,
            flip_threshold=flip_threshold,
        )
        return active_detector.detect(
            commitment_list,
            behavior_list,
            edge_list,
            actor_ids=actor_ids,
            timeline=self.timeline,
            include_facade=include_facade,
        )

    def detect_commitment_breaches(
        self,
        commitments: Sequence[CommitmentRecord],
        behaviors: Sequence[ObservedBehavior],
        *,
        at_step: int | None = None,
        actor_ids: Sequence[str] | None = None,
        detector: ContradictionDetector | None = None,
        max_step_window: int | None = None,
    ) -> list[ContradictionRecord]:
        return self.detect_contradictions(
            commitments,
            behaviors,
            at_step=at_step,
            actor_ids=actor_ids,
            detector=detector,
            max_step_window=max_step_window,
            include_facade=False,
        )

    def detect_facade_reversals(
        self,
        *,
        at_step: int | None = None,
        actor_ids: Sequence[str] | None = None,
        detector: ContradictionDetector | None = None,
        edges: Sequence[DirectedEdgeRecord] | None = None,
        flip_threshold: float = 0.60,
    ) -> list[ContradictionRecord]:
        return self.detect_contradictions(
            (),
            (),
            at_step=at_step,
            actor_ids=actor_ids,
            detector=detector,
            edges=edges,
            flip_threshold=flip_threshold,
            include_facade=True,
        )


__all__ = ["ToMService"]
