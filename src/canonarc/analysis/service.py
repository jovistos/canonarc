"""Facade that binds the conversational analysis helpers to a single timeline."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

from ..models import EpisodeRecord, EpistemicUpdate
from .contradictions import (
    ActionExtractor,
    CommitmentExtractor,
    ContradictionDetector,
    ContradictionRecord,
    InterveningEvidencePredicate,
    detect_contradictions,
)
from .inference import (
    GoalInferenceClient,
    GoalInferenceResult,
    infer_actor_goals,
    revise_edge_credence,
)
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


class ConversationalAnalysisService:
    """Layer 3 multi-party conversational / Theory-of-Mind analysis facade.

    Consumes ``timeline.snapshot(...)``, ``timeline.policy``, and
    ``timeline.text_processor`` through the underlying ``Timeline`` handle; never
    reaches into the timeline's storage backend.
    """

    def __init__(self, timeline: Timeline) -> None:
        self.timeline = timeline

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

    def detect_contradictions(
        self,
        *,
        at_step: int | None = None,
        observer_id: str | None = None,
        actor_ids: Sequence[str] | None = None,
        detector: ContradictionDetector | None = None,
        commitment_extractor: CommitmentExtractor | None = None,
        action_extractor: ActionExtractor | None = None,
        intervening_evidence_predicate: InterveningEvidencePredicate | None = None,
        max_step_window: int = 3,
        flip_threshold: float = 0.60,
    ) -> list[ContradictionRecord]:
        """Detects say-vs-do and stance-reversal contradictions on this timeline.

        When ``observer_id`` is supplied, episodes are restricted to that
        observer's epistemic visibility; otherwise all episodes up to the cutoff
        are inspected.  Facade edges come from the timeline snapshot.
        """
        cutoff = (
            int(self.timeline.info().head_step)
            if at_step is None
            else int(at_step)
        )
        if observer_id is not None:
            episodes = self.timeline.episodes.query(
                cutoff_step=cutoff, known_to=(observer_id,)
            )
        else:
            episodes = list(
                self.timeline.snapshot(cutoff, include_episodes=True).episodes
            )
        edges = list(self.timeline.snapshot(cutoff).edges)
        if detector is not None:
            return detector.detect(
                episodes,
                edges,
                actor_ids=actor_ids,
                observer_id=observer_id,
            )
        return detect_contradictions(
            episodes,
            edges,
            observer_id=observer_id,
            actor_ids=actor_ids,
            commitment_extractor=commitment_extractor,
            action_extractor=action_extractor,
            intervening_evidence_predicate=intervening_evidence_predicate,
            max_step_window=max_step_window,
            flip_threshold=flip_threshold,
        )


__all__ = ["ConversationalAnalysisService"]
