"""Speculative best-of-N candidate evaluation, zero-error gating, and promotion (Layer 3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ..engine import RetrievalQuery, SpeculativeTimeline, StepCoordinates, Timeline
from ..models import CommitResult, VerificationScorecard
from .traces import DraftVerificationTrace, StepTrace


class _BestOfNRunner(Protocol):
    timeline: Timeline
    on_verify_failure: Literal["raise", "sanitize"]
    sanitizer: Any

    def _runner_for(
        self,
        timeline: Timeline,
        *,
        on_verify_failure: Literal["raise", "sanitize"],
        sanitizer: Any,
    ) -> _BestOfNRunner: ...

    def run_step(
        self,
        step: int,
        scene_text: str,
        *,
        query: RetrievalQuery | None = None,
        coordinates: StepCoordinates | None = None,
        draft_text: str | None = None,
        verify_draft: bool = False,
        harvest_voice: bool = False,
        prepared_turn: Any | None = None,
    ) -> Any: ...

    def _run_verification_only(
        self,
        step: int,
        draft_text: str,
        *,
        query: RetrievalQuery | None = None,
        coordinates: StepCoordinates | None = None,
        prepared_turn: Any | None = None,
    ) -> StepTrace: ...


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """Verification outcome for one speculative best-of-N candidate."""

    index: int
    draft_text: str
    scorecard: VerificationScorecard
    speculative_trace: StepTrace | None


@dataclass(frozen=True, slots=True)
class BestOfNRunResult:
    """Result of evaluating several candidates in isolated speculative branches."""

    winner_index: int | None
    winner_text: str | None
    commit: CommitResult | None
    trace: StepTrace | None
    candidates: tuple[CandidateEvaluation, ...]


class VerificationBlockedError(RuntimeError):
    """Raised when draft verification rejects a commit.

    ``scorecard`` contains the failing verification result and ``trace`` records
    the rolled-back workflow attempt (including every verification attempt).
    """

    def __init__(
        self,
        scorecard: VerificationScorecard,
        trace: StepTrace | None = None,
    ) -> None:
        self.scorecard = scorecard
        self.trace = trace
        super().__init__(
            "Verification blocked commit: "
            f"{scorecard.error_count} error(s), {scorecard.warning_count} warning(s), "
            f"overall={scorecard.overall_score:.3f}"
        )


@dataclass(slots=True)
class _CandidateBranch:
    """Internal book-keeping for one speculative candidate branch."""

    index: int
    draft_text: str
    timeline: SpeculativeTimeline
    scorecard: VerificationScorecard
    trace: StepTrace | None = None
    commit: CommitResult | None = None


def scorecard_from_trace(trace: StepTrace) -> VerificationScorecard:
    if not trace.verification_traces:
        raise RuntimeError(
            "Expected a verification trace, but none was recorded for the candidate."
        )
    return trace.verification_traces[-1].scorecard


def retarget_trace_timeline(trace: StepTrace, timeline_id: str) -> StepTrace:
    """Rewrites a promoted speculative trace's timeline references to the parent."""
    retargeted_traces: list[DraftVerificationTrace] = []
    for verification_trace in trace.verification_traces:
        scorecard = verification_trace.scorecard
        issues = tuple(
            issue.model_copy(update={"timeline_id": timeline_id})
            for issue in scorecard.issues
        )
        retargeted_traces.append(
            verification_trace.model_copy(
                update={
                    "scorecard": scorecard.model_copy(
                        update={
                            "timeline_id": timeline_id,
                            "issues": issues,
                        }
                    )
                }
            )
        )
    return trace.model_copy(
        update={
            "timeline_id": timeline_id,
            "verification_traces": retargeted_traces,
        }
    )


def _apply_zero_error_policy(
    runner: _BestOfNRunner,
    step: int,
    branches: Sequence[_CandidateBranch],
    *,
    query: RetrievalQuery | None,
    coordinates: StepCoordinates | None,
    harvest_voice: bool,
    prepared_turn: Any | None,
) -> _CandidateBranch:
    """Handles the all-failed case: sanitize the best branch or raise."""
    best = max(
        branches,
        key=lambda branch: (branch.scorecard.overall_score, -branch.index),
    )
    if runner.on_verify_failure != "sanitize" or runner.sanitizer is None:
        raise VerificationBlockedError(best.scorecard, best.trace)

    branch_runner = runner._runner_for(
        best.timeline,
        on_verify_failure="sanitize",
        sanitizer=runner.sanitizer,
    )
    result = branch_runner.run_step(
        step,
        best.draft_text,
        query=query,
        coordinates=coordinates,
        draft_text=best.draft_text,
        verify_draft=True,
        harvest_voice=harvest_voice,
        prepared_turn=prepared_turn,
    )
    best.trace = result.trace
    best.commit = result.commit
    best.scorecard = scorecard_from_trace(result.trace)
    return best


def run_best_of_n_impl(
    runner: _BestOfNRunner,
    step: int,
    candidate_texts: Sequence[str],
    *,
    query: RetrievalQuery | None = None,
    coordinates: StepCoordinates | None = None,
    extract_on_candidates: bool = False,
    harvest_voice: bool = False,
    promote_winner: bool = True,
    prepared_turn: Any | None = None,
) -> BestOfNRunResult:
    """Evaluates candidates in isolated speculative branches and promotes the best."""
    texts = list(candidate_texts)
    if not texts:
        raise ValueError("candidate_texts must not be empty.")

    branches: list[_CandidateBranch] = []
    evaluations: list[CandidateEvaluation] = []
    opened_speculations: list[SpeculativeTimeline] = []

    try:
        for index, candidate in enumerate(texts):
            spec_tl = runner.timeline.speculate()
            opened_speculations.append(spec_tl)
            trace: StepTrace | None
            if extract_on_candidates:
                branch_runner = runner._runner_for(
                    spec_tl,
                    on_verify_failure="raise",
                    sanitizer=None,
                )
                try:
                    result = branch_runner.run_step(
                        step,
                        candidate,
                        query=query,
                        coordinates=coordinates,
                        draft_text=candidate,
                        verify_draft=True,
                        harvest_voice=harvest_voice,
                        prepared_turn=prepared_turn,
                    )
                    trace = result.trace
                    scorecard = scorecard_from_trace(trace)
                    commit = result.commit
                except VerificationBlockedError as exc:
                    trace = exc.trace
                    scorecard = exc.scorecard
                    commit = None
            else:
                branch_runner = runner._runner_for(
                    spec_tl,
                    on_verify_failure="raise",
                    sanitizer=None,
                )
                trace = branch_runner._run_verification_only(
                    step,
                    candidate,
                    query=query,
                    coordinates=coordinates,
                    prepared_turn=prepared_turn,
                )
                scorecard = scorecard_from_trace(trace)
                commit = None

            if trace is None:
                raise RuntimeError(
                    "Verification failure did not produce a speculative trace."
                )

            branch = _CandidateBranch(
                index=index,
                draft_text=candidate,
                timeline=spec_tl,
                scorecard=scorecard,
                trace=trace,
                commit=commit,
            )
            branches.append(branch)
            evaluations.append(
                CandidateEvaluation(
                    index=index,
                    draft_text=candidate,
                    scorecard=scorecard,
                    speculative_trace=trace,
                )
            )

        passing = [branch for branch in branches if branch.scorecard.passed]
        if passing:
            winner = max(
                passing,
                key=lambda branch: (branch.scorecard.overall_score, -branch.index),
            )
        else:
            winner = _apply_zero_error_policy(
                runner,
                step,
                branches,
                query=query,
                coordinates=coordinates,
                harvest_voice=harvest_voice,
                prepared_turn=prepared_turn,
            )

        result_trace = winner.trace
        result_commit = winner.commit

        if not extract_on_candidates and winner.commit is None:
            final_runner = runner._runner_for(
                winner.timeline,
                on_verify_failure="raise",
                sanitizer=None,
            )
            final_result = final_runner.run_step(
                step,
                winner.draft_text,
                query=query,
                coordinates=coordinates,
                draft_text=winner.draft_text,
                verify_draft=False,
                harvest_voice=harvest_voice,
                prepared_turn=prepared_turn,
            )
            result_commit = final_result.commit
            if winner.trace is not None:
                result_trace = final_result.trace.model_copy(
                    update={
                        "verification_traces": list(winner.trace.verification_traces)
                    }
                )
            else:
                result_trace = final_result.trace

        promoted = False
        if promote_winner and result_commit is not None:
            winner.timeline.promote()
            promoted = True
            parent_timeline_id = runner.timeline.timeline_id
            result_commit = result_commit.model_copy(
                update={"timeline_id": parent_timeline_id}
            )
            if result_trace is not None:
                result_trace = retarget_trace_timeline(result_trace, parent_timeline_id)

        return BestOfNRunResult(
            winner_index=winner.index,
            winner_text=winner.draft_text,
            commit=result_commit if promoted else None,
            trace=result_trace,
            candidates=tuple(evaluations),
        )
    finally:
        for spec_tl in opened_speculations:
            spec_tl.discard()


__all__ = [
    "BestOfNRunResult",
    "CandidateEvaluation",
    "VerificationBlockedError",
    "retarget_trace_timeline",
    "run_best_of_n_impl",
    "scorecard_from_trace",
]
