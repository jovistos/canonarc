from __future__ import annotations

import copy
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..engine.config import RetrievalQuery, StepCoordinates
from ..engine.timeline import SpeculativeTimeline, Timeline
from ..engine.transaction import StepTransaction
from ..extractors import DeltaExtractor, UsageCollector
from ..models import (
    CommitResult,
    FuzzyEntityMatch,
    SituatedDigest,
    SituatedIntent,
    StepContext,
    StepDelta,
    VerificationScorecard,
)
from ..presets.intent_adapter import SituatedPromptAdapter, format_situated_block
from ..verify import VerificationService
from .extraction import (
    ExtractionConfig,
    PromptAdapter,
    _needs_snapshot_edges,
    _needs_snapshot_episodes,
    build_extraction_messages_impl,
    normalize_delta_impl,
)
from .intent import (
    IntentSynthesisMode,
    IntentSynthesizer,
    apply_intent_to_context,
    build_situated_digest,
)
from .traces import (
    DraftVerificationTrace,
    KnownEntityScope,
    StepTrace,
    VoiceHarvestTrace,
    _build_transaction_usage_summary,
)

DraftSanitizer = Callable[[StepContext, str, VerificationScorecard], str]


@dataclass(frozen=True, slots=True)
class ExtractionOutcome:
    """Normalized result of one extraction call."""

    raw_delta: StepDelta
    normalized_delta: StepDelta
    fuzzy_matches: tuple[FuzzyEntityMatch, ...] = ()
    skipped_by_policy: bool = False


@dataclass(frozen=True, slots=True)
class StepRunResult:
    """Commit result plus the workflow-level trace for one orchestrated step."""

    commit: CommitResult | None
    trace: StepTrace


@dataclass(frozen=True)
class PreparedTurn:
    """Retrieved/synthesized context prepared for one turn before generation."""

    raw_context: StepContext
    context: StepContext
    digest: SituatedDigest
    intent: SituatedIntent | None
    rendered_prompt: str
    synthesizer_invoked: bool
    usage: UsageCollector


@dataclass(frozen=True)
class CandidateEvaluation:
    """Verification outcome for one speculative best-of-N candidate."""

    index: int
    draft_text: str
    scorecard: VerificationScorecard
    speculative_trace: StepTrace | None


@dataclass(frozen=True)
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
class _VoiceStats:
    candidates_extracted: int = 0
    gate1_rejected: int = 0
    gate2_rejected: int = 0
    harvested_count: int = 0
    harvested_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _CandidateBranch:
    index: int
    draft_text: str
    timeline: SpeculativeTimeline
    scorecard: VerificationScorecard
    trace: StepTrace | None = None
    commit: CommitResult | None = None


class StepRunner:
    """High-level LLM step orchestrator composing extraction, normalization,
    verification, voice harvesting, and trace collection on top of ``Timeline.step()``.
    """

    def __init__(
        self,
        timeline: Timeline,
        *,
        adapter: PromptAdapter | None = None,
        extractor: DeltaExtractor | None = None,
        verifier: VerificationService | None = None,
        extraction: ExtractionConfig | None = None,
        intent_synthesizer: IntentSynthesizer | None = None,
        on_verify_failure: Literal["raise", "sanitize"] = "raise",
        sanitizer: DraftSanitizer | None = None,
    ) -> None:
        if on_verify_failure not in ("raise", "sanitize"):
            raise ValueError(
                "on_verify_failure must be either 'raise' or 'sanitize', "
                f"got {on_verify_failure!r}."
            )
        self.timeline = timeline
        self.adapter = adapter
        self.extractor = extractor
        self.verifier = verifier
        self.extraction = extraction or ExtractionConfig()
        self.intent_synthesizer = intent_synthesizer
        self.on_verify_failure = on_verify_failure
        self.sanitizer = sanitizer

    # --- Extraction ---

    def extract_delta(
        self,
        ctx: StepContext,
        scene_text: str,
        *,
        prev_text: str = "",
        next_text: str = "",
        known_entity_scope: KnownEntityScope = "scene",
        max_roster_entities: int | None = None,
        usage: UsageCollector | None = None,
    ) -> ExtractionOutcome:
        """Builds messages via the adapter, calls the extractor, and normalizes IDs."""
        if not self.timeline.policy.graph.has_tier(3):
            empty = StepDelta()
            return ExtractionOutcome(
                raw_delta=empty,
                normalized_delta=empty,
                skipped_by_policy=True,
            )
        if self.extractor is None:
            raise ValueError("No DeltaExtractor configured on StepRunner.")
        system_prompt, user_prompt = build_extraction_messages_impl(
            self.timeline.snapshot(
                max(0, ctx.step - 1),
                include_edges=_needs_snapshot_edges(
                    self.timeline.policy, self.extraction
                ),
                include_episodes=_needs_snapshot_episodes(
                    self.timeline.policy, self.extraction
                ),
            ),
            self.timeline.policy,
            ctx,
            scene_text,
            adapter=self.adapter,
            extraction=self.extraction,
            prev_text=prev_text,
            next_text=next_text,
            known_entity_scope=known_entity_scope,
            max_roster_entities=max_roster_entities,
            compact_schema=(
                self.extraction.schema.compact if self.adapter is not None else None
            ),
        )
        collector = usage if usage is not None else UsageCollector()
        with collector.stage("extraction"):
            raw = self.extractor.extract_delta(system_prompt, user_prompt, scene_text)
        fuzzy: list[FuzzyEntityMatch] = []
        normalized = normalize_delta_impl(
            self.timeline.snapshot(
                ctx.step,
                include_edges=_needs_snapshot_edges(
                    self.timeline.policy, self.extraction
                ),
                include_episodes=_needs_snapshot_episodes(
                    self.timeline.policy, self.extraction
                ),
            ),
            raw,
            step=ctx.step,
            matches_out=fuzzy,
            vocabulary=self.extraction.vocabulary,
        )
        return ExtractionOutcome(
            raw_delta=raw,
            normalized_delta=normalized,
            fuzzy_matches=tuple(fuzzy),
        )

    # --- Situated intent preparation ---

    def prepare_turn(
        self,
        step: int,
        stimulus: str = "",
        *,
        query: RetrievalQuery,
        coordinates: StepCoordinates | None = None,
        focal_entity_id: str | None = None,
        mode: IntentSynthesisMode = "auto",
        prune_episodes: bool = True,
        keep_causal_pins: bool = True,
        rerank_voice: bool = True,
        include_bystander_diffs: bool = True,
        allow_omniscient: bool = False,
    ) -> PreparedTurn:
        """Retrieves a context, builds a digest, optionally synthesizes intent, and renders.

        This method never writes to the timeline: it is safe for retries, rejected
        drafts, and counterfactual branching.
        """
        raw_ctx = self.timeline.retrieve_context(
            step, query, coordinates=coordinates
        )
        # Retrieval uses an exclusive cutoff unless query.inclusive=True; every
        # downstream read (epistemic diffs and voice re-ranking) must agree with it.
        cutoff_step = step if query.inclusive else max(0, step - 1)
        digest = build_situated_digest(
            self.timeline,
            raw_ctx,
            focal_entity_id=focal_entity_id,
            cutoff_step=cutoff_step,
            include_bystander_diffs=include_bystander_diffs,
            allow_omniscient=allow_omniscient,
        )

        usage = UsageCollector()
        intent: SituatedIntent | None = None
        synthesizer_invoked = False

        if mode == "deterministic":
            pass
        elif mode == "always":
            if self.intent_synthesizer is None:
                raise ValueError(
                    "mode='always' requires an intent_synthesizer on StepRunner."
                )
            synthesizer_invoked = True
            with usage.stage("intent_synthesis"):
                intent = self.intent_synthesizer.synthesize(
                    raw_ctx, digest, stimulus=stimulus
                )
        elif mode == "auto":
            if self.intent_synthesizer is not None and digest.requires_synthesis:
                synthesizer_invoked = True
                with usage.stage("intent_synthesis"):
                    intent = self.intent_synthesizer.synthesize(
                        raw_ctx, digest, stimulus=stimulus
                    )
        else:
            raise ValueError(f"Unknown IntentSynthesisMode: {mode!r}")

        if intent is not None:
            effective_ctx = apply_intent_to_context(
                self.timeline,
                raw_ctx,
                intent,
                query_text=stimulus or query.text,
                prune_episodes=prune_episodes,
                keep_causal_pins=keep_causal_pins,
                rerank_voice=rerank_voice,
                top_k_voice=query.top_k_voice,
                cutoff_step=cutoff_step,
            )
        else:
            effective_ctx = raw_ctx

        if self.adapter is None:
            rendered_prompt = format_situated_block(digest=digest, intent=intent)
        elif isinstance(self.adapter, SituatedPromptAdapter):
            rendered_prompt = self.adapter.render_turn(
                effective_ctx, digest=digest, intent=intent
            )
        else:
            rendered_prompt = SituatedPromptAdapter(self.adapter).render_turn(
                effective_ctx, digest=digest, intent=intent
            )

        return PreparedTurn(
            raw_context=raw_ctx,
            context=effective_ctx,
            digest=digest,
            intent=intent,
            rendered_prompt=rendered_prompt,
            synthesizer_invoked=synthesizer_invoked,
            usage=usage,
        )

    # --- Full step orchestration ---

    def run_step(
        self,
        step: int,
        scene_text: str,
        *,
        query: RetrievalQuery | None = None,
        coordinates: StepCoordinates | None = None,
        draft_text: str | None = None,
        harvest_voice: bool = False,
        verify_draft: bool = False,
        rerun_clean: bool = True,
        content_hash: str | None = None,
        checkpoint_metadata: dict[str, Any] | None = None,
        prev_text: str = "",
        next_text: str = "",
        known_entity_scope: KnownEntityScope = "scene",
        max_roster_entities: int | None = None,
        prepared_turn: PreparedTurn | None = None,
        digest: SituatedDigest | None = None,
        intent: SituatedIntent | None = None,
    ) -> StepRunResult:
        """Executes retrieve -> optional verify -> extract -> optional harvest -> atomic commit.

        With ``verify_draft=True`` the transaction is aborted before any extraction or
        write when the draft fails verification.  ``on_verify_failure="sanitize"``
        applies ``sanitizer`` once and re-verifies; the commit only proceeds when the
        sanitized draft passes.
        """
        if verify_draft and draft_text is None:
            raise ValueError("verify_draft=True requires draft_text.")

        started = time.perf_counter()
        usage = UsageCollector()
        trace_digest: SituatedDigest | None
        trace_intent: SituatedIntent | None
        if prepared_turn is not None:
            usage.extend(prepared_turn.usage.events)
            # Explicit overrides win, enabling counterfactual intent tweaks.
            trace_digest = digest if digest is not None else prepared_turn.digest
            trace_intent = intent if intent is not None else prepared_turn.intent
        else:
            trace_digest = digest
            trace_intent = intent
        verification_traces: list[DraftVerificationTrace] = []
        outcome: ExtractionOutcome | None = None
        voice = _VoiceStats()

        # Extraction and voice scoring own explicit usage stages. The atomic commit
        # (tier gating, embeddings, storage writes) emits no LLM usage events; it is
        # deliberately not wrapped in an "inflection" stage, which previously
        # mis-attributed the entire step lifecycle.
        try:
            with self.timeline.step(
                step,
                query,
                coordinates=coordinates,
                rerun_clean=rerun_clean,
                content_hash=content_hash,
                checkpoint_metadata=checkpoint_metadata,
            ) as tx:
                ctx = tx.context

                if verify_draft:
                    assert draft_text is not None
                    scorecard = self._verify_draft_attempt(
                        ctx,
                        draft_text,
                        query,
                        verification_traces,
                        label="initial",
                    )
                    if (
                        not scorecard.passed
                        and self.on_verify_failure == "sanitize"
                        and self.sanitizer is not None
                    ):
                        sanitized_text = self.sanitizer(ctx, draft_text, scorecard)
                        if not isinstance(sanitized_text, str):
                            raise TypeError(
                                "DraftSanitizer must return a string, got "
                                f"{type(sanitized_text).__name__}."
                            )
                        scorecard = self._verify_draft_attempt(
                            ctx,
                            sanitized_text,
                            query,
                            verification_traces,
                            label="sanitized",
                        )
                    if not scorecard.passed:
                        raise VerificationBlockedError(scorecard)

                outcome = self.extract_delta(
                    ctx,
                    scene_text,
                    prev_text=prev_text,
                    next_text=next_text,
                    known_entity_scope=known_entity_scope,
                    max_roster_entities=max_roster_entities,
                    usage=usage,
                )
                tx.stage_delta(outcome.normalized_delta)

                if harvest_voice:
                    self._stage_voice_harvest(
                        tx,
                        step=step,
                        scene_text=scene_text,
                        ctx=ctx,
                        query=query,
                        prev_text=prev_text,
                        next_text=next_text,
                        outcome=outcome,
                        usage=usage,
                        voice=voice,
                    )
        except VerificationBlockedError as exc:
            exc.trace = self._build_step_trace(
                tx,
                step=step,
                started=started,
                rerun_clean=rerun_clean,
                content_hash=content_hash,
                checkpoint_metadata=checkpoint_metadata,
                usage=usage,
                verification_traces=verification_traces,
                outcome=outcome,
                voice=voice,
                situated_digest=trace_digest,
                situated_intent=trace_intent,
            )
            raise

        trace = self._build_step_trace(
            tx,
            step=step,
            started=started,
            rerun_clean=rerun_clean,
            content_hash=content_hash,
            checkpoint_metadata=checkpoint_metadata,
            usage=usage,
            verification_traces=verification_traces,
            outcome=outcome,
            voice=voice,
            situated_digest=trace_digest,
            situated_intent=trace_intent,
        )
        return StepRunResult(commit=tx.result, trace=trace)

    # --- Speculative best-of-N orchestration ---

    def run_best_of_n(
        self,
        step: int,
        candidate_texts: Sequence[str],
        *,
        query: RetrievalQuery | None = None,
        coordinates: StepCoordinates | None = None,
        extract_on_candidates: bool = False,
        harvest_voice: bool = False,
        promote_winner: bool = True,
        prepared_turn: PreparedTurn | None = None,
    ) -> BestOfNRunResult:
        """Evaluates candidates in isolated speculative branches and promotes the best.

        Every branch performs read-only verification of its candidate.  With
        ``extract_on_candidates=True`` each candidate is also extracted and staged in
        its own branch; otherwise extraction and optional voice harvesting happen only
        for the winning candidate after selection.  Losing branches are discarded
        without touching base storage.
        """
        texts = list(candidate_texts)
        if not texts:
            raise ValueError("candidate_texts must not be empty.")

        branches: list[_CandidateBranch] = []
        evaluations: list[CandidateEvaluation] = []
        opened_speculations: list[SpeculativeTimeline] = []

        try:
            for index, candidate in enumerate(texts):
                # Open the branch without a context manager: the winner is
                # promoted during evaluation, and the ``finally`` below discards
                # every branch once the full candidate set has been processed.
                spec_tl = self.timeline.speculate()
                opened_speculations.append(spec_tl)
                trace: StepTrace | None
                if extract_on_candidates:
                    branch_runner = self._runner_for(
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
                        scorecard = self._scorecard_from_trace(trace)
                        commit = result.commit
                    except VerificationBlockedError as exc:
                        trace = exc.trace
                        scorecard = exc.scorecard
                        commit = None
                else:
                    branch_runner = self._runner_for(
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
                    scorecard = self._scorecard_from_trace(trace)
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
                winner = self._apply_zero_error_policy(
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
                # The winner was selected by a read-only verification pass; now run
                # the single extraction (and optional voice harvest) on its branch.
                final_runner = self._runner_for(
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
                            "verification_traces": list(
                                winner.trace.verification_traces
                            )
                        }
                    )
                else:
                    result_trace = final_result.trace

            promoted = False
            if promote_winner and result_commit is not None:
                winner.timeline.promote()
                promoted = True
                parent_timeline_id = self.timeline.timeline_id
                result_commit = result_commit.model_copy(
                    update={"timeline_id": parent_timeline_id}
                )
                if result_trace is not None:
                    result_trace = self._retarget_trace_timeline(
                        result_trace, parent_timeline_id
                    )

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

    # --- Step internals ---

    def _verifier_for(self, timeline: Timeline) -> VerificationService:
        """Returns a VerificationService bound to ``timeline``."""
        if self.verifier is None:
            return VerificationService(timeline)
        if self.verifier.timeline is timeline:
            return self.verifier
        rebound = copy.copy(self.verifier)
        rebound.timeline = timeline
        return rebound

    def _runner_for(
        self,
        timeline: Timeline,
        *,
        on_verify_failure: Literal["raise", "sanitize"],
        sanitizer: DraftSanitizer | None,
    ) -> StepRunner:
        return StepRunner(
            timeline,
            adapter=self.adapter,
            extractor=self.extractor,
            verifier=self._verifier_for(timeline),
            extraction=self.extraction,
            intent_synthesizer=self.intent_synthesizer,
            on_verify_failure=on_verify_failure,
            sanitizer=sanitizer,
        )

    def _verify_draft_attempt(
        self,
        ctx: StepContext,
        draft_text: str,
        query: RetrievalQuery | None,
        verification_traces: list[DraftVerificationTrace],
        *,
        label: str,
    ) -> VerificationScorecard:
        """Verifies one draft attempt and appends its full scorecard to the trace."""
        verifier = self._verifier_for(self.timeline)
        scorecard = verifier.verify_draft(
            ctx,
            draft_text,
            source_text=query.text if query is not None else "",
            lang=query.lang if query is not None else None,
        )
        verification_traces.append(
            DraftVerificationTrace(
                attempt=len(verification_traces) + 1,
                label=label,
                scorecard=scorecard,
            )
        )
        return scorecard

    def _run_verification_only(
        self,
        step: int,
        draft_text: str,
        *,
        query: RetrievalQuery | None = None,
        coordinates: StepCoordinates | None = None,
        prepared_turn: PreparedTurn | None = None,
    ) -> StepTrace:
        """Verifies a candidate in a read-only speculative transaction (no extraction)."""
        started = time.perf_counter()
        usage = UsageCollector()
        if prepared_turn is not None:
            usage.extend(prepared_turn.usage.events)
        verification_traces: list[DraftVerificationTrace] = []
        with self.timeline.step(
            step,
            query,
            coordinates=coordinates,
            rerun_clean=False,
        ) as tx:
            self._verify_draft_attempt(
                tx.context,
                draft_text,
                query,
                verification_traces,
                label="candidate",
            )
        return self._build_step_trace(
            tx,
            step=step,
            started=started,
            rerun_clean=False,
            content_hash=None,
            checkpoint_metadata=None,
            usage=usage,
            verification_traces=verification_traces,
            outcome=None,
            voice=_VoiceStats(),
            situated_digest=prepared_turn.digest if prepared_turn is not None else None,
            situated_intent=prepared_turn.intent if prepared_turn is not None else None,
        )

    def _apply_zero_error_policy(
        self,
        step: int,
        branches: Sequence[_CandidateBranch],
        *,
        query: RetrievalQuery | None,
        coordinates: StepCoordinates | None,
        harvest_voice: bool,
        prepared_turn: PreparedTurn | None,
    ) -> _CandidateBranch:
        """Handles the all-failed case: sanitize the best branch or raise."""
        best = max(
            branches,
            key=lambda branch: (branch.scorecard.overall_score, -branch.index),
        )
        if self.on_verify_failure != "sanitize" or self.sanitizer is None:
            raise VerificationBlockedError(best.scorecard, best.trace)

        branch_runner = self._runner_for(
            best.timeline,
            on_verify_failure="sanitize",
            sanitizer=self.sanitizer,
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
        best.scorecard = self._scorecard_from_trace(result.trace)
        return best

    @staticmethod
    def _scorecard_from_trace(trace: StepTrace) -> VerificationScorecard:
        if not trace.verification_traces:
            raise RuntimeError(
                "Expected a verification trace, but none was recorded for the candidate."
            )
        return trace.verification_traces[-1].scorecard

    @staticmethod
    def _retarget_trace_timeline(trace: StepTrace, timeline_id: str) -> StepTrace:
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

    def _stage_voice_harvest(
        self,
        tx: StepTransaction,
        *,
        step: int,
        scene_text: str,
        ctx: StepContext,
        query: RetrievalQuery | None,
        prev_text: str,
        next_text: str,
        outcome: ExtractionOutcome,
        usage: UsageCollector,
        voice: _VoiceStats,
    ) -> None:
        """Harvests voice exemplars and stages them with their stats."""
        with usage.stage("voice_scoring"):
            harvest = self.timeline.voice.harvest(
                scene_text,
                step=step,
                context=ctx,
                source_text=scene_text,
                lang=query.lang if query is not None else None,
                prev_text=prev_text,
                next_text=next_text,
                staged_delta=outcome.normalized_delta,
            )
        voice.candidates_extracted += harvest.candidates_extracted
        voice.gate1_rejected += harvest.gate1_rejected
        voice.gate2_rejected += harvest.gate2_rejected
        if harvest.exemplars:
            tx.stage_exemplars(
                harvest.exemplars,
                bypass_gate=harvest.requires_bypass_gate,
            )
            voice.harvested_count += len(harvest.exemplars)
            voice.harvested_ids.extend(
                ex.exemplar_id for ex in harvest.exemplars if ex.exemplar_id
            )

    def _build_step_trace(
        self,
        tx: StepTransaction,
        *,
        step: int,
        started: float,
        rerun_clean: bool,
        content_hash: str | None,
        checkpoint_metadata: dict[str, Any] | None,
        usage: UsageCollector,
        verification_traces: list[DraftVerificationTrace],
        outcome: ExtractionOutcome | None,
        voice: _VoiceStats,
        situated_digest: SituatedDigest | None = None,
        situated_intent: SituatedIntent | None = None,
    ) -> StepTrace:
        """Assembles the post-commit workflow trace."""
        commit = tx.result
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)

        normalized = outcome.normalized_delta if outcome is not None else StepDelta()
        delta_counts = {
            "entities": len(normalized.entities),
            "edges": len(normalized.edges),
            "episodes": len(normalized.episodes),
            "epistemic_updates": len(normalized.epistemic_updates),
        }
        return StepTrace(
            timeline_id=self.timeline.timeline_id,
            step=step,
            lang=tx.lang,
            rerun_clean=rerun_clean,
            status=tx.status,
            content_hash=content_hash,
            checkpoint_metadata=dict(checkpoint_metadata) if checkpoint_metadata else {},
            duration_ms=duration_ms,
            context=tx.context.to_summary(),
            verification_traces=verification_traces,
            extraction_skipped_by_policy=bool(
                outcome.skipped_by_policy if outcome is not None else False
            ),
            raw_delta=outcome.raw_delta if outcome is not None else None,
            staged_delta=normalized,
            fuzzy_entity_matches=list(outcome.fuzzy_matches) if outcome is not None else [],
            delta_counts=delta_counts,
            voice_harvest=VoiceHarvestTrace(
                candidates_extracted=voice.candidates_extracted,
                gate1_rejected=voice.gate1_rejected,
                gate2_rejected=voice.gate2_rejected,
                staged_count=voice.harvested_count,
                staged_exemplar_ids=list(voice.harvested_ids),
            ),
            harvested_voice_count=voice.harvested_count,
            committed_episode_ids=(
                [ep.episode_id for ep in commit.episodes] if commit is not None else []
            ),
            indexed_exemplar_ids=(
                [ex.exemplar_id for ex in commit.exemplars] if commit is not None else []
            ),
            error=tx.error,
            usage=_build_transaction_usage_summary(usage.events),
            situated_digest=situated_digest,
            situated_intent=situated_intent,
        )


__all__ = [
    "BestOfNRunResult",
    "CandidateEvaluation",
    "DraftSanitizer",
    "ExtractionOutcome",
    "PreparedTurn",
    "StepRunResult",
    "StepRunner",
    "StepTrace",
    "VerificationBlockedError",
]
