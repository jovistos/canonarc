"""Timeline-bound verification orchestration (Layer 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ..epistemics import POVSpec
from ..extractors import JsonCompletionClient
from ..models import (
    CommitmentRecord,
    EpisodeInput,
    ObservedBehavior,
    StepContext,
    VerificationIssue,
    VerificationScorecard,
)
from ..models.verification import VERIFICATION_SEVERITY_RANK, VerificationSeverity
from .context import build_draft_verify_context, build_verify_context
from .formatting import infer_verification_export_format
from .models import (
    DuplicateCandidate,
    StepTextEntry,
    StepTextProvider,
    VerificationRule,
    duplicate_candidate_from_issue,
)
from .rules_register_voice import NearDuplicateEntityRule
from .scorecard import (
    build_scorecard,
    collect_issues_and_scores,
    default_verification_rules,
    episode_loading_flags,
    rule_continuous_scores,
    rules_need_epistemic_context,
    select_rules,
)

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


def _unpack_step_text(entry: StepTextEntry | None) -> tuple[str, str]:
    if entry is None:
        return "", ""
    if isinstance(entry, tuple):
        return entry[0], entry[1]
    return "", entry


def run_verify_step(
    timeline: Timeline,
    step: int,
    *,
    source_text: str = "",
    target_text: str = "",
    rules: Sequence[VerificationRule] | None = None,
    include_rules: Sequence[str] | None = None,
    exclude_rules: Sequence[str] | None = None,
    min_severity: VerificationSeverity = "info",
    lang: str | None = None,
    author_pov: POVSpec | None = None,
    observer_povs: Sequence[POVSpec] | None = None,
    staged_commitments: Sequence[CommitmentRecord] = (),
    staged_facts: Sequence[EpisodeInput] = (),
    committed_commitments: Sequence[CommitmentRecord] = (),
    committed_behaviors: Sequence[ObservedBehavior] = (),
) -> VerificationScorecard:
    active_rules = select_rules(
        timeline,
        rules,
        include_rules=include_rules,
        exclude_rules=exclude_rules,
    )
    needs_episodes, needs_edge_refs = episode_loading_flags(active_rules)
    needs_epistemic = (
        rules_need_epistemic_context(active_rules) or observer_povs is not None
    )
    ctx = build_verify_context(
        timeline,
        step,
        source_text=source_text,
        target_text=target_text,
        lang=lang,
        load_episodes=needs_episodes,
        load_episodes_if_edge_refs=needs_edge_refs,
        author_pov=author_pov,
        observer_povs=observer_povs if needs_epistemic else (),
        staged_commitments=staged_commitments,
        staged_facts=staged_facts,
        committed_commitments=committed_commitments,
        committed_behaviors=committed_behaviors,
    )
    min_rank = VERIFICATION_SEVERITY_RANK[min_severity]
    issues, continuous = collect_issues_and_scores(active_rules, ctx, min_rank=min_rank)
    return build_scorecard(
        timeline_id=timeline.timeline_id,
        steps_audited=[step],
        active_rules=active_rules,
        issues=issues,
        continuous_scores=continuous,
        policy=timeline.policy.verification,
    )


def run_verify_draft(
    timeline: Timeline,
    step: int,
    *,
    source_text: str = "",
    target_text: str = "",
    context: StepContext | None = None,
    rules: Sequence[VerificationRule] | None = None,
    include_rules: Sequence[str] | None = None,
    exclude_rules: Sequence[str] | None = None,
    min_severity: VerificationSeverity = "info",
    lang: str | None = None,
    include_all_timeline_entities: bool = False,
    author_pov: POVSpec | None = None,
    observer_povs: Sequence[POVSpec] | None = None,
    staged_commitments: Sequence[CommitmentRecord] = (),
    staged_facts: Sequence[EpisodeInput] = (),
    committed_commitments: Sequence[CommitmentRecord] = (),
    committed_behaviors: Sequence[ObservedBehavior] = (),
) -> VerificationScorecard:
    active_rules = select_rules(
        timeline,
        rules,
        include_rules=include_rules,
        exclude_rules=exclude_rules,
    )
    needs_episodes, needs_edge_refs = episode_loading_flags(active_rules)
    needs_epistemic = (
        rules_need_epistemic_context(active_rules) or observer_povs is not None
    )
    ctx = build_draft_verify_context(
        timeline,
        step,
        source_text=source_text,
        target_text=target_text,
        context=context,
        lang=lang,
        load_episodes=needs_episodes,
        load_episodes_if_edge_refs=needs_edge_refs,
        include_all_timeline_entities=include_all_timeline_entities,
        author_pov=author_pov,
        observer_povs=observer_povs if needs_epistemic else (),
        staged_commitments=staged_commitments,
        staged_facts=staged_facts,
        committed_commitments=committed_commitments,
        committed_behaviors=committed_behaviors,
    )
    min_rank = VERIFICATION_SEVERITY_RANK[min_severity]
    issues, continuous = collect_issues_and_scores(active_rules, ctx, min_rank=min_rank)
    return build_scorecard(
        timeline_id=timeline.timeline_id,
        steps_audited=[step],
        active_rules=active_rules,
        issues=issues,
        continuous_scores=continuous,
        policy=timeline.policy.verification,
    )


def run_verify_timeline(
    timeline: Timeline,
    *,
    from_step: int = 0,
    to_step: int | None = None,
    texts: Mapping[int, StepTextEntry] | None = None,
    text_provider: StepTextProvider | None = None,
    rules: Sequence[VerificationRule] | None = None,
    include_rules: Sequence[str] | None = None,
    exclude_rules: Sequence[str] | None = None,
    min_severity: VerificationSeverity = "info",
    lang: str | None = None,
    load_episodes: bool | None = None,
) -> VerificationScorecard:
    if texts is not None and text_provider is not None:
        raise ValueError("Pass either 'texts' or 'text_provider', not both.")

    info = timeline.info()
    end_step = info.head_step if to_step is None else to_step
    if texts:
        max_text_step = max(texts)
        if to_step is None and max_text_step > end_step:
            end_step = max_text_step
    steps = list(range(max(0, from_step), end_step + 1))
    active_rules = select_rules(
        timeline,
        rules,
        include_rules=include_rules,
        exclude_rules=exclude_rules,
    )
    needs_episodes, needs_edge_refs = episode_loading_flags(active_rules)
    needs_epistemic = rules_need_epistemic_context(active_rules)
    min_rank = VERIFICATION_SEVERITY_RANK[min_severity]

    all_issues: list[VerificationIssue] = []
    seen_global_keys: set[tuple[str, str, str | None]] = set()
    continuous_totals: dict[str, float] = {}
    continuous_counts: dict[str, int] = {}
    for step in steps:
        if text_provider is not None:
            source, target = _unpack_step_text(text_provider(step))
        elif texts is not None and step in texts:
            source, target = _unpack_step_text(texts[step])
        else:
            source, target = "", ""
        ctx = build_verify_context(
            timeline,
            step,
            source_text=source,
            target_text=target,
            lang=lang,
            load_episodes=needs_episodes if load_episodes is None else load_episodes,
            load_episodes_if_edge_refs=needs_edge_refs,
            observer_povs=None if needs_epistemic else (),
        )
        for rule in active_rules:
            for dimension, value in rule_continuous_scores(rule, ctx).items():
                continuous_totals[dimension] = (
                    continuous_totals.get(dimension, 0.0) + value
                )
                continuous_counts[dimension] = continuous_counts.get(dimension, 0) + 1
            for issue in rule.check(ctx):
                if VERIFICATION_SEVERITY_RANK[issue.severity] < min_rank:
                    continue
                if issue.code == "register_vocabulary_drift":
                    dedup_key = (issue.code, issue.message, issue.target_key)
                    if dedup_key in seen_global_keys:
                        continue
                    seen_global_keys.add(dedup_key)
                all_issues.append(issue)

    averaged_continuous = {
        dimension: total / continuous_counts[dimension]
        for dimension, total in continuous_totals.items()
        if continuous_counts.get(dimension)
    }
    return build_scorecard(
        timeline_id=timeline.timeline_id,
        steps_audited=steps,
        active_rules=active_rules,
        issues=all_issues,
        continuous_scores=averaged_continuous,
        policy=timeline.policy.verification,
    )


def find_duplicate_candidates(
    timeline: Timeline,
    *,
    at_step: int | None = None,
    fuzzy_threshold: float = 88.0,
    same_kind_only: bool = True,
) -> list[DuplicateCandidate]:
    info = timeline.info()
    eff_step = info.head_step if at_step is None else at_step
    if eff_step < 0:
        raise ValueError(f"at_step must be non-negative, got {eff_step}.")
    ctx = build_verify_context(timeline, eff_step, observer_povs=(), load_episodes=False)
    rule = NearDuplicateEntityRule(
        fuzzy_threshold=fuzzy_threshold,
        same_kind_only=same_kind_only,
        check_all_entities=True,
    )
    issues = rule.check(ctx)
    candidates = [
        candidate
        for issue in issues
        if (candidate := duplicate_candidate_from_issue(issue)) is not None
    ]
    candidates.sort(
        key=lambda candidate: (
            -candidate.score,
            candidate.duplicate_id,
            candidate.canonical_id,
        )
    )
    return candidates


class VerificationService:
    """Layer 3 verification service consuming a ``Timeline``."""

    def __init__(
        self,
        timeline: Timeline,
        *,
        rules: Sequence[VerificationRule] | None = None,
        inference_client: JsonCompletionClient | None = None,
    ) -> None:
        self.timeline = timeline
        self.inference_client = inference_client
        self.rules: list[VerificationRule] = (
            list(rules)
            if rules is not None
            else default_verification_rules(inference_client=inference_client)
        )

    def verify_step(
        self,
        step: int,
        *,
        source_text: str = "",
        target_text: str = "",
        rules: Sequence[VerificationRule] | None = None,
        include_rules: Sequence[str] | None = None,
        exclude_rules: Sequence[str] | None = None,
        min_severity: VerificationSeverity = "info",
        lang: str | None = None,
        author_pov: POVSpec | None = None,
        observer_povs: Sequence[POVSpec] | None = None,
        staged_commitments: Sequence[CommitmentRecord] = (),
        staged_facts: Sequence[EpisodeInput] = (),
        committed_commitments: Sequence[CommitmentRecord] = (),
        committed_behaviors: Sequence[ObservedBehavior] = (),
    ) -> VerificationScorecard:
        return run_verify_step(
            self.timeline,
            step,
            source_text=source_text,
            target_text=target_text,
            rules=rules if rules is not None else self.rules,
            include_rules=include_rules,
            exclude_rules=exclude_rules,
            min_severity=min_severity,
            lang=lang,
            author_pov=author_pov,
            observer_povs=observer_povs,
            staged_commitments=staged_commitments,
            staged_facts=staged_facts,
            committed_commitments=committed_commitments,
            committed_behaviors=committed_behaviors,
        )

    def verify_draft(
        self,
        ctx: StepContext,
        target_text: str,
        *,
        source_text: str | None = None,
        rules: Sequence[VerificationRule] | None = None,
        include_rules: Sequence[str] | None = None,
        exclude_rules: Sequence[str] | None = None,
        min_severity: VerificationSeverity = "info",
        lang: str | None = None,
        include_all_timeline_entities: bool = False,
        label: str | None = None,
        author_pov: POVSpec | None = None,
        observer_povs: Sequence[POVSpec] | None = None,
        staged_commitments: Sequence[CommitmentRecord] = (),
        staged_facts: Sequence[EpisodeInput] = (),
        committed_commitments: Sequence[CommitmentRecord] = (),
        committed_behaviors: Sequence[ObservedBehavior] = (),
    ) -> VerificationScorecard:
        _ = label
        return run_verify_draft(
            self.timeline,
            ctx.step,
            source_text=source_text or "",
            target_text=target_text,
            context=ctx,
            rules=rules if rules is not None else self.rules,
            include_rules=include_rules,
            exclude_rules=exclude_rules,
            min_severity=min_severity,
            lang=lang,
            include_all_timeline_entities=include_all_timeline_entities,
            author_pov=author_pov,
            observer_povs=observer_povs,
            staged_commitments=staged_commitments,
            staged_facts=staged_facts,
            committed_commitments=committed_commitments,
            committed_behaviors=committed_behaviors,
        )

    def verify_timeline(
        self,
        *,
        from_step: int = 0,
        to_step: int | None = None,
        texts: Mapping[int, StepTextEntry] | None = None,
        text_provider: StepTextProvider | None = None,
        rules: Sequence[VerificationRule] | None = None,
        include_rules: Sequence[str] | None = None,
        exclude_rules: Sequence[str] | None = None,
        min_severity: VerificationSeverity = "info",
        lang: str | None = None,
        load_episodes: bool | None = None,
    ) -> VerificationScorecard:
        return run_verify_timeline(
            self.timeline,
            from_step=from_step,
            to_step=to_step,
            texts=texts,
            text_provider=text_provider,
            rules=rules if rules is not None else self.rules,
            include_rules=include_rules,
            exclude_rules=exclude_rules,
            min_severity=min_severity,
            lang=lang,
            load_episodes=load_episodes,
        )

    def find_duplicate_candidates(
        self,
        *,
        at_step: int | None = None,
        fuzzy_threshold: float = 88.0,
        same_kind_only: bool = True,
    ) -> list[DuplicateCandidate]:
        return find_duplicate_candidates(
            self.timeline,
            at_step=at_step,
            fuzzy_threshold=fuzzy_threshold,
            same_kind_only=same_kind_only,
        )


__all__ = [
    "VerificationService",
    "build_verify_context",
    "default_verification_rules",
    "find_duplicate_candidates",
    "infer_verification_export_format",
    "run_verify_draft",
    "run_verify_step",
    "run_verify_timeline",
]
