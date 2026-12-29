"""Rule selection and dimension-weighted scorecard aggregation (Layer 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ..extractors import JsonCompletionClient
from ..models import (
    VerificationDimension,
    VerificationIssue,
    VerificationScorecard,
)
from ..models.verification import VERIFICATION_SEVERITY_RANK, VerificationSeverity
from ..policy import VerificationPolicy
from .formatting import format_repair_instructions
from .models import VerificationRule, VerifyContext
from .rules_epistemic import DeterministicPOVLeakRule
from .rules_epistemic_probe import ObserverInferenceProbeRule
from .rules_ledger import CommitmentContinuityRule, LedgerFactConsistencyRule
from .rules_localization import ExonymLeakRule, TargetTermComplianceRule
from .rules_register_voice import (
    NearDuplicateEntityRule,
    RegisterVocabularyDriftRule,
    UnexplainedRegisterFlipRule,
    VoiceTargetAlignmentRule,
)

if TYPE_CHECKING:
    from ..engine.timeline import Timeline

_SEVERITY_PENALTY: dict[VerificationSeverity, float] = {
    "error": 0.5,
    "warning": 0.2,
    "info": 0.05,
}


def default_verification_rules(
    *, inference_client: JsonCompletionClient | None = None
) -> list[VerificationRule]:
    """Returns the default built-in verification suite."""
    rules: list[VerificationRule] = [
        ExonymLeakRule(),
        TargetTermComplianceRule(),
        NearDuplicateEntityRule(),
        UnexplainedRegisterFlipRule(),
        RegisterVocabularyDriftRule(),
        VoiceTargetAlignmentRule(),
        DeterministicPOVLeakRule(),
        LedgerFactConsistencyRule(),
        CommitmentContinuityRule(),
    ]
    if inference_client is not None:
        rules.append(ObserverInferenceProbeRule(client=inference_client))
    return rules


def select_rules(
    timeline: Timeline,
    rules: Sequence[VerificationRule] | None,
    *,
    default_rules: Sequence[VerificationRule] | None = None,
    include_rules: Sequence[str] | None = None,
    exclude_rules: Sequence[str] | None = None,
) -> list[VerificationRule]:
    if rules is not None:
        selected = list(rules)
    elif default_rules is not None:
        selected = list(default_rules)
    else:
        selected = default_verification_rules()

    if include_rules is not None:
        allowed = {rule.strip() for rule in include_rules if rule.strip()}
        selected = [rule for rule in selected if rule.name in allowed]
    if exclude_rules is not None:
        blocked = {rule.strip() for rule in exclude_rules if rule.strip()}
        selected = [rule for rule in selected if rule.name not in blocked]

    active_tiers = timeline.policy.graph.active_tiers
    return [rule for rule in selected if rule.required_tiers.issubset(active_tiers)]


def rules_need_epistemic_context(active_rules: Sequence[VerificationRule]) -> bool:
    return any(bool(getattr(rule, "needs_belief_gaps", False)) for rule in active_rules)


def episode_loading_flags(active_rules: Sequence[VerificationRule]) -> tuple[bool, bool]:
    needs_episodes = any(6 in rule.required_tiers for rule in active_rules)
    needs_edge_ep_refs = any(
        bool(getattr(rule, "check_dangling_episode", False)) for rule in active_rules
    )
    return needs_episodes, needs_edge_ep_refs


def rule_continuous_scores(
    rule: VerificationRule, ctx: VerifyContext
) -> dict[str, float]:
    score_fn = getattr(rule, "continuous_scores", None)
    if not callable(score_fn):
        return {}
    raw = score_fn(ctx)
    if not isinstance(raw, Mapping):
        return {}
    return {
        str(dimension): max(0.0, min(1.0, float(value)))
        for dimension, value in raw.items()
    }


def collect_issues_and_scores(
    active_rules: Sequence[VerificationRule],
    ctx: VerifyContext,
    *,
    min_rank: int,
) -> tuple[list[VerificationIssue], dict[str, float]]:
    issues: list[VerificationIssue] = []
    continuous: dict[str, float] = {}
    for rule in active_rules:
        for dimension, value in rule_continuous_scores(rule, ctx).items():
            current = continuous.get(dimension)
            continuous[dimension] = value if current is None else min(current, value)
        for issue in rule.check(ctx):
            if VERIFICATION_SEVERITY_RANK[issue.severity] >= min_rank:
                issues.append(issue)
    return issues, continuous


def build_scorecard(
    *,
    timeline_id: str,
    steps_audited: Sequence[int],
    active_rules: Sequence[VerificationRule],
    issues: Sequence[VerificationIssue],
    continuous_scores: Mapping[str, float],
    policy: VerificationPolicy,
) -> VerificationScorecard:
    active_dimensions: set[VerificationDimension] = {
        rule.dimension for rule in active_rules
    }
    for issue in issues:
        active_dimensions.add(issue.dimension)
    penalties: dict[VerificationDimension, float] = {}
    for issue in issues:
        penalties[issue.dimension] = penalties.get(issue.dimension, 0.0) + (
            _SEVERITY_PENALTY[issue.severity]
        )
    scores: dict[VerificationDimension, float] = {}
    for dimension in active_dimensions:
        penalty_score = max(0.0, 1.0 - penalties.get(dimension, 0.0))
        continuous = continuous_scores.get(dimension)
        if continuous is None:
            scores[dimension] = penalty_score
        else:
            scores[dimension] = min(penalty_score, float(continuous))
    rounded_scores = {
        dimension: round(value, 4) for dimension, value in scores.items()
    }

    total_weight = sum(policy.weight(dimension) for dimension in rounded_scores)
    if total_weight > 0.0:
        overall = (
            sum(
                rounded_scores[dimension] * policy.weight(dimension)
                for dimension in rounded_scores
            )
            / total_weight
        )
    else:
        overall = 1.0
    overall = round(float(overall), 4)

    passed = not any(
        VERIFICATION_SEVERITY_RANK[issue.severity]
        >= VERIFICATION_SEVERITY_RANK[policy.fail_on]
        for issue in issues
    )
    ordered_issues = tuple(
        sorted(
            issues,
            key=lambda issue: (
                -VERIFICATION_SEVERITY_RANK[issue.severity],
                issue.step if issue.step is not None else -1,
                issue.rule_id,
                issue.target_key or "",
            ),
        )
    )
    provisional = VerificationScorecard(
        passed=passed,
        overall_score=overall,
        scores=rounded_scores,
        issues=ordered_issues,
        timeline_id=timeline_id,
        steps_audited=tuple(steps_audited),
        rules_executed=tuple(rule.name for rule in active_rules),
    )
    repair_brief = (
        ""
        if passed
        else format_repair_instructions(
            provisional, min_severity=policy.fail_on, include_snippets=True
        )
    )
    return provisional.model_copy(update={"repair_brief": repair_brief})


__all__ = [
    "build_scorecard",
    "collect_issues_and_scores",
    "default_verification_rules",
    "episode_loading_flags",
    "rule_continuous_scores",
    "rules_need_epistemic_context",
    "select_rules",
]
