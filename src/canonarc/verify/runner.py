"""Timeline-bound verification orchestration and scorecard construction (Layer 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..engine.snapshot import TimelineSnapshot
from ..epistemics import POVSpec
from ..extractors import JsonCompletionClient
from ..models import (
    CommitmentRecord,
    EntityRecord,
    EpisodeInput,
    EpisodeRecord,
    EpistemicDiffReport,
    ObservedBehavior,
    POVView,
    StepContext,
    VerificationDimension,
    VerificationIssue,
    VerificationScorecard,
)
from ..models.verification import (
    VERIFICATION_SEVERITY_RANK,
    VerificationSeverity,
    infer_verification_export_format,
)
from ..policy import VerificationPolicy
from .models import (
    DuplicateCandidate,
    StepTextEntry,
    StepTextProvider,
    VerificationRule,
    VerifyContext,
    duplicate_candidate_from_issue,
)
from .rules_epistemic import DeterministicPOVLeakRule, ObserverInferenceProbeRule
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
_CO_PRESENT_KINDS: frozenset[str] = frozenset({"character", "agent"})
_MAX_AUTO_OBSERVERS = 12


def _pov_label(pov: POVSpec) -> str:
    if pov.scope_mode == "public":
        return "public"
    if pov.scope_mode == "reader":
        return "reader"
    if pov.chain:
        return ">".join(pov.chain)
    if pov.entity_ids:
        return (
            pov.entity_ids[0]
            if len(pov.entity_ids) == 1
            else "+".join(pov.entity_ids)
        )
    return "omniscient"


def default_verification_rules(
    *, inference_client: JsonCompletionClient | None = None
) -> list[VerificationRule]:
    """Returns the default built-in verification suite.

    Structural/script rules remain opt-in.  The dual-POV deterministic gate and
    ledger checks are enabled but no-op when their inputs are absent.
    The isolated-observer model probe is added only when a client is supplied.
    """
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


def _select_rules(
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


def _derive_author_pov(
    explicit: POVSpec | None, step_context: StepContext | None
) -> POVSpec | None:
    if explicit is not None:
        return explicit
    if step_context is None or not isinstance(step_context.view, POVView):
        return None
    view = step_context.view
    if view.pov_chain:
        return POVSpec(chain=tuple(view.pov_chain), mode="all")
    if view.pov_entity_ids:
        return POVSpec(
            entity_ids=tuple(view.pov_entity_ids), mode=view.pov_mode
        )
    return None


def _derive_observer_povs(
    explicit: Sequence[POVSpec] | None,
    policy: VerificationPolicy,
    *,
    step_context: StepContext | None,
    entities: Sequence[EntityRecord],
) -> tuple[POVSpec, ...]:
    if explicit is not None:
        return tuple(explicit)

    mode = policy.default_observer_povs
    if mode == "public":
        return (POVSpec.public(),)
    if mode == "reader":
        return (POVSpec.reader(),)

    candidates: list[EntityRecord] = []
    if step_context is not None:
        candidates.extend(step_context.entities)
        candidates.extend(step_context.related_entities)
    else:
        candidates.extend(entities)
    ids: list[str] = []
    for entity in candidates:
        if getattr(entity, "is_masked", False):
            continue
        if entity.kind not in _CO_PRESENT_KINDS:
            continue
        if entity.entity_id.startswith("masked:"):
            continue
        if entity.entity_id not in ids:
            ids.append(entity.entity_id)
        if len(ids) >= _MAX_AUTO_OBSERVERS:
            break
    observers = [POVSpec.single(entity_id) for entity_id in ids]
    if mode == "co_present_and_public":
        observers.append(POVSpec.public())
    return tuple(observers)


def _build_belief_gaps(
    timeline: Timeline,
    step: int,
    *,
    author_pov: POVSpec | None,
    observer_povs: Sequence[POVSpec],
    cutoff_step: int,
) -> dict[str, EpistemicDiffReport]:
    gaps: dict[str, EpistemicDiffReport] = {}
    author_arg: POVSpec | str = author_pov if author_pov is not None else "omniscient"
    for observer in observer_povs:
        label = _pov_label(observer)
        report = timeline.epistemics.diff(
            author_arg,
            observer,
            at_step=cutoff_step,
            perspective="subjective",
        )
        gaps[label] = report
        gaps.setdefault(report.observer_b, report)
    return gaps


def _unpack_step_text(entry: StepTextEntry | None) -> tuple[str, str]:
    if entry is None:
        return "", ""
    if isinstance(entry, tuple):
        return entry[0], entry[1]
    return "", entry


def _rules_need_epistemic_context(
    active_rules: Sequence[VerificationRule],
) -> bool:
    return any(
        rule.name in {"deterministic_pov_leak", "observer_inference_probe"}
        or bool(getattr(rule, "needs_belief_gaps", False))
        for rule in active_rules
    )


def _episode_loading_flags(
    active_rules: Sequence[VerificationRule],
) -> tuple[bool, bool]:
    needs_episodes = any(6 in rule.required_tiers for rule in active_rules)
    needs_edge_ep_refs = any(
        bool(getattr(rule, "check_dangling_episode", False))
        for rule in active_rules
    )
    return needs_episodes, needs_edge_ep_refs


def _rule_continuous_scores(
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


def _collect_issues_and_scores(
    active_rules: Sequence[VerificationRule],
    ctx: VerifyContext,
    *,
    min_rank: int,
) -> tuple[list[VerificationIssue], dict[str, float]]:
    issues: list[VerificationIssue] = []
    continuous: dict[str, float] = {}
    for rule in active_rules:
        for dimension, value in _rule_continuous_scores(rule, ctx).items():
            current = continuous.get(dimension)
            continuous[dimension] = value if current is None else min(current, value)
        for issue in rule.check(ctx):
            if VERIFICATION_SEVERITY_RANK[issue.severity] >= min_rank:
                issues.append(issue)
    return issues, continuous


def _build_scorecard(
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
            # Blend a continuous metric (e.g. Voice Bank cosine alignment) with
            # the issue-penalty ceiling so low alignment is not double-punished.
            scores[dimension] = min(penalty_score, float(continuous))
    rounded_scores = {
        dimension: round(value, 4) for dimension, value in scores.items()
    }

    total_weight = sum(policy.weight(dimension) for dimension in rounded_scores)
    if total_weight > 0.0:
        overall = sum(
            rounded_scores[dimension] * policy.weight(dimension)
            for dimension in rounded_scores
        ) / total_weight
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
        else provisional.format_repair_instructions(
            min_severity=policy.fail_on, include_snippets=True
        )
    )
    return provisional.model_copy(
        update={"repair_brief": repair_brief}
    )


def _assemble_context(
    *,
    timeline: Timeline,
    snapshot: TimelineSnapshot,
    ctx_fields: Mapping[str, Any],
    author_pov: POVSpec | None,
    observer_povs: Sequence[POVSpec],
    belief_gaps: Mapping[str, EpistemicDiffReport],
    staged_commitments: Sequence[CommitmentRecord],
    staged_facts: Sequence[EpisodeInput],
    committed_commitments: Sequence[CommitmentRecord],
    committed_behaviors: Sequence[ObservedBehavior],
) -> VerifyContext:
    return VerifyContext(
        timeline_id=timeline.timeline_id,
        snapshot=snapshot,
        timeline=timeline,
        author_pov=author_pov,
        observer_povs=tuple(observer_povs),
        belief_gaps=dict(belief_gaps),
        staged_commitments=tuple(staged_commitments),
        staged_facts=tuple(staged_facts),
        committed_commitments=tuple(committed_commitments),
        committed_behaviors=tuple(committed_behaviors),
        **ctx_fields,
    )


def build_verify_context(
    timeline: Timeline,
    step: int,
    *,
    source_text: str = "",
    target_text: str = "",
    lang: str | None = None,
    load_episodes: bool | None = None,
    load_episodes_if_edge_refs: bool = False,
    author_pov: POVSpec | None = None,
    observer_povs: Sequence[POVSpec] | None = None,
    staged_commitments: Sequence[CommitmentRecord] = (),
    staged_facts: Sequence[EpisodeInput] = (),
    committed_commitments: Sequence[CommitmentRecord] = (),
    committed_behaviors: Sequence[ObservedBehavior] = (),
) -> VerifyContext:
    """Builds a read-only :class:`VerifyContext` for a committed step."""
    tier6 = timeline.policy.graph.has_tier(6)
    wants_episodes = bool(tier6 and load_episodes is not False)
    snapshot = timeline.snapshot(step, include_episodes=wants_episodes)
    entities, aliases, edges = (
        list(snapshot.entities),
        list(snapshot.aliases),
        list(snapshot.edges),
    )
    new_entities = tuple(
        entity
        for entity in entities
        if entity.valid_from_step == step and entity.revision_count <= 1
    )
    mutated_edges = tuple(
        edge for edge in edges if edge.valid_from_step == step
    )
    if (
        not wants_episodes
        and tier6
        and load_episodes_if_edge_refs
        and any(edge.caused_by_episode_id for edge in mutated_edges)
    ):
        snapshot = timeline.snapshot(step, include_episodes=True)
        wants_episodes = True
    episodes_at_step: tuple[EpisodeRecord, ...] = ()
    all_episode_ids: frozenset[str] = frozenset()
    if wants_episodes:
        all_episode_ids = frozenset(
            episode.episode_id
            for episode in snapshot.episodes
            if episode.episode_id
        )
        episodes_at_step = tuple(
            episode for episode in snapshot.episodes if episode.step == step
        )
    effective_author = _derive_author_pov(author_pov, None)
    effective_observers = _derive_observer_povs(
        observer_povs,
        timeline.policy.verification,
        step_context=None,
        entities=entities,
    )
    belief_gaps = (
        _build_belief_gaps(
            timeline,
            step,
            author_pov=effective_author,
            observer_povs=effective_observers,
            cutoff_step=step,
        )
        if effective_observers
        else {}
    )
    text_processor = snapshot.text_processor or timeline.text_processor
    return _assemble_context(
        timeline=timeline,
        snapshot=snapshot,
        ctx_fields={
            "step": step,
            "source_text": source_text,
            "target_text": target_text,
            "entities": tuple(entities),
            "new_entities": new_entities,
            "aliases": tuple(aliases),
            "edges": tuple(edges),
            "mutated_edges": mutated_edges,
            "episodes": episodes_at_step,
            "all_episode_ids": all_episode_ids,
            "all_episodes": tuple(snapshot.episodes) if wants_episodes else (),
            "config": snapshot.policy or timeline.policy,
            "lang": lang,
            "ignore_patterns": text_processor.ignore_patterns,
            "text_normalizer": text_processor.normalizer,
        },
        author_pov=effective_author,
        observer_povs=effective_observers,
        belief_gaps=belief_gaps,
        staged_commitments=staged_commitments,
        staged_facts=staged_facts,
        committed_commitments=committed_commitments,
        committed_behaviors=committed_behaviors,
    )


def _build_draft_verify_context(
    timeline: Timeline,
    step: int,
    *,
    source_text: str,
    target_text: str,
    context: StepContext | None,
    lang: str | None,
    load_episodes: bool | None,
    load_episodes_if_edge_refs: bool,
    include_all_timeline_entities: bool,
    author_pov: POVSpec | None,
    observer_povs: Sequence[POVSpec] | None,
    staged_commitments: Sequence[CommitmentRecord],
    staged_facts: Sequence[EpisodeInput],
    committed_commitments: Sequence[CommitmentRecord],
    committed_behaviors: Sequence[ObservedBehavior],
) -> VerifyContext:
    cutoff_step = max(0, step - 1)
    tier6 = timeline.policy.graph.has_tier(6)
    wants_episodes = bool(
        tier6
        and (
            load_episodes is True
            or load_episodes is None
        )
    )
    snapshot = timeline.snapshot(cutoff_step, include_episodes=wants_episodes)
    all_entities = list(snapshot.entities)
    all_aliases = list(snapshot.aliases)
    all_edges = list(snapshot.edges)
    if (
        not wants_episodes
        and tier6
        and load_episodes_if_edge_refs
        and any(edge.caused_by_episode_id for edge in all_edges if edge.valid_from_step == step)
    ):
        snapshot = timeline.snapshot(cutoff_step, include_episodes=True)
        wants_episodes = True

    if context is not None and not include_all_timeline_entities:
        entity_map: dict[str, EntityRecord] = {
            entity.entity_id: entity
            for entity in [*context.entities, *context.related_entities]
        }
        entities = tuple(entity_map.values())
        active_ids = set(entity_map)
        aliases = tuple(
            alias for alias in all_aliases if alias.entity_id in active_ids
        )
        edges = tuple(context.active_edges)
        resolved_mentions = tuple(context.resolved_mentions)
    else:
        entities = tuple(all_entities)
        aliases = tuple(all_aliases)
        edges = tuple(all_edges)
        resolved_mentions = (
            tuple(context.resolved_mentions) if context is not None else ()
        )

    episodes = tuple(context.episodes) if context is not None else ()
    episode_ids = frozenset(
        episode.episode_id for episode in episodes if episode.episode_id
    )
    effective_author = _derive_author_pov(author_pov, context)
    effective_observers = _derive_observer_povs(
        observer_povs,
        timeline.policy.verification,
        step_context=context,
        entities=entities,
    )
    belief_gaps = (
        _build_belief_gaps(
            timeline,
            step,
            author_pov=effective_author,
            observer_povs=effective_observers,
            cutoff_step=cutoff_step,
        )
        if effective_observers
        else {}
    )
    config = snapshot.policy or timeline.policy
    return _assemble_context(
        timeline=timeline,
        snapshot=snapshot,
        ctx_fields={
            "step": step,
            "step_context": context,
            "source_text": source_text,
            "target_text": target_text,
            "entities": entities,
            "new_entities": (),
            "aliases": aliases,
            "edges": edges,
            "mutated_edges": (),
            "episodes": episodes,
            "all_episode_ids": episode_ids,
            "all_episodes": tuple(snapshot.episodes) if wants_episodes else (),
            "background_edges": (
                tuple(context.background_edges)
                if context is not None
                else ()
            ),
            "view": context.view if context is not None else None,
            "resolved_mentions": resolved_mentions,
            "config": config,
            "lang": lang,
            "ignore_patterns": timeline.text_processor.ignore_patterns,
            "text_normalizer": timeline.text_processor.normalizer,
        },
        author_pov=effective_author,
        observer_povs=effective_observers,
        belief_gaps=belief_gaps,
        staged_commitments=staged_commitments,
        staged_facts=staged_facts,
        committed_commitments=committed_commitments,
        committed_behaviors=committed_behaviors,
    )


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
    active_rules = _select_rules(
        timeline,
        rules,
        include_rules=include_rules,
        exclude_rules=exclude_rules,
    )
    needs_episodes, needs_edge_refs = _episode_loading_flags(active_rules)
    needs_epistemic = (
        _rules_need_epistemic_context(active_rules) or observer_povs is not None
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
    issues, continuous = _collect_issues_and_scores(
        active_rules, ctx, min_rank=min_rank
    )
    return _build_scorecard(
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
    active_rules = _select_rules(
        timeline,
        rules,
        include_rules=include_rules,
        exclude_rules=exclude_rules,
    )
    needs_episodes, needs_edge_refs = _episode_loading_flags(active_rules)
    needs_epistemic = (
        _rules_need_epistemic_context(active_rules) or observer_povs is not None
    )
    ctx = _build_draft_verify_context(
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
    issues, continuous = _collect_issues_and_scores(
        active_rules, ctx, min_rank=min_rank
    )
    return _build_scorecard(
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
    active_rules = _select_rules(
        timeline,
        rules,
        include_rules=include_rules,
        exclude_rules=exclude_rules,
    )
    needs_episodes, needs_edge_refs = _episode_loading_flags(active_rules)
    needs_epistemic = _rules_need_epistemic_context(active_rules)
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
            for dimension, value in _rule_continuous_scores(rule, ctx).items():
                continuous_totals[dimension] = (
                    continuous_totals.get(dimension, 0.0) + value
                )
                continuous_counts[dimension] = (
                    continuous_counts.get(dimension, 0) + 1
                )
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
    return _build_scorecard(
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
    ctx = build_verify_context(
        timeline, eff_step, observer_povs=(), load_episodes=False
    )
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
        observer_inference_client: JsonCompletionClient | None = None,
    ) -> None:
        self.timeline = timeline
        self.inference_client = inference_client or observer_inference_client
        if rules is not None:
            self.rules: list[VerificationRule] | None = list(rules)
        elif self.inference_client is not None:
            self.rules = default_verification_rules(
                inference_client=self.inference_client
            )
        else:
            self.rules = None

    def verify_step(
        self,
        step: int,
        source_text: str = "",
        target_text: str = "",
        *,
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
