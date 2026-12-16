from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeRecord,
    StepContext,
)
from .models import (
    _SEVERITY_RANK,
    AuditContext,
    AuditIssue,
    AuditReport,
    AuditRule,
    AuditSeverity,
    DuplicateCandidate,
    StepTextEntry,
    StepTextProvider,
    _duplicate_candidate_from_issue,
)
from .rules_continuity import (
    NearDuplicateEntityRule,
    RegisterVocabularyDriftRule,
    UnexplainedRegisterFlipRule,
)
from .rules_translation import ExonymLeakRule, TargetTermComplianceRule

if TYPE_CHECKING:
    from ..engine import Timeline


def default_audit_rules() -> list[AuditRule]:
    """Returns the default built-in AuditRule suite."""
    return [
        ExonymLeakRule(),
        TargetTermComplianceRule(),
        NearDuplicateEntityRule(),
        UnexplainedRegisterFlipRule(),
        RegisterVocabularyDriftRule(),
    ]


def _load_graph_state(
    timeline: Timeline,
    step: int,
    *,
    include_episodes: bool = False,
) -> tuple[list[EntityRecord], list[AliasRecord], list[DirectedEdgeRecord], tuple[EpisodeRecord, ...]]:
    snapshot = timeline.snapshot(step, include_episodes=include_episodes)
    return (
        list(snapshot.entities),
        list(snapshot.aliases),
        list(snapshot.edges),
        tuple(snapshot.episodes),
    )


def build_audit_context(
    timeline: Timeline,
    step: int,
    *,
    source_text: str = "",
    target_text: str = "",
    lang: str | None = None,
    load_episodes: bool | None = None,
    load_episodes_if_edge_refs: bool = False,
    speech_acts: Sequence[object] = (),
) -> AuditContext:
    """Constructs a read-only AuditContext snapshot for a single step.

    The common path uses **one** ``timeline.snapshot(...)`` call. The only
    exception is the lazy dangling-reference case, where graph state must be
    inspected before deciding whether episode rows are worth loading.
    """
    tl = timeline.timeline_id
    tier6 = timeline.policy.graph.has_tier(6)
    wants_episodes = bool(tier6 and load_episodes is not False)
    snapshot = timeline.snapshot(step, include_episodes=wants_episodes)
    entities, aliases, edges = (
        list(snapshot.entities),
        list(snapshot.aliases),
        list(snapshot.edges),
    )
    new_entities = tuple(
        e for e in entities if e.valid_from_step == step and e.revision_count <= 1
    )
    mutated_edges = tuple(e for e in edges if e.valid_from_step == step)

    if (
        not wants_episodes
        and tier6
        and load_episodes_if_edge_refs
        and any(e.caused_by_episode_id for e in mutated_edges)
    ):
        snapshot = timeline.snapshot(step, include_episodes=True)
        wants_episodes = True

    episodes_at_step: tuple[EpisodeRecord, ...] = ()
    all_episode_ids: frozenset[str] = frozenset()
    if wants_episodes:
        all_episode_ids = frozenset(ep.episode_id for ep in snapshot.episodes if ep.episode_id)
        episodes_at_step = tuple(ep for ep in snapshot.episodes if ep.step == step)

    text_processor = snapshot.text_processor or timeline.text_processor
    return AuditContext(
        timeline_id=tl,
        step=step,
        source_text=source_text,
        target_text=target_text,
        entities=tuple(entities),
        new_entities=new_entities,
        aliases=tuple(aliases),
        edges=tuple(edges),
        mutated_edges=mutated_edges,
        episodes=episodes_at_step,
        all_episode_ids=all_episode_ids,
        all_episodes=tuple(snapshot.episodes) if wants_episodes else (),
        config=snapshot.policy or timeline.policy,
        lang=lang,
        speech_acts=tuple(speech_acts or ()),
        ignore_patterns=text_processor.ignore_patterns,
        text_normalizer=text_processor.normalizer,
    )


def _select_rules(
    timeline: Timeline,
    rules: Sequence[AuditRule] | None,
    *,
    default_rules: Sequence[AuditRule] | None = None,
    include_rules: Sequence[str] | None = None,
    exclude_rules: Sequence[str] | None = None,
) -> list[AuditRule]:
    if rules is not None:
        selected = list(rules)
    elif default_rules is not None:
        selected = list(default_rules)
    else:
        selected = default_audit_rules()

    if include_rules is not None:
        allowed = {r.strip() for r in include_rules if r.strip()}
        selected = [r for r in selected if r.name in allowed]
    if exclude_rules is not None:
        blocked = {r.strip() for r in exclude_rules if r.strip()}
        selected = [r for r in selected if r.name not in blocked]

    active_tiers = timeline.policy.graph.active_tiers
    return [r for r in selected if r.required_tiers.issubset(active_tiers)]


def _unpack_step_text(entry: StepTextEntry | None) -> tuple[str, str]:
    if entry is None:
        return "", ""
    if isinstance(entry, tuple):
        return entry[0], entry[1]
    return "", entry


def _episode_loading_flags(active_rules: Sequence[AuditRule]) -> tuple[bool, bool]:
    needs_episodes = any(6 in r.required_tiers for r in active_rules)
    needs_edge_ep_refs = any(
        bool(getattr(r, "check_dangling_episode", False)) for r in active_rules
    )
    return needs_episodes, needs_edge_ep_refs


def _collect_threshold_issues(
    active_rules: Sequence[AuditRule],
    ctx: AuditContext,
    min_rank: int,
) -> list[AuditIssue]:
    """Runs every active rule and keeps issues at or above the requested severity."""
    issues: list[AuditIssue] = []
    for rule in active_rules:
        for issue in rule.check(ctx):
            if _SEVERITY_RANK[issue.severity] >= min_rank:
                issues.append(issue)
    return issues


def run_audit_step(
    timeline: Timeline,
    step: int,
    *,
    source_text: str = "",
    target_text: str = "",
    rules: Sequence[AuditRule] | None = None,
    include_rules: Sequence[str] | None = None,
    exclude_rules: Sequence[str] | None = None,
    min_severity: AuditSeverity = "info",
    lang: str | None = None,
) -> AuditReport:
    """Runs all applicable AuditRules against a single timeline step."""
    tl = timeline.timeline_id
    active_rules = _select_rules(
        timeline, rules, include_rules=include_rules, exclude_rules=exclude_rules
    )
    needs_episodes, needs_edge_ep_refs = _episode_loading_flags(active_rules)
    ctx = build_audit_context(
        timeline,
        step,
        source_text=source_text,
        target_text=target_text,
        lang=lang,
        load_episodes=needs_episodes,
        load_episodes_if_edge_refs=needs_edge_ep_refs,
    )
    min_rank = _SEVERITY_RANK[min_severity]

    issues = _collect_threshold_issues(active_rules, ctx, min_rank)

    return AuditReport(
        timeline_id=tl,
        steps_audited=[step],
        issues=issues,
        rules_executed=[r.name for r in active_rules],
    )


def run_audit_draft(
    timeline: Timeline,
    step: int,
    *,
    source_text: str = "",
    target_text: str = "",
    context: StepContext | None = None,
    rules: Sequence[AuditRule] | None = None,
    include_rules: Sequence[str] | None = None,
    exclude_rules: Sequence[str] | None = None,
    min_severity: AuditSeverity = "info",
    lang: str | None = None,
    include_all_timeline_entities: bool = False,
    speech_acts: Sequence[object] = (),
) -> AuditReport:
    """Audits a pre-commit draft translation against the pre-commit state (step - 1 / StepContext)."""
    tl = timeline.timeline_id
    cutoff_step = max(0, step - 1)
    active_rules = _select_rules(
        timeline, rules, include_rules=include_rules, exclude_rules=exclude_rules
    )
    needs_episodes, _needs_edge_ep_refs = _episode_loading_flags(active_rules)
    wants_all_episodes = bool(needs_episodes and timeline.policy.graph.has_tier(6))
    all_entities, all_aliases, all_edges, snapshot_episodes = _load_graph_state(
        timeline, cutoff_step, include_episodes=wants_all_episodes
    )

    if context is not None and not include_all_timeline_entities:
        ctx_entity_map: dict[str, EntityRecord] = {e.entity_id: e for e in context.entities}
        for rel in context.related_entities:
            ctx_entity_map.setdefault(rel.entity_id, rel)
        entities = tuple(ctx_entity_map.values())
        active_ids = set(ctx_entity_map.keys())
        aliases = tuple(a for a in all_aliases if a.entity_id in active_ids)
        edges = tuple(context.active_edges)
        resolved_mentions = tuple(context.resolved_mentions)
    else:
        entities = tuple(all_entities)
        aliases = tuple(all_aliases)
        edges = tuple(all_edges)
        resolved_mentions = tuple(context.resolved_mentions) if context is not None else ()

    ctx = AuditContext(
        timeline_id=tl,
        step=step,
        source_text=source_text,
        target_text=target_text,
        entities=entities,
        new_entities=(),
        aliases=aliases,
        edges=edges,
        mutated_edges=(),
        episodes=tuple(context.episodes) if context is not None else (),
        all_episode_ids=frozenset(
            ep.episode_id for ep in (context.episodes if context is not None else ()) if ep.episode_id
        ),
        all_episodes=snapshot_episodes if wants_all_episodes else (),
        background_edges=(
            tuple(context.background_edges) if context is not None else ()
        ),
        view=context.view if context is not None else None,
        resolved_mentions=resolved_mentions,
        config=timeline.policy,
        lang=lang,
        ignore_patterns=timeline.text_processor.ignore_patterns,
        text_normalizer=timeline.text_processor.normalizer,
        speech_acts=tuple(speech_acts or ()),
    )
    min_rank = _SEVERITY_RANK[min_severity]

    issues = _collect_threshold_issues(active_rules, ctx, min_rank)

    return AuditReport(
        timeline_id=tl,
        steps_audited=[step],
        issues=issues,
        rules_executed=[r.name for r in active_rules],
    )


def run_audit_timeline(
    timeline: Timeline,
    *,
    from_step: int = 0,
    to_step: int | None = None,
    texts: Mapping[int, StepTextEntry] | None = None,
    text_provider: StepTextProvider | None = None,
    rules: Sequence[AuditRule] | None = None,
    include_rules: Sequence[str] | None = None,
    exclude_rules: Sequence[str] | None = None,
    min_severity: AuditSeverity = "info",
    lang: str | None = None,
) -> AuditReport:
    """Audits every step in [from_step..to_step] on a timeline and aggregates issues."""
    if texts is not None and text_provider is not None:
        raise ValueError("Pass either 'texts' or 'text_provider', not both.")

    tl = timeline.timeline_id
    tl_info = timeline.info()

    end_step = tl_info.head_step if to_step is None else to_step
    if texts:
        max_text_step = max(texts.keys())
        if to_step is None and max_text_step > end_step:
            end_step = max_text_step

    steps = list(range(max(0, from_step), end_step + 1))
    active_rules = _select_rules(
        timeline, rules, include_rules=include_rules, exclude_rules=exclude_rules
    )
    needs_episodes, needs_edge_ep_refs = _episode_loading_flags(active_rules)
    min_rank = _SEVERITY_RANK[min_severity]

    all_issues: list[AuditIssue] = []
    seen_global_keys: set[tuple[str, str, str | None]] = set()

    for s in steps:
        if text_provider is not None:
            src, tgt = _unpack_step_text(text_provider(s))
        elif texts is not None and s in texts:
            src, tgt = _unpack_step_text(texts[s])
        else:
            src, tgt = "", ""

        ctx = build_audit_context(
            timeline,
            s,
            source_text=src,
            target_text=tgt,
            lang=lang,
            load_episodes=needs_episodes,
            load_episodes_if_edge_refs=needs_edge_ep_refs,
        )
        for rule in active_rules:
            for issue in rule.check(ctx):
                if _SEVERITY_RANK[issue.severity] < min_rank:
                    continue
                if issue.code == "register_vocabulary_drift":
                    dedup_key = (issue.code, issue.message, issue.subject_key)
                    if dedup_key in seen_global_keys:
                        continue
                    seen_global_keys.add(dedup_key)
                all_issues.append(issue)

    return AuditReport(
        timeline_id=tl,
        steps_audited=steps,
        issues=all_issues,
        rules_executed=[r.name for r in active_rules],
    )


def find_duplicate_candidates(
    timeline: Timeline,
    *,
    at_step: int | None = None,
    fuzzy_threshold: float = 88.0,
    same_kind_only: bool = True,
) -> list[DuplicateCandidate]:
    """Finds all near-duplicate entity pairs active at (timeline, at_step)."""
    tl_info = timeline.info()
    eff_step = tl_info.head_step if at_step is None else at_step
    if eff_step < 0:
        raise ValueError(f"at_step must be non-negative, got {eff_step}.")

    ctx = build_audit_context(timeline, eff_step)
    rule = NearDuplicateEntityRule(
        fuzzy_threshold=fuzzy_threshold,
        same_kind_only=same_kind_only,
        check_all_entities=True,
    )
    issues = rule.check(ctx)
    candidates = [
        cand for issue in issues if (cand := _duplicate_candidate_from_issue(issue)) is not None
    ]
    candidates.sort(key=lambda c: (-c.score, c.duplicate_id, c.canonical_id))
    return candidates


class AuditService:
    """Layer 3 QA & continuity audit service consuming a Timeline."""

    def __init__(
        self,
        timeline: Timeline,
        *,
        rules: Sequence[AuditRule] | None = None,
    ) -> None:
        self.timeline = timeline
        self.rules: list[AuditRule] | None = list(rules) if rules is not None else None

    def audit_step(
        self,
        step: int,
        source_text: str = "",
        target_text: str = "",
        *,
        rules: Sequence[AuditRule] | None = None,
        include_rules: Sequence[str] | None = None,
        exclude_rules: Sequence[str] | None = None,
        min_severity: AuditSeverity = "info",
        lang: str | None = None,
    ) -> AuditReport:
        return run_audit_step(
            self.timeline,
            step,
            source_text=source_text,
            target_text=target_text,
            rules=rules if rules is not None else self.rules,
            include_rules=include_rules,
            exclude_rules=exclude_rules,
            min_severity=min_severity,
            lang=lang,
        )

    def audit_draft(
        self,
        ctx: StepContext,
        target_text: str,
        *,
        source_text: str | None = None,
        rules: Sequence[AuditRule] | None = None,
        include_rules: Sequence[str] | None = None,
        exclude_rules: Sequence[str] | None = None,
        min_severity: AuditSeverity = "info",
        lang: str | None = None,
        include_all_timeline_entities: bool = False,
        label: str | None = None,
        speech_acts: Sequence[object] = (),
    ) -> AuditReport:
        """Pure pre-commit draft audit against a ``StepContext`` (never mutates a transaction).

        ``label`` is accepted for backward-compatible call sites but is only meaningful to
        the caller's own trace bookkeeping (``StepRunner`` records the returned report).
        """
        return run_audit_draft(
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
            speech_acts=speech_acts,
        )

    def audit_timeline(
        self,
        *,
        from_step: int = 0,
        to_step: int | None = None,
        texts: Mapping[int, StepTextEntry] | None = None,
        text_provider: StepTextProvider | None = None,
        rules: Sequence[AuditRule] | None = None,
        include_rules: Sequence[str] | None = None,
        exclude_rules: Sequence[str] | None = None,
        min_severity: AuditSeverity = "info",
        lang: str | None = None,
    ) -> AuditReport:
        return run_audit_timeline(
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
