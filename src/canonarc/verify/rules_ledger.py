"""Schema-driven fact and commitment continuity verification (Layer 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..engine.config import RetrievalQuery
from ..keys import edge_subject_key
from ..models import (
    CommitmentRecord,
    ContradictionRecord,
    DirectedEdgeRecord,
    EpisodeInput,
    EpisodeRecord,
    ObservedBehavior,
    VerificationDimension,
    VerificationIssue,
)
from ..tom import ContradictionDetector
from .models import VerificationSeverity, VerifyContext, make_issue

_SUBJECT_ROLES: frozenset[str] = frozenset(
    {
        "subject",
        "actor",
        "agent",
        "speaker",
        "source",
        "holder",
        "owner",
        "character",
        "entity",
    }
)
_TARGET_ROLES: frozenset[str] = frozenset(
    {
        "target",
        "object",
        "patient",
        "victim",
        "recipient",
        "location",
        "place",
        "destination",
    }
)
_DESCRIPTIVE_KEYS: frozenset[str] = frozenset(
    {
        "summary",
        "note",
        "notes",
        "source",
        "reason",
        "evidence",
        "chapter_id",
        "scene_id",
        "story_time",
        "confidence",
        "role",
        "roles",
        "snippet",
    }
)


def _role_ids(episode: EpisodeInput, roles: frozenset[str]) -> set[str]:
    return {
        str(entity_id)
        for entity_id, role in episode.participants.items()
        if str(role).strip().lower() in roles and str(entity_id).strip()
    }


def _subject_ids(episode: EpisodeInput) -> set[str]:
    subjects = _role_ids(episode, _SUBJECT_ROLES)
    if subjects:
        return subjects
    if len(episode.participants) == 1:
        return {str(next(iter(episode.participants)))}
    return {str(entity_id) for entity_id in episode.participants}


def _target_ids(episode: EpisodeInput) -> set[str]:
    targets = _role_ids(episode, _TARGET_ROLES)
    subjects = _subject_ids(episode)
    if targets:
        return targets
    return {
        str(entity_id)
        for entity_id in episode.participants
        if str(entity_id) not in subjects
    }


def _values_conflict(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return False
    return left != right


def _normalize_polarity(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        if value > 0:
            return "affirm"
        if value < 0:
            return "deny"
        return None
    text = str(value).strip().lower()
    if text in {"affirm", "support", "supports", "promise", "include", "yes", "1", "true"}:
        return "affirm"
    if text in {"deny", "oppose", "exclude", "no", "0", "false", "reject"}:
        return "deny"
    return None


def _state_polarity(state: Mapping[str, Any] | None) -> str | None:
    if not isinstance(state, Mapping):
        return None
    for key in ("polarity", "behavior_polarity", "stated_stance", "stance", "support", "trust"):
        if key not in state:
            continue
        raw = state[key]
        if isinstance(raw, str) and raw.strip().lower() in {
            "affirm",
            "deny",
            "include",
            "exclude",
            "promise",
        }:
            return str(raw).strip().lower()
        normalized = _normalize_polarity(raw)
        if normalized is not None:
            return normalized
    return None


def _episode_actor_and_targets(
    episode: EpisodeRecord,
) -> tuple[str | None, tuple[str, ...]]:
    metadata = episode.metadata or {}
    actor = metadata.get("actor_id") or metadata.get("speaker_id")
    actor_id = str(actor).strip() if actor is not None else None
    if not actor_id:
        actor_ids = _role_ids(episode, _SUBJECT_ROLES)
        actor_id = min(actor_ids) if actor_ids else None
    if not actor_id:
        return None, ()

    raw_targets = metadata.get("target_ids")
    targets: list[str] = []
    if isinstance(raw_targets, (list, tuple, set, frozenset)):
        targets = [str(item).strip() for item in raw_targets if str(item).strip()]
    elif isinstance(raw_targets, str) and raw_targets.strip():
        targets = [raw_targets.strip()]
    if not targets:
        targets = sorted(_target_ids(episode))
    return actor_id, tuple(target for target in targets if target != actor_id)


class LedgerFactConsistencyRule:
    """Checks staged fact episodes against committed facts and active author state.

    Which episode predicates count as facts is declared by
    :attr:`WorldPolicy.verification.fact_predicates`.  No game-specific metadata
    keys are interpreted: overlapping metadata fields are compared to committed
    facts and to matching active entity/edge attributes.
    """

    name: str = "ledger_fact_consistency"
    required_tiers: frozenset[int] = frozenset({1, 2, 6})
    dimension: VerificationDimension = "ledger_consistency"

    def __init__(
        self,
        *,
        severity: VerificationSeverity = "error",
        required_tiers: frozenset[int] = frozenset({1, 2, 6}),
    ) -> None:
        self.severity = severity
        self.required_tiers = frozenset(required_tiers)

    @staticmethod
    def _fact_predicates(ctx: VerifyContext) -> frozenset[str]:
        return frozenset(
            predicate.strip().lower()
            for predicate in ctx.config.verification.fact_predicates
            if predicate.strip()
        )

    def _active_attributes(
        self, ctx: VerifyContext
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        visible_entities = list(ctx.entities)
        visible_edges = [*ctx.edges, *ctx.background_edges]
        if ctx.timeline is not None and ctx.author_pov is not None:
            try:
                author_ctx = ctx.timeline.retrieve_context(
                    ctx.step,
                    RetrievalQuery(
                        text=ctx.target_text,
                        pov=ctx.author_pov,
                        top_k_episodes=0,
                        fallback_on_empty_mentions="all",
                        skip_semantic_scoring=True,
                        inclusive=ctx.step_context is None,
                    ),
                )
                visible_entities = [
                    *author_ctx.entities,
                    *author_ctx.related_entities,
                ]
                visible_edges = [
                    *author_ctx.active_edges,
                    *author_ctx.background_edges,
                ]
            except (KeyError, ValueError):
                pass
        entities: dict[str, dict[str, Any]] = {}
        for entity in visible_entities:
            attrs: dict[str, Any] = {}
            attrs.update(entity.base_attributes)
            attrs.update(entity.state)
            entities[entity.entity_id] = attrs
        edges: dict[str, dict[str, Any]] = {}
        for edge in visible_edges:
            edges[
                edge_subject_key(edge.source_id, edge.target_id, edge.relation_type)
            ] = dict(edge.state)
        return entities, edges

    @staticmethod
    def _issue(
        ctx: VerifyContext,
        *,
        staged: EpisodeInput,
        message: str,
        target_key: str,
        evidence: Mapping[str, Any],
        severity: VerificationSeverity,
    ) -> VerificationIssue:
        return make_issue(
            code="ledger_fact_consistency",
            rule_name="ledger_fact_consistency",
            severity=severity,
            step=ctx.step,
            timeline_id=ctx.timeline_id,
            message=message,
            subject_key=target_key,
            entity_ids=tuple(
                sorted(
                    {
                        *(str(item) for item in staged.participants),
                        *_subject_ids(staged),
                        *_target_ids(staged),
                    }
                )
            ),
            evidence={
                "staged_episode_id": staged.episode_id or None,
                "predicate": staged.predicate,
                **dict(evidence),
            },
            episode_id=staged.episode_id or None,
            suggestion=(
                "Reconcile the staged fact with committed ledger episodes and the "
                "active author-visible entity/edge state, or attach an explicit "
                "causal update episode."
            ),
        )

    def _committed_issues(
        self,
        ctx: VerifyContext,
        staged: EpisodeInput,
        committed: Sequence[EpisodeRecord],
    ) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []
        subjects = _subject_ids(staged)
        staged_meta = {
            key: value
            for key, value in (staged.metadata or {}).items()
            if key not in _DESCRIPTIVE_KEYS
        }
        for prior in committed:
            if prior.predicate.strip().lower() != staged.predicate.strip().lower():
                continue
            if not subjects.intersection(_subject_ids(prior)):
                continue
            prior_meta = {
                key: value
                for key, value in (prior.metadata or {}).items()
                if key not in _DESCRIPTIVE_KEYS
            }
            for key in sorted(set(staged_meta) & set(prior_meta)):
                if not _values_conflict(staged_meta[key], prior_meta[key]):
                    continue
                issues.append(
                    self._issue(
                        ctx,
                        staged=staged,
                        message=(
                            f"Staged fact '{staged.episode_id or staged.predicate}' "
                            f"sets {key}={staged_meta[key]!r}, contradicting committed "
                            f"fact '{prior.episode_id}' ({key}={prior_meta[key]!r})."
                        ),
                        target_key=f"fact:{staged.predicate}:{','.join(sorted(subjects))}",
                        severity=self.severity,
                        evidence={
                            "source": "committed_fact",
                            "committed_episode_id": prior.episode_id,
                            "key": key,
                            "staged_value": staged_meta[key],
                            "committed_value": prior_meta[key],
                        },
                    )
                )
        return issues

    def _active_state_issues(
        self,
        ctx: VerifyContext,
        staged: EpisodeInput,
    ) -> list[VerificationIssue]:
        entities, edges = self._active_attributes(ctx)
        staged_meta = {
            key: value
            for key, value in (staged.metadata or {}).items()
            if key not in _DESCRIPTIVE_KEYS
        }
        issues: list[VerificationIssue] = []
        for participant in sorted(
            {str(item) for item in staged.participants}
        ):
            attrs = entities.get(participant)
            if attrs is None:
                continue
            for key in sorted(set(staged_meta) & set(attrs)):
                if not _values_conflict(staged_meta[key], attrs[key]):
                    continue
                issues.append(
                    self._issue(
                        ctx,
                        staged=staged,
                        message=(
                            f"Staged fact sets {participant}.{key}="
                            f"{staged_meta[key]!r}, contradicting active author-visible "
                            f"state ({key}={attrs[key]!r})."
                        ),
                        target_key=f"fact:{staged.predicate}:{participant}:{key}",
                        severity=self.severity,
                        evidence={
                            "source": "active_entity",
                            "entity_id": participant,
                            "key": key,
                            "staged_value": staged_meta[key],
                            "active_value": attrs[key],
                        },
                    )
                )

        subject_ids = sorted(_subject_ids(staged))
        target_ids = sorted(_target_ids(staged))
        if subject_ids and target_ids:
            for subject in subject_ids:
                for target in target_ids:
                    edge_key = edge_subject_key(subject, target, staged.predicate)
                    edge_state = edges.get(edge_key)
                    if edge_state is None:
                        continue
                    for key in sorted(set(staged_meta) & set(edge_state)):
                        if not _values_conflict(staged_meta[key], edge_state[key]):
                            continue
                        issues.append(
                            self._issue(
                                ctx,
                                staged=staged,
                                message=(
                                    f"Staged fact sets edge {subject} -[{staged.predicate}]-> "
                                    f"{target}.{key}={staged_meta[key]!r}, contradicting active "
                                    f"edge state ({key}={edge_state[key]!r})."
                                ),
                                target_key=(
                                    f"fact:{staged.predicate}:{subject}->{target}:{key}"
                                ),
                                severity=self.severity,
                                evidence={
                                    "source": "active_edge",
                                    "source_id": subject,
                                    "target_id": target,
                                    "relation_type": staged.predicate,
                                    "key": key,
                                    "staged_value": staged_meta[key],
                                    "active_value": edge_state[key],
                                },
                            )
                        )
        return issues

    def check(self, ctx: VerifyContext) -> Sequence[VerificationIssue]:
        predicates = self._fact_predicates(ctx)
        if not predicates or not ctx.staged_facts:
            return []
        committed = [
            episode
            for episode in (ctx.all_episodes or ctx.episodes)
            if episode.predicate.strip().lower() in predicates
        ]
        issues: list[VerificationIssue] = []
        seen: set[tuple[str, str, str]] = set()
        for staged in ctx.staged_facts:
            if staged.predicate.strip().lower() not in predicates:
                continue
            candidates = [
                *self._committed_issues(ctx, staged, committed),
                *self._active_state_issues(ctx, staged),
            ]
            for issue in candidates:
                key = (
                    issue.rule_id,
                    issue.target_key or "",
                    str(issue.evidence.get("key") or ""),
                )
                if key in seen:
                    continue
                seen.add(key)
                issues.append(issue)
        return issues


def _committed_commitments(episodes: Sequence[EpisodeRecord]) -> list[CommitmentRecord]:
    commitments: list[CommitmentRecord] = []
    for episode in episodes:
        metadata = episode.metadata or {}
        raw = metadata.get("commitments") or metadata.get("commitment")
        entries: Sequence[Any]
        if isinstance(raw, Mapping):
            entries = [raw]
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            entries = list(raw)
        else:
            continue
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            payload = dict(entry)
            payload.setdefault("step", episode.step)
            payload.setdefault("episode_id", episode.episode_id)
            try:
                commitments.append(CommitmentRecord(**payload))
            except (TypeError, ValueError):
                continue
    return commitments


def _episode_behaviors(episodes: Sequence[EpisodeRecord]) -> list[ObservedBehavior]:
    behaviors: list[ObservedBehavior] = []
    for episode in episodes:
        polarity = _state_polarity(episode.metadata or {})
        if polarity is None:
            continue
        actor_id, target_ids = _episode_actor_and_targets(episode)
        if not actor_id or not target_ids:
            continue
        behaviors.append(
            ObservedBehavior(
                actor_id=actor_id,
                predicate=episode.predicate,
                polarity=polarity,  # type: ignore[arg-type]
                target_ids=target_ids,
                step=episode.step,
                episode_id=episode.episode_id or None,
            )
        )
    return behaviors


def _edge_behaviors(edges: Sequence[DirectedEdgeRecord]) -> list[ObservedBehavior]:
    behaviors: list[ObservedBehavior] = []
    for edge in edges:
        polarity = _state_polarity(edge.state)
        if polarity is None:
            continue
        behaviors.append(
            ObservedBehavior(
                actor_id=edge.source_id,
                predicate=edge.relation_type,
                polarity=polarity,  # type: ignore[arg-type]
                target_ids=(edge.target_id,),
                step=edge.valid_from_step,
                episode_id=edge.caused_by_episode_id,
            )
        )
    return behaviors


class CommitmentContinuityRule:
    """Surfaces unexplained commitment breaches and facade reversals in history."""

    name: str = "commitment_continuity"
    required_tiers: frozenset[int] = frozenset({1, 2, 6})
    dimension: VerificationDimension = "ledger_consistency"

    def __init__(
        self,
        *,
        severity: VerificationSeverity = "error",
        require_same_predicate: bool = False,
        max_step_window: int | None = None,
        flip_threshold: float = 0.60,
        required_tiers: frozenset[int] = frozenset({1, 2, 6}),
    ) -> None:
        self.severity = severity
        self.require_same_predicate = require_same_predicate
        self.max_step_window = max_step_window
        self.flip_threshold = float(flip_threshold)
        self.required_tiers = frozenset(required_tiers)

    def check(self, ctx: VerifyContext) -> Sequence[VerificationIssue]:
        episodes = tuple(ctx.all_episodes or ctx.episodes)
        commitments = [
            *ctx.committed_commitments,
            *_committed_commitments(episodes),
            *ctx.staged_commitments,
        ]
        behaviors = [
            *ctx.committed_behaviors,
            *_episode_behaviors(episodes),
            *_edge_behaviors(ctx.edges),
        ]
        detector = ContradictionDetector(
            timeline=ctx.timeline,
            max_step_window=self.max_step_window,
            flip_threshold=self.flip_threshold,
            require_same_predicate=self.require_same_predicate,
        )
        records: Sequence[ContradictionRecord] = detector.detect(
            commitments,
            behaviors,
            list(ctx.edges),
            timeline=ctx.timeline,
            include_facade=True,
        )
        issues: list[VerificationIssue] = []
        for record in records:
            target_label = ",".join(sorted(record.target_ids)) or record.actor_id
            code = (
                "commitment_breach"
                if record.kind == "commitment_breach"
                else "facade_reversal"
            )
            issues.append(
                make_issue(
                    code="commitment_continuity",
                    rule_name="commitment_continuity",
                    severity=self.severity,
                    step=ctx.step,
                    timeline_id=ctx.timeline_id,
                    message=(
                        f"Unexplained {record.kind.replace('_', ' ')} by "
                        f"{record.actor_id} toward {target_label}: {record.summary}"
                    ),
                    subject_key=f"commitment:{record.actor_id}:{target_label}",
                    entity_ids=(record.actor_id, *record.target_ids),
                    evidence={
                        "contradiction_kind": code,
                        "actor_id": record.actor_id,
                        "target_ids": list(record.target_ids),
                        "prior_step": record.prior_step,
                        "step": record.step,
                        "intervening_episode_ids": list(
                            record.intervening_episode_ids
                        ),
                        "summary": record.summary,
                    },
                    episode_id=(
                        record.behavior.episode_id
                        if record.behavior is not None
                        else None
                    ),
                    suggestion=(
                        "Attach an intervening POV-visible episode that explains the "
                        "reversal, or revise the commitment/behavior so the ledger "
                        "stays consistent."
                    ),
                )
            )
        return issues


__all__ = [
    "CommitmentContinuityRule",
    "LedgerFactConsistencyRule",
]
