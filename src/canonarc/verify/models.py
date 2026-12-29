"""Verification context, rule protocol, and compatibility adapters (Layer 3)."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from ..engine.snapshot import TimelineSnapshot
from ..epistemics import POVSpec
from ..models import (
    AliasRecord,
    CommitmentRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeInput,
    EpisodeRecord,
    EpistemicDiffReport,
    ObservedBehavior,
    OmniscientView,
    POVView,
    ResolvedMention,
    StepContext,
    VerificationDimension,
    VerificationIssue,
    VerificationSeverity,
)
from ..models.verification import (
    VERIFICATION_SEVERITY_RANK,
    DuplicateCandidate,
    duplicate_candidate_from_issue,
)
from ..policy import WorldPolicy
from ..text_masking import TextNormalizer, apply_text_masking
from .formatting import infer_verification_export_format

if TYPE_CHECKING:
    from ..engine.timeline import Timeline

StepTextEntry = str | tuple[str, str]
StepTextProvider = Callable[[int], StepTextEntry | None]

Severity = VerificationSeverity
ExportFormat = Literal["text", "json", "jsonl", "csv", "markdown"]


RULE_DIMENSIONS: dict[str, VerificationDimension] = {
    "exonym_leak": "terminology_fidelity",
    "target_term_compliance": "terminology_fidelity",
    "target_term_mismatch": "terminology_fidelity",
    "target_term_missing": "terminology_fidelity",
    "script_consistency": "script_and_structure",
    "script_drift": "script_and_structure",
    "mixed_script_token": "script_and_structure",
    "placeholder_preservation": "script_and_structure",
    "placeholder_missing": "script_and_structure",
    "placeholder_mutated": "script_and_structure",
    "placeholder_duplicated": "script_and_structure",
    "placeholder_unexpected": "script_and_structure",
    "placeholder_order_mismatch": "script_and_structure",
    "untranslated_source": "script_and_structure",
    "untranslated_source_echo": "script_and_structure",
    "untranslated_paragraph_echo": "script_and_structure",
    "omission_guard": "script_and_structure",
    "empty_translation": "script_and_structure",
    "translation_truncated": "script_and_structure",
    "translation_bloated": "script_and_structure",
    "paragraph_collapse": "script_and_structure",
    "sentence_collapse": "script_and_structure",
    "near_duplicate_entity": "ledger_consistency",
    "unexplained_register_flip": "register_compliance",
    "dangling_causal_episode": "ledger_consistency",
    "register_vocabulary_drift": "register_compliance",
    "voice_target_alignment": "voice_similarity",
    "deterministic_pov_leak": "epistemic_safety",
    "disguise_real_name_leak": "epistemic_safety",
    "disguise_alias_leak": "epistemic_safety",
    "masked_gender_leak": "epistemic_safety",
    "private_state_leak": "epistemic_safety",
    "hidden_episode_leak": "epistemic_safety",
    "observer_inference_probe": "epistemic_safety",
    "ledger_fact_consistency": "ledger_consistency",
    "commitment_continuity": "ledger_consistency",
}


def make_issue(
    *,
    code: str,
    rule_name: str,
    severity: VerificationSeverity,
    step: int | None,
    timeline_id: str,
    message: str,
    subject_key: str | None = None,
    entity_ids: Sequence[str] = (),
    evidence: Mapping[str, Any] | None = None,
    suggestion: str | None = None,
    dimension: VerificationDimension | None = None,
    episode_id: str | None = None,
    target_key: str | None = None,
    span: str | None = None,
    repair_hint: str | None = None,
) -> VerificationIssue:
    """Builds a :class:`VerificationIssue` from legacy-style rule keyword args."""
    ev = dict(evidence or {})
    resolved_span = span
    if resolved_span is None:
        raw_snippet = ev.get("snippet")
        if isinstance(raw_snippet, str):
            resolved_span = raw_snippet
    return VerificationIssue(
        rule_id=rule_name,
        code=code,
        dimension=(
            dimension
            or RULE_DIMENSIONS.get(rule_name)
            or RULE_DIMENSIONS.get(code)
            or "ledger_consistency"
        ),
        severity=severity,
        message=message,
        step=step,
        entity_ids=tuple(entity_ids),
        episode_id=episode_id,
        target_key=target_key if target_key is not None else subject_key,
        span=resolved_span,
        repair_hint=repair_hint if repair_hint is not None else (suggestion or ""),
        evidence=ev,
        timeline_id=timeline_id,
    )


@dataclass(frozen=True)
class VerifyContext:
    """Read-only point-in-time context passed to every verification rule."""

    timeline_id: str
    step: int
    snapshot: TimelineSnapshot | None = None
    step_context: StepContext | None = None
    source_text: str = ""
    target_text: str = ""
    lang: str | None = None
    author_pov: POVSpec | None = None
    observer_povs: tuple[POVSpec, ...] = ()
    belief_gaps: Mapping[str, EpistemicDiffReport] = field(default_factory=dict)
    staged_commitments: tuple[CommitmentRecord, ...] = ()
    staged_facts: tuple[EpisodeInput, ...] = ()
    timeline: Timeline | None = None

    # Compatibility / convenience fields populated by the service builders.
    entities: tuple[EntityRecord, ...] = ()
    new_entities: tuple[EntityRecord, ...] = ()
    aliases: tuple[AliasRecord, ...] = ()
    edges: tuple[DirectedEdgeRecord, ...] = ()
    mutated_edges: tuple[DirectedEdgeRecord, ...] = ()
    episodes: tuple[EpisodeRecord, ...] = ()
    all_episode_ids: frozenset[str] = frozenset()
    resolved_mentions: tuple[ResolvedMention, ...] = ()
    config: WorldPolicy = field(default_factory=WorldPolicy)
    ignore_patterns: tuple[re.Pattern[str], ...] = ()
    text_normalizer: TextNormalizer | None = None
    view: POVView | OmniscientView | None = None
    all_episodes: tuple[EpisodeRecord, ...] = ()
    background_edges: tuple[DirectedEdgeRecord, ...] = ()
    committed_commitments: tuple[CommitmentRecord, ...] = ()
    committed_behaviors: tuple[ObservedBehavior, ...] = ()

    @property
    def masked_source_text(self) -> str:
        return apply_text_masking(
            self.source_text, self.ignore_patterns, normalizer=self.text_normalizer
        )

    @property
    def masked_target_text(self) -> str:
        return apply_text_masking(
            self.target_text, self.ignore_patterns, normalizer=self.text_normalizer
        )

    @property
    def target_snippet_text(self) -> str:
        return (
            self.masked_target_text
            if self.text_normalizer is not None
            else self.target_text
        )

    @property
    def policy(self) -> WorldPolicy:
        return self.config


class VerificationRule(Protocol):
    """Protocol for pluggable verification rules."""

    name: str
    dimension: VerificationDimension
    required_tiers: frozenset[int]

    def check(self, ctx: VerifyContext) -> Sequence[VerificationIssue]: ...


class CallableVerificationRule:
    """Adapter turning a plain function into a VerificationRule."""

    def __init__(
        self,
        name: str,
        fn: Callable[[VerifyContext], Sequence[VerificationIssue]],
        *,
        dimension: VerificationDimension = "ledger_consistency",
        required_tiers: frozenset[int] = frozenset({1}),
    ) -> None:
        self.name = name
        self.dimension = dimension
        self._fn = fn
        self.required_tiers = frozenset(required_tiers)

    def check(self, ctx: VerifyContext) -> Sequence[VerificationIssue]:
        return list(self._fn(ctx))




__all__ = [
    "RULE_DIMENSIONS",
    "VERIFICATION_SEVERITY_RANK",
    "CallableVerificationRule",
    "DuplicateCandidate",
    "ExportFormat",
    "Severity",
    "StepTextEntry",
    "StepTextProvider",
    "VerificationRule",
    "VerifyContext",
    "duplicate_candidate_from_issue",
    "infer_verification_export_format",
    "make_issue",
]
