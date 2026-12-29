"""Typed Series Bible drift-proposal aggregation from verification scorecards (Layer 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..keys import parse_edge_subject_key
from ..models import VerificationScorecard
from .models import (
    BibleDriftProposal,
    BibleGlossarySuggestion,
    BibleRegisterEdgeSuggestion,
)

_TERMINOLOGY_DRIFT_CODES: frozenset[str] = frozenset(
    {"exonym_leak", "target_term_mismatch", "target_term_missing"}
)


@dataclass
class _TermDriftAccumulator:
    canonical_name: str = ""
    kind: str = "character"
    base_attributes: dict[str, Any] = field(default_factory=dict)
    issue_codes: set[str] = field(default_factory=set)
    occurrence_count: int = 0
    steps: set[int] = field(default_factory=set)


@dataclass
class _EdgeDriftAccumulator:
    state: dict[str, Any] = field(default_factory=dict)
    issue_codes: set[str] = field(default_factory=set)
    occurrence_count: int = 0
    steps: set[int] = field(default_factory=set)


def _parse_edge_subject_key(subject_key: str) -> tuple[str, str, str] | None:
    parsed = parse_edge_subject_key(subject_key)
    if parsed is None:
        return None
    src = parsed.source_id.strip()
    tgt = parsed.target_id.strip()
    if not src or not tgt:
        return None
    return src, tgt, parsed.relation_type.strip() or "stance"


def propose_drift_rules(
    scorecards: Sequence[VerificationScorecard],
    *,
    min_occurrences: int = 2,
) -> BibleDriftProposal:
    """Aggregates repeated verification drift into Bible-syncable suggestions."""
    if min_occurrences < 1:
        raise ValueError(
            f"min_occurrences must be >= 1, got {min_occurrences}."
        )

    term_acc: dict[tuple[str, str], _TermDriftAccumulator] = {}
    edge_acc: dict[tuple[str, str, str], _EdgeDriftAccumulator] = {}
    max_step = 0
    for scorecard in scorecards:
        for audited_step in scorecard.steps_audited:
            max_step = max(max_step, int(audited_step))
        seen_terms: set[tuple[str, str]] = set()
        seen_edges: set[tuple[str, str, str]] = set()
        for issue in scorecard.issues:
            if issue.step is not None:
                max_step = max(max_step, int(issue.step))

            if (
                issue.dimension == "terminology_fidelity"
                and (issue.code or issue.rule_id) in _TERMINOLOGY_DRIFT_CODES
            ):
                evidence = issue.evidence
                entity_id = str(
                    issue.target_key
                    or (issue.entity_ids[0] if issue.entity_ids else "")
                ).strip()
                target_name = str(
                    evidence.get("expected_target_name")
                    or evidence.get("target_name")
                    or ""
                ).strip()
                if not entity_id or not target_name:
                    continue
                term_key = (entity_id, target_name)
                if term_key in seen_terms:
                    continue
                seen_terms.add(term_key)
                t_acc = term_acc.setdefault(term_key, _TermDriftAccumulator())
                canonical = str(evidence.get("canonical_name") or "").strip()
                if canonical:
                    t_acc.canonical_name = canonical
                kind = str(evidence.get("entity_kind") or "").strip()
                if kind:
                    t_acc.kind = kind
                base_attributes = evidence.get("current_base_attributes")
                if isinstance(base_attributes, Mapping):
                    t_acc.base_attributes.update(dict(base_attributes))
                t_acc.issue_codes.add(str(issue.code or issue.rule_id))
                t_acc.occurrence_count += 1
                if issue.step is not None:
                    t_acc.steps.add(int(issue.step))
                continue

            if issue.dimension != "register_compliance":
                continue
            evidence = issue.evidence
            source_id = str(evidence.get("source_id") or "").strip()
            target_id = str(evidence.get("target_id") or "").strip()
            relation_type = str(evidence.get("relation_type") or "").strip()
            if not (source_id and target_id):
                parsed = _parse_edge_subject_key(issue.target_key or "")
                if parsed is not None:
                    source_id, target_id, relation_type = parsed
            if not (source_id and target_id):
                continue
            relation_type = relation_type or "stance"

            updates: dict[str, Any] = {}
            evidence_key = evidence.get("key")
            if isinstance(evidence_key, str) and evidence_key and "new_value" in evidence:
                updates[evidence_key] = evidence["new_value"]
            proposed_state = evidence.get("state")
            has_proposed_state = isinstance(proposed_state, Mapping)
            if not updates and not has_proposed_state:
                continue

            edge_key = (source_id, target_id, relation_type)
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            e_acc = edge_acc.setdefault(edge_key, _EdgeDriftAccumulator())
            current_state = evidence.get("current_edge_state")
            if isinstance(current_state, Mapping):
                e_acc.state.update(dict(current_state))
            if has_proposed_state and isinstance(proposed_state, Mapping):
                e_acc.state.update(dict(proposed_state))
            e_acc.state.update(updates)
            e_acc.issue_codes.add(str(issue.code or issue.rule_id))
            e_acc.occurrence_count += 1
            if issue.step is not None:
                e_acc.steps.add(int(issue.step))

    glossary = [
        BibleGlossarySuggestion(
            entity_id=entity_id,
            canonical_name=acc.canonical_name,
            kind=acc.kind,
            target_name=target_name,
            base_attributes=dict(acc.base_attributes),
            issue_codes=tuple(sorted(acc.issue_codes)),
            occurrence_count=acc.occurrence_count,
            steps=tuple(sorted(acc.steps)),
            rationale=(
                f"Repeated terminology drift in {acc.occurrence_count} scorecard(s); "
                "lock the target name in the Series Bible."
            ),
        )
        for (entity_id, target_name), acc in sorted(term_acc.items())
        if acc.occurrence_count >= min_occurrences
    ]
    register_edges = [
        BibleRegisterEdgeSuggestion(
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            state=dict(acc.state),
            issue_codes=tuple(sorted(acc.issue_codes)),
            occurrence_count=acc.occurrence_count,
            steps=tuple(sorted(acc.steps)),
            rationale=(
                f"Repeated register drift on this dyad in {acc.occurrence_count} "
                "scorecard(s); lock the edge state in the Series Bible."
            ),
        )
        for (source_id, target_id, relation_type), acc in sorted(edge_acc.items())
        if acc.occurrence_count >= min_occurrences
    ]
    timeline_id = (
        scorecards[0].timeline_id
        if scorecards and scorecards[0].timeline_id
        else "main"
    )
    return BibleDriftProposal(
        timeline_id=timeline_id,
        at_step=max_step,
        min_occurrences=min_occurrences,
        scorecard_count=len(scorecards),
        glossary=glossary,
        register_edges=register_edges,
    )


__all__ = ["propose_drift_rules"]
