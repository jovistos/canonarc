"""Pure Layer-0 verification data models (no filesystem I/O or multi-format export)."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

VerificationDimension = Literal[
    "terminology_fidelity",
    "script_and_structure",
    "register_compliance",
    "voice_similarity",
    "epistemic_safety",
    "ledger_consistency",
]

VerificationSeverity = Literal["info", "warning", "error"]

VERIFICATION_SEVERITY_RANK: MappingProxyType[VerificationSeverity, int] = (
    MappingProxyType(
        {
            "info": 0,
            "warning": 1,
            "error": 2,
        }
    )
)

VerificationExportFormat = Literal["text", "json", "jsonl", "csv", "markdown"]


class DuplicateCandidate(BaseModel):
    """Structured near-duplicate entity pair ready for inspection or merging."""

    model_config = ConfigDict(frozen=True)

    duplicate_id: str
    canonical_id: str
    score: float = Field(description="Similarity score in [0.0, 100.0]")
    reason: str = Field(description="Human-readable explanation of why the pair collided")
    duplicate_name: str = ""
    canonical_name: str = ""
    duplicate_kind: str = ""
    canonical_kind: str = ""
    candidate_field: str = ""
    matched_against: str = ""
    matched_value: str = ""
    step: int = 0
    timeline_id: str = "main"


def duplicate_candidate_from_issue(issue: VerificationIssue) -> DuplicateCandidate | None:
    ev = issue.evidence or {}
    duplicate_id = str(
        ev.get("new_entity_id")
        or (issue.entity_ids[0] if len(issue.entity_ids) >= 1 else "")
    ).strip()
    canonical_id = str(
        ev.get("existing_entity_id")
        or (issue.entity_ids[1] if len(issue.entity_ids) >= 2 else "")
    ).strip()
    if not duplicate_id or not canonical_id or duplicate_id == canonical_id:
        return None
    try:
        score = float(ev.get("similarity", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    candidate_field = str(ev.get("candidate_field") or "")
    matched_against = str(ev.get("matched_against") or "")
    matched_value = str(ev.get("matched_value") or "")
    if candidate_field and matched_against:
        reason = f"{candidate_field} matched {matched_against} ({score:.1f}%)"
    elif matched_against:
        reason = f"matched {matched_against} ({score:.1f}%)"
    else:
        reason = issue.message
    return DuplicateCandidate(
        duplicate_id=duplicate_id,
        canonical_id=canonical_id,
        score=round(score, 2),
        reason=reason,
        duplicate_name=str(ev.get("new_canonical_name") or ""),
        canonical_name=str(ev.get("existing_canonical_name") or ""),
        duplicate_kind=str(ev.get("new_kind") or ""),
        canonical_kind=str(ev.get("existing_kind") or ""),
        candidate_field=candidate_field,
        matched_against=matched_against,
        matched_value=matched_value,
        step=issue.step or 0,
        timeline_id=issue.timeline_id,
    )


class VerificationIssue(BaseModel):
    """Single deterministic or model-assisted verification finding."""

    model_config = ConfigDict(frozen=True)

    rule_id: str
    code: str | None = None
    dimension: VerificationDimension
    severity: VerificationSeverity
    message: str
    step: int | None = None
    entity_ids: tuple[str, ...] = ()
    episode_id: str | None = None
    target_key: str | None = None
    span: str | None = None
    repair_hint: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)
    timeline_id: str = "main"


class VerificationScorecard(BaseModel):
    """Unified dimension-weighted verification result for a step or timeline range."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    overall_score: float
    scores: dict[VerificationDimension, float]
    issues: tuple[VerificationIssue, ...] = ()
    repair_brief: str = ""
    timeline_id: str = "main"
    steps_audited: tuple[int, ...] = ()
    rules_executed: tuple[str, ...] = ()

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "warning")

    @property
    def info_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "info")

    def has_issues_at_or_above(self, min_severity: VerificationSeverity) -> bool:
        threshold = VERIFICATION_SEVERITY_RANK[min_severity]
        return any(
            VERIFICATION_SEVERITY_RANK[issue.severity] >= threshold
            for issue in self.issues
        )

    def by_severity(self, severity: VerificationSeverity) -> list[VerificationIssue]:
        return [issue for issue in self.issues if issue.severity == severity]

    def by_code(self, code: str) -> list[VerificationIssue]:
        return [
            issue
            for issue in self.issues
            if issue.code == code or issue.rule_id == code
        ]

    def by_dimension(
        self, dimension: VerificationDimension
    ) -> list[VerificationIssue]:
        return [issue for issue in self.issues if issue.dimension == dimension]

    def duplicate_candidates(self, *, min_score: float = 0.0) -> list[DuplicateCandidate]:
        """Returns deduplicated near-duplicate entity pairs found in the issues."""
        best_by_pair: dict[tuple[str, str], DuplicateCandidate] = {}
        for issue in self.issues:
            if (
                issue.code != "near_duplicate_entity"
                and issue.rule_id != "near_duplicate_entity"
            ):
                continue
            candidate = duplicate_candidate_from_issue(issue)
            if candidate is None or candidate.score < min_score:
                continue
            key = (candidate.duplicate_id, candidate.canonical_id)
            previous = best_by_pair.get(key)
            if previous is None or candidate.score > previous.score:
                best_by_pair[key] = candidate
        return sorted(
            best_by_pair.values(),
            key=lambda candidate: (
                -candidate.score,
                candidate.duplicate_id,
                candidate.canonical_id,
            ),
        )


__all__ = [
    "VERIFICATION_SEVERITY_RANK",
    "DuplicateCandidate",
    "VerificationDimension",
    "VerificationExportFormat",
    "VerificationIssue",
    "VerificationScorecard",
    "VerificationSeverity",
    "duplicate_candidate_from_issue",
]
