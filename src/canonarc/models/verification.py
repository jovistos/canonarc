"""Layer-0 verification models and deterministic report rendering.

A :class:`VerificationScorecard` is the unified result of verification across
localization, structure, register/voice, epistemic-safety, and ledger
continuity checks.  The model itself is pure data: scoring and rule execution
live in :mod:`canonarc.verify`.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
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

VERIFICATION_SEVERITY_RANK: dict[VerificationSeverity, int] = {
    "info": 0,
    "warning": 1,
    "error": 2,
}

VerificationExportFormat = Literal["text", "json", "jsonl", "csv", "markdown"]


class DuplicateCandidate(BaseModel):
    """Structured near-duplicate entity pair ready for inspection or merging."""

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

    # Compatibility views for callers that still use the former QA vocabulary.
    @property
    def rule_name(self) -> str:
        return self.rule_id

    @property
    def subject_key(self) -> str | None:
        return self.target_key

    @property
    def suggestion(self) -> str:
        return self.repair_hint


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

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        steps_desc = (
            f"step {self.steps_audited[0]}"
            if len(self.steps_audited) == 1
            else f"{len(self.steps_audited)} step(s)"
            if self.steps_audited
            else "draft"
        )
        header = (
            f"Verification [{status}] timeline={self.timeline_id} ({steps_desc}): "
            f"overall={self.overall_score:.3f}, "
            f"{self.error_count} error(s), {self.warning_count} warning(s), "
            f"{self.info_count} info"
        )
        lines = [header]
        if self.scores:
            lines.append("  Dimension scores:")
            lines.append(f"    {'Dimension':<28} {'Score':>7}")
            lines.append(f"    {'-' * 28} {'-' * 7}")
            for dimension in sorted(self.scores):
                lines.append(
                    f"    {dimension:<28} {self.scores[dimension]:>7.3f}"
                )
        for issue in self.issues:
            subject = f" [{issue.target_key}]" if issue.target_key else ""
            step_label = f" step {issue.step}" if issue.step is not None else ""
            lines.append(
                f"  - [{issue.severity.upper()}] step{step_label} "
                f"({issue.rule_id}/{issue.dimension}){subject}: {issue.message}"
            )
            if issue.repair_hint:
                lines.append(f"      repair: {issue.repair_hint}")
        return "\n".join(lines)

    def format_repair_instructions(
        self,
        *,
        min_severity: VerificationSeverity = "error",
        max_issues: int | None = None,
        header: str | None = (
            "Fix the following verification issues while preserving everything else:"
        ),
        include_snippets: bool = True,
    ) -> str:
        """Formats failed issues at or above ``min_severity`` as repair bullets."""
        threshold = VERIFICATION_SEVERITY_RANK[min_severity]
        filtered = [
            issue
            for issue in self.issues
            if VERIFICATION_SEVERITY_RANK[issue.severity] >= threshold
        ]
        if not filtered:
            return ""

        filtered.sort(
            key=lambda issue: VERIFICATION_SEVERITY_RANK[issue.severity], reverse=True
        )
        if max_issues is not None and max_issues >= 0:
            filtered = filtered[:max_issues]
        if not filtered:
            return ""

        lines: list[str] = []
        if header:
            lines.append(header)
        for issue in filtered:
            subject = f"[{issue.target_key}] " if issue.target_key else ""
            body = (
                issue.repair_hint.strip()
                if issue.repair_hint and issue.repair_hint.strip()
                else issue.message.strip()
            )
            span = issue.span.strip() if issue.span and include_snippets else ""
            if span:
                lines.append(f"- {subject}{body} (at: {span!r})")
            else:
                lines.append(f"- {subject}{body}")
        return "\n".join(lines)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.model_dump(), indent=indent, ensure_ascii=False)

    def to_jsonl(self) -> str:
        if not self.issues:
            return ""
        return (
            "\n".join(
                json.dumps(issue.model_dump(), ensure_ascii=False)
                for issue in self.issues
            )
            + "\n"
        )

    def to_csv(self) -> str:
        fieldnames = [
            "timeline_id",
            "step",
            "severity",
            "dimension",
            "code",
            "rule_id",
            "target_key",
            "entity_ids",
            "episode_id",
            "span",
            "message",
            "repair_hint",
        ]
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for issue in self.issues:
            writer.writerow(
                {
                    "timeline_id": issue.timeline_id or self.timeline_id,
                    "step": "" if issue.step is None else issue.step,
                    "severity": issue.severity,
                    "dimension": issue.dimension,
                    "code": issue.code or issue.rule_id,
                    "rule_id": issue.rule_id,
                    "target_key": issue.target_key or "",
                    "entity_ids": ";".join(issue.entity_ids),
                    "episode_id": issue.episode_id or "",
                    "span": issue.span or "",
                    "message": issue.message,
                    "repair_hint": issue.repair_hint,
                }
            )
        return buf.getvalue()

    def render(
        self,
        format: VerificationExportFormat = "text",
        *,
        indent: int | None = 2,
    ) -> str:
        if format == "text":
            return self.summary()
        if format == "json":
            return self.to_json(indent=indent)
        if format == "jsonl":
            return self.to_jsonl()
        if format == "csv":
            return self.to_csv()
        if format == "markdown":
            return self.to_markdown()
        raise ValueError(
            f"Unsupported verification export format {format!r}. "
            "Expected 'text', 'json', 'jsonl', 'csv', or 'markdown'."
        )

    def to_markdown(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"# Verification {status}",
            "",
            f"- Timeline: `{self.timeline_id}`",
            f"- Steps: {', '.join(str(step) for step in self.steps_audited) or 'draft'}",
            f"- Overall score: **{self.overall_score:.3f}**",
            "",
            "## Dimension Scores",
            "",
            "| Dimension | Score |",
            "| --- | ---: |",
        ]
        for dimension in sorted(self.scores):
            lines.append(f"| `{dimension}` | {self.scores[dimension]:.3f} |")
        lines.extend(
            [
                "",
                "## Issues",
                "",
                "| Severity | Step | Dimension | Rule | Target | Message |",
                "| --- | ---: | --- | --- | --- | --- |",
            ]
        )
        for issue in self.issues:
            message = issue.message.replace("|", "\\|")
            target = (issue.target_key or "").replace("|", "\\|")
            lines.append(
                f"| {issue.severity} | {'' if issue.step is None else issue.step} | "
                f"`{issue.dimension}` | `{issue.rule_id}` | {target} | {message} |"
            )
        return "\n".join(lines)

    def export(
        self,
        path: str | Path,
        *,
        format: Literal["auto", "text", "json", "jsonl", "csv", "markdown"] = "auto",
        indent: int | None = 2,
        excel_bom: bool = False,
    ) -> Path:
        out_path = Path(path)
        resolved_fmt = infer_verification_export_format(out_path, format)
        content = self.render(resolved_fmt, indent=indent)
        if content and not content.endswith("\n"):
            content += "\n"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        encoding = "utf-8-sig" if (excel_bom and resolved_fmt == "csv") else "utf-8"
        out_path.write_text(content, encoding=encoding)
        return out_path


def infer_verification_export_format(
    path: str | Path | None,
    format: Literal["auto", "text", "json", "jsonl", "csv", "markdown"] = "auto",
) -> VerificationExportFormat:
    """Resolves an explicit or extension-inferred verification export format."""
    if format != "auto":
        if format not in ("text", "json", "jsonl", "csv", "markdown"):
            raise ValueError(
                f"Unsupported verification export format {format!r}. "
                "Expected 'auto', 'text', 'json', 'jsonl', 'csv', or 'markdown'."
            )
        return format
    if path is None:
        return "text"
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    if suffix == ".csv":
        return "csv"
    if suffix in (".md", ".markdown"):
        return "markdown"
    if suffix in (".txt", ".log"):
        return "text"
    raise ValueError(
        f"Cannot infer verification export format from extension {suffix!r}; "
        "pass format='text'|'json'|'jsonl'|'csv'|'markdown' explicitly."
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
    "infer_verification_export_format",
]
