"""Multi-format rendering and filesystem export for :class:`VerificationScorecard` (Layer 3)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Literal

from ..models import (
    VERIFICATION_SEVERITY_RANK,
    VerificationExportFormat,
    VerificationScorecard,
    VerificationSeverity,
)


def format_scorecard_summary(scorecard: VerificationScorecard) -> str:
    """Formats a human-readable plain-text summary of a :class:`VerificationScorecard`."""
    status = "PASS" if scorecard.passed else "FAIL"
    steps_desc = (
        f"step {scorecard.steps_audited[0]}"
        if len(scorecard.steps_audited) == 1
        else f"{len(scorecard.steps_audited)} step(s)"
        if scorecard.steps_audited
        else "draft"
    )
    header = (
        f"Verification [{status}] timeline={scorecard.timeline_id} ({steps_desc}): "
        f"overall={scorecard.overall_score:.3f}, "
        f"{scorecard.error_count} error(s), {scorecard.warning_count} warning(s), "
        f"{scorecard.info_count} info"
    )
    lines = [header]
    if scorecard.scores:
        lines.append("  Dimension scores:")
        lines.append(f"    {'Dimension':<28} {'Score':>7}")
        lines.append(f"    {'-' * 28} {'-' * 7}")
        for dimension in sorted(scorecard.scores):
            lines.append(f"    {dimension:<28} {scorecard.scores[dimension]:>7.3f}")
    for issue in scorecard.issues:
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
    scorecard: VerificationScorecard,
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
        for issue in scorecard.issues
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


def scorecard_to_json(
    scorecard: VerificationScorecard, *, indent: int | None = 2
) -> str:
    return json.dumps(scorecard.model_dump(), indent=indent, ensure_ascii=False)


def scorecard_to_jsonl(scorecard: VerificationScorecard) -> str:
    if not scorecard.issues:
        return ""
    return (
        "\n".join(
            json.dumps(issue.model_dump(), ensure_ascii=False)
            for issue in scorecard.issues
        )
        + "\n"
    )


def scorecard_to_csv(scorecard: VerificationScorecard) -> str:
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
    for issue in scorecard.issues:
        writer.writerow(
            {
                "timeline_id": issue.timeline_id or scorecard.timeline_id,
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


def scorecard_to_markdown(scorecard: VerificationScorecard) -> str:
    status = "PASS" if scorecard.passed else "FAIL"
    lines = [
        f"# Verification {status}",
        "",
        f"- Timeline: `{scorecard.timeline_id}`",
        f"- Steps: {', '.join(str(step) for step in scorecard.steps_audited) or 'draft'}",
        f"- Overall score: **{scorecard.overall_score:.3f}**",
        "",
        "## Dimension Scores",
        "",
        "| Dimension | Score |",
        "| --- | ---: |",
    ]
    for dimension in sorted(scorecard.scores):
        lines.append(f"| `{dimension}` | {scorecard.scores[dimension]:.3f} |")
    lines.extend(
        [
            "",
            "## Issues",
            "",
            "| Severity | Step | Dimension | Rule | Target | Message |",
            "| --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for issue in scorecard.issues:
        message = issue.message.replace("|", "\\|")
        target = (issue.target_key or "").replace("|", "\\|")
        lines.append(
            f"| {issue.severity} | {'' if issue.step is None else issue.step} | "
            f"`{issue.dimension}` | `{issue.rule_id}` | {target} | {message} |"
        )
    return "\n".join(lines)


def render_scorecard(
    scorecard: VerificationScorecard,
    format: VerificationExportFormat = "text",
    *,
    indent: int | None = 2,
) -> str:
    if format == "text":
        return format_scorecard_summary(scorecard)
    if format == "json":
        return scorecard_to_json(scorecard, indent=indent)
    if format == "jsonl":
        return scorecard_to_jsonl(scorecard)
    if format == "csv":
        return scorecard_to_csv(scorecard)
    if format == "markdown":
        return scorecard_to_markdown(scorecard)
    raise ValueError(
        f"Unsupported verification export format {format!r}. "
        "Expected 'text', 'json', 'jsonl', 'csv', or 'markdown'."
    )


def export_scorecard(
    scorecard: VerificationScorecard,
    path: str | Path,
    *,
    format: Literal["auto", "text", "json", "jsonl", "csv", "markdown"] = "auto",
    indent: int | None = 2,
    excel_bom: bool = False,
) -> Path:
    """Writes a rendered :class:`VerificationScorecard` to disk."""
    out_path = Path(path)
    resolved_fmt = infer_verification_export_format(out_path, format)
    content = render_scorecard(scorecard, resolved_fmt, indent=indent)
    if content and not content.endswith("\n"):
        content += "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if (excel_bom and resolved_fmt == "csv") else "utf-8"
    out_path.write_text(content, encoding=encoding)
    return out_path


__all__ = [
    "export_scorecard",
    "format_repair_instructions",
    "format_scorecard_summary",
    "infer_verification_export_format",
    "render_scorecard",
    "scorecard_to_csv",
    "scorecard_to_json",
    "scorecard_to_jsonl",
    "scorecard_to_markdown",
]
