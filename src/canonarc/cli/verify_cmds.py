"""CLI verification, duplicate detection, and entity merge commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal

from ..verify import (
    VerificationService,
    export_scorecard,
    infer_verification_export_format,
    render_scorecard,
)
from ._common import open_cli_world, resolve_cli_timeline


def load_pairs_jsonl(path: str) -> dict[int, tuple[str, str]]:
    pairs: dict[int, tuple[str, str]] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if "step" not in obj:
                raise ValueError(f"{path}:{line_no}: missing required 'step' field.")
            step = int(obj["step"])
            src = str(obj.get("source", obj.get("source_text", "")) or "")
            tgt = str(obj.get("target", obj.get("target_text", "")) or "")
            pairs[step] = (src, tgt)
    return pairs


def _parse_verify_format(
    args: argparse.Namespace,
) -> Literal["auto", "text", "json", "jsonl", "csv", "markdown"] | None:
    if args.json and args.format not in ("auto", "json"):
        print(
            f"Error: --json cannot be combined with --format {args.format}.",
            file=sys.stderr,
        )
        return None

    raw_fmt = "json" if (args.json and args.format == "auto") else str(args.format)
    if raw_fmt == "auto":
        return "auto"
    if raw_fmt == "text":
        return "text"
    if raw_fmt == "json":
        return "json"
    if raw_fmt == "jsonl":
        return "jsonl"
    if raw_fmt == "csv":
        return "csv"
    if raw_fmt == "markdown":
        return "markdown"
    print(f"Error: unsupported verify export format {raw_fmt!r}.", file=sys.stderr)
    return None


def _parse_verify_rules(
    args: argparse.Namespace,
) -> tuple[list[str] | None, list[str] | None]:
    include_rules = (
        [r.strip() for r in args.rules.split(",") if r.strip()] if args.rules else None
    )
    exclude_rules = (
        [r.strip() for r in args.exclude_rules.split(",") if r.strip()]
        if args.exclude_rules
        else None
    )
    return include_rules, exclude_rules


def cmd_verify(args: argparse.Namespace) -> int:
    requested_fmt = _parse_verify_format(args)
    if requested_fmt is None:
        return 2
    out_target = args.output
    try:
        resolved_fmt = infer_verification_export_format(
            None if (not out_target or out_target == "-") else out_target,
            requested_fmt,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    include_rules, exclude_rules = _parse_verify_rules(args)
    with open_cli_world(args.db_path) as world:
        auditor = VerificationService(resolve_cli_timeline(world, args.timeline))

        if args.step is not None:
            source_text = (
                Path(args.source).read_text(encoding="utf-8") if args.source else ""
            )
            target_text = (
                Path(args.target).read_text(encoding="utf-8") if args.target else ""
            )
            report = auditor.verify_step(
                args.step,
                source_text=source_text,
                target_text=target_text,
                include_rules=include_rules,
                exclude_rules=exclude_rules,
                min_severity=args.min_severity,
                lang=args.lang,
            )
        else:
            texts: dict[int, tuple[str, str]] | None = None
            if args.pairs_jsonl:
                try:
                    texts = load_pairs_jsonl(args.pairs_jsonl)
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    print(f"Error reading --pairs-jsonl: {exc}", file=sys.stderr)
                    return 2
            report = auditor.verify_timeline(
                from_step=args.from_step,
                to_step=args.to_step,
                texts=texts,
                include_rules=include_rules,
                exclude_rules=exclude_rules,
                min_severity=args.min_severity,
                lang=args.lang,
            )

    if out_target and out_target != "-":
        export_scorecard(
            report, out_target, format=resolved_fmt, excel_bom=bool(args.excel_bom)
        )
    else:
        rendered = render_scorecard(report, resolved_fmt)
        if rendered and not rendered.endswith("\n"):
            rendered += "\n"
        sys.stdout.write(rendered)

    if args.fail_on != "none" and report.has_issues_at_or_above(args.fail_on):
        return 1
    return 0


def cmd_duplicates(args: argparse.Namespace) -> int:
    with open_cli_world(args.db_path) as world:
        auditor = VerificationService(resolve_cli_timeline(world, args.timeline))
        candidates = auditor.find_duplicate_candidates(
            at_step=args.step,
            fuzzy_threshold=args.threshold,
            same_kind_only=not bool(args.allow_cross_kind),
        )
    if args.json:
        print(
            json.dumps(
                [c.model_dump() for c in candidates], indent=2, ensure_ascii=False
            )
        )
    else:
        if not candidates:
            print(f"No near-duplicate entities found on timeline '{args.timeline}'.")
        else:
            step_label = candidates[0].step
            print(
                f"Found {len(candidates)} near-duplicate candidate(s) "
                f"[timeline={args.timeline}, step={step_label}]:"
            )
            for cand in candidates:
                dup_label = (
                    f"{cand.duplicate_id} ({cand.duplicate_name})"
                    if cand.duplicate_name
                    else cand.duplicate_id
                )
                canon_label = (
                    f"{cand.canonical_id} ({cand.canonical_name})"
                    if cand.canonical_name
                    else cand.canonical_id
                )
                print(
                    f"  - [{cand.score:.1f}%] {dup_label} -> {canon_label}: {cand.reason}"
                )
                print(
                    f"      merge: canonarc merge {args.db_path} "
                    f"{cand.duplicate_id} {cand.canonical_id}"
                )
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    with open_cli_world(args.db_path) as world:
        tl = resolve_cli_timeline(world, args.timeline)
        try:
            report = tl.entities.merge(
                args.duplicate_id,
                args.canonical_id,
                step=args.step,
                merge_attributes=not bool(args.no_attributes),
                migrate_edges=not bool(args.no_edges),
                migrate_voice=not bool(args.no_voice),
                migrate_episodes=not bool(args.no_episodes),
                conflict_strategy=args.conflict_strategy,
                allow_kind_mismatch=bool(args.allow_kind_mismatch),
                reason=args.reason,
                dry_run=bool(args.dry_run),
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    else:
        print(report.summary())
    return 0


__all__ = ["cmd_duplicates", "cmd_merge", "cmd_verify", "load_pairs_jsonl"]
