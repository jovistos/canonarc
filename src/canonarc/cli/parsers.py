"""Argparse subcommand registration for the ``canonarc`` CLI."""

from __future__ import annotations

import argparse

from .bible_cmds import cmd_export, cmd_import
from .inspect_cmds import (
    cmd_diff,
    cmd_epistemic_diff,
    cmd_history,
    cmd_inspect,
    cmd_trace_gaps,
    cmd_tree,
)
from .verify_cmds import cmd_duplicates, cmd_merge, cmd_verify


def register_inspection_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_tree = sub.add_parser("tree", help="Render the branching timeline tree.")
    p_tree.add_argument("db_path", help="Path to SQLite database file.")
    p_tree.add_argument("--json", action="store_true", help="Output JSON.")
    p_tree.set_defaults(func=cmd_tree)

    p_inspect = sub.add_parser("inspect", help="Inspect world state at a timeline step.")
    p_inspect.add_argument("db_path", help="Path to SQLite database file.")
    p_inspect.add_argument("--timeline", default="main", help="Timeline ID (default: main).")
    p_inspect.add_argument("--step", type=int, default=None, help="Step to inspect (default: head).")
    p_inspect.add_argument("--inclusive", action="store_true", help="Include changes at --step.")
    p_inspect.add_argument("--pov", action="append", default=[], help="POV entity_id (repeatable).")
    p_inspect.add_argument(
        "--pov-chain",
        default=None,
        help="Higher-order observer chain delimited by '>' (e.g. 'bob>alice').",
    )
    p_inspect.add_argument(
        "--epistemic-default",
        default=None,
        choices=["open", "closed"],
        help="Epistemic default policy for untracked facts (open or closed).",
    )
    p_inspect.add_argument("--text", default="", help="Optional scene cue text.")
    p_inspect.add_argument("--json", action="store_true", help="Output JSON.")
    p_inspect.set_defaults(func=cmd_inspect)

    p_ediff = sub.add_parser(
        "epistemic-diff",
        help="Compare epistemic beliefs between two observers at a step.",
    )
    p_ediff.add_argument("db_path", help="Path to SQLite database file.")
    p_ediff.add_argument("observer_a", help="Primary observer entity_id.")
    p_ediff.add_argument("observer_b", help="Target observer entity_id.")
    p_ediff.add_argument("--timeline", default="main", help="Timeline ID (default: main).")
    p_ediff.add_argument("--step", type=int, default=None, help="Step to inspect (default: head).")
    p_ediff.add_argument(
        "--perspective",
        default="subjective",
        choices=["subjective", "omniscient"],
        help="Comparison perspective: subjective (anti-metagaming) or omniscient (default: subjective).",
    )
    p_ediff.add_argument(
        "--target-types",
        default=None,
        help="Optional comma-separated target types (entity,edge,alias,episode).",
    )
    p_ediff.add_argument(
        "--epistemic-default",
        default="open",
        choices=["open", "closed"],
        help="Epistemic default policy (default: open).",
    )
    p_ediff.add_argument("--json", action="store_true", help="Output JSON.")
    p_ediff.set_defaults(func=cmd_epistemic_diff)

    p_trace = sub.add_parser(
        "trace-gaps",
        help="Trace epistemic alignment changes between two observers across steps.",
    )
    p_trace.add_argument("db_path", help="Path to SQLite database file.")
    p_trace.add_argument(
        "observer_a",
        help="First observer: entity_id, 'a>b' chain, 'public', 'reader', or 'omniscient'.",
    )
    p_trace.add_argument(
        "observer_b",
        help="Second observer: entity_id, 'a>b' chain, 'public', 'reader', or 'omniscient'.",
    )
    p_trace.add_argument("--timeline", default="main", help="Timeline ID (default: main).")
    p_trace.add_argument("--from-step", type=int, default=0, help="Start step (default: 0).")
    p_trace.add_argument("--to-step", type=int, default=None, help="End step (default: head).")
    p_trace.add_argument(
        "--perspective",
        default="subjective",
        choices=["subjective", "omniscient"],
        help="Comparison perspective (default: subjective).",
    )
    p_trace.add_argument("--json", action="store_true", help="Output JSON.")
    p_trace.set_defaults(func=cmd_trace_gaps)

    p_diff = sub.add_parser("diff", help="Diff active world state between two timelines.")
    p_diff.add_argument("db_path", help="Path to SQLite database file.")
    p_diff.add_argument("timeline_a", help="First timeline ID.")
    p_diff.add_argument("timeline_b", help="Second timeline ID.")
    p_diff.add_argument("--step", type=int, required=True, help="Step at which to compare.")
    p_diff.add_argument("--json", action="store_true", help="Output JSON.")
    p_diff.set_defaults(func=cmd_diff)

    p_hist = sub.add_parser("history", help="Print revision trajectory for a subject_key.")
    p_hist.add_argument("db_path", help="Path to SQLite database file.")
    p_hist.add_argument("subject_key", help="Subject key (e.g. char_arthur).")
    p_hist.add_argument("--timeline", default="main", help="Timeline ID (default: main).")
    p_hist.add_argument("--type", default=None, help="Record type filter (entity|edge|alias).")
    p_hist.add_argument("--json", action="store_true", help="Output JSON.")
    p_hist.set_defaults(func=cmd_history)


def _register_export_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_export = sub.add_parser("export", help="Export Series Bible to CSV, JSON, or Markdown.")
    p_export.add_argument("db_path", help="Path to SQLite database file.")
    p_export.add_argument("output_path", help="Output file path (or '-' for stdout).")
    p_export.add_argument(
        "--format",
        default="auto",
        choices=["auto", "csv", "json", "md"],
        help="Output format (default: auto-detect from extension).",
    )
    p_export.add_argument("--timeline", default="main", help="Timeline ID (default: main).")
    p_export.add_argument("--step", type=int, default=None, help="Step to export (default: timeline head).")
    p_export.add_argument("--kinds", default=None, help="Comma-separated entity kind filter (e.g. character,term).")
    p_export.add_argument("--lang", default=None, help="Filter aliases by ISO/BCP-47 language tag.")
    p_export.add_argument("--include-state", action="store_true", help="Include Tier 3 rolling state.")
    p_export.add_argument("--no-edges", action="store_true", help="Exclude directed edges (JSON/MD).")
    p_export.add_argument("--no-aliases", action="store_true", help="Exclude aliases.")
    inflect_grp = p_export.add_mutually_exclusive_group()
    inflect_grp.add_argument(
        "--include-inflections",
        dest="include_inflections",
        action="store_true",
        default=None,
        help="Include kind='inflection' aliases (default: true for JSON, false for CSV/MD).",
    )
    inflect_grp.add_argument(
        "--exclude-inflections",
        dest="include_inflections",
        action="store_false",
        help="Exclude kind='inflection' aliases even in JSON exports.",
    )
    p_export.add_argument(
        "--include-provenance",
        action="store_true",
        help="Include read-only provenance columns (first_seen_step, first_seen_source).",
    )
    p_export.add_argument("--excel-bom", action="store_true", help="Write UTF-8 BOM for Excel CSV compatibility.")
    p_export.add_argument("--json", action="store_true", help="Output export metadata as JSON.")
    p_export.set_defaults(func=cmd_export)


def _register_import_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_import = sub.add_parser("import", help="Sync a CSV or JSON Series Bible into the database.")
    p_import.add_argument("db_path", help="Path to SQLite database file.")
    p_import.add_argument("input_path", help="Path to CSV or JSON Bible file.")
    p_import.add_argument(
        "--format",
        default="auto",
        choices=["auto", "csv", "json"],
        help="Input format (default: auto-detect from extension).",
    )
    p_import.add_argument("--timeline", default="main", help="Timeline ID (default: main).")
    p_import.add_argument("--step", type=int, default=0, help="Causal step at which to apply changes (default: 0).")
    p_import.add_argument(
        "--mode",
        default="upsert",
        choices=["upsert", "merge", "replace"],
        help="Sync mode: upsert (default), merge (non-destructive), or replace (strict mirror).",
    )
    p_import.add_argument("--target-lang", default=None, help="Default target language tag for target_name aliases.")
    p_import.add_argument(
        "--column-map",
        action="append",
        default=[],
        help="Map CSV header to canonical column in 'SRC=DST' format (repeatable).",
    )
    p_import.add_argument(
        "--ignore-column",
        action="append",
        default=[],
        help="CSV column name to ignore as read-only during sync (repeatable).",
    )
    p_import.add_argument(
        "--if-changed",
        action="store_true",
        help="Short-circuit when the file SHA-256 and sync parameters match the last sync.",
    )
    p_import.add_argument(
        "--force",
        action="store_true",
        help="Bypass the --if-changed hash cache and force a full sync.",
    )
    p_import.add_argument("--dry-run", action="store_true", help="Preview diff without modifying the database.")
    p_import.add_argument("--json", action="store_true", help="Output sync report as JSON.")
    p_import.set_defaults(func=cmd_import)


def register_bible_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    _register_export_parser(sub)
    _register_import_parser(sub)


def _register_verify_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_audit = sub.add_parser("verify", help="Run unified dimension-weighted verification rules.")
    p_audit.add_argument("db_path", help="Path to SQLite database file.")
    p_audit.add_argument("--timeline", default="main", help="Timeline ID (default: main).")
    p_audit.add_argument("--step", type=int, default=None, help="Verify a single step (omit to verify timeline range).")
    p_audit.add_argument("--from-step", type=int, default=0, help="Start step for timeline verification (default: 0).")
    p_audit.add_argument("--to-step", type=int, default=None, help="End step for timeline verification (default: head).")
    p_audit.add_argument("--source", default=None, help="Source text file path (used with --step).")
    p_audit.add_argument("--target", default=None, help="Target text file path (used with --step).")
    p_audit.add_argument(
        "--pairs-jsonl",
        default=None,
        help="JSONL file with {step, source, target} records for multi-step text verification.",
    )
    p_audit.add_argument("--rules", default=None, help="Comma-separated rule names to include.")
    p_audit.add_argument("--exclude-rules", default=None, help="Comma-separated rule names to exclude.")
    p_audit.add_argument(
        "--min-severity",
        default="info",
        choices=["info", "warning", "error"],
        help="Minimum issue severity to report (default: info).",
    )
    p_audit.add_argument(
        "--fail-on",
        default="error",
        choices=["error", "warning", "none"],
        help="Exit non-zero if issues at or above this severity exist (default: error).",
    )
    p_audit.add_argument("--lang", default=None, help="Optional target language tag.")
    p_audit.add_argument(
        "-o",
        "--output",
        default=None,
        help="Write verification report to file path (or '-' for stdout).",
    )
    p_audit.add_argument(
        "--format",
        default="auto",
        choices=["auto", "text", "json", "jsonl", "csv", "markdown"],
        help="Output format (default: auto-detect from --output extension, or 'text').",
    )
    p_audit.add_argument(
        "--excel-bom",
        action="store_true",
        help="Write UTF-8 BOM for Excel CSV compatibility when exporting CSV.",
    )
    p_audit.add_argument(
        "--json",
        action="store_true",
        help="Output verification report as JSON (alias for --format json).",
    )
    p_audit.set_defaults(func=cmd_verify)


def _register_duplicates_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_dups = sub.add_parser(
        "duplicates",
        help="Scan all active entities for near-duplicate merge candidates (read-only).",
    )
    p_dups.add_argument("db_path", help="Path to SQLite database file.")
    p_dups.add_argument("--timeline", default="main", help="Timeline ID (default: main).")
    p_dups.add_argument("--step", type=int, default=None, help="Step to scan (default: head).")
    p_dups.add_argument(
        "--threshold",
        type=float,
        default=88.0,
        help="Minimum fuzzy similarity threshold in [0..100] (default: 88.0).",
    )
    p_dups.add_argument(
        "--allow-cross-kind",
        action="store_true",
        help="Also compare entity names across different kinds (e.g. character vs location).",
    )
    p_dups.add_argument("--json", action="store_true", help="Output candidates as JSON.")
    p_dups.set_defaults(func=cmd_duplicates)


def _register_merge_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_merge = sub.add_parser(
        "merge",
        help="Atomically merge a duplicate entity into a canonical entity.",
    )
    p_merge.add_argument("db_path", help="Path to SQLite database file.")
    p_merge.add_argument("duplicate_id", help="Entity ID to retire and merge.")
    p_merge.add_argument("canonical_id", help="Surviving canonical entity ID.")
    p_merge.add_argument("--timeline", default="main", help="Timeline ID (default: main).")
    p_merge.add_argument("--step", type=int, default=None, help="Step at which to record merge (default: head).")
    p_merge.add_argument("--no-attributes", action="store_true", help="Do not backfill base_attributes/state.")
    p_merge.add_argument("--no-edges", action="store_true", help="Do not migrate active edges.")
    p_merge.add_argument("--no-voice", action="store_true", help="Do not migrate voice exemplars.")
    p_merge.add_argument("--no-episodes", action="store_true", help="Do not migrate episodes or epistemics.")
    p_merge.add_argument(
        "--conflict-strategy",
        default="canonical_wins",
        choices=["canonical_wins", "duplicate_wins"],
        help="Conflict resolution when both entities define an attribute/edge key (default: canonical_wins).",
    )
    p_merge.add_argument(
        "--allow-kind-mismatch",
        action="store_true",
        help="Allow merging entities with different kinds (e.g. character into location).",
    )
    p_merge.add_argument("--reason", default=None, help="Optional provenance reason recorded on revisions.")
    p_merge.add_argument("--dry-run", action="store_true", help="Preview merge without modifying the database.")
    p_merge.add_argument("--json", action="store_true", help="Output merge report as JSON.")
    p_merge.set_defaults(func=cmd_merge)


def register_verify_and_merge_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    _register_verify_parser(sub)
    _register_duplicates_parser(sub)
    _register_merge_parser(sub)


__all__ = [
    "register_bible_parsers",
    "register_inspection_parsers",
    "register_verify_and_merge_parsers",
]
