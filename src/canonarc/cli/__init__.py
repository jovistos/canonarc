"""CanonArc command-line interface package (Layer 3)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from ._common import CLIError
from .parsers import (
    register_bible_parsers,
    register_inspection_parsers,
    register_verify_and_merge_parsers,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="canonarc",
        description="Inspect and diff canonarc SQLite timeline databases.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    register_inspection_parsers(sub)
    register_bible_parsers(sub)
    register_verify_and_merge_parsers(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    func: Any = args.func
    try:
        return int(func(args))
    except CLIError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


__all__ = ["build_parser", "main"]
