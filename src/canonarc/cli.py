from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from ._cli_commands import (  # noqa: F401 - re-exported for compatibility
    _cmd_diff,
    _cmd_duplicates,
    _cmd_epistemic_diff,
    _cmd_export,
    _cmd_history,
    _cmd_import,
    _cmd_inspect,
    _cmd_merge,
    _cmd_trace_gaps,
    _cmd_tree,
    _cmd_verify,
    _load_pairs_jsonl,
    _render_tree,
)
from ._cli_parsers import (
    _register_bible_parsers,
    _register_inspection_parsers,
    _register_verify_and_merge_parsers,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="canonarc",
        description="Inspect and diff canonarc SQLite timeline databases.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _register_inspection_parsers(sub)
    _register_bible_parsers(sub)
    _register_verify_and_merge_parsers(sub)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    func: Any = args.func
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
