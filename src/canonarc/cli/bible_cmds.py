"""CLI Series Bible export and import commands."""

from __future__ import annotations

import argparse
import json
import sys

from ..bible import BibleService, infer_export_format
from ._common import open_cli_world, resolve_cli_timeline


def cmd_export(args: argparse.Namespace) -> int:
    kinds = (
        [k.strip() for k in args.kinds.split(",") if k.strip()] if args.kinds else None
    )
    with open_cli_world(args.db_path) as world:
        tl = resolve_cli_timeline(world, args.timeline)
        bible = BibleService(tl)
        if args.output_path == "-":
            fmt = infer_export_format(None, args.format)
            content, _ = bible.render(
                format=fmt,
                at_step=args.step,
                kinds=kinds,
                include_state=bool(args.include_state),
                include_edges=not bool(args.no_edges),
                include_aliases=not bool(args.no_aliases),
                include_inflections=args.include_inflections,
                include_provenance=bool(args.include_provenance),
                lang=args.lang,
            )
            sys.stdout.write(content)
            return 0
        result = bible.export(
            args.output_path,
            format=args.format,
            at_step=args.step,
            kinds=kinds,
            include_state=bool(args.include_state),
            include_edges=not bool(args.no_edges),
            include_aliases=not bool(args.no_aliases),
            include_inflections=args.include_inflections,
            include_provenance=bool(args.include_provenance),
            lang=args.lang,
            excel_bom=bool(args.excel_bom),
        )
    if args.json:
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
    else:
        print(
            f"Exported {result.entity_count} entities, {result.alias_count} aliases, "
            f"{result.edge_count} edges ({result.format}) to {result.path} "
            f"[timeline={result.timeline_id}, step={result.at_step}]."
        )
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    col_map: dict[str, str] | None = None
    if args.column_map:
        col_map = {}
        for pair in args.column_map:
            if "=" not in pair:
                print(
                    f"Error: --column-map expects 'SRC=DST' format, got {pair!r}.",
                    file=sys.stderr,
                )
                return 2
            src_col, dst_col = pair.split("=", 1)
            col_map[src_col.strip()] = dst_col.strip()
    with open_cli_world(args.db_path) as world:
        tl = resolve_cli_timeline(world, args.timeline)
        bible = BibleService(tl)
        if args.if_changed:
            report = bible.sync_if_changed(
                args.input_path,
                format=args.format,
                step=args.step,
                mode=args.mode,
                target_lang=args.target_lang,
                auto_inflect=False,
                dry_run=bool(args.dry_run),
                column_map=col_map,
                ignore_columns=args.ignore_column or None,
                force=bool(args.force),
            )
        else:
            report = bible.sync(
                args.input_path,
                format=args.format,
                step=args.step,
                mode=args.mode,
                target_lang=args.target_lang,
                auto_inflect=False,
                dry_run=bool(args.dry_run),
                column_map=col_map,
                ignore_columns=args.ignore_column or None,
            )
    if args.json:
        print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    else:
        print(report.summary())
    return 0


__all__ = ["cmd_export", "cmd_import"]
