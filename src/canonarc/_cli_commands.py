from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from .bible import BibleService, infer_export_format
from .engine import POVSpec, RetrievalQuery, World, WorldPolicy
from .epistemics.resolver import ObserverArg
from .keys import parse_observer_chain
from .models import TargetType, TimelineInfo
from .presets import InteractiveFictionAdapter
from .verify import VerificationService, infer_verification_export_format


def _render_tree(timelines: Sequence[TimelineInfo]) -> str:
    if not timelines:
        return "(no timelines)"
    children: dict[str | None, list[TimelineInfo]] = {}
    for tl in timelines:
        children.setdefault(tl.parent_id, []).append(tl)
    for group in children.values():
        group.sort(key=lambda t: (t.fork_step or 0, t.timeline_id))

    lines: list[str] = []

    def _walk(node: TimelineInfo, prefix: str, is_last: bool, is_root: bool) -> None:
        if is_root:
            connector = ""
            next_prefix = ""
        else:
            connector = "└─ " if is_last else "├─ "
            next_prefix = prefix + ("   " if is_last else "│  ")
        fork_info = f" (fork@{node.fork_step})" if node.fork_step is not None else ""
        lines.append(f"{prefix}{connector}{node.timeline_id}{fork_info} [head={node.head_step}]")
        kids = children.get(node.timeline_id, [])
        for idx, child in enumerate(kids):
            _walk(child, next_prefix, idx == len(kids) - 1, False)

    roots = children.get(None, [])
    for idx, root in enumerate(roots):
        _walk(root, "", idx == len(roots) - 1, True)
    return "\n".join(lines)


def _cmd_tree(args: argparse.Namespace) -> int:
    with World(args.db_path, policy=WorldPolicy(on_embedder_mismatch="ignore")) as world:
        timelines = world.list_timelines()
    if args.json:
        print(json.dumps([t.model_dump() for t in timelines], indent=2))
    else:
        print(_render_tree(timelines))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    with World(args.db_path) as world:
        try:
            tl = world.timeline(args.timeline)
        except ValueError:
            print(f"Error: timeline '{args.timeline}' not found.", file=sys.stderr)
            return 1
        tl_info = tl.info()
        target_step = args.step if args.step is not None else tl_info.head_step
        inclusive = args.step is None or bool(args.inclusive)
        pov_chain = parse_observer_chain(args.pov_chain) if args.pov_chain else None
        pov: POVSpec | None = None
        if args.pov or pov_chain or args.epistemic_default:
            pov = POVSpec(
                entity_ids=tuple(args.pov or ()),
                chain=tuple(pov_chain or ()),
                epistemic_default=args.epistemic_default,
            )
        ctx = tl.retrieve_context(
            target_step,
            RetrievalQuery(
                text=args.text or "",
                pov=pov,
                inclusive=inclusive,
                fallback_on_empty_mentions="all" if not args.text else "pov_only",
            ),
        )
        if args.json:
            print(json.dumps(ctx.model_dump(), indent=2))
        else:
            print(InteractiveFictionAdapter().render(ctx))
    return 0


def _cmd_epistemic_diff(args: argparse.Namespace) -> int:
    target_types: list[TargetType] | None = None
    if args.target_types:
        valid_type_map: dict[str, TargetType] = {
            "entity": "entity",
            "edge": "edge",
            "alias": "alias",
            "episode": "episode",
        }
        parsed_types: list[TargetType] = []
        for raw_t in args.target_types.split(","):
            t = raw_t.strip()
            if not t:
                continue
            mapped = valid_type_map.get(t)
            if mapped is None:
                print(
                    f"Error: invalid target type {t!r}; expected one of {sorted(valid_type_map)}.",
                    file=sys.stderr,
                )
                return 2
            parsed_types.append(mapped)
        target_types = parsed_types or None

    with World(
        args.db_path,
        policy=WorldPolicy(
            epistemic_default=args.epistemic_default,
            on_embedder_mismatch="ignore",
        ),
    ) as world:
        try:
            tl = world.timeline(args.timeline)
        except ValueError:
            print(f"Error: timeline '{args.timeline}' not found.", file=sys.stderr)
            return 1
        report = tl.epistemics.diff(
            args.observer_a,
            args.observer_b,
            at_step=args.step,
            perspective=args.perspective,
            target_types=target_types,
            epistemic_default=args.epistemic_default,
        )

    if args.json:
        print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    else:
        print(
            f"Epistemic diff ({report.perspective}) {report.observer_a} vs {report.observer_b} "
            f"[timeline={report.timeline_id}, step={report.step}]:"
        )
        if not report.gaps:
            print("  (no epistemic gaps)")
        else:
            for gap in report.gaps:
                a_val = (
                    json.dumps(gap.observer_a_belief.believed_value, ensure_ascii=False)
                    if gap.observer_a_belief is not None
                    else "<unknown>"
                )
                b_val = (
                    json.dumps(gap.observer_b_belief.believed_value, ensure_ascii=False)
                    if gap.observer_b_belief is not None
                    else "<unknown>"
                )
                gt_suffix = ""
                if gap.ground_truth_value is not None:
                    gt_suffix = f" | ground_truth={json.dumps(gap.ground_truth_value, ensure_ascii=False)}"
                print(
                    f"  - [{gap.gap_kind}] {gap.target_type}:{gap.target_key} "
                    f"| A={a_val} | B={b_val}{gt_suffix}"
                )
    return 0


def _parse_observer_argument(raw: str) -> ObserverArg:
    token = raw.strip()
    if token in ("public", "reader", "omniscient"):
        return token
    if ">" in token:
        return tuple(parse_observer_chain(token))
    return token


def _cmd_trace_gaps(args: argparse.Namespace) -> int:
    with World(
        args.db_path, policy=WorldPolicy(on_embedder_mismatch="ignore")
    ) as world:
        try:
            tl = world.timeline(args.timeline)
        except ValueError:
            print(f"Error: timeline '{args.timeline}' not found.", file=sys.stderr)
            return 1
        end_step = (
            args.to_step if args.to_step is not None else tl.info().head_step
        )
        try:
            report = tl.epistemics.trace_gaps(
                _parse_observer_argument(args.observer_a),
                _parse_observer_argument(args.observer_b),
                from_step=args.from_step,
                to_step=end_step,
                perspective=args.perspective,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    if args.json:
        print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    else:
        print(
            f"Epistemic trajectory {report.observer_a_label} vs "
            f"{report.observer_b_label} [timeline={report.timeline_id}, "
            f"steps={report.start_step}..{report.end_step}]:"
        )
        if not report.turning_points:
            print("  (no epistemic turning points)")
        else:
            for point in report.turning_points:
                print(
                    f"  - step {point.step} [{point.kind}] "
                    f"{point.target_type}:{point.target_key} "
                    f"| A={point.status_a} B={point.status_b}"
                )
        print(f"  final diff gaps: {len(report.final_diff.gaps)}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    with World(args.db_path, policy=WorldPolicy(on_embedder_mismatch="ignore")) as world:
        diff = world.diff_timelines(args.timeline_a, args.timeline_b, at_step=args.step)
    if args.json:
        print(json.dumps(asdict(diff), indent=2))
    else:
        print(f"Diff {args.timeline_a} vs {args.timeline_b} @ step {args.step}:")
        print(f"  Only in {args.timeline_a}: {diff.only_in_a}")
        print(f"  Only in {args.timeline_b}: {diff.only_in_b}")
        print(f"  Changed ({len(diff.changed)}):")
        for item in diff.changed:
            print(f"    - {item.subject_key}: {item.timeline_a} vs {item.timeline_b}")
        print(f"  Identical keys: {len(diff.identical)}")
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    with World(args.db_path, policy=WorldPolicy(on_embedder_mismatch="ignore")) as world:
        tl = world.timeline(args.timeline)
        hist = tl.get_history(args.subject_key, record_type=args.type)
    if args.json:
        print(json.dumps([asdict(item) for item in hist], indent=2))
    else:
        if not hist:
            print(f"No revisions found for '{args.subject_key}' on '{args.timeline}'.")
            return 0
        for item in hist:
            end_step = item.valid_to_step if item.valid_to_step is not None else "HEAD"
            tomb = " [TOMBSTONE]" if item.is_tombstone else ""
            print(
                f"[{item.valid_from_step}..{end_step}] ({item.timeline_id} / {item.record_type}){tomb}: "
                f"{json.dumps(item.payload, ensure_ascii=False)}"
            )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()] if args.kinds else None
    with World(args.db_path, policy=WorldPolicy(on_embedder_mismatch="ignore")) as world:
        bible = BibleService(world.timeline(args.timeline))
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


def _cmd_import(args: argparse.Namespace) -> int:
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
    with World(args.db_path, policy=WorldPolicy(on_embedder_mismatch="ignore")) as world:
        bible = BibleService(world.timeline(args.timeline))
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


def _load_pairs_jsonl(path: str) -> dict[int, tuple[str, str]]:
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


def _parse_verify_rules(args: argparse.Namespace) -> tuple[list[str] | None, list[str] | None]:
    include_rules = (
        [r.strip() for r in args.rules.split(",") if r.strip()] if args.rules else None
    )
    exclude_rules = (
        [r.strip() for r in args.exclude_rules.split(",") if r.strip()]
        if args.exclude_rules
        else None
    )
    return include_rules, exclude_rules


def _cmd_verify(args: argparse.Namespace) -> int:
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
    with World(
        args.db_path, policy=WorldPolicy(on_embedder_mismatch="ignore")
    ) as world:
        try:
            auditor = VerificationService(world.timeline(args.timeline))
        except ValueError:
            print(f"Error: timeline '{args.timeline}' not found.", file=sys.stderr)
            return 1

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
                    texts = _load_pairs_jsonl(args.pairs_jsonl)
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
        report.export(out_target, format=resolved_fmt, excel_bom=bool(args.excel_bom))
    else:
        rendered = report.render(resolved_fmt)
        if rendered and not rendered.endswith("\n"):
            rendered += "\n"
        sys.stdout.write(rendered)

    if args.fail_on != "none" and report.has_issues_at_or_above(args.fail_on):
        return 1
    return 0


def _cmd_duplicates(args: argparse.Namespace) -> int:
    with World(
        args.db_path, policy=WorldPolicy(on_embedder_mismatch="ignore")
    ) as world:
        try:
            auditor = VerificationService(world.timeline(args.timeline))
            candidates = auditor.find_duplicate_candidates(
                at_step=args.step,
                fuzzy_threshold=args.threshold,
                same_kind_only=not bool(args.allow_cross_kind),
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps([c.model_dump() for c in candidates], indent=2, ensure_ascii=False))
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
                print(f"  - [{cand.score:.1f}%] {dup_label} -> {canon_label}: {cand.reason}")
                print(
                    f"      merge: canonarc merge {args.db_path} "
                    f"{cand.duplicate_id} {cand.canonical_id}"
                )
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    with World(
        args.db_path, policy=WorldPolicy(on_embedder_mismatch="ignore")
    ) as world:
        try:
            tl = world.timeline(args.timeline)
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
