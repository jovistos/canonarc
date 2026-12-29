"""CLI inspection, diff, epistemic-diff, trace-gaps, and history commands."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict

from ..engine import POVSpec, RetrievalQuery
from ..keys import parse_observer_chain
from ..models import TargetType, TimelineInfo
from ..presets import InteractiveFictionAdapter
from ._common import open_cli_world, parse_observer_argument, resolve_cli_timeline


def render_tree(timelines: Sequence[TimelineInfo]) -> str:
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
        lines.append(
            f"{prefix}{connector}{node.timeline_id}{fork_info} [head={node.head_step}]"
        )
        kids = children.get(node.timeline_id, [])
        for idx, child in enumerate(kids):
            _walk(child, next_prefix, idx == len(kids) - 1, False)

    roots = children.get(None, [])
    for idx, root in enumerate(roots):
        _walk(root, "", idx == len(roots) - 1, True)
    return "\n".join(lines)


def cmd_tree(args: argparse.Namespace) -> int:
    with open_cli_world(args.db_path) as world:
        timelines = world.list_timelines()
    if args.json:
        print(json.dumps([t.model_dump() for t in timelines], indent=2))
    else:
        print(render_tree(timelines))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    with open_cli_world(args.db_path) as world:
        tl = resolve_cli_timeline(world, args.timeline)
        tl_info = tl.info()
        target_step = args.step if args.step is not None else tl_info.head_step
        inclusive = args.step is None or bool(args.inclusive)
        pov_chain: list[str] | None = None
        if args.pov_chain is not None:
            pov_chain = parse_observer_chain(args.pov_chain)
            if not pov_chain:
                raise ValueError(f"Invalid --pov-chain: {args.pov_chain!r}")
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


def cmd_epistemic_diff(args: argparse.Namespace) -> int:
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

    with open_cli_world(
        args.db_path, epistemic_default=args.epistemic_default
    ) as world:
        tl = resolve_cli_timeline(world, args.timeline)
        report = tl.epistemics.diff(
            parse_observer_argument(args.observer_a),
            parse_observer_argument(args.observer_b),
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


def cmd_trace_gaps(args: argparse.Namespace) -> int:
    with open_cli_world(args.db_path) as world:
        tl = resolve_cli_timeline(world, args.timeline)
        end_step = args.to_step if args.to_step is not None else tl.info().head_step
        try:
            report = tl.epistemics.trace_gaps(
                parse_observer_argument(args.observer_a),
                parse_observer_argument(args.observer_b),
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


def cmd_diff(args: argparse.Namespace) -> int:
    with open_cli_world(args.db_path) as world:
        resolve_cli_timeline(world, args.timeline_a)
        resolve_cli_timeline(world, args.timeline_b)
        diff = world.diff_timelines(
            args.timeline_a, args.timeline_b, at_step=args.step
        )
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


def cmd_history(args: argparse.Namespace) -> int:
    with open_cli_world(args.db_path) as world:
        tl = resolve_cli_timeline(world, args.timeline)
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


__all__ = [
    "cmd_diff",
    "cmd_epistemic_diff",
    "cmd_history",
    "cmd_inspect",
    "cmd_trace_gaps",
    "cmd_tree",
    "render_tree",
]
