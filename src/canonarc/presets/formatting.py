from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from ..keys import is_masked_entity_id, parse_edge_subject_key
from ..models import (
    EpisodeGap,
    EpisodeRecord,
    OmniscientView,
    POVView,
    StepContext,
    VoiceExemplar,
)

EpisodeOrdering = Literal["score", "step"]


def _scene_agent_ids(ctx: StepContext) -> set[str]:
    """Returns unmasked character/agent entity IDs present in ``ctx.entities``."""
    return {
        e.entity_id
        for e in ctx.entities
        if e.kind in ("character", "agent") and not (
                e.is_masked or is_masked_entity_id(e.entity_id)
            )
    }


def _format_episode_awareness_tags(
    ctx: StepContext,
    episode_id: str,
    *,
    show_awareness: bool,
    show_ignorant: bool,
    scene_char_ids: set[str] | frozenset[str] = frozenset(),
    id_labels: Mapping[str, str] | None = None,
) -> str:
    """Formats resolved omniscient awareness metadata tags for an episode.

    Returns an empty string when neither flag is enabled, when a POV filter is active
    (preventing omniscient ground-truth leakage into POV-scoped prompts), or when no
    resolved ``TargetAwarenessReport`` is attached for ``episode_id``.
    """
    if not show_awareness and not show_ignorant:
        return ""
    if not isinstance(ctx.view, OmniscientView):
        return ""
    report = ctx.view.episode_awareness.get(episode_id)
    if report is None:
        return ""

    def _fmt(ids: Sequence[str]) -> str:
        if id_labels is None:
            return ", ".join(ids)
        return ", ".join(id_labels.get(eid, eid) for eid in ids)

    parts: list[str] = []
    if show_awareness:
        if report.is_public:
            parts.append("public")
        else:
            if report.direct_aware:
                parts.append(f"witnessed by: {_fmt(report.direct_aware)}")
            if report.indirect_aware:
                parts.append(f"indirectly aware: {_fmt(report.indirect_aware)}")
        if report.deceived:
            parts.append(f"deceived: {_fmt(report.deceived)}")
        if report.forgotten:
            parts.append(f"forgotten: {_fmt(report.forgotten)}")
        if report.suppressed:
            parts.append(f"suppressed: {_fmt(report.suppressed)}")

    if show_ignorant and scene_char_ids:
        ignorant_in_scene = sorted(set(report.ignorant) & set(scene_char_ids))
        if ignorant_in_scene:
            parts.append(f"ignorant: {_fmt(ignorant_in_scene)}")

    return (" | " + " | ".join(parts)) if parts else ""


def _order_episodes(
    episodes: Sequence[EpisodeRecord],
    order_by: EpisodeOrdering,
) -> list[EpisodeRecord]:
    """Returns episodes in retrieval-score order or chronological (step, seq) order."""
    if order_by == "step":
        return sorted(episodes, key=lambda ep: (ep.step, ep.seq, ep.episode_id))
    return list(episodes)


def _validate_episode_ordering(order_by: str) -> EpisodeOrdering:
    if order_by not in ("score", "step"):
        raise ValueError(
            f"Invalid order_episodes_by: {order_by!r}. Expected 'score' or 'step'."
        )
    return order_by  # type: ignore[return-value]


def _format_name_list(names: Sequence[str]) -> str:
    if len(names) <= 1:
        return names[0] if names else ""
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"


def _format_pov_chain_header(pov_chain: Sequence[str], entity_names: Mapping[str, str]) -> str:
    names = [entity_names.get(eid, eid) for eid in pov_chain]
    inner = f"{names[-1]}'s knowledge"
    for name in reversed(names[1:-1]):
        inner = f"what {name} knows about {inner}"
    return f"Perspective: What {names[0]} knows about {inner}"


def _format_gap_recap_suffix(
    gap: EpisodeGap,
    *,
    step_label: str,
    plural_step: str,
) -> str:
    if not gap.reported_episodes:
        return ""

    reported_at_steps = sorted({r.reported_at_step for r in gap.reported_episodes})
    if len(reported_at_steps) == 1:
        at_str = f"at {step_label} {reported_at_steps[0]}"
    else:
        at_str = f"at {plural_step} {', '.join(str(s) for s in reported_at_steps)}"

    total = len(gap.reported_episodes)
    full_count = sum(1 for r in gap.reported_episodes if r.completeness == "full")
    partial_count = sum(1 for r in gap.reported_episodes if r.completeness == "partial")
    other_count = total - full_count - partial_count

    breakdown = ""
    if full_count == total:
        qualifier = "fully reported"
    elif partial_count == total:
        qualifier = "partially reported"
    elif full_count > 0 or partial_count > 0:
        qualifier = "reported"
        parts: list[str] = []
        if full_count > 0:
            parts.append(f"{full_count} full")
        if partial_count > 0:
            parts.append(f"{partial_count} partial")
        if other_count > 0:
            parts.append(f"{other_count} unspecified")
        breakdown = f" ({', '.join(parts)})"
    else:
        qualifier = "reported"

    reported_ep_steps = {r.episode_step for r in gap.reported_episodes}
    count_prefix = f"{min(len(reported_ep_steps), gap.count)} of {gap.count} " if gap.count > 1 else ""
    return f"; {count_prefix}{qualifier} {at_str}{breakdown}"


def _format_episode_gap(
    gap: EpisodeGap,
    *,
    step_label: str = "Step",
    step_label_plural: str | None = None,
    unit_singular: str = "event",
    unit_plural: str | None = None,
) -> str:
    plural_step = step_label_plural or f"{step_label}s"
    plural_unit = unit_plural or f"{unit_singular}s"
    unit_word = unit_singular if gap.count == 1 else plural_unit
    recap_suffix = _format_gap_recap_suffix(
        gap,
        step_label=step_label,
        plural_step=plural_step,
    )
    if gap.start_step == gap.end_step:
        return (
            f"- [{step_label} {gap.start_step}: {gap.count} {unit_word} "
            f"occurred while absent/unobserved{recap_suffix}]"
        )
    return (
        f"- [{plural_step} {gap.start_step}\u2013{gap.end_step}: "
        f"{gap.count} {unit_word} occurred while absent/unobserved{recap_suffix}]"
    )


def _direct_common_knowledge_episode_ids(ctx: StepContext) -> set[str]:
    if not isinstance(ctx.view, POVView):
        return set()
    ck_set = set(ctx.view.common_knowledge_episode_ids)
    prov_map = ctx.view.episode_provenance
    return {
        ep.episode_id
        for ep in ctx.episodes
        if ep.episode_id in ck_set
        and (ep.episode_id not in prov_map or prov_map[ep.episode_id].is_direct_witness)
    }


def _format_nested_pov_banner(
    ctx: StepContext,
    *,
    direct_ck_ids: set[str],
    item_plural: str = "events",
    witness_verb: str = "witnessed",
) -> list[str]:
    view = ctx.view
    if not isinstance(view, POVView) or len(view.pov_chain) < 2:
        return []
    lines = [_format_pov_chain_header(view.pov_chain, ctx.entity_names)]
    returned_ck_count = len(direct_ck_ids)
    if returned_ck_count > 0:
        names = [ctx.entity_names.get(eid, eid) for eid in view.pov_chain]
        joined_names = _format_name_list(names)
        if returned_ck_count == len(ctx.episodes):
            lines.append(
                f"Co-presence: {joined_names} were co-present and directly {witness_verb} "
                f"the {item_plural} below together."
            )
        else:
            lines.append(
                f"Co-presence: {joined_names} were co-present and directly {witness_verb} "
                f"the {item_plural} marked `co-present` together."
            )
    return lines


def _format_epistemic_episode_timeline(
    ctx: StepContext,
    *,
    order_by: EpisodeOrdering,
    show_awareness: bool,
    show_ignorant: bool,
    direct_ck_ids: set[str] | None = None,
    step_label: str = "Step",
    step_label_plural: str | None = None,
    gap_unit_singular: str = "event",
    gap_unit_plural: str | None = None,
) -> list[str]:
    """Formats episodes with provenance, co-presence tags, and optional interleaved EpisodeGaps."""
    view = ctx.view if isinstance(ctx.view, POVView) else None
    has_nested_pov = view is not None and len(view.pov_chain) >= 2
    ck_set = set(view.common_knowledge_episode_ids) if view is not None else set()
    prov_map = view.episode_provenance if view is not None else {}
    episode_gaps = view.episode_gaps if view is not None else []
    eff_direct_ck_ids = (
        direct_ck_ids if direct_ck_ids is not None else _direct_common_knowledge_episode_ids(ctx)
    )
    scene_char_ids = _scene_agent_ids(ctx)

    def _format_episode_line(ep: EpisodeRecord) -> str:
        prov = prov_map.get(ep.episode_id)
        if prov is not None and not prov.is_direct_witness:
            by_str = (
                f" by {ctx.entity_names.get(prov.informed_by, prov.informed_by)}"
                if prov.informed_by
                else ""
            )
            shared_str = (
                " | shared briefing"
                if (has_nested_pov and ep.episode_id in ck_set)
                else ""
            )
            source_label = "secondhand" if prov.source == "testimony" else prov.source
            if prov.recap_completeness == "full":
                report_verb = "fully reported"
            elif prov.recap_completeness == "partial":
                report_verb = "partially reported"
            else:
                report_verb = "reported"
            return (
                f"- [{step_label} {ep.step} | {report_verb} at {step_label} {prov.formed_at_step} "
                f"({source_label}{by_str}){shared_str}] {ep.summary}"
            )

        awareness_str = _format_episode_awareness_tags(
            ctx,
            ep.episode_id,
            show_awareness=show_awareness,
            show_ignorant=show_ignorant,
            scene_char_ids=scene_char_ids,
            id_labels=ctx.entity_names,
        )
        co_present_str = (
            " | co-present"
            if (has_nested_pov and ep.episode_id in eff_direct_ck_ids)
            else ""
        )
        loc_label = ctx.entity_names.get(ep.location_id, ep.location_id) if ep.location_id else ""
        loc_str = f" @ {loc_label}" if loc_label else ""
        return (
            f"- [{step_label} {ep.step} | {ep.predicate}{loc_str}"
            f"{awareness_str}{co_present_str}] {ep.summary}"
        )

    ordered_episodes = _order_episodes(ctx.episodes, order_by)
    show_gaps = order_by == "step" and bool(episode_gaps)
    if show_gaps:
        timeline_items: list[tuple[int, int, str]] = []
        for gap in episode_gaps:
            timeline_items.append(
                (
                    gap.start_step,
                    0,
                    _format_episode_gap(
                        gap,
                        step_label=step_label,
                        step_label_plural=step_label_plural,
                        unit_singular=gap_unit_singular,
                        unit_plural=gap_unit_plural,
                    ),
                )
            )
        for idx, ep in enumerate(ordered_episodes):
            timeline_items.append((ep.step, 1 + idx, _format_episode_line(ep)))
        timeline_items.sort(key=lambda item: (item[0], item[1]))
        return [line for _, _, line in timeline_items]
    return [_format_episode_line(ep) for ep in ordered_episodes]


def _format_epistemic_beliefs(
    ctx: StepContext,
    *,
    step_label: str = "Step",
) -> list[str]:
    """Formats omniscient divergent 1st-order beliefs and active higher-order beliefs.

    Returns an empty list when a POV filter is active (preventing omniscient leakage
    into POV-scoped prompts) or when no omniscient beliefs are attached.
    """
    if not isinstance(ctx.view, OmniscientView) or not ctx.view.epistemic_beliefs:
        return []

    names = ctx.entity_names
    ep_steps = {ep.episode_id: ep.step for ep in ctx.episodes}

    def _label(eid: str) -> str:
        return names.get(eid, eid)

    def _format_val(k: str, v: Any) -> str:
        if isinstance(v, str) and (k == "location_id" or k.endswith("_id") or v in names):
            return names.get(v, v)
        return str(v)

    def _format_dict(d: Mapping[str, Any]) -> str:
        return ", ".join(f"{k}={_format_val(k, v)}" for k, v in d.items() if v is not None)

    lines: list[str] = []
    for b in ctx.view.epistemic_beliefs:
        observer_prefix = " believes ".join(_label(eid) for eid in b.observer_chain) + " believes"
        truth_tag = f" [{b.truth_status}]" if b.truth_status in ("false", "stale", "deceived") else ""

        if b.target_type == "episode":
            ep_ref = (
                f"[{step_label} {ep_steps[b.target_key]}]"
                if b.target_key in ep_steps
                else b.target_key
            )
            if isinstance(b.believed_value, str):
                summary = b.believed_value
            elif isinstance(b.believed_value, dict):
                summary = str(b.believed_value.get("summary", b.believed_value))
            else:
                summary = str(b.believed_value)
            lines.append(f'- {observer_prefix} {ep_ref}: "{summary}"{truth_tag}')
            continue

        parsed_edge = (
            parse_edge_subject_key(b.target_key) if b.target_type == "edge" else None
        )
        if parsed_edge is not None:
            target_label = (
                f"{_label(parsed_edge.source_id)} → "
                f"{_label(parsed_edge.target_id)} [{parsed_edge.relation_type}]"
            )
        else:
            target_label = _label(b.target_key)

        if isinstance(b.believed_value, dict) and b.believed_value:
            val_str = _format_dict(b.believed_value)
            actual_str = ""
            if b.belief_order == 1 and isinstance(b.ground_truth_value, dict):
                diff = {
                    k: b.ground_truth_value.get(k)
                    for k in b.believed_value
                    if b.ground_truth_value.get(k) != b.believed_value[k]
                }
                if diff:
                    actual_parts = ", ".join(
                        f"{k}={_format_val(k, v) if v is not None else 'none'}"
                        for k, v in diff.items()
                    )
                    actual_str = f" (actual: {actual_parts})"
            lines.append(f"- {observer_prefix} {target_label}: {val_str}{actual_str}{truth_tag}")
        else:
            lines.append(f"- {observer_prefix} {target_label}: {b.believed_value}{truth_tag}")

    return lines


def _cap_voice_exemplars_per_speaker(
    exemplars: Sequence[VoiceExemplar],
    max_per_speaker: int | None,
) -> list[VoiceExemplar]:
    """Caps voice exemplars per speaker while preserving existing rank order."""
    if max_per_speaker is None:
        return list(exemplars)
    if max_per_speaker <= 0:
        return []
    counts: dict[str, int] = {}
    capped: list[VoiceExemplar] = []
    for ex in exemplars:
        n = counts.get(ex.speaker_id, 0)
        if n < max_per_speaker:
            capped.append(ex)
            counts[ex.speaker_id] = n + 1
    return capped


def _truncate_attr_value(value: Any, max_chars: int | None) -> str:
    """Normalizes whitespace and optionally truncates an attribute value at a word boundary."""
    text = " ".join(str(value).split())
    if max_chars is None or len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return "…"[:max_chars]
    cut = text[: max_chars - 1]
    space_idx = cut.rfind(" ")
    if space_idx > max_chars // 2:
        cut = cut[:space_idx]
    return cut.rstrip(" ,;:-") + "…"


def _render_budgeted_blocks(
    *,
    state_header: str,
    entity_lines: list[str],
    active_edge_lines: list[str],
    bg_header: str,
    bg_lines: list[str],
    ep_header: str,
    ep_lines: list[str],
    voice_header: str,
    voice_lines: list[str],
    empty_text: str,
    max_context_chars: int | None,
    glossary_header: str = "",
    glossary_sections: list[tuple[str | None, list[str]]] | None = None,
) -> tuple[str, int]:
    """Renders prompt sections and trims whole lines in reverse priority order to fit max_context_chars.

    Priority kept longest:
      1. Binding character/state entities
      2. Binding glossary/grouped entities (empty subheadings pruned automatically)
      3. Binding active edges
      4. Voice bank exemplars
      5. Narrative episodes
      6. Off-screen background edges (dropped first)

    Returns ``(rendered_text, dropped_binding_count)``.
    """
    sections = glossary_sections or []

    def _assemble() -> str:
        blocks: list[str] = []
        if entity_lines or active_edge_lines:
            blocks.append("\n".join([state_header, *entity_lines, *active_edge_lines]))
        non_empty_glossary = [(sub, lines) for sub, lines in sections if lines]
        if non_empty_glossary:
            if all(sub is None for sub, _ in non_empty_glossary):
                flat_lines = [line for _, lines in non_empty_glossary for line in lines]
                blocks.append("\n".join([glossary_header, *flat_lines]))
            else:
                parts: list[str] = [glossary_header] if glossary_header else []
                for sub, lines in non_empty_glossary:
                    if sub:
                        parts.append("\n".join([sub, *lines]))
                    else:
                        parts.append("\n".join(lines))
                blocks.append("\n\n".join(parts))
        if bg_lines:
            blocks.append("\n".join([bg_header, *bg_lines]))
        if ep_lines:
            blocks.append("\n".join([ep_header, *ep_lines]))
        if voice_lines:
            blocks.append("\n".join([voice_header, *voice_lines]))
        if not blocks:
            return empty_text
        return "\n\n".join(blocks)

    def _pop_glossary_line() -> bool:
        for _, lines in reversed(sections):
            if lines:
                lines.pop()
                return True
        return False

    rendered = _assemble()
    if max_context_chars is None or len(rendered) <= max_context_chars:
        return rendered, 0

    dropped_binding = 0
    while len(rendered) > max_context_chars:
        if bg_lines:
            bg_lines.pop()
        elif ep_lines:
            ep_lines.pop()
        elif voice_lines:
            voice_lines.pop()
        elif active_edge_lines:
            active_edge_lines.pop()
            dropped_binding += 1
        elif _pop_glossary_line():
            dropped_binding += 1
        elif entity_lines:
            entity_lines.pop()
            dropped_binding += 1
        else:
            rendered = empty_text[:max_context_chars]
            break
        rendered = _assemble()
    return rendered, dropped_binding
