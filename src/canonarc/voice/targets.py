from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..models import DirectedEdgeRecord, ResolvedMention
from ..policy import GraphPolicy, VoicePolicy


@dataclass(frozen=True, slots=True)
class VoiceTarget:
    """Typed dyadic addressee & register/tone constraints for Tier 5 exemplar ranking."""

    addressee_id: str | None = None
    constraints: Mapping[str, str] = field(default_factory=dict)


def resolve_speaker_voice_targets(
    *,
    real_speaker_id: str,
    is_masked_speaker: bool,
    edges: Sequence[DirectedEdgeRecord],
    in_scene_ids: set[str],
    resolved_mentions: Sequence[ResolvedMention],
    text: str,
    graph: GraphPolicy | None = None,
    voice: VoicePolicy | None = None,
    voice_constraints: dict[str, str] | None = None,
) -> list[VoiceTarget]:
    """Resolves ordered typed dyadic voice targets for a speaker."""
    eff_graph = graph or GraphPolicy()
    eff_voice = voice or VoicePolicy()
    extra_constraints = {
        k: str(v) for k, v in (voice_constraints or {}).items() if str(v).strip()
    }
    outgoing = [
        e
        for e in edges
        if e.source_id == real_speaker_id
        and (not is_masked_speaker or e.relation_type == eff_graph.facade_relation)
    ]
    if not outgoing:
        return [VoiceTarget(addressee_id=None, constraints=dict(extra_constraints))]

    in_scene_edges = [
        e
        for e in outgoing
        if e.target_id in in_scene_ids and e.target_id != real_speaker_id
    ]
    active_pool = in_scene_edges if in_scene_edges else outgoing

    layer_ranks = {rel: idx + 1 for idx, rel in enumerate(eff_graph.edge_layer_order)}

    def _layer_rank(rel_type: str) -> int:
        return layer_ranks.get(rel_type, 0)

    by_target: dict[str, list[DirectedEdgeRecord]] = {}
    for edge in active_pool:
        by_target.setdefault(edge.target_id, []).append(edge)

    text_lower = text.lower()
    mention_pos: dict[str, int] = {}
    for idx, m in enumerate(resolved_mentions):
        if m.entity_id in mention_pos:
            continue
        pos = text_lower.find(m.surface_text.lower()) if text_lower else -1
        mention_pos[m.entity_id] = pos if pos >= 0 else (1_000_000 + idx)

    constraint_keys = set(eff_voice.hard_filter_keys) | {k for k, _ in eff_voice.soft_boost_weights}
    resolved_targets: list[tuple[tuple[int, int, str], VoiceTarget]] = []
    for target_id, target_edges in by_target.items():
        target_edges_sorted = sorted(
            target_edges,
            key=lambda e: (_layer_rank(e.relation_type), e.valid_from_step),
        )
        merged_constraints: dict[str, str] = {}
        max_step = 0
        for e in target_edges_sorted:
            for ck in constraint_keys:
                if e.state.get(ck):
                    merged_constraints[ck] = str(e.state[ck])
            max_step = max(max_step, e.valid_from_step)
        if extra_constraints:
            merged_constraints.update(extra_constraints)

        sort_key = (mention_pos.get(target_id, 2_000_000), -max_step, target_id)
        resolved_targets.append(
            (sort_key, VoiceTarget(addressee_id=target_id, constraints=merged_constraints))
        )

    resolved_targets.sort(key=lambda item: item[0])
    return [target for _, target in resolved_targets]


__all__ = ["VoiceTarget", "resolve_speaker_voice_targets"]
