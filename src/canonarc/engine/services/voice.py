from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...keys import is_masked_entity_id
from ...models import (
    AliasRecord,
    DialogueCandidate,
    EntityRecord,
    StepContext,
    StepDelta,
    VoiceExemplar,
)
from ...voice import VoiceQualityScorer, score_voice_candidates_batch
from ..runtime import EngineContext


def extract_dialogue_candidates_with_delta(
    runtime: EngineContext,
    timeline_id: str,
    text: str,
    *,
    source_text: str = "",
    step: int | None = None,
    prev_text: str = "",
    next_text: str = "",
    lang: str | None = None,
    staged_delta: StepDelta | None = None,
) -> list[DialogueCandidate]:
    tl = timeline_id
    if step is None:
        tl_info = runtime.store.timelines.get(tl)
        cutoff_step = tl_info.head_step if tl_info is not None else 0
    else:
        cutoff_step = step

    active_entities = list(runtime.store.graph.get_all_entities(tl, cutoff_step))
    active_aliases = list(runtime.store.graph.get_all_aliases(tl, cutoff_step))

    if staged_delta is not None and staged_delta.entities:
        ent_by_id = {e.entity_id: e for e in active_entities}
        for ed in staged_delta.entities:
            if ed.remove:
                ent_by_id.pop(ed.entity_id, None)
                continue
            existing = ent_by_id.get(ed.entity_id)
            if existing is None:
                ent_by_id[ed.entity_id] = EntityRecord(
                    entity_id=ed.entity_id,
                    canonical_name=ed.canonical_name or ed.entity_id,
                    kind=ed.kind or "character",
                    base_attributes=dict(ed.base_attributes),
                    state=dict(ed.state),
                )
            else:
                merged_base = {**existing.base_attributes, **ed.base_attributes}
                merged_state = (
                    {**existing.state, **ed.state} if ed.merge_state else dict(ed.state)
                )
                ent_by_id[ed.entity_id] = existing.model_copy(
                    update={
                        "canonical_name": ed.canonical_name or existing.canonical_name,
                        "kind": ed.kind or existing.kind,
                        "base_attributes": merged_base,
                        "state": merged_state,
                    }
                )
            for alias_item in ed.add_aliases:
                if isinstance(alias_item, AliasRecord):
                    active_aliases.append(alias_item)
                elif isinstance(alias_item, str) and alias_item.strip():
                    active_aliases.append(
                        AliasRecord(alias=alias_item.strip(), entity_id=ed.entity_id)
                    )
        active_entities = list(ent_by_id.values())

    speaker_entities = [
        e for e in active_entities if e.kind not in ("location", "artifact", "item", "term")
    ]
    speaker_entity_ids = {e.entity_id for e in speaker_entities}
    speaker_aliases = [
        a for a in active_aliases if not speaker_entity_ids or a.entity_id in speaker_entity_ids
    ]

    def _resolve_in_segment(segment: str) -> tuple[str | None, str | None, str | None]:
        mentions = runtime.text.resolve_mentions(
            text=segment,
            explicit_mentions=(),
            entities=speaker_entities,
            aliases=speaker_aliases,
            lang=lang,
        )
        if not mentions:
            return None, None, None
        seg_lower = segment.lower()
        ordered = sorted(
            mentions,
            key=lambda m: (
                idx if (idx := seg_lower.find(m.surface_text.lower())) != -1 else len(seg_lower)
            ),
        )
        speaker_id = ordered[0].entity_id
        speaker_surface = ordered[0].surface_text
        addressee_id = next(
            (m.entity_id for m in ordered[1:] if m.entity_id != speaker_id),
            None,
        )
        return speaker_id, addressee_id, speaker_surface

    def _resolve_speaker(
        before_win: str, after_win: str
    ) -> tuple[str | None, str | None, str | None]:
        if not speaker_entities and not speaker_aliases:
            return None, None, None
        if before_win:
            immediate_clause = re.split(r"[.!?]\s+", before_win.strip())[-1]
            if immediate_clause and immediate_clause != before_win.strip():
                spk, addr, surf = _resolve_in_segment(immediate_clause)
                if spk is not None:
                    return spk, addr, surf
            spk, addr, surf = _resolve_in_segment(before_win)
            if spk is not None:
                return spk, addr, surf
        if after_win:
            spk, addr, surf = _resolve_in_segment(after_win)
            if spk is not None:
                return spk, addr, surf
        return None, None, None

    def _on_gate1_rejected(span: str, reason: str, meta: dict[str, Any]) -> None:
        for hook in runtime.hooks:
            hook.on_gate_rejected("gate1", span, reason, meta)

    return runtime.voice_bank.gate.extract_candidates(
        text,
        source_text=source_text,
        prev_text=prev_text,
        next_text=next_text,
        speaker_resolver=_resolve_speaker,
        on_rejected=_on_gate1_rejected if runtime.hooks else None,
        ignore_patterns=runtime.text.ignore_patterns,
        text_normalizer=runtime.text.normalizer,
    )


def resolve_harvest_metadata(
    runtime: EngineContext,
    timeline_id: str,
    *,
    speaker_id: str | None,
    addressee_id: str | None,
    context: StepContext,
    staged_delta: StepDelta | None,
    cutoff_step: int,
    infer_addressee: bool = True,
) -> tuple[str | None, dict[str, str]]:
    """Resolves dyadic edge metadata (register/tone) and speaker persona with staged-delta overlay."""
    graph = runtime.policy.graph
    voice_policy = runtime.policy.voice
    meta: dict[str, str] = {}
    if not speaker_id:
        return addressee_id, meta

    ent_by_id: dict[str, EntityRecord] = {
        e.entity_id: e
        for e in (*context.entities, *context.related_entities)
        if not (e.is_masked or is_masked_entity_id(e.entity_id))
    }
    if speaker_id not in ent_by_id:
        for e in runtime.store.graph.get_all_entities(timeline_id, cutoff_step):
            ent_by_id.setdefault(e.entity_id, e)

    if staged_delta is not None:
        for ed in staged_delta.entities:
            if ed.remove:
                ent_by_id.pop(ed.entity_id, None)
                continue
            existing = ent_by_id.get(ed.entity_id)
            if existing is None:
                ent_by_id[ed.entity_id] = EntityRecord(
                    entity_id=ed.entity_id,
                    canonical_name=ed.canonical_name or ed.entity_id,
                    kind=ed.kind or "character",
                    base_attributes=dict(ed.base_attributes),
                    state=dict(ed.state),
                )
            else:
                merged_state = (
                    {**existing.state, **ed.state} if ed.merge_state else dict(ed.state)
                )
                ent_by_id[ed.entity_id] = existing.model_copy(
                    update={
                        "canonical_name": ed.canonical_name or existing.canonical_name,
                        "kind": ed.kind or existing.kind,
                        "state": merged_state,
                    }
                )

    eff_addressee = addressee_id
    if eff_addressee is None and infer_addressee:
        scene_chars = [
            e.entity_id
            for e in context.entities
            if not (e.is_masked or is_masked_entity_id(e.entity_id))
            and e.kind == "character"
            and e.entity_id != speaker_id
        ]
        if len(scene_chars) == 1:
            eff_addressee = scene_chars[0]

    target_keys = tuple(
        dict.fromkeys((*voice_policy.hard_filter_keys, *(k for k, _ in voice_policy.soft_boost_weights)))
    )

    if graph.has_tier(2) and eff_addressee:
        edge_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        for edge in runtime.store.graph.get_all_edges(timeline_id, cutoff_step):
            if edge.source_id == speaker_id and edge.target_id == eff_addressee:
                edge_map[(edge.source_id, edge.target_id, edge.relation_type)] = dict(edge.state)
        if staged_delta is not None:
            for rd in staged_delta.edges:
                if rd.source_id != speaker_id or rd.target_id != eff_addressee:
                    continue
                key = (rd.source_id, rd.target_id, rd.relation_type)
                if rd.remove:
                    edge_map.pop(key, None)
                elif rd.merge and key in edge_map:
                    edge_map[key] = {**edge_map[key], **rd.state}
                else:
                    edge_map[key] = dict(rd.state)

        for rel_type in graph.edge_layer_order:
            state = edge_map.get((speaker_id, eff_addressee, rel_type))
            if not state:
                continue
            for k in target_keys:
                val = state.get(k)
                if val is not None and str(val).strip():
                    meta[k] = str(val).strip()

        for (_, _, rel_type), state in edge_map.items():
            if rel_type in graph.edge_layer_order:
                continue
            for k in target_keys:
                if k not in meta:
                    val = state.get(k)
                    if val is not None and str(val).strip():
                        meta[k] = str(val).strip()

    speaker_ent = ent_by_id.get(speaker_id)
    if speaker_ent is not None:
        disguise = speaker_ent.state.get(graph.entity_disguise_key)
        if disguise is not None and str(disguise).strip():
            meta[graph.exemplar_persona_key] = str(disguise).strip()
        if "tone" in target_keys and "tone" not in meta:
            mood = speaker_ent.state.get("mood")
            if mood is not None and str(mood).strip():
                meta["tone"] = str(mood).strip()

    return eff_addressee, meta


@dataclass(frozen=True)
class VoiceHarvestResult:
    """Outcome of Gate 1/2 dialogue harvesting for one text span."""

    exemplars: list[VoiceExemplar]
    candidates_extracted: int = 0
    gate1_rejected: int = 0
    gate2_rejected: int = 0
    requires_bypass_gate: bool = False


class VoiceService:
    """Timeline-bound Tier 5 dialogue candidate extraction, harvesting, and exemplar indexing."""

    def __init__(self, runtime: EngineContext, timeline_id: str) -> None:
        self._runtime = runtime
        self._timeline_id = timeline_id

    def extract_candidates(
        self,
        text: str,
        *,
        source_text: str = "",
        step: int | None = None,
        prev_text: str = "",
        next_text: str = "",
        lang: str | None = None,
        staged_delta: StepDelta | None = None,
    ) -> list[DialogueCandidate]:
        return extract_dialogue_candidates_with_delta(
            self._runtime,
            self._timeline_id,
            text,
            source_text=source_text,
            step=step,
            prev_text=prev_text,
            next_text=next_text,
            lang=lang,
            staged_delta=staged_delta,
        )

    def resolve_harvest_metadata(
        self,
        *,
        speaker_id: str | None,
        addressee_id: str | None,
        context: StepContext,
        staged_delta: StepDelta | None,
        cutoff_step: int,
        infer_addressee: bool = True,
    ) -> tuple[str | None, dict[str, str]]:
        return resolve_harvest_metadata(
            self._runtime,
            self._timeline_id,
            speaker_id=speaker_id,
            addressee_id=addressee_id,
            context=context,
            staged_delta=staged_delta,
            cutoff_step=cutoff_step,
            infer_addressee=infer_addressee,
        )

    def harvest(
        self,
        text: str,
        *,
        step: int,
        context: StepContext,
        source_text: str = "",
        lang: str | None = None,
        prev_text: str = "",
        next_text: str = "",
        staged_delta: StepDelta | None = None,
        scorer: VoiceQualityScorer | None = None,
        min_quality: float | None = None,
        require_speaker: bool = True,
        infer_addressee: bool = True,
        extra_metadata: Mapping[str, str] | None = None,
    ) -> VoiceHarvestResult:
        """Runs Gate-1 extraction, dyadic metadata resolution, and Gate-2 batch scoring."""
        if not self._runtime.policy.graph.has_tier(5) or not text.strip():
            return VoiceHarvestResult(exemplars=[])

        cutoff_step = max(0, step - 1)
        candidates = self.extract_candidates(
            text,
            source_text=source_text,
            step=cutoff_step,
            prev_text=prev_text,
            next_text=next_text,
            lang=lang,
            staged_delta=staged_delta,
        )
        candidates_extracted = len(candidates)
        if not candidates:
            return VoiceHarvestResult(exemplars=[], candidates_extracted=0)

        gate1_rejected = 0
        eligible: list[DialogueCandidate] = []
        for cand in candidates:
            if require_speaker and not cand.speaker_id:
                gate1_rejected += 1
                for hook in self._runtime.hooks:
                    hook.on_gate_rejected(
                        "gate1",
                        cand.text,
                        "unresolved_speaker",
                        {"candidate_id": cand.candidate_id},
                    )
                continue
            eligible.append(cand)
        if not eligible:
            return VoiceHarvestResult(
                exemplars=[],
                candidates_extracted=candidates_extracted,
                gate1_rejected=gate1_rejected,
            )

        scored_candidates: list[DialogueCandidate] = []
        base_metadatas: list[dict[str, str]] = []
        for cand in eligible:
            eff_addressee, meta = self.resolve_harvest_metadata(
                speaker_id=cand.speaker_id,
                addressee_id=cand.addressee_id,
                context=context,
                staged_delta=staged_delta,
                cutoff_step=cutoff_step,
                infer_addressee=infer_addressee,
            )
            if extra_metadata:
                for k, v in extra_metadata.items():
                    ks, vs = str(k).strip(), str(v).strip()
                    if ks and vs:
                        meta[ks] = vs
            scored_cand = (
                cand.model_copy(update={"addressee_id": eff_addressee})
                if eff_addressee != cand.addressee_id
                else cand
            )
            scored_candidates.append(scored_cand)
            base_metadatas.append(meta)

        active_scorer = scorer or self._runtime.voice_scorer
        score_results = score_voice_candidates_batch(
            active_scorer,
            scored_candidates,
            base_metadatas,
            context=context,
        )

        gate_min = self._runtime.voice_bank.gate.min_quality
        effective_min_quality = gate_min if min_quality is None else float(min_quality)

        gate2_rejected = 0
        passing: list[VoiceExemplar] = []
        for cand, base_meta, score_res in zip(
            scored_candidates, base_metadatas, score_results
        ):
            merged_meta = dict(base_meta)
            merged_meta.update(score_res.metadata_updates)
            if extra_metadata:
                for k, v in extra_metadata.items():
                    ks, vs = str(k).strip(), str(v).strip()
                    if ks and vs:
                        merged_meta[ks] = vs

            if not cand.speaker_id:
                continue
            exemplar = cand.to_voice_exemplar(
                step=step,
                speaker_id=cand.speaker_id,
                addressee_id=cand.addressee_id,
                metadata=merged_meta,
                quality_score=score_res.score,
                timeline_id=self._timeline_id,
            )
            if exemplar.quality_score < effective_min_quality:
                gate2_rejected += 1
                reason_suffix = f" ({score_res.reason})" if score_res.reason else ""
                for hook in self._runtime.hooks:
                    hook.on_gate_rejected(
                        "gate2",
                        exemplar.text,
                        f"quality_score {exemplar.quality_score} < {effective_min_quality}{reason_suffix}",
                        {
                            "speaker_id": exemplar.speaker_id,
                            "addressee_id": exemplar.addressee_id,
                            "quality_score": exemplar.quality_score,
                            "threshold": effective_min_quality,
                            "reason": score_res.reason,
                        },
                    )
                continue
            passing.append(exemplar)

        requires_bypass_gate = any(ex.quality_score < gate_min for ex in passing)
        return VoiceHarvestResult(
            exemplars=passing,
            candidates_extracted=candidates_extracted,
            gate1_rejected=gate1_rejected,
            gate2_rejected=gate2_rejected,
            requires_bypass_gate=requires_bypass_gate,
        )

    def index(
        self,
        step: int,
        exemplars: Sequence[VoiceExemplar],
        *,
        bypass_gate: bool = False,
    ) -> list[VoiceExemplar]:
        if not exemplars or not self._runtime.policy.graph.has_tier(5):
            return []
        from ..pipeline import StepCommitBatch, WritePipeline

        result = WritePipeline.execute(
            self._runtime,
            self._timeline_id,
            step,
            StepCommitBatch(
                exemplars=tuple(exemplars),
                bypass_gate=bypass_gate,
                record_checkpoint=False,
            ),
        )
        return list(result.exemplars)


__all__ = [
    "VoiceHarvestResult",
    "VoiceService",
    "extract_dialogue_candidates_with_delta",
    "resolve_harvest_metadata",
]
