from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...keys import is_masked_entity_id
from ...models import (
    DialogueCandidate,
    EntityRecord,
    StepContext,
    StepDelta,
    VoiceExemplar,
)
from ...voice import VoiceQualityScorer, VoiceTarget, score_voice_candidates_batch
from ..runtime import EngineContext
from ._voice_extraction import _make_gate1_rejector, extract_dialogue_candidates_with_delta


def _build_harvest_entity_index(
    runtime: EngineContext,
    timeline_id: str,
    context: StepContext,
    *,
    speaker_id: str,
    cutoff_step: int,
) -> dict[str, EntityRecord]:
    ent_by_id: dict[str, EntityRecord] = {
        e.entity_id: e
        for e in (*context.entities, *context.related_entities)
        if not (e.is_masked or is_masked_entity_id(e.entity_id))
    }
    if speaker_id not in ent_by_id:
        for e in runtime.store.graph.get_all_entities(timeline_id, cutoff_step):
            ent_by_id.setdefault(e.entity_id, e)
    return ent_by_id


def _overlay_staged_metadata_entities(
    ent_by_id: dict[str, EntityRecord], staged_delta: StepDelta | None
) -> None:
    """Applies staged entity mutations to the metadata lookup (state/canonical/kind only)."""
    if staged_delta is None:
        return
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
                base_attributes={k: v for k, v in ed.base_attributes.items() if v is not None},
                state={k: v for k, v in ed.state.items() if v is not None},
            )
        else:
            raw_state = (
                {**existing.state, **ed.state} if ed.merge_state else dict(ed.state)
            )
            merged_state = {k: v for k, v in raw_state.items() if v is not None}
            ent_by_id[ed.entity_id] = existing.model_copy(
                update={
                    "canonical_name": ed.canonical_name or existing.canonical_name,
                    "kind": ed.kind or existing.kind,
                    "state": merged_state,
                }
            )


def _infer_addressee(
    context: StepContext,
    *,
    speaker_id: str,
    addressee_id: str | None,
    infer_addressee: bool,
) -> str | None:
    if addressee_id is not None or not infer_addressee:
        return addressee_id
    scene_chars = [
        e.entity_id
        for e in context.entities
        if not (e.is_masked or is_masked_entity_id(e.entity_id))
        and e.kind == "character"
        and e.entity_id != speaker_id
    ]
    return scene_chars[0] if len(scene_chars) == 1 else None


def _metadata_target_keys(voice_policy: Any) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (*voice_policy.hard_filter_keys, *(k for k, _ in voice_policy.soft_boost_weights))
        )
    )


def _collect_edge_metadata(
    runtime: EngineContext,
    timeline_id: str,
    *,
    speaker_id: str,
    addressee_id: str | None,
    cutoff_step: int,
    staged_delta: StepDelta | None,
    target_keys: Sequence[str],
) -> dict[str, str]:
    graph = runtime.policy.graph
    meta: dict[str, str] = {}
    if not (graph.has_tier(2) and addressee_id):
        return meta

    edge_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for edge in runtime.store.graph.get_all_edges(timeline_id, cutoff_step):
        if edge.source_id == speaker_id and edge.target_id == addressee_id:
            edge_map[(edge.source_id, edge.target_id, edge.relation_type)] = dict(edge.state)
    if staged_delta is not None:
        for rd in staged_delta.edges:
            if rd.source_id != speaker_id or rd.target_id != addressee_id:
                continue
            key = (rd.source_id, rd.target_id, rd.relation_type)
            if rd.remove:
                edge_map.pop(key, None)
            elif rd.merge and key in edge_map:
                edge_map[key] = {**edge_map[key], **rd.state}
            else:
                edge_map[key] = dict(rd.state)

    for rel_type in graph.edge_layer_order:
        state = edge_map.get((speaker_id, addressee_id, rel_type))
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
    return meta


def _apply_speaker_persona_metadata(
    meta: dict[str, str],
    ent_by_id: Mapping[str, EntityRecord],
    *,
    speaker_id: str,
    graph: Any,
    target_keys: Sequence[str],
) -> None:
    speaker_ent = ent_by_id.get(speaker_id)
    if speaker_ent is None:
        return
    disguise = speaker_ent.state.get(graph.entity_disguise_key)
    if disguise is not None and str(disguise).strip():
        meta[graph.exemplar_persona_key] = str(disguise).strip()
    if "tone" in target_keys and "tone" not in meta:
        mood = speaker_ent.state.get("mood")
        if mood is not None and str(mood).strip():
            meta["tone"] = str(mood).strip()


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
    voice_policy = runtime.policy.voice
    meta: dict[str, str] = {}
    if not speaker_id:
        return addressee_id, meta

    ent_by_id = _build_harvest_entity_index(
        runtime,
        timeline_id,
        context,
        speaker_id=speaker_id,
        cutoff_step=cutoff_step,
    )
    _overlay_staged_metadata_entities(ent_by_id, staged_delta)

    eff_addressee = _infer_addressee(
        context,
        speaker_id=speaker_id,
        addressee_id=addressee_id,
        infer_addressee=infer_addressee,
    )
    target_keys = _metadata_target_keys(voice_policy)

    meta.update(
        _collect_edge_metadata(
            runtime,
            timeline_id,
            speaker_id=speaker_id,
            addressee_id=eff_addressee,
            cutoff_step=cutoff_step,
            staged_delta=staged_delta,
            target_keys=target_keys,
        )
    )
    _apply_speaker_persona_metadata(
        meta,
        ent_by_id,
        speaker_id=speaker_id,
        graph=runtime.policy.graph,
        target_keys=target_keys,
    )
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

    def rank_for_targets(
        self,
        speaker_id: str,
        targets: Sequence[VoiceTarget],
        *,
        at_step: int,
        query_text: str = "",
        persona: str | None = None,
        top_k: int = 3,
    ) -> list[VoiceExemplar]:
        """Read-only dyadic exemplar re-ranking for one speaker at ``at_step``.

        Performs zero database writes and zero LLM calls. This is the only Tier 5
        ranking entry point Layer 3 needs to re-synchronize a speaker's register
        toward specific addressees after intent synthesis.
        """
        graph = self._runtime.policy.graph
        if not graph.has_tier(5) or top_k <= 0 or not targets:
            return []

        candidates = self._runtime.store.voice.get_lineage(
            self._timeline_id, at_step, speaker_id
        )
        if persona:
            persona_candidates = [
                (ex, emb)
                for ex, emb in candidates
                if str(ex.metadata.get(graph.exemplar_persona_key, "")).lower()
                == persona.lower()
            ]
            if persona_candidates:
                candidates = persona_candidates

        return self._runtime.voice_bank.rank_exemplars_for_targets(
            query_text=self._runtime.text.strip(query_text),
            candidates=candidates,
            targets=targets,
            policy=self._runtime.policy.voice,
            top_k=top_k,
        )

    def _filter_eligible_candidates(
        self, candidates: Sequence[DialogueCandidate], require_speaker: bool
    ) -> tuple[list[DialogueCandidate], int]:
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
        return eligible, gate1_rejected

    @staticmethod
    def _merge_extra_metadata(
        meta: dict[str, str], extra_metadata: Mapping[str, str] | None
    ) -> None:
        if not extra_metadata:
            return
        for k, v in extra_metadata.items():
            ks, vs = str(k).strip(), str(v).strip()
            if ks and vs:
                meta[ks] = vs

    def _prepare_scored_candidates(
        self,
        eligible: Sequence[DialogueCandidate],
        *,
        context: StepContext,
        staged_delta: StepDelta | None,
        cutoff_step: int,
        infer_addressee: bool,
        extra_metadata: Mapping[str, str] | None,
    ) -> tuple[list[DialogueCandidate], list[dict[str, str]]]:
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
            self._merge_extra_metadata(meta, extra_metadata)
            scored_cand = (
                cand.model_copy(update={"addressee_id": eff_addressee})
                if eff_addressee != cand.addressee_id
                else cand
            )
            scored_candidates.append(scored_cand)
            base_metadatas.append(meta)
        return scored_candidates, base_metadatas

    def _build_passing_exemplars(
        self,
        scored_candidates: Sequence[DialogueCandidate],
        base_metadatas: Sequence[dict[str, str]],
        score_results: Sequence[Any],
        *,
        step: int,
        effective_min_quality: float,
        extra_metadata: Mapping[str, str] | None,
    ) -> tuple[list[VoiceExemplar], int]:
        gate2_rejected = 0
        passing: list[VoiceExemplar] = []
        for cand, base_meta, score_res in zip(
            scored_candidates, base_metadatas, score_results
        ):
            merged_meta = dict(base_meta)
            merged_meta.update(score_res.metadata_updates)
            self._merge_extra_metadata(merged_meta, extra_metadata)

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
        return passing, gate2_rejected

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

        eligible, gate1_rejected = self._filter_eligible_candidates(
            candidates, require_speaker
        )
        if not eligible:
            return VoiceHarvestResult(
                exemplars=[],
                candidates_extracted=candidates_extracted,
                gate1_rejected=gate1_rejected,
            )

        return self._score_and_build_harvest_result(
            eligible,
            step=step,
            cutoff_step=cutoff_step,
            context=context,
            staged_delta=staged_delta,
            scorer=scorer,
            min_quality=min_quality,
            infer_addressee=infer_addressee,
            extra_metadata=extra_metadata,
            candidates_extracted=candidates_extracted,
            gate1_rejected=gate1_rejected,
        )

    def _score_and_build_harvest_result(
        self,
        eligible: Sequence[DialogueCandidate],
        *,
        step: int,
        cutoff_step: int,
        context: StepContext,
        staged_delta: StepDelta | None,
        scorer: VoiceQualityScorer | None,
        min_quality: float | None,
        infer_addressee: bool,
        extra_metadata: Mapping[str, str] | None,
        candidates_extracted: int,
        gate1_rejected: int,
    ) -> VoiceHarvestResult:
        scored_candidates, base_metadatas = self._prepare_scored_candidates(
            eligible,
            context=context,
            staged_delta=staged_delta,
            cutoff_step=cutoff_step,
            infer_addressee=infer_addressee,
            extra_metadata=extra_metadata,
        )
        active_scorer = scorer or self._runtime.voice_scorer
        score_results = score_voice_candidates_batch(
            active_scorer,
            scored_candidates,
            base_metadatas,
            context=context,
        )
        gate_min = self._runtime.voice_bank.gate.min_quality
        effective_min_quality = gate_min if min_quality is None else float(min_quality)
        passing, gate2_rejected = self._build_passing_exemplars(
            scored_candidates,
            base_metadatas,
            score_results,
            step=step,
            effective_min_quality=effective_min_quality,
            extra_metadata=extra_metadata,
        )
        requires_bypass_gate = any(ex.quality_score < gate_min for ex in passing)
        return VoiceHarvestResult(
            exemplars=passing,
            candidates_extracted=candidates_extracted,
            gate1_rejected=gate1_rejected,
            gate2_rejected=gate2_rejected,
            requires_bypass_gate=requires_bypass_gate,
        )

    def harvest_utterance(
        self,
        text: str,
        *,
        speaker_id: str,
        step: int,
        context: StepContext | None = None,
        addressee_id: str | None = None,
        source_text: str = "",
        staged_delta: StepDelta | None = None,
        scorer: VoiceQualityScorer | None = None,
        min_quality: float | None = None,
        infer_addressee: bool = False,
        extra_metadata: Mapping[str, str] | None = None,
    ) -> VoiceHarvestResult:
        """Runs Gate-1/2 harvesting directly on an already-attributed raw speech utterance."""
        if not self._runtime.policy.graph.has_tier(5) or not text.strip():
            return VoiceHarvestResult(exemplars=[])

        cutoff_step = max(0, step - 1)
        existing_texts = [
            ex.text
            for ex, _ in self._runtime.store.voice.get_lineage(
                self._timeline_id, cutoff_step, speaker_id
            )
        ]
        candidate = self._runtime.voice_bank.gate.evaluate_utterance(
            text,
            speaker_id=speaker_id,
            addressee_id=addressee_id,
            source_text=source_text,
            existing_texts=existing_texts,
            on_rejected=_make_gate1_rejector(self._runtime),
            ignore_patterns=self._runtime.text.ignore_patterns,
            text_normalizer=self._runtime.text.normalizer,
        )
        if candidate is None:
            return VoiceHarvestResult(
                exemplars=[],
                candidates_extracted=1,
                gate1_rejected=1,
            )

        meta_context = context or StepContext(timeline_id=self._timeline_id, step=step)
        return self._score_and_build_harvest_result(
            [candidate],
            step=step,
            cutoff_step=cutoff_step,
            context=meta_context,
            staged_delta=staged_delta,
            scorer=scorer,
            min_quality=min_quality,
            infer_addressee=infer_addressee,
            extra_metadata=extra_metadata,
            candidates_extracted=1,
            gate1_rejected=0,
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
