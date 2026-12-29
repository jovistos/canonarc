"""Deterministic post-synthesis context projection (Layer 3)."""

from __future__ import annotations

from collections.abc import Sequence

from ...engine.timeline import Timeline
from ...models import EpisodeRecord, SituatedIntent, StepContext, VoiceExemplar
from ...voice import VoiceTarget
from .digest import find_context_entity


def _collect_causal_pin_ids(ctx: StepContext, focal_entity_id: str) -> set[str]:
    pins: set[str] = set()
    focal = find_context_entity(ctx, focal_entity_id)
    if focal is not None and focal.caused_by_episode_id:
        pins.add(focal.caused_by_episode_id)
    for edge in ctx.active_edges:
        if edge.source_id == focal_entity_id and edge.caused_by_episode_id:
            pins.add(edge.caused_by_episode_id)
    return pins


def _prune_episodes(
    ctx: StepContext,
    intent: SituatedIntent,
    *,
    keep_causal_pins: bool,
) -> list[EpisodeRecord]:
    relevant_ids = list(dict.fromkeys(intent.relevant_episode_ids))
    pins = (
        _collect_causal_pin_ids(ctx, intent.focal_entity_id)
        if keep_causal_pins
        else set()
    )
    if not relevant_ids:
        if intent.stance_mode == "direct":
            return list(ctx.episodes)
        keep_ids = pins
    else:
        keep_ids = set(relevant_ids) | pins
    return [ep for ep in ctx.episodes if ep.episode_id in keep_ids]


def _replace_focal_voice_exemplars(
    ctx: StepContext,
    focal_exemplars: Sequence[VoiceExemplar],
    *,
    focal_entity_id: str,
) -> list[VoiceExemplar]:
    if not focal_exemplars:
        return list(ctx.voice_exemplars)
    replaced: list[VoiceExemplar] = []
    inserted = False
    for exemplar in ctx.voice_exemplars:
        if exemplar.speaker_id == focal_entity_id:
            if not inserted:
                replaced.extend(focal_exemplars)
                inserted = True
            continue
        replaced.append(exemplar)
    if not inserted:
        replaced.extend(focal_exemplars)
    return replaced


def _resolve_focal_persona(
    timeline: Timeline,
    ctx: StepContext,
    focal_entity_id: str,
) -> str | None:
    focal = find_context_entity(ctx, focal_entity_id)
    if focal is None:
        return None
    disguise_key = timeline.policy.graph.entity_disguise_key
    disguise = focal.state.get(disguise_key)
    if isinstance(disguise, str) and disguise.strip():
        return disguise.strip()
    if focal.disguised_as and focal.disguised_as.strip():
        return focal.disguised_as.strip()
    return None


def apply_intent_to_context(
    timeline: Timeline,
    ctx: StepContext,
    intent: SituatedIntent,
    *,
    query_text: str = "",
    prune_episodes: bool = True,
    keep_causal_pins: bool = True,
    rerank_voice: bool = True,
    top_k_voice: int | None = None,
    cutoff_step: int | None = None,
) -> StepContext:
    """Projects an intent onto a copy of ``ctx`` (pure, non-mutating)."""
    episodes = (
        _prune_episodes(ctx, intent, keep_causal_pins=keep_causal_pins)
        if prune_episodes
        else list(ctx.episodes)
    )

    voice_exemplars = list(ctx.voice_exemplars)
    if rerank_voice and intent.voice_overrides:
        targets = [
            VoiceTarget(
                addressee_id=override.addressee_id,
                constraints=dict(override.constraints),
            )
            for override in intent.voice_overrides
        ]
        eff_top_k = top_k_voice if top_k_voice is not None else 3
        eff_at_step = cutoff_step if cutoff_step is not None else max(0, ctx.step - 1)
        focal_exemplars = timeline.voice.rank_for_targets(
            intent.focal_entity_id,
            targets,
            at_step=eff_at_step,
            query_text=query_text,
            persona=_resolve_focal_persona(timeline, ctx, intent.focal_entity_id),
            top_k=eff_top_k,
        )
        voice_exemplars = _replace_focal_voice_exemplars(
            ctx,
            focal_exemplars,
            focal_entity_id=intent.focal_entity_id,
        )

    return ctx.model_copy(
        update={"episodes": episodes, "voice_exemplars": voice_exemplars}
    )


__all__ = ["apply_intent_to_context"]
