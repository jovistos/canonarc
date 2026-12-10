"""Layer 3 situated intent compilation, LLM synthesis, and context projection.

The deterministic digest compiler is pure and POV-safe: it only reads a
``StepContext`` plus the timeline's epistemic service. The LLM synthesizer owns
prompt rendering and reuses any ``JsonCompletionClient``. ``apply_intent_to_context``
projects an intent back onto a *copy* of the retrieved context, so retries, rejected
drafts, and counterfactual branching never mutate timeline state.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from ..engine.timeline import Timeline
from ..extractors import (
    JsonCompletionClient,
    TokenUsage,
    _coerce_usage,
    record_usage,
    resolve_client_model,
    suppress_usage_recording,
    validate_json_completion_client,
)
from ..json_utils import strip_json_fences
from ..keys import is_masked_entity_id, parse_edge_subject_key
from ..models import (
    BystanderEpistemicCue,
    DirectedEdgeRecord,
    EpisodeRecord,
    FacadeDivergenceCue,
    OmniscientView,
    POVView,
    ProjectedEntity,
    SituatedDigest,
    SituatedIntent,
    StateTrajectoryCue,
    StepContext,
    VoiceExemplar,
)

IntentSynthesisMode = Literal["auto", "always", "deterministic"]

_DIVERGENT_GAP_KINDS = frozenset({"stale", "false", "deceived", "divergent"})
_AGENT_KINDS = frozenset({"character", "agent"})


@runtime_checkable
class IntentSynthesizer(Protocol):
    """Protocol for any component that turns a situated digest into an intent."""

    def synthesize(
        self,
        ctx: StepContext,
        digest: SituatedDigest,
        *,
        stimulus: str = "",
    ) -> SituatedIntent: ...


# ---------------------------------------------------------------------------
# 3.1 Deterministic digest compiler
# ---------------------------------------------------------------------------


def _resolve_focal_entity_id(
    ctx: StepContext,
    focal_entity_id: str | None,
    *,
    allow_omniscient: bool,
) -> str:
    view = ctx.view
    if isinstance(view, OmniscientView) and not allow_omniscient:
        raise ValueError(
            "build_situated_digest() requires a POV-projected StepContext with an "
            "identifiable focal observer; got an unfiltered OmniscientView. Pass a "
            "POVSpec to retrieve_context() or explicitly set allow_omniscient=True."
        )

    if focal_entity_id and focal_entity_id.strip():
        return focal_entity_id.strip()

    if isinstance(view, POVView):
        if view.pov_chain:
            return view.pov_chain[0]
        if len(view.pov_entity_ids) == 1:
            return view.pov_entity_ids[0]
        raise ValueError(
            "Cannot infer a focal observer from a multi-observer POVView; "
            "pass focal_entity_id explicitly."
        )

    if isinstance(view, OmniscientView):
        raise ValueError(
            "An omniscient context has no identifiable focal observer; pass "
            "focal_entity_id explicitly when allow_omniscient=True."
        )

    raise ValueError(
        f"Cannot infer a focal observer from context view {type(view).__name__}; "
        "pass focal_entity_id explicitly."
    )


def _find_entity(
    ctx: StepContext, entity_id: str
) -> ProjectedEntity | None:
    for entity in (*ctx.entities, *ctx.related_entities):
        if entity.entity_id == entity_id:
            return entity
    return None


def _changed_state_shifts(
    prior_state: Mapping[str, Any] | None,
    current_state: Mapping[str, Any],
) -> dict[str, tuple[Any, Any]]:
    prior = dict(prior_state or {})
    current = dict(current_state or {})
    shifts: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(prior) | set(current)):
        prior_value = prior.get(key)
        current_value = current.get(key)
        if prior_value == current_value:
            continue
        if prior_value is None and current_value is None:
            continue
        shifts[key] = (prior_value, current_value)
    return shifts


def _edge_subject_key(edge: DirectedEdgeRecord) -> str:
    return f"{edge.source_id}->{edge.target_id}:{edge.relation_type}"


def _collect_trajectories(
    focal: ProjectedEntity | None,
    focal_entity_id: str,
    edges: Sequence[DirectedEdgeRecord],
    summary_by_episode_id: Mapping[str, str],
) -> list[StateTrajectoryCue]:
    trajectories: list[StateTrajectoryCue] = []
    if focal is not None and focal.prior_state is not None:
        shifts = _changed_state_shifts(focal.prior_state, focal.state)
        if shifts:
            episode_id = focal.caused_by_episode_id
            trajectories.append(
                StateTrajectoryCue(
                    subject_key=focal_entity_id,
                    shifts=shifts,
                    prior_step=focal.prior_step,
                    caused_by_episode_id=episode_id,
                    caused_by_summary=(
                        summary_by_episode_id.get(episode_id) if episode_id else None
                    ),
                    reason=focal.reason,
                )
            )

    for edge in edges:
        if edge.source_id != focal_entity_id:
            continue
        if edge.prior_state is None:
            continue
        shifts = _changed_state_shifts(edge.prior_state, edge.state)
        if not shifts:
            continue
        episode_id = edge.caused_by_episode_id
        trajectories.append(
            StateTrajectoryCue(
                subject_key=_edge_subject_key(edge),
                shifts=shifts,
                prior_step=edge.prior_step,
                caused_by_episode_id=episode_id,
                caused_by_summary=(
                    summary_by_episode_id.get(episode_id) if episode_id else None
                ),
                reason=edge.reason,
            )
        )
    return trajectories


def _collect_facade_divergences(
    focal_entity_id: str,
    edges: Sequence[DirectedEdgeRecord],
    *,
    facade_relation: str,
    edge_layer_order: Sequence[str],
) -> list[FacadeDivergenceCue]:
    inner_relations = [
        relation
        for relation in edge_layer_order
        if relation and relation != facade_relation
    ]
    by_target: dict[str, list[DirectedEdgeRecord]] = {}
    for edge in edges:
        if edge.source_id == focal_entity_id:
            by_target.setdefault(edge.target_id, []).append(edge)

    cues: list[FacadeDivergenceCue] = []
    for target_id, target_edges in by_target.items():
        facade_edge = next(
            (e for e in target_edges if e.relation_type == facade_relation), None
        )
        if facade_edge is None:
            continue
        layered_inner_edges = [
            e for e in target_edges if e.relation_type in inner_relations
        ]
        inner_edge = next(
            (e for e in layered_inner_edges if e.relation_type == "stance"), None
        )
        if inner_edge is None and layered_inner_edges:
            inner_edge = layered_inner_edges[0]
        if inner_edge is None:
            continue
        inner_state = dict(inner_edge.state)
        outer_state = dict(facade_edge.state)
        if inner_state == outer_state:
            continue
        cues.append(
            FacadeDivergenceCue(
                target_id=target_id,
                inner_stance=inner_state,
                outer_facade=outer_state,
            )
        )
    return cues


def _effective_bystander_cutoff(ctx: StepContext, cutoff_step: int | None) -> int:
    if cutoff_step is not None:
        return cutoff_step
    if any(ep.step == ctx.step for ep in ctx.episodes):
        return ctx.step
    return max(0, ctx.step - 1)


def _gap_touches_scene(
    target_type: str,
    target_key: str,
    *,
    retrieved_episode_ids: set[str],
    scene_entity_ids: set[str],
) -> bool:
    if target_type == "episode":
        return target_key in retrieved_episode_ids
    if target_type == "entity":
        return target_key in scene_entity_ids
    if target_type == "edge":
        parsed = parse_edge_subject_key(target_key)
        if parsed is None:
            return False
        return (
            parsed.source_id in scene_entity_ids
            or parsed.target_id in scene_entity_ids
        )
    return False


def _collect_bystander_cues(
    timeline: Timeline,
    ctx: StepContext,
    *,
    focal_entity_id: str,
    focal: ProjectedEntity | None,
    cutoff_step: int | None,
) -> list[BystanderEpistemicCue]:
    graph = timeline.policy.graph
    if not graph.has_tier(6):
        return []

    focal_location_id = (
        focal.state.get("location_id") if focal is not None else None
    )
    retrieved_episode_ids = {ep.episode_id for ep in ctx.episodes}
    scene_entity_ids = {focal_entity_id} | {e.entity_id for e in ctx.entities}

    cues: list[BystanderEpistemicCue] = []
    for bystander in ctx.entities:
        if bystander.entity_id == focal_entity_id:
            continue
        if bystander.kind not in _AGENT_KINDS:
            continue
        if focal_location_id is not None:
            bystander_location_id = bystander.state.get("location_id")
            if bystander_location_id not in (None, focal_location_id):
                continue
        # Disguised/masked observers are never unmasked or diffed by their real ID.
        if bystander.is_masked or is_masked_entity_id(bystander.entity_id):
            continue

        report = timeline.epistemics.diff(
            focal_entity_id,
            bystander.entity_id,
            at_step=_effective_bystander_cutoff(ctx, cutoff_step),
            perspective="subjective",
        )
        unshared_episode_ids: list[str] = []
        divergent_targets: list[str] = []
        for gap in report.gaps:
            if not _gap_touches_scene(
                gap.target_type,
                gap.target_key,
                retrieved_episode_ids=retrieved_episode_ids,
                scene_entity_ids=scene_entity_ids,
            ):
                continue
            if (
                gap.gap_kind == "missing"
                and gap.observer_a_belief is not None
                and gap.target_type == "episode"
            ):
                if gap.target_key not in unshared_episode_ids:
                    unshared_episode_ids.append(gap.target_key)
            elif gap.gap_kind in _DIVERGENT_GAP_KINDS:
                label = f"{gap.target_type}:{gap.target_key}"
                if label not in divergent_targets:
                    divergent_targets.append(label)
        if unshared_episode_ids or divergent_targets:
            cues.append(
                BystanderEpistemicCue(
                    bystander_id=bystander.entity_id,
                    unshared_episode_ids=unshared_episode_ids,
                    divergent_targets=divergent_targets,
                )
            )
    return cues


def _collect_co_present_ids(
    ctx: StepContext,
    *,
    focal_entity_id: str,
    focal: ProjectedEntity | None,
) -> list[str]:
    focal_location_id = (
        focal.state.get("location_id") if focal is not None else None
    )
    co_present: list[str] = []
    for entity in ctx.entities:
        if entity.entity_id == focal_entity_id:
            continue
        if entity.kind not in _AGENT_KINDS:
            continue
        if focal_location_id is not None:
            entity_location_id = entity.state.get("location_id")
            if entity_location_id not in (None, focal_location_id):
                continue
        if entity.entity_id not in co_present:
            co_present.append(entity.entity_id)
    return co_present


def build_situated_digest(
    timeline: Timeline,
    ctx: StepContext,
    *,
    focal_entity_id: str | None = None,
    cutoff_step: int | None = None,
    include_bystander_diffs: bool = True,
    allow_omniscient: bool = False,
) -> SituatedDigest:
    """Deterministically compiles a POV-safe situated digest (<1 ms, zero LLM)."""
    resolved_focal_id = _resolve_focal_entity_id(
        ctx, focal_entity_id, allow_omniscient=allow_omniscient
    )
    focal = _find_entity(ctx, resolved_focal_id)
    private_state = dict(focal.private_state) if focal is not None else {}
    co_present_ids = _collect_co_present_ids(
        ctx, focal_entity_id=resolved_focal_id, focal=focal
    )
    summary_by_episode_id = {ep.episode_id: ep.summary for ep in ctx.episodes}
    trajectories = _collect_trajectories(
        focal,
        resolved_focal_id,
        ctx.active_edges,
        summary_by_episode_id,
    )
    facade_divergences = _collect_facade_divergences(
        resolved_focal_id,
        ctx.active_edges,
        facade_relation=timeline.policy.graph.facade_relation,
        edge_layer_order=timeline.policy.graph.edge_layer_order,
    )
    bystander_cues = (
        _collect_bystander_cues(
            timeline,
            ctx,
            focal_entity_id=resolved_focal_id,
            focal=focal,
            cutoff_step=cutoff_step,
        )
        if include_bystander_diffs
        else []
    )
    unobserved_gap_count = (
        len(ctx.view.episode_gaps) if isinstance(ctx.view, POVView) else 0
    )
    return SituatedDigest(
        focal_entity_id=resolved_focal_id,
        step=ctx.step,
        co_present_ids=co_present_ids,
        private_state=private_state,
        trajectories=trajectories,
        facade_divergences=facade_divergences,
        bystander_cues=bystander_cues,
        unobserved_gap_count=unobserved_gap_count,
    )


# ---------------------------------------------------------------------------
# 3.2 LLM intent synthesis
# ---------------------------------------------------------------------------

_INTENT_SYNTHESIS_SYSTEM_PROMPT = (
    "You are a precise narrative intent synthesizer for a single focal character. "
    "Given that character's private state, causal state shifts, facade splits, and "
    "subjective beliefs about what co-present bystanders do and do not know, infer "
    "the character's behavioral stance for the incoming turn.\n"
    "Rules:\n"
    "1. Use ONLY the provided evidence. Never invent events, motives, secrets, or "
    "hidden hostility that the state does not support.\n"
    "2. If the stimulus is routine and no active tension, secrecy, or facade conflict "
    "applies, set stance_mode='direct', active_tensions=[], and "
    "must_conceal_or_avoid=[]. Never invent hidden hostility or subtext unsupported "
    "by the provided state.\n"
    "3. Express behavioral_goals as concise tactical/emotional directives, never "
    "quoted dialogue lines.\n"
    "4. relevant_episode_ids may only contain episode IDs listed in the prompt.\n"
    "5. voice_overrides carry dyadic register/tone constraints (e.g. register='Vi', "
    "tone='cold') and must be deduplicated by addressee_id.\n"
    "6. Return ONLY a valid JSON object with schema:\n"
    '{"focal_entity_id": "<id>", "stance_mode": '
    '"direct|guarded|deflecting|concealing|confrontational", '
    '"appraisal": "<short first-person appraisal>", "active_tensions": ["..."], '
    '"relevant_episode_ids": ["<episode_id>", ...], "behavioral_goals": ["..."], '
    '"must_conceal_or_avoid": ["..."], '
    '"voice_overrides": [{"addressee_id": "<id or null>", '
    '"constraints": {"register": "<value>", "tone": "<value>"}}]}'
)


def _format_mapping(value: Mapping[str, Any]) -> str:
    if not value:
        return "{}"
    return json.dumps(dict(value), ensure_ascii=False, default=str, sort_keys=True)


def _focal_prompt_entity(ctx: StepContext, digest: SituatedDigest) -> ProjectedEntity | None:
    return _find_entity(ctx, digest.focal_entity_id)


def _format_bystander_gap_lines(digest: SituatedDigest) -> list[str]:
    lines: list[str] = []
    for cue in digest.bystander_cues:
        for episode_id in cue.unshared_episode_ids:
            lines.append(
                f"- {cue.bystander_id} does not know episode {episode_id} "
                "(do not reveal its content)."
            )
        for target in cue.divergent_targets:
            lines.append(
                f"- {cue.bystander_id} holds a stale/divergent belief about {target} "
                "(do not assume they know the truth)."
            )
    return lines


def build_intent_synthesis_prompt(
    ctx: StepContext,
    digest: SituatedDigest,
    *,
    stimulus: str = "",
) -> tuple[str, str]:
    """Builds a prefix-cache-friendly (system_prompt, user_prompt) pair."""
    focal = _focal_prompt_entity(ctx, digest)
    lines: list[str] = [
        f"Focal entity: {digest.focal_entity_id}",
        f"Step: {digest.step}",
    ]
    if focal is not None:
        if focal.canonical_name:
            lines.append(f"Canonical name: {focal.canonical_name}")
        lines.append(f"Observable state: {_format_mapping(focal.state)}")
        lines.append(
            f"Private internal state (only the focal character knows this): "
            f"{_format_mapping(focal.private_state)}"
        )
    else:
        lines.append("Observable state: (focal entity not present in the retrieved context)")
        lines.append(
            f"Private internal state: {_format_mapping(digest.private_state)}"
        )
    if digest.co_present_ids:
        lines.append(f"Co-present observers: {', '.join(digest.co_present_ids)}")
    else:
        lines.append("Co-present observers: none")

    lines.append("\nCausal state shifts:")
    if digest.trajectories:
        for cue in digest.trajectories:
            shift_text = ", ".join(
                f"{key}: {prior!r} -> {current!r}"
                for key, (prior, current) in cue.shifts.items()
            )
            meta: list[str] = []
            if cue.prior_step is not None:
                meta.append(f"prior step {cue.prior_step}")
            if cue.caused_by_episode_id:
                meta.append(f"caused by {cue.caused_by_episode_id}")
            if cue.reason:
                meta.append(f"reason: {cue.reason}")
            if cue.caused_by_summary:
                meta.append(f"episode summary: {cue.caused_by_summary}")
            suffix = f" [{'; '.join(meta)}]" if meta else ""
            lines.append(f"- {cue.subject_key}: {shift_text}{suffix}")
    else:
        lines.append("- none")

    lines.append("\nInner stance vs. outer facade:")
    if digest.facade_divergences:
        for facade_cue in digest.facade_divergences:
            lines.append(
                f"- toward {facade_cue.target_id}: "
                f"inner {_format_mapping(facade_cue.inner_stance)} "
                f"vs. outer facade {_format_mapping(facade_cue.outer_facade)}"
            )
    else:
        lines.append("- none")

    lines.append(
        "\nBystander epistemic gaps (subjective; the focal character believes "
        "these observers do not know or believe differently; never reveal):"
    )
    gap_lines = _format_bystander_gap_lines(digest)
    lines.extend(gap_lines or ["- none"])
    lines.append(f"\nUnobserved narrative gaps: {digest.unobserved_gap_count}")

    lines.append("\nRetrieved episodes:")
    if ctx.episodes:
        for ep in ctx.episodes:
            lines.append(f"- {ep.episode_id} (step {ep.step}): {ep.summary.strip()}")
    else:
        lines.append("- none")

    lines.append("\nIncoming stimulus:")
    lines.append(stimulus.strip() or "(none)")
    lines.append("\nReturn ONLY valid JSON.")
    return _INTENT_SYNTHESIS_SYSTEM_PROMPT, "\n".join(lines)


def _coerce_completion_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (Mapping, list)):
        return json.dumps(raw, ensure_ascii=False)
    return str(raw)


def _sanitize_intent(
    intent: SituatedIntent,
    ctx: StepContext,
    digest: SituatedDigest,
) -> SituatedIntent:
    valid_episode_ids = {ep.episode_id for ep in ctx.episodes}
    deduped_episode_ids: list[str] = []
    for episode_id in intent.relevant_episode_ids:
        if episode_id in valid_episode_ids and episode_id not in deduped_episode_ids:
            deduped_episode_ids.append(episode_id)

    seen_addressees: set[str | None] = set()
    deduped_overrides = []
    for override in intent.voice_overrides:
        if override.addressee_id in seen_addressees:
            continue
        seen_addressees.add(override.addressee_id)
        deduped_overrides.append(override)

    return intent.model_copy(
        update={
            "focal_entity_id": digest.focal_entity_id,
            "relevant_episode_ids": deduped_episode_ids,
            "voice_overrides": deduped_overrides,
        }
    )


class LLMIntentSynthesizer:
    """LLM-backed ``IntentSynthesizer`` reusing any ``JsonCompletionClient``."""

    def __init__(
        self,
        client: JsonCompletionClient,
        *,
        max_retries: int = 1,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.client: JsonCompletionClient = validate_json_completion_client(client)
        self.max_retries = max(0, int(max_retries))
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.last_usage: TokenUsage = TokenUsage()
        self.total_usage: TokenUsage = TokenUsage()

    def synthesize(
        self,
        ctx: StepContext,
        digest: SituatedDigest,
        *,
        stimulus: str = "",
    ) -> SituatedIntent:
        system_prompt, base_user_prompt = build_intent_synthesis_prompt(
            ctx, digest, stimulus=stimulus
        )
        current_prompt = base_user_prompt
        session_usage = TokenUsage()
        last_exc: Exception | None = None
        model = resolve_client_model(self.client)

        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            with suppress_usage_recording():
                raw_content, raw_usage = self.client.call_json_api(
                    current_prompt,
                    system_prompt=system_prompt,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            attempt_usage = _coerce_usage(raw_usage, latency_ms=elapsed_ms)
            if attempt > 0:
                attempt_usage.retry_count += 1
            session_usage.add(attempt_usage)

            try:
                cleaned = strip_json_fences(_coerce_completion_text(raw_content))
                payload = json.loads(cleaned)
                if not isinstance(payload, Mapping):
                    raise ValueError("Intent synthesis JSON must be an object.")
                intent = SituatedIntent.model_validate(payload)
                intent = _sanitize_intent(intent, ctx, digest)
                self.last_usage = session_usage
                self.total_usage.add(session_usage)
                return intent
            except Exception as exc:  # noqa: BLE001
                # Record validation failures on BOTH the per-attempt event (so
                # StepTrace.stages["intent_synthesis"] reports them) and the
                # aggregate session usage (so last_usage/total_usage agree).
                attempt_usage.validation_errors += 1
                session_usage.validation_errors += 1
                last_exc = exc
                current_prompt = (
                    f"{base_user_prompt}\n\n"
                    f"Previous output failed JSON validation with error: {exc}\n"
                    "Return ONLY valid JSON matching the intent schema."
                )
            finally:
                record_usage(attempt_usage, model=model)

        self.last_usage = session_usage
        self.total_usage.add(session_usage)
        assert last_exc is not None
        raise last_exc


# ---------------------------------------------------------------------------
# 3.3 Deterministic post-synthesis context projection
# ---------------------------------------------------------------------------


def _collect_causal_pin_ids(
    ctx: StepContext, focal_entity_id: str
) -> set[str]:
    pins: set[str] = set()
    focal = _find_entity(ctx, focal_entity_id)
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
    focal = _find_entity(ctx, focal_entity_id)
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
            (override.addressee_id, dict(override.constraints))
            for override in intent.voice_overrides
        ]
        eff_top_k = top_k_voice if top_k_voice is not None else 3
        eff_at_step = (
            cutoff_step if cutoff_step is not None else max(0, ctx.step - 1)
        )
        focal_exemplars = timeline.voice.rank_for_targets(
            intent.focal_entity_id,
            targets,
            at_step=eff_at_step,
            query_text=query_text,
            persona=_resolve_focal_persona(
                timeline, ctx, intent.focal_entity_id
            ),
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


__all__ = [
    "IntentSynthesisMode",
    "IntentSynthesizer",
    "LLMIntentSynthesizer",
    "apply_intent_to_context",
    "build_intent_synthesis_prompt",
    "build_situated_digest",
]
