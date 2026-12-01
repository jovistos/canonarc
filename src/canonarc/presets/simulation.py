from __future__ import annotations

from ..models import StepContext
from .formatting import (
    EpisodeOrdering,
    _format_episode_awareness_tags,
    _order_episodes,
    _scene_agent_ids,
    _validate_episode_ordering,
)
from .policy import SchemaPolicy


class SimulationPreset:
    """Preset for multi-agent social, financial, or domain-agnostic simulations."""

    def __init__(
        self,
        policy: SchemaPolicy | None = None,
        *,
        include_background_edges: bool = False,
        order_episodes_by: EpisodeOrdering = "score",
        show_awareness: bool = True,
        show_ignorant: bool = False,
    ) -> None:
        self.policy: SchemaPolicy = policy or SchemaPolicy(
            hard_filter_keys=(),
            soft_boost_weights={"stance": 0.15, "tone": 0.10},
        )
        self.include_background_edges: bool = include_background_edges
        self.order_episodes_by: EpisodeOrdering = _validate_episode_ordering(order_episodes_by)
        self.show_awareness: bool = show_awareness
        self.show_ignorant: bool = show_ignorant

    def format_prompt_context(self, ctx: StepContext) -> str:
        lines: list[str] = [f"=== Agent Simulation State (Tick {ctx.step}) ==="]
        for e in ctx.entities:
            priv = f", private_state={e.private_state}" if e.private_state else ""
            lines.append(f"Agent {e.entity_id} ({e.canonical_name}): state={e.state}{priv}")
        for edge in ctx.active_edges:
            lines.append(f"Relation [{edge.relation_type}] {edge.source_id} -> {edge.target_id}: {edge.state}")
        if self.include_background_edges and ctx.background_edges:
            lines.append("Off-Screen Relations:")
            for edge in ctx.background_edges:
                lines.append(
                    f"  Relation [{edge.relation_type}] {edge.source_id} -> {edge.target_id}: {edge.state}"
                )
        if ctx.episodes:
            lines.append("Episodic Memory:")
            scene_char_ids = _scene_agent_ids(ctx)
            for ep in _order_episodes(ctx.episodes, self.order_episodes_by):
                awareness_str = _format_episode_awareness_tags(
                    ctx,
                    ep.episode_id,
                    show_awareness=self.show_awareness,
                    show_ignorant=self.show_ignorant,
                    scene_char_ids=scene_char_ids,
                )
                lines.append(
                    f"  [Tick {ep.step} | {ep.predicate}{awareness_str}] {ep.summary}"
                )
        if ctx.voice_exemplars:
            lines.append("Past Utterance Anchors:")
            for ex in ctx.voice_exemplars:
                fallback_note = ex.metadata.get("fallback_note", "")
                note_str = f" {fallback_note}" if fallback_note else ""
                lines.append(f"  {ex.speaker_id}{note_str}: {ex.text}")
        return "\n".join(lines)

    def extraction_instructions(self) -> str:
        return (
            "Analyze the simulation tick log and emit a strict StepDelta JSON diff following these 6-Tier rules:\n"
            "1. **Entities (`entities`) — Observable Agent State Only**:\n"
            "   - ALWAYS reuse existing canonical `entity_id`s from the known entities/aliases list (including callsigns/handles).\n"
            "   - Emit an `EntityDelta` ONLY for agents whose observable internal state changed in this tick "
            "(e.g., `energy`, `morale`, `location_id`, resources).\n"
            "   - NEVER store interpersonal stances (such as `stance_toward_*` or `affinity_to_*`) inside an entity's `state` dict; "
            "model all interpersonal attitudes strictly on directed `edges`.\n"
            "2. **Edges (`edges`) — Canonical Directed `stance` & `facade` Relations**:\n"
            "   - ALWAYS emit interpersonal affinity or stance changes using `relation_type='stance'` "
            "(NEVER invent ad-hoc relation types like `'affinity'` or `'trust'`): "
            "`EdgeDelta(source_id='<agent_a>', target_id='<agent_b>', relation_type='stance', "
            "state={'affinity': <float -1.0..1.0>, 'stance': '<cooperative|neutral|cautious|guarded|suspicious|hostile|allied>'}, "
            "caused_by_episode_id='<ep_id>')`.\n"
            "   - Use `relation_type='facade'` ONLY when an agent deliberately displays a deceptive public posture that differs from their true `stance`.\n"
            "3. **Episodes (`episodes`) — Single Primary Event & Strict Witness Scoping**:\n"
            "   - Emit at most **1 primary `EpisodeRecord`** for the main event in the tick.\n"
            "   - **CRITICAL Witness Rule**: Every agent in `participants` or `witnesses` is granted direct knowledge of the event. "
            "NEVER include sleeping, absent, or unaware agents in `participants` or `witnesses`, "
            "and NEVER emit a `testimony`-sourced `EpistemicUpdate` for an absent/sleeping agent claiming they observed the event. "
            "Include ONLY agents who directly acted in or physically observed the event.\n"
            "4. **Epistemic Transitions (`epistemic_updates`)**:\n"
            "   - Emit `EpistemicUpdate(scope='chain', observer_chain=['<listener_id>'], target_type='episode', target_key='<earlier_ep_id>', source='testimony')` when an agent is told secondhand about an earlier event; do NOT emit `source='perception'` (direct observers belong in `episode.witnesses`).\n"
            "   - Add `believed_payload={'summary': '<cover story>'}, is_deceptive=True` ONLY when someone actively feeds a false cover story to an agent about an earlier event.\n"
            "   - Emit `status='forgotten'` or `'suppressed'` (with `source='memory'`) when an agent loses or suppresses memory of an earlier event."
        )
