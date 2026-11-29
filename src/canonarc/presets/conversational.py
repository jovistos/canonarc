from __future__ import annotations

from ..models import StepContext
from .formatting import EpisodeOrdering, _order_episodes, _validate_episode_ordering
from .policy import SchemaPolicy


class ConversationalPreset:
    """Preset for multi-party dialogues, meetings, and Theory-of-Mind transcripts (e.g., FANToM).

    Defaults to chronological episode ordering (``order_episodes_by="step"``) and epistemic-safe
    rendering (``show_witnesses=False``, ``show_ignorant=False``) so QA and POV-scoped prompts
    are not polluted by witness/ignorant metadata tags.

    Its ``extraction_instructions()`` guide ``OpenAICompatibleExtractor`` / ``CachedDeltaExtractor``
    to track:
    1. Room entry/exit presence transitions via ``state['location_id']`` (compatible with
       ``CoLocationObservabilityPolicy``).
    2. Scoped conversational episodes with strict physical-presence witnesses.
    3. Testimony / recap propagation via ``epistemic_updates`` (``EpistemicUpdate(source='testimony', ...)``)
       when a late-arriving or returning participant is briefed on earlier turns.
    """

    def __init__(
        self,
        policy: SchemaPolicy | None = None,
        *,
        include_background_edges: bool = False,
        order_episodes_by: EpisodeOrdering = "step",
        show_witnesses: bool = False,
        show_ignorant: bool = False,
        default_location_id: str = "room",
        away_location_id: str = "away",
    ) -> None:
        self.policy: SchemaPolicy = policy or SchemaPolicy(
            hard_filter_keys=(),
            soft_boost_weights={"tone": 0.10},
        )
        self.include_background_edges: bool = include_background_edges
        self.order_episodes_by: EpisodeOrdering = _validate_episode_ordering(order_episodes_by)
        self.show_witnesses: bool = show_witnesses
        self.show_ignorant: bool = show_ignorant
        self.default_location_id: str = default_location_id
        self.away_location_id: str = away_location_id

    def format_prompt_context(self, ctx: StepContext) -> str:
        lines: list[str] = [f"### Conversation Context (Turn {ctx.step})"]

        if ctx.entities:
            lines.append("\n#### Participants:")
            for e in ctx.entities:
                state_parts = [f"{k}={v}" for k, v in e.state.items() if v is not None]
                detail = f" ({', '.join(state_parts)})" if state_parts else ""
                if e.private_state:
                    priv = ", ".join(f"{k}={v}" for k, v in e.private_state.items())
                    detail += f" [private: {priv}]"
                lines.append(f"- **{e.canonical_name}** ({e.entity_id}){detail}")

        if ctx.active_edges:
            lines.append("\n#### Active Relations:")
            for edge in ctx.active_edges:
                pairs = ", ".join(f"{k}={v}" for k, v in edge.state.items())
                detail = f": {pairs}" if pairs else ""
                lines.append(
                    f"- {edge.source_id} → {edge.target_id} [{edge.relation_type}]{detail}"
                )

        if self.include_background_edges and ctx.background_edges:
            lines.append("\n#### Background Relations:")
            for edge in ctx.background_edges:
                pairs = ", ".join(f"{k}={v}" for k, v in edge.state.items())
                detail = f": {pairs}" if pairs else ""
                lines.append(
                    f"- {edge.source_id} → {edge.target_id} [{edge.relation_type}]{detail}"
                )

        if ctx.episodes:
            lines.append("\n#### Conversation History:")
            scene_char_ids = {
                e.entity_id
                for e in ctx.entities
                if e.kind in ("character", "agent") and not e.entity_id.startswith("masked:")
            }
            for ep in _order_episodes(ctx.episodes, self.order_episodes_by):
                known_ids = sorted(set(ep.participants.keys()) | set(ep.witnesses))
                known_str = (
                    f" | known to: {', '.join(known_ids)}"
                    if (self.show_witnesses and known_ids)
                    else ""
                )
                ignorant = (
                    sorted(scene_char_ids - set(known_ids))
                    if (self.show_ignorant and known_ids)
                    else []
                )
                ignorant_str = f" | ignorant: {', '.join(ignorant)}" if ignorant else ""
                loc_str = f" @ {ep.location_id}" if ep.location_id else ""
                lines.append(
                    f"- [Turn {ep.step} | {ep.predicate}{loc_str}{known_str}{ignorant_str}] {ep.summary}"
                )

        if ctx.voice_exemplars:
            lines.append("\n#### Prior Utterances:")
            for ex in ctx.voice_exemplars:
                lines.append(f'- {ex.speaker_id}: "{ex.text}"')

        return "\n".join(lines)

    def extraction_instructions(self) -> str:
        room = self.default_location_id
        away = self.away_location_id
        return (
            "Analyze the conversational turn(s) and emit a strict StepDelta JSON diff tracking "
            "physical presence, conversational disclosures, and testimony/recap propagation:\n"
            "1. **Presence & Room Transitions (`entities`)**:\n"
            "   - Reuse existing canonical `entity_id`s from the known entities list.\n"
            f"   - Track each participant's physical presence via `state['location_id']`: set "
            f"`'{room}'` when they are present in or enter/return to the conversation, and "
            f"`'{away}'` (or a specific named room ID) when they leave, step out, or are absent.\n"
            "   - Emit an `EntityDelta` whenever a participant joins, exits, or changes observable state.\n"
            "2. **Conversational Episodes (`episodes`) — Strict Physical-Presence Witnessing**:\n"
            "   - Emit an `EpisodeRecord` for each substantive statement, disclosure, decision, or "
            "topic introduction (using `predicate` such as `'disclosure'`, `'statement'`, "
            "`'question'`, `'decision'`, or `'recap'`).\n"
            f"   - Set `location_id='{room}'` (or the active room ID) and put the speaker in "
            "`participants` (e.g., `{'<speaker_id>': 'speaker'}`).\n"
            "   - **CRITICAL Witness Rule**: Include in `witnesses` ONLY participants who are "
            "physically present in the room during this turn. NEVER include absent, departed, or "
            "not-yet-arrived characters in `participants` or `witnesses`.\n"
            "3. **Testimony & Recap Propagation (`epistemic_updates` / `EpistemicUpdate`)**:\n"
            "   - When a late-arriving or returning participant is briefed/caught up on an earlier "
            "turn or topic from `### Recent Episode IDs` (e.g., 'We were just talking about X', "
            "'Earlier Alice mentioned Y', or explicitly summarizing what happened while they were away), "
            "emit `EpistemicUpdate(scope='chain', observer_chain=['<briefed_char_id>'], "
            "target_type='episode', target_key='<earlier_episode_id>', status='active', "
            "source='testimony')` for EACH earlier episode whose substance is shared with them.\n"
            "   - If multiple returning/late-arriving participants hear the recap together, you may "
            "emit a single `scope='group'` update with `group_members=[...]` or one `scope='chain'` "
            "update per listener.\n"
            "   - If someone feeds a participant a false recap, lie, or cover story about an earlier "
            "episode, emit `EpistemicUpdate(scope='chain', observer_chain=['<listener_id>'], "
            "target_type='episode', target_key='<earlier_episode_id>', status='active', "
            "source='testimony', believed_payload={'summary': '<the false version they are told>'})`.\n"
            "   - Do NOT emit `source='testimony'` for direct witnesses already present in the room "
            "(direct listeners belong in `episode.witnesses`), and do NOT emit testimony if the "
            "speaker merely greets the returning person or changes the subject without revealing "
            "the earlier topic.\n"
            "4. **Forgetting / Suppression**:\n"
            "   - Only emit `EpistemicUpdate(scope='chain', observer_chain=['<char_id>'], "
            "target_type='episode', target_key='<earlier_episode_id>', status='forgotten', "
            "source='memory')` if a participant explicitly forgets an earlier fact/episode."
        )
