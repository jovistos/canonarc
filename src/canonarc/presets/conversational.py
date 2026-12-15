from __future__ import annotations

from ..models import POVView, StepContext
from .adapters import BasePromptAdapter
from .formatting import (
    EpisodeOrdering,
    _direct_common_knowledge_episode_ids,
    _format_epistemic_beliefs,
    _format_epistemic_episode_timeline,
    _format_nested_pov_banner,
    _validate_episode_ordering,
)


def _normalize_dedup_text(text: str) -> str:
    return " ".join(text.split()).casefold()


class ConversationalAdapter(BasePromptAdapter):
    """Preset for multi-party dialogues, meetings, and Theory-of-Mind transcripts (e.g., FANToM).

    Defaults to chronological episode ordering (``order_episodes_by="step"``) and epistemic-safe
    rendering (``show_awareness=False``, ``show_ignorant=False``) so QA and POV-scoped prompts
    are not polluted by omniscient awareness/ignorant metadata tags.

    Its ``extraction_instructions()`` guide ``OpenAICompatibleExtractor`` / ``CachedDeltaExtractor``
    to track:
    1. Room entry/exit presence transitions via ``state['location_id']`` (compatible with
       ``CoLocationObservabilityPolicy``).
    2. Scoped conversational episodes with strict physical-presence witnesses.
    3. Testimony / recap propagation and overhearing / eavesdropping via ``epistemic_updates``
       (``EpistemicUpdate(source='testimony', ...)`` for recaps/briefings and
       ``EpistemicUpdate(source='perception', ...)`` with ``scope='chain'`` or ``scope='group'``
       for unacknowledged vs. acknowledged overhearing).
    """

    def __init__(
        self,
        *,
        include_background_edges: bool = False,
        order_episodes_by: EpisodeOrdering = "step",
        show_awareness: bool = False,
        show_ignorant: bool = False,
        default_location_id: str = "room",
        away_location_id: str = "away",
        deduplicate_voice_against_episodes: bool = True,
    ) -> None:
        self.include_background_edges: bool = include_background_edges
        self.order_episodes_by: EpisodeOrdering = _validate_episode_ordering(order_episodes_by)
        self.show_awareness: bool = show_awareness
        self.show_ignorant: bool = show_ignorant
        self.default_location_id: str = default_location_id
        self.away_location_id: str = away_location_id
        self.deduplicate_voice_against_episodes: bool = deduplicate_voice_against_episodes

    def render(self, ctx: StepContext) -> str:
        lines: list[str] = [f"### Conversation Context (Turn {ctx.step})"]

        direct_ck_ids = _direct_common_knowledge_episode_ids(ctx)
        lines.extend(
            _format_nested_pov_banner(
                ctx,
                direct_ck_ids=direct_ck_ids,
                item_plural="turns",
                witness_verb="heard",
            )
        )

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

        belief_lines = _format_epistemic_beliefs(ctx, step_label="Turn")
        if belief_lines:
            lines.append("\n#### Character Beliefs & Misconceptions:")
            lines.extend(belief_lines)

        show_gaps = (
            self.order_episodes_by == "step"
            and isinstance(ctx.view, POVView)
            and bool(ctx.view.episode_gaps)
        )
        if ctx.episodes or show_gaps:
            lines.append("\n#### Conversation History:")
            lines.extend(
                _format_epistemic_episode_timeline(
                    ctx,
                    order_by=self.order_episodes_by,
                    show_awareness=self.show_awareness,
                    show_ignorant=self.show_ignorant,
                    direct_ck_ids=direct_ck_ids,
                    step_label="Turn",
                    step_label_plural="Turns",
                    gap_unit_singular="turn",
                    gap_unit_plural="turns",
                )
            )

        voice_exemplars = ctx.voice_exemplars
        if voice_exemplars and self.deduplicate_voice_against_episodes and ctx.episodes:
            episode_summaries = [
                norm
                for ep in ctx.episodes
                if (norm := _normalize_dedup_text(ep.summary))
            ]
            if episode_summaries:
                voice_exemplars = [
                    ex
                    for ex in voice_exemplars
                    if not (
                        (norm_ex := _normalize_dedup_text(ex.text))
                        and any(norm_ex in summary for summary in episode_summaries)
                    )
                ]

        if voice_exemplars:
            lines.append("\n#### Prior Utterances:")
            for ex in voice_exemplars:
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
            "3. **Testimony, Recaps & Overhearing (`epistemic_updates` / `EpistemicUpdate`)**:\n"
            "   - **Recaps / Briefings (`source='testimony'`)**: When a speaker explicitly restates "
            "or summarizes a **specific fact, claim, decision, or answer** from an earlier episode "
            "in `### Recent Episode IDs` to a late-arriving or returning participant (e.g., 'Alice "
            "just told us the code is 4815', 'We decided to move the launch to Friday', 'Bob "
            "revealed he is leaving the company'), emit "
            "`EpistemicUpdate(scope='chain', observer_chain=['<briefed_char_id>'], "
            "target_type='episode', target_key='<earlier_episode_id>', status='active', "
            "source='testimony', believed_payload={'summary': '<only the specific claim conveyed "
            "in this turn>'})` for EACH earlier episode whose concrete "
            "claim/content is actually conveyed in this turn. Always populate "
            "`believed_payload={'summary': ...}` (leaving `is_deceptive=False`) with ONLY what was actually "
            "relayed (so unmentioned details from the earlier episode are never leaked). If "
            "multiple participants hear the recap together (or the briefer and listener share "
            "common knowledge of the briefing), you may emit a single `scope='group'` update with "
            "`group_members=[...]`.\n"
            "   - **Overhearing / Eavesdropping (`source='perception'`)**: When an absent or "
            "late-arriving participant overhears or catches the specific substantive claim/content "
            "of an earlier turn from outside the room (e.g., 'I couldn't help but overhear you say "
            "the budget was cut by 20%', 'heard the tail end where you picked Friday'), emit "
            "`EpistemicUpdate` with `source='perception'` for EACH specific earlier episode whose "
            "actual content they overheard:\n"
            "     - If the overhearing is **secret / unacknowledged** (others do not know they "
            "heard), use `scope='chain'` with `observer_chain=['<overhearer_id>']`.\n"
            "     - Once the overhearing is **acknowledged** (the overhearer reveals they heard it "
            "or the group notices), use `scope='group'` with `group_members=[...]` including the "
            "overhearer and the aware co-present participants.\n"
            "   - **False Recaps / Deception**: If someone feeds a participant a false recap, lie, "
            "or cover story stating a specific (false) claim about an earlier episode, emit "
            "`EpistemicUpdate(scope='chain', observer_chain=['<listener_id>'], "
            "target_type='episode', target_key='<earlier_episode_id>', status='active', "
            "source='testimony', believed_payload={'summary': '<the false version they are told>'}, "
            "is_deceptive=True)`.\n"
            "   - **Strict Scope Guardrail**: Do NOT emit `source='testimony'` for direct witnesses "
            "already present in the room (direct listeners belong in `episode.witnesses`). Do NOT "
            "propagate earlier episodes on greetings, small talk, subject changes, **bare topic "
            "callbacks**, **meta-references to the prior discussion**, or **opaque continuations** "
            "that omit the actual content (e.g., 'We were just talking about X', 'Speaking of Y...', "
            "'Last I recall you were discussing Z', 'Did you finish talking about X?', 'I agree with "
            "what Alice said'). Emit an update ONLY if the listener could learn the specific fact, "
            "claim, decision, or answer of the missed episode from what is stated in THIS turn "
            "alone. On partial recaps/overhearings, emit updates ONLY for the specific earlier "
            "episode(s) whose concrete content is revealed (omit other missed episodes even if they "
            "share the same topic).\n"
            "4. **Forgetting / Suppression**:\n"
            "   - Only emit `EpistemicUpdate(scope='chain', observer_chain=['<char_id>'], "
            "target_type='episode', target_key='<earlier_episode_id>', status='forgotten', "
            "source='memory')` if a participant explicitly forgets an earlier fact/episode."
        )
