from __future__ import annotations

from ..models import EpisodeGap, EpisodeRecord, StepContext
from .formatting import EpisodeOrdering, _order_episodes, _validate_episode_ordering
from .policy import SchemaPolicy


def _format_name_list(names: list[str]) -> str:
    if len(names) <= 1:
        return names[0] if names else ""
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"


def _format_pov_chain_header(pov_chain: list[str], entity_names: dict[str, str]) -> str:
    names = [entity_names.get(eid, eid) for eid in pov_chain]
    inner = f"{names[-1]}'s knowledge"
    for name in reversed(names[1:-1]):
        inner = f"what {name} knows about {inner}"
    return f"Perspective: What {names[0]} knows about {inner}"


def _format_episode_gap(gap: EpisodeGap) -> str:
    turn_word = "turn" if gap.count == 1 else "turns"
    if gap.start_step == gap.end_step:
        return f"- [Turn {gap.start_step}: {gap.count} {turn_word} occurred while absent/unobserved]"
    return (
        f"- [Turns {gap.start_step}\u2013{gap.end_step}: "
        f"{gap.count} {turn_word} occurred while absent/unobserved]"
    )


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
    3. Testimony / recap propagation and overhearing / eavesdropping via ``epistemic_updates``
       (``EpistemicUpdate(source='testimony', ...)`` for recaps/briefings and
       ``EpistemicUpdate(source='perception', ...)`` with ``scope='chain'`` or ``scope='group'``
       for unacknowledged vs. acknowledged overhearing).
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

        has_nested_pov = len(ctx.pov_chain) >= 2
        ck_set = set(ctx.common_knowledge_episode_ids)
        prov_map = ctx.episode_provenance
        direct_ck_ids = {
            ep.episode_id
            for ep in ctx.episodes
            if ep.episode_id in ck_set
            and (
                ep.episode_id not in prov_map
                or prov_map[ep.episode_id].is_direct_witness
            )
        }
        returned_ck_count = len(direct_ck_ids)

        if has_nested_pov:
            lines.append(_format_pov_chain_header(ctx.pov_chain, ctx.entity_names))
            if returned_ck_count > 0:
                names = [ctx.entity_names.get(eid, eid) for eid in ctx.pov_chain]
                joined_names = _format_name_list(names)
                if returned_ck_count == len(ctx.episodes):
                    lines.append(
                        f"Co-presence: {joined_names} were co-present and directly heard "
                        "the turns below together."
                    )
                else:
                    lines.append(
                        f"Co-presence: {joined_names} were co-present and directly heard "
                        "the turns marked `co-present` together."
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

        show_gaps = self.order_episodes_by == "step" and bool(ctx.episode_gaps)
        if ctx.episodes or show_gaps:
            lines.append("\n#### Conversation History:")
            scene_char_ids = {
                e.entity_id
                for e in ctx.entities
                if e.kind in ("character", "agent") and not e.entity_id.startswith("masked:")
            }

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
                    source_label = (
                        "secondhand" if prov.source == "testimony" else prov.source
                    )
                    return (
                        f"- [Turn {ep.step} | reported at Turn {prov.formed_at_step} "
                        f"({source_label}{by_str}){shared_str}] {ep.summary}"
                    )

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
                co_present_str = (
                    " | co-present"
                    if (has_nested_pov and ep.episode_id in direct_ck_ids)
                    else ""
                )
                loc_str = f" @ {ep.location_id}" if ep.location_id else ""
                return (
                    f"- [Turn {ep.step} | {ep.predicate}{loc_str}"
                    f"{known_str}{ignorant_str}{co_present_str}] {ep.summary}"
                )

            ordered_episodes = _order_episodes(ctx.episodes, self.order_episodes_by)
            if show_gaps:
                timeline_items: list[tuple[int, int, str]] = []
                for gap in ctx.episode_gaps:
                    timeline_items.append((gap.start_step, 0, _format_episode_gap(gap)))
                for idx, ep in enumerate(ordered_episodes):
                    timeline_items.append((ep.step, 1 + idx, _format_episode_line(ep)))
                timeline_items.sort(key=lambda item: (item[0], item[1]))
                for _, _, line in timeline_items:
                    lines.append(line)
            else:
                for ep in ordered_episodes:
                    lines.append(_format_episode_line(ep))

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
