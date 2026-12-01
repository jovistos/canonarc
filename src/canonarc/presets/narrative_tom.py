from __future__ import annotations

from collections.abc import Mapping

from ..models import DirectedEdgeRecord, StepContext
from .formatting import (
    EpisodeOrdering,
    _direct_common_knowledge_episode_ids,
    _format_epistemic_beliefs,
    _format_epistemic_episode_timeline,
    _format_nested_pov_banner,
    _validate_episode_ordering,
)
from .policy import ExtractionSchemaOptions, SchemaPolicy

DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS = ExtractionSchemaOptions(
    include_aliases=False,
    include_base_attributes=False,
    include_entity_removal=False,
    include_flashbacks=False,
    include_hierarchy=False,
    include_salience=False,
    include_metadata=False,
    include_epistemic_advanced=False,
    compact=True,
)


class NarrativeToMPreset:
    """Preset for prose narratives and social/pragmatic Theory-of-Mind reasoning.

    Designed for benchmarks and applications involving prose stories (e.g., OpenToM,
    ToMi, Faux Pas, BigToM, white lies, sarcasm, and insincere praise) rather than
    fantasy RPG state tracking or turn-based room transcripts.

    Key defaults:
    - Active tiers ``{1, 2, 3, 4, 6}`` (Tier 5 Voice Bank disabled by default).
    - Slim, compact extraction JSON schema via ``DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS``.
    - Chronological episode ordering (``order_episodes_by="step"``) and epistemic-safe
      rendering (``show_awareness=False``, ``show_ignorant=False``) with POV-chain,
      co-presence, provenance, and ``EpisodeGap`` formatting shared with
      ``ConversationalPreset``.
    """

    def __init__(
        self,
        policy: SchemaPolicy | None = None,
        *,
        include_background_edges: bool = False,
        order_episodes_by: EpisodeOrdering = "step",
        show_awareness: bool = False,
        show_ignorant: bool = False,
    ) -> None:
        self.policy: SchemaPolicy = policy or SchemaPolicy.with_tiers(
            (1, 2, 3, 4, 6),
            hard_filter_keys=(),
            soft_boost_weights={"tone": 0.10},
            extraction_schema=DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS,
        )
        self.include_background_edges: bool = include_background_edges
        self.order_episodes_by: EpisodeOrdering = _validate_episode_ordering(order_episodes_by)
        self.show_awareness: bool = show_awareness
        self.show_ignorant: bool = show_ignorant

    @staticmethod
    def _format_edge_line(
        edge: DirectedEdgeRecord,
        *,
        id_labels: Mapping[str, str] | None = None,
    ) -> str:
        pairs = ", ".join(f"{k}={v}" for k, v in edge.state.items())
        detail = f": {pairs}" if pairs else ""
        src = id_labels.get(edge.source_id, edge.source_id) if id_labels else edge.source_id
        dst = id_labels.get(edge.target_id, edge.target_id) if id_labels else edge.target_id
        line = f"- {src} → {dst} [{edge.relation_type}]{detail}"
        if edge.reason:
            line += f" (because: {edge.reason})"
        elif edge.caused_by_episode_id:
            line += f" (caused by: {edge.caused_by_episode_id})"
        return line

    def format_prompt_context(self, ctx: StepContext) -> str:
        lines: list[str] = [f"### Narrative Context (Step {ctx.step})"]

        direct_ck_ids = _direct_common_knowledge_episode_ids(ctx)
        lines.extend(
            _format_nested_pov_banner(
                ctx,
                direct_ck_ids=direct_ck_ids,
                item_plural="events",
                witness_verb="witnessed",
            )
        )

        if ctx.entities:
            lines.append("\n#### Entities & Mental States:")
            for e in ctx.entities:
                state_parts = [f"{k}={v}" for k, v in e.state.items() if v is not None]
                detail = f" ({', '.join(state_parts)})" if state_parts else ""
                if e.private_state:
                    priv_parts = [f"{k}={v}" for k, v in e.private_state.items() if v is not None]
                    if priv_parts:
                        detail += f" [inferred private: {', '.join(priv_parts)}]"
                if e.reason:
                    detail += f" [reason: {e.reason}]"
                lines.append(f"- **{e.canonical_name}** ({e.entity_id}){detail}")

        if ctx.active_edges:
            lines.append("\n#### Interpersonal Relations & Facades:")
            for edge in ctx.active_edges:
                lines.append(self._format_edge_line(edge, id_labels=ctx.entity_names))

        if self.include_background_edges and ctx.background_edges:
            lines.append("\n#### Off-Scene Relations:")
            for edge in ctx.background_edges:
                lines.append(self._format_edge_line(edge, id_labels=ctx.entity_names))

        belief_lines = _format_epistemic_beliefs(ctx, step_label="Step")
        if belief_lines:
            lines.append("\n#### Character Beliefs & Misconceptions:")
            lines.extend(belief_lines)

        show_gaps = self.order_episodes_by == "step" and bool(ctx.episode_gaps)
        if ctx.episodes or show_gaps:
            lines.append("\n#### Narrative Events:")
            lines.extend(
                _format_epistemic_episode_timeline(
                    ctx,
                    order_by=self.order_episodes_by,
                    show_awareness=self.show_awareness,
                    show_ignorant=self.show_ignorant,
                    direct_ck_ids=direct_ck_ids,
                    step_label="Step",
                    step_label_plural="Steps",
                    gap_unit_singular="event",
                    gap_unit_plural="events",
                )
            )

        return "\n".join(lines)

    def extraction_instructions(self) -> str:
        return (
            "Analyze the narrative passage and emit a StepDelta JSON diff separating observable "
            "events, physical co-presence, private mental states, and character beliefs:\n"
            "1. **Entities (`entities`) — Observable State vs. Private Mental State**:\n"
            "   - Reuse existing canonical `entity_id`s from the known entities list.\n"
            "   - Put observable physical or situational state in `state` (especially `location_id` "
            "for characters and moved objects/containers, plus observable actions or demeanor).\n"
            "   - Put **private / unexpressed mental states** in `private_state` (e.g., "
            "`true_feeling`, `intent`, `desire`, `insincere`, `hidden_motive`) only when "
            "supported by explicit narration or clear contextual cues (such as white lies, "
            "sarcasm, polite insincere praise, or secret plans).\n"
            "   - **Evidence Requirement**: Only emit `private_state` or `relation_type='facade'` "
            "when the narrative gives concrete textual evidence of unexpressed thoughts, "
            "contradiction, or deception. Do NOT invent hidden insincerity or motives for "
            "sincere/neutral statements.\n"
            "2. **Edges (`edges`) — True Stance vs. Public Facade**:\n"
            "   - Record genuine interpersonal attitudes with `relation_type='stance'`.\n"
            "   - When the text gives concrete evidence that a character displays outward "
            "politeness, praise, or friendliness contradicting their true attitude, also emit "
            "`relation_type='facade'`.\n"
            "3. **Episodes (`episodes`) — Multiple Events & Strict Co-Presence Witnessing**:\n"
            "   - Emit one `EpisodeRecord` for EACH distinct speech act, observation, object "
            "transfer/move, or social event in the passage (emit multiple episodes when a "
            "paragraph contains multiple distinct events).\n"
            "   - Set `location_id` to the scene/room where the event occurs and record active "
            "roles in `participants`.\n"
            "   - **CRITICAL Co-Presence Rule**: Track scene co-presence across sentences. Include "
            "in `witnesses` ONLY characters who are physically present and within sight/earshot "
            "during that specific event. NEVER include characters who already left, are in another "
            "room, are out of earshot, or arrive afterward.\n"
            "4. **Beliefs, Testimony, Deception & 2nd-Order Mental Models (`epistemic_updates`)**:\n"
            "   - **Entity-state beliefs (`target_type='entity'`)**: When a character forms, "
            "updates, or is led into a belief about an object's or character's state (e.g., where "
            "an object is located), emit `EpistemicUpdate` with `target_type='entity'`, "
            "`target_key='<entity_id>'`, and `believed_payload={...}`.\n"
            "   - **Event/speech-act beliefs (`target_type='episode'`)**: When a character is told "
            "about (`source='testimony'`), secretly overhears (`source='perception'`), infers "
            "(`source='inference'`), or is misled about (`is_deceptive=True`) an earlier episode "
            "in `### Recent Episode IDs`, emit `EpistemicUpdate` with `target_type='episode'`, "
            "`target_key='<episode_id>'`, and `believed_payload={'summary': '<only what was "
            "conveyed or believed>'}`. Use `scope='group'` with `group_members=[...]` when "
            "multiple co-present characters mutually know the update; use `scope='chain'` for "
            "private/unacknowledged knowledge.\n"
            "   - **2nd-Order Beliefs (`observer_chain=['<char_a>', '<char_b>']`)**: Whenever "
            "character A forms or updates a belief about what character B knows or believes "
            "(e.g., A thinks B still believes an object is in its old location, or A believes B "
            "took insincere praise at face value), emit `scope='chain'` with "
            "`observer_chain=['<char_a>', '<char_b>']`.\n"
            "   - Do NOT emit `source='perception'` for direct witnesses already listed in "
            "`episode.witnesses`."
        )
