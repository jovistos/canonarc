from __future__ import annotations

from collections.abc import Mapping

from ..models import DirectedEdgeRecord, StepContext
from .adapters import BasePromptAdapter, format_directed_edge_line
from .configs import DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS
from .formatting import EpisodeOrdering


class NarrativeToMAdapter(BasePromptAdapter):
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

    schema_options = DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS

    def __init__(
        self,
        *,
        include_background_edges: bool = False,
        order_episodes_by: EpisodeOrdering = "step",
        show_awareness: bool = False,
        show_ignorant: bool = False,
    ) -> None:
        super().__init__(
            include_background_edges=include_background_edges,
            order_episodes_by=order_episodes_by,
            show_awareness=show_awareness,
            show_ignorant=show_ignorant,
        )

    @staticmethod
    def _format_edge_line(
        edge: DirectedEdgeRecord,
        *,
        id_labels: Mapping[str, str] | None = None,
    ) -> str:
        return format_directed_edge_line(
            edge, id_labels=id_labels, include_provenance=True
        )

    def render(self, ctx: StepContext) -> str:
        lines = self._render_epistemic_context(
            ctx,
            header=f"### Narrative Context (Step {ctx.step})",
            entities_heading="Entities & Mental States",
            active_edges_heading="Interpersonal Relations & Facades",
            background_edges_heading="Off-Scene Relations",
            episodes_heading="Narrative Events",
            step_label="Step",
            step_label_plural="Steps",
            item_plural="events",
            witness_verb="witnessed",
            gap_unit_singular="event",
            gap_unit_plural="events",
            private_label="inferred private",
            include_entity_reason=True,
            include_edge_provenance=True,
            use_entity_names_in_edges=True,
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
            "   - Emit one `EpisodeInput` for EACH distinct speech act, observation, object "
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
