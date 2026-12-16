"""Social-deduction prompt adapter with a private/public and mechanical ledger split."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import (
    DirectedEdgeRecord,
    EpisodeRecord,
    POVView,
    StepContext,
)
from .adapters import BasePromptAdapter
from .formatting import (
    EpisodeOrdering,
    _direct_common_knowledge_episode_ids,
    _format_nested_pov_banner,
    _validate_episode_ordering,
)

DEFAULT_ACTION_PREDICATES: tuple[str, ...] = (
    "team_proposal",
    "team_vote",
    "quest_outcome",
    "vote",
    "proposal",
    "outcome",
    "verdict",
    "elimination",
)

DEFAULT_PRIVATE_PREDICATES: tuple[str, ...] = (
    "night_reveal",
    "private",
    "secret",
    "whisper",
    "private_message",
)

_PRIVATE_FACADE_SOURCES: frozenset[str] = frozenset(
    {"night_phase_facade", "private", "secret"}
)


def _normalize_dedup_text(text: str) -> str:
    return " ".join(text.split()).casefold()


class SocialDeductionAdapter(BasePromptAdapter):
    """Structured prompt adapter for hidden-role, courtroom, and negotiation games.

    The rendered prompt is ordered for prefix-cache reuse:

    1. Focal identity, private state, and static private reveal episodes
       (for example a Step-0 night reveal).
    2. A complete chronological ledger of mechanical action episodes (never
       truncated by ``max_discussion_episodes`` and append-only).
    3. Volatile per-step blocks: private stance edges, public facade stances
       and contradiction flags, recent public discussion, voice anchors,
       optional tentative plan / board invariants, and finally the current-step
       marker.

    The current step number is deliberately *not* at the top: it changes every
    turn and would invalidate the cached prefix.  It composes cleanly with
    :class:`SituatedPromptAdapter`, which appends its situated subtext /
    response directives after the blocks.
    """

    def __init__(
        self,
        *,
        focal_entity_id: str | None = None,
        action_predicates: Sequence[str] = DEFAULT_ACTION_PREDICATES,
        private_predicates: Sequence[str] = DEFAULT_PRIVATE_PREDICATES,
        max_discussion_episodes: int = 10,
        include_background_edges: bool = False,
        order_episodes_by: EpisodeOrdering = "step",
        deduplicate_voice_against_episodes: bool = True,
        include_tentative_turn_plan: bool = False,
        include_board_invariants: bool = False,
        tentative_turn_plan: str | None = None,
        board_invariants: Sequence[str] | Mapping[str, Any] | str | None = None,
    ) -> None:
        self.focal_entity_id = focal_entity_id
        self.action_predicates: frozenset[str] = frozenset(
            str(predicate).strip().lower()
            for predicate in action_predicates
            if str(predicate).strip()
        )
        self.private_predicates: frozenset[str] = frozenset(
            str(predicate).strip().lower()
            for predicate in private_predicates
            if str(predicate).strip()
        )
        self.max_discussion_episodes: int = max(0, int(max_discussion_episodes))
        self.include_background_edges: bool = bool(include_background_edges)
        self.order_episodes_by: EpisodeOrdering = _validate_episode_ordering(
            order_episodes_by
        )
        self.deduplicate_voice_against_episodes: bool = bool(
            deduplicate_voice_against_episodes
        )
        self.include_tentative_turn_plan: bool = bool(include_tentative_turn_plan)
        self.include_board_invariants: bool = bool(include_board_invariants)
        self._default_tentative_turn_plan = tentative_turn_plan
        self._default_board_invariants = board_invariants

    # -- Shared lookup helpers -------------------------------------------
    def _resolve_focal(self, ctx: StepContext) -> str | None:
        if self.focal_entity_id:
            return self.focal_entity_id
        view = ctx.view
        if isinstance(view, POVView) and view.pov_chain:
            return str(view.pov_chain[0])
        return None

    @staticmethod
    def _label(ctx: StepContext, entity_id: str) -> str:
        return ctx.entity_names.get(entity_id, entity_id)

    @staticmethod
    def _is_private_facade(edge: DirectedEdgeRecord) -> bool:
        state = edge.state or {}
        if state.get("public") is False:
            return True
        source = str(state.get("source", "") or "").lower()
        reason = str(getattr(edge, "reason", "") or "").lower()
        return source in _PRIVATE_FACADE_SOURCES or reason == "night_phase_facade"

    def _private_episode_ids(
        self, ctx: StepContext, focal_id: str | None
    ) -> set[str]:
        view = ctx.view if isinstance(ctx.view, POVView) else None
        common_ids = (
            set(view.common_knowledge_episode_ids) if view is not None else set()
        )
        private_ids: set[str] = set()
        for episode in ctx.episodes:
            episode_id = str(episode.episode_id or "")
            predicate = str(episode.predicate or "").lower()
            metadata = episode.metadata or {}
            if predicate in self.private_predicates:
                private_ids.add(episode_id)
                continue
            if bool(metadata.get("private", False)) or str(
                metadata.get("visibility", "")
            ).lower() in {"private", "secret"}:
                private_ids.add(episode_id)
                continue
            if view is not None and episode_id and episode_id not in common_ids:
                witnesses = list(getattr(episode, "witnesses", ()) or ())
                if len(witnesses) < 2:
                    private_ids.add(episode_id)
                    continue
                if focal_id is not None and focal_id not in witnesses:
                    private_ids.add(episode_id)
                    continue
        return private_ids

    @staticmethod
    def _format_edge_state(edge: DirectedEdgeRecord, keys: Sequence[str]) -> str:
        parts: list[str] = []
        for key in keys:
            if key not in (edge.state or {}):
                continue
            value = edge.state[key]
            if isinstance(value, (list, tuple, set, frozenset)):
                parts.append(
                    f"{key}=[{', '.join(str(item) for item in value)}]"
                )
            else:
                parts.append(f"{key}={value}")
        return ", ".join(parts)

    def _episode_line(
        self,
        ctx: StepContext,
        episode: EpisodeRecord,
        *,
        view: POVView | None,
    ) -> str:
        line = f"- [Step {episode.step} | {episode.predicate}] {episode.summary}"
        if view is not None:
            provenance = view.episode_provenance.get(str(episode.episode_id))
            if provenance is not None and not provenance.is_direct_witness:
                if provenance.recap_completeness == "full":
                    qualifier = "fully reported"
                elif provenance.recap_completeness == "partial":
                    qualifier = "partially reported"
                else:
                    qualifier = "reported"
                line += f" ({qualifier} at Step {provenance.formed_at_step})"
        return line

    # -- Optional pre-computed plan / board invariants -------------------
    def _focal_entity(self, ctx: StepContext, focal_id: str | None):
        if focal_id is None:
            return None
        for entity in (*ctx.entities, *ctx.related_entities):
            if entity.entity_id == focal_id:
                return entity
        return None

    def _tentative_turn_plan_text(self, ctx: StepContext, focal_id: str | None) -> str | None:
        value: Any = getattr(ctx, "tentative_turn_plan", None)
        if value is None and self._default_tentative_turn_plan is not None:
            value = self._default_tentative_turn_plan
        if value is None:
            focal = self._focal_entity(ctx, focal_id)
            if focal is not None:
                value = (focal.state or {}).get("tentative_turn_plan")
                if value is None:
                    value = (getattr(focal, "private_state", {}) or {}).get(
                        "tentative_turn_plan"
                    )
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            text = "\n".join(str(item) for item in value if str(item).strip())
        elif isinstance(value, Mapping):
            text = "\n".join(
                f"- {key}: {item}" for key, item in value.items()
            )
        else:
            text = str(value)
        return text.strip() or None

    def _board_invariants_list(self, ctx: StepContext, focal_id: str | None) -> list[str]:
        raw: Any = getattr(ctx, "board_invariants", None)
        if not raw and self._default_board_invariants is not None:
            raw = self._default_board_invariants
        if not raw:
            focal = self._focal_entity(ctx, focal_id)
            if focal is not None:
                for key in ("board_invariants", "active_board_invariants"):
                    candidate = (focal.state or {}).get(key)
                    if candidate is None:
                        candidate = (getattr(focal, "private_state", {}) or {}).get(key)
                    if candidate:
                        raw = candidate
                        break
        if not raw:
            return []
        if isinstance(raw, Mapping):
            return [f"{key}: {value}" for key, value in raw.items()]
        if isinstance(raw, str):
            return [raw]
        return [str(item) for item in raw if str(item).strip()]

    # -- Rendering -------------------------------------------------------
    def render(self, ctx: StepContext) -> str:
        focal_id = self._resolve_focal(ctx)
        view = ctx.view if isinstance(ctx.view, POVView) else None
        direct_ck_ids = _direct_common_knowledge_episode_ids(ctx)
        all_edges: list[DirectedEdgeRecord] = list(ctx.active_edges)
        if self.include_background_edges:
            all_edges.extend(ctx.background_edges)
        private_episode_ids = self._private_episode_ids(ctx, focal_id)

        # Prefix-cache contract: only the stable focal identity and the
        # append-only mechanical ledger are above the volatile per-step blocks.
        # The current-step header belongs at the bottom; putting it first (as
        # this adapter once did) invalidated the cached prefix on every turn.
        lines: list[str] = []

        # 1. Focal identity (static for the episode)
        lines.append("#### Focal Identity & Private Knowledge:")
        focal_entity = next(
            (
                entity
                for entity in (*ctx.entities, *ctx.related_entities)
                if entity.entity_id == focal_id
            ),
            None,
        )
        if focal_entity is not None:
            lines.append(
                f"- Focal: **{focal_entity.canonical_name}** ({focal_entity.entity_id})"
            )
            state_parts = [
                f"{key}={value}"
                for key, value in focal_entity.state.items()
                if value is not None
            ]
            if state_parts:
                lines.append(f"- Observable state: {', '.join(state_parts)}")
            if focal_entity.private_state:
                private_parts = ", ".join(
                    f"{key}={value}"
                    for key, value in focal_entity.private_state.items()
                    if value is not None
                )
                lines.append(
                    "- Private state [PRIVATE — never reveal directly]: "
                    f"{private_parts}"
                )
        elif focal_id is not None:
            lines.append(f"- Focal: **{self._label(ctx, focal_id)}** ({focal_id})")
        else:
            lines.append("- Focal: (not specified)")

        private_episodes = [
            episode
            for episode in ctx.episodes
            if str(episode.episode_id or "") in private_episode_ids
        ]
        private_stance_edges = [
            edge
            for edge in all_edges
            if edge.relation_type == "stance" and edge.source_id == focal_id
        ]

        # 2. Public action, vote & outcome ledger (append-only, never truncated)
        action_episodes = [
            episode
            for episode in ctx.episodes
            if str(episode.predicate or "").lower() in self.action_predicates
            and str(episode.episode_id or "") not in private_episode_ids
        ]
        action_episodes.sort(
            key=lambda ep: (ep.step, ep.seq, ep.episode_id)
        )
        lines.append("\n#### Public Action, Vote & Outcome Ledger:")
        if action_episodes:
            lines.extend(
                self._episode_line(ctx, episode, view=view)
                for episode in action_episodes
            )
        else:
            lines.append("(none)")

        # 2b. Static private reveal episodes (e.g. the Step-0 night phase).
        # They stay above the step marker so they remain in the cached prefix.
        if private_episodes:
            lines.append("\n#### Private Episodes:")
            lines.append("- Private episodes [PRIVATE — never reveal directly]:")
            for episode in sorted(
                private_episodes,
                key=lambda ep: (ep.step, ep.seq, ep.episode_id),
            ):
                lines.append(
                    f"  - [Step {episode.step} | {episode.predicate}] "
                    f"{episode.summary}"
                )

        # 3. Volatile per-step context starts below the cacheable prefix.
        banner = _format_nested_pov_banner(
            ctx,
            direct_ck_ids=direct_ck_ids,
            item_plural="turns",
            witness_verb="heard",
        )
        if banner:
            lines.append("")
            lines.extend(banner)

        # The current-step marker opens the volatile tail; it is never above
        # the static identity or the append-only ledger.
        lines.append(f"\n### Social Deduction Context (Step {ctx.step})")

        if private_stance_edges:
            lines.append("\n#### Private Stance Edges:")
            lines.append(
                "- Private stance edges [PRIVATE — never reveal directly]:"
            )
            for edge in private_stance_edges:
                detail = self._format_edge_state(
                    edge, ("suspicion", "confidence", "known_side", "evidence")
                )
                suffix = f": {detail}" if detail else ""
                lines.append(
                    f"  - {self._label(ctx, edge.source_id)} → "
                    f"{self._label(ctx, edge.target_id)}{suffix}"
                )

        # 4. Public stances & credibility
        lines.append("\n#### Public Stances & Credibility:")
        public_facades = [
            edge
            for edge in all_edges
            if edge.relation_type == "facade" and not self._is_private_facade(edge)
        ]
        if public_facades:
            for edge in public_facades:
                detail = self._format_edge_state(
                    edge, ("stated_stance", "confidence", "evidence", "committed_targets")
                )
                suffix = f": {detail}" if detail else ""
                lines.append(
                    f"- {self._label(ctx, edge.source_id)} → "
                    f"{self._label(ctx, edge.target_id)} [facade]{suffix}"
                )
        else:
            lines.append("- Public facade stances: (none)")

        contradiction_edges = [
            edge for edge in all_edges if edge.relation_type == "contradiction"
        ]
        if contradiction_edges:
            lines.append("- Contradiction flags:")
            for edge in contradiction_edges:
                state = edge.state or {}
                count = state.get("count", 0)
                latest_kind = state.get("latest_kind", "unknown")
                summary = state.get("latest_summary") or state.get("summary") or ""
                detail = (
                    f"count={count}, latest_kind={latest_kind}"
                    + (f", summary={summary}" if summary else "")
                )
                lines.append(
                    f"  - {self._label(ctx, edge.target_id)} "
                    f"(observed by {self._label(ctx, edge.source_id)}): {detail}"
                )
        else:
            lines.append("- Contradiction flags: (none)")

        # 5. Recent public discussion (bounded tail)
        discussion_episodes = [
            episode
            for episode in ctx.episodes
            if str(episode.predicate or "").lower() not in self.action_predicates
            and str(episode.episode_id or "") not in private_episode_ids
        ]
        discussion_episodes.sort(
            key=lambda ep: (ep.step, ep.seq, ep.episode_id)
        )
        if self.max_discussion_episodes:
            discussion_episodes = discussion_episodes[-self.max_discussion_episodes :]
        else:
            discussion_episodes = []
        lines.append("\n#### Recent Public Discussion:")
        if discussion_episodes:
            lines.extend(
                self._episode_line(ctx, episode, view=view)
                for episode in discussion_episodes
            )
        else:
            lines.append("(none)")

        # 6. Voice anchors
        voice_exemplars = list(ctx.voice_exemplars)
        if (
            voice_exemplars
            and self.deduplicate_voice_against_episodes
            and ctx.episodes
        ):
            summaries = [
                norm
                for episode in ctx.episodes
                if (norm := _normalize_dedup_text(episode.summary))
            ]
            if summaries:
                voice_exemplars = [
                    exemplar
                    for exemplar in voice_exemplars
                    if not (
                        (norm := _normalize_dedup_text(exemplar.text))
                        and any(norm in summary for summary in summaries)
                    )
                ]
        lines.append("\n#### Voice Anchors:")
        if voice_exemplars:
            for exemplar in voice_exemplars:
                lines.append(
                    f'- {exemplar.speaker_id}: "{exemplar.text}"'
                )
        else:
            lines.append("(none)")

        # 7. Per-turn plan / board material, then the current-step marker.
        if self.include_tentative_turn_plan:
            plan_text = self._tentative_turn_plan_text(ctx, focal_id)
            lines.append("\n#### Pre-Computed Tentative Turn Plan:")
            lines.append(plan_text if plan_text else "(none)")

        if self.include_board_invariants:
            invariants = self._board_invariants_list(ctx, focal_id)
            lines.append("\n#### Active Board Invariants:")
            if invariants:
                lines.extend(f"- {item}" for item in invariants)
            else:
                lines.append("(none)")

        return "\n".join(lines)

    def extraction_instructions(self) -> str:
        return (
            "Analyze the social-deduction turn and emit a strict StepDelta JSON diff "
            "that keeps private beliefs, public claims, mechanical actions, and detected "
            "contradictions separate:\n"
            "1. **Private stance edges (`relation_type='stance'`)**: source = focal "
            "participant, target = referenced player, state `suspicion`/`confidence`/"
            "`known_side`/`evidence`. These are private (chain-scoped) beliefs and must "
            "never be rendered as public claims.\n"
            "2. **Public facade edges (`relation_type='facade'`)**: source = speaker, "
            "target = referenced participant, state `stated_stance` in [-1, 1], "
            "`confidence`, `evidence`, and optional `committed_targets` (a list of player "
            "indices, or a list of lists when the speaker states a disjunction such as "
            "`[1, 3] or [1, 4]`). Facade edges describe public speech only.\n"
            "3. **Contradiction observations (`relation_type='contradiction'`)**: source "
            "= focal observer, target = acting participant, state `count`, "
            "`cumulative_severity`, `latest_kind`, and concise `evidence` summaries when "
            "a public commitment conflicts with a later action or public stance reversal.\n"
            "4. **Mechanical actions (`team_proposal`, `team_vote`, `quest_outcome`, or "
            "domain equivalents)**: emit them verbatim with the acting participant, team, "
            "votes, leader, and outcome metadata. These ledger episodes are never omitted.\n"
            "5. **Closed-POV witnessing**: list only participants who physically/observably "
            "witnessed the turn in `participants`/`witnesses`; keep night knowledge, "
            "secret reveals, and private messages chain-scoped via epistemic updates so "
            "they are never leaked into public history."
        )


__all__ = [
    "DEFAULT_ACTION_PREDICATES",
    "DEFAULT_PRIVATE_PREDICATES",
    "SocialDeductionAdapter",
]
