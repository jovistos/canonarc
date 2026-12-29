from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..models import DirectedEdgeRecord, POVView, StepContext
from ..policy import WorldPolicy
from ..workflows.extraction import (
    ContextRenderer,
    ExtractionConfig,
    ExtractionSchemaOptions,
    PromptAdapter,
    build_extraction_schema,
)
from .formatting import (
    EpisodeOrdering,
    _direct_common_knowledge_episode_ids,
    _format_epistemic_beliefs,
    _format_epistemic_episode_timeline,
    _format_nested_pov_banner,
    _validate_episode_ordering,
)


def format_directed_edge_line(
    edge: DirectedEdgeRecord,
    *,
    id_labels: Mapping[str, str] | None = None,
    include_provenance: bool = False,
) -> str:
    """Formats one directed graph edge for prompt rendering."""
    pairs = ", ".join(f"{k}={v}" for k, v in edge.state.items())
    detail = f": {pairs}" if pairs else ""
    src = id_labels.get(edge.source_id, edge.source_id) if id_labels else edge.source_id
    dst = id_labels.get(edge.target_id, edge.target_id) if id_labels else edge.target_id
    line = f"- {src} → {dst} [{edge.relation_type}]{detail}"
    if include_provenance:
        if edge.reason:
            line += f" (because: {edge.reason})"
        elif edge.caused_by_episode_id:
            line += f" (caused by: {edge.caused_by_episode_id})"
    return line


class BasePromptAdapter:
    """Shared options, edge/epistemic rendering, and ``extraction_schema`` for built-in adapters."""

    schema_options: ExtractionSchemaOptions = ExtractionSchemaOptions()

    def __init__(
        self,
        *,
        include_background_edges: bool = False,
        order_episodes_by: EpisodeOrdering = "step",
        show_awareness: bool = False,
        show_ignorant: bool = False,
    ) -> None:
        self.include_background_edges: bool = include_background_edges
        self.order_episodes_by: EpisodeOrdering = _validate_episode_ordering(
            order_episodes_by
        )
        self.show_awareness: bool = show_awareness
        self.show_ignorant: bool = show_ignorant

    def extraction_schema(self, config: WorldPolicy) -> dict[str, Any]:
        extraction = ExtractionConfig(schema=self.schema_options)
        return build_extraction_schema(config.graph, extraction)

    def _render_epistemic_context(
        self,
        ctx: StepContext,
        *,
        header: str,
        entities_heading: str,
        active_edges_heading: str,
        background_edges_heading: str,
        episodes_heading: str,
        step_label: str,
        step_label_plural: str,
        item_plural: str,
        witness_verb: str,
        gap_unit_singular: str,
        gap_unit_plural: str,
        private_label: str = "private",
        include_entity_reason: bool = False,
        include_edge_provenance: bool = False,
        use_entity_names_in_edges: bool = False,
    ) -> list[str]:
        """Shared epistemic-safe context renderer used by Conversational and NarrativeToM adapters."""
        lines: list[str] = [header]
        direct_ck_ids = _direct_common_knowledge_episode_ids(ctx)
        lines.extend(
            _format_nested_pov_banner(
                ctx,
                direct_ck_ids=direct_ck_ids,
                item_plural=item_plural,
                witness_verb=witness_verb,
            )
        )

        if ctx.entities:
            lines.append(f"\n#### {entities_heading}:")
            for e in ctx.entities:
                state_parts = [f"{k}={v}" for k, v in e.state.items() if v is not None]
                detail = f" ({', '.join(state_parts)})" if state_parts else ""
                if e.private_state:
                    priv_parts = [
                        f"{k}={v}" for k, v in e.private_state.items() if v is not None
                    ]
                    if priv_parts:
                        detail += f" [{private_label}: {', '.join(priv_parts)}]"
                if include_entity_reason and e.reason:
                    detail += f" [reason: {e.reason}]"
                lines.append(f"- **{e.canonical_name}** ({e.entity_id}){detail}")

        id_labels = ctx.entity_names if use_entity_names_in_edges else None
        if ctx.active_edges:
            lines.append(f"\n#### {active_edges_heading}:")
            for edge in ctx.active_edges:
                lines.append(
                    format_directed_edge_line(
                        edge,
                        id_labels=id_labels,
                        include_provenance=include_edge_provenance,
                    )
                )

        if self.include_background_edges and ctx.background_edges:
            lines.append(f"\n#### {background_edges_heading}:")
            for edge in ctx.background_edges:
                lines.append(
                    format_directed_edge_line(
                        edge,
                        id_labels=id_labels,
                        include_provenance=include_edge_provenance,
                    )
                )

        belief_lines = _format_epistemic_beliefs(ctx, step_label=step_label)
        if belief_lines:
            lines.append("\n#### Character Beliefs & Misconceptions:")
            lines.extend(belief_lines)

        show_gaps = (
            self.order_episodes_by == "step"
            and isinstance(ctx.view, POVView)
            and bool(ctx.view.episode_gaps)
        )
        if ctx.episodes or show_gaps:
            lines.append(f"\n#### {episodes_heading}:")
            lines.extend(
                _format_epistemic_episode_timeline(
                    ctx,
                    order_by=self.order_episodes_by,
                    show_awareness=self.show_awareness,
                    show_ignorant=self.show_ignorant,
                    direct_ck_ids=direct_ck_ids,
                    step_label=step_label,
                    step_label_plural=step_label_plural,
                    gap_unit_singular=gap_unit_singular,
                    gap_unit_plural=gap_unit_plural,
                )
            )
        return lines


__all__ = [
    "BasePromptAdapter",
    "ContextRenderer",
    "PromptAdapter",
    "format_directed_edge_line",
]
