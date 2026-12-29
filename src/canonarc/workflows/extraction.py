"""Layer 3 extraction toolkit.

Owns prompt rendering, extraction JSON-schema generation, and the deterministic
normalization pass that canonicalizes an extractor-produced :class:`StepDelta`.
Layer 2 (``engine``) must never import this module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from ..models import FuzzyEntityMatch, StepContext, StepDelta
from ..policy import WorldPolicy
from ._normalization import normalize_delta_impl
from ._prompts import (
    ContextRenderer,
    PromptAdapter,
    build_extraction_messages_impl,
    format_compact_entity_roster,
)
from ._schema import (
    DEFAULT_EXTRACTION_INSTRUCTIONS,
    ExtractionConfig,
    ExtractionSchemaOptions,
    apply_vocabulary_schema_constraints,
    build_extraction_schema,
)
from ._vocabulary import (
    VocabularyConfig,
    VocabularyMode,
    VocabularySnapshot,
    canonicalize_vocabulary_token,
    extract_vocabulary_from_snapshot,
    format_fixed_state_keys_block,
    format_vocabulary_block,
)
from .traces import KnownEntityScope

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


def _needs_vocabulary_snapshot_edges(
    policy: WorldPolicy,
    vocabulary: VocabularyConfig | None,
) -> bool:
    """True only when causal vocabulary harvesting needs Tier 2 snapshot edges."""
    return bool(
        vocabulary is not None
        and vocabulary.mode == "reuse_or_mint"
        and policy.graph.has_tier(2)
    )


def _needs_snapshot_edges(
    policy: WorldPolicy,
    extraction: ExtractionConfig | None,
) -> bool:
    """Extraction-config-aware wrapper around :func:`_needs_vocabulary_snapshot_edges`."""
    return _needs_vocabulary_snapshot_edges(
        policy, extraction.vocabulary if extraction is not None else None
    )


def _needs_vocabulary_snapshot_episodes(
    policy: WorldPolicy,
    vocabulary: VocabularyConfig | None,
) -> bool:
    """True only when causal vocabulary harvesting needs Tier 6 snapshot episodes."""
    return bool(
        vocabulary is not None
        and vocabulary.mode == "reuse_or_mint"
        and vocabulary.include_episode_predicates
        and policy.graph.has_tier(6)
    )


def _needs_snapshot_episodes(
    policy: WorldPolicy,
    extraction: ExtractionConfig | None,
) -> bool:
    """Extraction-config-aware wrapper around :func:`_needs_vocabulary_snapshot_episodes`."""
    return _needs_vocabulary_snapshot_episodes(
        policy, extraction.vocabulary if extraction is not None else None
    )


def normalize_delta_for_timeline(
    timeline: Timeline,
    delta: StepDelta,
    *,
    step: int | None = None,
    fuzzy_match_max_edit_distance: int | None = None,
    fuzzy_match_mode: Literal["canonicalize", "warn"] | None = None,
    fuzzy_match_record_alias: bool | None = None,
    matches_out: list[FuzzyEntityMatch] | None = None,
    vocabulary: VocabularyConfig | None = None,
) -> StepDelta:
    """Convenience Layer 3 wrapper applying :func:`normalize_delta_impl` to a Timeline handle."""
    include_edges = _needs_vocabulary_snapshot_edges(timeline.policy, vocabulary)
    include_episodes = _needs_vocabulary_snapshot_episodes(
        timeline.policy, vocabulary
    )
    return normalize_delta_impl(
        timeline.snapshot(
            step,
            include_edges=include_edges,
            include_episodes=include_episodes,
        ),
        delta,
        step=step,
        fuzzy_match_max_edit_distance=fuzzy_match_max_edit_distance,
        fuzzy_match_mode=fuzzy_match_mode,
        fuzzy_match_record_alias=fuzzy_match_record_alias,
        matches_out=matches_out,
        vocabulary=vocabulary,
    )


def build_extraction_messages_for_timeline(
    timeline: Timeline,
    ctx: StepContext,
    scene_text: str,
    *,
    adapter: PromptAdapter | None = None,
    extraction: ExtractionConfig | None = None,
    prev_text: str = "",
    next_text: str = "",
    compact_schema: bool | None = None,
    known_entity_scope: KnownEntityScope = "scene",
    max_roster_entities: int | None = None,
) -> tuple[str, str]:
    """Convenience Layer 3 wrapper building extraction messages from a Timeline handle."""
    return build_extraction_messages_impl(
        timeline.snapshot(
            max(0, ctx.step - 1),
            include_edges=_needs_snapshot_edges(timeline.policy, extraction),
            include_episodes=_needs_snapshot_episodes(timeline.policy, extraction),
        ),
        timeline.policy,
        ctx,
        scene_text,
        adapter=adapter,
        extraction=extraction,
        prev_text=prev_text,
        next_text=next_text,
        compact_schema=compact_schema,
        known_entity_scope=known_entity_scope,
        max_roster_entities=max_roster_entities,
    )


def build_extraction_prompt_for_timeline(
    timeline: Timeline,
    ctx: StepContext,
    scene_text: str,
    **kwargs: Any,
) -> str:
    """Convenience Layer 3 wrapper returning a single combined extraction prompt."""
    system_prompt, user_prompt = build_extraction_messages_for_timeline(
        timeline, ctx, scene_text, **kwargs
    )
    return f"{system_prompt}\n\n{user_prompt}"


__all__ = [
    "DEFAULT_EXTRACTION_INSTRUCTIONS",
    "ContextRenderer",
    "ExtractionConfig",
    "ExtractionSchemaOptions",
    "KnownEntityScope",
    "PromptAdapter",
    "VocabularyConfig",
    "VocabularyMode",
    "VocabularySnapshot",
    "apply_vocabulary_schema_constraints",
    "build_extraction_messages_for_timeline",
    "build_extraction_messages_impl",
    "build_extraction_prompt_for_timeline",
    "build_extraction_schema",
    "canonicalize_vocabulary_token",
    "extract_vocabulary_from_snapshot",
    "format_compact_entity_roster",
    "format_fixed_state_keys_block",
    "format_vocabulary_block",
    "normalize_delta_for_timeline",
    "normalize_delta_impl",
]
