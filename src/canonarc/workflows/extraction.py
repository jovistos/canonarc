"""Layer 3 extraction toolkit.

Owns prompt rendering, extraction JSON-schema generation, and the deterministic
normalization pass that canonicalizes an extractor-produced :class:`StepDelta`.
Layer 2 (``engine``) must never import this module.

Implementation lives in the private ``_schema``, ``_prompts`` and ``_normalization``
submodules; this module is the stable public facade re-exporting every previous name.
"""

from __future__ import annotations

import hashlib  # noqa: F401
import json  # noqa: F401
from collections.abc import Callable, Sequence  # noqa: F401
from dataclasses import dataclass, field, replace  # noqa: F401
from typing import Any, Literal, Protocol, runtime_checkable  # noqa: F401

from ..engine.snapshot import TimelineSnapshot  # noqa: F401
from ..keys import (  # noqa: F401
    alias_subject_key,
    edge_subject_key,
    is_masked_entity_id,
    parse_alias_subject_key,
    parse_edge_subject_key,
)
from ..models import (  # noqa: F401
    AliasInput,
    EntityRecord,
    EpisodeInput,
    FuzzyEntityMatch,
    StepContext,
    StepDelta,
)
from ..policy import FuzzyEntityGuardConfig, GraphPolicy, WorldPolicy  # noqa: F401
from ..resolver import (  # noqa: F401
    _ignored_duplicate_targets,
    emit_continuity_warning,
    find_fuzzy_entity_match,
    infer_entity_kind_from_id,
)
from ._normalization import (  # noqa: F401
    _apply_fuzzy_guard_to_entity_deltas,
    _build_entity_lookup,
    _build_store_entity_lookup,
    _normalize_and_merge_entity_deltas,
    _normalize_entity_state,
    _normalize_episodes,
    _register_entity_delta_in_lookup,
    normalize_delta_impl,
)
from ._prompts import (  # noqa: F401
    ContextRenderer,
    PromptAdapter,
    build_extraction_messages_impl,
    format_compact_entity_roster,
)
from ._schema import (  # noqa: F401
    DEFAULT_EXTRACTION_INSTRUCTIONS,
    ExtractionConfig,
    ExtractionSchemaOptions,
    _prune_object_props,
    apply_vocabulary_schema_constraints,
    build_extraction_schema,
)
from ._vocabulary import (  # noqa: F401
    VocabularyConfig,
    VocabularyMode,
    VocabularySnapshot,
    canonicalize_vocabulary_token,
    extract_vocabulary_from_snapshot,
    format_fixed_state_keys_block,
    format_vocabulary_block,
)
from .traces import KnownEntityScope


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
    timeline: Any,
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
    timeline: Any,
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
    timeline: Any,
    ctx: StepContext,
    scene_text: str,
    **kwargs: Any,
) -> str:
    """Convenience Layer 3 wrapper returning a single combined extraction prompt."""
    system_prompt, user_prompt = build_extraction_messages_for_timeline(
        timeline, ctx, scene_text, **kwargs
    )
    return f"{system_prompt}\n\n{user_prompt}"
