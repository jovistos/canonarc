"""Prompt rendering and compact entity-roster formatting for Layer 3 extraction."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Protocol, runtime_checkable

from ..engine.snapshot import TimelineSnapshot
from ..keys import is_masked_entity_id
from ..models import EntityRecord, StepContext
from ..policy import GraphPolicy, WorldPolicy
from ._schema import (
    DEFAULT_EXTRACTION_INSTRUCTIONS,
    ExtractionConfig,
    apply_vocabulary_schema_constraints,
    build_extraction_schema,
)
from ._vocabulary import (
    VocabularyConfig,
    extract_vocabulary_from_snapshot,
    format_fixed_state_keys_block,
    format_vocabulary_block,
)
from .traces import KnownEntityScope


@runtime_checkable
class ContextRenderer(Protocol):
    """Renders a :class:`StepContext` into prompt text (pure, adapter-owned rendering)."""

    def render(self, ctx: StepContext) -> str: ...


@runtime_checkable
class PromptAdapter(ContextRenderer, Protocol):
    """Layer 3 LLM adapter pairing context rendering with extraction instructions & schema.

    Owned by the Layer 3 extraction toolkit; Layer 2 code never needs to import or
    type against this protocol.
    """

    def extraction_instructions(self) -> str: ...

    def extraction_schema(self, config: WorldPolicy) -> dict[str, Any]: ...


def format_compact_entity_roster(
    snapshot: TimelineSnapshot,
    ctx: StepContext,
    *,
    seen_entity_ids: set[str],
    scope: KnownEntityScope,
    max_roster_entities: int | None = None,
) -> tuple[str, str] | None:
    """Builds a terse cast/entity roster for out-of-scene active entities on ctx.timeline_id."""
    if scope == "scene":
        return None
    if max_roster_entities is not None and max_roster_entities < 0:
        raise ValueError("max_roster_entities must be non-negative.")

    candidates: list[EntityRecord] = []
    for e in snapshot.entities:
        if is_masked_entity_id(e.entity_id) or e.entity_id in seen_entity_ids:
            continue
        if scope == "characters_compact" and e.kind != "character":
            continue
        candidates.append(e)

    if not candidates or max_roster_entities == 0:
        return None

    if max_roster_entities is not None and len(candidates) > max_roster_entities:
        candidates.sort(key=lambda e: (-e.revision_count, -e.valid_from_step, e.entity_id))
        candidates = candidates[:max_roster_entities]

    candidates.sort(key=lambda e: (e.valid_from_step, e.entity_id))

    def _entry_str(ent: EntityRecord) -> str:
        names: list[str] = []
        canon = ent.canonical_name.strip()
        if canon:
            names.append(canon)
        target_name = ent.base_attributes.get("target_name")
        if isinstance(target_name, str) and target_name.strip():
            tname = target_name.strip()
            if not any(n.lower() == tname.lower() for n in names):
                names.append(tname)
        label = "/".join(names) if names else ent.entity_id
        return f"{ent.entity_id}={label}"

    if scope == "characters_compact":
        header = (
            "### Other Known Characters (reference only — NOT necessarily in this scene; "
            "reuse these exact entity_ids if any reappear under a new name or epithet):"
        )
        body = ", ".join(_entry_str(e) for e in candidates)
        return header, body

    grouped: dict[str, list[EntityRecord]] = {}
    for e in candidates:
        grouped.setdefault(e.kind or "entity", []).append(e)
    kind_order = sorted(grouped.keys(), key=lambda k: (0 if k == "character" else 1, k))
    lines = [
        f"{kind}: {', '.join(_entry_str(e) for e in grouped[kind])}"
        for kind in kind_order
    ]
    header = (
        "### Other Known Entities (reference only — NOT necessarily in this scene; "
        "reuse these exact entity_ids if any reappear under a new name or epithet):"
    )
    return header, "\n".join(lines)


def _build_extraction_system_prompt(
    policy: WorldPolicy,
    graph: GraphPolicy,
    adapter: PromptAdapter | None,
    extraction: ExtractionConfig,
    compact_schema: bool | None,
) -> str:
    raw_schema = (
        apply_vocabulary_schema_constraints(
            deepcopy(adapter.extraction_schema(policy)),
            graph,
            extraction.vocabulary,
        )
        if adapter is not None
        else build_extraction_schema(graph, extraction)
    )
    use_compact = (
        extraction.schema.compact if compact_schema is None else compact_schema
    )

    schema_json = (
        json.dumps(raw_schema, separators=(",", ":"))
        if use_compact
        else json.dumps(raw_schema, indent=2)
    )
    instructions = (
        adapter.extraction_instructions()
        if adapter is not None
        else DEFAULT_EXTRACTION_INSTRUCTIONS
    )
    system_prompt = (
        f"{instructions}\n\n### Target StepDelta JSON Schema:\n\n{schema_json}"
    )
    fixed_state_keys = format_fixed_state_keys_block(extraction.vocabulary)
    if fixed_state_keys is not None:
        state_header, state_body = fixed_state_keys
        system_prompt = f"{system_prompt}\n\n{state_header}\n{state_body}"
    return system_prompt


def _collect_known_entity_lines(ctx: StepContext) -> tuple[list[str], set[str]]:
    seen_entity_ids: set[str] = set()
    entity_lines: list[str] = []
    for e in (*ctx.entities, *ctx.related_entities):
        if e.is_masked or is_masked_entity_id(e.entity_id) or e.entity_id in seen_entity_ids:
            continue
        seen_entity_ids.add(e.entity_id)
        entity_lines.append(f"- {e.entity_id} (name: {e.canonical_name}, kind: {e.kind})")
    return entity_lines, seen_entity_ids


def _collect_episode_lines(ctx: StepContext, graph: GraphPolicy) -> list[str]:
    return (
        [
            f"- {ep.episode_id} (step {ep.step}): {ep.summary}"
            for ep in ctx.episodes
            if ep.episode_id
        ]
        if graph.has_tier(6)
        else []
    )


def _build_extraction_user_prompt(
    snapshot: TimelineSnapshot,
    ctx: StepContext,
    scene_text: str,
    *,
    graph: GraphPolicy,
    vocabulary: VocabularyConfig | None = None,
    known_entity_scope: KnownEntityScope,
    max_roster_entities: int | None,
    prev_text: str,
    next_text: str,
) -> str:
    entity_lines, seen_entity_ids = _collect_known_entity_lines(ctx)
    episode_lines = _collect_episode_lines(ctx, graph)
    eff_vocabulary = vocabulary or VocabularyConfig()

    user_parts = [
        "### Known Entity IDs (use exact entity_id values, not display names):",
        "\n".join(entity_lines) if entity_lines else "(none)",
    ]
    compact_roster = format_compact_entity_roster(
        snapshot,
        ctx,
        seen_entity_ids=seen_entity_ids,
        scope=known_entity_scope,
        max_roster_entities=max_roster_entities,
    )
    if compact_roster is not None:
        roster_header, roster_body = compact_roster
        user_parts.append(roster_header)
        user_parts.append(roster_body)
    if eff_vocabulary.mode == "reuse_or_mint":
        vocab_snapshot = extract_vocabulary_from_snapshot(
            snapshot, eff_vocabulary, graph=graph
        )
        vocab_block = format_vocabulary_block(
            vocab_snapshot, eff_vocabulary, graph=graph
        )
        if vocab_block is not None:
            vocab_header, vocab_body = vocab_block
            user_parts.append(vocab_header)
            user_parts.append(vocab_body)
    if episode_lines:
        user_parts.append("### Recent Episode IDs (for caused_by_episode_id or EpistemicUpdate):")
        user_parts.append("\n".join(episode_lines))
    has_halo = bool(prev_text.strip() or next_text.strip())
    if prev_text.strip():
        user_parts.append(
            "### Preceding Context (Already Committed — Use ONLY to resolve pronouns like he/she/they; DO NOT re-extract events):"
        )
        user_parts.append(prev_text.strip())
    if has_halo:
        user_parts.append(
            "### Target Scene Chunk (EXTRACT ONLY state changes and episodes occurring in THIS text):"
        )
    else:
        user_parts.append("### Scene Text to Extract From:")
    user_parts.append(scene_text)
    if next_text.strip():
        user_parts.append(
            "### Following Context (Read-Only Lookahead — Use ONLY to identify speakers/addressees of trailing dialogue; DO NOT extract future events):"
        )
        user_parts.append(next_text.strip())
    return "\n\n".join(user_parts)


def build_extraction_messages_impl(
    snapshot: TimelineSnapshot,
    policy: WorldPolicy,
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
    """Builds prefix-cache-friendly (system_prompt, user_prompt) extraction messages."""
    if known_entity_scope not in ("scene", "characters_compact", "all_compact"):
        raise ValueError(
            f"Unsupported known_entity_scope: {known_entity_scope!r}. "
            "Expected 'scene', 'characters_compact', or 'all_compact'."
        )

    graph = policy.graph
    eff_extraction = extraction or ExtractionConfig()
    system_prompt = _build_extraction_system_prompt(
        policy, graph, adapter, eff_extraction, compact_schema
    )
    user_prompt = _build_extraction_user_prompt(
        snapshot,
        ctx,
        scene_text,
        graph=graph,
        vocabulary=eff_extraction.vocabulary,
        known_entity_scope=known_entity_scope,
        max_roster_entities=max_roster_entities,
        prev_text=prev_text,
        next_text=next_text,
    )
    return system_prompt, user_prompt
