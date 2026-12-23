"""StepDelta JSON-schema generation for Layer 3 extraction prompts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..models import StepDelta
from ..policy import FuzzyEntityGuardConfig, GraphPolicy
from ._vocabulary import VocabularyConfig


@dataclass(frozen=True)
class ExtractionSchemaOptions:
    """Declarative controls for pruning the StepDelta JSON schema sent to LLM extractors.

    Engine-managed / retrieval-only fields live on :class:`EpisodeRecord`, so the
    extraction schema is built from :class:`EpisodeInput` and never needs string-level
    field stripping.
    """

    include_aliases: bool = True
    include_base_attributes: bool = True
    include_entity_removal: bool = True
    include_flashbacks: bool = True
    include_hierarchy: bool = True
    include_salience: bool = True
    include_metadata: bool = False
    include_epistemic_advanced: bool = False
    include_commitments: bool = False
    include_temporal_lifecycle: bool = False
    compact: bool = True


@dataclass(frozen=True)
class ExtractionConfig:
    """Layer 3 extraction configuration (schema pruning + fuzzy entity guard)."""

    schema: ExtractionSchemaOptions = field(default_factory=ExtractionSchemaOptions)
    fuzzy_guard: FuzzyEntityGuardConfig = field(default_factory=FuzzyEntityGuardConfig)
    vocabulary: VocabularyConfig = field(default_factory=VocabularyConfig)


DEFAULT_EXTRACTION_INSTRUCTIONS = (
    "Extract a StepDelta JSON object capturing any new or updated entities, "
    "directed relationship edges, discrete narrative episodes, and epistemic belief updates "
    "introduced in the scene. Reuse exact canonical entity_ids from the provided roster."
)


def _prune_object_props(schema_obj: dict[str, Any] | None, keys: Sequence[str]) -> None:
    if not isinstance(schema_obj, dict):
        return
    props = schema_obj.get("properties")
    if isinstance(props, dict):
        for k in keys:
            props.pop(k, None)
    req = schema_obj.get("required")
    if isinstance(req, list):
        removed = set(keys)
        new_req = [r for r in req if r not in removed]
        if new_req:
            schema_obj["required"] = new_req
        else:
            schema_obj.pop("required", None)


def _set_string_enum(schema_prop: Any, values: Sequence[str]) -> None:
    """Places ``enum`` on the string branch of a (possibly nullable) property schema."""
    if not isinstance(schema_prop, dict):
        return
    any_of = schema_prop.get("anyOf")
    if isinstance(any_of, list):
        for branch in any_of:
            if isinstance(branch, dict) and branch.get("type") == "string":
                branch["enum"] = list(values)
                return
        return
    if schema_prop.get("type") in (None, "string"):
        schema_prop["enum"] = list(values)


def apply_vocabulary_schema_constraints(
    raw_schema: dict[str, Any],
    graph: GraphPolicy,
    vocabulary: VocabularyConfig,
) -> dict[str, Any]:
    """Applies static ``mode="fixed"`` vocabulary enums to a StepDelta JSON schema.

    This is a strict no-op outside ``mode="fixed"``. It mutates ``raw_schema`` in
    place and returns it; callers that must not mutate an adapter-owned schema
    should pass a copy. Nullable fields (notably ``EntityDelta.kind``) receive the
    enum only on their string branch, so ``null`` remains valid JSON Schema.
    """
    if vocabulary.mode != "fixed":
        return raw_schema

    defs = raw_schema.get("$defs")
    if not isinstance(defs, dict):
        return raw_schema

    if vocabulary.seed_entity_kinds:
        entity_delta = defs.get("EntityDelta")
        if isinstance(entity_delta, dict):
            props = entity_delta.get("properties")
            if isinstance(props, dict):
                _set_string_enum(props.get("kind"), vocabulary.seed_entity_kinds)

    if vocabulary.seed_relation_types and graph.has_tier(2):
        edge_delta = defs.get("EdgeDelta")
        if isinstance(edge_delta, dict):
            props = edge_delta.get("properties")
            if isinstance(props, dict):
                _set_string_enum(props.get("relation_type"), vocabulary.seed_relation_types)

    if vocabulary.seed_episode_predicates and graph.has_tier(6):
        episode_input = defs.get("EpisodeInput")
        if isinstance(episode_input, dict):
            props = episode_input.get("properties")
            if isinstance(props, dict):
                _set_string_enum(props.get("predicate"), vocabulary.seed_episode_predicates)

    return raw_schema


def build_extraction_schema(
    graph: GraphPolicy | None = None,
    extraction: ExtractionConfig | None = None,
) -> dict[str, Any]:
    """Builds a pruned StepDelta JSON schema for LLM extraction.

    The schema is derived from write-side models (:class:`EpisodeInput`), so
    engine-managed / retrieval-only episode fields are absent by construction.
    Disabled tiers and optional fields are pruned according to ``graph`` and
    ``extraction``.
    """
    eff_graph = graph or GraphPolicy()
    eff_extraction = extraction or ExtractionConfig()
    opts = eff_extraction.schema

    raw_schema = StepDelta.model_json_schema()
    defs = raw_schema.get("$defs", {})

    # Tier-based pruning
    if not eff_graph.has_tier(6):
        _prune_object_props(
            raw_schema,
            ("episodes", "epistemic_updates", "is_flashback", "story_time", "chapter_id", "scene_id"),
        )
        defs.pop("EpisodeInput", None)
        defs.pop("EpistemicUpdate", None)
    if not eff_graph.has_tier(2):
        _prune_object_props(raw_schema, ("edges",))
        defs.pop("EdgeDelta", None)

    # Declarative ExtractionSchemaOptions pruning
    if not opts.include_aliases:
        _prune_object_props(defs.get("EntityDelta"), ("add_aliases", "remove_aliases"))
        defs.pop("AliasInput", None)
    if not opts.include_base_attributes:
        _prune_object_props(defs.get("EntityDelta"), ("base_attributes",))
    if not opts.include_entity_removal:
        _prune_object_props(defs.get("EntityDelta"), ("remove", "merge_state"))
        _prune_object_props(defs.get("EdgeDelta"), ("remove", "merge"))
    if not opts.include_flashbacks:
        _prune_object_props(raw_schema, ("is_flashback", "story_time"))
        _prune_object_props(defs.get("EpisodeInput"), ("story_time",))
    if not opts.include_hierarchy:
        _prune_object_props(raw_schema, ("chapter_id", "scene_id"))
        _prune_object_props(defs.get("EpisodeInput"), ("chapter_id", "scene_id"))
    if not opts.include_salience:
        _prune_object_props(defs.get("EpisodeInput"), ("salience",))
    if not opts.include_metadata:
        _prune_object_props(defs.get("EpisodeInput"), ("metadata",))
        _prune_object_props(defs.get("EpistemicUpdate"), ("metadata",))
    if not opts.include_epistemic_advanced:
        _prune_object_props(defs.get("EpistemicUpdate"), ("representation", "as_of_step"))
    if not opts.include_commitments:
        _prune_object_props(raw_schema, ("commitments",))
        defs.pop("CommitmentRecord", None)
    if not opts.include_temporal_lifecycle:
        lifecycle_fields = (
            "valid_until_step",
            "invalidated_by_predicates",
            "salience_half_life",
        )
        _prune_object_props(defs.get("EntityDelta"), lifecycle_fields)
        _prune_object_props(defs.get("EdgeDelta"), lifecycle_fields)

    return apply_vocabulary_schema_constraints(
        raw_schema, eff_graph, eff_extraction.vocabulary
    )
