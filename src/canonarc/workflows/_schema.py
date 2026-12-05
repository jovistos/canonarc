"""StepDelta JSON-schema generation for Layer 3 extraction prompts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..models import StepDelta
from ..policy import FuzzyEntityGuardConfig, GraphPolicy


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
    compact: bool = True


@dataclass(frozen=True)
class ExtractionConfig:
    """Layer 3 extraction configuration (schema pruning + fuzzy entity guard)."""

    schema: ExtractionSchemaOptions = field(default_factory=ExtractionSchemaOptions)
    fuzzy_guard: FuzzyEntityGuardConfig = field(default_factory=FuzzyEntityGuardConfig)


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
    opts = (extraction or ExtractionConfig()).schema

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

    return raw_schema
