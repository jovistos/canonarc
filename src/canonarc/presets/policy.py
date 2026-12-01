from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from ..episodic import EpisodicScoringPolicy
from ..models import StepContext, StepDelta


class TierProfile(str, Enum):
    """Built-in declarative tier profiles for CanonArcEngine."""

    LEXICON_ONLY = "lexicon_only"  # Tiers 1 + 4 (base attributes + temporal/alias coreference)
    STATE_ONLY = "state_only"      # Tiers 1-4 (adds directed edges + rolling state deltas)
    FULL = "full"                  # Tiers 1-6 (adds Voice Bank + Episodic Memory/POV)


ALL_TIERS: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6})

PROFILE_TIERS: dict[TierProfile, frozenset[int]] = {
    TierProfile.LEXICON_ONLY: frozenset({1, 4}),
    TierProfile.STATE_ONLY: frozenset({1, 2, 3, 4}),
    TierProfile.FULL: ALL_TIERS,
}


@dataclass(frozen=True)
class ExtractionSchemaOptions:
    """Declarative controls for pruning the StepDelta JSON schema sent to LLM extractors.

    Engine-managed / retrieval-only fields (``timeline_id``, ``step``, ``match_score``,
    ``consolidated_from``, ``valid_from_step``, ``valid_to_step``) are always stripped
    from extraction schemas regardless of these flags.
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
class SchemaPolicy:
    """Declarative domain policy controlling active tiers, edge layering, disguise keys, and voice ranking.

    Allows any domain (interactive fiction, localization, non-fiction glossary translation,
    financial/social simulations, healthcare, etc.) to enable/disable architectural tiers
    and customize which state/metadata keys act as hard filters vs. soft boosts without
    modifying the core engine or VoiceBank.
    """

    profile: TierProfile = TierProfile.FULL
    enabled_tiers: frozenset[int] | None = None
    edge_layer_order: tuple[str, ...] = ("stance", "facade")
    facade_relation: str = "facade"
    entity_disguise_key: str = "disguise"
    exemplar_persona_key: str = "persona"
    masked_entity_kind: str = "character"
    hard_filter_keys: tuple[str, ...] = ("register",)
    soft_boost_weights: dict[str, float] = field(default_factory=lambda: {"tone": 0.15})
    addressee_boost: float = 0.10
    quality_weight: float = 0.05
    fallback_on_empty_hard_filter: bool = True
    hard_filter_mismatch_penalty: float = 0.25
    hard_filter_fallback_note: str = "[Note: different {keys}]"
    episodic_policy: EpisodicScoringPolicy = field(default_factory=EpisodicScoringPolicy)
    extraction_schema: ExtractionSchemaOptions = field(default_factory=ExtractionSchemaOptions)

    def __post_init__(self) -> None:
        if not isinstance(self.profile, TierProfile):
            object.__setattr__(self, "profile", TierProfile(self.profile))
        if self.enabled_tiers is not None:
            tiers = frozenset(int(t) for t in self.enabled_tiers)
            invalid = tiers - ALL_TIERS
            if invalid:
                raise ValueError(
                    f"Invalid tier(s) in enabled_tiers: {sorted(invalid)}. Expected values in 1..6."
                )
            if 1 not in tiers:
                raise ValueError("Tier 1 (base entities) must remain enabled in SchemaPolicy.")
            object.__setattr__(self, "enabled_tiers", tiers)

    @property
    def active_tiers(self) -> frozenset[int]:
        if self.enabled_tiers is not None:
            return self.enabled_tiers
        return PROFILE_TIERS[self.profile]

    def has_tier(self, tier: int) -> bool:
        return tier in self.active_tiers

    @classmethod
    def lexicon_only(cls, **kwargs: Any) -> SchemaPolicy:
        """Creates a LEXICON_ONLY policy (Tiers 1 + 4: glossary, aliases, inflections, checkpoints)."""
        return cls(profile=TierProfile.LEXICON_ONLY, **kwargs)

    @classmethod
    def state_only(cls, **kwargs: Any) -> SchemaPolicy:
        """Creates a STATE_ONLY policy (Tiers 1-4: entities, aliases, edges, rolling state)."""
        return cls(profile=TierProfile.STATE_ONLY, **kwargs)

    @classmethod
    def full(cls, **kwargs: Any) -> SchemaPolicy:
        """Creates a FULL policy (Tiers 1-6: complete narrative memory with voice & episodes)."""
        return cls(profile=TierProfile.FULL, **kwargs)

    @classmethod
    def with_tiers(cls, tiers: Iterable[int], **kwargs: Any) -> SchemaPolicy:
        """Creates a policy with an explicit custom subset of active tiers."""
        return cls(enabled_tiers=frozenset(int(t) for t in tiers), **kwargs)


DEFAULT_SCHEMA_POLICY = SchemaPolicy()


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


def build_extraction_schema(policy: SchemaPolicy | None = None) -> dict[str, Any]:
    """Builds a pruned StepDelta JSON schema for LLM extraction according to ``policy``.

    Always strips engine-managed / retrieval-only fields (``timeline_id``, ``step``,
    ``consolidated_from``, ``match_score`` on ``EpisodeRecord``; ``valid_from_step``,
    ``valid_to_step`` on ``AliasRecord``), then prunes disabled tiers and optional
    fields configured in ``policy.extraction_schema``.
    """
    eff_policy = policy or DEFAULT_SCHEMA_POLICY
    opts = eff_policy.extraction_schema

    raw_schema = StepDelta.model_json_schema()
    defs = raw_schema.get("$defs", {})

    # Always strip engine-managed / retrieval-only fields
    _prune_object_props(
        defs.get("EpisodeRecord"),
        ("timeline_id", "step", "seq", "consolidated_from", "match_score"),
    )
    _prune_object_props(
        defs.get("AliasRecord"),
        ("valid_from_step", "valid_to_step"),
    )

    # Tier-based pruning
    if not eff_policy.has_tier(6):
        _prune_object_props(
            raw_schema,
            ("episodes", "epistemic_updates", "is_flashback", "story_time", "chapter_id", "scene_id"),
        )
        defs.pop("EpisodeRecord", None)
        defs.pop("EpistemicUpdate", None)
    if not eff_policy.has_tier(2):
        _prune_object_props(raw_schema, ("edges",))
        defs.pop("EdgeDelta", None)

    # Declarative ExtractionSchemaOptions pruning
    if not opts.include_aliases:
        _prune_object_props(defs.get("EntityDelta"), ("add_aliases", "remove_aliases"))
        defs.pop("AliasRecord", None)
    if not opts.include_base_attributes:
        _prune_object_props(defs.get("EntityDelta"), ("base_attributes",))
    if not opts.include_entity_removal:
        _prune_object_props(defs.get("EntityDelta"), ("remove", "merge_state"))
        _prune_object_props(defs.get("EdgeDelta"), ("remove", "merge"))
    if not opts.include_flashbacks:
        _prune_object_props(raw_schema, ("is_flashback", "story_time"))
        _prune_object_props(defs.get("EpisodeRecord"), ("story_time",))
    if not opts.include_hierarchy:
        _prune_object_props(raw_schema, ("chapter_id", "scene_id"))
        _prune_object_props(defs.get("EpisodeRecord"), ("chapter_id", "scene_id"))
    if not opts.include_salience:
        _prune_object_props(defs.get("EpisodeRecord"), ("salience",))
    if not opts.include_metadata:
        _prune_object_props(defs.get("EpisodeRecord"), ("metadata",))
        _prune_object_props(defs.get("EpistemicUpdate"), ("metadata",))
    if not opts.include_epistemic_advanced:
        _prune_object_props(defs.get("EpistemicUpdate"), ("representation", "as_of_step"))

    return raw_schema


class DomainPreset(Protocol):
    """Interface for rendering StepContext into prompt blocks and formatting extraction instructions."""

    policy: SchemaPolicy

    def format_prompt_context(self, ctx: StepContext) -> str: ...
    def extraction_instructions(self) -> str: ...
