from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..policy import GraphPolicy, VoicePolicy, WorldPolicy
from ..workflows.extraction import ExtractionSchemaOptions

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

__all__ = [
    "DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS",
    "conversational_config",
    "interactive_fiction_config",
    "narrative_tom_config",
    "simulation_config",
    "social_deduction_config",
    "translation_config",
]


def translation_config(**overrides: Any) -> WorldPolicy:
    """Pure ``WorldPolicy`` factory for the literary/localization domain (full tiers)."""
    return replace(WorldPolicy.full(), **overrides)


def interactive_fiction_config(**overrides: Any) -> WorldPolicy:
    """Pure ``WorldPolicy`` factory for interactive fiction / RPG dialogue (full tiers)."""
    return replace(WorldPolicy.full(), **overrides)


def simulation_config(**overrides: Any) -> WorldPolicy:
    """Pure ``WorldPolicy`` factory for multi-agent simulations (stance/tone voice boosts)."""
    base = WorldPolicy(
        graph=GraphPolicy.full(),
        voice=VoicePolicy(
            hard_filter_keys=(),
            soft_boost_weights=(("stance", 0.15), ("tone", 0.10)),
        ),
    )
    return replace(base, **overrides)


def conversational_config(**overrides: Any) -> WorldPolicy:
    """Pure ``WorldPolicy`` factory for multi-party conversational / Theory-of-Mind transcripts."""
    base = WorldPolicy(
        graph=GraphPolicy.full(),
        voice=VoicePolicy(
            hard_filter_keys=(),
            soft_boost_weights=(("tone", 0.10),),
        ),
    )
    return replace(base, **overrides)


def social_deduction_config(**overrides: Any) -> WorldPolicy:
    """Pure ``WorldPolicy`` factory for hidden-role / social-deduction domains."""
    base = WorldPolicy(
        graph=GraphPolicy.full(),
        voice=VoicePolicy(
            hard_filter_keys=(),
            soft_boost_weights=(("tone", 0.10), ("stance", 0.08)),
        ),
    )
    return replace(base, **overrides)


def narrative_tom_config(**overrides: Any) -> WorldPolicy:
    """Pure ``WorldPolicy`` factory for prose narrative Theory-of-Mind (Tier 1-4 + 6, slim schema)."""
    base = WorldPolicy(
        graph=GraphPolicy.with_tiers((1, 2, 3, 4, 6)),
        voice=VoicePolicy(
            hard_filter_keys=(),
            soft_boost_weights=(("tone", 0.10),),
        ),
    )
    return replace(base, **overrides)
