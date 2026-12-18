from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..policy import GraphPolicy, VerificationPolicy, VoicePolicy, WorldPolicy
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
    "translation_config",
]


def translation_config(**overrides: Any) -> WorldPolicy:
    """Pure ``WorldPolicy`` factory for the literary/localization domain (full tiers).

    Verification defaults to a reader POV so disguise spoilers and forced-masculine
    target-language morphology are caught before commit, with heavier weights on
    terminology, script/structure, register, and voice alignment.
    """
    base = replace(
        WorldPolicy.full(),
        verification=VerificationPolicy(
            default_observer_povs="reader",
            dimension_weights={
                "terminology_fidelity": 2.0,
                "script_and_structure": 2.0,
                "register_compliance": 2.0,
                "voice_similarity": 2.0,
            },
        ),
    )
    return replace(base, **overrides)


def interactive_fiction_config(**overrides: Any) -> WorldPolicy:
    """Pure ``WorldPolicy`` factory for interactive fiction / RPG dialogue (full tiers).

    Verification enables co-present bystander POV leak checks while emphasizing
    voice similarity and ledger continuity.
    """
    base = replace(
        WorldPolicy.full(),
        verification=VerificationPolicy(
            default_observer_povs="co_present",
            dimension_weights={
                "epistemic_safety": 2.0,
                "voice_similarity": 2.0,
                "ledger_consistency": 2.0,
            },
        ),
    )
    return replace(base, **overrides)


def simulation_config(**overrides: Any) -> WorldPolicy:
    """Pure ``WorldPolicy`` factory for multi-agent simulations (stance/tone voice boosts)."""
    base = WorldPolicy(
        graph=GraphPolicy.full(),
        voice=VoicePolicy(
            hard_filter_keys=(),
            soft_boost_weights=(("stance", 0.15), ("tone", 0.10)),
        ),
        verification=VerificationPolicy(
            default_observer_povs="co_present_and_public",
            dimension_weights={
                "epistemic_safety": 2.0,
                "ledger_consistency": 2.0,
            },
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
        verification=VerificationPolicy(
            default_observer_povs="co_present",
            dimension_weights={
                "epistemic_safety": 2.0,
                "voice_similarity": 2.0,
                "ledger_consistency": 2.0,
            },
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
