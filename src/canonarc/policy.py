from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal

from .models.verification import VerificationDimension, VerificationSeverity


class TierProfile(str, Enum):
    """Built-in declarative tier profiles for CanonArc."""

    LEXICON_ONLY = "lexicon_only"  # Tiers 1 + 4 (base attributes + temporal/alias coreference)
    STATE_ONLY = "state_only"      # Tiers 1-4 (adds directed edges + rolling state deltas)
    FULL = "full"                  # Tiers 1-6 (adds Voice Bank + Episodic Memory/POV)


@dataclass(frozen=True, slots=True)
class FuzzyEntityGuardConfig:
    """Opt-in configuration for near-duplicate entity name canonicalization / warning."""

    max_edit_distance: int = 0
    mode: Literal["canonicalize", "warn"] = "canonicalize"
    min_length: int = 5
    same_initial: bool = True
    same_kind: bool = True
    record_alias: bool = True

    def __post_init__(self) -> None:
        if self.max_edit_distance < 0:
            raise ValueError("max_edit_distance must be >= 0.")
        if self.mode not in ("canonicalize", "warn"):
            raise ValueError(f"Invalid fuzzy guard mode: {self.mode!r}.")
        if self.min_length < 1:
            raise ValueError("min_length must be >= 1.")

    @property
    def enabled(self) -> bool:
        return self.max_edit_distance > 0


ALL_TIERS: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6})

PROFILE_TIERS: Mapping[TierProfile, frozenset[int]] = MappingProxyType(
    {
        TierProfile.LEXICON_ONLY: frozenset({1, 4}),
        TierProfile.STATE_ONLY: frozenset({1, 2, 3, 4}),
        TierProfile.FULL: ALL_TIERS,
    }
)


@dataclass(frozen=True)
class GraphPolicy:
    """Declarative graph/tier policy controlling active tiers, edge layering, and disguise keys."""

    profile: TierProfile = TierProfile.FULL
    enabled_tiers: tuple[int, ...] | None = None
    edge_layer_order: tuple[str, ...] = ("stance", "facade")
    facade_relation: str = "facade"
    entity_disguise_key: str = "disguise"
    exemplar_persona_key: str = "persona"
    masked_entity_kind: str = "character"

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
                raise ValueError("Tier 1 (base entities) must remain enabled in GraphPolicy.")
            object.__setattr__(self, "enabled_tiers", tuple(sorted(tiers)))

    @property
    def active_tiers(self) -> frozenset[int]:
        if self.enabled_tiers is not None:
            return frozenset(self.enabled_tiers)
        return PROFILE_TIERS[self.profile]

    def has_tier(self, tier: int) -> bool:
        return tier in self.active_tiers

    @classmethod
    def lexicon_only(cls, **kwargs: Any) -> GraphPolicy:
        """Creates a LEXICON_ONLY policy (Tiers 1 + 4: glossary, aliases, inflections, checkpoints)."""
        return cls(profile=TierProfile.LEXICON_ONLY, **kwargs)

    @classmethod
    def state_only(cls, **kwargs: Any) -> GraphPolicy:
        """Creates a STATE_ONLY policy (Tiers 1-4: entities, aliases, edges, rolling state)."""
        return cls(profile=TierProfile.STATE_ONLY, **kwargs)

    @classmethod
    def full(cls, **kwargs: Any) -> GraphPolicy:
        """Creates a FULL policy (Tiers 1-6: complete narrative memory with voice & episodes)."""
        return cls(profile=TierProfile.FULL, **kwargs)

    @classmethod
    def with_tiers(cls, tiers: Iterable[int], **kwargs: Any) -> GraphPolicy:
        """Creates a policy with an explicit custom subset of active tiers."""
        return cls(enabled_tiers=tuple(int(t) for t in tiers), **kwargs)


@dataclass(frozen=True)
class EpisodicScoringPolicy:
    """Tunable weights for the 4-signal Tier 6 episodic memory ranker."""

    provenance_bonus: float = 1.0
    multi_entity_overlap_score: float = 0.60
    single_entity_overlap_score: float = 0.30
    location_bonus: float = 0.25
    semantic_weight: float = 0.40
    salience_weight: float = 0.25
    recency_weight: float = 0.20
    base_decay_rate: float = 0.04
    salience_decay_resistance: float = 0.90
    testimony_without_summary: Literal["verbatim", "stub", "omit"] = "omit"


DEFAULT_EPISODIC_POLICY = EpisodicScoringPolicy()


@dataclass(frozen=True)
class ConsolidationConfig:
    """Shared parameters for manual, automatic, and chapter episode consolidation."""

    max_salience: float = 4.0
    min_episodes: int = 3
    max_episodes_per_batch: int = 30
    predicate: str = "consolidated_summary"
    salience: float | None = None
    default_salience: float = 6.0
    max_participants: int | None = 5
    preserve_provenance: bool = True
    preserve_deceived: bool = True
    epistemic_merge: Literal["union", "intersection"] = "union"
    anchor_step: Literal["last_target", "current"] = "last_target"
    force: bool = False


@dataclass(frozen=True)
class VoicePolicy:
    """Voice gate thresholds and exemplar-ranking weights (single source of truth)."""

    min_words: int = 12
    max_words: int = 60
    min_distinctiveness: float = 0.40
    min_quality: float = 8.0
    hard_filter_keys: tuple[str, ...] = ("register",)
    soft_boost_weights: tuple[tuple[str, float], ...] = (("tone", 0.15),)
    addressee_boost: float = 0.10
    quality_weight: float = 0.05
    fallback_on_empty_hard_filter: bool = True
    hard_filter_mismatch_penalty: float = 0.25
    hard_filter_fallback_note: str = "[Note: different {keys}]"
    max_similarity: float = 1.0
    enforce_gate1_on_commit: bool = False

    def __post_init__(self) -> None:
        raw = self.soft_boost_weights
        if isinstance(raw, Mapping):
            normalized = tuple((str(k), float(v)) for k, v in raw.items())
        else:
            normalized = tuple((str(k), float(v)) for k, v in raw)
        object.__setattr__(self, "soft_boost_weights", normalized)
        object.__setattr__(self, "hard_filter_keys", tuple(self.hard_filter_keys))
        max_sim = float(self.max_similarity)
        if not (0.0 < max_sim <= 1.0):
            raise ValueError(
                f"max_similarity must be in (0.0, 1.0], got {self.max_similarity!r}."
            )
        object.__setattr__(self, "max_similarity", max_sim)
        object.__setattr__(self, "enforce_gate1_on_commit", bool(self.enforce_gate1_on_commit))

    @property
    def soft_boost_weight_map(self) -> dict[str, float]:
        """Read-only-style mapping view of :attr:`soft_boost_weights` for scoring code."""
        return dict(self.soft_boost_weights)


@dataclass(frozen=True)
class EpisodicPolicy:
    """Tier 6 episodic ranking and consolidation configuration."""

    scoring: EpisodicScoringPolicy = field(default_factory=EpisodicScoringPolicy)
    consolidation: ConsolidationConfig = field(default_factory=ConsolidationConfig)


@dataclass(frozen=True)
class TextPolicy:
    """Pure, serializable text pre-processing policy.

    ``ignore_patterns`` are normalized to regex **strings** so the policy is fully
    JSON-serializable. Callables such as ``text_normalizer`` are runtime plugins
    injected via :class:`canonarc.engine.world.WorldPlugins`.
    """

    ignore_patterns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        normalized: list[str] = []
        for pattern in self.ignore_patterns:
            if isinstance(pattern, re.Pattern):
                normalized.append(pattern.pattern)
            elif isinstance(pattern, str):
                if pattern:
                    normalized.append(pattern)
            else:
                raise TypeError(
                    "TextPolicy.ignore_patterns entries must be str or re.Pattern, "
                    f"got {type(pattern).__name__}"
                )
        object.__setattr__(self, "ignore_patterns", tuple(normalized))


VERIFICATION_DIMENSIONS: tuple[VerificationDimension, ...] = (
    "terminology_fidelity",
    "script_and_structure",
    "register_compliance",
    "voice_similarity",
    "epistemic_safety",
    "ledger_consistency",
)

DEFAULT_VERIFICATION_DIMENSION_WEIGHTS: Mapping[VerificationDimension, float] = (
    MappingProxyType({dimension: 1.0 for dimension in VERIFICATION_DIMENSIONS})
)


@dataclass(frozen=True)
class VerificationPolicy:
    """Declarative policy for deterministic and model-assisted verification."""

    dimension_weights: Mapping[VerificationDimension, float] = field(
        default_factory=lambda: dict(DEFAULT_VERIFICATION_DIMENSION_WEIGHTS)
    )
    fail_on: VerificationSeverity = "error"
    check_masked_morphology: bool = True
    default_observer_povs: Literal[
        "co_present", "public", "reader", "co_present_and_public"
    ] = "co_present"
    fact_predicates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.fail_on not in ("info", "warning", "error"):
            raise ValueError(
                f"Invalid verification fail_on severity: {self.fail_on!r}."
            )
        allowed_observers = (
            "co_present",
            "public",
            "reader",
            "co_present_and_public",
        )
        if self.default_observer_povs not in allowed_observers:
            raise ValueError(
                "Invalid verification default_observer_povs: "
                f"{self.default_observer_povs!r}."
            )

        normalized: dict[VerificationDimension, float] = {}
        for raw_dimension, raw_weight in self.dimension_weights.items():
            dimension = str(raw_dimension)
            if dimension not in VERIFICATION_DIMENSIONS:
                raise ValueError(
                    f"Unknown verification dimension: {raw_dimension!r}."
                )
            weight = float(raw_weight)
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    f"Verification dimension weight for {dimension!r} "
                    "must be finite and >= 0."
                )
            normalized[dimension] = weight
        object.__setattr__(self, "dimension_weights", MappingProxyType(normalized))
        object.__setattr__(
            self,
            "fact_predicates",
            tuple(
                dict.fromkeys(
                    predicate.strip()
                    for predicate in self.fact_predicates
                    if isinstance(predicate, str) and predicate.strip()
                )
            ),
        )
        object.__setattr__(
            self, "check_masked_morphology", bool(self.check_masked_morphology)
        )

    def weight(self, dimension: VerificationDimension) -> float:
        return float(self.dimension_weights.get(dimension, 1.0))


@dataclass(frozen=True)
class WorldPolicy:
    """Pure, serializable world policy (Layer 0).

    Contains no runtime objects, no I/O, and no LLM/prompting configuration. The
    Layer 3 extraction-prompt configuration lives in
    :class:`canonarc.workflows.extraction.ExtractionConfig`.
    """

    graph: GraphPolicy = field(default_factory=GraphPolicy)
    epistemic_default: Literal["closed", "open"] = "open"
    voice: VoicePolicy = field(default_factory=VoicePolicy)
    episodic: EpisodicPolicy = field(default_factory=EpisodicPolicy)
    fuzzy_guard: FuzzyEntityGuardConfig = field(default_factory=FuzzyEntityGuardConfig)
    text: TextPolicy = field(default_factory=TextPolicy)
    verification: VerificationPolicy = field(default_factory=VerificationPolicy)
    on_embedder_mismatch: Literal["raise", "warn", "reindex", "ignore"] = "warn"

    @classmethod
    def full(cls, **overrides: Any) -> WorldPolicy:
        """Returns a full Tier 1-6 configuration, applying optional field overrides."""
        return replace(cls(), graph=GraphPolicy.full(), **overrides)

    @classmethod
    def state_only(cls, **overrides: Any) -> WorldPolicy:
        """Returns a Tier 1-4 state/edge configuration, applying optional field overrides."""
        return replace(cls(), graph=GraphPolicy.state_only(), **overrides)

    @classmethod
    def lexicon_only(cls, **overrides: Any) -> WorldPolicy:
        """Returns a Tier 1+4 glossary/alias configuration, applying optional field overrides."""
        return replace(cls(), graph=GraphPolicy.lexicon_only(), **overrides)


DEFAULT_WORLD_POLICY = WorldPolicy()


__all__ = [
    "ALL_TIERS",
    "DEFAULT_EPISODIC_POLICY",
    "DEFAULT_VERIFICATION_DIMENSION_WEIGHTS",
    "DEFAULT_WORLD_POLICY",
    "PROFILE_TIERS",
    "VERIFICATION_DIMENSIONS",
    "ConsolidationConfig",
    "EpisodicPolicy",
    "EpisodicScoringPolicy",
    "FuzzyEntityGuardConfig",
    "GraphPolicy",
    "TextPolicy",
    "TierProfile",
    "VerificationPolicy",
    "VoicePolicy",
    "WorldPolicy",
]
