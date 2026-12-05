from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..embedders import Embedder
from ..episodic import EpisodeConsolidator, EpisodeRanker
from ..hooks import EngineHooks
from ..inflections import InflectionGenerator
from ..models import AliasRecord, EntityRecord, ResolvedMention
from ..observability import ObservabilityPolicy
from ..policy import WorldPolicy
from ..resolver import MentionResolver
from ..store import StorageBackend
from ..text_masking import (
    TextNormalizer,
    apply_text_masking,
    strip_ignored_spans,
)
from ..voice import VoiceBank, VoiceQualityScorer
from .embeddings import EmbeddingManager


@dataclass(frozen=True, slots=True)
class TextProcessor:
    """Immutable text masking, stripping, and mention-resolution helper.

    A leaf service with no dependency on ``World`` or ``Timeline`` so it can be shared
    by retrieval, normalization, mutation, and harvesting implementations alike.
    """

    ignore_patterns: tuple[re.Pattern[str], ...]
    normalizer: TextNormalizer | None
    mention_resolver: MentionResolver

    def mask(self, text: str) -> str:
        """Applies offset-preserving ignore-pattern masking plus the optional normalizer."""
        if not text or (not self.ignore_patterns and self.normalizer is None):
            return text
        return apply_text_masking(text, self.ignore_patterns, normalizer=self.normalizer)

    def strip(self, text: str) -> str:
        """Removes ignored spans and collapses whitespace, then applies the normalizer."""
        if not text or (not self.ignore_patterns and self.normalizer is None):
            return text
        return strip_ignored_spans(text, self.ignore_patterns, normalizer=self.normalizer)

    def resolve_mentions(
        self,
        text: str,
        explicit_mentions: Sequence[str],
        entities: Sequence[EntityRecord],
        aliases: Sequence[AliasRecord],
        *,
        lang: str | None = None,
    ) -> list[ResolvedMention]:
        """Masks ``text`` and resolves entity mentions through the configured resolver."""
        masked_text = self.mask(text)
        return self.mention_resolver.resolve(
            text=masked_text,
            explicit_mentions=explicit_mentions,
            entities=entities,
            aliases=aliases,
            lang=lang,
        )


@dataclass(frozen=True, slots=True)
class EngineContext:
    """Strictly immutable dependency bundle shared by ``World`` and all ``Timeline`` handles."""

    store: StorageBackend
    policy: WorldPolicy
    embedder: Embedder
    embeddings: EmbeddingManager
    text: TextProcessor
    voice_bank: VoiceBank
    voice_scorer: VoiceQualityScorer
    episode_ranker: EpisodeRanker
    episode_consolidator: EpisodeConsolidator | None
    inflection_generator: InflectionGenerator | None
    observability: ObservabilityPolicy
    hooks: tuple[EngineHooks, ...] = field(default_factory=tuple)


__all__ = ["EngineContext", "TextProcessor"]
