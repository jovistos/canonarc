from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self, TypedDict, Unpack

from ..embedders import Embedder, OfflineNgramEmbedder
from ..episodic import DefaultEpisodeRanker, EpisodeConsolidator, EpisodeRanker
from ..hooks import EngineHooks
from ..lexical import DefaultLexicalResolver, InflectionGenerator, MentionResolver
from ..models import TimelineInfo
from ..observability import ExplicitWitnessPolicy, ObservabilityPolicy
from ..policy import DEFAULT_WORLD_POLICY, WorldPolicy
from ..store import (
    InMemoryBackend,
    SQLiteExportableBackend,
    SQLiteStore,
    StorageBackend,
    TimelineDiff,
)
from ..text_masking import TextNormalizer, compile_ignore_patterns
from ..voice import (
    HeuristicVoiceQualityScorer,
    IngestionGate,
    VoiceBank,
    VoiceQualityScorer,
)
from .embeddings import EmbeddingManager
from .runtime import EngineContext, TextProcessor
from .timeline import Timeline


@dataclass(frozen=True)
class WorldPlugins:
    """Optional runtime plugins injected into a World (never serialized as policy)."""

    embedder: Embedder | None = None
    gate: IngestionGate | None = None
    episode_ranker: EpisodeRanker | None = None
    episode_consolidator: EpisodeConsolidator | None = None
    mention_resolver: MentionResolver | None = None
    inflection_generator: InflectionGenerator | None = None
    voice_scorer: VoiceQualityScorer | None = None
    observability: ObservabilityPolicy | None = None
    text_normalizer: TextNormalizer | None = None
    hooks: tuple[EngineHooks, ...] = ()


class WorldPluginsOverrides(TypedDict, total=False):
    """Typed keyword overrides accepted by :meth:`World.with_plugins`."""

    embedder: Embedder | None
    gate: IngestionGate | None
    episode_ranker: EpisodeRanker | None
    episode_consolidator: EpisodeConsolidator | None
    mention_resolver: MentionResolver | None
    inflection_generator: InflectionGenerator | None
    voice_scorer: VoiceQualityScorer | None
    observability: ObservabilityPolicy | None
    text_normalizer: TextNormalizer | None
    hooks: tuple[EngineHooks, ...]


class World:
    """Immutable composition root owning storage, shared runtime, and the timeline tree."""

    def __init__(
        self,
        store: str | Path | StorageBackend = ":memory:",
        *,
        policy: WorldPolicy | None = None,
        plugins: WorldPlugins | None = None,
    ) -> None:
        base = plugins or WorldPlugins()
        effective_policy = policy or DEFAULT_WORLD_POLICY
        effective_store: StorageBackend = (
            SQLiteStore(store) if isinstance(store, (str, Path)) else store
        )
        # Remember whether the ingestion gate was explicitly injected so
        # ``with_policy`` can rebuild a policy-derived default gate without
        # clobbering a caller-supplied one.
        self._explicit_gate: IngestionGate | None = base.gate
        effective_embedder: Embedder = base.embedder or OfflineNgramEmbedder()
        effective_normalizer = base.text_normalizer
        embeddings = EmbeddingManager(
            effective_store,
            effective_embedder,
            on_mismatch=effective_policy.on_embedder_mismatch,
        )
        text = TextProcessor(
            ignore_patterns=compile_ignore_patterns(effective_policy.text.ignore_patterns),
            normalizer=effective_normalizer,
            mention_resolver=base.mention_resolver or DefaultLexicalResolver(),
        )
        effective_gate = self._explicit_gate or IngestionGate.from_policy(
            effective_policy.voice,
            effective_policy.text,
            text_normalizer=effective_normalizer,
        )
        self._runtime = EngineContext(
            store=effective_store,
            policy=effective_policy,
            embedder=effective_embedder,
            embeddings=embeddings,
            text=text,
            voice_bank=VoiceBank(embedder=effective_embedder, gate=effective_gate),
            voice_scorer=base.voice_scorer or HeuristicVoiceQualityScorer(),
            episode_ranker=base.episode_ranker
            or DefaultEpisodeRanker(embedder=effective_embedder),
            episode_consolidator=base.episode_consolidator,
            inflection_generator=base.inflection_generator,
            observability=base.observability or ExplicitWitnessPolicy(),
            hooks=tuple(base.hooks),
        )

        if effective_policy.graph.has_tier(5) or effective_policy.graph.has_tier(6):
            self._runtime.embeddings.check_compatibility()

    @classmethod
    def ephemeral(
        cls,
        *,
        policy: WorldPolicy | None = None,
        plugins: WorldPlugins | None = None,
    ) -> World:
        """Creates a pure-Python in-memory World backed by :class:`InMemoryBackend`."""
        return cls(store=InMemoryBackend(), policy=policy, plugins=plugins)

    def export_sqlite(self, path: str | Path) -> Path:
        """Serializes this World (all timelines and history) to a SQLite database file."""
        store = self._runtime.store
        if not isinstance(store, SQLiteExportableBackend):
            raise NotImplementedError(
                f"{type(store).__name__} does not support export_sqlite()."
            )
        return store.export_sqlite(path)

    # --- Immutable policy/service accessors ---

    @property
    def policy(self) -> WorldPolicy:
        return self._runtime.policy

    @property
    def store(self) -> StorageBackend:
        return self._runtime.store

    @property
    def embedder(self) -> Embedder:
        return self._runtime.embedder

    @property
    def voice_bank(self) -> VoiceBank:
        return self._runtime.voice_bank

    @property
    def voice_scorer(self) -> VoiceQualityScorer:
        return self._runtime.voice_scorer

    @property
    def episode_ranker(self) -> EpisodeRanker:
        return self._runtime.episode_ranker

    @property
    def episode_consolidator(self) -> EpisodeConsolidator | None:
        return self._runtime.episode_consolidator

    @property
    def mention_resolver(self) -> MentionResolver:
        return self._runtime.text.mention_resolver

    @property
    def inflection_generator(self) -> InflectionGenerator | None:
        return self._runtime.inflection_generator

    @property
    def observability(self) -> ObservabilityPolicy:
        return self._runtime.observability

    @property
    def text_normalizer(self) -> TextNormalizer | None:
        return self._runtime.text.normalizer

    @property
    def ignore_patterns(self) -> tuple[re.Pattern[str], ...]:
        return self._runtime.text.ignore_patterns

    @property
    def plugins(self) -> WorldPlugins:
        """The optional runtime plugins currently installed on this World."""
        return WorldPlugins(
            embedder=self._runtime.embedder,
            gate=self._runtime.voice_bank.gate,
            episode_ranker=self._runtime.episode_ranker,
            episode_consolidator=self._runtime.episode_consolidator,
            mention_resolver=self._runtime.text.mention_resolver,
            inflection_generator=self._runtime.inflection_generator,
            voice_scorer=self._runtime.voice_scorer,
            observability=self._runtime.observability,
            text_normalizer=self._runtime.text.normalizer,
            hooks=self._runtime.hooks,
        )

    def _rebuild(
        self,
        *,
        policy: WorldPolicy,
        plugins: WorldPlugins,
        explicit_gate: IngestionGate | None,
    ) -> World:
        rebuilt = World(store=self._runtime.store, policy=policy, plugins=plugins)
        rebuilt._explicit_gate = explicit_gate
        return rebuilt

    def with_policy(self, policy: WorldPolicy) -> World:
        """Returns a World sharing the same store/plugins with a new serializable policy.

        A policy-derived default ingestion gate is rebuilt from the new policy's
        voice/text settings, while an explicitly injected custom gate is preserved.
        """
        explicit_gate = self._explicit_gate
        return self._rebuild(
            policy=policy,
            plugins=replace(self.plugins, gate=explicit_gate),
            explicit_gate=explicit_gate,
        )

    def with_plugins(self, **overrides: Unpack[WorldPluginsOverrides]) -> World:
        """Returns a World sharing the same store/policy with replaced runtime plugins."""
        explicit_gate = overrides.get("gate", self._explicit_gate)
        plugins = replace(self.plugins, **overrides)
        if (
            "gate" not in overrides
            and self._explicit_gate is None
            and "text_normalizer" in overrides
        ):
            # The policy-derived default gate embeds the text normalizer, so replacing
            # the normalizer must force the gate to be rebuilt from it.
            plugins = replace(plugins, gate=None)
        return self._rebuild(
            policy=self._runtime.policy,
            plugins=plugins,
            explicit_gate=explicit_gate,
        )

    # --- Timeline Tree Management ---

    def timeline(self, timeline_id: str = "main") -> Timeline:
        """Returns an immutable, concurrency-safe Timeline handle bound to timeline_id."""
        if self._runtime.store.timelines.get(timeline_id) is None:
            raise ValueError(f"Timeline '{timeline_id}' does not exist.")
        return Timeline(self._runtime, timeline_id)

    def branch(
        self,
        from_timeline: str,
        at_step: int,
        name: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Timeline:
        """Forks a new branch from from_timeline at at_step and returns its bound Timeline handle."""
        info = self._runtime.store.timelines.create(
            name,
            parent_id=from_timeline,
            fork_step=at_step,
            metadata=metadata,
        )
        for hook in self._runtime.hooks:
            hook.on_branch(info)
        return Timeline(self._runtime, info.timeline_id)

    def list_timelines(self) -> list[TimelineInfo]:
        return self._runtime.store.timelines.list_all()

    def delete_timeline(self, timeline_id: str, *, cascade: bool = False) -> int:
        return self._runtime.store.timelines.delete(timeline_id, cascade=cascade)

    def diff_timelines(self, timeline_a: str, timeline_b: str, *, at_step: int) -> TimelineDiff:
        return self._runtime.store.timelines.diff(timeline_a, timeline_b, at_step=at_step)

    # --- Cross-Timeline Utilities & Lifecycle ---

    def reindex_embeddings(self, *, batch_size: int = 128) -> dict[str, int]:
        """Re-embeds all stored episodes, voice exemplars, and epistemic overrides."""
        return self._runtime.embeddings.reindex(batch_size=batch_size)

    def close(self) -> None:
        self._runtime.store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


__all__ = ["World", "WorldPlugins"]
