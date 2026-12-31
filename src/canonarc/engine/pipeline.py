from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

from ..models import (
    CommitmentRecord,
    CommitResult,
    DirectedEdgeRecord,
    EdgePatch,
    EntityDelta,
    EntityPatch,
    EntityRecord,
    EpisodeInput,
    EpisodeRecord,
    EpistemicUpdate,
    GraphPatch,
    StepCheckpoint,
    StepDelta,
    VoiceExemplar,
    extract_episode_override_summary,
)
from .runtime import EngineContext


@dataclass(frozen=True, slots=True)
class StepCommitBatch:
    """Single normalized mutation batch consumed by :class:`WritePipeline`.

    ``delta`` and ``graph_patch`` are mutually exclusive: a direct :class:`GraphPatch`
    is already a fully-formed Tier 1-4 mutation and must not be re-derived from a
    :class:`StepDelta` (which would double-apply observability-derived epistemics).
    """

    delta: StepDelta = field(default_factory=StepDelta)
    exemplars: tuple[VoiceExemplar, ...] = ()
    bypass_gate: bool = False
    skip_embeddings: bool = False
    record_checkpoint: bool = False
    content_hash: str | None = None
    checkpoint_metadata: Mapping[str, object] | None = None
    prepared_revision_stamp: int | None = None
    graph_patch: GraphPatch | None = None

    def __post_init__(self) -> None:
        if self.graph_patch is not None and self.delta != StepDelta():
            raise ValueError(
                "StepCommitBatch accepts either `delta` or `graph_patch`, not both."
            )


@dataclass(frozen=True, slots=True)
class PreparedWriteBatch:
    """Everything a write needs, computed *before* any storage transaction opens.

    All network I/O (episode, epistemic-override, and voice-exemplar embeddings)
    happens while constructing this value. :meth:`WritePipeline.persist` then does
    purely local SQLite writes inside one transaction.
    """

    timeline_id: str
    step: int
    gated_delta: StepDelta
    graph_patch: GraphPatch
    prepared_episodes: tuple[tuple[EpisodeRecord, bytes], ...] = ()
    epistemic_updates: tuple[EpistemicUpdate, ...] = ()
    epistemic_embeddings: Mapping[int, bytes] = field(default_factory=dict)
    prepared_commitments: tuple[CommitmentRecord, ...] = ()
    prepared_exemplars: tuple[tuple[VoiceExemplar, bytes], ...] = ()
    record_checkpoint: bool = False
    content_hash: str | None = None
    checkpoint_metadata: Mapping[str, object] | None = None
    prepared_revision_stamp: int | None = None


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Typed outcome of one unified write-pipeline execution."""

    episodes: tuple[EpisodeRecord, ...] = ()
    exemplars: tuple[VoiceExemplar, ...] = ()
    checkpoint: StepCheckpoint | None = None
    epistemic_ids: tuple[int, ...] = ()

    def to_commit_result(self, timeline_id: str, step: int) -> CommitResult:
        return CommitResult(
            timeline_id=timeline_id,
            step=step,
            episodes=list(self.episodes),
            exemplars=list(self.exemplars),
            checkpoint=self.checkpoint,
        )


def prepare_episode_record(
    episode: EpisodeInput,
    *,
    timeline_id: str,
    step: int,
    episode_id: str | None = None,
    story_time: float | str | None = None,
    chapter_id: str | None = None,
    scene_id: str | None = None,
) -> EpisodeRecord:
    """Promotes a write-side EpisodeInput into a stored EpisodeRecord."""
    data = episode.model_dump()
    data["episode_id"] = episode_id or episode.episode_id or f"ep_{step}_{uuid.uuid4().hex[:8]}"
    data["timeline_id"] = timeline_id
    data["step"] = step
    if story_time is not None:
        data["story_time"] = story_time
    if chapter_id is not None:
        data["chapter_id"] = chapter_id
    if scene_id is not None:
        data["scene_id"] = scene_id
    allowed = set(EpisodeRecord.model_fields)
    return EpisodeRecord(**{k: v for k, v in data.items() if k in allowed})


def embed_prepared_episodes(
    runtime: EngineContext,
    episodes: Sequence[EpisodeRecord],
    *,
    skip_embeddings: bool = False,
) -> list[tuple[EpisodeRecord, bytes]]:
    if not episodes:
        return []
    if skip_embeddings:
        return [(ep, b"") for ep in episodes]
    vectors = runtime.embeddings.embed_texts([ep.summary for ep in episodes])
    return [(ep, vec.tobytes()) for ep, vec in zip(episodes, vectors)]


def embed_epistemic_updates(
    runtime: EngineContext,
    updates: Sequence[EpistemicUpdate],
    *,
    skip_embeddings: bool = False,
) -> dict[int, bytes]:
    """Batch-embeds episode summary overrides (deceptive or relayed testimony) for zero-leak vector isolation."""
    to_embed_indices: list[int] = []
    to_embed_texts: list[str] = []
    for idx, upd in enumerate(updates):
        if upd.target_type != "episode":
            continue
        summary = extract_episode_override_summary(upd.believed_payload, upd.metadata)
        if summary:
            to_embed_indices.append(idx)
            to_embed_texts.append(summary)
    if not to_embed_texts:
        return {}
    if skip_embeddings:
        return {idx: b"" for idx in to_embed_indices}
    vectors = runtime.embeddings.embed_texts(to_embed_texts)
    return {idx: vec.tobytes() for idx, vec in zip(to_embed_indices, vectors)}


def gate_delta(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    delta: StepDelta,
    *,
    cutoff_step: int | None = None,
) -> StepDelta:
    """Applies tier gating and flashback filtering to a delta before any side effects."""
    graph = runtime.policy.graph
    has_edges = graph.has_tier(2)
    has_state = graph.has_tier(3)
    has_episodes = graph.has_tier(6)
    delta_updates: dict[str, object] = {}

    if not has_episodes:
        if delta.episodes:
            delta_updates["episodes"] = []
        if delta.epistemic_updates:
            non_episode = [u for u in delta.epistemic_updates if u.target_type != "episode"]
            if len(non_episode) != len(delta.epistemic_updates):
                delta_updates["epistemic_updates"] = non_episode

    if not has_edges and delta.edges:
        delta_updates["edges"] = []

    if not has_state and delta.entities:
        stripped_entities: list[EntityDelta] = []
        for ed in delta.entities:
            cleaned = ed.model_copy(
                update={
                    "state": {},
                    "private_state": {},
                    "caused_by_episode_id": None,
                    "reason": None,
                }
            )
            if (
                cleaned.canonical_name is not None
                or cleaned.kind is not None
                or cleaned.base_attributes
                or cleaned.add_aliases
                or cleaned.remove_aliases
                or cleaned.remove
            ):
                stripped_entities.append(cleaned)
        delta_updates["entities"] = stripped_entities

    if delta.is_flashback:
        source_entities = cast(
            "list[EntityDelta]",
            delta_updates.get("entities", delta.entities),
        )
        existing_ids = {
            e.entity_id
            for e in runtime.store.graph.get_all_entities(
                timeline_id, step if cutoff_step is None else cutoff_step
            )
        }
        delta_updates["entities"] = [
            ed for ed in source_entities if not ed.remove and ed.entity_id not in existing_ids
        ]
        delta_updates["edges"] = []

    return delta.model_copy(update=delta_updates) if delta_updates else delta


def prepare_voice_exemplars(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    exemplars: Sequence[VoiceExemplar],
    *,
    bypass_gate: bool = False,
    skip_embeddings: bool = False,
) -> list[tuple[VoiceExemplar, bytes]]:
    """Gate-filters and batch-embeds voice exemplars outside the DB transaction."""
    if not exemplars or not runtime.policy.graph.has_tier(5):
        return []
    gate = runtime.voice_bank.gate
    voice_policy = runtime.policy.voice
    enforce_gate1 = voice_policy.enforce_gate1_on_commit
    check_similarity = voice_policy.max_similarity < 1.0 or gate.max_similarity < 1.0
    eff_max_sim = min(voice_policy.max_similarity, gate.max_similarity)
    lineage_cache: dict[str, list[str]] = {}
    cutoff_step = max(0, step - 1)

    def _existing_texts_for(speaker_id: str) -> list[str]:
        cached = lineage_cache.get(speaker_id)
        if cached is None:
            cached = [
                prev.text
                for prev, _ in runtime.store.voice.get_lineage(
                    timeline_id, cutoff_step, speaker_id
                )
            ]
            lineage_cache[speaker_id] = cached
        return cached

    def _emit_gate1_rejected(
        speaker_id: str,
    ) -> Callable[[str, str, dict[str, object]], None] | None:
        if not runtime.hooks:
            return None

        def _cb(span: str, reason: str, meta: dict[str, object]) -> None:
            payload = {"speaker_id": speaker_id, **meta}
            for hook in runtime.hooks:
                hook.on_gate_rejected("gate1", span, reason, payload)

        return _cb

    indexed: list[VoiceExemplar] = []
    for ex in exemplars:
        if not bypass_gate:
            if enforce_gate1:
                existing_texts = _existing_texts_for(ex.speaker_id) if check_similarity else ()
                cand = gate.evaluate_utterance(
                    ex.text,
                    speaker_id=ex.speaker_id,
                    addressee_id=ex.addressee_id,
                    source_text=ex.source_text,
                    existing_texts=existing_texts,
                    on_rejected=_emit_gate1_rejected(ex.speaker_id),
                    ignore_patterns=runtime.text.ignore_patterns,
                    text_normalizer=runtime.text.normalizer,
                )
                if cand is None:
                    continue
            elif check_similarity:
                existing_texts = _existing_texts_for(ex.speaker_id)
                if existing_texts:
                    max_sim = max(gate.text_similarity(ex.text, prev) for prev in existing_texts)
                    if max_sim > eff_max_sim:
                        for hook in runtime.hooks:
                            hook.on_gate_rejected(
                                "gate1",
                                ex.text,
                                f"similarity {max_sim:.3f} > {eff_max_sim}",
                                {
                                    "speaker_id": ex.speaker_id,
                                    "similarity": round(max_sim, 3),
                                    "max_similarity": eff_max_sim,
                                },
                            )
                        continue

            if not gate.passes_quality_gate(ex):
                for hook in runtime.hooks:
                    hook.on_gate_rejected(
                        "gate2",
                        ex.text,
                        f"quality_score {ex.quality_score} < {gate.min_quality}",
                        {"speaker_id": ex.speaker_id, "quality_score": ex.quality_score},
                    )
                continue

            if check_similarity:
                _existing_texts_for(ex.speaker_id).append(ex.text)

        ex_id = ex.exemplar_id or str(uuid.uuid4())
        indexed.append(
            ex.model_copy(update={"exemplar_id": ex_id, "step": step, "timeline_id": timeline_id})
        )

    if not indexed:
        return []
    if skip_embeddings:
        return [(item, b"") for item in indexed]
    vectors = runtime.embeddings.embed_texts([ex.text for ex in indexed])
    return [(item, vec.tobytes()) for item, vec in zip(indexed, vectors)]


def _prepare_graph_patch_batch(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    batch: StepCommitBatch,
    *,
    meta_writes_before: int,
    prepared_revision_stamp: int | None = None,
) -> PreparedWriteBatch:
    """Builds the prepared batch for an already-normalized direct GraphPatch."""
    prepared_exemplars = tuple(
        prepare_voice_exemplars(
            runtime,
            timeline_id,
            step,
            batch.exemplars,
            bypass_gate=batch.bypass_gate,
            skip_embeddings=batch.skip_embeddings,
        )
    )
    if (
        prepared_revision_stamp is not None
        and runtime.embeddings._metadata_writes != meta_writes_before
    ):
        prepared_revision_stamp = runtime.store.revision_stamp(timeline_id)
    return PreparedWriteBatch(
        timeline_id=timeline_id,
        step=step,
        gated_delta=StepDelta(),
        graph_patch=cast(GraphPatch, batch.graph_patch),
        prepared_exemplars=prepared_exemplars,
        record_checkpoint=batch.record_checkpoint,
        content_hash=batch.content_hash,
        checkpoint_metadata=batch.checkpoint_metadata,
        prepared_revision_stamp=prepared_revision_stamp,
    )


def _prepare_episodes(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    gated: StepDelta,
    *,
    has_episodes: bool,
    skip_embeddings: bool = False,
) -> tuple[list[EpisodeRecord], tuple[tuple[EpisodeRecord, bytes], ...]]:
    """Promotes gated episodes and embeds them outside the transaction."""
    prepared_episodes: list[EpisodeRecord] = []
    if has_episodes:
        for ep in gated.episodes:
            prepared_episodes.append(
                prepare_episode_record(
                    ep,
                    timeline_id=timeline_id,
                    step=step,
                    story_time=(
                        ep.story_time if ep.story_time is not None else gated.story_time
                    ),
                    chapter_id=(
                        ep.chapter_id if ep.chapter_id is not None else gated.chapter_id
                    ),
                    scene_id=(
                        ep.scene_id if ep.scene_id is not None else gated.scene_id
                    ),
                )
            )
    return prepared_episodes, tuple(
        embed_prepared_episodes(
            runtime, prepared_episodes, skip_embeddings=skip_embeddings
        )
    )


def _derive_observation_delta(
    runtime: EngineContext,
    step: int,
    gated: StepDelta,
    *,
    prepared_episodes: list[EpisodeRecord],
    has_episodes: bool,
    get_active_state: Callable[
        [], tuple[Sequence[EntityRecord], Sequence[DirectedEdgeRecord]]
    ],
) -> StepDelta:
    """Attaches prepared episodes and derives epistemics exactly once."""
    observation_delta = (
        gated.model_copy(update={"episodes": prepared_episodes})
        if prepared_episodes
        else gated
    )
    obs_policy = runtime.observability
    active_entities: Sequence[EntityRecord] = ()
    active_edges: Sequence[DirectedEdgeRecord] = ()
    if obs_policy.requires_active_state:
        active_entities, active_edges = get_active_state()
    derived = obs_policy.derive_epistemics(
        step=step,
        delta=observation_delta,
        active_entities=active_entities,
        active_edges=active_edges,
    )
    if not has_episodes:
        derived = [u for u in derived if u.target_type != "episode"]
    if derived != observation_delta.epistemic_updates:
        observation_delta = observation_delta.model_copy(
            update={"epistemic_updates": derived}
        )
    return observation_delta


def _retire_triggered_records(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    cutoff: int,
    *,
    prepared_episodes: Sequence[EpisodeRecord],
    graph_patch: GraphPatch,
    prepared_commitments: list[CommitmentRecord],
    get_active_state: Callable[
        [], tuple[Sequence[EntityRecord], Sequence[DirectedEdgeRecord]]
    ],
) -> GraphPatch:
    """Evaluates write-time ``invalidated_by_predicates`` triggers on active records."""
    triggered_predicates = {
        ep.predicate.strip()
        for ep in prepared_episodes
        if ep.predicate and ep.predicate.strip()
    }
    if (
        not triggered_predicates
        or runtime.store.metadata.get("_has_invalidation_triggers") != "1"
    ):
        return graph_patch

    active_entities, active_edges = get_active_state()
    mutated_entities = {ed.entity_id for ed in graph_patch.entities}
    mutated_edges = {
        (rd.source_id, rd.target_id, rd.relation_type) for rd in graph_patch.edges
    }
    retired_entities: list[EntityPatch] = []
    for ent in active_entities:
        if ent.entity_id in mutated_entities or not ent.invalidated_by_predicates:
            continue
        hits = sorted(triggered_predicates.intersection(ent.invalidated_by_predicates))
        if hits:
            retired_entities.append(
                EntityPatch(
                    entity_id=ent.entity_id,
                    remove=True,
                    reason=f"invalidated_by_predicate:{hits[0]}",
                )
            )
    retired_edges: list[EdgePatch] = []
    for edge in active_edges:
        edge_key = (edge.source_id, edge.target_id, edge.relation_type)
        if edge_key in mutated_edges or not edge.invalidated_by_predicates:
            continue
        hits = sorted(triggered_predicates.intersection(edge.invalidated_by_predicates))
        if hits:
            retired_edges.append(
                EdgePatch(
                    source_id=edge.source_id,
                    target_id=edge.target_id,
                    relation_type=edge.relation_type,
                    remove=True,
                    reason=f"invalidated_by_predicate:{hits[0]}",
                )
            )
    if retired_entities or retired_edges:
        graph_patch = GraphPatch(
            entities=[*graph_patch.entities, *retired_entities],
            edges=[*graph_patch.edges, *retired_edges],
        )

    explicit_commitment_ids = {rec.commitment_id for rec in prepared_commitments}
    for active_c in runtime.store.commitments.list_active(
        timeline_id, cutoff_step=cutoff
    ):
        if (
            active_c.commitment_id in explicit_commitment_ids
            or not active_c.invalidated_by_predicates
        ):
            continue
        hits = sorted(
            triggered_predicates.intersection(active_c.invalidated_by_predicates)
        )
        if hits:
            prepared_commitments.append(
                active_c.model_copy(
                    update={
                        "step": int(step),
                        "status": "retracted",
                        "metadata": {
                            **active_c.metadata,
                            "retired_by_predicate": hits[0],
                        },
                    }
                )
            )
    return graph_patch


class ConcurrentWriteConflictError(RuntimeError):
    """Raised when a timeline mutates between ``WritePipeline.prepare`` and ``persist``."""


class WritePipeline:
    """The single tier-gated, observability-aware, hook-emitting write pipeline.

    The pipeline is deliberately two-phase:

    ``prepare``
        Runs **outside** any storage transaction and performs every network call
        (episode / epistemic-override / voice embeddings) plus all pure
        projection work.
    ``persist``
        Runs **inside** exactly one storage transaction and performs only local
        repository writes.
    ``execute``
        Convenience composition of ``prepare`` + one transaction + ``persist`` +
        post-commit hooks.
    """

    @classmethod
    def prepare(
        cls,
        runtime: EngineContext,
        timeline_id: str,
        step: int,
        batch: StepCommitBatch,
        *,
        active_state_step: int | None = None,
    ) -> PreparedWriteBatch:
        tl = timeline_id
        meta_writes_before = runtime.embeddings._metadata_writes
        prepared_stamp = runtime.store.revision_stamp(tl)
        graph = runtime.policy.graph
        has_episodes = graph.has_tier(6)
        cutoff = step if active_state_step is None else active_state_step

        delta = batch.delta
        for hook in runtime.hooks:
            hook.on_before_commit(step, tl, delta, batch.exemplars, delta.episodes)

        if batch.graph_patch is not None:
            # A direct GraphPatch carries already-normalized Tier 1-4 mutations, so it
            # bypasses delta gating and observability derivation entirely.
            return _prepare_graph_patch_batch(
                runtime,
                tl,
                step,
                batch,
                meta_writes_before=meta_writes_before,
                prepared_revision_stamp=prepared_stamp,
            )

        gated = gate_delta(runtime, tl, step, delta, cutoff_step=cutoff)

        prepared_episodes, prepared_episode_pairs = _prepare_episodes(
            runtime,
            tl,
            step,
            gated,
            has_episodes=has_episodes,
            skip_embeddings=batch.skip_embeddings,
        )

        cached_active_state: (
            tuple[Sequence[EntityRecord], Sequence[DirectedEdgeRecord]] | None
        ) = None

        def _get_active_state() -> (
            tuple[Sequence[EntityRecord], Sequence[DirectedEdgeRecord]]
        ):
            nonlocal cached_active_state
            if cached_active_state is None:
                ents, _, edges = runtime.store.graph.get_active_state(
                    tl, cutoff, include_edges=graph.has_tier(2)
                )
                cached_active_state = (ents, edges)
            return cached_active_state

        observation_delta = _derive_observation_delta(
            runtime,
            step,
            gated,
            prepared_episodes=prepared_episodes,
            has_episodes=has_episodes,
            get_active_state=_get_active_state,
        )

        epistemic_embeddings = embed_epistemic_updates(
            runtime,
            observation_delta.epistemic_updates,
            skip_embeddings=batch.skip_embeddings,
        )
        graph_patch = observation_delta.to_graph_patch()
        prepared_commitments: list[CommitmentRecord] = [
            rec if int(rec.step) == int(step) else rec.model_copy(update={"step": int(step)})
            for rec in observation_delta.commitments
        ]

        graph_patch = _retire_triggered_records(
            runtime,
            tl,
            step,
            cutoff,
            prepared_episodes=prepared_episodes,
            graph_patch=graph_patch,
            prepared_commitments=prepared_commitments,
            get_active_state=_get_active_state,
        )

        prepared_exemplars = tuple(
            prepare_voice_exemplars(
                runtime,
                tl,
                step,
                batch.exemplars,
                bypass_gate=batch.bypass_gate,
                skip_embeddings=batch.skip_embeddings,
            )
        )

        if runtime.embeddings._metadata_writes != meta_writes_before:
            prepared_stamp = runtime.store.revision_stamp(tl)

        return PreparedWriteBatch(
            timeline_id=tl,
            step=step,
            gated_delta=observation_delta,
            graph_patch=graph_patch,
            prepared_episodes=prepared_episode_pairs,
            epistemic_updates=tuple(observation_delta.epistemic_updates),
            epistemic_embeddings=epistemic_embeddings,
            prepared_commitments=tuple(prepared_commitments),
            prepared_exemplars=prepared_exemplars,
            record_checkpoint=batch.record_checkpoint,
            content_hash=batch.content_hash,
            checkpoint_metadata=batch.checkpoint_metadata,
            prepared_revision_stamp=prepared_stamp,
        )

    @classmethod
    def persist(
        cls,
        runtime: EngineContext,
        prepared: PreparedWriteBatch,
        *,
        verify_revision_stamp: bool = True,
    ) -> PipelineResult:
        """Writes a prepared batch. Must be called inside one storage transaction."""
        tl = prepared.timeline_id
        step = prepared.step
        if (
            verify_revision_stamp
            and prepared.prepared_revision_stamp is not None
            and runtime.store.revision_stamp(tl) != prepared.prepared_revision_stamp
        ):
            raise ConcurrentWriteConflictError(
                f"Concurrent write detected on timeline '{tl}' between prepare() and persist()."
            )
        committed_episodes: list[EpisodeRecord] = []
        epistemic_ids: list[int] = []

        if prepared.prepared_episodes:
            committed_episodes = runtime.store.episodes.insert(
                tl, list(prepared.prepared_episodes)
            )
        if prepared.epistemic_updates:
            epistemic_ids = runtime.store.epistemics.record_updates(
                tl,
                step,
                list(prepared.epistemic_updates),
                embeddings=dict(prepared.epistemic_embeddings) or None,
            )
        if not prepared.graph_patch.is_empty:
            runtime.store.graph.apply_patch(tl, step, prepared.graph_patch)
            if any(ed.invalidated_by_predicates for ed in prepared.graph_patch.entities) or any(
                rd.invalidated_by_predicates for rd in prepared.graph_patch.edges
            ):
                runtime.store.metadata.set("_has_invalidation_triggers", "1")
        if prepared.prepared_commitments:
            runtime.store.commitments.record(tl, list(prepared.prepared_commitments))
            if any(c.invalidated_by_predicates for c in prepared.prepared_commitments):
                runtime.store.metadata.set("_has_invalidation_triggers", "1")

        indexed_exemplars: list[VoiceExemplar] = []
        if prepared.prepared_exemplars:
            runtime.store.voice.insert(tl, list(prepared.prepared_exemplars))
            indexed_exemplars = [ex for ex, _ in prepared.prepared_exemplars]

        checkpoint: StepCheckpoint | None = None
        if prepared.record_checkpoint:
            checkpoint = runtime.store.checkpoints.record(
                tl,
                step,
                content_hash=prepared.content_hash,
                metadata=dict(prepared.checkpoint_metadata)
                if prepared.checkpoint_metadata is not None
                else None,
            )

        return PipelineResult(
            episodes=tuple(committed_episodes),
            exemplars=tuple(indexed_exemplars),
            checkpoint=checkpoint,
            epistemic_ids=tuple(epistemic_ids),
        )

    @classmethod
    def emit_after_commit(
        cls,
        runtime: EngineContext,
        timeline_id: str,
        step: int,
        result: PipelineResult,
    ) -> None:
        for hook in runtime.hooks:
            hook.on_after_commit(step, timeline_id, result.episodes, result.exemplars)

    @classmethod
    def execute(
        cls,
        runtime: EngineContext,
        timeline_id: str,
        step: int,
        batch: StepCommitBatch,
        *,
        active_state_step: int | None = None,
        extra_persist: Callable[[PipelineResult], None] | None = None,
        max_conflict_retries: int = 16,
    ) -> PipelineResult:
        attempts = max(1, int(max_conflict_retries))
        result: PipelineResult | None = None
        for attempt in range(attempts):
            prepared = cls.prepare(
                runtime,
                timeline_id,
                step,
                batch,
                active_state_step=active_state_step,
            )
            try:
                with runtime.store.transaction():
                    result = cls.persist(runtime, prepared)
                    if extra_persist is not None:
                        extra_persist(result)
                break
            except ConcurrentWriteConflictError:
                if attempt + 1 >= attempts:
                    raise
        assert result is not None
        cls.emit_after_commit(runtime, timeline_id, step, result)
        return result


__all__ = [
    "PipelineResult",
    "PreparedWriteBatch",
    "StepCommitBatch",
    "WritePipeline",
    "embed_epistemic_updates",
    "embed_prepared_episodes",
    "gate_delta",
    "prepare_episode_record",
    "prepare_voice_exemplars",
]
