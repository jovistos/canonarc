from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..models import (
    CommitResult,
    EpisodeInput,
    EpisodeRecord,
    GraphPatch,
    StepDelta,
    VoiceExemplar,
)
from .pipeline import (
    StepCommitBatch,
    WritePipeline,
    embed_epistemic_updates,
    embed_prepared_episodes,
    prepare_episode_record,
)
from .runtime import EngineContext

__all__ = [
    "apply_delta_impl",
    "commit_step_impl",
    "embed_epistemic_updates",
    "embed_prepared_episodes",
    "index_episodes_impl",
    "prepare_episode_record",
]


def apply_delta_impl(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    delta: StepDelta,
) -> list[EpisodeRecord]:
    """Applies one delta through the unified write pipeline (no checkpoint)."""
    result = WritePipeline.execute(
        runtime,
        timeline_id,
        step,
        StepCommitBatch(delta=delta, record_checkpoint=False),
    )
    return list(result.episodes)


def index_episodes_impl(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    episodes: Sequence[EpisodeInput],
) -> list[EpisodeRecord]:
    """Indexes standalone episodes through the unified write pipeline (no checkpoint)."""
    if not episodes or not runtime.policy.graph.has_tier(6):
        return []
    result = WritePipeline.execute(
        runtime,
        timeline_id,
        step,
        StepCommitBatch(delta=StepDelta(episodes=list(episodes)), record_checkpoint=False),
    )
    return list(result.episodes)


def commit_step_impl(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    *,
    delta: StepDelta | None = None,
    exemplars: Sequence[VoiceExemplar] = (),
    episodes: Sequence[EpisodeInput] = (),
    bypass_gate: bool = False,
    skip_embeddings: bool = False,
    content_hash: str | None = None,
    checkpoint_metadata: Mapping[str, object] | None = None,
    record_checkpoint: bool = True,
    graph_patch: GraphPatch | None = None,
) -> CommitResult:
    """Commits one step atomically through the unified write pipeline.

    ``episodes`` are merged into ``delta.episodes`` *before* entering the pipeline,
    so the whole step is a single pipeline execution and a single storage transaction.
    """
    merged = delta if delta is not None else StepDelta()
    if episodes:
        merged = merged.model_copy(
            update={"episodes": [*merged.episodes, *episodes]}
        )
    result = WritePipeline.execute(
        runtime,
        timeline_id,
        step,
        StepCommitBatch(
            delta=merged,
            exemplars=tuple(exemplars),
            bypass_gate=bypass_gate,
            skip_embeddings=skip_embeddings,
            record_checkpoint=record_checkpoint,
            content_hash=content_hash,
            checkpoint_metadata=checkpoint_metadata,
            graph_patch=graph_patch,
        ),
    )
    return result.to_commit_result(timeline_id, step)
