"""Transaction-boundary regression tests for the two-phase write pipeline.

The engine must never hold the SQLite write lock while performing network I/O
(embeddings). These tests instrument the embedder and the store transaction so a
regression is caught directly rather than observed as lock contention.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import numpy as np

from canonarc import EntityRecord, EpisodeInput, StepDelta, World, WorldPlugins
from canonarc.embedders import OfflineNgramEmbedder
from canonarc.engine import RetrievalQuery
from canonarc.models import EntityDelta, EpistemicUpdate
from canonarc.store import SQLiteStore


class TransactionProbeStore(SQLiteStore):
    """SQLiteStore that records transaction nesting depth and the maximum observed depth."""

    def __init__(self, db_path: str = ":memory:") -> None:
        super().__init__(db_path)
        self.depth = 0
        self.max_depth = 0

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.depth += 1
        self.max_depth = max(self.max_depth, self.depth)
        try:
            with super().transaction():
                yield
        finally:
            self.depth -= 1


class TransactionProbeEmbedder(OfflineNgramEmbedder):
    """Embedder that records the store transaction depth at every embedding call."""

    def __init__(self, store: TransactionProbeStore) -> None:
        super().__init__()
        self._store = store
        self.observed_depths: list[int] = []
        self.call_count = 0

    def embed_text(self, text: str) -> np.ndarray:
        self._record()
        return super().embed_text(text)

    def embed_batch(self, texts: Sequence[str]) -> list[np.ndarray]:
        self._record()
        return super().embed_batch(texts)

    def _record(self) -> None:
        self.observed_depths.append(self._store.depth)
        self.call_count += 1


def _build_world() -> tuple[World, TransactionProbeStore, TransactionProbeEmbedder]:
    store = TransactionProbeStore()
    embedder = TransactionProbeEmbedder(store)
    world = World(store=store, plugins=WorldPlugins(embedder=embedder))
    return world, store, embedder


def test_step_transaction_embeds_before_opening_the_db_transaction() -> None:
    world, store, embedder = _build_world()
    try:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_elena", canonical_name="Elena", kind="character"),
            step=0,
        )
        with tl.step(step=1, query=RetrievalQuery(text="Elena arrives.")) as tx:
            tx.stage_delta(
                StepDelta(
                    episodes=[
                        EpisodeInput(
                            summary="Elena arrives at the station.",
                            witnesses=["char_elena"],
                        )
                    ],
                    epistemic_updates=[
                        EpistemicUpdate(
                            scope="chain",
                            observer_chain=["char_elena"],
                            target_type="episode",
                            target_key="ep_arrival",
                            believed_payload={"summary": "She saw the arrival."},
                        )
                    ],
                )
            )

        assert embedder.call_count > 0, "expected the pipeline to embed episode summaries"
        assert all(depth == 0 for depth in embedder.observed_depths), (
            "embed_text(s) ran while a storage transaction was active: "
            f"{embedder.observed_depths}"
        )
        assert store.max_depth == 1, "the commit path should use exactly one transaction"
    finally:
        world.close()


def test_commit_step_embeds_before_opening_the_db_transaction() -> None:
    world, store, embedder = _build_world()
    try:
        tl = world.timeline("main")
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_elena", canonical_name="Elena")],
                episodes=[EpisodeInput(summary="Elena arrives at the station.")],
            ),
        )
        assert embedder.call_count > 0
        assert all(depth == 0 for depth in embedder.observed_depths)
        assert store.max_depth == 1
    finally:
        world.close()
