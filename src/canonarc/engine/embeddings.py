from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ..embedders import (
    Embedder,
    EmbedderMismatchError,
    embed_texts_batch,
    get_embedder_info,
)
from ..store import ReindexableRepo, StorageBackend


class EmbeddingManager:
    """Owns embedding generation, store-compatibility checks, and bulk re-indexing.

    This is a plain engine service initialized with its storage backend and embedder;
    it deliberately has no dependency on ``World`` or ``Timeline``.
    """

    def __init__(
        self,
        store: StorageBackend,
        embedder: Embedder,
        *,
        on_mismatch: Literal["raise", "warn", "reindex", "ignore"] = "raise",
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.on_mismatch = on_mismatch
        self._verified = False
        self._metadata_writes = 0

    # --- Compatibility & Metadata ---

    def _handle_mismatch(
        self,
        msg: str,
        *,
        allow_reindex: bool = False,
        stacklevel: int = 4,
    ) -> None:
        if self.on_mismatch == "raise":
            raise EmbedderMismatchError(msg)
        if allow_reindex and self.on_mismatch == "reindex":
            self.reindex()
            return
        if self.on_mismatch == "warn":
            warnings.warn(
                f"{msg} Call world.reindex_embeddings() to migrate stored vectors.",
                UserWarning,
                stacklevel=stacklevel,
            )

    def check_compatibility(self) -> None:
        """Verifies the active embedder matches any embedder/dimension recorded in the store."""
        reindex_repo = self.store.reindex
        if reindex_repo is None:
            return
        stored_id, stored_dim = reindex_repo.get_embedding_metadata()
        if stored_id is None and stored_dim is None:
            return
        current_id, current_dim = get_embedder_info(self.embedder)
        id_mismatch = stored_id is not None and stored_id != current_id
        dim_mismatch = (
            stored_dim is not None and current_dim is not None and stored_dim != current_dim
        )
        if not id_mismatch and not dim_mismatch:
            self._verified = True
            return

        msg = (
            f"Store embeddings were created with embedder={stored_id!r}, dim={stored_dim}, "
            f"but engine was initialized with embedder={current_id!r}, dim={current_dim}."
        )
        self._handle_mismatch(msg, allow_reindex=True, stacklevel=4)

    def _record_embedder_metadata(self, vectors: Sequence[Any]) -> None:
        """Records embedder_id and vector dimension in store metadata on first write."""
        if self._verified or not vectors:
            return
        reindex_repo = self.store.reindex
        if reindex_repo is None:
            self._verified = True
            return
        dim = len(vectors[0])
        if dim <= 0:
            return
        stored_id, stored_dim = reindex_repo.get_embedding_metadata()
        current_id, _ = get_embedder_info(self.embedder)
        if stored_id is None and stored_dim is None:
            reindex_repo.set_embedding_metadata(current_id, dim)
            self._metadata_writes += 1
            self._verified = True
            return
        if (stored_id is not None and stored_id != current_id) or (
            stored_dim is not None and stored_dim != dim
        ):
            msg = (
                f"Store embeddings were created with embedder={stored_id!r}, dim={stored_dim}, "
                f"but active embedder produced embedder={current_id!r}, dim={dim}."
            )
            self._handle_mismatch(msg, allow_reindex=False, stacklevel=4)
        self._verified = True

    # --- Embedding ---

    def embed_texts(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Batch-embeds texts and records embedder metadata on the first write."""
        vectors = embed_texts_batch(self.embedder, texts)
        self._record_embedder_metadata(vectors)
        return vectors

    # --- Re-indexing ---

    def _reembed_rows_batched(
        self,
        rows: Sequence[tuple[str, str, str]],
        *,
        step_size: int,
        detected_dim: int | None,
    ) -> tuple[list[tuple[str, str, bytes]], int | None]:
        updates: list[tuple[str, str, bytes]] = []
        for i in range(0, len(rows), step_size):
            chunk = rows[i : i + step_size]
            vecs = embed_texts_batch(self.embedder, [r[2] for r in chunk])
            if vecs and detected_dim is None:
                detected_dim = len(vecs[0])
            for (tl, item_id, _), vec in zip(chunk, vecs):
                updates.append((tl, item_id, vec.tobytes()))
        return updates, detected_dim

    def _require_reindex_repo(self) -> ReindexableRepo:
        reindex_repo = self.store.reindex
        if reindex_repo is None:
            raise NotImplementedError(
                "Active store backend does not support reindex_embeddings()."
            )
        return reindex_repo

    def reindex(self, batch_size: int = 128) -> dict[str, int]:
        """Re-embeds all stored episodes, voice exemplars, and epistemic overrides in batches."""
        reindex_repo = self._require_reindex_repo()

        ep_rows = reindex_repo.list_episodes_for_reembed()
        vo_rows = reindex_repo.list_voice_for_reembed()
        step_size = max(1, batch_size)

        ep_updates, detected_dim = self._reembed_rows_batched(
            ep_rows, step_size=step_size, detected_dim=None
        )
        vo_updates, detected_dim = self._reembed_rows_batched(
            vo_rows, step_size=step_size, detected_dim=detected_dim
        )

        epi_updates: list[tuple[int, bytes]] = []
        epi_rows = reindex_repo.list_epistemic_overrides_for_reembed()
        for i in range(0, len(epi_rows), step_size):
            chunk = epi_rows[i : i + step_size]
            vecs = embed_texts_batch(self.embedder, [r[1] for r in chunk])
            if vecs and detected_dim is None:
                detected_dim = len(vecs[0])
            for (epi_id, _), vec in zip(chunk, vecs):
                epi_updates.append((epi_id, vec.tobytes()))

        current_id, known_dim = get_embedder_info(self.embedder)
        final_dim = detected_dim or known_dim
        if final_dim is None:
            probe = self.embedder.embed_text("probe")
            final_dim = len(probe)

        with self.store.transaction():
            n_ep = reindex_repo.update_episode_embeddings(ep_updates)
            n_vo = reindex_repo.update_voice_embeddings(vo_updates)
            n_epi = reindex_repo.update_epistemic_embeddings(epi_updates)
            reindex_repo.set_embedding_metadata(current_id, final_dim)
        self._verified = True
        return {"episodes": n_ep, "voice_exemplars": n_vo, "epistemic_overrides": n_epi}
