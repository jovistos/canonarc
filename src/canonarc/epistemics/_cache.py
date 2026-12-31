"""Thread-safe bounded LRU cache for resolved POV belief lists (Layer 2)."""

from __future__ import annotations

import copy
import threading
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..models import ResolvedBelief
from ..store import StorageBackend

POVCacheKey = tuple[
    str,
    tuple[str, ...],
    int,
    Literal["closed", "open"],
    bool,
    bool,
    Literal["chains", "public", "reader"],
    bool,
]


@dataclass(frozen=True, slots=True)
class ChainResolution:
    """Resolved beliefs plus inactive target keys for one observer chain."""

    beliefs: tuple[ResolvedBelief, ...]
    inactive_keys: frozenset[tuple[str, str]]


def clone_beliefs(beliefs: Sequence[ResolvedBelief]) -> list[ResolvedBelief]:
    cloned: list[ResolvedBelief] = []
    for belief in beliefs:
        b_val = (
            copy.deepcopy(belief.believed_value)
            if isinstance(belief.believed_value, dict)
            else belief.believed_value
        )
        gt_val = (
            copy.deepcopy(belief.ground_truth_value)
            if isinstance(belief.ground_truth_value, dict)
            else belief.ground_truth_value
        )
        cloned.append(
            belief.model_copy(
                update={
                    "observer_chain": list(belief.observer_chain),
                    "believed_value": b_val,
                    "ground_truth_value": gt_val,
                }
            )
        )
    return cloned


def clone_chain_resolution(resolution: ChainResolution) -> ChainResolution:
    return ChainResolution(
        beliefs=tuple(clone_beliefs(resolution.beliefs)),
        inactive_keys=resolution.inactive_keys,
    )


class POVCache:
    """Thread-safe per-store bounded LRU POV resolution cache."""

    def __init__(self, max_entries: int = 512) -> None:
        self._lock = threading.RLock()
        self._max_entries = max_entries
        self._entries: OrderedDict[POVCacheKey, tuple[int, ChainResolution]] = (
            OrderedDict()
        )

    def get(
        self,
        key: POVCacheKey,
        stamp: int,
    ) -> ChainResolution | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            cached_stamp, resolution = entry
            if cached_stamp != stamp:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return clone_chain_resolution(resolution)

    def put(
        self,
        key: POVCacheKey,
        stamp: int,
        resolution: ChainResolution,
    ) -> None:
        snapshot = clone_chain_resolution(resolution)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            elif len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
            self._entries[key] = (stamp, snapshot)


_POV_CACHES: weakref.WeakKeyDictionary[Any, POVCache] = weakref.WeakKeyDictionary()
_POV_CACHES_LOCK = threading.RLock()


def get_pov_cache(store: StorageBackend) -> POVCache | None:
    try:
        with _POV_CACHES_LOCK:
            cache = _POV_CACHES.get(store)
            if cache is None:
                cache = POVCache()
                _POV_CACHES[store] = cache
            return cache
    except TypeError:
        return None


__all__ = [
    "ChainResolution",
    "POVCache",
    "POVCacheKey",
    "clone_beliefs",
    "clone_chain_resolution",
    "get_pov_cache",
]
