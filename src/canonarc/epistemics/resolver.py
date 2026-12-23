from __future__ import annotations

import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..keys import alias_subject_key, edge_subject_key
from ..models import (
    BeliefGap,
    EpistemicDiffReport,
    EpistemicRepresentation,
    EpistemicScope,
    EpistemicSource,
    EpistemicStatus,
    ResolvedBelief,
    TargetType,
    extract_episode_override_summary,
)
from ..store import RevisionStampedStore, StorageBackend, WatermarkedGraphRepo
from ._awareness import query_awareness  # noqa: F401  (re-exported for the public resolver API)
from ._resolver_support import (
    _classify_gap_kind,
    _derive_truth_status,
    _resolve_watermarked_graph_fallback,
)
from .pov import (
    PUBLIC_OBSERVER_CHAIN,
    READER_DEFAULT_ID,
    POVSpec,
    ResolvedPOV,
)

_POVCacheKey = tuple[
    str,
    tuple[str, ...],
    int,
    Literal["closed", "open"],
    bool,
    bool,
    Literal["chains", "public", "reader"],
]


class _POVCache:
    """Thread-safe per-store incremental POV watermark cache."""

    def __init__(self, max_entries: int = 512) -> None:
        self._lock = threading.RLock()
        self._max_entries = max_entries
        self._entries: dict[_POVCacheKey, tuple[int, list[ResolvedBelief]]] = {}
        self._watermarks: dict[tuple[str, tuple[str, ...]], int] = {}

    def get(
        self,
        key: _POVCacheKey,
        stamp: int,
    ) -> list[ResolvedBelief] | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            cached_stamp, beliefs = entry
            if cached_stamp != stamp:
                self._entries.pop(key, None)
                return None
            return list(beliefs)

    def put(
        self,
        key: _POVCacheKey,
        stamp: int,
        beliefs: list[ResolvedBelief],
    ) -> None:
        timeline_id, chain_tuple, cutoff_step = key[0], key[1], key[2]
        with self._lock:
            if len(self._entries) >= self._max_entries:
                # Evict oldest inserted key to keep memory bounded.
                oldest = next(iter(self._entries))
                self._entries.pop(oldest, None)
            self._entries[key] = (stamp, list(beliefs))
            self._watermarks[(timeline_id, chain_tuple)] = cutoff_step


_POV_CACHES: weakref.WeakKeyDictionary[Any, _POVCache] = weakref.WeakKeyDictionary()
_POV_CACHES_LOCK = threading.RLock()


def _get_pov_cache(store: StorageBackend) -> _POVCache | None:
    if not isinstance(store, RevisionStampedStore):
        return None
    try:
        with _POV_CACHES_LOCK:
            cache = _POV_CACHES.get(store)
            if cache is None:
                cache = _POVCache()
                _POV_CACHES[store] = cache
            return cache
    except TypeError:
        return None


def _resolve_single_pov_with_gt(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    clean_chain: list[str],
    *,
    query_chain: list[str],
    scope_mode: Literal["chains", "public", "reader"],
    epistemic_default: Literal["closed", "open"],
    include_ground_truth: bool,
    gt_values: _GroundTruthValues,
    gt_valid_from: dict[tuple[TargetType, str], int],
    disguise_alias_keys: set[str],
    tracked_targets: set[tuple[TargetType, str]] | None = None,
) -> list[ResolvedBelief]:
    order = len(clean_chain)
    all_latest = _get_scoped_active_beliefs(
        store,
        timeline_id,
        cutoff_step,
        query_chain,
        scope_mode=scope_mode,
        clean_chain=clean_chain,
        include_inactive=True,
    )
    inactive_keys: set[tuple[str, str]] = {
        (b.target_type, b.target_key) for b in all_latest if b.status != "active"
    }

    resolved, seen_targets = _resolve_graph_beliefs(
        store,
        timeline_id,
        cutoff_step,
        clean_chain,
        query_chain=query_chain,
        scope_mode=scope_mode,
        order=order,
        gt_values=gt_values,
        include_ground_truth=include_ground_truth,
    )
    ep_resolved, ep_seen_targets = _resolve_episode_beliefs(
        store,
        timeline_id,
        cutoff_step,
        clean_chain,
        query_chain=query_chain,
        scope_mode=scope_mode,
        order=order,
        gt_values=gt_values,
        include_ground_truth=include_ground_truth,
    )
    resolved.extend(ep_resolved)
    seen_targets.update(ep_seen_targets)

    if epistemic_default == "open":
        if scope_mode in ("public", "reader"):
            seen_targets.update(
                tracked_targets
                if tracked_targets is not None
                else _collect_tracked_targets(store, timeline_id, cutoff_step)
            )
        resolved.extend(
            _resolve_open_world_beliefs(
                gt_values,
                gt_valid_from,
                disguise_alias_keys=disguise_alias_keys,
                seen_targets=seen_targets,
                inactive_keys=inactive_keys,
                cutoff_step=cutoff_step,
                order=order,
                clean_chain=clean_chain,
                include_ground_truth=include_ground_truth,
            )
        )

    resolved.sort(key=lambda b: (b.target_type, b.target_key))
    return resolved


def resolve_pov(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_chain: Sequence[str],
    *,
    epistemic_default: Literal["closed", "open"] = "open",
    include_ground_truth: bool = False,
    include_episodes: bool = True,
    scope_mode: Literal["chains", "public", "reader"] = "chains",
) -> list[ResolvedBelief]:
    """Resolves the unified epistemic world view for an arbitrary-depth observer_chain.

    ``scope_mode="public"`` matches only public belief rows (using a private
    sentinel query chain internally), while ``scope_mode="reader"`` matches
    public rows plus rows whose chain is exactly the supplied reader chain.
    """
    clean_chain = [c.strip() for c in observer_chain if isinstance(c, str) and c.strip()]
    if scope_mode == "public":
        query_chain = list(PUBLIC_OBSERVER_CHAIN)
    elif scope_mode == "reader":
        if not clean_chain:
            clean_chain = [READER_DEFAULT_ID]
        query_chain = list(clean_chain)
    else:
        if not clean_chain:
            return []
        query_chain = list(clean_chain)

    cache = _get_pov_cache(store)
    cache_key: _POVCacheKey = (
        timeline_id,
        tuple(clean_chain),
        int(cutoff_step),
        epistemic_default,
        bool(include_ground_truth),
        bool(include_episodes),
        scope_mode,
    )
    stamp = (
        store.revision_stamp(timeline_id)
        if isinstance(store, RevisionStampedStore)
        else 0
    )
    if cache is not None:
        hit = cache.get(cache_key, stamp)
        if hit is not None:
            return hit

    gt_values, gt_valid_from, disguise_alias_keys = _materialize_ground_truth(
        store, timeline_id, cutoff_step, include_episodes=include_episodes
    )
    resolved = _resolve_single_pov_with_gt(
        store,
        timeline_id,
        cutoff_step,
        clean_chain,
        query_chain=query_chain,
        scope_mode=scope_mode,
        epistemic_default=epistemic_default,
        include_ground_truth=include_ground_truth,
        gt_values=gt_values,
        gt_valid_from=gt_valid_from,
        disguise_alias_keys=disguise_alias_keys,
    )
    if cache is not None:
        cache.put(cache_key, stamp, resolved)
    return resolved


def resolve_pov_batch(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_chains: Sequence[Sequence[str]],
    *,
    epistemic_default: Literal["closed", "open"] = "open",
    include_ground_truth: bool = False,
    include_episodes: bool = True,
    scope_mode: Literal["chains", "public", "reader"] = "chains",
) -> dict[tuple[str, ...], list[ResolvedBelief]]:
    """Batched multi-observer POV resolution sharing ground truth and watermark cache."""
    if not observer_chains:
        return {}
    cache = _get_pov_cache(store)
    stamp = (
        store.revision_stamp(timeline_id)
        if isinstance(store, RevisionStampedStore)
        else 0
    )
    results: dict[tuple[str, ...], list[ResolvedBelief]] = {}
    misses: list[tuple[list[str], list[str], _POVCacheKey]] = []
    seen_keys: set[tuple[str, ...]] = set()

    for raw_chain in observer_chains:
        clean_chain = [c.strip() for c in raw_chain if isinstance(c, str) and c.strip()]
        if scope_mode == "public":
            query_chain = list(PUBLIC_OBSERVER_CHAIN)
        elif scope_mode == "reader":
            if not clean_chain:
                clean_chain = [READER_DEFAULT_ID]
            query_chain = list(clean_chain)
        else:
            if not clean_chain:
                continue
            query_chain = list(clean_chain)
        chain_key = tuple(clean_chain)
        if chain_key in seen_keys:
            continue
        seen_keys.add(chain_key)
        cache_key: _POVCacheKey = (
            timeline_id,
            chain_key,
            int(cutoff_step),
            epistemic_default,
            bool(include_ground_truth),
            bool(include_episodes),
            scope_mode,
        )
        if cache is not None:
            hit = cache.get(cache_key, stamp)
            if hit is not None:
                results[chain_key] = hit
                continue
        misses.append((clean_chain, query_chain, cache_key))

    if misses:
        gt_values, gt_valid_from, disguise_alias_keys = _materialize_ground_truth(
            store, timeline_id, cutoff_step, include_episodes=include_episodes
        )
        tracked_targets = (
            _collect_tracked_targets(store, timeline_id, cutoff_step)
            if epistemic_default == "open" and scope_mode in ("public", "reader")
            else None
        )
        for clean_chain, query_chain, cache_key in misses:
            resolved = _resolve_single_pov_with_gt(
                store,
                timeline_id,
                cutoff_step,
                clean_chain,
                query_chain=query_chain,
                scope_mode=scope_mode,
                epistemic_default=epistemic_default,
                include_ground_truth=include_ground_truth,
                gt_values=gt_values,
                gt_valid_from=gt_valid_from,
                disguise_alias_keys=disguise_alias_keys,
                tracked_targets=tracked_targets,
            )
            results[cache_key[1]] = resolved
            if cache is not None:
                cache.put(cache_key, stamp, resolved)

    return results


@dataclass(frozen=True)
class PrefixSupport:
    """One resolved prefix in an independent higher-order support check.

    ``supported`` is ``False`` for a placeholder entry emitted when a requested
    target has no belief under that prefix.  Each supported entry carries the
    originating :class:`ResolvedBelief` so callers can inspect provenance as
    well as the compact ``formed_at_step`` / ``as_of_step`` / value / truth
    summary.
    """

    prefix: tuple[str, ...]
    belief_order: int
    formed_at_step: int | None
    as_of_step: int | None
    believed_value: dict[str, Any] | str | None
    truth_status: str | None
    target_type: str | None
    target_key: str | None
    source: str | None = None
    supported: bool = True
    is_shortcut: bool = False
    belief: ResolvedBelief | None = None

    @property
    def order(self) -> int:
        """Alias for ``belief_order`` (the nominal prefix length)."""
        return self.belief_order


@dataclass(frozen=True)
class PrefixSupportTrace:
    """Resolved support trace for every prefix of an observer chain."""

    observer_chain: tuple[str, ...]
    at_step: int
    prefixes: tuple[PrefixSupport, ...]
    effective_order: int
    target_type: str | None = None
    target_key: str | None = None

    @property
    def entries(self) -> tuple[PrefixSupport, ...]:
        """Alias for ``prefixes`` for callers that prefer trace terminology."""
        return self.prefixes

    @property
    def primary_prefixes(self) -> tuple[PrefixSupport, ...]:
        """Entries for prefixes of the full chain (shortcuts excluded)."""
        return tuple(entry for entry in self.prefixes if not entry.is_shortcut)

    @property
    def shortcuts(self) -> tuple[PrefixSupport, ...]:
        """Lower-order shortcut entries (for example ``[q_k]``/``[q_k-1, q_k]``)."""
        return tuple(entry for entry in self.prefixes if entry.is_shortcut)

    @property
    def supported_entries(self) -> tuple[PrefixSupport, ...]:
        return tuple(entry for entry in self.prefixes if entry.supported)


def _dedup_prefixes(prefixes: Sequence[tuple[str, ...]]) -> list[tuple[str, ...]]:
    seen: set[tuple[str, ...]] = set()
    ordered: list[tuple[str, ...]] = []
    for prefix in prefixes:
        if prefix and prefix not in seen:
            seen.add(prefix)
            ordered.append(prefix)
    return ordered


def trace_prefixes(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_chain: Sequence[str],
    *,
    target_type: TargetType | None = None,
    target_key: str | None = None,
    include_ground_truth: bool = False,
    include_episodes: bool = True,
) -> PrefixSupportTrace:
    """Resolves every prefix of ``observer_chain`` plus lower-order shortcuts.

    Prefixes are checked independently (never collapsed): for a chain
    ``[q1, q2, q3]`` this resolves ``[q1]``, ``[q1, q2]``, ``[q1, q2, q3]`` and
    the shortcuts ``[q3]`` / ``[q2, q3]``.  The result certifies the effective
    order actually backed by beliefs rather than the nominal chain length.
    """
    clean_chain = tuple(
        c.strip() for c in observer_chain if isinstance(c, str) and c.strip()
    )
    if not clean_chain:
        return PrefixSupportTrace(
            observer_chain=(),
            at_step=cutoff_step,
            prefixes=(),
            effective_order=0,
            target_type=target_type,
            target_key=target_key,
        )

    primary = [
        clean_chain[: index + 1] for index in range(len(clean_chain))
    ]
    shortcuts: list[tuple[str, ...]] = [(clean_chain[-1],)]
    if len(clean_chain) >= 2:
        shortcuts.append(clean_chain[-2:])
    shortcut_set = set(shortcuts)
    # Primary prefixes stay primary even when they coincide with a shortcut
    # (for example the full chain of a 2-agent trace).
    primary_set = set(primary)
    ordered = _dedup_prefixes([*primary, *shortcuts])

    entries: list[PrefixSupport] = []
    supported_orders: list[int] = []
    for prefix in ordered:
        beliefs = resolve_pov(
            store,
            timeline_id,
            cutoff_step,
            prefix,
            epistemic_default="closed",
            include_ground_truth=include_ground_truth,
            include_episodes=include_episodes,
        )
        matched = [
            belief
            for belief in beliefs
            if (target_type is None or belief.target_type == target_type)
            and (target_key is None or belief.target_key == target_key)
        ]
        is_shortcut = prefix in shortcut_set and prefix not in primary_set
        if not matched:
            entries.append(
                PrefixSupport(
                    prefix=prefix,
                    belief_order=len(prefix),
                    formed_at_step=None,
                    as_of_step=None,
                    believed_value=None,
                    truth_status=None,
                    target_type=target_type,
                    target_key=target_key,
                    supported=False,
                    is_shortcut=is_shortcut,
                )
            )
            continue
        for belief in matched:
            supported_orders.append(len(prefix))
            entries.append(
                PrefixSupport(
                    prefix=prefix,
                    belief_order=len(prefix),
                    formed_at_step=belief.formed_at_step,
                    as_of_step=belief.as_of_step,
                    believed_value=belief.believed_value,
                    truth_status=belief.truth_status,
                    target_type=belief.target_type,
                    target_key=belief.target_key,
                    source=belief.source,
                    supported=True,
                    is_shortcut=is_shortcut,
                    belief=belief,
                )
            )
    effective_order = max(supported_orders) if supported_orders else 0
    return PrefixSupportTrace(
        observer_chain=clean_chain,
        at_step=cutoff_step,
        prefixes=tuple(entries),
        effective_order=effective_order,
        target_type=target_type,
        target_key=target_key,
    )


_GroundTruthValues = dict[tuple[TargetType, str], dict[str, Any] | str]


def _materialize_ground_truth(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    *,
    include_episodes: bool,
) -> tuple[_GroundTruthValues, dict[tuple[TargetType, str], int], set[str]]:
    """Builds ground-truth values, valid-from steps, and disguise alias keys."""
    gt_entities, gt_aliases, gt_edges = store.graph.get_active_state(
        timeline_id, cutoff_step
    )
    gt_episodes = (
        [ep for ep, _ in store.episodes.get_lineage_candidates(timeline_id, cutoff_step)]
        if include_episodes
        else []
    )

    gt_values: _GroundTruthValues = {}
    gt_valid_from: dict[tuple[TargetType, str], int] = {}
    disguise_alias_keys: set[str] = set()

    for ent in gt_entities:
        key: tuple[TargetType, str] = ("entity", ent.entity_id)
        gt_values[key] = dict(ent.state)
        gt_valid_from[key] = ent.valid_from_step

    for edge in gt_edges:
        ekey = edge_subject_key(
            edge.source_id, edge.target_id, edge.relation_type
        )
        key = ("edge", ekey)
        gt_values[key] = dict(edge.state)
        gt_valid_from[key] = edge.valid_from_step

    for alias in gt_aliases:
        akey = alias_subject_key(alias.entity_id, alias.alias)
        key = ("alias", akey)
        aval: dict[str, Any] = {
            "alias": alias.alias,
            "entity_id": alias.entity_id,
            "kind": alias.kind,
        }
        if alias.persona_name is not None:
            aval["persona_name"] = alias.persona_name
        gt_values[key] = aval
        gt_valid_from[key] = alias.valid_from_step
        if alias.kind == "disguise":
            disguise_alias_keys.add(akey)

    for ep in gt_episodes:
        key = ("episode", ep.episode_id)
        gt_values[key] = ep.summary
        gt_valid_from[key] = ep.step

    return gt_values, gt_valid_from, disguise_alias_keys


def _scope_allows(
    scope: str,
    observer_chain: Sequence[str],
    *,
    scope_mode: Literal["chains", "public", "reader"],
    clean_chain: Sequence[str],
) -> bool:
    """Returns True when a belief row's scope belongs to the requested view."""
    if scope_mode == "public":
        return scope == "public"
    if scope_mode == "reader":
        if scope == "public":
            return True
        return scope == "chain" and list(observer_chain) == list(clean_chain)
    return True


def _collect_tracked_targets(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
) -> set[tuple[TargetType, str]]:
    """Collects targets with explicit beliefs for any observer chain in the timeline."""
    targets: set[tuple[TargetType, str]] = set()
    for chain in store.epistemics.list_observer_chains(timeline_id, cutoff_step):
        for row in store.epistemics.get_active_beliefs(
            timeline_id, cutoff_step, chain
        ):
            targets.add((row.target_type, row.target_key))
    return targets


def _get_scoped_active_beliefs(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int | None,
    query_chain: Sequence[str],
    *,
    scope_mode: Literal["chains", "public", "reader"],
    clean_chain: Sequence[str],
    target_types: Sequence[TargetType] | None = None,
    target_keys: Sequence[str] | None = None,
    include_inactive: bool = False,
):
    """Fetches latest beliefs then applies the POV scope filter for public/reader modes."""
    rows = store.epistemics.get_active_beliefs(
        timeline_id,
        cutoff_step,
        query_chain,
        target_types=target_types,
        target_keys=target_keys,
        include_inactive=True,
    )
    scoped = [
        row
        for row in rows
        if _scope_allows(
            str(row.scope),
            row.observer_chain,
            scope_mode=scope_mode,
            clean_chain=clean_chain,
        )
    ]
    if not include_inactive:
        scoped = [row for row in scoped if row.status == "active"]
    return scoped


def _resolve_graph_beliefs(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    clean_chain: Sequence[str],
    *,
    query_chain: Sequence[str],
    scope_mode: Literal["chains", "public", "reader"],
    order: int,
    gt_values: _GroundTruthValues,
    include_ground_truth: bool,
) -> tuple[list[ResolvedBelief], set[tuple[str, str]]]:
    """Resolves entity/edge/alias beliefs, joining watermarked revisions when available."""
    resolved: list[ResolvedBelief] = []
    seen_targets: set[tuple[str, str]] = set()

    if scope_mode == "chains" and isinstance(store.epistemics, WatermarkedGraphRepo):
        wm_rows = store.epistemics.resolve_watermarked_graph(
            timeline_id, cutoff_step, query_chain
        )
    else:
        wm_rows = _resolve_watermarked_graph_fallback(
            store,
            timeline_id,
            cutoff_step,
            query_chain,
            scope_mode=scope_mode,
            clean_chain=clean_chain,
        )
    for row in wm_rows:
        if not _scope_allows(
            str(row.scope),
            row.observer_chain,
            scope_mode=scope_mode,
            clean_chain=clean_chain,
        ):
            continue
        ttype: TargetType = row.target_type
        tkey = row.target_key
        seen_targets.add((ttype, tkey))

        gt_val = gt_values.get((ttype, tkey))
        believed_payload = row.believed_payload
        wm_val = dict(row.rev_state) if row.rev_state is not None else None
        has_override = believed_payload is not None
        has_wm = wm_val is not None

        if believed_payload is not None:
            if isinstance(wm_val, dict) and isinstance(believed_payload, dict):
                believed_val: dict[str, Any] | str = {**wm_val, **believed_payload}
            else:
                believed_val = dict(believed_payload)
        elif wm_val is not None:
            believed_val = wm_val
        else:
            believed_val = {}

        source: EpistemicSource = row.source
        truth = _derive_truth_status(
            target_type=ttype,
            believed_value=believed_val,
            ground_truth_value=gt_val,
            has_payload_override=has_override,
            has_watermarked_rev=has_wm,
            source=source,
            is_deceptive=row.is_deceptive,
        )
        scope: EpistemicScope = row.scope
        status: EpistemicStatus = row.status
        representation: EpistemicRepresentation = row.representation

        resolved.append(
            ResolvedBelief(
                observer_chain=list(clean_chain),
                belief_order=order,
                scope=scope,
                target_type=ttype,
                target_key=tkey,
                status=status,
                source=source,
                representation=representation,
                truth_status=truth,
                as_of_step=row.as_of_step,
                formed_at_step=row.formed_at_step,
                believed_value=believed_val,
                ground_truth_value=gt_val if include_ground_truth else None,
            )
        )

    return resolved, seen_targets


def _resolve_episode_beliefs(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    clean_chain: Sequence[str],
    *,
    query_chain: Sequence[str],
    scope_mode: Literal["chains", "public", "reader"],
    order: int,
    gt_values: _GroundTruthValues,
    include_ground_truth: bool,
) -> tuple[list[ResolvedBelief], set[tuple[str, str]]]:
    """Resolves episode beliefs, honoring override summaries and deceptive testimony."""
    resolved: list[ResolvedBelief] = []
    seen_targets: set[tuple[str, str]] = set()

    ep_beliefs = _get_scoped_active_beliefs(
        store,
        timeline_id,
        cutoff_step,
        query_chain,
        scope_mode=scope_mode,
        clean_chain=clean_chain,
        target_types=("episode",),
    )
    for b in ep_beliefs:
        tkey = b.target_key
        seen_targets.add(("episode", tkey))
        gt_val = gt_values.get(("episode", tkey))
        believed_payload = b.believed_payload
        override_summary = extract_episode_override_summary(
            believed_payload, b.metadata
        )
        has_override = believed_payload is not None or override_summary is not None
        is_deceptive_override = b.is_deceptive

        believed_val: dict[str, Any] | str
        if override_summary is not None:
            believed_val = override_summary
        elif believed_payload is not None:
            believed_val = dict(believed_payload)
        elif gt_val is not None:
            believed_val = gt_val
        else:
            believed_val = ""

        source = b.source
        truth = _derive_truth_status(
            target_type="episode",
            believed_value=believed_val,
            ground_truth_value=gt_val,
            has_payload_override=has_override,
            has_watermarked_rev=gt_val is not None,
            source=source,
            is_deceptive=is_deceptive_override,
        )
        resolved.append(
            ResolvedBelief(
                observer_chain=list(clean_chain),
                belief_order=order,
                scope=b.scope,
                target_type="episode",
                target_key=tkey,
                status=b.status,
                source=source,
                representation=b.representation,
                truth_status=truth,
                as_of_step=b.as_of_step,
                formed_at_step=b.step,
                believed_value=believed_val,
                ground_truth_value=gt_val if include_ground_truth else None,
            )
        )

    return resolved, seen_targets


def _resolve_open_world_beliefs(
    gt_values: _GroundTruthValues,
    gt_valid_from: dict[tuple[TargetType, str], int],
    *,
    disguise_alias_keys: set[str],
    seen_targets: set[tuple[str, str]],
    inactive_keys: set[tuple[str, str]],
    cutoff_step: int,
    order: int,
    clean_chain: Sequence[str],
    include_ground_truth: bool,
) -> list[ResolvedBelief]:
    """Adds implicit public beliefs for ground-truth targets not explicitly tracked."""
    resolved: list[ResolvedBelief] = []
    for (ttype, tkey), gt_val in gt_values.items():
        if ttype == "episode":
            continue
        if (ttype, tkey) in seen_targets or (ttype, tkey) in inactive_keys:
            continue
        if ttype == "alias" and tkey in disguise_alias_keys:
            continue
        resolved.append(
            ResolvedBelief(
                observer_chain=list(clean_chain),
                belief_order=order,
                scope="public",
                target_type=ttype,
                target_key=tkey,
                status="active",
                source="perception",
                representation="implicit",
                truth_status="aligned",
                as_of_step=cutoff_step,
                formed_at_step=gt_valid_from.get((ttype, tkey), 0),
                believed_value=dict(gt_val) if isinstance(gt_val, dict) else gt_val,
                ground_truth_value=(
                    (dict(gt_val) if isinstance(gt_val, dict) else gt_val)
                    if include_ground_truth
                    else None
                ),
            )
        )

    return resolved


ObserverArg = str | Sequence[str] | POVSpec


@dataclass(frozen=True)
class ResolvedObserverView:
    """One side of an epistemic comparison resolved into concrete beliefs."""

    label: str
    beliefs: list[ResolvedBelief]
    simple_entity_id: str | None = None
    is_omniscient: bool = False


@dataclass(frozen=True)
class _ObserverRequest:
    kind: Literal["chain", "spec", "omniscient"]
    label: str
    chain: tuple[str, ...] = ()
    spec: POVSpec | None = None


def _clean_observer_chain(chain: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        part.strip() for part in chain if isinstance(part, str) and part.strip()
    )


def _normalize_observer_request(observer: ObserverArg) -> _ObserverRequest:
    if isinstance(observer, POVSpec):
        if observer.scope_mode == "public":
            return _ObserverRequest(kind="spec", label="public", spec=observer)
        if observer.scope_mode == "reader":
            return _ObserverRequest(kind="spec", label="reader", spec=observer)
        chain = _clean_observer_chain(observer.chain)
        if chain:
            return _ObserverRequest(
                kind="spec", label=">".join(chain), chain=chain, spec=observer
            )
        entity_ids = _clean_observer_chain(observer.entity_ids)
        if entity_ids:
            label = entity_ids[0] if len(entity_ids) == 1 else "+".join(entity_ids)
            return _ObserverRequest(
                kind="spec", label=label, chain=entity_ids, spec=observer
            )
        return _ObserverRequest(kind="omniscient", label="omniscient")

    if isinstance(observer, str):
        token = observer.strip()
        if not token:
            raise ValueError("Observer identity must be a non-empty string.")
        if token == "omniscient":
            return _ObserverRequest(kind="omniscient", label="omniscient")
        if token == "public":
            return _ObserverRequest(
                kind="spec", label="public", spec=POVSpec.public()
            )
        if token == "reader":
            return _ObserverRequest(
                kind="spec", label="reader", spec=POVSpec.reader()
            )
        return _ObserverRequest(kind="chain", label=token, chain=(token,))

    if isinstance(observer, Sequence):
        chain = _clean_observer_chain(observer)
        if not chain:
            raise ValueError("Observer chain must contain at least one entity id.")
        return _ObserverRequest(kind="chain", label=">".join(chain), chain=chain)

    raise TypeError(f"Unsupported observer specification: {observer!r}")


def _simple_entity_request(request: _ObserverRequest) -> str | None:
    if request.kind == "chain" and len(request.chain) == 1:
        return request.chain[0]
    if (
        request.kind == "spec"
        and request.spec is not None
        and request.spec.scope_mode == "chains"
        and len(_clean_observer_chain(request.spec.chain)) == 1
    ):
        return _clean_observer_chain(request.spec.chain)[0]
    if (
        request.kind == "spec"
        and request.spec is not None
        and request.spec.scope_mode == "chains"
        and not _clean_observer_chain(request.spec.chain)
        and len(_clean_observer_chain(request.spec.entity_ids)) == 1
    ):
        return _clean_observer_chain(request.spec.entity_ids)[0]
    return None


def _resolve_omniscient_view(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    *,
    include_episodes: bool,
) -> ResolvedObserverView:
    """Builds a ground-truth view of the active world at cutoff_step."""
    beliefs: list[ResolvedBelief] = []

    def _belief(
        target_type: TargetType,
        target_key: str,
        value: dict[str, Any] | str,
        *,
        formed_at_step: int,
    ) -> None:
        beliefs.append(
            ResolvedBelief(
                observer_chain=[],
                belief_order=0,
                scope="public",
                target_type=target_type,
                target_key=target_key,
                status="active",
                source="perception",
                representation="implicit",
                truth_status="aligned",
                as_of_step=cutoff_step,
                formed_at_step=formed_at_step,
                believed_value=value,
                ground_truth_value=value,
            )
        )

    for ent in store.graph.get_all_entities(timeline_id, cutoff_step):
        _belief(
            "entity",
            ent.entity_id,
            dict(ent.state),
            formed_at_step=ent.valid_from_step,
        )
    for edge in store.graph.get_all_edges(timeline_id, cutoff_step):
        _belief(
            "edge",
            edge_subject_key(edge.source_id, edge.target_id, edge.relation_type),
            dict(edge.state),
            formed_at_step=edge.valid_from_step,
        )
    for alias in store.graph.get_all_aliases(timeline_id, cutoff_step):
        value: dict[str, Any] = {
            "alias": alias.alias,
            "entity_id": alias.entity_id,
            "kind": alias.kind,
        }
        if alias.persona_name is not None:
            value["persona_name"] = alias.persona_name
        _belief(
            "alias",
            alias_subject_key(alias.entity_id, alias.alias),
            value,
            formed_at_step=alias.valid_from_step,
        )
    if include_episodes:
        for ep, _ in store.episodes.get_lineage_candidates(timeline_id, cutoff_step):
            _belief(
                "episode",
                ep.episode_id,
                ep.summary,
                formed_at_step=ep.step,
            )

    beliefs.sort(key=lambda b: (b.target_type, b.target_key))
    return ResolvedObserverView(
        label="omniscient",
        beliefs=beliefs,
        is_omniscient=True,
    )


def resolve_observer_view(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer: ObserverArg,
    *,
    epistemic_default: Literal["closed", "open"] = "open",
    include_ground_truth: bool = False,
    include_episodes: bool = True,
) -> ResolvedObserverView:
    """Resolves any supported observer specification into concrete beliefs."""
    request = _normalize_observer_request(observer)
    if request.kind == "omniscient":
        return _resolve_omniscient_view(
            store, timeline_id, cutoff_step, include_episodes=include_episodes
        )

    if request.kind == "chain":
        chain = request.chain
        beliefs = resolve_pov(
            store,
            timeline_id,
            cutoff_step,
            chain,
            epistemic_default=epistemic_default,
            include_ground_truth=include_ground_truth,
            include_episodes=include_episodes,
            scope_mode="chains",
        )
        return ResolvedObserverView(
            label=request.label,
            beliefs=beliefs,
            simple_entity_id=chain[0] if len(chain) == 1 else None,
        )

    assert request.spec is not None
    resolved = ResolvedPOV.from_spec(
        request.spec, default_visibility=epistemic_default
    )
    if resolved.scope_mode == "omniscient":
        return _resolve_omniscient_view(
            store, timeline_id, cutoff_step, include_episodes=include_episodes
        )

    merged: dict[tuple[TargetType, str], ResolvedBelief] = {}
    common: set[tuple[TargetType, str]] | None = None
    for chain in resolved.resolution_chains:
        chain_beliefs = resolve_pov(
            store,
            timeline_id,
            cutoff_step,
            chain,
            epistemic_default=resolved.epistemic_default,
            include_ground_truth=include_ground_truth,
            include_episodes=include_episodes,
            scope_mode=(
                resolved.scope_mode
                if resolved.scope_mode in ("public", "reader")
                else "chains"
            ),
        )
        chain_map = {
            (belief.target_type, belief.target_key): belief
            for belief in chain_beliefs
        }
        if common is None:
            merged = dict(chain_map)
            common = set(chain_map)
        elif resolved.pov_mode == "all":
            common &= set(chain_map)
            merged = {key: merged[key] for key in common if key in merged}
        else:
            merged.update(chain_map)

    ordered = sorted(
        merged.values(), key=lambda b: (b.target_type, b.target_key)
    )
    simple_id = None
    if resolved.scope_mode == "chains" and len(resolved.observer_chains) == 1:
        chain = resolved.observer_chains[0]
        if len(chain) == 1:
            simple_id = chain[0]
    return ResolvedObserverView(
        label=request.label,
        beliefs=ordered,
        simple_entity_id=simple_id,
    )


def _resolve_diff_view_pair(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_a: ObserverArg,
    observer_b: ObserverArg,
    *,
    perspective: Literal["subjective", "omniscient"],
    epistemic_default: Literal["closed", "open"],
    include_episodes: bool,
) -> tuple[ResolvedObserverView, ResolvedObserverView, Literal["subjective", "omniscient"]]:
    """Builds the two resolved views plus the effective diff perspective."""
    request_a = _normalize_observer_request(observer_a)
    request_b = _normalize_observer_request(observer_b)
    include_gt = perspective == "omniscient"

    simple_a = _simple_entity_request(request_a)
    simple_b = _simple_entity_request(request_b)
    if perspective == "subjective" and simple_a is not None and simple_b is not None:
        view_a = resolve_observer_view(
            store,
            timeline_id,
            cutoff_step,
            simple_a,
            epistemic_default=epistemic_default,
            include_ground_truth=False,
            include_episodes=include_episodes,
        )
        view_b = resolve_observer_view(
            store,
            timeline_id,
            cutoff_step,
            (simple_a, simple_b),
            epistemic_default=epistemic_default,
            include_ground_truth=False,
            include_episodes=include_episodes,
        )
        view_a = ResolvedObserverView(
            label=request_a.label,
            beliefs=view_a.beliefs,
            simple_entity_id=simple_a,
        )
        view_b = ResolvedObserverView(
            label=request_b.label,
            beliefs=view_b.beliefs,
        )
        return view_a, view_b, "subjective"

    view_a = resolve_observer_view(
        store,
        timeline_id,
        cutoff_step,
        observer_a,
        epistemic_default=epistemic_default,
        include_ground_truth=include_gt,
        include_episodes=include_episodes,
    )
    view_b = resolve_observer_view(
        store,
        timeline_id,
        cutoff_step,
        observer_b,
        epistemic_default=epistemic_default,
        include_ground_truth=include_gt,
        include_episodes=include_episodes,
    )
    effective: Literal["subjective", "omniscient"] = (
        "omniscient"
        if perspective == "omniscient"
        or view_a.is_omniscient
        or view_b.is_omniscient
        else "subjective"
    )
    return view_a, view_b, effective


def epistemic_diff(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_a: ObserverArg,
    observer_b: ObserverArg,
    *,
    perspective: Literal["subjective", "omniscient"] = "subjective",
    target_types: Sequence[TargetType] | None = None,
    epistemic_default: Literal["closed", "open"] = "open",
    include_episodes: bool = True,
) -> EpistemicDiffReport:
    """Compares epistemic states between two observer specifications at cutoff_step.

    Each observer may be an entity id, an arbitrary observer chain, a
    :class:`POVSpec` (``single``, ``nested``, ``public``, or ``reader``), or the
    literal ``"omniscient"``.
    """
    view_a, view_b, effective_perspective = _resolve_diff_view_pair(
        store,
        timeline_id,
        cutoff_step,
        observer_a,
        observer_b,
        perspective=perspective,
        epistemic_default=epistemic_default,
        include_episodes=include_episodes,
    )
    include_gt = effective_perspective == "omniscient"

    allowed_types: set[TargetType] | None = (
        set(target_types) if target_types is not None else None
    )
    map_a = _beliefs_by_target(view_a.beliefs, allowed_types)
    map_b = _beliefs_by_target(view_b.beliefs, allowed_types)

    gaps = _build_belief_gaps(
        map_a,
        map_b,
        perspective=effective_perspective,
        include_ground_truth=include_gt,
    )

    return EpistemicDiffReport(
        timeline_id=timeline_id,
        step=cutoff_step,
        observer_a=view_a.label,
        observer_b=view_b.label,
        perspective=effective_perspective,
        gaps=gaps,
    )


def _beliefs_by_target(
    beliefs: Sequence[ResolvedBelief],
    allowed_types: set[TargetType] | None,
) -> dict[tuple[TargetType, str], ResolvedBelief]:
    """Indexes beliefs by (target_type, target_key), optionally filtering target types."""
    indexed: dict[tuple[TargetType, str], ResolvedBelief] = {}
    for b in beliefs:
        if allowed_types is None or b.target_type in allowed_types:
            indexed[(b.target_type, b.target_key)] = b
    return indexed


def _build_belief_gaps(
    map_a: dict[tuple[TargetType, str], ResolvedBelief],
    map_b: dict[tuple[TargetType, str], ResolvedBelief],
    *,
    perspective: Literal["subjective", "omniscient"],
    include_ground_truth: bool,
) -> list[BeliefGap]:
    """Builds per-target gaps for beliefs that differ or are missing on one side."""
    gaps: list[BeliefGap] = []
    for ttype, tkey in sorted(set(map_a.keys()) | set(map_b.keys())):
        ba = map_a.get((ttype, tkey))
        bb = map_b.get((ttype, tkey))
        if ba is not None and bb is not None and ba.believed_value == bb.believed_value:
            continue
        gap_kind = _classify_gap_kind(ba, bb, perspective=perspective)
        gt_val: dict[str, Any] | str | None = None
        if include_ground_truth:
            if ba is not None and ba.ground_truth_value is not None:
                gt_val = ba.ground_truth_value
            elif bb is not None and bb.ground_truth_value is not None:
                gt_val = bb.ground_truth_value
        gaps.append(
            BeliefGap(
                target_type=ttype,
                target_key=tkey,
                gap_kind=gap_kind,
                observer_a_belief=ba,
                observer_b_belief=bb,
                ground_truth_value=gt_val,
            )
        )
    return gaps


def _is_subset_aligned_dict(
    believed: dict[str, Any] | str,
    ground_truth: dict[str, Any] | str | None,
) -> bool:
    """Returns True when ``believed`` is a non-empty dict matching ``ground_truth`` on all its keys."""
    if not isinstance(believed, dict) or not isinstance(ground_truth, dict) or not believed:
        return False
    return all(k in ground_truth and ground_truth[k] == v for k, v in believed.items())


def collect_omniscient_beliefs(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
) -> list[ResolvedBelief]:
    """Collects divergent 1st-order beliefs and active higher-order (2nd+) beliefs for omniscient context.

    Returns:
      - All active 1st-order ``entity``/``edge``/``episode`` beliefs with
        ``truth_status in ("false", "stale", "deceived")`` (excluding partial-dict
        entity/edge beliefs that match ground truth on every asserted key unless deceptive).
      - All active higher-order (``belief_order >= 2``) ``entity``/``edge``/``episode`` beliefs.
    """
    chains = store.epistemics.list_observer_chains(timeline_id, cutoff_step)
    if not chains:
        return []

    collected: list[ResolvedBelief] = []
    for chain in chains:
        resolved = resolve_pov(
            store,
            timeline_id,
            cutoff_step,
            chain,
            include_ground_truth=True,
            epistemic_default="closed",
        )
        for b in resolved:
            if b.target_type not in ("entity", "edge", "episode"):
                continue
            if b.belief_order >= 2:
                collected.append(b)
                continue
            if b.truth_status not in ("false", "stale", "deceived"):
                continue
            if (
                b.target_type in ("entity", "edge")
                and b.truth_status != "deceived"
                and _is_subset_aligned_dict(b.believed_value, b.ground_truth_value)
            ):
                continue
            collected.append(b)

    collected.sort(
        key=lambda b: (
            b.belief_order,
            tuple(b.observer_chain),
            b.formed_at_step,
            b.target_type,
            b.target_key,
        )
    )
    return collected
