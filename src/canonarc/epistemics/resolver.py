"""Core POV belief resolution with ground-truth comparison and watermarked graph joins (Layer 2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, TypedDict

from ..keys import alias_subject_key, edge_subject_key, parse_edge_subject_key
from ..models import (
    EpistemicRepresentation,
    EpistemicScope,
    EpistemicSource,
    EpistemicStatus,
    ResolvedBelief,
    TargetType,
    TruthStatus,
    extract_episode_override_summary,
)
from ..store import EpisodeQuery, StorageBackend
from ..store.records import WatermarkedRevisionRow
from ._cache import ChainResolution, POVCacheKey, get_pov_cache
from .pov import PUBLIC_OBSERVER_CHAIN, READER_DEFAULT_ID


class AliasBeliefValue(TypedDict, total=False):
    """Typed payload shape for resolved ``target_type == 'alias'`` beliefs."""

    alias: str
    entity_id: str
    kind: str
    persona_name: str | None


_GroundTruthValues = dict[tuple[TargetType, str], dict[str, Any] | str]


def _derive_truth_status(
    *,
    target_type: TargetType,
    believed_value: dict[str, Any] | str,
    ground_truth_value: dict[str, Any] | str | None,
    has_payload_override: bool,
    has_watermarked_rev: bool,
    source: EpistemicSource,
    is_deceptive: bool = False,
) -> TruthStatus:
    """Deterministically derives truth_status from believed_value vs. ground truth."""
    if ground_truth_value is None:
        if has_payload_override:
            if is_deceptive:
                return "deceived" if source == "testimony" else "false"
            if target_type == "episode":
                return "unknown"
            return "stale" if has_watermarked_rev else "false"
        if has_watermarked_rev:
            return "stale"
        return "unknown"

    if has_payload_override:
        if believed_value == ground_truth_value:
            return "aligned"
        if is_deceptive:
            return "deceived" if source == "testimony" else "false"
        if target_type == "episode":
            return "aligned"
        return "stale" if has_watermarked_rev else "false"

    if believed_value != ground_truth_value:
        return "stale"
    return "aligned"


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


def _lookup_watermarked_revision(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int | None,
    *,
    target_type: TargetType,
    target_key: str,
    as_of_step: int | None,
    believed_payload: dict[str, Any] | None,
    step: int,
) -> tuple[
    dict[str, Any] | None,
    int | None,
    str | None,
    str | None,
    str | None,
]:
    """Resolves the watermarked graph revision for one belief, if one exists."""
    if as_of_step is not None:
        watermark: int | None = as_of_step
        ttl_step: int | None = as_of_step
    elif believed_payload is None:
        watermark = step
        ttl_step = cutoff_step if cutoff_step is not None else step
    else:
        watermark = None
        ttl_step = None

    rev_state: dict[str, Any] | None = None
    rev_step: int | None = None
    relation_type: str | None = None
    source_id: str | None = None
    target_id: str | None = None

    if watermark is not None:
        if target_type == "entity":
            entity = store.graph.get_entity(
                timeline_id, target_key, cutoff_step=watermark
            )
            if (
                entity is not None
                and ttl_step is not None
                and entity.valid_until_step is not None
                and ttl_step >= entity.valid_until_step
            ):
                entity = None
            if entity is not None:
                rev_state = dict(entity.state)
                rev_step = entity.valid_from_step
                source_id = entity.entity_id
        elif target_type == "edge":
            parsed = parse_edge_subject_key(target_key)
            if parsed is not None:
                edge = store.graph.get_edge(
                    timeline_id,
                    parsed.source_id,
                    parsed.target_id,
                    relation_type=parsed.relation_type,
                    cutoff_step=watermark,
                )
                if (
                    edge is not None
                    and ttl_step is not None
                    and edge.valid_until_step is not None
                    and ttl_step >= edge.valid_until_step
                ):
                    edge = None
                if edge is not None:
                    rev_state = dict(edge.state)
                    rev_step = edge.valid_from_step
                    relation_type = edge.relation_type
                    source_id = edge.source_id
                    target_id = edge.target_id
        elif target_type == "alias":
            for alias in store.graph.get_all_aliases(timeline_id, watermark):
                if alias_subject_key(alias.entity_id, alias.alias) != target_key:
                    continue
                rev_state = {
                    "alias": alias.alias,
                    "entity_id": alias.entity_id,
                    "kind": alias.kind,
                }
                if alias.persona_name is not None:
                    rev_state["persona_name"] = alias.persona_name
                rev_step = alias.valid_from_step
                source_id = alias.entity_id
                break

    return rev_state, rev_step, relation_type, source_id, target_id


def _resolve_watermarked_graph_scoped(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int | None,
    observer_chain: Sequence[str],
    *,
    target_types: Sequence[TargetType] = ("entity", "edge", "alias"),
    scope_mode: Literal["chains", "public", "reader"] = "chains",
    clean_chain: Sequence[str] | None = None,
) -> list[WatermarkedRevisionRow]:
    """Resolves watermarked graph rows for ``public``/``reader`` scoped views."""
    effective_clean_chain = tuple(observer_chain if clean_chain is None else clean_chain)
    beliefs = store.epistemics.get_active_beliefs(
        timeline_id,
        cutoff_step,
        observer_chain,
        target_types=target_types,
        include_inactive=True,
    )
    beliefs = [
        belief
        for belief in beliefs
        if belief.status == "active"
        and _scope_allows(
            str(belief.scope),
            belief.observer_chain,
            scope_mode=scope_mode,
            clean_chain=effective_clean_chain,
        )
    ]
    rows: list[WatermarkedRevisionRow] = []
    for belief in beliefs:
        (
            rev_state,
            rev_step,
            relation_type,
            source_id,
            target_id,
        ) = _lookup_watermarked_revision(
            store,
            timeline_id,
            cutoff_step,
            target_type=belief.target_type,
            target_key=belief.target_key,
            as_of_step=belief.as_of_step,
            believed_payload=belief.believed_payload,
            step=belief.step,
        )
        rows.append(
            WatermarkedRevisionRow(
                id=belief.id,
                timeline_id=belief.timeline_id,
                formed_at_step=belief.step,
                scope=belief.scope,
                observer_chain=list(belief.observer_chain),
                belief_order=belief.belief_order,
                target_type=belief.target_type,
                target_key=belief.target_key,
                status=belief.status,
                source=belief.source,
                representation=belief.representation,
                as_of_step=belief.as_of_step,
                believed_payload=belief.believed_payload,
                is_deceptive=belief.is_deceptive,
                metadata=dict(belief.metadata),
                rev_step=rev_step,
                relation_type=relation_type,
                source_id=source_id,
                target_id=target_id,
                is_tombstone=False,
                rev_state=rev_state,
            )
        )
    return rows


def _materialize_ground_truth(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    *,
    include_episodes: bool,
    episode_ids: Sequence[str] | None = None,
) -> tuple[_GroundTruthValues, dict[tuple[TargetType, str], int], set[str]]:
    """Builds ground-truth values, valid-from steps, and disguise alias keys."""
    gt_entities, gt_aliases, gt_edges = store.graph.get_active_state(
        timeline_id, cutoff_step
    )
    if include_episodes and (episode_ids is None or len(episode_ids) > 0):
        ep_query = (
            EpisodeQuery(episode_ids=tuple(episode_ids))
            if episode_ids is not None
            else None
        )
        gt_episodes = [
            ep
            for ep, _ in store.episodes.get_lineage_candidates(
                timeline_id, cutoff_step, query=ep_query
            )
        ]
    else:
        gt_episodes = []

    gt_values: _GroundTruthValues = {}
    gt_valid_from: dict[tuple[TargetType, str], int] = {}
    disguise_alias_keys: set[str] = set()

    for ent in gt_entities:
        key: tuple[TargetType, str] = ("entity", ent.entity_id)
        gt_values[key] = dict(ent.state)
        gt_valid_from[key] = ent.valid_from_step

    for edge in gt_edges:
        ekey = edge_subject_key(edge.source_id, edge.target_id, edge.relation_type)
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


def collect_tracked_targets(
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
    resolved: list[ResolvedBelief] = []
    seen_targets: set[tuple[str, str]] = set()

    if scope_mode == "chains":
        wm_rows = store.epistemics.resolve_watermarked_graph(
            timeline_id, cutoff_step, query_chain
        )
    else:
        wm_rows = _resolve_watermarked_graph_scoped(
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
    ep_beliefs: Sequence[Any] | None = None,
) -> tuple[list[ResolvedBelief], set[tuple[str, str]]]:
    resolved: list[ResolvedBelief] = []
    seen_targets: set[tuple[str, str]] = set()

    if ep_beliefs is None:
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
    include_episodes: bool = True,
    gt_values: _GroundTruthValues,
    gt_valid_from: dict[tuple[TargetType, str], int],
    disguise_alias_keys: set[str],
    tracked_targets: set[tuple[TargetType, str]] | None = None,
    all_latest: Sequence[Any] | None = None,
    include_open_world: bool = True,
) -> ChainResolution:
    order = len(clean_chain)
    if all_latest is None:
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
    if include_episodes:
        active_ep_beliefs = [
            b for b in all_latest if b.status == "active" and b.target_type == "episode"
        ]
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
            ep_beliefs=active_ep_beliefs,
        )
        resolved.extend(ep_resolved)
        seen_targets.update(ep_seen_targets)

    if scope_mode in ("public", "reader"):
        tracked = (
            tracked_targets
            if tracked_targets is not None
            else collect_tracked_targets(store, timeline_id, cutoff_step)
        )
        resolved_keys = {(b.target_type, b.target_key) for b in resolved}
        inactive_keys.update(tracked - resolved_keys)
        if epistemic_default == "open":
            seen_targets.update(tracked)

    if epistemic_default == "open" and include_open_world:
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
    return ChainResolution(
        beliefs=tuple(resolved),
        inactive_keys=frozenset(inactive_keys),
    )


def resolve_pov_chains(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_chains: Sequence[Sequence[str]],
    *,
    epistemic_default: Literal["closed", "open"] = "open",
    include_ground_truth: bool = False,
    include_episodes: bool = True,
    scope_mode: Literal["chains", "public", "reader"] = "chains",
    include_open_world: bool = True,
) -> dict[tuple[str, ...], ChainResolution]:
    """Batched POV resolution returning both beliefs and inactive target keys per chain."""
    if not observer_chains:
        return {}
    cache = get_pov_cache(store)
    stamp = store.revision_stamp(timeline_id)
    results: dict[tuple[str, ...], ChainResolution] = {}
    misses: list[tuple[list[str], list[str], POVCacheKey]] = []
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
        cache_key: POVCacheKey = (
            timeline_id,
            chain_key,
            int(cutoff_step),
            epistemic_default,
            bool(include_ground_truth),
            bool(include_episodes),
            scope_mode,
            bool(include_open_world),
        )
        if cache is not None:
            hit = cache.get(cache_key, stamp)
            if hit is not None:
                results[chain_key] = hit
                continue
        misses.append((clean_chain, query_chain, cache_key))

    if misses:
        latest_by_key: dict[POVCacheKey, list[Any]] = {}
        referenced_ep_ids: set[str] = set()
        for clean_chain, query_chain, cache_key in misses:
            all_latest = _get_scoped_active_beliefs(
                store,
                timeline_id,
                cutoff_step,
                query_chain,
                scope_mode=scope_mode,
                clean_chain=clean_chain,
                include_inactive=True,
            )
            latest_by_key[cache_key] = all_latest
            if include_episodes:
                for b in all_latest:
                    if b.status == "active" and b.target_type == "episode":
                        referenced_ep_ids.add(b.target_key)

        gt_values, gt_valid_from, disguise_alias_keys = _materialize_ground_truth(
            store,
            timeline_id,
            cutoff_step,
            include_episodes=include_episodes,
            episode_ids=sorted(referenced_ep_ids),
        )
        tracked_targets = (
            collect_tracked_targets(store, timeline_id, cutoff_step)
            if scope_mode in ("public", "reader")
            else None
        )
        for clean_chain, query_chain, cache_key in misses:
            resolution = _resolve_single_pov_with_gt(
                store,
                timeline_id,
                cutoff_step,
                clean_chain,
                query_chain=query_chain,
                scope_mode=scope_mode,
                epistemic_default=epistemic_default,
                include_ground_truth=include_ground_truth,
                include_episodes=include_episodes,
                gt_values=gt_values,
                gt_valid_from=gt_valid_from,
                disguise_alias_keys=disguise_alias_keys,
                tracked_targets=tracked_targets,
                all_latest=latest_by_key[cache_key],
                include_open_world=include_open_world,
            )
            results[cache_key[1]] = resolution
            if cache is not None:
                cache.put(cache_key, stamp, resolution)

    return results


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
    """Resolves the unified epistemic world view for an arbitrary-depth observer_chain."""
    batch = resolve_pov_chains(
        store,
        timeline_id,
        cutoff_step,
        [observer_chain],
        epistemic_default=epistemic_default,
        include_ground_truth=include_ground_truth,
        include_episodes=include_episodes,
        scope_mode=scope_mode,
    )
    if not batch:
        return []
    return list(next(iter(batch.values())).beliefs)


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
    chains = resolve_pov_chains(
        store,
        timeline_id,
        cutoff_step,
        observer_chains,
        epistemic_default=epistemic_default,
        include_ground_truth=include_ground_truth,
        include_episodes=include_episodes,
        scope_mode=scope_mode,
    )
    return {chain_key: list(res.beliefs) for chain_key, res in chains.items()}


__all__ = [
    "AliasBeliefValue",
    "ChainResolution",
    "collect_tracked_targets",
    "resolve_pov",
    "resolve_pov_batch",
    "resolve_pov_chains",
]
