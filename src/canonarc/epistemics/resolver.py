from __future__ import annotations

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
from ..store import StorageBackend, WatermarkedGraphRepo
from ._awareness import query_awareness  # noqa: F401  (re-exported for the public resolver API)
from ._resolver_support import (
    _classify_gap_kind,
    _derive_truth_status,
    _resolve_watermarked_graph_fallback,
)


def resolve_pov(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_chain: Sequence[str],
    *,
    epistemic_default: Literal["closed", "open"] = "open",
    include_ground_truth: bool = False,
    include_episodes: bool = True,
) -> list[ResolvedBelief]:
    """Resolves the unified epistemic world view for an arbitrary-depth observer_chain."""
    clean_chain = [c.strip() for c in observer_chain if isinstance(c, str) and c.strip()]
    if not clean_chain:
        return []
    order = len(clean_chain)

    gt_values, gt_valid_from, disguise_alias_keys = _materialize_ground_truth(
        store, timeline_id, cutoff_step, include_episodes=include_episodes
    )

    # Track explicitly suppressed/forgotten targets so epistemic_default='open' respects them
    all_latest = store.epistemics.get_active_beliefs(
        timeline_id, cutoff_step, clean_chain, include_inactive=True
    )
    inactive_keys: set[tuple[str, str]] = {
        (b.target_type, b.target_key)
        for b in all_latest
        if b.status != "active"
    }

    # 1. Graph beliefs (entity, edge, alias) with optional backend watermark join,
    #    falling back to per-watermark graph lookups on backends without it.
    resolved, seen_targets = _resolve_graph_beliefs(
        store,
        timeline_id,
        cutoff_step,
        clean_chain,
        order=order,
        gt_values=gt_values,
        include_ground_truth=include_ground_truth,
    )

    # 2. Episode beliefs
    ep_resolved, ep_seen_targets = _resolve_episode_beliefs(
        store,
        timeline_id,
        cutoff_step,
        clean_chain,
        order=order,
        gt_values=gt_values,
        include_ground_truth=include_ground_truth,
    )
    resolved.extend(ep_resolved)
    seen_targets.update(ep_seen_targets)

    # 3. Open-world fallback for untracked entities, edges, and non-disguise aliases
    if epistemic_default == "open":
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


def _resolve_graph_beliefs(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    clean_chain: Sequence[str],
    *,
    order: int,
    gt_values: _GroundTruthValues,
    include_ground_truth: bool,
) -> tuple[list[ResolvedBelief], set[tuple[str, str]]]:
    """Resolves entity/edge/alias beliefs, joining watermarked revisions when available."""
    resolved: list[ResolvedBelief] = []
    seen_targets: set[tuple[str, str]] = set()

    if isinstance(store.epistemics, WatermarkedGraphRepo):
        wm_rows = store.epistemics.resolve_watermarked_graph(
            timeline_id, cutoff_step, clean_chain
        )
    else:
        wm_rows = _resolve_watermarked_graph_fallback(
            store, timeline_id, cutoff_step, clean_chain
        )
    for row in wm_rows:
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
    order: int,
    gt_values: _GroundTruthValues,
    include_ground_truth: bool,
) -> tuple[list[ResolvedBelief], set[tuple[str, str]]]:
    """Resolves episode beliefs, honoring override summaries and deceptive testimony."""
    resolved: list[ResolvedBelief] = []
    seen_targets: set[tuple[str, str]] = set()

    ep_beliefs = store.epistemics.get_active_beliefs(
        timeline_id, cutoff_step, clean_chain, target_types=("episode",)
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


def epistemic_diff(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    observer_a: str,
    observer_b: str,
    *,
    perspective: Literal["subjective", "omniscient"] = "subjective",
    target_types: Sequence[TargetType] | None = None,
    epistemic_default: Literal["closed", "open"] = "open",
) -> EpistemicDiffReport:
    """Compares epistemic states between observer_a and observer_b at cutoff_step.

    - ``perspective="subjective"`` (anti-metagaming): compares ``resolve_pov([observer_a])``
      against ``resolve_pov([observer_a, observer_b])`` without leaking omniscient ground truth.
    - ``perspective="omniscient"``: compares ``resolve_pov([observer_a])`` against
      ``resolve_pov([observer_b])`` with ground truth attached.
    """
    include_gt = perspective == "omniscient"
    beliefs_a_list = resolve_pov(
        store,
        timeline_id,
        cutoff_step,
        [observer_a],
        epistemic_default=epistemic_default,
        include_ground_truth=include_gt,
    )
    chain_b = [observer_a, observer_b] if perspective == "subjective" else [observer_b]
    beliefs_b_list = resolve_pov(
        store,
        timeline_id,
        cutoff_step,
        chain_b,
        epistemic_default=epistemic_default,
        include_ground_truth=include_gt,
    )

    allowed_types: set[TargetType] | None = set(target_types) if target_types is not None else None

    map_a = _beliefs_by_target(beliefs_a_list, allowed_types)
    map_b = _beliefs_by_target(beliefs_b_list, allowed_types)

    gaps = _build_belief_gaps(
        map_a,
        map_b,
        perspective=perspective,
        include_ground_truth=include_gt,
    )

    return EpistemicDiffReport(
        timeline_id=timeline_id,
        step=cutoff_step,
        observer_a=observer_a,
        observer_b=observer_b,
        perspective=perspective,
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
