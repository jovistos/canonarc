from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any, Literal

from ..keys import alias_subject_key, edge_subject_key, parse_edge_subject_key
from ..models import (
    AliasRecord,
    BeliefGap,
    DirectedEdgeRecord,
    EntityRecord,
    EpistemicDiffReport,
    EpistemicRepresentation,
    EpistemicScope,
    EpistemicSource,
    EpistemicStatus,
    ResolvedBelief,
    TargetAwarenessReport,
    TargetType,
    TruthStatus,
    extract_episode_override_summary,
)
from ..store import StorageBackend, WatermarkedGraphRepo
from ..store.records import WatermarkedRevisionRow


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

    gt_entities, gt_aliases, gt_edges = store.graph.get_active_state(
        timeline_id, cutoff_step
    )
    gt_episodes = (
        [ep for ep, _ in store.episodes.get_lineage_candidates(timeline_id, cutoff_step)]
        if include_episodes
        else []
    )

    gt_values: dict[tuple[TargetType, str], dict[str, Any] | str] = {}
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

    # Track explicitly suppressed/forgotten targets so epistemic_default='open' respects them
    all_latest = store.epistemics.get_active_beliefs(
        timeline_id, cutoff_step, clean_chain, include_inactive=True
    )
    inactive_keys: set[tuple[str, str]] = {
        (b.target_type, b.target_key)
        for b in all_latest
        if b.status != "active"
    }

    resolved: list[ResolvedBelief] = []
    seen_targets: set[tuple[str, str]] = set()

    # 1. Graph beliefs (entity, edge, alias) with optional backend watermark join,
    #    falling back to per-watermark graph lookups on backends without it.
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

    # 2. Episode beliefs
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

    # 3. Open-world fallback for untracked entities, edges, and non-disguise aliases
    if epistemic_default == "open":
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

    resolved.sort(key=lambda b: (b.target_type, b.target_key))
    return resolved


def _classify_gap_kind(
    ba: ResolvedBelief | None,
    bb: ResolvedBelief | None,
    *,
    perspective: Literal["subjective", "omniscient"],
) -> Literal["missing", "stale", "deceived", "false", "divergent"]:
    if ba is None or bb is None:
        return "missing"

    if perspective == "omniscient":
        statuses = (ba.truth_status, bb.truth_status)
        if "deceived" in statuses:
            return "deceived"
        if "false" in statuses:
            return "false"
        if "stale" in statuses:
            return "stale"
        return "divergent"

    # Subjective (anti-metagaming): classify strictly from A's 1st-order belief (ba)
    # vs. A's 2nd-order belief about B (bb), never consulting omniscient ground truth.
    if bb.as_of_step is None:
        if bb.source == "testimony":
            return "deceived"
        if bb.source == "inference":
            return "false"
    if (
        bb.as_of_step is not None
        and ba.as_of_step is not None
        and bb.as_of_step < ba.as_of_step
    ):
        return "stale"
    if bb.formed_at_step < ba.formed_at_step and bb.source in ("perception", "memory"):
        return "stale"
    if bb.source == "testimony":
        return "deceived"
    if bb.source == "inference":
        return "false"
    return "divergent"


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

    map_a: dict[tuple[TargetType, str], ResolvedBelief] = {}
    for b in beliefs_a_list:
        if allowed_types is None or b.target_type in allowed_types:
            map_a[(b.target_type, b.target_key)] = b

    map_b: dict[tuple[TargetType, str], ResolvedBelief] = {}
    for b in beliefs_b_list:
        if allowed_types is None or b.target_type in allowed_types:
            map_b[(b.target_type, b.target_key)] = b

    all_keys = sorted(set(map_a.keys()) | set(map_b.keys()))
    gaps: list[BeliefGap] = []
    for ttype, tkey in all_keys:
        ba = map_a.get((ttype, tkey))
        bb = map_b.get((ttype, tkey))
        if ba is not None and bb is not None and ba.believed_value == bb.believed_value:
            continue
        gap_kind = _classify_gap_kind(ba, bb, perspective=perspective)
        gt_val: dict[str, Any] | str | None = None
        if include_gt:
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

    return EpistemicDiffReport(
        timeline_id=timeline_id,
        step=cutoff_step,
        observer_a=observer_a,
        observer_b=observer_b,
        perspective=perspective,
        gaps=gaps,
    )


def query_awareness(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
    target_type: TargetType,
    target_key: str,
    *,
    candidate_observers: Sequence[str] | None = None,
    agent_kinds: Collection[str] = ("character", "agent"),
    epistemic_default: Literal["closed", "open"] = "open",
    sources: Collection[EpistemicSource] | None = None,
) -> TargetAwarenessReport:
    """Inverse epistemic query: resolves who is directly/indirectly aware, deceived, forgotten, suppressed, or ignorant of a target.

    Consistent with ``resolve_pov``:
    - ``target_type="episode"`` is always closed-world (unless explicitly marked ``scope="public"``).
    - ``target_type`` in ``("entity", "edge", "alias")`` honors ``epistemic_default="open"`` for
      active ground-truth targets (excluding ``kind="disguise"`` aliases).
    - When ``sources`` is provided, ``direct_aware``, ``indirect_aware``, and ``aware_by_source``
      are filtered to those epistemic sources without misclassifying filtered-out aware observers
      as ``ignorant``.
    """
    raw = store.epistemics.get_target_observers(timeline_id, cutoff_step, target_type, target_key)
    is_public = raw.is_public
    public_source: EpistemicSource = raw.public_source or "perception"
    deceived: set[str] = set(raw.deceived_observers)
    forgotten: set[str] = set(raw.forgotten_observers)
    suppressed: set[str] = set(raw.suppressed_observers)
    has_divergent = raw.has_divergent_belief

    resolved_sources: dict[str, EpistemicSource] = {
        eid: src
        for eid, src in raw.observer_sources.items()
        if eid not in deceived
    }

    need_graph = candidate_observers is None or (
        epistemic_default == "open" and target_type != "episode"
    )
    gt_entities: list[EntityRecord] = []
    gt_aliases: list[AliasRecord] = []
    gt_edges: list[DirectedEdgeRecord] = []
    if need_graph:
        gt_entities, gt_aliases, gt_edges = store.graph.get_active_state(
            timeline_id, cutoff_step
        )

    if candidate_observers is not None:
        candidates = {
            c.strip() for c in candidate_observers if isinstance(c, str) and c.strip()
        }
    else:
        kind_set = set(agent_kinds)
        candidates = {e.entity_id for e in gt_entities if e.kind in kind_set}

    open_world_visible = False
    if epistemic_default == "open" and target_type != "episode":
        if target_type == "entity":
            open_world_visible = any(e.entity_id == target_key for e in gt_entities)
        elif target_type == "edge":
            open_world_visible = any(
                edge_subject_key(e.source_id, e.target_id, e.relation_type)
                == target_key
                for e in gt_edges
            )
        elif target_type == "alias":
            open_world_visible = any(
                alias_subject_key(a.entity_id, a.alias) == target_key
                and a.kind != "disguise"
                for a in gt_aliases
            )

    excluded = deceived | forgotten | suppressed
    if is_public:
        for eid in candidates - excluded:
            if eid not in resolved_sources:
                resolved_sources[eid] = public_source
    elif open_world_visible:
        for eid in candidates - excluded:
            if eid not in resolved_sources:
                resolved_sources[eid] = "perception"

    ignorant_set = candidates - set(resolved_sources) - excluded

    source_filter = set(sources) if sources is not None else None
    aware_by_source: dict[EpistemicSource, list[str]] = {}
    direct_aware: list[str] = []
    indirect_aware: list[str] = []

    for eid in sorted(resolved_sources):
        src = resolved_sources[eid]
        if source_filter is not None and src not in source_filter:
            continue
        aware_by_source.setdefault(src, []).append(eid)
        if src == "perception":
            direct_aware.append(eid)
        else:
            indirect_aware.append(eid)

    return TargetAwarenessReport(
        timeline_id=timeline_id,
        step=cutoff_step,
        target_type=target_type,
        target_key=target_key,
        is_public=is_public,
        direct_aware=direct_aware,
        indirect_aware=indirect_aware,
        aware_by_source=aware_by_source,
        deceived=sorted(deceived),
        forgotten=sorted(forgotten),
        suppressed=sorted(suppressed),
        ignorant=sorted(ignorant_set),
        has_divergent_belief=has_divergent,
    )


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

def _resolve_watermarked_graph_fallback(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int | None,
    observer_chain: Sequence[str],
    *,
    target_types: Sequence[TargetType] = ("entity", "edge", "alias"),
) -> list[WatermarkedRevisionRow]:
    """Pure-API fallback for backends without :class:`WatermarkedGraphRepo`.

    Uses only ``get_active_beliefs`` plus per-watermark ``GraphRepo`` lookups, so a
    non-SQL backend never has to implement a cross-table join optimization.
    """
    beliefs = store.epistemics.get_active_beliefs(
        timeline_id,
        cutoff_step,
        observer_chain,
        target_types=target_types,
    )
    rows: list[WatermarkedRevisionRow] = []
    for belief in beliefs:
        if belief.as_of_step is not None:
            watermark: int | None = belief.as_of_step
        elif belief.believed_payload is None:
            watermark = belief.step
        else:
            watermark = None

        rev_state: dict[str, Any] | None = None
        rev_step: int | None = None
        relation_type: str | None = None
        source_id: str | None = None
        target_id: str | None = None
        is_tombstone = False

        if watermark is not None:
            if belief.target_type == "entity":
                entity = store.graph.get_entity(
                    timeline_id, belief.target_key, cutoff_step=watermark
                )
                if entity is not None:
                    rev_state = dict(entity.state)
                    rev_step = entity.valid_from_step
                    source_id = entity.entity_id
            elif belief.target_type == "edge":
                parsed = parse_edge_subject_key(belief.target_key)
                if parsed is not None:
                    edge = store.graph.get_edge(
                        timeline_id,
                        parsed.source_id,
                        parsed.target_id,
                        relation_type=parsed.relation_type,
                        cutoff_step=watermark,
                    )
                    if edge is not None:
                        rev_state = dict(edge.state)
                        rev_step = edge.valid_from_step
                        relation_type = edge.relation_type
                        source_id = edge.source_id
                        target_id = edge.target_id
            elif belief.target_type == "alias":
                for alias in store.graph.get_all_aliases(timeline_id, watermark):
                    if alias_subject_key(alias.entity_id, alias.alias) != belief.target_key:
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
                is_tombstone=is_tombstone,
                rev_state=rev_state,
            )
        )
    return rows
