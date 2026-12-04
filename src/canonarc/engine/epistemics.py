from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal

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
    ResolvedMention,
    TargetAwarenessReport,
    TargetType,
    TruthStatus,
    extract_episode_override_summary,
)
from ..presets import DEFAULT_SCHEMA_POLICY, SchemaPolicy
from ..store.graph import _GraphStoreMixin
from ..store.protocols import MemoryStore, fetch_active_graph_state
from ..store.schema import _unpack_edge_payload


def resolve_speaker_voice_targets(
    *,
    real_speaker_id: str,
    is_masked_speaker: bool,
    edges: Sequence[DirectedEdgeRecord],
    in_scene_ids: set[str],
    resolved_mentions: Sequence[ResolvedMention],
    text: str,
    policy: SchemaPolicy = DEFAULT_SCHEMA_POLICY,
    voice_constraints: dict[str, str] | None = None,
) -> list[tuple[str | None, dict[str, str]]]:
    """Resolves ordered (addressee_id, constraints) dyadic voice targets for a speaker."""
    extra_constraints = {
        k: str(v) for k, v in (voice_constraints or {}).items() if str(v).strip()
    }
    outgoing = [
        e
        for e in edges
        if e.source_id == real_speaker_id
        and (not is_masked_speaker or e.relation_type == policy.facade_relation)
    ]
    if not outgoing:
        return [(None, dict(extra_constraints))]

    in_scene_edges = [
        e
        for e in outgoing
        if e.target_id in in_scene_ids and e.target_id != real_speaker_id
    ]
    active_pool = in_scene_edges if in_scene_edges else outgoing

    layer_ranks = {rel: idx + 1 for idx, rel in enumerate(policy.edge_layer_order)}

    def _layer_rank(rel_type: str) -> int:
        return layer_ranks.get(rel_type, 0)

    by_target: dict[str, list[DirectedEdgeRecord]] = {}
    for edge in active_pool:
        by_target.setdefault(edge.target_id, []).append(edge)

    text_lower = text.lower()
    mention_pos: dict[str, int] = {}
    for idx, m in enumerate(resolved_mentions):
        if m.entity_id in mention_pos:
            continue
        pos = text_lower.find(m.surface_text.lower()) if text_lower else -1
        mention_pos[m.entity_id] = pos if pos >= 0 else (1_000_000 + idx)

    constraint_keys = set(policy.hard_filter_keys) | set(policy.soft_boost_weights.keys())
    resolved_targets: list[tuple[tuple[int, int, str], str | None, dict[str, str]]] = []
    for target_id, target_edges in by_target.items():
        target_edges_sorted = sorted(
            target_edges,
            key=lambda e: (_layer_rank(e.relation_type), e.valid_from_step),
        )
        merged_constraints: dict[str, str] = {}
        max_step = 0
        for e in target_edges_sorted:
            for ck in constraint_keys:
                if e.state.get(ck):
                    merged_constraints[ck] = str(e.state[ck])
            max_step = max(max_step, e.valid_from_step)
        if extra_constraints:
            merged_constraints.update(extra_constraints)

        sort_key = (mention_pos.get(target_id, 2_000_000), -max_step, target_id)
        resolved_targets.append((sort_key, target_id, merged_constraints))

    resolved_targets.sort(key=lambda item: item[0])
    return [(addr, constraints) for _, addr, constraints in resolved_targets]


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
    """Deterministically derives truth_status from believed_value vs. ground truth.

    - ``is_deceptive=True`` overrides yield ``"deceived"`` (when ``source == "testimony"``)
      or ``"false"`` unless ``believed_value == ground_truth_value``.
    - ``is_deceptive=False`` on ``target_type == "episode"`` with a payload override
      represents a truthful partial/relayed summary (``"aligned"`` when ground truth exists,
      ``"unknown"`` otherwise).
    - ``is_deceptive=False`` on graph targets (``entity`` / ``edge`` / ``alias``) with a
      payload override compares ``believed_value`` against ``ground_truth_value``: matching
      values are ``"aligned"``, while diverging values are ``"stale"`` if anchored to a
      watermarked revision or ``"false"`` otherwise.
    """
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


def _extract_watermarked_value(
    target_type: str,
    rev_payload: dict[str, Any] | None,
    *,
    source_id: str | None = None,
) -> dict[str, Any] | None:
    """Extracts the comparable value dict from a watermarked graph_revisions payload."""
    if rev_payload is None:
        return None
    if target_type == "entity":
        return dict(rev_payload.get("state", {}))
    if target_type == "edge":
        state, _, _ = _unpack_edge_payload(rev_payload)
        return state
    if target_type == "alias":
        out: dict[str, Any] = {
            "alias": rev_payload.get("alias"),
            "entity_id": source_id,
            "kind": rev_payload.get("kind", "epithet"),
        }
        if rev_payload.get("persona_name") is not None:
            out["persona_name"] = rev_payload.get("persona_name")
        return out
    return dict(rev_payload)


def resolve_pov(
    store: MemoryStore,
    timeline_id: str,
    cutoff_step: int,
    observer_chain: Sequence[str],
    *,
    epistemic_default: Literal["closed", "open"] = "open",
    include_ground_truth: bool = False,
) -> list[ResolvedBelief]:
    """Resolves the unified epistemic world view for an arbitrary-depth observer_chain."""
    clean_chain = [c.strip() for c in observer_chain if isinstance(c, str) and c.strip()]
    if not clean_chain:
        return []
    order = len(clean_chain)

    gt_entities, gt_aliases, gt_edges = fetch_active_graph_state(
        store, timeline_id, cutoff_step
    )
    gt_episodes = [ep for ep, _ in store.get_lineage_episodes(timeline_id, cutoff_step)]

    gt_values: dict[tuple[TargetType, str], dict[str, Any] | str] = {}
    gt_valid_from: dict[tuple[TargetType, str], int] = {}
    disguise_alias_keys: set[str] = set()

    for ent in gt_entities:
        key: tuple[TargetType, str] = ("entity", ent.entity_id)
        gt_values[key] = dict(ent.state)
        gt_valid_from[key] = ent.valid_from_step

    for edge in gt_edges:
        ekey = _GraphStoreMixin.edge_subject_key(
            edge.source_id, edge.target_id, edge.relation_type
        )
        key = ("edge", ekey)
        gt_values[key] = dict(edge.state)
        gt_valid_from[key] = edge.valid_from_step

    for alias in gt_aliases:
        akey = _GraphStoreMixin.alias_subject_key(alias.entity_id, alias.alias)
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
    all_latest = store.get_active_beliefs(
        timeline_id, cutoff_step, clean_chain, include_inactive=True
    )
    inactive_keys: set[tuple[str, str]] = {
        (str(b["target_type"]), str(b["target_key"]))
        for b in all_latest
        if b["status"] != "active"
    }

    resolved: list[ResolvedBelief] = []
    seen_targets: set[tuple[str, str]] = set()

    # 1. Graph beliefs (entity, edge, alias) with SQL watermark resolution
    wm_rows = store.resolve_watermarked_graph(timeline_id, cutoff_step, clean_chain)
    for row in wm_rows:
        ttype: TargetType = row["target_type"]
        tkey = str(row["target_key"])
        seen_targets.add((ttype, tkey))

        gt_val = gt_values.get((ttype, tkey))
        believed_payload = row["believed_payload"]
        wm_val = _extract_watermarked_value(
            ttype, row["rev_payload"], source_id=row["source_id"]
        )
        has_override = believed_payload is not None
        has_wm = wm_val is not None

        if has_override:
            if isinstance(wm_val, dict) and isinstance(believed_payload, dict):
                believed_val: dict[str, Any] | str = {**wm_val, **believed_payload}
            else:
                believed_val = dict(believed_payload)
        elif wm_val is not None:
            believed_val = wm_val
        else:
            believed_val = {}

        source: EpistemicSource = row["source"]
        truth = _derive_truth_status(
            target_type=ttype,
            believed_value=believed_val,
            ground_truth_value=gt_val,
            has_payload_override=has_override,
            has_watermarked_rev=has_wm,
            source=source,
            is_deceptive=bool(row.get("is_deceptive", False)),
        )
        scope: EpistemicScope = row["scope"]
        status: EpistemicStatus = row["status"]
        representation: EpistemicRepresentation = row["representation"]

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
                as_of_step=row["as_of_step"],
                formed_at_step=int(row["formed_at_step"]),
                believed_value=believed_val,
                ground_truth_value=gt_val if include_ground_truth else None,
            )
        )

    # 2. Episode beliefs
    ep_beliefs = store.get_active_beliefs(
        timeline_id, cutoff_step, clean_chain, target_types=("episode",)
    )
    for b in ep_beliefs:
        tkey = str(b["target_key"])
        seen_targets.add(("episode", tkey))
        gt_val = gt_values.get(("episode", tkey))
        believed_payload = b["believed_payload"]
        override_summary = extract_episode_override_summary(
            believed_payload, b.get("metadata")
        )
        has_override = believed_payload is not None or override_summary is not None
        is_deceptive_override = bool(b.get("is_deceptive", False))

        if override_summary is not None:
            believed_val = override_summary
        elif believed_payload is not None:
            believed_val = dict(believed_payload)
        elif gt_val is not None:
            believed_val = gt_val
        else:
            believed_val = ""

        source = b["source"]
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
                scope=b["scope"],
                target_type="episode",
                target_key=tkey,
                status=b["status"],
                source=source,
                representation=b["representation"],
                truth_status=truth,
                as_of_step=b["as_of_step"],
                formed_at_step=int(b["step"]),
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
    store: MemoryStore,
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
    store: MemoryStore,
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
    raw = store.get_target_observers(timeline_id, cutoff_step, target_type, target_key)
    is_public = bool(raw.get("is_public", False))
    public_source: EpistemicSource = raw.get("public_source") or "perception"
    deceived: set[str] = set(raw.get("deceived_observers", ()))
    forgotten: set[str] = set(raw.get("forgotten_observers", ()))
    suppressed: set[str] = set(raw.get("suppressed_observers", ()))
    has_divergent = bool(raw.get("has_divergent_belief", False))

    raw_observer_sources = raw.get("observer_sources")
    if isinstance(raw_observer_sources, Mapping):
        resolved_sources: dict[str, EpistemicSource] = {
            str(eid): (src or "perception")
            for eid, src in raw_observer_sources.items()
            if str(eid) not in deceived
        }
    else:
        observers: set[str] = set(raw.get("observers", ()))
        resolved_sources = {eid: "perception" for eid in (observers - deceived)}

    need_graph = candidate_observers is None or (
        epistemic_default == "open" and target_type != "episode"
    )
    gt_entities: list[EntityRecord] = []
    gt_aliases: list[AliasRecord] = []
    gt_edges: list[DirectedEdgeRecord] = []
    if need_graph:
        gt_entities, gt_aliases, gt_edges = fetch_active_graph_state(
            store, timeline_id, cutoff_step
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
                _GraphStoreMixin.edge_subject_key(e.source_id, e.target_id, e.relation_type)
                == target_key
                for e in gt_edges
            )
        elif target_type == "alias":
            open_world_visible = any(
                _GraphStoreMixin.alias_subject_key(a.entity_id, a.alias) == target_key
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
    store: MemoryStore,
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
    chains = store.list_epistemic_observer_chains(timeline_id, cutoff_step)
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


def resolve_epistemic_disguises(
    *,
    raw_mentions: Sequence[ResolvedMention],
    aliases: Sequence[AliasRecord],
    alias_beliefs: Mapping[str, Sequence[ResolvedBelief]] | None = None,
    has_pov: bool = False,
    pov_mode: Literal["any", "all"] = "any",
    pov_chain_count: int = 0,
) -> tuple[list[ResolvedMention], dict[str, AliasRecord], dict[str, AliasRecord]]:
    """Resolves POV-aware disguise masking & piercing via target_type='alias' beliefs."""
    resolved: list[ResolvedMention] = []
    seen_entities: set[str] = set()
    disguise_masks: dict[str, AliasRecord] = {}
    pierced_disguises: dict[str, AliasRecord] = {}

    alias_by_key: dict[tuple[str, str], AliasRecord] = {
        (a.entity_id, a.alias.lower()): a for a in aliases if a.alias
    }
    alias_by_surface: dict[str, AliasRecord] = {
        a.alias.lower(): a for a in aliases if a.alias
    }

    ordered_mentions = sorted(
        raw_mentions,
        key=lambda m: (0 if (m.matched_via == "alias" or m.matched_source == "alias") else 1),
    )

    for m in ordered_mentions:
        is_alias_match = m.matched_via == "alias" or m.matched_source == "alias"
        lookup_key = (m.matched_phrase or m.surface_text).strip().lower()
        alias_rec = (
            alias_by_key.get((m.entity_id, lookup_key)) or alias_by_surface.get(lookup_key)
            if is_alias_match
            else None
        )
        if alias_rec is not None and alias_rec.kind == "disguise":
            ent_id = alias_rec.entity_id
            if has_pov:
                subject_key = _GraphStoreMixin.alias_subject_key(ent_id, alias_rec.alias)
                beliefs = (alias_beliefs or {}).get(subject_key, ())

                def _is_pierced(b: ResolvedBelief) -> bool:
                    if b.status != "active":
                        return False
                    if isinstance(b.believed_value, dict) and b.believed_value.get("masked"):
                        return False
                    return b.truth_status not in ("deceived", "false")

                pierced_count = sum(1 for b in beliefs if _is_pierced(b))
                pierced = (
                    (pov_chain_count > 0 and pierced_count >= pov_chain_count)
                    if pov_mode == "all"
                    else (pierced_count > 0)
                )
                if not pierced:
                    masked_id = f"masked:{ent_id}"
                    if masked_id not in seen_entities:
                        seen_entities.add(masked_id)
                        # Allow believed_value persona_name override if present
                        effective_alias = alias_rec
                        for b in beliefs:
                            if isinstance(b.believed_value, dict) and b.believed_value.get("persona_name"):
                                effective_alias = alias_rec.model_copy(
                                    update={"persona_name": str(b.believed_value["persona_name"])}
                                )
                                break
                        disguise_masks[ent_id] = effective_alias
                        resolved.append(
                            ResolvedMention(
                                surface_text=m.surface_text,
                                entity_id=masked_id,
                                matched_via="alias",
                                confidence=m.confidence,
                                matched_source="alias",
                                matched_phrase=alias_rec.alias.lower(),
                                alias_kind="disguise",
                                lang=alias_rec.lang,
                            )
                        )
                    continue
            pierced_disguises[ent_id] = alias_rec

        if m.entity_id in disguise_masks:
            continue

        if m.entity_id not in seen_entities:
            seen_entities.add(m.entity_id)
            resolved.append(m)

    return resolved, disguise_masks, pierced_disguises


def project_scene_for_pov(
    *,
    scene_entities: Sequence[EntityRecord],
    scene_edges: Sequence[DirectedEdgeRecord],
    observer_chains: Sequence[Sequence[str]],
    resolved_beliefs_by_chain: Sequence[Sequence[ResolvedBelief]],
    pov_mode: Literal["any", "all"] = "any",
    epistemic_default: Literal["closed", "open"] = "open",
    pov_known_episode_ids: set[str],
    disguise_masks: dict[str, AliasRecord],
    pierced_disguises: dict[str, AliasRecord],
    policy: SchemaPolicy = DEFAULT_SCHEMA_POLICY,
    inactive_keys_by_chain: Sequence[set[tuple[str, str]]] | None = None,
) -> tuple[list[EntityRecord], list[DirectedEdgeRecord]]:
    """Projects scene entities and edges through unified ResolvedBelief state."""
    has_pov = len(observer_chains) > 0
    is_multipov_all = len(observer_chains) > 1 and pov_mode == "all"

    def _is_suppressed_for_pov(target_type: str, target_key: str) -> bool:
        if not has_pov or not inactive_keys_by_chain:
            return False
        key = (target_type, target_key)
        if pov_mode == "all":
            return any(key in chain_inactive for chain_inactive in inactive_keys_by_chain)
        return all(key in chain_inactive for chain_inactive in inactive_keys_by_chain)

    # Self-visibility for private_state: only when a 1st-order observer_chain matches entity_id
    first_order_self_ids: set[str] = set()
    if has_pov and not is_multipov_all:
        for chain in observer_chains:
            if len(chain) == 1:
                first_order_self_ids.add(chain[0])

    # Index resolved beliefs per (target_type, target_key) across chains
    entity_beliefs: dict[str, list[ResolvedBelief]] = {}
    edge_beliefs: dict[str, list[ResolvedBelief]] = {}
    for chain_beliefs in resolved_beliefs_by_chain:
        for b in chain_beliefs:
            if b.target_type == "entity":
                entity_beliefs.setdefault(b.target_key, []).append(b)
            elif b.target_type == "edge":
                edge_beliefs.setdefault(b.target_key, []).append(b)

    def _merge_state_beliefs(beliefs: Sequence[ResolvedBelief]) -> dict[str, Any] | None:
        dict_vals = [b.believed_value for b in beliefs if isinstance(b.believed_value, dict)]
        if not dict_vals:
            return None
        if len(observer_chains) > 1 and pov_mode == "all":
            if len(dict_vals) < len(observer_chains):
                return None
            shared: dict[str, Any] = {}
            first = dict_vals[0]
            for k, v in first.items():
                if all(k in d and d[k] == v for d in dict_vals[1:]):
                    shared[k] = v
            return shared
        merged: dict[str, Any] = {}
        for d in dict_vals:
            merged.update(d)
        return merged

    facade_pairs: set[tuple[str, str]] = {
        (edge.source_id, edge.target_id)
        for edge in scene_edges
        if edge.relation_type == policy.facade_relation
    }

    projected_entities: list[EntityRecord] = []
    for ent in scene_entities:
        if _is_suppressed_for_pov("entity", ent.entity_id):
            continue
        ent_belief_list = entity_beliefs.get(ent.entity_id, [])
        if has_pov and epistemic_default == "closed":
            if pov_mode == "all":
                if len(ent_belief_list) < len(observer_chains):
                    continue
            elif not ent_belief_list:
                continue

        ent_copy = ent.model_copy(deep=True)
        if ent_copy.entity_id in pierced_disguises:
            alias_rec = pierced_disguises[ent_copy.entity_id]
            ent_copy.disguised_as = alias_rec.persona_name or alias_rec.alias

        if has_pov:
            if ent_copy.entity_id not in first_order_self_ids:
                ent_copy.private_state = {}
                if (
                    ent_copy.caused_by_episode_id
                    and ent_copy.caused_by_episode_id not in pov_known_episode_ids
                ):
                    ent_copy.caused_by_episode_id = None
                    ent_copy.reason = None
            merged_state = _merge_state_beliefs(ent_belief_list)
            if merged_state is not None:
                ent_copy.state = merged_state

        projected_entities.append(ent_copy)

    for real_id, alias_rec in disguise_masks.items():
        persona_label = alias_rec.persona_name or alias_rec.alias
        projected_entities.append(
            EntityRecord(
                entity_id=f"masked:{real_id}",
                kind=policy.masked_entity_kind,
                canonical_name=persona_label,
                state={policy.entity_disguise_key: persona_label},
            )
        )

    projected_edges: list[DirectedEdgeRecord] = []
    for edge in scene_edges:
        ekey = _GraphStoreMixin.edge_subject_key(
            edge.source_id, edge.target_id, edge.relation_type
        )
        if _is_suppressed_for_pov("edge", ekey):
            continue
        edge_belief_list = edge_beliefs.get(ekey, [])
        if has_pov and epistemic_default == "closed":
            if pov_mode == "all":
                if len(edge_belief_list) < len(observer_chains):
                    continue
            elif not edge_belief_list:
                continue

        is_self_edge = edge.source_id in first_order_self_ids
        if (
            has_pov
            and edge.relation_type in policy.edge_layer_order
            and edge.relation_type != policy.facade_relation
            and not is_self_edge
            and (edge.source_id, edge.target_id) in facade_pairs
        ):
            continue

        edge_copy = edge.model_copy(deep=True)
        if has_pov:
            if (
                not is_self_edge
                and edge_copy.caused_by_episode_id
                and edge_copy.caused_by_episode_id not in pov_known_episode_ids
            ):
                edge_copy.caused_by_episode_id = None
                edge_copy.reason = None
            merged_edge_state = _merge_state_beliefs(edge_belief_list)
            if merged_edge_state is not None:
                edge_copy.state = merged_edge_state

        projected_edges.append(edge_copy)

    return projected_entities, projected_edges
