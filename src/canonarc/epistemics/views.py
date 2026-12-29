"""Observer view resolution and omniscient belief collection (Layer 2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..keys import alias_subject_key, edge_subject_key
from ..models import ResolvedBelief, TargetType
from ..store import StorageBackend
from .pov import POVSpec, ResolvedPOV
from .resolver import resolve_pov, resolve_pov_batch

ObserverArg = str | Sequence[str] | POVSpec


@dataclass(frozen=True)
class ResolvedObserverView:
    """One side of an epistemic comparison resolved into concrete beliefs."""

    label: str
    beliefs: list[ResolvedBelief]
    simple_entity_id: str | None = None
    is_omniscient: bool = False


@dataclass(frozen=True)
class ObserverRequest:
    kind: Literal["chain", "spec", "omniscient"]
    label: str
    chain: tuple[str, ...] = ()
    spec: POVSpec | None = None


def _clean_observer_chain(chain: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        part.strip() for part in chain if isinstance(part, str) and part.strip()
    )


def normalize_observer_request(observer: ObserverArg) -> ObserverRequest:
    if isinstance(observer, POVSpec):
        label = observer.to_label()
        if observer.scope_mode in ("public", "reader"):
            return ObserverRequest(kind="spec", label=label, spec=observer)
        chain = _clean_observer_chain(observer.chain)
        if chain:
            return ObserverRequest(
                kind="spec", label=label, chain=chain, spec=observer
            )
        entity_ids = _clean_observer_chain(observer.entity_ids)
        if entity_ids:
            return ObserverRequest(
                kind="spec", label=label, chain=entity_ids, spec=observer
            )
        return ObserverRequest(kind="omniscient", label="omniscient")

    if isinstance(observer, str):
        token = observer.strip()
        if not token:
            raise ValueError("Observer identity must be a non-empty string.")
        if token == "omniscient":
            return ObserverRequest(kind="omniscient", label="omniscient")
        if token == "public":
            return ObserverRequest(kind="spec", label="public", spec=POVSpec.public())
        if token == "reader":
            return ObserverRequest(kind="spec", label="reader", spec=POVSpec.reader())
        return ObserverRequest(kind="chain", label=token, chain=(token,))

    if isinstance(observer, Sequence):
        chain = _clean_observer_chain(observer)
        if not chain:
            raise ValueError("Observer chain must contain at least one entity id.")
        return ObserverRequest(kind="chain", label=">".join(chain), chain=chain)

    raise TypeError(f"Unsupported observer specification: {observer!r}")


def simple_entity_request(request: ObserverRequest) -> str | None:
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

    entities, aliases, edges = store.graph.get_active_state(timeline_id, cutoff_step)
    for ent in entities:
        _belief(
            "entity",
            ent.entity_id,
            dict(ent.state),
            formed_at_step=ent.valid_from_step,
        )
    for edge in edges:
        _belief(
            "edge",
            edge_subject_key(edge.source_id, edge.target_id, edge.relation_type),
            dict(edge.state),
            formed_at_step=edge.valid_from_step,
        )
    for alias in aliases:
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
            _belief("episode", ep.episode_id, ep.summary, formed_at_step=ep.step)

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
    request = normalize_observer_request(observer)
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

    effective_scope: Literal["chains", "public", "reader"] = (
        resolved.scope_mode
        if resolved.scope_mode in ("public", "reader")
        else "chains"
    )
    batch = resolve_pov_batch(
        store,
        timeline_id,
        cutoff_step,
        resolved.resolution_chains,
        epistemic_default=resolved.epistemic_default,
        include_ground_truth=include_ground_truth,
        include_episodes=include_episodes,
        scope_mode=effective_scope,
    )

    merged: dict[tuple[TargetType, str], ResolvedBelief] = {}
    common: set[tuple[TargetType, str]] | None = None
    for chain in resolved.resolution_chains:
        chain_beliefs = batch.get(tuple(chain), [])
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

    ordered = sorted(merged.values(), key=lambda b: (b.target_type, b.target_key))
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


def _is_subset_aligned_dict(
    believed: dict[str, Any] | str,
    ground_truth: dict[str, Any] | str | None,
) -> bool:
    if (
        not isinstance(believed, dict)
        or not isinstance(ground_truth, dict)
        or not believed
    ):
        return False
    return all(k in ground_truth and ground_truth[k] == v for k, v in believed.items())


def collect_omniscient_beliefs(
    store: StorageBackend,
    timeline_id: str,
    cutoff_step: int,
) -> list[ResolvedBelief]:
    """Collects divergent 1st-order beliefs and active higher-order (2nd+) beliefs for omniscient context."""
    chains = store.epistemics.list_observer_chains(timeline_id, cutoff_step)
    if not chains:
        return []

    batch = resolve_pov_batch(
        store,
        timeline_id,
        cutoff_step,
        chains,
        include_ground_truth=True,
        epistemic_default="closed",
    )

    collected: list[ResolvedBelief] = []
    for chain in chains:
        resolved = batch.get(tuple(chain), [])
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


__all__ = [
    "ObserverArg",
    "ObserverRequest",
    "ResolvedObserverView",
    "collect_omniscient_beliefs",
    "normalize_observer_request",
    "resolve_observer_view",
    "simple_entity_request",
]
