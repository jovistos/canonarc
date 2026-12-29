"""Deterministic StepDelta state, vocabulary, and epistemic normalization (Layer 3)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Literal

from ..engine.snapshot import TimelineSnapshot
from ..keys import (
    alias_subject_key,
    edge_subject_key,
    is_masked_entity_id,
    parse_alias_subject_key,
    parse_edge_subject_key,
)
from ..models import (
    AliasInput,
    EdgeDelta,
    EntityDelta,
    EpisodeInput,
    EpistemicUpdate,
    FuzzyEntityMatch,
    StepDelta,
)
from ..policy import WorldPolicy
from ._normalization_entities import (
    make_entity_id_normalizer,
    prepare_entity_source,
    resolve_guard_config,
)
from ._vocabulary import (
    VocabularyConfig,
    VocabularySnapshot,
    canonicalize_vocabulary_token,
    extract_vocabulary_from_snapshot,
)


def _normalize_episodes(
    episodes: Sequence[EpisodeInput],
    norm_id: Callable[[str], str],
    *,
    timeline_id: str,
    step: int | None,
) -> tuple[list[EpisodeInput], dict[str, str]]:
    ep_id_map: dict[str, str] = {}
    norm_episodes: list[EpisodeInput] = []
    for idx, ep in enumerate(episodes):
        old_id = ep.episode_id
        if old_id:
            new_id = old_id
            ep_id_map[old_id] = new_id
        else:
            digest = hashlib.sha256(
                f"{timeline_id}:{step if step is not None else 0}:{idx}:{ep.predicate}:{ep.summary}".encode()
            ).hexdigest()[:8]
            new_id = f"ep_{step if step is not None else 0}_{digest}"
        ep_updates: dict[str, object] = {
            "episode_id": new_id,
            "participants": {norm_id(k): v for k, v in ep.participants.items()},
            "witnesses": [norm_id(w) for w in ep.witnesses],
            "location_id": norm_id(ep.location_id) if ep.location_id else None,
        }
        norm_episodes.append(ep.model_copy(update=ep_updates))
    return norm_episodes, ep_id_map


def _normalize_entity_state(
    state_dict: dict[str, object],
    norm_id: Callable[[str], str],
    location_ids: set[str],
) -> dict[str, object]:
    if not state_dict:
        return state_dict

    out = dict(state_dict)
    if "location_id" in out and isinstance(out["location_id"], str):
        out["location_id"] = norm_id(out["location_id"])
    else:
        for alt_loc_key in ("location", "current_location"):
            if alt_loc_key in out and isinstance(out[alt_loc_key], str):
                resolved_loc = norm_id(str(out[alt_loc_key]))
                if resolved_loc.startswith("loc_") or resolved_loc in location_ids:
                    out.pop(alt_loc_key, None)
                    out["location_id"] = resolved_loc
                    break
    if "mood" not in out:
        for alt_mood_key in ("emotional_state", "emotion"):
            val = out.get(alt_mood_key)
            if isinstance(val, str) and val.strip():
                out["mood"] = val.strip()
                break
    return out


def _normalize_and_merge_entity_deltas(
    entity_deltas: Sequence[EntityDelta],
    norm_id: Callable[[str], str],
    exact_lookup: dict[str, str],
    location_ids: set[str],
    ep_id_map: dict[str, str],
) -> list[EntityDelta]:
    merged_by_id: dict[str, EntityDelta] = {}
    for ed in entity_deltas:
        resolved_ed_id = exact_lookup.get(ed.entity_id.strip().lower(), ed.entity_id)
        norm_ed = ed.model_copy(
            update={
                "entity_id": resolved_ed_id,
                "state": _normalize_entity_state(ed.state, norm_id, location_ids),
                "caused_by_episode_id": ep_id_map.get(
                    ed.caused_by_episode_id, ed.caused_by_episode_id
                )
                if ed.caused_by_episode_id
                else None,
            }
        )
        existing = merged_by_id.get(norm_ed.entity_id)
        if existing is None or norm_ed.remove or existing.remove:
            merged_by_id[norm_ed.entity_id] = norm_ed
        else:
            merged_by_id[norm_ed.entity_id] = existing.model_copy(
                update={
                    "kind": norm_ed.kind or existing.kind,
                    "canonical_name": norm_ed.canonical_name or existing.canonical_name,
                    "base_attributes": {
                        **existing.base_attributes,
                        **norm_ed.base_attributes,
                    },
                    "state": {**existing.state, **norm_ed.state},
                    "private_state": {**existing.private_state, **norm_ed.private_state},
                    "add_aliases": [*existing.add_aliases, *norm_ed.add_aliases],
                    "remove_aliases": [*existing.remove_aliases, *norm_ed.remove_aliases],
                    "caused_by_episode_id": norm_ed.caused_by_episode_id
                    or existing.caused_by_episode_id,
                    "reason": norm_ed.reason or existing.reason,
                }
            )
    return list(merged_by_id.values())


def _normalize_state_keys(
    state_dict: dict[str, object],
    known_keys: Sequence[str],
) -> dict[str, object]:
    """Canonicalizes state keys; later duplicate canonical keys win deterministically."""
    normalized: dict[str, object] = {}
    for key, value in state_dict.items():
        if isinstance(key, str) and key.strip() and not key.startswith("_"):
            normalized[canonicalize_vocabulary_token(key, known_keys)] = value
        else:
            normalized[key] = value
    return normalized


def _normalize_entity_vocabulary(
    entity_deltas: Sequence[EntityDelta],
    snapshot: TimelineSnapshot,
    vocab: VocabularySnapshot,
    config: VocabularyConfig,
    policy: WorldPolicy,
) -> list[EntityDelta]:
    known_kinds = vocab.entity_kinds
    state_keys_by_kind = dict(vocab.state_keys_by_kind)
    global_state_keys = list(state_keys_by_kind.get("*", ()))
    engine_state_keys = ["location_id", policy.graph.entity_disguise_key]
    snapshot_kinds = {
        entity.entity_id: entity.kind
        for entity in snapshot.entities
        if not is_masked_entity_id(entity.entity_id)
    }

    normalized_deltas: list[EntityDelta] = []
    for entity_delta in entity_deltas:
        updates: dict[str, object] = {}
        kind_for_keys: str | None
        if isinstance(entity_delta.kind, str) and entity_delta.kind.strip():
            canonical_kind = canonicalize_vocabulary_token(
                entity_delta.kind, known_kinds
            )
            if canonical_kind != entity_delta.kind:
                updates["kind"] = canonical_kind
            kind_for_keys = canonical_kind
        else:
            kind_for_keys = snapshot_kinds.get(entity_delta.entity_id)

        if config.include_state_keys and entity_delta.state:
            known_keys = [
                *(state_keys_by_kind.get(kind_for_keys, ()) if kind_for_keys else ()),
                *global_state_keys,
                *engine_state_keys,
            ]
            canonical_state = _normalize_state_keys(entity_delta.state, known_keys)
            if canonical_state != entity_delta.state:
                updates["state"] = canonical_state

        normalized_deltas.append(
            entity_delta.model_copy(update=updates) if updates else entity_delta
        )
    return normalized_deltas


def _build_known_relation_types(
    vocab: VocabularySnapshot,
    policy: WorldPolicy,
) -> tuple[str, ...]:
    """Includes engine-configured layer names so they are never token-mangled."""
    known = list(vocab.relation_types)
    for layer_name in (policy.graph.facade_relation, *policy.graph.edge_layer_order):
        if isinstance(layer_name, str) and layer_name and layer_name not in known:
            known.append(layer_name)
    return tuple(known)


def _normalize_edge_vocabulary(
    edges: Sequence[EdgeDelta],
    norm_relation_type: Callable[[str], str],
) -> list[EdgeDelta]:
    normalized_edges: list[EdgeDelta] = []
    for edge in edges:
        relation_type = edge.relation_type
        if isinstance(relation_type, str) and relation_type.strip():
            canonical_relation = norm_relation_type(relation_type)
            if canonical_relation != relation_type:
                edge = edge.model_copy(update={"relation_type": canonical_relation})
        normalized_edges.append(edge)
    return normalized_edges


def _normalize_episode_vocabulary(
    episodes: Sequence[EpisodeInput],
    vocab: VocabularySnapshot,
) -> list[EpisodeInput]:
    normalized_episodes: list[EpisodeInput] = []
    for episode in episodes:
        predicate = episode.predicate
        if isinstance(predicate, str) and predicate.strip():
            canonical_predicate = canonicalize_vocabulary_token(
                predicate, vocab.episode_predicates
            )
            if canonical_predicate != predicate:
                episode = episode.model_copy(update={"predicate": canonical_predicate})
        normalized_episodes.append(episode)
    return normalized_episodes


def _normalize_edges(
    edges: Sequence[EdgeDelta],
    norm_id: Callable[[str], str],
    ep_id_map: dict[str, str],
) -> list[EdgeDelta]:
    return [
        rd.model_copy(
            update={
                "source_id": norm_id(rd.source_id),
                "target_id": norm_id(rd.target_id),
                "caused_by_episode_id": ep_id_map.get(
                    rd.caused_by_episode_id, rd.caused_by_episode_id
                )
                if rd.caused_by_episode_id
                else None,
            }
        )
        for rd in edges
    ]


def _build_alias_owner_by_surface(
    alias_pool: Sequence[AliasInput],
    source_entities: Sequence[EntityDelta],
) -> dict[str, str]:
    alias_owner_by_surface: dict[str, str] = {}
    for a in alias_pool:
        if a.alias:
            alias_owner_by_surface.setdefault(a.alias.strip().lower(), a.entity_id)
    for ed in source_entities:
        for alias_item in ed.add_aliases:
            if isinstance(alias_item, AliasInput):
                alias_owner_by_surface.setdefault(
                    alias_item.alias.strip().lower(), ed.entity_id
                )
            elif isinstance(alias_item, str) and alias_item.strip():
                alias_owner_by_surface.setdefault(
                    alias_item.strip().lower(), ed.entity_id
                )
    return alias_owner_by_surface


def _make_target_key_normalizer(
    norm_id: Callable[[str], str],
    ep_id_map: dict[str, str],
    alias_owner_by_surface: dict[str, str],
    *,
    norm_relation_type: Callable[[str], str] | None = None,
) -> Callable[[str, str], str]:
    def _norm_target_key(target_type: str, target_key: str) -> str:
        if target_type == "episode":
            return ep_id_map.get(target_key, target_key)
        if target_type == "entity":
            return norm_id(target_key)
        if target_type == "alias":
            parsed_alias = parse_alias_subject_key(target_key)
            if parsed_alias is not None:
                return alias_subject_key(
                    norm_id(parsed_alias.entity_id), parsed_alias.alias
                )
            surface = target_key.strip().lower()
            owner = alias_owner_by_surface.get(surface)
            if owner is not None:
                return alias_subject_key(norm_id(owner), surface)
            return target_key
        if target_type == "edge":
            parsed_edge = parse_edge_subject_key(target_key)
            if parsed_edge is not None:
                relation_type = parsed_edge.relation_type
                if norm_relation_type is not None and relation_type.strip():
                    relation_type = norm_relation_type(relation_type)
                return edge_subject_key(
                    norm_id(parsed_edge.source_id),
                    norm_id(parsed_edge.target_id),
                    relation_type,
                )
        return target_key

    return _norm_target_key


def _normalize_epistemics(
    updates: Sequence[EpistemicUpdate],
    norm_id: Callable[[str], str],
    norm_target_key: Callable[[str, str], str],
) -> list[EpistemicUpdate]:
    return [
        upd.model_copy(
            update={
                "observer_chain": [norm_id(c) for c in upd.observer_chain],
                "group_members": [norm_id(m) for m in upd.group_members],
                "target_key": norm_target_key(upd.target_type, upd.target_key),
            }
        )
        for upd in updates
    ]


def normalize_delta_impl(
    snapshot: TimelineSnapshot,
    delta: StepDelta,
    *,
    step: int | None = None,
    fuzzy_match_max_edit_distance: int | None = None,
    fuzzy_match_mode: Literal["canonicalize", "warn"] | None = None,
    fuzzy_match_record_alias: bool | None = None,
    matches_out: list[FuzzyEntityMatch] | None = None,
    vocabulary: VocabularyConfig | None = None,
) -> StepDelta:
    """Normalizes canonical names/aliases into entity_ids and resolves intra-step episode IDs."""
    policy = snapshot.policy
    if policy is None:
        raise ValueError("TimelineSnapshot is missing a policy for delta normalization.")
    tl = snapshot.timeline_id
    entities = list(snapshot.entities)
    aliases = list(snapshot.aliases)

    vocab_snapshot: VocabularySnapshot | None = None
    norm_relation_type: Callable[[str], str] | None = None
    if vocabulary is not None and vocabulary.enabled and vocabulary.normalize_tokens:
        vocab_snapshot = extract_vocabulary_from_snapshot(
            snapshot, vocabulary, graph=policy.graph
        )
        known_relation_types = _build_known_relation_types(vocab_snapshot, policy)

        def _canonicalize_relation(raw: str) -> str:
            return canonicalize_vocabulary_token(raw, known_relation_types)

        norm_relation_type = _canonicalize_relation

    eff_cfg = resolve_guard_config(
        policy,
        fuzzy_match_max_edit_distance=fuzzy_match_max_edit_distance,
        fuzzy_match_mode=fuzzy_match_mode,
        fuzzy_match_record_alias=fuzzy_match_record_alias,
    )
    lookup, source_entities, active_pool, alias_pool = prepare_entity_source(
        entities, aliases, delta, eff_cfg, matches_out
    )
    _norm_id = make_entity_id_normalizer(
        lookup,
        eff_cfg=eff_cfg,
        active_pool=active_pool,
        alias_pool=alias_pool,
        matches_out=matches_out,
    )

    norm_episodes, ep_id_map = _normalize_episodes(
        delta.episodes, _norm_id, timeline_id=tl, step=step
    )
    location_ids = {e.entity_id for e in entities if e.kind == "location"}
    norm_entities = _normalize_and_merge_entity_deltas(
        source_entities, _norm_id, lookup, location_ids, ep_id_map
    )
    norm_edges = _normalize_edges(delta.edges, _norm_id, ep_id_map)
    if vocab_snapshot is not None and vocabulary is not None:
        norm_entities = _normalize_entity_vocabulary(
            norm_entities, snapshot, vocab_snapshot, vocabulary, policy
        )
        if norm_relation_type is not None:
            norm_edges = _normalize_edge_vocabulary(norm_edges, norm_relation_type)
        if vocabulary.include_episode_predicates or vocabulary.seed_episode_predicates:
            norm_episodes = _normalize_episode_vocabulary(norm_episodes, vocab_snapshot)
    alias_owner_by_surface = _build_alias_owner_by_surface(alias_pool, source_entities)
    _norm_target_key = _make_target_key_normalizer(
        _norm_id,
        ep_id_map,
        alias_owner_by_surface,
        norm_relation_type=norm_relation_type,
    )
    norm_epistemics = _normalize_epistemics(
        delta.epistemic_updates, _norm_id, _norm_target_key
    )

    return StepDelta(
        entities=norm_entities,
        edges=norm_edges,
        episodes=norm_episodes,
        epistemic_updates=norm_epistemics,
        is_flashback=delta.is_flashback,
        story_time=delta.story_time,
        chapter_id=delta.chapter_id,
        scene_id=delta.scene_id,
    )


__all__ = ["normalize_delta_impl"]
