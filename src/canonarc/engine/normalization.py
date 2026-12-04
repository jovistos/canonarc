from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

from ..models import (
    AliasRecord,
    ContinuityWarning,
    EntityRecord,
    EpisodeRecord,
    FuzzyEntityMatch,
    StepContext,
    StepDelta,
)
from ..presets.policy import build_extraction_schema
from ..resolver import (
    FuzzyEntityGuardConfig,
    _ignored_duplicate_targets,
    find_fuzzy_entity_match,
    infer_entity_kind_from_id,
)
from .traces import KnownEntityScope

if TYPE_CHECKING:
    from .core import CanonArcEngine


def format_compact_entity_roster(
    engine: CanonArcEngine,
    ctx: StepContext,
    *,
    seen_entity_ids: set[str],
    scope: KnownEntityScope,
    max_roster_entities: int | None = None,
) -> tuple[str, str] | None:
    """Builds a terse cast/entity roster for out-of-scene active entities on ctx.timeline_id."""
    if scope == "scene":
        return None
    if max_roster_entities is not None and max_roster_entities < 0:
        raise ValueError("max_roster_entities must be non-negative.")

    cutoff_step = max(0, ctx.step - 1)
    active_entities = engine.store.get_all_active_entities(ctx.timeline_id, cutoff_step)
    candidates: list[EntityRecord] = []
    for e in active_entities:
        if e.entity_id.startswith("masked:") or e.entity_id in seen_entity_ids:
            continue
        if scope == "characters_compact" and e.kind != "character":
            continue
        candidates.append(e)

    if not candidates or max_roster_entities == 0:
        return None

    if max_roster_entities is not None and len(candidates) > max_roster_entities:
        candidates.sort(key=lambda e: (-e.revision_count, -e.valid_from_step, e.entity_id))
        candidates = candidates[:max_roster_entities]

    candidates.sort(key=lambda e: (e.valid_from_step, e.entity_id))

    def _entry_str(ent: EntityRecord) -> str:
        names: list[str] = []
        canon = ent.canonical_name.strip()
        if canon:
            names.append(canon)
        target_name = ent.base_attributes.get("target_name")
        if isinstance(target_name, str) and target_name.strip():
            tname = target_name.strip()
            if not any(n.lower() == tname.lower() for n in names):
                names.append(tname)
        label = "/".join(names) if names else ent.entity_id
        return f"{ent.entity_id}={label}"

    if scope == "characters_compact":
        header = (
            "### Other Known Characters (reference only — NOT necessarily in this scene; "
            "reuse these exact entity_ids if any reappear under a new name or epithet):"
        )
        body = ", ".join(_entry_str(e) for e in candidates)
        return header, body

    grouped: dict[str, list[EntityRecord]] = {}
    for e in candidates:
        grouped.setdefault(e.kind or "entity", []).append(e)
    kind_order = sorted(grouped.keys(), key=lambda k: (0 if k == "character" else 1, k))
    lines = [
        f"{kind}: {', '.join(_entry_str(e) for e in grouped[kind])}"
        for kind in kind_order
    ]
    header = (
        "### Other Known Entities (reference only — NOT necessarily in this scene; "
        "reuse these exact entity_ids if any reappear under a new name or epithet):"
    )
    return header, "\n".join(lines)


def build_extraction_messages_impl(
    engine: CanonArcEngine,
    ctx: StepContext,
    scene_text: str,
    *,
    prev_text: str = "",
    next_text: str = "",
    compact_schema: bool | None = None,
    known_entity_scope: KnownEntityScope = "scene",
    max_roster_entities: int | None = None,
) -> tuple[str, str]:
    """Builds prefix-cache-friendly (system_prompt, user_prompt) extraction messages."""
    if known_entity_scope not in ("scene", "characters_compact", "all_compact"):
        raise ValueError(
            f"Unsupported known_entity_scope: {known_entity_scope!r}. "
            "Expected 'scene', 'characters_compact', or 'all_compact'."
        )

    policy = engine._policy
    raw_schema = build_extraction_schema(policy)
    use_compact = policy.extraction_schema.compact if compact_schema is None else compact_schema

    schema_json = (
        json.dumps(raw_schema, separators=(",", ":"))
        if use_compact
        else json.dumps(raw_schema, indent=2)
    )
    system_prompt = f"{engine.preset.extraction_instructions()}\n\n### Target StepDelta JSON Schema:\n\n{schema_json}"

    seen_entity_ids: set[str] = set()
    entity_lines: list[str] = []
    for e in (*ctx.entities, *ctx.related_entities):
        if e.entity_id.startswith("masked:") or e.entity_id in seen_entity_ids:
            continue
        seen_entity_ids.add(e.entity_id)
        entity_lines.append(f"- {e.entity_id} (name: {e.canonical_name}, kind: {e.kind})")
    episode_lines = (
        [
            f"- {ep.episode_id} (step {ep.step}): {ep.summary}"
            for ep in ctx.episodes
            if ep.episode_id
        ]
        if policy.has_tier(6)
        else []
    )

    user_parts = [
        "### Known Entity IDs (use exact entity_id values, not display names):",
        "\n".join(entity_lines) if entity_lines else "(none)",
    ]
    compact_roster = format_compact_entity_roster(
        engine,
        ctx,
        seen_entity_ids=seen_entity_ids,
        scope=known_entity_scope,
        max_roster_entities=max_roster_entities,
    )
    if compact_roster is not None:
        roster_header, roster_body = compact_roster
        user_parts.append(roster_header)
        user_parts.append(roster_body)
    if episode_lines:
        user_parts.append("### Recent Episode IDs (for caused_by_episode_id or EpistemicUpdate):")
        user_parts.append("\n".join(episode_lines))
    has_halo = bool(prev_text.strip() or next_text.strip())
    if prev_text.strip():
        user_parts.append(
            "### Preceding Context (Already Committed — Use ONLY to resolve pronouns like he/she/they; DO NOT re-extract events):"
        )
        user_parts.append(prev_text.strip())
    if has_halo:
        user_parts.append(
            "### Target Scene Chunk (EXTRACT ONLY state changes and episodes occurring in THIS text):"
        )
    else:
        user_parts.append("### Scene Text to Extract From:")
    user_parts.append(scene_text)
    if next_text.strip():
        user_parts.append(
            "### Following Context (Read-Only Lookahead — Use ONLY to identify speakers/addressees of trailing dialogue; DO NOT extract future events):"
        )
        user_parts.append(next_text.strip())
    return system_prompt, "\n\n".join(user_parts)


def _build_store_entity_lookup(
    entities: Sequence[Any],
    aliases: Sequence[Any],
) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for e in entities:
        lookup[e.entity_id.lower()] = e.entity_id
        if e.canonical_name:
            lookup[e.canonical_name.lower()] = e.entity_id
        target_name = e.base_attributes.get("target_name")
        if isinstance(target_name, str) and target_name.strip():
            lookup.setdefault(target_name.strip().lower(), e.entity_id)
        merged_from = e.base_attributes.get("merged_from")
        if isinstance(merged_from, list):
            for old_id in merged_from:
                if isinstance(old_id, str) and old_id.strip():
                    lookup.setdefault(old_id.strip().lower(), e.entity_id)
    for a in aliases:
        if a.alias and a.kind != "disguise":
            lookup.setdefault(a.alias.lower(), a.entity_id)
    return lookup


def _register_entity_delta_in_lookup(lookup: dict[str, str], ed: Any, target_id: str) -> None:
    lookup.setdefault(ed.entity_id.strip().lower(), target_id)
    if ed.canonical_name and ed.canonical_name.strip():
        lookup.setdefault(ed.canonical_name.strip().lower(), target_id)
    ed_target = ed.base_attributes.get("target_name")
    if isinstance(ed_target, str) and ed_target.strip():
        lookup.setdefault(ed_target.strip().lower(), target_id)
    for alias_item in ed.add_aliases:
        if isinstance(alias_item, AliasRecord):
            if alias_item.alias and alias_item.kind != "disguise":
                lookup.setdefault(alias_item.alias.strip().lower(), target_id)
        elif isinstance(alias_item, str) and alias_item.strip():
            lookup.setdefault(alias_item.strip().lower(), target_id)


def _build_entity_lookup(
    entities: Sequence[Any],
    aliases: Sequence[Any],
    delta: StepDelta,
) -> dict[str, str]:
    lookup = _build_store_entity_lookup(entities, aliases)
    for ed in delta.entities:
        if ed.remove:
            continue
        _register_entity_delta_in_lookup(lookup, ed, ed.entity_id)
    return lookup


def _emit_continuity_warning(match: FuzzyEntityMatch) -> None:
    if match.action == "ambiguous":
        cands = ", ".join(match.ambiguous_candidates)
        msg = (
            f"Ambiguous near-duplicate entity '{match.raw_entity_id}'"
            + (f" ({match.raw_name!r})" if match.raw_name else "")
            + f" matches multiple existing entities at edit distance {match.edit_distance}: [{cands}]. "
            "Skipping automatic canonicalization."
        )
    else:
        msg = (
            f"Near-duplicate entity '{match.raw_entity_id}'"
            + (f" ({match.raw_name!r})" if match.raw_name else "")
            + f" closely matches existing entity '{match.matched_entity_id}' "
            f"({match.matched_name!r}, matched_on={match.matched_on}, edit_distance={match.edit_distance})."
        )
    warnings.warn(msg, ContinuityWarning, stacklevel=4)


def _apply_fuzzy_guard_to_entity_deltas(
    entity_deltas: Sequence[Any],
    entities: Sequence[EntityRecord],
    aliases: Sequence[AliasRecord],
    lookup: dict[str, str],
    config: FuzzyEntityGuardConfig,
    matches_out: list[FuzzyEntityMatch] | None,
) -> tuple[list[Any], list[EntityRecord], list[AliasRecord]]:
    active_pool: list[EntityRecord] = list(entities)
    alias_pool: list[AliasRecord] = list(aliases)
    existing_alias_names: dict[str, set[str]] = {}
    for al in aliases:
        if al.alias:
            existing_alias_names.setdefault(al.entity_id, set()).add(al.alias.strip().lower())

    guarded_deltas: list[Any] = []
    for ed in entity_deltas:
        if ed.remove:
            guarded_deltas.append(ed)
            continue

        raw_id_low = ed.entity_id.strip().lower()
        if raw_id_low in lookup:
            resolved_id = lookup[raw_id_low]
            _register_entity_delta_in_lookup(lookup, ed, resolved_id)
            guarded_deltas.append(ed)
            continue

        match = find_fuzzy_entity_match(
            ed.entity_id,
            ed.canonical_name,
            ed.kind,
            active_pool,
            alias_pool,
            config,
            ignored_targets=_ignored_duplicate_targets(ed.base_attributes),
        )
        if match is None:
            _register_entity_delta_in_lookup(lookup, ed, ed.entity_id)
            inferred_kind = ed.kind or infer_entity_kind_from_id(ed.entity_id) or "character"
            active_pool.append(
                EntityRecord(
                    entity_id=ed.entity_id,
                    kind=inferred_kind,
                    canonical_name=ed.canonical_name or ed.entity_id,
                    base_attributes=dict(ed.base_attributes),
                )
            )
            for alias_item in ed.add_aliases:
                if isinstance(alias_item, AliasRecord):
                    if alias_item.alias:
                        alias_pool.append(alias_item)
                        existing_alias_names.setdefault(ed.entity_id, set()).add(
                            alias_item.alias.strip().lower()
                        )
                elif isinstance(alias_item, str) and alias_item.strip():
                    alias_pool.append(
                        AliasRecord(alias=alias_item.strip(), entity_id=ed.entity_id, kind="epithet")
                    )
                    existing_alias_names.setdefault(ed.entity_id, set()).add(
                        alias_item.strip().lower()
                    )
            guarded_deltas.append(ed)
            continue

        if match.action == "canonicalized":
            target_id = match.matched_entity_id
            lookup[raw_id_low] = target_id
            if ed.canonical_name and ed.canonical_name.strip():
                lookup[ed.canonical_name.strip().lower()] = target_id
            _register_entity_delta_in_lookup(lookup, ed, target_id)

            new_add_aliases = list(ed.add_aliases)
            alias_recorded: str | None = None
            typo_name = ed.canonical_name.strip() if isinstance(ed.canonical_name, str) else ""
            if config.record_alias and typo_name:
                typo_low = typo_name.lower()
                known_for_target = existing_alias_names.setdefault(target_id, set())
                delta_alias_lows = {
                    (a.alias.strip().lower() if isinstance(a, AliasRecord) else a.strip().lower())
                    for a in new_add_aliases
                    if (a.alias.strip() if isinstance(a, AliasRecord) else a.strip())
                }
                if (
                    typo_low != match.matched_name.strip().lower()
                    and typo_low not in known_for_target
                    and typo_low not in delta_alias_lows
                ):
                    typo_rec = AliasRecord(
                        alias=typo_name,
                        entity_id=target_id,
                        kind="permanent",
                    )
                    new_add_aliases.append(typo_rec)
                    alias_pool.append(typo_rec)
                    known_for_target.add(typo_low)
                    alias_recorded = typo_name

            if alias_recorded is not None:
                match = match.model_copy(update={"alias_recorded": alias_recorded})
            if matches_out is not None:
                matches_out.append(match)

            # Rewrite entity_id to canonical target and clear canonical_name so the typo never overwrites it.
            rewritten_ed = ed.model_copy(
                update={
                    "entity_id": target_id,
                    "canonical_name": None,
                    "add_aliases": new_add_aliases,
                }
            )
            guarded_deltas.append(rewritten_ed)
        else:
            _emit_continuity_warning(match)
            if matches_out is not None:
                matches_out.append(match)
            _register_entity_delta_in_lookup(lookup, ed, ed.entity_id)
            guarded_deltas.append(ed)

    return guarded_deltas, active_pool, alias_pool


def _normalize_episodes(
    episodes: Sequence[EpisodeRecord],
    norm_id: Callable[[str], str],
    *,
    timeline_id: str,
    step: int | None,
) -> tuple[list[EpisodeRecord], dict[str, str]]:
    ep_id_map: dict[str, str] = {}
    norm_episodes: list[EpisodeRecord] = []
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
        ep_updates: dict[str, Any] = {
            "episode_id": new_id,
            "participants": {norm_id(k): v for k, v in ep.participants.items()},
            "witnesses": [norm_id(w) for w in ep.witnesses],
            "location_id": norm_id(ep.location_id) if ep.location_id else None,
        }
        if step is not None:
            ep_updates["step"] = step
        norm_episodes.append(ep.model_copy(update=ep_updates))
    return norm_episodes, ep_id_map


def _normalize_entity_state(
    state_dict: dict[str, Any],
    norm_id: Callable[[str], str],
    location_ids: set[str],
) -> dict[str, Any]:
    if not state_dict:
        return state_dict

    out = dict(state_dict)
    if "location_id" in out and isinstance(out["location_id"], str):
        out["location_id"] = norm_id(out["location_id"])
    else:
        for alt_loc_key in ("location", "current_location"):
            if alt_loc_key in out and isinstance(out[alt_loc_key], str):
                resolved_loc = norm_id(out[alt_loc_key])
                if resolved_loc.startswith("loc_") or resolved_loc in location_ids:
                    out.pop(alt_loc_key, None)
                    out["location_id"] = resolved_loc
                    break
    if "mood" not in out:
        for alt_mood_key in ("emotional_state", "emotion"):
            if (
                alt_mood_key in out
                and isinstance(out[alt_mood_key], str)
                and out[alt_mood_key].strip()
            ):
                out["mood"] = out[alt_mood_key].strip()
                break
    return out


def _normalize_and_merge_entity_deltas(
    entity_deltas: Sequence[Any],
    norm_id: Callable[[str], str],
    exact_lookup: dict[str, str],
    location_ids: set[str],
    ep_id_map: dict[str, str],
) -> list[Any]:
    merged_by_id: dict[str, Any] = {}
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
                    "base_attributes": {**existing.base_attributes, **norm_ed.base_attributes},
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


def normalize_delta_impl(
    engine: CanonArcEngine,
    delta: StepDelta,
    *,
    step: int | None = None,
    timeline_id: str | None = None,
    fuzzy_match_max_edit_distance: int | None = None,
    fuzzy_match_mode: Literal["canonicalize", "warn"] | None = None,
    fuzzy_match_record_alias: bool | None = None,
    matches_out: list[FuzzyEntityMatch] | None = None,
) -> StepDelta:
    """Normalizes canonical names/aliases into entity_ids and resolves intra-step episode IDs."""
    tl = timeline_id or engine.active_timeline
    entities = engine.store.get_all_active_entities(tl, step)
    aliases = engine.store.get_all_active_aliases(tl, step)

    base_cfg = engine.fuzzy_entity_guard
    eff_cfg = base_cfg.model_copy(
        update={
            "max_edit_distance": (
                base_cfg.max_edit_distance
                if fuzzy_match_max_edit_distance is None
                else fuzzy_match_max_edit_distance
            ),
            "mode": base_cfg.mode if fuzzy_match_mode is None else fuzzy_match_mode,
            "record_alias": (
                base_cfg.record_alias
                if fuzzy_match_record_alias is None
                else fuzzy_match_record_alias
            ),
        }
    )

    if eff_cfg.enabled:
        lookup = _build_store_entity_lookup(entities, aliases)
        source_entities, active_pool, alias_pool = _apply_fuzzy_guard_to_entity_deltas(
            delta.entities, entities, aliases, lookup, eff_cfg, matches_out
        )
    else:
        lookup = _build_entity_lookup(entities, aliases, delta)
        source_entities = list(delta.entities)
        active_pool = list(entities)
        alias_pool = list(aliases)

    warned_keys: set[tuple[str, str]] = set()

    def _norm_id(raw: str) -> str:
        key = raw.strip().lower()
        if key in lookup:
            return lookup[key]
        if not eff_cfg.enabled or not key:
            return raw
        match = find_fuzzy_entity_match(raw, raw, None, active_pool, alias_pool, eff_cfg)
        if match is None:
            return raw
        if match.action == "canonicalized":
            lookup[key] = match.matched_entity_id
            if matches_out is not None:
                matches_out.append(match)
            return match.matched_entity_id
        warn_key = (key, match.action)
        if warn_key not in warned_keys:
            warned_keys.add(warn_key)
            _emit_continuity_warning(match)
            if matches_out is not None:
                matches_out.append(match)
        return raw

    norm_episodes, ep_id_map = _normalize_episodes(
        delta.episodes, _norm_id, timeline_id=tl, step=step
    )
    location_ids = {e.entity_id for e in entities if e.kind == "location"}
    norm_entities = _normalize_and_merge_entity_deltas(
        source_entities, _norm_id, lookup, location_ids, ep_id_map
    )

    norm_edges = [
        rd.model_copy(
            update={
                "source_id": _norm_id(rd.source_id),
                "target_id": _norm_id(rd.target_id),
                "caused_by_episode_id": ep_id_map.get(
                    rd.caused_by_episode_id, rd.caused_by_episode_id
                )
                if rd.caused_by_episode_id
                else None,
            }
        )
        for rd in delta.edges
    ]
    def _norm_target_key(target_type: str, target_key: str) -> str:
        if target_type == "episode":
            return ep_id_map.get(target_key, target_key)
        if target_type == "entity":
            return _norm_id(target_key)
        if target_type == "alias" and ":" in target_key:
            ent_part, alias_part = target_key.split(":", 1)
            return f"{_norm_id(ent_part)}:{alias_part.strip().lower()}"
        if target_type == "edge" and "->" in target_key:
            left, tgt = target_key.rsplit("->", 1)
            if ":" in left:
                src, rel = left.split(":", 1)
                return f"{_norm_id(src)}:{rel}->{_norm_id(tgt)}"
            return f"{_norm_id(left)}->{_norm_id(tgt)}"
        return target_key

    norm_epistemics = [
        upd.model_copy(
            update={
                "observer_chain": [_norm_id(c) for c in upd.observer_chain],
                "group_members": [_norm_id(m) for m in upd.group_members],
                "target_key": _norm_target_key(upd.target_type, upd.target_key),
            }
        )
        for upd in delta.epistemic_updates
    ]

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
