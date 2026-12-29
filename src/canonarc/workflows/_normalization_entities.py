"""Entity lookup, fuzzy-guard canonicalization, and ID resolution for StepDelta normalization (Layer 3)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Literal

from ..lexical import (
    emit_continuity_warning,
    find_fuzzy_entity_match,
    ignored_duplicate_targets,
    infer_entity_kind_from_id,
)
from ..models import (
    AliasInput,
    EntityDelta,
    EntityRecord,
    FuzzyEntityMatch,
    StepDelta,
)
from ..policy import FuzzyEntityGuardConfig, WorldPolicy


def build_store_entity_lookup(
    entities: Sequence[EntityRecord],
    aliases: Sequence[AliasInput],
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


def register_entity_delta_in_lookup(
    lookup: dict[str, str], ed: EntityDelta, target_id: str
) -> None:
    lookup.setdefault(ed.entity_id.strip().lower(), target_id)
    if ed.canonical_name and ed.canonical_name.strip():
        lookup.setdefault(ed.canonical_name.strip().lower(), target_id)
    ed_target = ed.base_attributes.get("target_name")
    if isinstance(ed_target, str) and ed_target.strip():
        lookup.setdefault(ed_target.strip().lower(), target_id)
    for alias_item in ed.add_aliases:
        if isinstance(alias_item, AliasInput):
            if alias_item.alias and alias_item.kind != "disguise":
                lookup.setdefault(alias_item.alias.strip().lower(), target_id)
        elif isinstance(alias_item, str) and alias_item.strip():
            lookup.setdefault(alias_item.strip().lower(), target_id)


def build_entity_lookup(
    entities: Sequence[EntityRecord],
    aliases: Sequence[AliasInput],
    delta: StepDelta,
) -> dict[str, str]:
    lookup = build_store_entity_lookup(entities, aliases)
    for ed in delta.entities:
        if ed.remove:
            continue
        register_entity_delta_in_lookup(lookup, ed, ed.entity_id)
    return lookup


def _register_unmatched_entity_delta(
    ed: EntityDelta,
    *,
    lookup: dict[str, str],
    active_pool: list[EntityRecord],
    alias_pool: list[AliasInput],
    existing_alias_names: dict[str, set[str]],
) -> None:
    register_entity_delta_in_lookup(lookup, ed, ed.entity_id)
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
        if isinstance(alias_item, AliasInput):
            if alias_item.alias:
                alias_pool.append(alias_item)
                existing_alias_names.setdefault(ed.entity_id, set()).add(
                    alias_item.alias.strip().lower()
                )
        elif isinstance(alias_item, str) and alias_item.strip():
            alias_pool.append(
                AliasInput(
                    alias=alias_item.strip(), entity_id=ed.entity_id, kind="epithet"
                )
            )
            existing_alias_names.setdefault(ed.entity_id, set()).add(
                alias_item.strip().lower()
            )


def _canonicalize_entity_delta(
    ed: EntityDelta,
    match: FuzzyEntityMatch,
    raw_id_low: str,
    *,
    lookup: dict[str, str],
    alias_pool: list[AliasInput],
    existing_alias_names: dict[str, set[str]],
    config: FuzzyEntityGuardConfig,
    matches_out: list[FuzzyEntityMatch] | None,
) -> EntityDelta:
    target_id = match.matched_entity_id
    lookup[raw_id_low] = target_id
    if ed.canonical_name and ed.canonical_name.strip():
        lookup[ed.canonical_name.strip().lower()] = target_id
    register_entity_delta_in_lookup(lookup, ed, target_id)

    new_add_aliases = list(ed.add_aliases)
    alias_recorded: str | None = None
    typo_name = ed.canonical_name.strip() if isinstance(ed.canonical_name, str) else ""
    if config.record_alias and typo_name:
        typo_low = typo_name.lower()
        known_for_target = existing_alias_names.setdefault(target_id, set())
        delta_alias_lows = {
            (a.alias.strip().lower() if isinstance(a, AliasInput) else a.strip().lower())
            for a in new_add_aliases
            if (a.alias.strip() if isinstance(a, AliasInput) else a.strip())
        }
        if (
            typo_low != match.matched_name.strip().lower()
            and typo_low not in known_for_target
            and typo_low not in delta_alias_lows
        ):
            typo_rec = AliasInput(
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

    return ed.model_copy(
        update={
            "entity_id": target_id,
            "canonical_name": None,
            "add_aliases": new_add_aliases,
        }
    )


def apply_fuzzy_guard_to_entity_deltas(
    entity_deltas: Sequence[EntityDelta],
    entities: Sequence[EntityRecord],
    aliases: Sequence[AliasInput],
    lookup: dict[str, str],
    config: FuzzyEntityGuardConfig,
    matches_out: list[FuzzyEntityMatch] | None,
) -> tuple[list[EntityDelta], list[EntityRecord], list[AliasInput]]:
    active_pool: list[EntityRecord] = list(entities)
    alias_pool: list[AliasInput] = list(aliases)
    existing_alias_names: dict[str, set[str]] = {}
    for al in aliases:
        if al.alias:
            existing_alias_names.setdefault(al.entity_id, set()).add(
                al.alias.strip().lower()
            )

    guarded_deltas: list[EntityDelta] = []
    for ed in entity_deltas:
        if ed.remove:
            guarded_deltas.append(ed)
            continue

        raw_id_low = ed.entity_id.strip().lower()
        if raw_id_low in lookup:
            resolved_id = lookup[raw_id_low]
            register_entity_delta_in_lookup(lookup, ed, resolved_id)
            guarded_deltas.append(ed)
            continue

        match = find_fuzzy_entity_match(
            ed.entity_id,
            ed.canonical_name,
            ed.kind,
            active_pool,
            alias_pool,
            config,
            ignored_targets=ignored_duplicate_targets(ed.base_attributes),
        )
        if match is None:
            _register_unmatched_entity_delta(
                ed,
                lookup=lookup,
                active_pool=active_pool,
                alias_pool=alias_pool,
                existing_alias_names=existing_alias_names,
            )
            guarded_deltas.append(ed)
            continue

        if match.action == "canonicalized":
            guarded_deltas.append(
                _canonicalize_entity_delta(
                    ed,
                    match,
                    raw_id_low,
                    lookup=lookup,
                    alias_pool=alias_pool,
                    existing_alias_names=existing_alias_names,
                    config=config,
                    matches_out=matches_out,
                )
            )
        else:
            emit_continuity_warning(match)
            if matches_out is not None:
                matches_out.append(match)
            register_entity_delta_in_lookup(lookup, ed, ed.entity_id)
            guarded_deltas.append(ed)

    return guarded_deltas, active_pool, alias_pool


def resolve_guard_config(
    policy: WorldPolicy,
    *,
    fuzzy_match_max_edit_distance: int | None,
    fuzzy_match_mode: Literal["canonicalize", "warn"] | None,
    fuzzy_match_record_alias: bool | None,
) -> FuzzyEntityGuardConfig:
    base_cfg = policy.fuzzy_guard
    return replace(
        base_cfg,
        max_edit_distance=(
            base_cfg.max_edit_distance
            if fuzzy_match_max_edit_distance is None
            else fuzzy_match_max_edit_distance
        ),
        mode=base_cfg.mode if fuzzy_match_mode is None else fuzzy_match_mode,
        record_alias=(
            base_cfg.record_alias
            if fuzzy_match_record_alias is None
            else fuzzy_match_record_alias
        ),
    )


def prepare_entity_source(
    entities: Sequence[EntityRecord],
    aliases: Sequence[AliasInput],
    delta: StepDelta,
    eff_cfg: FuzzyEntityGuardConfig,
    matches_out: list[FuzzyEntityMatch] | None,
) -> tuple[dict[str, str], list[EntityDelta], list[EntityRecord], list[AliasInput]]:
    if eff_cfg.enabled:
        lookup = build_store_entity_lookup(entities, aliases)
        source_entities, active_pool, alias_pool = apply_fuzzy_guard_to_entity_deltas(
            delta.entities, entities, aliases, lookup, eff_cfg, matches_out
        )
    else:
        lookup = build_entity_lookup(entities, aliases, delta)
        source_entities = list(delta.entities)
        active_pool = list(entities)
        alias_pool = list(aliases)
    return lookup, source_entities, active_pool, alias_pool


def make_entity_id_normalizer(
    lookup: dict[str, str],
    *,
    eff_cfg: FuzzyEntityGuardConfig,
    active_pool: list[EntityRecord],
    alias_pool: list[AliasInput],
    matches_out: list[FuzzyEntityMatch] | None,
) -> Callable[[str], str]:
    warned_keys: set[tuple[str, str]] = set()

    def _norm_id(raw: str) -> str:
        key = raw.strip().lower()
        if key in lookup:
            return lookup[key]
        if not eff_cfg.enabled or not key:
            return raw
        match = find_fuzzy_entity_match(
            raw, raw, None, active_pool, alias_pool, eff_cfg
        )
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
            emit_continuity_warning(match)
            if matches_out is not None:
                matches_out.append(match)
        return raw

    return _norm_id


__all__ = [
    "apply_fuzzy_guard_to_entity_deltas",
    "build_entity_lookup",
    "build_store_entity_lookup",
    "make_entity_id_normalizer",
    "prepare_entity_source",
    "register_entity_delta_in_lookup",
    "resolve_guard_config",
]
