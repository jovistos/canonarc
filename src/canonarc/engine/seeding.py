from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from ..inflections import InflectionRequest, generate_inflections_batch
from ..models import AliasRecord, EntityDelta, EntityRecord, StepDelta
from ..resolver import _ignored_duplicate_targets, find_fuzzy_entity_match
from .normalization import _emit_continuity_warning

if TYPE_CHECKING:
    from .core import CanonArcEngine


def make_inflection_request_impl(
    entity: EntityRecord,
    *,
    target_lang: str | None = None,
) -> InflectionRequest | None:
    raw_target = entity.base_attributes.get("target_name")
    if not isinstance(raw_target, str) or not raw_target.strip():
        return None
    raw_lang = (
        target_lang
        or entity.base_attributes.get("target_lang")
        or entity.base_attributes.get("lang")
    )
    eff_lang = raw_lang.strip().lower() if isinstance(raw_lang, str) and raw_lang.strip() else None
    if not eff_lang:
        return None
    gender = entity.base_attributes.get("gender")
    declension = entity.base_attributes.get("declension")
    return InflectionRequest(
        name=raw_target.strip(),
        lang=eff_lang,
        gender=str(gender) if gender is not None else None,
        kind=entity.kind,
        declension=str(declension) if declension is not None else None,
    )


def build_target_aliases_impl(
    engine: CanonArcEngine,
    entity: EntityRecord,
    existing_aliases: Sequence[str | AliasRecord],
    *,
    target_lang: str | None = None,
    auto_inflect: bool = True,
    prefetched_forms: Sequence[str] | None = None,
) -> list[AliasRecord]:
    """Auto-registers base_attributes['target_name'] and optional one-shot LLM inflections."""
    raw_target = entity.base_attributes.get("target_name")
    if not isinstance(raw_target, str) or not raw_target.strip():
        return []
    target_name = raw_target.strip()
    raw_lang = (
        target_lang
        or entity.base_attributes.get("target_lang")
        or entity.base_attributes.get("lang")
    )
    eff_lang = raw_lang.strip().lower() if isinstance(raw_lang, str) and raw_lang.strip() else None

    existing_keys: set[str] = set()
    for a in existing_aliases:
        s = a.alias.strip() if isinstance(a, AliasRecord) else a.strip()
        if s:
            existing_keys.add(s.lower())
    canonical_lower = entity.canonical_name.strip().lower()

    generated: list[AliasRecord] = []

    def _maybe_add(
        form: str,
        *,
        kind: Literal["permanent", "inflection"] = "permanent",
        allow_canonical: bool = False,
    ) -> None:
        clean = form.strip()
        if not clean:
            return
        key = clean.lower()
        if key in existing_keys:
            return
        if not allow_canonical and key == canonical_lower:
            return
        existing_keys.add(key)
        generated.append(
            AliasRecord(
                alias=clean,
                entity_id=entity.entity_id,
                kind=kind,
                lang=eff_lang,
            )
        )

    _maybe_add(target_name, kind="permanent", allow_canonical=eff_lang is not None)

    forms: Sequence[str] = ()
    if prefetched_forms is not None:
        forms = prefetched_forms
    elif auto_inflect and eff_lang and engine.inflection_generator is not None:
        gender = entity.base_attributes.get("gender")
        declension = entity.base_attributes.get("declension")
        forms = engine.inflection_generator.generate_inflections(
            target_name,
            eff_lang,
            gender=str(gender) if gender is not None else None,
            kind=entity.kind,
            declension=str(declension) if declension is not None else None,
        )
    for form in forms:
        _maybe_add(form, kind="inflection")

    return generated


def _check_registration_fuzzy_guard(
    engine: CanonArcEngine,
    entity: EntityRecord,
    aliases: Sequence[str | AliasRecord],
    *,
    step: int,
    timeline_id: str,
) -> bool:
    """Checks entity registration against the opt-in fuzzy guard.

    Returns True if the registration was canonicalized into an existing entity (caller should skip insert).
    """
    cfg = engine.fuzzy_entity_guard
    if not cfg.enabled:
        return False

    active_entities = engine.store.get_all_active_entities(timeline_id, step)
    if any(e.entity_id.lower() == entity.entity_id.strip().lower() for e in active_entities):
        return False
    active_aliases = engine.store.get_all_active_aliases(timeline_id, step)

    match = find_fuzzy_entity_match(
        entity.entity_id,
        entity.canonical_name,
        entity.kind,
        active_entities,
        active_aliases,
        cfg,
        ignored_targets=_ignored_duplicate_targets(entity.base_attributes),
    )
    if match is None:
        return False
    if match.action != "canonicalized":
        _emit_continuity_warning(match)
        return False

    target_id = match.matched_entity_id
    existing_alias_lows = {
        a.alias.strip().lower()
        for a in active_aliases
        if a.entity_id == target_id and a.alias and a.alias.strip()
    }
    to_add: list[str | AliasRecord] = []
    seen_new: set[str] = set()

    for item in aliases:
        if isinstance(item, AliasRecord):
            clean = item.alias.strip()
            if clean and clean.lower() not in existing_alias_lows and clean.lower() not in seen_new:
                seen_new.add(clean.lower())
                to_add.append(item.model_copy(update={"entity_id": target_id}))
        elif isinstance(item, str) and item.strip():
            clean = item.strip()
            if clean.lower() not in existing_alias_lows and clean.lower() not in seen_new:
                seen_new.add(clean.lower())
                to_add.append(AliasRecord(alias=clean, entity_id=target_id, kind="epithet"))

    typo_name = entity.canonical_name.strip() if entity.canonical_name else ""
    if (
        cfg.record_alias
        and typo_name
        and typo_name.lower() != match.matched_name.strip().lower()
        and typo_name.lower() not in existing_alias_lows
        and typo_name.lower() not in seen_new
    ):
        to_add.append(AliasRecord(alias=typo_name, entity_id=target_id, kind="permanent"))

    if to_add or entity.base_attributes or entity.state or entity.private_state:
        engine.apply_delta(
            step,
            StepDelta(
                entities=[
                    EntityDelta(
                        entity_id=target_id,
                        base_attributes=dict(entity.base_attributes),
                        state=dict(entity.state),
                        private_state=dict(entity.private_state),
                        add_aliases=to_add,
                    )
                ]
            ),
            timeline_id=timeline_id,
        )
    return True


def register_entity_impl(
    engine: CanonArcEngine,
    entity: EntityRecord,
    *,
    aliases: Sequence[str | AliasRecord] = (),
    step: int = 0,
    timeline_id: str | None = None,
    target_lang: str | None = None,
    auto_inflect: bool = True,
) -> None:
    tl = timeline_id or engine.active_timeline
    if _check_registration_fuzzy_guard(
        engine, entity, aliases, step=step, timeline_id=tl
    ):
        return
    extra_aliases = engine._build_target_aliases(
        entity,
        aliases,
        target_lang=target_lang,
        auto_inflect=auto_inflect,
    )
    all_aliases: list[str | AliasRecord] = [*aliases, *extra_aliases]
    engine.store.register_entity(entity, aliases=all_aliases, step=step, timeline_id=tl)


def seed_entities_impl(
    engine: CanonArcEngine,
    entities: Sequence[EntityRecord],
    *,
    step: int = 0,
    timeline_id: str | None = None,
    target_lang: str | None = None,
    auto_inflect: bool = True,
    batch_size: int = 25,
    apply_fuzzy_guard: bool = True,
) -> None:
    tl = timeline_id or engine.active_timeline
    prefetched_by_idx: dict[int, list[str]] = {}
    if auto_inflect and engine.inflection_generator is not None:
        pending_indices: list[int] = []
        pending_requests: list[InflectionRequest] = []
        for idx, ent in enumerate(entities):
            req = engine._make_inflection_request(ent, target_lang=target_lang)
            if req is not None:
                pending_indices.append(idx)
                pending_requests.append(req)
        if pending_requests:
            batched_forms = generate_inflections_batch(
                engine.inflection_generator,
                pending_requests,
                batch_size=batch_size,
            )
            for idx, forms in zip(pending_indices, batched_forms):
                prefetched_by_idx[idx] = forms

    with engine._store_transaction():
        for idx, ent in enumerate(entities):
            if apply_fuzzy_guard and _check_registration_fuzzy_guard(
                engine, ent, (), step=step, timeline_id=tl
            ):
                continue
            extra_aliases = engine._build_target_aliases(
                ent,
                (),
                target_lang=target_lang,
                auto_inflect=False,
                prefetched_forms=prefetched_by_idx.get(idx),
            )
            engine.store.register_entity(
                ent,
                aliases=extra_aliases,
                step=step,
                timeline_id=tl,
            )


def expand_entity_inflections_impl(
    engine: CanonArcEngine,
    entity_id: str,
    *,
    target_lang: str | None = None,
    step: int | None = None,
    timeline_id: str | None = None,
) -> list[AliasRecord]:
    """One-shot inflection expansion for an already-registered or Zero-Seed discovered entity."""
    tl = timeline_id or engine.active_timeline
    if step is None:
        tl_info = engine.store.get_timeline(tl)
        eff_step = tl_info.head_step if tl_info is not None else 0
    else:
        eff_step = step

    entities = engine.store.get_all_active_entities(tl, eff_step)
    entity = next((e for e in entities if e.entity_id == entity_id), None)
    if entity is None:
        raise ValueError(f"Entity '{entity_id}' not found on timeline '{tl}' at step {eff_step}.")

    active_aliases = [
        a for a in engine.store.get_all_active_aliases(tl, eff_step) if a.entity_id == entity_id
    ]
    new_aliases = engine._build_target_aliases(
        entity,
        active_aliases,
        target_lang=target_lang,
        auto_inflect=True,
    )
    if new_aliases:
        engine.apply_delta(
            eff_step,
            StepDelta(
                entities=[
                    EntityDelta(
                        entity_id=entity_id,
                        add_aliases=list(new_aliases),
                    )
                ]
            ),
            timeline_id=tl,
        )
    return new_aliases
