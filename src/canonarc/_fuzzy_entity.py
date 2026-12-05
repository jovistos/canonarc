from __future__ import annotations

import re
import warnings
from collections.abc import Collection, Sequence
from typing import Any, Literal

from rapidfuzz.distance import DamerauLevenshtein

from .keys import is_masked_entity_id
from .models import (
    ENTITY_KIND_PREFIXES,
    AliasInput,
    ContinuityWarning,
    EntityRecord,
    FuzzyEntityMatch,
)
from .policy import FuzzyEntityGuardConfig

_PREFIX_TO_KIND: dict[str, str] = {}
for _kind_name, _prefix in ENTITY_KIND_PREFIXES.items():
    _PREFIX_TO_KIND.setdefault(f"{_prefix}_", _kind_name)

_FUZZY_ENTITY_ID_PREFIXES: tuple[str, ...] = (
    *dict.fromkeys(f"{prefix}_" for prefix in ENTITY_KIND_PREFIXES.values()),
    "ent_",
)
_FUZZY_LEADING_ARTICLES_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


def infer_entity_kind_from_id(entity_id: str) -> str | None:
    """Infers entity kind from standard ID prefixes (e.g. 'char_' -> 'character', 'loc_' -> 'location')."""
    low = entity_id.strip().lower()
    for prefix, kind in _PREFIX_TO_KIND.items():
        if low.startswith(prefix):
            return kind
    return None


def _normalize_entity_label(text: str) -> str:
    cleaned = re.sub(r"[\s_\-]+", " ", text.strip().lower()).strip()
    return _FUZZY_LEADING_ARTICLES_RE.sub("", cleaned).strip()


def _strip_entity_id_slug(entity_id: str) -> str:
    low = entity_id.strip().lower()
    for prefix in _FUZZY_ENTITY_ID_PREFIXES:
        if low.startswith(prefix):
            low = low[len(prefix) :]
            break
    return _normalize_entity_label(low)


def _ignored_duplicate_targets(base_attributes: dict[str, Any] | None) -> set[str]:
    if not base_attributes:
        return set()
    raw = base_attributes.get("ignore_duplicate_of")
    if isinstance(raw, str) and raw.strip():
        return {raw.strip()}
    if isinstance(raw, (list, tuple, set)):
        return {str(x).strip() for x in raw if str(x).strip()}
    return set()


def _candidate_labels(
    raw_id_clean: str,
    raw_name: str | None,
    config: FuzzyEntityGuardConfig,
) -> list[tuple[str, str]]:
    """Builds the normalized source labels used to probe existing entities."""
    cand_labels: list[tuple[str, str]] = []
    seen_cand: set[str] = set()
    if isinstance(raw_name, str) and raw_name.strip():
        norm_name = _normalize_entity_label(raw_name)
        if len(norm_name) >= config.min_length and norm_name not in seen_cand:
            seen_cand.add(norm_name)
            cand_labels.append(("canonical_name", norm_name))
    slug = _strip_entity_id_slug(raw_id_clean)
    if len(slug) >= config.min_length and slug not in seen_cand:
        seen_cand.add(slug)
        cand_labels.append(("entity_id", slug))
    return cand_labels


def _entity_labels(
    existing: EntityRecord,
    aliases_by_entity: dict[str, list[AliasInput]],
) -> list[tuple[str, str]]:
    """Builds the normalized candidate labels for one existing entity."""
    exist_labels: list[tuple[str, str]] = []
    if existing.canonical_name and existing.canonical_name.strip():
        exist_labels.append(("canonical_name", _normalize_entity_label(existing.canonical_name)))
    tname = existing.base_attributes.get("target_name")
    if isinstance(tname, str) and tname.strip():
        exist_labels.append(("target_name", _normalize_entity_label(tname)))
    e_slug = _strip_entity_id_slug(existing.entity_id)
    if e_slug:
        exist_labels.append(("entity_id", e_slug))
    for al in aliases_by_entity.get(existing.entity_id, ()):
        norm_al = _normalize_entity_label(al.alias)
        if norm_al:
            exist_labels.append((f"alias:{al.alias}", norm_al))
    return exist_labels


def _best_label_distance(
    cand_labels: Sequence[tuple[str, str]],
    exist_labels: Sequence[tuple[str, str]],
    config: FuzzyEntityGuardConfig,
) -> tuple[int | None, str]:
    """Returns the smallest edit distance and matched label source for one entity."""
    ent_best_dist: int | None = None
    ent_best_src = ""
    for _c_src, c_lbl in cand_labels:
        for e_src, e_lbl in exist_labels:
            if len(e_lbl) < config.min_length:
                continue
            if config.same_initial and c_lbl[0] != e_lbl[0]:
                continue
            if abs(len(c_lbl) - len(e_lbl)) > config.max_edit_distance:
                continue
            dist = DamerauLevenshtein.distance(
                c_lbl, e_lbl, score_cutoff=config.max_edit_distance
            )
            if dist <= config.max_edit_distance and (
                ent_best_dist is None or dist < ent_best_dist
            ):
                ent_best_dist = dist
                ent_best_src = e_src
    return ent_best_dist, ent_best_src


def _build_fuzzy_match(
    raw_id_clean: str,
    raw_name: str | None,
    config: FuzzyEntityGuardConfig,
    best_hits: list[tuple[EntityRecord, str, int]],
) -> FuzzyEntityMatch:
    """Builds the final match result from the winning entity hits."""
    best_hits.sort(key=lambda item: item[0].entity_id)
    winner, matched_on, dist = best_hits[0]
    if len(best_hits) > 1:
        return FuzzyEntityMatch(
            raw_entity_id=raw_id_clean,
            raw_name=raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None,
            matched_entity_id=winner.entity_id,
            matched_name=winner.canonical_name,
            matched_on=matched_on,
            edit_distance=dist,
            action="ambiguous",
            ambiguous_candidates=[ent.entity_id for ent, _, _ in best_hits],
        )

    action: Literal["canonicalized", "warned"] = (
        "canonicalized" if config.mode == "canonicalize" else "warned"
    )
    return FuzzyEntityMatch(
        raw_entity_id=raw_id_clean,
        raw_name=raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None,
        matched_entity_id=winner.entity_id,
        matched_name=winner.canonical_name,
        matched_on=matched_on,
        edit_distance=dist,
        action=action,
    )


def find_fuzzy_entity_match(
    raw_entity_id: str,
    raw_name: str | None,
    raw_kind: str | None,
    entities: Sequence[EntityRecord],
    aliases: Sequence[AliasInput],
    config: FuzzyEntityGuardConfig,
    *,
    ignored_targets: Collection[str] = (),
) -> FuzzyEntityMatch | None:
    """Finds a near-duplicate active entity within config.max_edit_distance (Damerau-Levenshtein)."""
    if not config.enabled or not entities:
        return None

    raw_id_clean = raw_entity_id.strip()
    raw_id_low = raw_id_clean.lower()
    eff_kind = (
        raw_kind.strip().lower()
        if isinstance(raw_kind, str) and raw_kind.strip()
        else infer_entity_kind_from_id(raw_id_clean)
    )

    cand_labels = _candidate_labels(raw_id_clean, raw_name, config)

    if not cand_labels:
        return None

    ignored_set = {t.strip() for t in ignored_targets if isinstance(t, str) and t.strip()}
    aliases_by_entity: dict[str, list[AliasInput]] = {}
    for al in aliases:
        if al.alias and al.kind != "disguise":
            aliases_by_entity.setdefault(al.entity_id, []).append(al)

    best_dist: int | None = None
    best_hits: list[tuple[EntityRecord, str, int]] = []

    for existing in entities:
        if is_masked_entity_id(existing.entity_id):
            continue
        if existing.entity_id.lower() == raw_id_low:
            continue
        if existing.entity_id in ignored_set or raw_id_clean in _ignored_duplicate_targets(
            existing.base_attributes
        ):
            continue
        if config.same_kind and eff_kind is not None:
            existing_kind = existing.kind.strip().lower() if existing.kind else ""
            if existing_kind and existing_kind != eff_kind:
                continue

        exist_labels = _entity_labels(existing, aliases_by_entity)
        ent_best_dist, ent_best_src = _best_label_distance(cand_labels, exist_labels, config)

        if ent_best_dist is None:
            continue
        if best_dist is None or ent_best_dist < best_dist:
            best_dist = ent_best_dist
            best_hits = [(existing, ent_best_src, ent_best_dist)]
        elif ent_best_dist == best_dist:
            best_hits.append((existing, ent_best_src, ent_best_dist))

    if not best_hits or best_dist is None:
        return None

    return _build_fuzzy_match(raw_id_clean, raw_name, config, best_hits)


def emit_continuity_warning(match: FuzzyEntityMatch) -> None:
    """Emits a :class:`ContinuityWarning` describing a near-duplicate or ambiguous entity match."""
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
