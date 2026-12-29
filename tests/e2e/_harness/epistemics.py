"""Test-only helpers for the synthetic storytelling benchmark.

The synthetic harness/library predates the unified epistemic layer and stores its oracle
data in the legacy ``inform`` / ``known_to`` shape.  These helpers translate that historical
test-fixture format to the current ``EpistemicUpdate`` API at the boundary.  They are not
part of the public ``canonarc`` API.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from canonarc import AliasRecord, EpistemicUpdate, StepDelta
from canonarc.extractors import CachedDeltaExtractor
from canonarc.keys import alias_subject_key

EpistemicMode = Literal["direct", "told", "deceived", "forgotten", "suppressed"]


_ALIAS_KNOWN_TO: dict[tuple[str, str], list[str]] = {}


class SeedAlias(AliasRecord):
    """Alias record that also declares which observers pierce a disguise at seed time."""

    known_to: list[str] = Field(default_factory=list)

    def model_post_init(self, __context: Any, /) -> None:
        # Pydantic coerces SeedAlias to AliasRecord inside EntityDelta.add_aliases, dropping
        # the test-only known_to field; remember it so oracle deltas can reconstruct beliefs.
        if self.known_to:
            _ALIAS_KNOWN_TO[(self.entity_id, self.alias.lower())] = list(self.known_to)


def known_to_for(alias: AliasRecord) -> list[str]:
    own = getattr(alias, "known_to", None)
    if own:
        return list(own)
    return list(_ALIAS_KNOWN_TO.get((alias.entity_id, alias.alias.lower()), []))


@dataclass
class EpisodeInform:
    """Legacy-style episode awareness declaration used by synthetic story fixtures."""

    episode_id: str
    entity_id: str
    epistemic: EpistemicMode = "told"
    believed_summary: str | None = None

    def to_update(self) -> EpistemicUpdate:
        if self.epistemic in ("forgotten", "suppressed"):
            return EpistemicUpdate(
                scope="chain",
                observer_chain=[self.entity_id],
                target_type="episode",
                target_key=self.episode_id,
                status=self.epistemic,
                source="memory",
            )
        payload: dict[str, Any] | None = None
        is_deceptive = False
        if self.believed_summary:
            if self.epistemic == "deceived":
                payload = {"summary": self.believed_summary}
                is_deceptive = True
            elif self.epistemic == "told":
                payload = {"summary": self.believed_summary}
        source: Literal["perception", "testimony"] = (
            "perception" if self.epistemic == "direct" else "testimony"
        )
        return EpistemicUpdate(
            scope="chain",
            observer_chain=[self.entity_id],
            target_type="episode",
            target_key=self.episode_id,
            source=source,
            believed_payload=payload,
            is_deceptive=is_deceptive,
        )


def informs_to_updates(informs: Iterable[EpisodeInform]) -> list[EpistemicUpdate]:
    return [inform.to_update() for inform in informs]


def update_to_informs(update: EpistemicUpdate) -> list[EpisodeInform]:
    if update.target_type != "episode":
        return []
    if update.status in ("forgotten", "suppressed"):
        mode: EpistemicMode = update.status
        summary = None
    else:
        payload = update.believed_payload
        summary = payload.get("summary") if isinstance(payload, dict) else None
        if summary and update.is_deceptive:
            mode = "deceived"
        elif update.source == "perception":
            mode = "direct"
        else:
            mode = "told"
    if update.scope == "chain":
        observers = list(update.observer_chain)
    elif update.scope == "group":
        observers = list(update.group_members)
    else:
        observers = ["*"]
    return [
        EpisodeInform(
            episode_id=update.target_key,
            entity_id=observer,
            epistemic=mode,
            believed_summary=summary,
        )
        for observer in observers
    ]


def inform_specs(delta: StepDelta) -> list[EpisodeInform]:
    """Returns the episode-awareness declarations carried by a StepDelta."""
    return [
        spec
        for update in delta.epistemic_updates
        for spec in update_to_informs(update)
    ]


def seed_alias_beliefs(
    engine: Any,
    aliases: Sequence[str | AliasRecord],
    *,
    step: int = 0,
) -> None:
    """Records alias-piercing beliefs declared by ``SeedAlias.known_to``."""
    for alias in aliases:
        if not isinstance(alias, AliasRecord):
            continue
        known_to = known_to_for(alias)
        if not known_to:
            continue
        key = alias_subject_key(alias.entity_id, alias.alias)
        for observer in known_to:
            engine.record_belief(
                step,
                observer_chain=[observer],
                target_type="alias",
                target_key=key,
            )


def augment_delta_with_alias_beliefs(delta: StepDelta) -> StepDelta:
    """Adds alias-piercing beliefs for any ``SeedAlias.known_to`` declarations in a delta."""
    extra: list[EpistemicUpdate] = []
    for entity_delta in delta.entities:
        for alias in entity_delta.add_aliases:
            if not isinstance(alias, AliasRecord):
                continue
            known_to = known_to_for(alias)
            if not known_to:
                continue
            key = alias_subject_key(alias.entity_id, alias.alias)
            for observer in known_to:
                extra.append(
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=[observer],
                        target_type="alias",
                        target_key=key,
                    )
                )
    if not extra:
        return delta
    return delta.model_copy(update={"epistemic_updates": [*delta.epistemic_updates, *extra]})


def _legacy_inform_to_payload(inform: dict[str, Any]) -> dict[str, Any]:
    spec = EpisodeInform(
        episode_id=str(inform.get("episode_id", "")),
        entity_id=str(inform.get("entity_id", "")),
        epistemic=inform.get("epistemic", "told"),
        believed_summary=inform.get("believed_summary"),
    )
    return spec.to_update().model_dump(mode="json")


def _normalize_aliases(raw: dict[str, Any]) -> list[dict[str, Any]]:
    updates: list[dict[str, Any]] = []
    for entity in raw.get("entities", []):
        for alias in entity.get("add_aliases", []):
            if not isinstance(alias, dict):
                continue
            known_to = alias.pop("known_to", None)
            if not alias.get("alias"):
                continue
            key = alias_subject_key(str(alias.get("entity_id", "")), str(alias["alias"]))
            if not isinstance(known_to, list):
                known_to = list(
                    _ALIAS_KNOWN_TO.get(
                        (str(alias.get("entity_id", "")), str(alias["alias"]).lower()), []
                    )
                )
            for observer in known_to:
                updates.append(
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=[str(observer)],
                        target_type="alias",
                        target_key=key,
                    ).model_dump(mode="json")
                )
    return updates


def normalize_legacy_delta_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Converts a legacy ``inform``/``known_to``/``known_by`` StepDelta payload to the current schema."""
    raw = json.loads(json.dumps(payload))
    updates: list[dict[str, Any]] = [
        _legacy_inform_to_payload(inform) for inform in raw.pop("inform", []) or []
    ]

    for episode in raw.get("episodes", []):
        believed = episode.pop("believed_summaries", None) or {}
        known_by = episode.pop("known_by", None) or {}
        for entity_id, summary in believed.items():
            updates.append(
                _legacy_inform_to_payload(
                    {
                        "episode_id": episode.get("episode_id", ""),
                        "entity_id": entity_id,
                        "epistemic": known_by.get(entity_id, "deceived"),
                        "believed_summary": summary,
                    }
                )
            )
        for entity_id, mode in known_by.items():
            if entity_id in believed:
                continue
            updates.append(
                _legacy_inform_to_payload(
                    {
                        "episode_id": episode.get("episode_id", ""),
                        "entity_id": entity_id,
                        "epistemic": mode,
                    }
                )
            )

    updates.extend(_normalize_aliases(raw))
    if updates:
        raw["epistemic_updates"] = [*(raw.get("epistemic_updates") or []), *updates]
    raw.setdefault("epistemic_updates", [])
    return raw


class LegacyCacheDeltaExtractor(CachedDeltaExtractor):
    """CachedDeltaExtractor that upgrades legacy cached payloads into a temporary cache copy."""

    def __init__(self, extractor: Any, cache_dir: str | Path, **kwargs: Any) -> None:
        source = Path(cache_dir)
        if source.is_dir():
            temp_dir = Path(tempfile.mkdtemp(prefix="canonarc-legacy-cache-"))
            for path in source.glob("*.json"):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(payload, dict) and isinstance(payload.get("delta"), dict):
                    payload["delta"] = normalize_legacy_delta_payload(payload["delta"])
                (temp_dir / path.name).write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            cache_dir = temp_dir
            self._temp_dir = temp_dir
        else:
            self._temp_dir = None  # type: ignore[assignment]
        super().__init__(extractor, cache_dir, **kwargs)

    def extract_delta(
        self, system_prompt: str, user_prompt: str, scene_text: str
    ) -> Any:
        delta: StepDelta = super().extract_delta(system_prompt, user_prompt, scene_text)
        return augment_delta_with_alias_beliefs(delta)

    def close(self) -> None:
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None  # type: ignore[assignment]
