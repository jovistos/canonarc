"""Higher-order observer-chain prefix support tracing (Layer 2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..models import ResolvedBelief, TargetType
from ..store import StorageBackend
from .resolver import resolve_pov_batch


@dataclass(frozen=True)
class PrefixSupport:
    """One resolved prefix in an independent higher-order support check."""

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
    def primary_prefixes(self) -> tuple[PrefixSupport, ...]:
        return tuple(entry for entry in self.prefixes if not entry.is_shortcut)

    @property
    def shortcuts(self) -> tuple[PrefixSupport, ...]:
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
    """Resolves every prefix of ``observer_chain`` plus lower-order shortcuts."""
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

    primary = [clean_chain[: index + 1] for index in range(len(clean_chain))]
    shortcuts: list[tuple[str, ...]] = [(clean_chain[-1],)]
    if len(clean_chain) >= 2:
        shortcuts.append(clean_chain[-2:])
    shortcut_set = set(shortcuts)
    primary_set = set(primary)
    ordered = _dedup_prefixes([*primary, *shortcuts])

    batch = resolve_pov_batch(
        store,
        timeline_id,
        cutoff_step,
        ordered,
        epistemic_default="closed",
        include_ground_truth=include_ground_truth,
        include_episodes=include_episodes,
    )

    entries: list[PrefixSupport] = []
    supported_orders: list[int] = []
    for prefix in ordered:
        beliefs = batch.get(prefix, [])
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


__all__ = ["PrefixSupport", "PrefixSupportTrace", "trace_prefixes"]
