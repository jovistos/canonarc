from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class POVSpec:
    """Point-of-view specification shared by context retrieval and step transactions."""

    entity_ids: tuple[str, ...] = ()
    chain: tuple[str, ...] = ()
    mode: Literal["any", "all"] = "any"
    epistemic_default: Literal["closed", "open"] | None = None
    include_epistemic_gaps: bool = False

    @classmethod
    def single(
        cls,
        entity_id: str,
        *,
        epistemic_default: Literal["closed", "open"] | None = None,
        include_epistemic_gaps: bool = False,
    ) -> POVSpec:
        return cls(
            entity_ids=(entity_id,),
            epistemic_default=epistemic_default,
            include_epistemic_gaps=include_epistemic_gaps,
        )

    @classmethod
    def multi(
        cls,
        entity_ids: Sequence[str],
        *,
        mode: Literal["any", "all"] = "any",
        epistemic_default: Literal["closed", "open"] | None = None,
        include_epistemic_gaps: bool = False,
    ) -> POVSpec:
        return cls(
            entity_ids=tuple(entity_ids),
            mode=mode,
            epistemic_default=epistemic_default,
            include_epistemic_gaps=include_epistemic_gaps,
        )

    @classmethod
    def nested(
        cls,
        *chain: str,
        epistemic_default: Literal["closed", "open"] | None = None,
        include_epistemic_gaps: bool = False,
    ) -> POVSpec:
        return cls(
            chain=tuple(chain),
            mode="all",
            epistemic_default=epistemic_default,
            include_epistemic_gaps=include_epistemic_gaps,
        )


@dataclass(frozen=True)
class ResolvedPOV:
    """Normalized, immutable POV specification derived from POVSpec | None."""

    observer_chains: tuple[tuple[str, ...], ...]
    pov_chain: tuple[str, ...]
    pov_entity_ids: tuple[str, ...]
    pov_mode: Literal["any", "all"]
    pov_root_ids: frozenset[str]
    epistemic_default: Literal["closed", "open"]

    @property
    def is_pov(self) -> bool:
        return bool(self.observer_chains)

    @classmethod
    def from_spec(
        cls,
        pov: POVSpec | None,
        *,
        default_visibility: Literal["closed", "open"],
    ) -> ResolvedPOV:
        epistemic_default: Literal["closed", "open"] = (
            pov.epistemic_default
            if pov is not None and pov.epistemic_default is not None
            else default_visibility
        )
        if pov is None:
            return cls(
                observer_chains=(),
                pov_chain=(),
                pov_entity_ids=(),
                pov_mode="any",
                pov_root_ids=frozenset(),
                epistemic_default=epistemic_default,
            )

        clean_chain = tuple(
            c.strip() for c in pov.chain if isinstance(c, str) and c.strip()
        )
        if clean_chain:
            return cls(
                observer_chains=(clean_chain,),
                pov_chain=clean_chain,
                pov_entity_ids=(),
                pov_mode="all",
                pov_root_ids=frozenset({clean_chain[0]}),
                epistemic_default=epistemic_default,
            )

        clean_entity_ids = tuple(
            pid.strip() for pid in pov.entity_ids if isinstance(pid, str) and pid.strip()
        )
        if clean_entity_ids:
            return cls(
                observer_chains=tuple((pid,) for pid in clean_entity_ids),
                pov_chain=(),
                pov_entity_ids=clean_entity_ids,
                pov_mode=pov.mode,
                pov_root_ids=frozenset(clean_entity_ids),
                epistemic_default=epistemic_default,
            )

        return cls(
            observer_chains=(),
            pov_chain=(),
            pov_entity_ids=(),
            pov_mode=pov.mode,
            pov_root_ids=frozenset(),
            epistemic_default=epistemic_default,
        )


