from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

# Internal observer chain used to resolve only public beliefs.  It is deliberately
# not a valid entity id so it can never match a chain-scoped or group-scoped row.
PUBLIC_OBSERVER_ID = "__canonarc_public__"
PUBLIC_OBSERVER_CHAIN: tuple[str, ...] = (PUBLIC_OBSERVER_ID,)
READER_DEFAULT_ID = "__reader__"


@dataclass(frozen=True)
class POVSpec:
    """Point-of-view specification shared by context retrieval and step transactions."""

    entity_ids: tuple[str, ...] = ()
    chain: tuple[str, ...] = ()
    mode: Literal["any", "all"] = "any"
    epistemic_default: Literal["closed", "open"] | None = None
    include_epistemic_gaps: bool = False
    scope_mode: Literal["chains", "public", "reader"] = "chains"

    def to_label(self) -> str:
        """Returns a stable human-readable label for this POV specification."""
        if self.scope_mode == "public":
            return "public"
        if self.scope_mode == "reader":
            return "reader"
        clean_chain = tuple(
            c.strip() for c in self.chain if isinstance(c, str) and c.strip()
        )
        if clean_chain:
            return ">".join(clean_chain)
        clean_ids = tuple(
            pid.strip() for pid in self.entity_ids if isinstance(pid, str) and pid.strip()
        )
        if clean_ids:
            return clean_ids[0] if len(clean_ids) == 1 else "+".join(clean_ids)
        return "omniscient"

    @classmethod
    def from_label(cls, label: str) -> POVSpec | None:
        """Parses a label produced by :meth:`to_label` back into a :class:`POVSpec`."""
        clean = label.strip()
        if not clean or clean == "omniscient":
            return None
        if clean == "public":
            return cls.public()
        if clean == "reader":
            return cls.reader()
        if ">" in clean:
            return cls.nested(*[part.strip() for part in clean.split(">") if part.strip()])
        if "+" in clean:
            return cls.multi([part.strip() for part in clean.split("+") if part.strip()])
        return cls.single(clean)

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

    @classmethod
    def public(
        cls,
        *,
        epistemic_default: Literal["closed", "open"] = "closed",
        include_epistemic_gaps: bool = False,
    ) -> POVSpec:
        """Restricted spectator/public-knowledge view.

        Matches only ``scope == "public"`` belief rows.  Private state is always
        redacted and unpierced disguises are always masked.
        """
        return cls(
            mode="any",
            epistemic_default=epistemic_default,
            include_epistemic_gaps=include_epistemic_gaps,
            scope_mode="public",
        )

    @classmethod
    def reader(
        cls,
        *,
        reader_id: str = READER_DEFAULT_ID,
        epistemic_default: Literal["closed", "open"] = "open",
        include_epistemic_gaps: bool = False,
    ) -> POVSpec:
        """Audience/reader-knowledge view used by localization and creative writing.

        Matches ``scope == "public"`` rows plus rows whose observer chain is exactly
        ``(reader_id,)``.  The open default lets narrated scene events through while
        private state and unpierced disguises stay hidden.
        """
        return cls(
            chain=(reader_id,),
            mode="all",
            epistemic_default=epistemic_default,
            include_epistemic_gaps=include_epistemic_gaps,
            scope_mode="reader",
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
    scope_mode: Literal["omniscient", "chains", "public", "reader"] = "omniscient"

    @property
    def is_pov(self) -> bool:
        return self.scope_mode != "omniscient"

    @property
    def resolution_chains(self) -> tuple[tuple[str, ...], ...]:
        """Observer chains used for belief resolution/projection.

        Public scope has no entity observer chain of its own, so a private
        sentinel chain resolves the public slice without ever matching real
        chain- or group-scoped rows.
        """
        if self.scope_mode == "public":
            return (PUBLIC_OBSERVER_CHAIN,)
        return self.observer_chains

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
                scope_mode="omniscient",
            )

        if pov.scope_mode == "public":
            return cls(
                observer_chains=(),
                pov_chain=(),
                pov_entity_ids=(),
                pov_mode="any",
                pov_root_ids=frozenset(),
                epistemic_default=epistemic_default,
                scope_mode="public",
            )

        clean_chain = tuple(
            c.strip() for c in pov.chain if isinstance(c, str) and c.strip()
        )
        if pov.scope_mode == "reader":
            reader_chain = clean_chain or (READER_DEFAULT_ID,)
            return cls(
                observer_chains=(reader_chain,),
                pov_chain=reader_chain,
                pov_entity_ids=(),
                pov_mode="all",
                pov_root_ids=frozenset(),
                epistemic_default=epistemic_default,
                scope_mode="reader",
            )

        if clean_chain:
            return cls(
                observer_chains=(clean_chain,),
                pov_chain=clean_chain,
                pov_entity_ids=(),
                pov_mode="all",
                pov_root_ids=frozenset({clean_chain[0]}),
                epistemic_default=epistemic_default,
                scope_mode="chains",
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
                scope_mode="chains",
            )

        # A chains-mode POVSpec with no observer is equivalent to the omniscient view.
        return cls(
            observer_chains=(),
            pov_chain=(),
            pov_entity_ids=(),
            pov_mode=pov.mode,
            pov_root_ids=frozenset(),
            epistemic_default=epistemic_default,
            scope_mode="omniscient",
        )


__all__ = [
    "PUBLIC_OBSERVER_CHAIN",
    "PUBLIC_OBSERVER_ID",
    "READER_DEFAULT_ID",
    "POVSpec",
    "ResolvedPOV",
]
