"""Shared CLI helpers for opening worlds and parsing observer arguments."""

from __future__ import annotations

from typing import Literal

from ..engine import Timeline, World, WorldPolicy
from ..epistemics import ObserverArg
from ..keys import parse_observer_chain


class CLIError(Exception):
    """Expected CLI error that exits cleanly with a message on stderr."""

    def __init__(self, message: str, *, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = int(exit_code)


def open_cli_world(
    db_path: str,
    *,
    epistemic_default: Literal["closed", "open"] = "open",
) -> World:
    return World(
        db_path,
        policy=WorldPolicy(
            epistemic_default=epistemic_default,
            on_embedder_mismatch="ignore",
        ),
    )


def resolve_cli_timeline(world: World, timeline_id: str) -> Timeline:
    """Resolves a timeline by ID or raises CLIError(exit_code=1)."""
    try:
        return world.timeline(timeline_id)
    except ValueError as exc:
        raise CLIError(
            f"timeline '{timeline_id}' not found.", exit_code=1
        ) from exc


def parse_observer_argument(raw: str) -> ObserverArg:
    token = raw.strip()
    if token in ("public", "reader", "omniscient"):
        return token
    if ">" in token:
        return tuple(parse_observer_chain(token))
    return token


__all__ = [
    "CLIError",
    "open_cli_world",
    "parse_observer_argument",
    "resolve_cli_timeline",
]
