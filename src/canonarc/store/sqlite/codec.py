from __future__ import annotations

from typing import Any


def unpack_edge_payload(
    raw_payload: dict[str, Any],
) -> tuple[dict[str, Any], str | None, str | None]:
    """Separates clean edge state from optional embedded provenance metadata."""
    state = dict(raw_payload)
    prov = state.pop("_provenance", None)
    if isinstance(prov, dict):
        return state, prov.get("caused_by_episode_id"), prov.get("reason")
    return state, None, None


def pack_edge_payload(
    state: dict[str, Any],
    *,
    caused_by_episode_id: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Packs clean edge state plus optional provenance into a storage payload."""
    payload = dict(state)
    if caused_by_episode_id is not None or reason is not None:
        payload["_provenance"] = {
            "caused_by_episode_id": caused_by_episode_id,
            "reason": reason,
        }
    return payload


def decode_revision_state(
    record_type: str,
    payload: dict[str, Any],
    *,
    source_id: str | None = None,
) -> dict[str, Any]:
    """Decodes a stored graph revision payload into a storage-neutral comparable state.

    This is the only place engine code may rely on storage payload shape. The returned
    dict never contains storage-internal keys such as ``_provenance``.
    """
    if record_type == "entity":
        state = payload.get("state", {})
        return dict(state) if isinstance(state, dict) else {}
    if record_type == "edge":
        state, _, _ = unpack_edge_payload(payload)
        return state
    if record_type == "alias":
        out: dict[str, Any] = {
            "alias": payload.get("alias"),
            "entity_id": source_id,
            "kind": payload.get("kind", "epithet"),
        }
        if payload.get("persona_name") is not None:
            out["persona_name"] = payload.get("persona_name")
        return out
    return dict(payload)


__all__ = [
    "decode_revision_state",
    "pack_edge_payload",
    "unpack_edge_payload",
]
