"""Pure epistemic update builders for episode awareness propagation (Layer 2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import (
    EpistemicRepresentation,
    EpistemicSource,
    EpistemicStatus,
    EpistemicUpdate,
)


def build_episode_awareness_updates(
    *,
    episode_ids: Sequence[str],
    listeners: Sequence[str],
    source: EpistemicSource = "testimony",
    common_knowledge: bool = True,
    co_present: Sequence[str] = (),
    status: EpistemicStatus = "active",
    representation: EpistemicRepresentation = "explicit",
    as_of_step: int | None = None,
    believed_payload: dict[str, Any] | None = None,
    is_deceptive: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> list[EpistemicUpdate]:
    """Builds the ordered ``EpistemicUpdate`` batch for episode awareness propagation."""
    clean_episodes = list(
        dict.fromkeys(e.strip() for e in episode_ids if isinstance(e, str) and e.strip())
    )
    clean_listeners = list(
        dict.fromkeys(
            listener.strip()
            for listener in listeners
            if isinstance(listener, str) and listener.strip()
        )
    )
    if not clean_episodes or not clean_listeners:
        return []

    clean_co_present = list(
        dict.fromkeys(c.strip() for c in co_present if isinstance(c, str) and c.strip())
    )
    listener_set = set(clean_listeners)
    peer_observers = [peer for peer in clean_co_present if peer not in listener_set]
    meta_copy = dict(metadata) if metadata else {}
    informer = ""
    if source == "testimony":
        raw_informer = meta_copy.get("informed_by") or meta_copy.get("speaker_id")
        if isinstance(raw_informer, str):
            informer = raw_informer.strip()
        elif raw_informer is not None:
            informer = str(raw_informer).strip()

    updates: list[EpistemicUpdate] = []
    seen_chains: set[tuple[str, tuple[str, ...]]] = set()

    def _add_chain(ep_id: str, chain: list[str]) -> None:
        cleaned = [member for member in chain if member]
        if not cleaned:
            return
        key = (ep_id, tuple(cleaned))
        if key in seen_chains:
            return
        seen_chains.add(key)
        updates.append(
            EpistemicUpdate(
                scope="chain",
                observer_chain=cleaned,
                target_type="episode",
                target_key=ep_id,
                status=status,
                source=source,
                representation=representation,
                as_of_step=as_of_step,
                believed_payload=believed_payload,
                is_deceptive=is_deceptive,
                metadata=dict(meta_copy),
            )
        )

    if common_knowledge:
        if is_deceptive and peer_observers:
            # A public lie told in front of direct witnesses must not overwrite
            # the witnesses' truth with the liar's cover story.
            for ep_id in clean_episodes:
                for listener in clean_listeners:
                    _add_chain(ep_id, [listener])
                for listener in clean_listeners:
                    for peer in peer_observers:
                        _add_chain(ep_id, [peer, listener])
                        _add_chain(ep_id, [listener, peer])
        else:
            group = list(dict.fromkeys([*clean_listeners, *clean_co_present]))
            if len(group) >= 2:
                for ep_id in clean_episodes:
                    updates.append(
                        EpistemicUpdate(
                            scope="group",
                            group_members=group,
                            target_type="episode",
                            target_key=ep_id,
                            status=status,
                            source=source,
                            representation=representation,
                            as_of_step=as_of_step,
                            believed_payload=believed_payload,
                            is_deceptive=is_deceptive,
                            metadata=dict(meta_copy),
                        )
                    )
            else:
                for ep_id in clean_episodes:
                    updates.append(
                        EpistemicUpdate(
                            scope="chain",
                            observer_chain=group,
                            target_type="episode",
                            target_key=ep_id,
                            status=status,
                            source=source,
                            representation=representation,
                            as_of_step=as_of_step,
                            believed_payload=believed_payload,
                            is_deceptive=is_deceptive,
                            metadata=dict(meta_copy),
                        )
                    )
    else:
        for ep_id in clean_episodes:
            for listener in clean_listeners:
                _add_chain(ep_id, [listener])
                for peer in peer_observers:
                    _add_chain(ep_id, [listener, peer])
                if informer and informer != listener:
                    _add_chain(ep_id, [informer, listener])

    return updates


__all__ = ["build_episode_awareness_updates"]
