"""Deterministic say-vs-do and stance-reversal contradiction detection (Layer 3).

The engine is domain-general and makes zero LLM calls.  It compares explicit
public commitments (endorsements, accusations, and intended rosters) against
later observed actions (selections, approvals, and rejections) and against
abrupt public ``facade`` stance reversals.  Pluggable extractors let domains
supply their own commitment/action parsing while the matching, disjunction
handling, intervening-evidence suppression, and persistence helpers stay shared.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..keys import edge_subject_key
from ..models import DirectedEdgeRecord, EdgeDelta, EpisodeRecord, EpistemicUpdate

CommitmentKind = Literal["endorse", "accuse", "intend_include", "intend_exclude"]
ContradictionKind = Literal[
    "commitment_breach",
    "endorse_then_oppose",
    "accuse_then_support",
    "stance_reversal",
]
ActionPolarity = Literal["select", "support", "oppose"]

CommitmentExtractor = Callable[[EpisodeRecord], Sequence["StatedCommitment"]]
ActionExtractor = Callable[[EpisodeRecord], Sequence["ObservedAction"]]
InterveningEvidencePredicate = Callable[
    [Sequence[EpisodeRecord], str, int, int], bool
]

_COMMITMENT_KINDS: frozenset[str] = frozenset(
    {"endorse", "accuse", "intend_include", "intend_exclude"}
)

_SELECTION_ACTION_MARKERS: frozenset[str] = frozenset(
    {"selection", "select", "propose", "proposal", "team_proposal", "nominate", "choose"}
)

_INCRIMINATING_METADATA_KEYS: tuple[str, ...] = (
    "incriminating_entity_ids",
    "suspected_entity_ids",
    "negative_entity_ids",
    "guilty_entity_ids",
    "culprit_entity_id",
    "attacker_entity_id",
    "saboteur_entity_id",
    "traitor_entity_ids",
    "failed_members",
)
_CLEARING_METADATA_KEYS: tuple[str, ...] = (
    "cleared_entity_ids",
    "exonerated_entity_ids",
    "innocent_entity_ids",
    "clearance_entity_ids",
    "rescue_entity_ids",
    "successful_team_ids",
)
_NEGATIVE_PARTICIPANT_ROLES: frozenset[str] = frozenset(
    {
        "culprit",
        "attacker",
        "betrayer",
        "saboteur",
        "thief",
        "murderer",
        "liar",
        "conspirator",
        "traitor",
        "suspect",
        "accused",
    }
)
_NEGATIVE_PREDICATES: frozenset[str] = frozenset(
    {
        "betrayal",
        "betray",
        "murder",
        "theft",
        "attack",
        "assault",
        "conspiracy",
        "crime",
        "sabotage",
        "accusation",
        "threat",
        "deception",
        "lie",
        "liar",
        "blackmail",
        "poisoning",
        "kidnapping",
        "failure",
        "failed",
    }
)


def _contains_target(value: Any, target_id: str) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value == target_id
    if isinstance(value, Mapping):
        return any(
            str(key) == target_id or _contains_target(item, target_id)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_target(item, target_id) for item in value)
    return False


def _target_set(value: Any) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        text = value.strip()
        return frozenset({text}) if text else frozenset()
    if isinstance(value, Mapping):
        return frozenset(
            str(item).strip()
            for item in value.values()
            if isinstance(item, str) and item.strip()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        targets = {
            str(item).strip()
            for item in value
            if isinstance(item, (str, int)) and str(item).strip()
        }
        return frozenset(targets)
    return frozenset()


def _candidate_sets(raw: Any) -> tuple[frozenset[str], ...]:
    """Normalizes a metadata target field into one or more disjunctive target sets."""
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        items = list(raw)
        if items and all(
            isinstance(item, (list, tuple, set, frozenset)) for item in items
        ):
            sets = [_target_set(item) for item in items]
            return tuple(item for item in sets if item)
    if isinstance(raw, (set, frozenset)) and raw and all(
        isinstance(item, (list, tuple, set, frozenset)) for item in raw
    ):
        sets = [_target_set(item) for item in raw]
        return tuple(item for item in sets if item)
    targets = _target_set(raw)
    return (targets,) if targets else ()


def _hashable_scope(raw: Any) -> Hashable | None:
    if raw is None:
        return None
    try:
        hash(raw)
    except TypeError:
        return str(raw)
    return raw


def _episode_scope_key(episode: EpisodeRecord) -> Hashable | None:
    metadata = episode.metadata or {}
    if metadata.get("scope_key") is not None:
        return _hashable_scope(metadata.get("scope_key"))
    mission_id = metadata.get("mission_id")
    round_index = metadata.get("round_index", metadata.get("rejection_count"))
    if mission_id is not None and round_index is not None:
        return ("mission_round", int(mission_id), int(round_index))
    if mission_id is not None:
        return ("mission", int(mission_id))
    if episode.chapter_id or episode.scene_id:
        return ("scene", episode.chapter_id, episode.scene_id)
    return None


def _episode_actor(
    episode: EpisodeRecord, *, preferred_roles: Sequence[str] = ()
) -> str | None:
    metadata = episode.metadata or {}
    for key in (
        "actor_id",
        "committed_actor_id",
        "action_actor_id",
        "speaker_id",
        "speaker",
    ):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    participants = episode.participants or {}
    for role in preferred_roles:
        for entity_id, raw_role in participants.items():
            if str(raw_role).lower() == role:
                return str(entity_id)
    if len(participants) == 1:
        return str(next(iter(participants)))
    return None


def _default_commitment_extractor(episode: EpisodeRecord) -> list[StatedCommitment]:
    metadata = episode.metadata or {}
    actor_id = _episode_actor(
        episode, preferred_roles=("actor", "committer", "speaker", "proposer")
    )
    if actor_id is None:
        return []

    raw_sets: Any = None
    for key in (
        "committed_target_sets",
        "commitment_target_sets",
        "committed_targets",
        "commitment_targets",
    ):
        if metadata.get(key) is not None:
            raw_sets = metadata.get(key)
            break
    if raw_sets is None:
        return []
    candidate_sets = _candidate_sets(raw_sets)
    if not candidate_sets:
        return []

    kind_raw = str(
        metadata.get("commitment_kind")
        or metadata.get("committed_kind")
        or metadata.get("committed_type")
        or metadata.get("kind")
        or ""
    ).strip().lower()
    nested_disjunction = isinstance(raw_sets, (list, tuple)) and any(
        isinstance(item, (list, tuple, set, frozenset)) for item in raw_sets
    )
    if kind_raw in _COMMITMENT_KINDS:
        kind: CommitmentKind = kind_raw  # type: ignore[assignment]
    elif nested_disjunction or metadata.get("committed_target_sets") is not None:
        kind = "intend_include"
    else:
        kind = "endorse"
    default_polarity = 1.0 if kind in {"endorse", "intend_include"} else -1.0
    try:
        polarity = float(metadata.get("committed_polarity", default_polarity))
    except (TypeError, ValueError):
        polarity = default_polarity
    summary = str(
        metadata.get("commitment_summary")
        or metadata.get("committed_summary")
        or episode.summary
        or ""
    )
    return [
        StatedCommitment(
            actor_id=actor_id,
            step=int(episode.step),
            episode_id=str(episode.episode_id or ""),
            kind=kind,
            candidate_target_sets=candidate_sets,
            polarity=polarity,
            scope_key=_episode_scope_key(episode),
            summary=summary,
        )
    ]


def _default_action_extractor(episode: EpisodeRecord) -> list[ObservedAction]:
    metadata = episode.metadata or {}
    actor_id = _episode_actor(
        episode, preferred_roles=("actor", "voter", "proposer", "leader", "selector")
    )
    if actor_id is None:
        return []
    action_kind = str(metadata.get("action_kind") or "").strip() or None
    forced = bool(metadata.get("forced", False))
    scope_key = _episode_scope_key(episode)
    actions: list[ObservedAction] = []
    for key, polarity in (
        ("selected_targets", "select"),
        ("approved_targets", "support"),
        ("opposed_targets", "oppose"),
    ):
        if metadata.get(key) is None:
            continue
        targets = _target_set(metadata.get(key))
        if not targets:
            continue
        inferred_kind = action_kind or (
            "selection" if polarity == "select" else "vote"
        )
        actions.append(
            ObservedAction(
                actor_id=actor_id,
                step=int(episode.step),
                episode_id=str(episode.episode_id or ""),
                action_kind=inferred_kind,
                target_ids=targets,
                polarity=polarity,  # type: ignore[arg-type]
                forced=forced,
                scope_key=scope_key,
                summary=str(episode.summary or ""),
            )
        )
    return actions


def _player_index_from_target(target_id: str) -> int | None:
    if not str(target_id).startswith("player_"):
        return None
    try:
        return int(str(target_id)[len("player_") :])
    except (TypeError, ValueError):
        return None


def _identity_matches(value: Any, target_id: str) -> bool:
    if _contains_target(value, target_id):
        return True
    index = _player_index_from_target(target_id)
    if index is None:
        return False
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return str(int(value)) == str(index)
    if isinstance(value, str):
        return value == str(index)
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_identity_matches(item, target_id) for item in value)
    return False


def _team_vote_ballot(
    episode: EpisodeRecord, target_id: str
) -> tuple[str | None, frozenset[str]]:
    """Returns ``(ballot, approved_targets)`` for one voter in a team vote."""

    metadata = episode.metadata or {}
    for record in metadata.get("vote_records") or ():
        if not isinstance(record, Mapping):
            continue
        actor = str(record.get("actor_id") or "")
        if not actor or not _identity_matches(actor, target_id):
            continue
        approved = _target_set(record.get("approved_targets"))
        opposed = _target_set(record.get("opposed_targets"))
        if approved:
            return "approve", approved
        if opposed:
            return "reject", frozenset()
    votes = metadata.get("votes")
    index = _player_index_from_target(target_id)
    if isinstance(votes, (list, tuple)) and index is not None and 0 <= index < len(votes):
        try:
            approving = int(votes[index]) == 1
        except (TypeError, ValueError):
            approving = False
        team = _target_set(metadata.get("team") or metadata.get("team_ids"))
        return ("approve", team) if approving else ("reject", frozenset())
    if _identity_matches(metadata.get("approvers"), target_id):
        team = _target_set(metadata.get("team") or metadata.get("team_ids"))
        return "approve", team
    if _identity_matches(metadata.get("rejecters"), target_id):
        return "reject", frozenset()
    return None, frozenset()


def _failed_team_mentions(
    episodes: Sequence[EpisodeRecord],
    approved_targets: frozenset[str],
    after_step: int,
    before_step: int,
) -> bool:
    for episode in episodes or ():
        step = int(getattr(episode, "step", 0) or 0)
        if not (int(after_step) < step < int(before_step)):
            continue
        metadata = episode.metadata or {}
        predicate = str(episode.predicate or "").lower()
        team = metadata.get("team") or metadata.get("team_ids")
        if team is None:
            continue
        failed = (
            "success" in metadata and not bool(metadata.get("success"))
        ) or int(metadata.get("num_fails", 0) or 0) > 0
        if not failed:
            continue
        if predicate not in {"quest_outcome", "quest", "mission_outcome"} and metadata.get(
            "kind"
        ) not in {"quest_outcome", "quest", "mission_outcome"}:
            continue
        if any(
            _identity_matches(team, target) for target in approved_targets
        ):
            return True
    return False


def _episode_evidence_touches_target(episode: EpisodeRecord, target_id: str) -> bool:
    metadata = episode.metadata or {}
    for key in _INCRIMINATING_METADATA_KEYS:
        if _contains_target(metadata.get(key), target_id):
            return True
    for key in _CLEARING_METADATA_KEYS:
        if _contains_target(metadata.get(key), target_id):
            return True
    team = metadata.get("team") or metadata.get("team_ids")
    if team is not None and ("success" in metadata or "num_fails" in metadata):
        if _contains_target(team, target_id):
            return True
        if target_id.startswith("player_"):
            try:
                index = int(target_id[len("player_") :])
            except ValueError:
                index = None
            if index is not None and any(
                str(member) == str(index)
                for member in team
                if isinstance(member, (int, str))
            ):
                return True
    participants = episode.participants or {}
    role = str(participants.get(target_id, "") or "").lower()
    if role in _NEGATIVE_PARTICIPANT_ROLES:
        return True
    predicate = str(episode.predicate or "").lower()
    return bool(predicate in _NEGATIVE_PREDICATES and target_id in participants)


def _default_intervening_evidence_predicate(
    episodes: Sequence[EpisodeRecord],
    target_id: str,
    after_step: int,
    before_step: int,
) -> bool:
    for episode in episodes or ():
        step = int(getattr(episode, "step", 0) or 0)
        if not (int(after_step) < step < int(before_step)):
            continue
        if _episode_evidence_touches_target(episode, target_id):
            return True
        metadata = episode.metadata or {}
        predicate = str(episode.predicate or "").lower()
        is_team_vote = (
            predicate in {"team_vote", "vote", "ballot", "team_ballot"}
            or str(metadata.get("kind") or "").lower() == "team_vote"
        )
        if not is_team_vote:
            continue
        ballot, approved_targets = _team_vote_ballot(episode, target_id)
        if ballot is None:
            continue
        table_approved = metadata.get("approved")
        if table_approved is None:
            table_approved = bool(metadata.get("approvers"))
        if ballot != ("approve" if table_approved else "reject"):
            # The player voted against the table's public decision.
            return True
        if ballot == "approve" and _failed_team_mentions(
            episodes, approved_targets, step, before_step
        ):
            # The player approved a teammate who later appeared on a failed
            # quest; their subsequent stance change has public grounding.
            return True
    return False


@dataclass(frozen=True)
class StatedCommitment:
    """A public commitment made by an actor at a step."""

    actor_id: str
    step: int
    episode_id: str
    kind: CommitmentKind
    candidate_target_sets: tuple[frozenset[str], ...]
    polarity: float = 1.0
    scope_key: Hashable | None = None
    summary: str = ""

    @property
    def targets(self) -> frozenset[str]:
        merged: set[str] = set()
        for target_set in self.candidate_target_sets:
            merged.update(target_set)
        return frozenset(merged)


@dataclass(frozen=True)
class ObservedAction:
    """A later observed action that can contradict a prior commitment."""

    actor_id: str
    step: int
    episode_id: str
    action_kind: str
    target_ids: frozenset[str]
    polarity: ActionPolarity
    forced: bool = False
    scope_key: Hashable | None = None
    summary: str = ""


@dataclass(frozen=True)
class ContradictionRecord:
    """A single detected say-vs-do or stance-reversal contradiction."""

    contradiction_id: str
    kind: ContradictionKind
    actor_id: str
    target_ids: frozenset[str]
    commitment_step: int
    action_step: int
    commitment_episode_id: str
    action_episode_id: str
    severity: float
    summary: str
    metadata: dict[str, Any] = field(default_factory=dict)
    scope_key: Hashable | None = None


def _stable_id(
    kind: str,
    actor_id: str,
    commitment_episode_id: str,
    action_episode_id: str,
    target_ids: frozenset[str],
    *,
    suffix: str = "",
) -> str:
    raw = "|".join(
        (
            kind,
            actor_id,
            commitment_episode_id,
            action_episode_id,
            ",".join(sorted(target_ids)),
            suffix,
        )
    )
    return "contra_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class ContradictionDetector:
    """Deterministic commitment-vs-action and public stance-reversal detector."""

    def __init__(
        self,
        *,
        commitment_extractor: CommitmentExtractor | None = None,
        action_extractor: ActionExtractor | None = None,
        intervening_evidence_predicate: InterveningEvidencePredicate | None = None,
        max_step_window: int = 3,
        flip_threshold: float = 0.60,
        min_prior_stance: float = 0.0,
    ) -> None:
        self.commitment_extractor = commitment_extractor or _default_commitment_extractor
        self.action_extractor = action_extractor or _default_action_extractor
        self.intervening_evidence_predicate = (
            intervening_evidence_predicate or _default_intervening_evidence_predicate
        )
        self.max_step_window = max(1, int(max_step_window))
        self.flip_threshold = float(flip_threshold)
        self.min_prior_stance = float(min_prior_stance)

    # -- Matching helpers -------------------------------------------------
    def _same_scope_or_window(
        self, commitment: StatedCommitment, action: ObservedAction
    ) -> bool:
        if commitment.scope_key is not None and action.scope_key is not None:
            return commitment.scope_key == action.scope_key
        return int(action.step) - int(commitment.step) <= self.max_step_window

    def _intervening(
        self,
        episodes: Sequence[EpisodeRecord],
        target_ids: Sequence[str],
        after_step: int,
        before_step: int,
    ) -> bool:
        if before_step <= after_step:
            return False
        for target_id in target_ids:
            if not target_id:
                continue
            if self.intervening_evidence_predicate(
                episodes, target_id, after_step, before_step
            ):
                return True
        return False

    def _record(
        self,
        *,
        kind: ContradictionKind,
        actor_id: str,
        target_ids: frozenset[str],
        commitment: StatedCommitment,
        action: ObservedAction,
        severity: float,
        summary: str,
        metadata: Mapping[str, Any] | None = None,
        suffix: str = "",
    ) -> ContradictionRecord:
        merged_metadata: dict[str, Any] = {
            "commitment_kind": commitment.kind,
            "action_kind": action.action_kind,
            "action_polarity": action.polarity,
            "commitment_target_sets": [
                sorted(target_set) for target_set in commitment.candidate_target_sets
            ],
        }
        if metadata:
            merged_metadata.update(metadata)
        return ContradictionRecord(
            contradiction_id=_stable_id(
                kind,
                actor_id,
                commitment.episode_id,
                action.episode_id,
                target_ids,
                suffix=suffix,
            ),
            kind=kind,
            actor_id=actor_id,
            target_ids=target_ids,
            commitment_step=int(commitment.step),
            action_step=int(action.step),
            commitment_episode_id=commitment.episode_id,
            action_episode_id=action.episode_id,
            severity=float(severity),
            summary=summary,
            metadata=merged_metadata,
            scope_key=commitment.scope_key or action.scope_key,
        )

    # -- Stance reversals -------------------------------------------------
    def _detect_stance_reversals(
        self,
        edges: Sequence[DirectedEdgeRecord],
        episodes: Sequence[EpisodeRecord],
        actor_ids: set[str] | None,
    ) -> list[ContradictionRecord]:
        records: list[ContradictionRecord] = []
        for edge in edges or ():
            if str(getattr(edge, "relation_type", "")) != "facade":
                continue
            actor_id = str(getattr(edge, "source_id", "") or "")
            target_id = str(getattr(edge, "target_id", "") or "")
            if not actor_id or not target_id:
                continue
            if actor_ids is not None and actor_id not in actor_ids:
                continue
            state = dict(getattr(edge, "state", {}) or {})
            current_raw = state.get("stated_stance")
            if current_raw is None:
                continue
            try:
                current = float(current_raw)
            except (TypeError, ValueError):
                continue
            prior_raw = None
            prior_state = getattr(edge, "prior_state", None)
            if isinstance(prior_state, Mapping) and "stated_stance" in prior_state:
                prior_raw = prior_state.get("stated_stance")
            else:
                for key in (
                    "prior_stated_stance",
                    "previous_stated_stance",
                    "prior_polarity",
                ):
                    if key in state:
                        prior_raw = state.get(key)
                        break
            if prior_raw is None:
                continue
            try:
                prior = float(prior_raw)
            except (TypeError, ValueError):
                continue
            if prior * current >= 0.0:
                continue
            if abs(current - prior) < self.flip_threshold:
                continue
            if abs(prior) < self.min_prior_stance:
                continue
            action_step = int(getattr(edge, "valid_from_step", 0) or 0)
            prior_step = getattr(edge, "prior_step", None)
            commitment_step = (
                int(prior_step)
                if prior_step is not None
                else max(0, action_step - 1)
            )
            if action_step - commitment_step > self.max_step_window and prior_step is None:
                # No explicit prior coordinate; keep the default step pair.
                commitment_step = max(0, action_step - 1)
            if self._intervening(
                episodes, [target_id], commitment_step, action_step
            ):
                continue
            severity = min(1.0, max(0.35, abs(current - prior) / 2.0))
            caused_by = str(getattr(edge, "caused_by_episode_id", "") or "")
            action_episode_id = caused_by or (
                f"edge_{actor_id}_{target_id}_{action_step}"
            )
            commitment_episode_id = caused_by or f"edge_prior_{actor_id}_{target_id}"
            record = ContradictionRecord(
                contradiction_id=_stable_id(
                    "stance_reversal",
                    actor_id,
                    commitment_episode_id,
                    action_episode_id,
                    frozenset({target_id}),
                ),
                kind="stance_reversal",
                actor_id=actor_id,
                target_ids=frozenset({target_id}),
                commitment_step=commitment_step,
                action_step=action_step,
                commitment_episode_id=commitment_episode_id,
                action_episode_id=action_episode_id,
                severity=severity,
                summary=(
                    f"{actor_id} reversed public stance on {target_id}: "
                    f"{prior:+.2f} -> {current:+.2f}"
                ),
                metadata={
                    "prior_stated_stance": prior,
                    "new_stated_stance": current,
                    "edge_valid_from_step": action_step,
                    "relation_type": "facade",
                },
                scope_key=None,
            )
            records.append(record)
        return records

    # -- Main entry point -------------------------------------------------
    def detect(
        self,
        episodes: Sequence[EpisodeRecord] = (),
        edges: Sequence[DirectedEdgeRecord] = (),
        *,
        actor_ids: Sequence[str] | None = None,
        observer_id: str | None = None,
    ) -> list[ContradictionRecord]:
        """Detects contradictions across episodes and facade edges.

        ``observer_id`` is accepted so callers can pass their POV context without
        losing the domain-general API; it does not filter self-contradictions.
        """
        del observer_id
        episode_list = tuple(episodes or ())
        edge_list = tuple(edges or ())
        allowed_actors = set(actor_ids) if actor_ids is not None else None

        commitments: list[StatedCommitment] = []
        actions: list[ObservedAction] = []
        for episode in episode_list:
            extracted_commitments = self.commitment_extractor(episode) or ()
            for commitment in extracted_commitments:
                if allowed_actors is not None and commitment.actor_id not in allowed_actors:
                    continue
                commitments.append(commitment)
            extracted_actions = self.action_extractor(episode) or ()
            for action in extracted_actions:
                if allowed_actors is not None and action.actor_id not in allowed_actors:
                    continue
                actions.append(action)

        commitments.sort(
            key=lambda item: (int(item.step), item.episode_id, item.actor_id, item.kind)
        )
        actions.sort(
            key=lambda item: (int(item.step), item.episode_id, item.actor_id, item.polarity)
        )
        commitments_by_actor: dict[str, list[StatedCommitment]] = defaultdict(list)
        for commitment in commitments:
            commitments_by_actor[commitment.actor_id].append(commitment)

        records: list[ContradictionRecord] = []
        for action in actions:
            if action.forced or not action.target_ids:
                continue
            if action.polarity == "oppose":
                records.extend(
                    self._match_positive_opposition(
                        episode_list,
                        action,
                        commitments_by_actor.get(action.actor_id, ()),
                    )
                )
            for commitment in commitments_by_actor.get(action.actor_id, ()):
                if int(action.step) < int(commitment.step):
                    continue
                if (
                    int(action.step) == int(commitment.step)
                    and action.episode_id == commitment.episode_id
                ):
                    continue
                if not self._same_scope_or_window(commitment, action):
                    continue
                records.extend(
                    self._match_commitment_to_action(
                        episode_list, commitment, action
                    )
                )

        records.extend(
            self._detect_stance_reversals(edge_list, episode_list, allowed_actors)
        )
        # Stable de-duplication keeps the first occurrence of any identical id.
        deduped: dict[str, ContradictionRecord] = {}
        for record in records:
            deduped.setdefault(record.contradiction_id, record)
        return sorted(
            deduped.values(),
            key=lambda item: (
                int(item.action_step),
                int(item.commitment_step),
                item.actor_id,
                item.kind,
                ",".join(sorted(item.target_ids)),
                item.contradiction_id,
            ),
        )

    def _match_commitment_to_action(
        self,
        episodes: Sequence[EpisodeRecord],
        commitment: StatedCommitment,
        action: ObservedAction,
    ) -> list[ContradictionRecord]:
        candidate_targets = commitment.targets
        if not candidate_targets:
            return []
        overlap = candidate_targets & action.target_ids
        selection_action = (
            action.polarity == "select"
            or str(action.action_kind).lower() in _SELECTION_ACTION_MARKERS
        )

        if commitment.kind == "intend_include" and selection_action:
            consistent = any(
                target_set.issubset(action.target_ids)
                for target_set in commitment.candidate_target_sets
            )
            if consistent:
                return []
            evidence_targets = sorted(candidate_targets | action.target_ids)
            if self._intervening(
                episodes,
                evidence_targets,
                commitment.step,
                action.step,
            ):
                return []
            promised = " or ".join(
                "[" + ", ".join(sorted(target_set)) + "]"
                for target_set in commitment.candidate_target_sets
            )
            return [
                self._record(
                    kind="commitment_breach",
                    actor_id=commitment.actor_id,
                    target_ids=action.target_ids,
                    commitment=commitment,
                    action=action,
                    severity=0.80,
                    summary=(
                        f"{commitment.actor_id} committed to {promised} but "
                        f"selected [{', '.join(sorted(action.target_ids))}]"
                    ),
                    metadata={
                        "commitment_target_ids": sorted(candidate_targets),
                        "matched_target_ids": [],
                    },
                )
            ]

        if commitment.kind == "intend_exclude" and selection_action:
            included = candidate_targets & action.target_ids
            if not included:
                return []
            if self._intervening(
                episodes,
                sorted(included),
                commitment.step,
                action.step,
            ):
                return []
            return [
                self._record(
                    kind="commitment_breach",
                    actor_id=commitment.actor_id,
                    target_ids=action.target_ids,
                    commitment=commitment,
                    action=action,
                    severity=0.80,
                    summary=(
                        f"{commitment.actor_id} committed to excluding "
                        f"[{', '.join(sorted(candidate_targets))}] but selected "
                        f"[{', '.join(sorted(action.target_ids))}]"
                    ),
                    metadata={
                        "commitment_target_ids": sorted(candidate_targets),
                        "matched_target_ids": sorted(included),
                    },
                )
            ]

        if commitment.kind in {"accuse", "intend_exclude"} and action.polarity == "support":
            if not overlap:
                return []
            if self._intervening(
                episodes, sorted(overlap), commitment.step, action.step
            ):
                return []
            if commitment.kind == "intend_exclude":
                summary = (
                    f"{commitment.actor_id} committed to exclude "
                    f"{', '.join(sorted(overlap))} but supported "
                    f"[{', '.join(sorted(action.target_ids))}]"
                )
            else:
                summary = (
                    f"{commitment.actor_id} accused {', '.join(sorted(overlap))} "
                    f"but supported [{', '.join(sorted(action.target_ids))}]"
                )
            return [
                self._record(
                    kind="accuse_then_support",
                    actor_id=commitment.actor_id,
                    target_ids=action.target_ids,
                    commitment=commitment,
                    action=action,
                    severity=0.70,
                    summary=summary,
                    metadata={
                        "commitment_target_ids": sorted(overlap),
                        "matched_target_ids": sorted(overlap),
                    },
                )
            ]
        return []

    def _match_positive_opposition(
        self,
        episodes: Sequence[EpisodeRecord],
        action: ObservedAction,
        commitments: Sequence[StatedCommitment],
    ) -> list[ContradictionRecord]:
        """Applies strict subset semantics to opposing a proposed bundle.

        Rejecting a team that contains a trusted player is rational bundle
        rejection, not a contradiction of trusting that player.  The actor
        must have endorsed or committed to include *every* non-self member of
        the rejected team in the same scope (the union of same-scope positive
        commitments is used so two separate endorsements still bind).
        """

        required_targets = action.target_ids - {action.actor_id}
        if not required_targets:
            return []
        eligible: list[StatedCommitment] = []
        for commitment in commitments:
            if commitment.kind not in {"endorse", "intend_include"}:
                continue
            if int(action.step) < int(commitment.step):
                continue
            if (
                int(action.step) == int(commitment.step)
                and action.episode_id == commitment.episode_id
            ):
                continue
            if not self._same_scope_or_window(commitment, action):
                continue
            eligible.append(commitment)
        if not eligible:
            return []
        union = frozenset().union(*(commitment.targets for commitment in eligible))
        if not required_targets.issubset(union):
            return []
        contributors = [
            commitment
            for commitment in eligible
            if commitment.targets & required_targets
        ]
        representative = max(
            contributors or eligible,
            key=lambda commitment: (int(commitment.step), commitment.episode_id),
        )
        if self._intervening(
            episodes,
            sorted(required_targets),
            representative.step,
            action.step,
        ):
            return []
        return [
            self._record(
                kind="endorse_then_oppose",
                actor_id=action.actor_id,
                target_ids=action.target_ids,
                commitment=representative,
                action=action,
                severity=0.65,
                summary=(
                    f"{action.actor_id} endorsed "
                    f"{', '.join(sorted(required_targets))} but opposed "
                    f"[{', '.join(sorted(action.target_ids))}]"
                ),
                metadata={
                    "commitment_target_ids": sorted(required_targets),
                    "matched_target_ids": sorted(required_targets),
                },
            )
        ]


def detect_contradictions(
    episodes: Sequence[EpisodeRecord] = (),
    edges: Sequence[DirectedEdgeRecord] = (),
    *,
    observer_id: str | None = None,
    actor_ids: Sequence[str] | None = None,
    commitment_extractor: CommitmentExtractor | None = None,
    action_extractor: ActionExtractor | None = None,
    intervening_evidence_predicate: InterveningEvidencePredicate | None = None,
    max_step_window: int = 3,
    flip_threshold: float = 0.60,
) -> list[ContradictionRecord]:
    """Convenience wrapper around :class:`ContradictionDetector`."""
    detector = ContradictionDetector(
        commitment_extractor=commitment_extractor,
        action_extractor=action_extractor,
        intervening_evidence_predicate=intervening_evidence_predicate,
        max_step_window=max_step_window,
        flip_threshold=flip_threshold,
    )
    return detector.detect(
        episodes, edges, actor_ids=actor_ids, observer_id=observer_id
    )


def _existing_edge_state(
    existing_edges: Sequence[Any],
    *,
    observer_id: str,
    actor_id: str,
    relation_type: str,
) -> Mapping[str, Any]:
    for edge in existing_edges or ():
        if str(getattr(edge, "source_id", "")) != observer_id:
            continue
        if str(getattr(edge, "target_id", "")) != actor_id:
            continue
        if str(getattr(edge, "relation_type", "")) != relation_type:
            continue
        state = getattr(edge, "state", None)
        if isinstance(state, Mapping):
            return state
    return {}


def contradictions_to_edge_deltas(
    observer_id: str,
    records: Sequence[ContradictionRecord],
    *,
    existing_edges: Sequence[Any] = (),
    relation_type: str = "contradiction",
) -> list[EdgeDelta]:
    """Aggregates per-actor contradiction records onto ``observer -> actor`` edges."""
    grouped: dict[str, list[ContradictionRecord]] = defaultdict(list)
    for record in records or ():
        grouped[record.actor_id].append(record)
    deltas: list[EdgeDelta] = []
    for actor_id in sorted(grouped):
        actor_records = sorted(
            grouped[actor_id],
            key=lambda item: (
                int(item.action_step),
                int(item.commitment_step),
                item.contradiction_id,
            ),
        )
        latest = actor_records[-1]
        existing = _existing_edge_state(
            existing_edges,
            observer_id=observer_id,
            actor_id=actor_id,
            relation_type=relation_type,
        )
        try:
            prior_count = int(existing.get("count", 0) or 0)
        except (TypeError, ValueError):
            prior_count = 0
        try:
            prior_severity = float(existing.get("cumulative_severity", 0.0) or 0.0)
        except (TypeError, ValueError):
            prior_severity = 0.0
        kinds: dict[str, int] = {}
        raw_kinds = existing.get("kinds")
        if isinstance(raw_kinds, Mapping):
            for key, value in raw_kinds.items():
                try:
                    kinds[str(key)] = int(value)
                except (TypeError, ValueError):
                    continue
        for record in actor_records:
            kinds[record.kind] = kinds.get(record.kind, 0) + 1
        evidence: list[str] = []
        raw_evidence = existing.get("evidence")
        if isinstance(raw_evidence, (list, tuple)):
            evidence = [str(item) for item in raw_evidence if str(item).strip()]
        evidence.extend(
            record.summary for record in actor_records if record.summary.strip()
        )
        evidence = evidence[-5:]
        state = {
            "count": prior_count + len(actor_records),
            "cumulative_severity": round(
                prior_severity + sum(record.severity for record in actor_records), 4
            ),
            "latest_kind": latest.kind,
            "latest_step": int(latest.action_step),
            "latest_summary": latest.summary,
            "kinds": dict(sorted(kinds.items())),
            "evidence": evidence,
        }
        deltas.append(
            EdgeDelta(
                source_id=observer_id,
                target_id=actor_id,
                relation_type=relation_type,
                state=state,
                caused_by_episode_id=latest.action_episode_id or None,
                reason="contradiction_detected",
            )
        )
    return deltas


def contradictions_to_epistemic_updates(
    observer_id: str,
    records: Sequence[ContradictionRecord],
    *,
    relation_type: str = "contradiction",
) -> list[EpistemicUpdate]:
    """Emits chain-scoped ``source='inference'`` edge updates for contradictions."""
    grouped: dict[str, list[ContradictionRecord]] = defaultdict(list)
    for record in records or ():
        grouped[record.actor_id].append(record)
    updates: list[EpistemicUpdate] = []
    for actor_id in sorted(grouped):
        actor_records = list(grouped[actor_id])
        latest_step = max(int(record.action_step) for record in actor_records)
        kinds: dict[str, int] = {}
        for record in actor_records:
            kinds[record.kind] = kinds.get(record.kind, 0) + 1
        updates.append(
            EpistemicUpdate(
                scope="chain",
                observer_chain=[observer_id],
                target_type="edge",
                target_key=edge_subject_key(observer_id, actor_id, relation_type),
                status="active",
                source="inference",
                as_of_step=latest_step,
                believed_payload={
                    "relation_type": relation_type,
                    "count": len(actor_records),
                    "cumulative_severity": round(
                        sum(record.severity for record in actor_records), 4
                    ),
                    "kinds": dict(sorted(kinds.items())),
                    "latest_kind": actor_records[-1].kind,
                    "evidence": [record.summary for record in actor_records[-3:]],
                },
                metadata={
                    "method": "contradiction_detector",
                    "count": len(actor_records),
                },
            )
        )
    return updates


__all__ = [
    "ActionExtractor",
    "ActionPolarity",
    "CommitmentExtractor",
    "CommitmentKind",
    "ContradictionDetector",
    "ContradictionKind",
    "ContradictionRecord",
    "InterveningEvidencePredicate",
    "ObservedAction",
    "StatedCommitment",
    "contradictions_to_edge_deltas",
    "contradictions_to_epistemic_updates",
    "detect_contradictions",
]
