"""Social-deduction prompt adapter with a private/public and mechanical ledger split."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from ..analysis import (
    CanonicalSpeechActParser,
    ContradictionDetector,
    ObservedAction,
    SpeechAct,
    speech_acts_to_commitments,
)
from ..episodic import (
    ConsolidationSummary,
    EpisodeConsolidator,
    HeuristicEpisodeConsolidator,
)
from ..models import (
    DirectedEdgeRecord,
    EpisodeInput,
    EpisodeRecord,
    POVView,
    StepContext,
)
from .adapters import BasePromptAdapter
from .formatting import (
    EpisodeOrdering,
    _direct_common_knowledge_episode_ids,
    _format_nested_pov_banner,
    _validate_episode_ordering,
)

DEFAULT_ACTION_PREDICATES: tuple[str, ...] = (
    "team_proposal",
    "team_vote",
    "quest_outcome",
    "vote",
    "proposal",
    "outcome",
    "verdict",
    "elimination",
)

DEFAULT_PRIVATE_PREDICATES: tuple[str, ...] = (
    "night_reveal",
    "private",
    "secret",
    "whisper",
    "private_message",
)

DEFAULT_DIGEST_PREDICATES: tuple[str, ...] = (
    "phase_digest",
    "round_digest",
    "chapter_summary",
    "consolidated_summary",
)

_PRIVATE_FACADE_SOURCES: frozenset[str] = frozenset(
    {"night_phase_facade", "private", "secret"}
)

_EMPTY_ENTITY_NAMES: Mapping[str, str] = MappingProxyType({})

_OUTCOME_PREDICATES: frozenset[str] = frozenset(
    {"quest_outcome", "outcome", "verdict", "elimination"}
)
_PROPOSAL_PREDICATES: frozenset[str] = frozenset({"team_proposal", "proposal"})
_POSITIVE_SPEECH_KINDS: frozenset[str] = frozenset(
    {"endorse", "intend_include", "claim_proven_clean"}
)
_NEGATIVE_SPEECH_KINDS: frozenset[str] = frozenset({"accuse", "intend_exclude"})
_STRUCTURED_ACTION_KEYS: tuple[str, ...] = (
    "team",
    "team_ids",
    "selected_targets",
    "approved_targets",
    "opposed_targets",
    "votes",
    "vote_records",
    "success",
    "num_fails",
    "outcome",
    "verdict",
)


def _normalize_dedup_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def _episode_predicate(episode: EpisodeRecord) -> str:
    return str(episode.predicate or "").strip().lower()


def _episode_coords(episode: EpisodeRecord) -> tuple[int, int, str]:
    return (
        int(getattr(episode, "step", 0) or 0),
        int(getattr(episode, "seq", 0) or 0),
        str(getattr(episode, "episode_id", "") or ""),
    )


def _collect_target_tokens(value: Any) -> list[str]:
    """Resolves an episode metadata target field into canonical entity ids."""

    if value is None or isinstance(value, bool):
        return []
    tokens: list[str] = []
    if isinstance(value, Mapping):
        for item in value.values():
            tokens.extend(_collect_target_tokens(item))
        return tokens
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            tokens.extend(_collect_target_tokens(item))
        return tokens
    if isinstance(value, int):
        return [f"player_{value}"]
    text = str(value).strip()
    return [text] if text else []


def _target_ids(value: Any) -> set[str]:
    return set(_collect_target_tokens(value))


def _episode_actor(episode: EpisodeRecord) -> str:
    metadata = episode.metadata or {}
    for key in ("actor_id", "speaker_id", "committed_actor_id", "action_actor_id"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    speaker = metadata.get("speaker")
    if isinstance(speaker, int) and not isinstance(speaker, bool):
        return f"player_{speaker}"
    if isinstance(speaker, str) and speaker.strip().isdigit():
        return f"player_{int(speaker.strip())}"
    participants = episode.participants or {}
    for role in ("speaker", "actor", "committer", "proposer", "leader", "voter", "selector"):
        for entity_id, raw_role in participants.items():
            if str(raw_role).strip().lower() == role:
                return str(entity_id)
    if len(participants) == 1:
        return str(next(iter(participants)))
    return ""


def _is_public_episode(episode: EpisodeRecord, private_predicates: frozenset[str]) -> bool:
    predicate = _episode_predicate(episode)
    if predicate in private_predicates:
        return False
    metadata = episode.metadata or {}
    if bool(metadata.get("private", False)):
        return False
    if str(metadata.get("visibility", "")).strip().lower() in {"private", "secret"}:
        return False
    witnesses = [str(item) for item in (episode.witnesses or ()) if str(item)]
    return not (witnesses and len(witnesses) < 2)


def _is_discussion_episode(
    episode: EpisodeRecord,
    *,
    action_predicates: frozenset[str],
    private_predicates: frozenset[str],
    digest_predicates: frozenset[str],
) -> bool:
    if not _is_public_episode(episode, private_predicates):
        return False
    predicate = _episode_predicate(episode)
    return not (
        predicate in action_predicates
        or predicate in digest_predicates
        or predicate in _OUTCOME_PREDICATES
    )


def _episode_target_set(
    episode: EpisodeRecord,
    keys: Sequence[str],
) -> set[str]:
    metadata = episode.metadata or {}
    for key in keys:
        targets = _target_ids(metadata.get(key))
        if targets:
            return targets
    return {str(entity_id) for entity_id in (episode.participants or {}) if entity_id}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")
    return slug or "phase"


class PhaseDigestConsolidator:
    """Zero-LLM, non-destructive episodic consolidation for a completed phase.

    The consolidator implements CanonArc's Layer-2 :class:`EpisodeConsolidator`
    protocol while using Layer-3 speech-act analysis.  It never mutates or
    deletes the source episodes: callers commit its compact summary as a new
    ``phase_digest`` episode and keep the raw discussion episodes available to
    audit rules.
    """

    def __init__(
        self,
        *,
        action_predicates: Sequence[str] = DEFAULT_ACTION_PREDICATES,
        private_predicates: Sequence[str] = DEFAULT_PRIVATE_PREDICATES,
        speech_act_parser: CanonicalSpeechActParser | None = None,
        max_stance_pairs: int = 4,
        max_chars: int = 360,
        base_salience: float = 6.5,
        adverse_salience: float = 7.5,
        max_participants: int = 5,
    ) -> None:
        self.action_predicates: frozenset[str] = frozenset(
            str(predicate).strip().lower()
            for predicate in action_predicates
            if str(predicate).strip()
        )
        self.private_predicates: frozenset[str] = frozenset(
            str(predicate).strip().lower()
            for predicate in private_predicates
            if str(predicate).strip()
        )
        self.digest_predicates: frozenset[str] = frozenset(DEFAULT_DIGEST_PREDICATES)
        self.speech_act_parser = speech_act_parser
        self.max_stance_pairs = max(0, int(max_stance_pairs))
        self.max_chars = max(80, int(max_chars))
        self.base_salience = float(base_salience)
        self.adverse_salience = float(adverse_salience)
        self.max_participants = max(1, int(max_participants))

    # -- Input classification --------------------------------------------
    def _is_discussion(self, episode: EpisodeRecord) -> bool:
        return _is_discussion_episode(
            episode,
            action_predicates=self.action_predicates,
            private_predicates=self.private_predicates,
            digest_predicates=self.digest_predicates,
        )

    def _is_public(self, episode: EpisodeRecord) -> bool:
        return _is_public_episode(episode, self.private_predicates)

    # -- Speech-act access ------------------------------------------------
    def _speech_acts_for_episode(self, episode: EpisodeRecord) -> list[SpeechAct]:
        metadata = episode.metadata or {}
        actor_id = _episode_actor(episode)
        raw_acts = metadata.get("speech_acts")
        acts: list[SpeechAct] = []
        if raw_acts:
            if isinstance(raw_acts, (str, Mapping)):
                raw_items: list[Any] = [raw_acts]
            else:
                raw_items = list(raw_acts)
            for raw in raw_items:
                try:
                    act = SpeechAct.coerce(
                        raw,
                        actor_id=actor_id,
                        entity_id_for_index=lambda index: f"player_{index}",
                    )
                except Exception:  # noqa: BLE001, S112 - malformed payloads are skipped
                    continue
                acts.append(act)
            return acts
        if self.speech_act_parser is None:
            return []
        text = str(metadata.get("text") or episode.summary or "")
        if not text.strip():
            return []
        try:
            return list(
                self.speech_act_parser.parse(text, actor_id=actor_id)
            )
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _scope_key(chapter_id: str | None) -> tuple[str, str]:
        return ("phase", str(chapter_id or "phase"))

    def _commitments_for_episode(
        self, episode: EpisodeRecord, scope_key: tuple[str, str]
    ) -> list[Any]:
        if not self._is_discussion(episode):
            return []
        acts = self._speech_acts_for_episode(episode)
        if not acts:
            return []
        return speech_acts_to_commitments(
            acts,
            step=int(getattr(episode, "step", 0) or 0),
            episode_id=str(getattr(episode, "episode_id", "") or ""),
            scope_key=scope_key,
        )

    def _actions_for_episode(
        self, episode: EpisodeRecord, scope_key: tuple[str, str]
    ) -> list[ObservedAction]:
        if self._is_discussion(episode):
            return []
        metadata = episode.metadata or {}
        step = int(getattr(episode, "step", 0) or 0)
        episode_id = str(getattr(episode, "episode_id", "") or "")
        summary = str(getattr(episode, "summary", "") or "")
        actions: list[ObservedAction] = []
        for record in metadata.get("vote_records") or []:
            if not isinstance(record, Mapping):
                continue
            actor_id = str(record.get("actor_id") or "")
            if not actor_id:
                continue
            approved = frozenset(
                str(item) for item in (record.get("approved_targets") or ())
            )
            opposed = frozenset(
                str(item) for item in (record.get("opposed_targets") or ())
            )
            if approved:
                actions.append(
                    ObservedAction(
                        actor_id=actor_id,
                        step=step,
                        episode_id=episode_id,
                        action_kind=str(record.get("action_kind") or "team_vote"),
                        target_ids=approved,
                        polarity="support",
                        scope_key=scope_key,
                        summary=summary,
                    )
                )
            if opposed:
                actions.append(
                    ObservedAction(
                        actor_id=actor_id,
                        step=step,
                        episode_id=episode_id,
                        action_kind=str(record.get("action_kind") or "team_vote"),
                        target_ids=opposed,
                        polarity="oppose",
                        scope_key=scope_key,
                        summary=summary,
                    )
                )
        actor_id = _episode_actor(episode)
        if actor_id:
            for key, polarity, kind in (
                ("selected_targets", "select", "team_proposal"),
                ("approved_targets", "support", "team_vote"),
                ("opposed_targets", "oppose", "team_vote"),
            ):
                targets = _target_ids(metadata.get(key))
                if not targets:
                    continue
                actions.append(
                    ObservedAction(
                        actor_id=actor_id,
                        step=step,
                        episode_id=episode_id,
                        action_kind=kind,
                        target_ids=frozenset(targets),
                        polarity=polarity,  # type: ignore[arg-type]
                        scope_key=scope_key,
                        summary=summary,
                    )
                )
        return actions

    # -- Resolution / outcome helpers ------------------------------------
    def _outcome_episode(self, episodes: Sequence[EpisodeRecord]) -> EpisodeRecord | None:
        outcomes = [
            episode
            for episode in episodes
            if _episode_predicate(episode) in _OUTCOME_PREDICATES
        ]
        if not outcomes:
            return None
        ordered = sorted(
            outcomes, key=lambda episode: (int(episode.step or 0), int(episode.seq or 0))
        )
        return ordered[-1]

    @staticmethod
    def _outcome_target_ids(outcome: EpisodeRecord | None) -> set[str]:
        if outcome is None:
            return set()
        metadata = outcome.metadata or {}
        participants_meta = metadata.get("participants")
        if isinstance(participants_meta, Mapping):
            participants_targets = {
                str(key) for key in participants_meta if str(key)
            }
        else:
            participants_targets = _target_ids(participants_meta)
        if participants_targets:
            return participants_targets
        return _episode_target_set(
            outcome,
            (
                "team_ids",
                "selected_targets",
                "target_ids",
                "targets",
                "earliest_targets",
                "eliminated_entity_ids",
                "eliminated_entity_id",
                "elimination_targets",
                "team",
                "members",
                "roster",
            ),
        )

    @staticmethod
    def _is_adverse(outcome: EpisodeRecord | None) -> bool:
        if outcome is None:
            return False
        metadata = outcome.metadata or {}
        success = metadata.get("success")
        if success is not None:
            return not bool(success)
        raw_fails = metadata.get("num_fails")
        if raw_fails is not None:
            try:
                return int(raw_fails) > 0
            except (TypeError, ValueError):
                pass
        for key in ("outcome", "verdict", "result", "decision"):
            value = metadata.get(key)
            if isinstance(value, str):
                outcome_text = value.strip().lower()
                if outcome_text in {
                    "fail",
                    "failed",
                    "failure",
                    "evil",
                    "guilty",
                    "loss",
                }:
                    return True
                if outcome_text in {
                    "success",
                    "succeeded",
                    "good",
                    "innocent",
                    "win",
                }:
                    return False
        summary_text = str(outcome.summary or "").strip().lower()
        if any(
            marker in summary_text
            for marker in (" failed", "failure", "eliminated", "guilty")
        ):
            return True
        if any(
            marker in summary_text
            for marker in (" succeeded", "success", "innocent", "cleared")
        ):
            return False
        return _episode_predicate(outcome) == "elimination"

    def _proposal_records(
        self, episodes: Sequence[EpisodeRecord]
    ) -> list[tuple[EpisodeRecord, str, set[str]]]:
        proposals: list[tuple[EpisodeRecord, str, set[str]]] = []
        for episode in episodes:
            predicate = _episode_predicate(episode)
            if predicate not in _PROPOSAL_PREDICATES and not predicate.endswith(
                "_proposal"
            ):
                continue
            actor_id = _episode_actor(episode)
            if not actor_id:
                metadata = episode.metadata or {}
                leader = metadata.get("leader")
                if isinstance(leader, int) and not isinstance(leader, bool):
                    actor_id = f"player_{leader}"
                elif isinstance(leader, str) and leader.strip().isdigit():
                    actor_id = f"player_{int(leader.strip())}"
            if not actor_id:
                continue
            targets = _episode_target_set(
                episode,
                ("selected_targets", "team_ids", "targets", "team", "members", "roster"),
            )
            if not targets:
                continue
            proposals.append((episode, actor_id, targets))
        return proposals

    # -- Flip extraction --------------------------------------------------
    def _flip_records(
        self,
        public_episodes: Sequence[EpisodeRecord],
        chapter_id: str | None,
        names: Mapping[str, str],
    ) -> list[str]:
        scope_key = self._scope_key(chapter_id)

        def label(entity_id: str) -> str:
            return str(names.get(str(entity_id), entity_id))

        def commitments(episode: EpisodeRecord) -> list[Any]:
            return self._commitments_for_episode(episode, scope_key)

        def actions(episode: EpisodeRecord) -> list[ObservedAction]:
            return self._actions_for_episode(episode, scope_key)

        detector = ContradictionDetector(
            commitment_extractor=commitments,
            action_extractor=actions,
            max_step_window=10_000,
        )
        records = detector.detect(public_episodes, ())

        formatted: list[str] = []
        for record in records:
            matched = record.metadata.get("matched_target_ids") or []
            target_ids = matched or sorted(record.target_ids)
            targets = ", ".join(
                label(target) for target in sorted(str(item) for item in target_ids)
            )
            formatted.append(
                f"{label(record.actor_id)} {record.kind} {targets}".strip()
            )
        # A leader who replaces their own roster inside the same phase is a
        # ballot-level bait switch that commitment-vs-action matching cannot see.
        by_leader: dict[str, list[tuple[EpisodeRecord, set[str]]]] = {}
        for episode, actor_id, members in self._proposal_records(public_episodes):
            by_leader.setdefault(actor_id, []).append((episode, members))
        switches: list[str] = []
        for actor_id, proposals in by_leader.items():
            ordered = sorted(
                proposals,
                key=lambda item: (int(item[0].step or 0), int(item[0].seq or 0)),
            )
            for (_, previous), (_, current) in itertools.pairwise(ordered):
                if previous == current:
                    continue
                removed = ", ".join(label(target) for target in sorted(previous - current))
                added = ", ".join(label(target) for target in sorted(current - previous))
                switches.append(
                    f"{label(actor_id)} proposal_switch "
                    f"[{removed or '-'} -> {added or '-'}]".strip()
                )
        return [*formatted, *switches]

    # -- Main entry point -------------------------------------------------
    def summarize_episodes(
        self,
        episodes: Sequence[EpisodeRecord],
        *,
        entity_names: Mapping[str, str] = _EMPTY_ENTITY_NAMES,
        chapter_id: str | None = None,
    ) -> ConsolidationSummary:
        if not episodes:
            raise ValueError("Cannot consolidate an empty sequence of episodes.")
        names: Mapping[str, str] = (
            entity_names if isinstance(entity_names, Mapping) else {}
        )

        def label(entity_id: str) -> str:
            return str(names.get(str(entity_id), entity_id))

        public_episodes = [
            episode for episode in episodes if self._is_public(episode)
        ]
        if not public_episodes:
            raise ValueError("Cannot consolidate episodes without public content.")

        ordered_public = sorted(
            public_episodes,
            key=lambda episode: (int(episode.step or 0), int(episode.seq or 0)),
        )
        outcome = self._outcome_episode(ordered_public)
        outcome_step_seq = (
            (int(outcome.step or 0), int(outcome.seq or 0))
            if outcome is not None
            else None
        )
        discussion = [
            episode for episode in ordered_public if self._is_discussion(episode)
        ]
        if outcome_step_seq is not None:
            discussion = [
                episode
                for episode in discussion
                if (int(episode.step or 0), int(episode.seq or 0))
                <= outcome_step_seq
            ]

        all_acts: list[tuple[EpisodeRecord, SpeechAct]] = []
        for episode in discussion:
            for act in self._speech_acts_for_episode(episode):
                all_acts.append((episode, act))

        target_set = self._outcome_target_ids(outcome)
        advocates: dict[str, set[str]] = {}
        opponents: dict[str, set[str]] = {}
        for _, act in all_acts:
            if not act.actor_id:
                continue
            effective = act.without_self_targets()
            if effective is None:
                continue
            targets = set(effective.targets) & target_set
            if not targets:
                continue
            if effective.kind in _POSITIVE_SPEECH_KINDS:
                advocates.setdefault(act.actor_id, set()).update(targets)
            elif effective.kind in _NEGATIVE_SPEECH_KINDS:
                opponents.setdefault(act.actor_id, set()).update(targets)
        # "Advocated" requires no accusation/exclusion of any resolved member.
        advocate_ids = sorted(
            actor_id for actor_id in advocates if actor_id not in opponents
        )
        opponent_ids = sorted(opponents)

        stance_best: dict[tuple[str, str, str], tuple[float, tuple[int, int, str]]] = {}
        for episode, act in all_acts:
            if act.kind not in {"endorse", "accuse"} or not act.actor_id:
                continue
            effective = act.without_self_targets()
            if effective is None:
                continue
            for target in effective.targets:
                if not target or target == act.actor_id:
                    continue
                key = (act.actor_id, target, act.kind)
                candidate = (
                    float(act.confidence),
                    _episode_coords(episode),
                )
                current = stance_best.get(key)
                if current is None or candidate[0] > current[0]:
                    stance_best[key] = candidate
        stance_rows = sorted(
            stance_best.items(),
            key=lambda item: (-item[1][0], item[1][1], item[0]),
        )[: self.max_stance_pairs]
        stance_texts = [
            f"{label(actor_id)}->{label(target)} {kind} ({confidence:.2f})"
            for (actor_id, target, kind), (confidence, _) in stance_rows
        ]

        proposal_records = self._proposal_records(ordered_public)
        proposal_leaders = list(dict.fromkeys(actor for _, actor, _ in proposal_records))
        rejected_votes = sum(
            1
            for episode in ordered_public
            if _episode_predicate(episode) in {"team_vote", "vote"}
            and (episode.metadata or {}).get("approved") is False
        )

        flip_texts = self._flip_records(ordered_public, chapter_id, names)
        has_speech = bool(all_acts)
        has_structured_action = any(
            _episode_predicate(episode) in _OUTCOME_PREDICATES
            or _episode_predicate(episode) in self.action_predicates
            or any(
                key in (episode.metadata or {}) for key in _STRUCTURED_ACTION_KEYS
            )
            for episode in ordered_public
        )

        if not has_speech and not has_structured_action:
            return HeuristicEpisodeConsolidator(
                max_chars=self.max_chars,
                default_salience=self.base_salience,
                max_participants=self.max_participants,
            ).summarize_episodes(
                ordered_public,
                entity_names=names,
                chapter_id=chapter_id,
            )

        parts: list[str] = []
        if outcome is not None:
            outcome_summary = " ".join(str(outcome.summary or "").split())
            if outcome_summary:
                parts.append(outcome_summary)
        if proposal_records:
            leaders_text = ", ".join(label(actor) for actor in proposal_leaders)
            detail = f"leaders: {leaders_text}" if leaders_text else "leaders: none"
            if rejected_votes:
                detail += f"; rejected: {rejected_votes}"
            parts.append(
                f"Proposal rounds: {len(proposal_records)} ({detail})"
            )
        if advocate_ids:
            parts.append(
                "Advocated: " + ", ".join(label(actor) for actor in advocate_ids)
            )
        if opponent_ids:
            parts.append("Opposed: " + ", ".join(label(actor) for actor in opponent_ids))
        if stance_texts:
            parts.append("Stances: " + "; ".join(stance_texts))
        if flip_texts:
            parts.append("Flips: " + "; ".join(flip_texts[:4]))

        if not parts:
            return HeuristicEpisodeConsolidator(
                max_chars=self.max_chars,
                default_salience=self.base_salience,
                max_participants=self.max_participants,
            ).summarize_episodes(
                ordered_public,
                entity_names=names,
                chapter_id=chapter_id,
            )

        summary_text = " | ".join(parts)
        if chapter_id and str(chapter_id) not in summary_text:
            summary_text = f"[{chapter_id}] {summary_text}"
        if len(summary_text) > self.max_chars:
            summary_text = summary_text[: self.max_chars - 3].rstrip() + "..."

        participant_counts: Counter[str] = Counter()
        for episode in ordered_public:
            for entity_id in episode.participants or {}:
                participant_counts[str(entity_id)] += 1
        for _, act in all_acts:
            if act.actor_id:
                participant_counts[act.actor_id] += 1
            for target in act.targets:
                participant_counts[str(target)] += 1
        for entity_id in target_set:
            participant_counts[str(entity_id)] += 1
        key_participants = tuple(
            entity_id for entity_id, _ in participant_counts.most_common(self.max_participants)
        )
        location_counts = Counter(
            episode.location_id
            for episode in ordered_public
            if episode.location_id is not None
        )
        top_location = location_counts.most_common(1)[0][0] if location_counts else None
        return ConsolidationSummary(
            summary=summary_text,
            salience=(
                self.adverse_salience
                if self._is_adverse(outcome)
                else self.base_salience
            ),
            key_participant_ids=key_participants,
            location_id=top_location,
        )


def build_phase_digest_episode(
    episodes: Sequence[EpisodeRecord],
    *,
    phase_id: str,
    episode_id: str | None = None,
    predicate: str = "phase_digest",
    consolidator: EpisodeConsolidator | None = None,
    entity_names: Mapping[str, str] = _EMPTY_ENTITY_NAMES,
) -> EpisodeInput | None:
    """Builds one non-destructive phase-digest episode, or ``None`` without discussion."""

    action_set = frozenset(DEFAULT_ACTION_PREDICATES)
    private_set = frozenset(DEFAULT_PRIVATE_PREDICATES)
    digest_set = frozenset(DEFAULT_DIGEST_PREDICATES)
    public_discussion = [
        episode
        for episode in episodes
        if _is_discussion_episode(
            episode,
            action_predicates=action_set,
            private_predicates=private_set,
            digest_predicates=digest_set,
        )
    ]
    if not public_discussion:
        return None
    source_ids = [
        str(episode.episode_id)
        for episode in public_discussion
        if str(episode.episode_id or "")
    ]
    witness_lists = [
        [str(item) for item in (episode.witnesses or ()) if str(item)]
        for episode in public_discussion
    ]
    if witness_lists:
        common = set(witness_lists[0])
        for witness_list in witness_lists[1:]:
            common &= set(witness_list)
        witnesses = [item for item in witness_lists[0] if item in common]
    else:
        witnesses = []
    names: Mapping[str, str] = (
        entity_names if isinstance(entity_names, Mapping) else {}
    )
    effective_consolidator: EpisodeConsolidator = (
        consolidator if consolidator is not None else PhaseDigestConsolidator()
    )
    # Never hand private episodes to an arbitrary consolidator: the built-in
    # PhaseDigestConsolidator filters them itself, but custom (including LLM)
    # consolidators would otherwise leak night reveals into the public digest.
    public_episodes = [
        episode
        for episode in episodes
        if _is_public_episode(episode, private_set)
    ]
    summary = effective_consolidator.summarize_episodes(
        public_episodes,
        entity_names=names,
        chapter_id=phase_id,
    )
    summary_text = " ".join(str(summary.summary or "").split())
    if not summary_text:
        summary_text = f"Consolidated phase discussion for {phase_id}."
    eid = episode_id or f"ep_{predicate}_{_slugify(phase_id)}"
    salience = (
        float(summary.salience)
        if summary.salience is not None
        else float(getattr(effective_consolidator, "base_salience", 6.5))
    )
    participants = {
        str(entity_id): "participant"
        for entity_id in (getattr(summary, "key_participant_ids", ()) or ())
        if str(entity_id)
    }
    location_id = getattr(summary, "location_id", None)
    return EpisodeInput(
        episode_id=eid,
        predicate=predicate,
        summary=summary_text,
        participants=participants,
        witnesses=witnesses,
        location_id=location_id,
        salience=salience,
        metadata={
            "kind": predicate,
            "phase_id": phase_id,
            "source_episode_ids": source_ids,
        },
    )


class SocialDeductionAdapter(BasePromptAdapter):
    """Structured prompt adapter for hidden-role, courtroom, and negotiation games.

    The rendered prompt is ordered for prefix-cache reuse:

    1. Focal identity, private state, and static private reveal episodes
       (for example a Step-0 night reveal).
    2. A complete chronological ledger of mechanical action episodes (never
       truncated by ``max_discussion_episodes`` and append-only).
    3. Append-only consolidated phase digests, committed once at each phase
       boundary so they remain in the cacheable prefix.
    4. Volatile per-step blocks: private stance edges, public facade stances
       and contradiction flags, recent unconsolidated public discussion, voice
       anchors, optional tentative plan / board invariants, and finally the
       current-step marker.

    The current step number is deliberately *not* at the top: it changes every
    turn and would invalidate the cached prefix.  It composes cleanly with
    :class:`SituatedPromptAdapter`, which appends its situated subtext /
    response directives after the blocks.
    """

    def __init__(
        self,
        *,
        focal_entity_id: str | None = None,
        action_predicates: Sequence[str] = DEFAULT_ACTION_PREDICATES,
        private_predicates: Sequence[str] = DEFAULT_PRIVATE_PREDICATES,
        max_discussion_episodes: int = 10,
        include_background_edges: bool = False,
        order_episodes_by: EpisodeOrdering = "step",
        deduplicate_voice_against_episodes: bool = True,
        include_tentative_turn_plan: bool = False,
        include_board_invariants: bool = False,
        tentative_turn_plan: str | None = None,
        board_invariants: Sequence[str] | Mapping[str, Any] | str | None = None,
        digest_predicates: Sequence[str] = DEFAULT_DIGEST_PREDICATES,
        include_phase_digests: bool = True,
        max_digest_episodes: int | None = None,
        exclude_consolidated_discussion: bool = True,
    ) -> None:
        self.focal_entity_id = focal_entity_id
        self.action_predicates: frozenset[str] = frozenset(
            str(predicate).strip().lower()
            for predicate in action_predicates
            if str(predicate).strip()
        )
        self.private_predicates: frozenset[str] = frozenset(
            str(predicate).strip().lower()
            for predicate in private_predicates
            if str(predicate).strip()
        )
        self.digest_predicates: frozenset[str] = frozenset(
            str(predicate).strip().lower()
            for predicate in digest_predicates
            if str(predicate).strip()
        )
        self.include_phase_digests: bool = bool(include_phase_digests)
        self.max_digest_episodes: int | None = (
            None if max_digest_episodes is None else max(0, int(max_digest_episodes))
        )
        self.exclude_consolidated_discussion: bool = bool(
            exclude_consolidated_discussion
        )
        self.max_discussion_episodes: int = max(0, int(max_discussion_episodes))
        self.include_background_edges: bool = bool(include_background_edges)
        self.order_episodes_by: EpisodeOrdering = _validate_episode_ordering(
            order_episodes_by
        )
        self.deduplicate_voice_against_episodes: bool = bool(
            deduplicate_voice_against_episodes
        )
        self.include_tentative_turn_plan: bool = bool(include_tentative_turn_plan)
        self.include_board_invariants: bool = bool(include_board_invariants)
        self._default_tentative_turn_plan = tentative_turn_plan
        self._default_board_invariants = board_invariants

    # -- Shared lookup helpers -------------------------------------------
    def _resolve_focal(self, ctx: StepContext) -> str | None:
        if self.focal_entity_id:
            return self.focal_entity_id
        view = ctx.view
        if isinstance(view, POVView) and view.pov_chain:
            return str(view.pov_chain[0])
        return None

    @staticmethod
    def _label(ctx: StepContext, entity_id: str) -> str:
        return ctx.entity_names.get(entity_id, entity_id)

    @staticmethod
    def _is_private_facade(edge: DirectedEdgeRecord) -> bool:
        state = edge.state or {}
        if state.get("public") is False:
            return True
        source = str(state.get("source", "") or "").lower()
        reason = str(getattr(edge, "reason", "") or "").lower()
        return source in _PRIVATE_FACADE_SOURCES or reason == "night_phase_facade"

    def _private_episode_ids(
        self, ctx: StepContext, focal_id: str | None
    ) -> set[str]:
        view = ctx.view if isinstance(ctx.view, POVView) else None
        common_ids = (
            set(view.common_knowledge_episode_ids) if view is not None else set()
        )
        private_ids: set[str] = set()
        for episode in ctx.episodes:
            episode_id = str(episode.episode_id or "")
            predicate = str(episode.predicate or "").lower()
            metadata = episode.metadata or {}
            if predicate in self.private_predicates:
                private_ids.add(episode_id)
                continue
            if bool(metadata.get("private", False)) or str(
                metadata.get("visibility", "")
            ).lower() in {"private", "secret"}:
                private_ids.add(episode_id)
                continue
            if view is not None and episode_id and episode_id not in common_ids:
                witnesses = list(getattr(episode, "witnesses", ()) or ())
                if len(witnesses) < 2:
                    private_ids.add(episode_id)
                    continue
                if focal_id is not None and focal_id not in witnesses:
                    private_ids.add(episode_id)
                    continue
        return private_ids

    @staticmethod
    def _format_edge_state(edge: DirectedEdgeRecord, keys: Sequence[str]) -> str:
        parts: list[str] = []
        for key in keys:
            if key not in (edge.state or {}):
                continue
            value = edge.state[key]
            if isinstance(value, (list, tuple, set, frozenset)):
                parts.append(
                    f"{key}=[{', '.join(str(item) for item in value)}]"
                )
            else:
                parts.append(f"{key}={value}")
        return ", ".join(parts)

    def _episode_line(
        self,
        ctx: StepContext,
        episode: EpisodeRecord,
        *,
        view: POVView | None,
    ) -> str:
        line = f"- [Step {episode.step} | {episode.predicate}] {episode.summary}"
        if view is not None:
            provenance = view.episode_provenance.get(str(episode.episode_id))
            if provenance is not None and not provenance.is_direct_witness:
                if provenance.recap_completeness == "full":
                    qualifier = "fully reported"
                elif provenance.recap_completeness == "partial":
                    qualifier = "partially reported"
                else:
                    qualifier = "reported"
                line += f" ({qualifier} at Step {provenance.formed_at_step})"
        return line

    def _digest_episode_line(
        self,
        ctx: StepContext,
        episode: EpisodeRecord,
        *,
        view: POVView | None,
    ) -> str:
        line = self._episode_line(ctx, episode, view=view)
        if episode.episode_id:
            line += f" [id={episode.episode_id}]"
        return line

    # -- Optional pre-computed plan / board invariants -------------------
    def _focal_entity(self, ctx: StepContext, focal_id: str | None):
        if focal_id is None:
            return None
        for entity in (*ctx.entities, *ctx.related_entities):
            if entity.entity_id == focal_id:
                return entity
        return None

    def _tentative_turn_plan_text(self, ctx: StepContext, focal_id: str | None) -> str | None:
        value: Any = getattr(ctx, "tentative_turn_plan", None)
        if value is None and self._default_tentative_turn_plan is not None:
            value = self._default_tentative_turn_plan
        if value is None:
            focal = self._focal_entity(ctx, focal_id)
            if focal is not None:
                value = (focal.state or {}).get("tentative_turn_plan")
                if value is None:
                    value = (getattr(focal, "private_state", {}) or {}).get(
                        "tentative_turn_plan"
                    )
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            text = "\n".join(str(item) for item in value if str(item).strip())
        elif isinstance(value, Mapping):
            text = "\n".join(
                f"- {key}: {item}" for key, item in value.items()
            )
        else:
            text = str(value)
        return text.strip() or None

    def _board_invariants_list(self, ctx: StepContext, focal_id: str | None) -> list[str]:
        raw: Any = getattr(ctx, "board_invariants", None)
        if not raw and self._default_board_invariants is not None:
            raw = self._default_board_invariants
        if not raw:
            focal = self._focal_entity(ctx, focal_id)
            if focal is not None:
                for key in ("board_invariants", "active_board_invariants"):
                    candidate = (focal.state or {}).get(key)
                    if candidate is None:
                        candidate = (getattr(focal, "private_state", {}) or {}).get(key)
                    if candidate:
                        raw = candidate
                        break
        if not raw:
            return []
        if isinstance(raw, Mapping):
            return [f"{key}: {value}" for key, value in raw.items()]
        if isinstance(raw, str):
            return [raw]
        return [str(item) for item in raw if str(item).strip()]

    # -- Rendering -------------------------------------------------------
    def render(self, ctx: StepContext) -> str:
        focal_id = self._resolve_focal(ctx)
        view = ctx.view if isinstance(ctx.view, POVView) else None
        direct_ck_ids = _direct_common_knowledge_episode_ids(ctx)
        all_edges: list[DirectedEdgeRecord] = list(ctx.active_edges)
        if self.include_background_edges:
            all_edges.extend(ctx.background_edges)
        private_episode_ids = self._private_episode_ids(ctx, focal_id)
        digest_episodes: list[EpisodeRecord] = []
        covered_discussion_ids: set[str] = set()
        if self.include_phase_digests:
            digest_episodes = [
                episode
                for episode in ctx.episodes
                if str(episode.predicate or "").strip().lower()
                in self.digest_predicates
                and str(episode.episode_id or "") not in private_episode_ids
            ]
            digest_episodes.sort(
                key=lambda ep: (ep.step, ep.seq, ep.episode_id)
            )
            if self.max_digest_episodes is not None:
                if self.max_digest_episodes == 0:
                    digest_episodes = []
                else:
                    digest_episodes = digest_episodes[-self.max_digest_episodes :]
            if self.exclude_consolidated_discussion:
                for episode in digest_episodes:
                    covered_discussion_ids.update(
                        str(source_id)
                        for source_id in episode.consolidated_from
                        if str(source_id)
                    )
                    raw_sources = (episode.metadata or {}).get(
                        "source_episode_ids"
                    )
                    if isinstance(raw_sources, (list, tuple, set, frozenset)):
                        covered_discussion_ids.update(
                            str(source_id)
                            for source_id in raw_sources
                            if str(source_id)
                        )

        # Prefix-cache contract: only the stable focal identity and the
        # append-only mechanical ledger are above the volatile per-step blocks.
        # The current-step header belongs at the bottom; putting it first (as
        # this adapter once did) invalidated the cached prefix on every turn.
        lines: list[str] = []

        # 1. Focal identity (static for the episode)
        lines.append("#### Focal Identity & Private Knowledge:")
        focal_entity = next(
            (
                entity
                for entity in (*ctx.entities, *ctx.related_entities)
                if entity.entity_id == focal_id
            ),
            None,
        )
        if focal_entity is not None:
            lines.append(
                f"- Focal: **{focal_entity.canonical_name}** ({focal_entity.entity_id})"
            )
            state_parts = [
                f"{key}={value}"
                for key, value in focal_entity.state.items()
                if value is not None
            ]
            if state_parts:
                lines.append(f"- Observable state: {', '.join(state_parts)}")
            if focal_entity.private_state:
                private_parts = ", ".join(
                    f"{key}={value}"
                    for key, value in focal_entity.private_state.items()
                    if value is not None
                )
                lines.append(
                    "- Private state [PRIVATE — never reveal directly]: "
                    f"{private_parts}"
                )
        elif focal_id is not None:
            lines.append(f"- Focal: **{self._label(ctx, focal_id)}** ({focal_id})")
        else:
            lines.append("- Focal: (not specified)")

        private_episodes = [
            episode
            for episode in ctx.episodes
            if str(episode.episode_id or "") in private_episode_ids
        ]
        private_stance_edges = [
            edge
            for edge in all_edges
            if edge.relation_type == "stance" and edge.source_id == focal_id
        ]

        # 2. Public action, vote & outcome ledger (append-only, never truncated)
        action_episodes = [
            episode
            for episode in ctx.episodes
            if str(episode.predicate or "").lower() in self.action_predicates
            and str(episode.episode_id or "") not in private_episode_ids
        ]
        action_episodes.sort(
            key=lambda ep: (ep.step, ep.seq, ep.episode_id)
        )
        lines.append("\n#### Public Action, Vote & Outcome Ledger:")
        if action_episodes:
            lines.extend(
                self._episode_line(ctx, episode, view=view)
                for episode in action_episodes
            )
        else:
            lines.append("(none)")

        # 2b. Static private reveal episodes (e.g. the Step-0 night phase).
        # They stay above the step marker so they remain in the cached prefix.
        if private_episodes:
            lines.append("\n#### Private Episodes:")
            lines.append("- Private episodes [PRIVATE — never reveal directly]:")
            for episode in sorted(
                private_episodes,
                key=lambda ep: (ep.step, ep.seq, ep.episode_id),
            ):
                lines.append(
                    f"  - [Step {episode.step} | {episode.predicate}] "
                    f"{episode.summary}"
                )

        # 2c. Append-only phase digests. Committed only at phase boundaries,
        # so they stay inside the cacheable prefix throughout an active phase.
        if self.include_phase_digests and digest_episodes:
            lines.append("\n#### Consolidated Phase Digests:")
            lines.extend(
                self._digest_episode_line(ctx, episode, view=view)
                for episode in digest_episodes
            )

        # 3. Volatile per-step context starts below the cacheable prefix.
        banner = _format_nested_pov_banner(
            ctx,
            direct_ck_ids=direct_ck_ids,
            item_plural="turns",
            witness_verb="heard",
        )
        if banner:
            lines.append("")
            lines.extend(banner)

        # The current-step marker opens the volatile tail; it is never above
        # the static identity or the append-only ledger.
        lines.append(f"\n### Social Deduction Context (Step {ctx.step})")

        if private_stance_edges:
            lines.append("\n#### Private Stance Edges:")
            lines.append(
                "- Private stance edges [PRIVATE — never reveal directly]:"
            )
            for edge in private_stance_edges:
                detail = self._format_edge_state(
                    edge, ("suspicion", "confidence", "known_side", "evidence")
                )
                suffix = f": {detail}" if detail else ""
                lines.append(
                    f"  - {self._label(ctx, edge.source_id)} → "
                    f"{self._label(ctx, edge.target_id)}{suffix}"
                )

        # 4. Public stances & credibility
        lines.append("\n#### Public Stances & Credibility:")
        public_facades = [
            edge
            for edge in all_edges
            if edge.relation_type == "facade" and not self._is_private_facade(edge)
        ]
        if public_facades:
            for edge in public_facades:
                detail = self._format_edge_state(
                    edge, ("stated_stance", "confidence", "evidence", "committed_targets")
                )
                suffix = f": {detail}" if detail else ""
                lines.append(
                    f"- {self._label(ctx, edge.source_id)} → "
                    f"{self._label(ctx, edge.target_id)} [facade]{suffix}"
                )
        else:
            lines.append("- Public facade stances: (none)")

        contradiction_edges = [
            edge for edge in all_edges if edge.relation_type == "contradiction"
        ]
        if contradiction_edges:
            lines.append("- Contradiction flags:")
            for edge in contradiction_edges:
                state = edge.state or {}
                count = state.get("count", 0)
                latest_kind = state.get("latest_kind", "unknown")
                summary = state.get("latest_summary") or state.get("summary") or ""
                detail = (
                    f"count={count}, latest_kind={latest_kind}"
                    + (f", summary={summary}" if summary else "")
                )
                lines.append(
                    f"  - {self._label(ctx, edge.target_id)} "
                    f"(observed by {self._label(ctx, edge.source_id)}): {detail}"
                )
        else:
            lines.append("- Contradiction flags: (none)")

        # 5. Recent public discussion (bounded tail)
        discussion_episodes = [
            episode
            for episode in ctx.episodes
            if str(episode.predicate or "").strip().lower()
            not in self.action_predicates
            and str(episode.predicate or "").strip().lower()
            not in self.digest_predicates
            and str(episode.episode_id or "") not in private_episode_ids
            and str(episode.episode_id or "") not in covered_discussion_ids
        ]
        discussion_episodes.sort(
            key=lambda ep: (ep.step, ep.seq, ep.episode_id)
        )
        if self.max_discussion_episodes:
            discussion_episodes = discussion_episodes[-self.max_discussion_episodes :]
        else:
            discussion_episodes = []
        lines.append("\n#### Recent Public Discussion:")
        if discussion_episodes:
            lines.extend(
                self._episode_line(ctx, episode, view=view)
                for episode in discussion_episodes
            )
        else:
            lines.append("(none)")

        # 6. Voice anchors
        voice_exemplars = list(ctx.voice_exemplars)
        if (
            voice_exemplars
            and self.deduplicate_voice_against_episodes
            and ctx.episodes
        ):
            summaries = [
                norm
                for episode in ctx.episodes
                if (norm := _normalize_dedup_text(episode.summary))
            ]
            if summaries:
                voice_exemplars = [
                    exemplar
                    for exemplar in voice_exemplars
                    if not (
                        (norm := _normalize_dedup_text(exemplar.text))
                        and any(norm in summary for summary in summaries)
                    )
                ]
        lines.append("\n#### Voice Anchors:")
        if voice_exemplars:
            for exemplar in voice_exemplars:
                lines.append(
                    f'- {exemplar.speaker_id}: "{exemplar.text}"'
                )
        else:
            lines.append("(none)")

        # 7. Per-turn plan / board material, then the current-step marker.
        if self.include_tentative_turn_plan:
            plan_text = self._tentative_turn_plan_text(ctx, focal_id)
            lines.append("\n#### Pre-Computed Tentative Turn Plan:")
            lines.append(plan_text if plan_text else "(none)")

        if self.include_board_invariants:
            invariants = self._board_invariants_list(ctx, focal_id)
            lines.append("\n#### Active Board Invariants:")
            if invariants:
                lines.extend(f"- {item}" for item in invariants)
            else:
                lines.append("(none)")

        return "\n".join(lines)

    def extraction_instructions(self) -> str:
        return (
            "Analyze the social-deduction turn and emit a strict StepDelta JSON diff "
            "that keeps private beliefs, public claims, mechanical actions, and detected "
            "contradictions separate:\n"
            "1. **Private stance edges (`relation_type='stance'`)**: source = focal "
            "participant, target = referenced player, state `suspicion`/`confidence`/"
            "`known_side`/`evidence`. These are private (chain-scoped) beliefs and must "
            "never be rendered as public claims.\n"
            "2. **Public facade edges (`relation_type='facade'`)**: source = speaker, "
            "target = referenced participant, state `stated_stance` in [-1, 1], "
            "`confidence`, `evidence`, and optional `committed_targets` (a list of player "
            "indices, or a list of lists when the speaker states a disjunction such as "
            "`[1, 3] or [1, 4]`). Facade edges describe public speech only.\n"
            "3. **Contradiction observations (`relation_type='contradiction'`)**: source "
            "= focal observer, target = acting participant, state `count`, "
            "`cumulative_severity`, `latest_kind`, and concise `evidence` summaries when "
            "a public commitment conflicts with a later action or public stance reversal.\n"
            "4. **Mechanical actions (`team_proposal`, `team_vote`, `quest_outcome`, or "
            "domain equivalents)**: emit them verbatim with the acting participant, team, "
            "votes, leader, and outcome metadata. These ledger episodes are never omitted.\n"
            "5. **Closed-POV witnessing**: list only participants who physically/observably "
            "witnessed the turn in `participants`/`witnesses`; keep night knowledge, "
            "secret reveals, and private messages chain-scoped via epistemic updates so "
            "they are never leaked into public history."
        )


__all__ = [
    "DEFAULT_ACTION_PREDICATES",
    "DEFAULT_DIGEST_PREDICATES",
    "DEFAULT_PRIVATE_PREDICATES",
    "PhaseDigestConsolidator",
    "SocialDeductionAdapter",
    "build_phase_digest_episode",
]
