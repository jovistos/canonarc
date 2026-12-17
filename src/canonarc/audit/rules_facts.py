"""Deterministic board/slot and public-ledger fact checks (Layer 3).

:class:`StateAndLedgerFactRule` catches three classes of pre-broadcast
hallucination without an LLM call:

* references to a non-existent active team seat (``team_size == 2`` but the
  draft says "the third seat");
* asserted public action history that contradicts the committed public ledger
  (for example "Player 1 rejected Mission 1" when the public ballot records
  Player 1 as an approver); and
* absolute "proved clean" claims when hidden passes make a clean outcome
  non-deductive.

The rule is domain-general.  Board constraints may be passed explicitly via
``active_constraints`` or attached to entity/board metadata in the audit
context.  Public ledger episodes are read from ``AuditContext`` using the
standard ``team_vote``, ``team_proposal``, and ``quest_outcome`` metadata.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from ..analysis.speech_acts import (
    CanonicalSpeechActParser,
    SpeechAct,
    normalize_action_name,
    normalize_scope_ref,
)
from ..models import EpisodeRecord, POVView
from .models import AuditContext, AuditIssue, AuditSeverity

_PUBLIC_ACTION_PREDICATES: frozenset[str] = frozenset(
    {
        "team_vote",
        "vote",
        "ballot",
        "team_ballot",
        "team_proposal",
        "proposal",
        "quest_outcome",
        "quest",
        "mission_outcome",
    }
)
_VOTE_PREDICATES: frozenset[str] = frozenset({"team_vote", "vote", "ballot", "team_ballot"})
_PROPOSAL_PREDICATES: frozenset[str] = frozenset({"team_proposal", "proposal"})
_OUTCOME_PREDICATES: frozenset[str] = frozenset({"quest_outcome", "quest", "mission_outcome"})

_CONSTRAINT_KEYS: tuple[str, ...] = (
    "team_size",
    "max_team_size",
    "roster_size",
    "team_cardinality",
    "max_roster_size",
    "allow_hidden_pass",
    "hidden_pass",
)

_ORDINAL_WORDS: dict[str, int] = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}
_ORDINAL_SEAT_RE = re.compile(
    r"\b(?:the\s+)?(?P<ordinal>first|second|third|fourth|fifth|sixth|seventh|"
    r"eighth|ninth|tenth)\s+(?:seat|slot|spot|place|position|member)\b",
    re.IGNORECASE,
)
_NUMERIC_SEAT_RE = re.compile(
    r"\b(?:seat|slot|spot|place|position)\s*#?\s*(?P<number>\d+)\b",
    re.IGNORECASE,
)
_SUFFIX_SEAT_RE = re.compile(
    r"\b(?P<number>\d+)(?:st|nd|rd|th)\s+(?:seat|slot|spot|place|position|member)\b",
    re.IGNORECASE,
)
_APPROVERS_KEYS: tuple[str, ...] = (
    "approvers",
    "approve_voters",
    "yes_voters",
    "supporters",
)
_REJECTERS_KEYS: tuple[str, ...] = (
    "rejecters",
    "reject_voters",
    "no_voters",
    "opponents",
)
_FAILED_MEMBER_KEYS: tuple[str, ...] = (
    "failed_members",
    "failed_players",
    "saboteurs",
    "failers",
    "failed_ids",
)

# Deterministic rewrites for non-deductive clearance claims.  They mirror the
# narrow claim patterns in CanonicalSpeechActParser so a softened draft no
# longer parses as a ``claim_proven_clean`` act.
_CLEARANCE_TARGET_PATTERN = (
    r"(?:\[[^\]]*\]|(?:players?|p)\s*[_#-]?\s*\d+|\d+)"
    r"(?:\s*(?:,\s*(?:and|or)\b|,|\band\b|\bor\b|/|&)\s*"
    r"(?:\[[^\]]*\]|(?:players?|p)\s*[_#-]?\s*\d+|\d+))*"
)
_CLEARANCE_PROOF_RE = re.compile(
    rf"\b(?P<verb>proved|proven|proves|prove|confirmed|confirms|confirm)\b"
    rf"(?P<between>\s+(?:that\s+)?{_CLEARANCE_TARGET_PATTERN})"
    rf"(?:\s+(?:is|are|was|were|'s|'re))?\s+"
    rf"(?:clean|good|loyal|innocent)\b",
    re.IGNORECASE,
)
_CLEARANCE_ADJECTIVAL_RE = re.compile(
    rf"(?P<target>{_CLEARANCE_TARGET_PATTERN})\s+"
    rf"(?P<aux>is|are|was|were|has|have|had|'s|'re)\s+"
    rf"(?:been\s+)?(?:proven|confirmed)\s+"
    rf"(?:clean|good|loyal|innocent)\b",
    re.IGNORECASE,
)
_CLEARANCE_PASSIVE_RE = re.compile(
    rf"(?P<target>{_CLEARANCE_TARGET_PATTERN})\s+"
    rf"(?P<aux>is|are|was|were|has|have|had|'s|'re)\s+"
    rf"(?:been\s+)?cleared\b",
    re.IGNORECASE,
)
_CLEARANCE_ACTIVE_RE = re.compile(
    rf"\b(?:already\s+)?(?P<verb>cleared|clears|clear)\s+"
    rf"(?P<target>{_CLEARANCE_TARGET_PATTERN})",
    re.IGNORECASE,
)
_CLEARANCE_PROVEN_NOUN_RE = re.compile(
    r"\bproven[-\s]+(?:clean\s+)?"
    r"(?P<noun>pair|team|trio|core|pool|group|name|hand|player|players|seat|seats|set|bloc)\b",
    re.IGNORECASE,
)
_CLEARANCE_PROVEN_TARGET_RE = re.compile(
    r"\bproven\s+(?P<target>\[[^\]]*\]|(?:players?|p)\s*[_#-]?\s*\d+)\b",
    re.IGNORECASE,
)
_CLEARANCE_PROVEN_CLEAN_RE = re.compile(r"\bproven[-\s]+clean\b", re.IGNORECASE)


def _vote_approval(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        number = int(value)
        if number in (0, 1):
            return bool(number)
        return None
    text = str(value).strip().lower()
    if text in {"1", "yes", "y", "true", "approve", "approved", "support", "accepted"}:
        return True
    if text in {"0", "no", "n", "false", "reject", "rejected", "oppose", "denied"}:
        return False
    return None


def _scope_compare_key(value: Any) -> tuple[str, str] | None:
    normalized = normalize_scope_ref(value)
    if not normalized:
        return None
    match = re.fullmatch(
        r"(?P<prefix>mission|quest|round|stage|phase|step|game|m|q|r)_?([a-z0-9]+)",
        normalized,
    )
    if not match:
        return normalized, ""
    prefix = match.group("prefix")
    family = {
        "mission": "mission",
        "quest": "mission",
        "m": "mission",
        "q": "mission",
        "round": "round",
        "r": "round",
    }.get(prefix, prefix)
    return family, match.group(2)


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _scope_from_metadata(metadata: Mapping[str, Any]) -> str | None:
    if metadata.get("scope_ref") is not None:
        return normalize_scope_ref(metadata.get("scope_ref"))
    for key, prefix in (
        ("mission_id", "mission"),
        ("mission", "mission"),
        ("quest_id", "quest"),
        ("quest", "quest"),
        ("round_id", "round"),
        ("round_index", "round"),
    ):
        raw = metadata.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        text = str(raw).strip()
        if not text:
            continue
        if text.lower().startswith(("mission", "quest", "round", "stage", "phase", "step", "game")):
            return normalize_scope_ref(text)
        if text.isdigit():
            return normalize_scope_ref(f"{prefix}_{text}")
        return normalize_scope_ref(text)
    return None


class StateAndLedgerFactRule:
    """Audits board slot invariants and public action-history claims."""

    name: str = "state_and_ledger_fact"
    required_tiers: frozenset[int] = frozenset({1, 2, 6})

    def __init__(
        self,
        *,
        active_constraints: Mapping[str, Any] | None = None,
        allow_hidden_pass: bool = False,
        speaker_entity_id: str | None = None,
        speech_act_parser: CanonicalSpeechActParser | None = None,
        public_action_predicates: Collection[str] = _PUBLIC_ACTION_PREDICATES,
        min_public_witnesses: int = 2,
        severity: AuditSeverity = "error",
        slot_severity: AuditSeverity | None = None,
        action_severity: AuditSeverity | None = None,
        clearance_severity: AuditSeverity | None = None,
        required_tiers: Collection[int] = (1, 2, 6),
    ) -> None:
        self.active_constraints = dict(active_constraints or {})
        self.allow_hidden_pass = bool(allow_hidden_pass)
        self.speaker_entity_id = speaker_entity_id
        self.speech_act_parser = speech_act_parser or CanonicalSpeechActParser()
        self.public_action_predicates = frozenset(str(predicate).lower() for predicate in public_action_predicates)
        self.min_public_witnesses = max(1, int(min_public_witnesses))
        self.severity = severity
        self.slot_severity = slot_severity or severity
        self.action_severity = action_severity or severity
        self.clearance_severity = clearance_severity or severity
        self.required_tiers = frozenset(int(tier) for tier in required_tiers)

    # -- Context helpers ---------------------------------------------------
    def _resolve_speaker(self, ctx: AuditContext) -> str:
        if self.speaker_entity_id:
            return self.speaker_entity_id
        view = ctx.view
        if isinstance(view, POVView) and view.pov_chain:
            return str(view.pov_chain[0])
        return ""

    @staticmethod
    def _dedupe_episodes(*pools: Sequence[EpisodeRecord]) -> list[EpisodeRecord]:
        seen: set[int] = set()
        result: list[EpisodeRecord] = []
        for pool in pools:
            for episode in pool or ():
                key = id(episode)
                if key in seen:
                    continue
                seen.add(key)
                result.append(episode)
        return result

    def _public_episodes(self, ctx: AuditContext) -> list[EpisodeRecord]:
        common_ids = frozenset(ctx.view.common_knowledge_episode_ids) if isinstance(ctx.view, POVView) else frozenset()
        episodes: list[EpisodeRecord] = []
        for episode in self._dedupe_episodes(ctx.episodes, ctx.all_episodes):
            episode_id = str(getattr(episode, "episode_id", "") or "")
            witness_count = len(getattr(episode, "witnesses", ()) or ())
            if common_ids:
                if (episode_id and episode_id in common_ids) or (witness_count >= self.min_public_witnesses):
                    episodes.append(episode)
                continue
            predicate = str(getattr(episode, "predicate", "") or "").lower()
            metadata = getattr(episode, "metadata", {}) or {}
            if predicate in self.public_action_predicates and metadata.get("public", True) is not False:
                episodes.append(episode)
                continue
            if witness_count >= self.min_public_witnesses:
                episodes.append(episode)
        return episodes

    def _absorb_constraints(self, constraints: dict[str, Any], source: Any, *, depth: int = 0) -> None:
        if not isinstance(source, Mapping) or depth > 3:
            return
        nested = source.get("active_constraints")
        if isinstance(nested, Mapping):
            constraints.update(nested)
        for key in (
            "board_metadata",
            "board",
            "game_state",
            "rules",
            "game_rules",
            "metadata",
            "state",
        ):
            nested_source = source.get(key)
            if nested_source is not None and isinstance(nested_source, Mapping):
                self._absorb_constraints(constraints, nested_source, depth=depth + 1)
        for key in _CONSTRAINT_KEYS:
            if key in source:
                constraints[key] = source[key]

    def _active_constraints(self, ctx: AuditContext) -> dict[str, Any]:
        constraints = dict(self.active_constraints)
        for entity in (*ctx.entities, *ctx.new_entities):
            self._absorb_constraints(constraints, getattr(entity, "state", None))
            self._absorb_constraints(constraints, getattr(entity, "base_attributes", None))
        for episode in self._dedupe_episodes(ctx.episodes, ctx.all_episodes):
            self._absorb_constraints(constraints, getattr(episode, "metadata", None))
        return constraints

    @staticmethod
    def _team_size(constraints: Mapping[str, Any]) -> int | None:
        for key in (
            "team_size",
            "max_team_size",
            "roster_size",
            "team_cardinality",
            "max_roster_size",
        ):
            if key not in constraints or constraints[key] is None:
                continue
            try:
                size = int(constraints[key])
            except (TypeError, ValueError):
                continue
            if size > 0:
                return size
        return None

    @staticmethod
    def _coerce_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _allow_hidden_pass(self, constraints: Mapping[str, Any]) -> bool:
        if "allow_hidden_pass" in constraints and constraints["allow_hidden_pass"] is not None:
            return self._coerce_bool(constraints["allow_hidden_pass"])
        if "hidden_pass" in constraints and constraints["hidden_pass"] is not None:
            return self._coerce_bool(constraints["hidden_pass"])
        return self.allow_hidden_pass

    def _speech_acts(self, ctx: AuditContext) -> list[SpeechAct]:
        text = ctx.target_text or ""
        provided = tuple(getattr(ctx, "speech_acts", ()) or ())
        if not text.strip() and not provided:
            return []
        if provided:
            return self.speech_act_parser.parse(
                text,
                actor_id=self._resolve_speaker(ctx),
                structured_acts=list(provided),
            )
        return self.speech_act_parser.parse(
            text,
            actor_id=self._resolve_speaker(ctx),
        )

    @staticmethod
    def _display_name(ctx: AuditContext, entity_id: str) -> str:
        for entity in ctx.entities:
            if getattr(entity, "entity_id", "") == entity_id:
                name = str(getattr(entity, "canonical_name", "") or "").strip()
                if name:
                    return name
        return entity_id

    # -- Active cardinality / slot invariant ------------------------------
    def _slot_issues(
        self,
        ctx: AuditContext,
        text: str,
        *,
        team_size: int,
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
        seen: set[tuple[str, int]] = set()
        matches: list[tuple[str, int, re.Match[str]]] = []
        for match in _ORDINAL_SEAT_RE.finditer(text):
            value = _ORDINAL_WORDS.get(match.group("ordinal").lower(), 0)
            if value:
                matches.append((match.group(0).strip(), value, match))
        for pattern in (_NUMERIC_SEAT_RE, _SUFFIX_SEAT_RE):
            for match in pattern.finditer(text):
                try:
                    value = int(match.group("number"))
                except (TypeError, ValueError):
                    continue
                matches.append((match.group(0).strip(), value, match))
        for label, value, match in matches:
            if value <= 0 or value <= team_size:
                continue
            key = (label, value)
            if key in seen:
                continue
            seen.add(key)
            snippet = text[max(0, match.start() - 40) : match.end() + 40]
            issues.append(
                AuditIssue(
                    code="nonexistent_team_slot",
                    rule_name=self.name,
                    severity=self.slot_severity,
                    step=ctx.step,
                    timeline_id=ctx.timeline_id,
                    message=(f"Draft references {label!r}, but the active team has only {team_size} seat(s)."),
                    subject_key=f"facts:slot:{label}",
                    evidence={
                        "team_size": team_size,
                        "slot_label": label,
                        "slot_number": value,
                        "clause": snippet.strip(),
                    },
                    suggestion=(
                        f"There are only {team_size} team seats. Refer to seat "
                        f"{team_size} or lower, or remove the reference to "
                        f"{label!r}."
                    ),
                )
            )
        return issues

    def _roster_size_issues(
        self,
        ctx: AuditContext,
        acts: Sequence[SpeechAct],
        *,
        team_size: int,
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
        seen: set[tuple[str, ...]] = set()
        for act in acts:
            if act.kind != "intend_include":
                continue
            for candidate in act.candidate_target_sets:
                if len(candidate) <= team_size or candidate in seen:
                    continue
                seen.add(candidate)
                display = ", ".join(self._display_name(ctx, target) for target in candidate)
                issues.append(
                    AuditIssue(
                        code="roster_exceeds_team_size",
                        rule_name=self.name,
                        severity=self.slot_severity,
                        step=ctx.step,
                        timeline_id=ctx.timeline_id,
                        message=(
                            f"Draft proposes a roster of {len(candidate)} players "
                            f"({display}), but the active team size is {team_size}."
                        ),
                        subject_key="facts:roster:" + ",".join(candidate),
                        entity_ids=list(candidate),
                        evidence={
                            "team_size": team_size,
                            "roster": list(candidate),
                            "act": act.to_dict(),
                        },
                        suggestion=(
                            f"Trim the proposed roster to at most {team_size} "
                            f"players and repeat only the seats you intend to fill."
                        ),
                    )
                )
        return issues

    # -- Public action ledger ---------------------------------------------
    def _action_ledger(self, ctx: AuditContext) -> dict[tuple[str, str], dict[str, set[str]]]:
        parser = self.speech_act_parser
        ledger: dict[tuple[str, str], dict[str, set[str]]] = {}

        def add(scope_ref: str | None, actor: str | None, action: str | None) -> None:
            if not scope_ref or not actor or not action:
                return
            key = _scope_compare_key(scope_ref)
            if key is None:
                return
            ledger.setdefault(key, {}).setdefault(actor, set()).add(action)

        for episode in self._public_episodes(ctx):
            predicate = str(getattr(episode, "predicate", "") or "").lower()
            metadata = getattr(episode, "metadata", {}) or {}
            scope_ref = _scope_from_metadata(metadata)
            if predicate in _VOTE_PREDICATES:
                votes = metadata.get("votes")
                if isinstance(votes, Mapping):
                    for raw_actor, raw_vote in votes.items():
                        approval = _vote_approval(raw_vote)
                        actor = parser.resolve_target(raw_actor)
                        if approval is not None and actor:
                            add(scope_ref, actor, "approve" if approval else "reject")
                elif isinstance(votes, (list, tuple)):
                    for index, raw_vote in enumerate(votes):
                        approval = _vote_approval(raw_vote)
                        if approval is None:
                            continue
                        actor = parser.resolve_index(index)
                        add(scope_ref, actor, "approve" if approval else "reject")
                for key in _APPROVERS_KEYS:
                    raw = metadata.get(key)
                    if isinstance(raw, (list, tuple, set, frozenset)):
                        for value in raw:
                            actor = parser.resolve_target(value)
                            add(scope_ref, actor, "approve")
                for key in _REJECTERS_KEYS:
                    raw = metadata.get(key)
                    if isinstance(raw, (list, tuple, set, frozenset)):
                        for value in raw:
                            actor = parser.resolve_target(value)
                            add(scope_ref, actor, "reject")
            if predicate in _PROPOSAL_PREDICATES:
                leader = metadata.get("leader") if metadata.get("leader") is not None else metadata.get("proposer")
                actor = parser.resolve_target(leader)
                add(scope_ref, actor, "propose")
            if predicate in _OUTCOME_PREDICATES:
                for key in _FAILED_MEMBER_KEYS:
                    raw = metadata.get(key)
                    if isinstance(raw, (list, tuple, set, frozenset)):
                        for value in raw:
                            actor = parser.resolve_target(value)
                            add(scope_ref, actor, "fail")
            for key in ("action_records", "action_history", "actions"):
                records = metadata.get(key)
                if not isinstance(records, (list, tuple)):
                    continue
                for record in records:
                    if not isinstance(record, Mapping):
                        continue
                    actor = parser.resolve_target(record.get("actor") or record.get("actor_id"))
                    action = normalize_action_name(record.get("action") or record.get("kind"))
                    add(
                        _scope_from_metadata(record) or scope_ref,
                        actor,
                        action,
                    )
        return ledger

    def _action_history_issues(
        self,
        ctx: AuditContext,
        acts: Sequence[SpeechAct],
        *,
        ledger: Mapping[tuple[str, str], Mapping[str, set[str]]],
    ) -> list[AuditIssue]:
        issues: list[AuditIssue] = []
        seen: set[tuple[str, str, str]] = set()
        for act in acts:
            if act.kind != "claim_action_history":
                continue
            actor = act.claimed_actor_id
            action = act.action
            scope_key = _scope_compare_key(act.scope_ref)
            if not actor or not action or scope_key is None:
                continue
            recorded = ledger.get(scope_key, {}).get(actor)
            if not recorded or action in recorded:
                continue
            key = (actor, action, act.scope_ref or "")
            if key in seen:
                continue
            seen.add(key)
            recorded_text = ", ".join(sorted(recorded))
            display = self._display_name(ctx, actor)
            issues.append(
                AuditIssue(
                    code="action_history_mismatch",
                    rule_name=self.name,
                    severity=self.action_severity,
                    step=ctx.step,
                    timeline_id=ctx.timeline_id,
                    message=(
                        f"Draft claims {display} {action!r} on "
                        f"{act.scope_ref}, but the public ledger records "
                        f"{recorded_text!r} for that player and scope."
                    ),
                    subject_key=f"facts:action:{actor}:{act.scope_ref}:{action}",
                    entity_ids=[actor],
                    evidence={
                        "claimed_actor_id": actor,
                        "claimed_action": action,
                        "scope_ref": act.scope_ref,
                        "recorded_actions": sorted(recorded),
                        "act": act.to_dict(),
                    },
                    suggestion=(
                        f"The public ledger records {display} as {recorded_text} "
                        f"on {act.scope_ref}. Correct the claim or cite only the "
                        "recorded action."
                    ),
                )
            )
        return issues

    # -- Absolute clearance claim guard -----------------------------------
    @staticmethod
    def soften_non_deductive_clearance(
        text: str, *, allow_hidden_pass: bool = True
    ) -> str:
        """Deterministically rewrites absolute clearance claims as provisional.

        With hidden passes a clean quest outcome does not prove any individual
        player Good.  Rewriting the draft before the firewall turns these
        hallucinations into accurate outcome statements at zero LLM cost.  The
        method is intentionally lexical and narrow: it only touches explicit
        deductive clearance assertions, leaving ordinary discussion intact.
        """

        if not allow_hidden_pass or not text:
            return text

        def _proof_replacement(match: re.Match[str]) -> str:
            verb = match.group("verb").lower()
            between = match.group("between")
            between = re.sub(
                r"\s+(?:is|are|was|were|'s|'re)\s*$", "", between.rstrip()
            )
            if verb.startswith("confirm"):
                replacement = {
                    "confirmed": "supported",
                    "confirms": "supports",
                    "confirm": "support",
                }[verb]
                return f"{replacement}{between} looking clean so far"
            replacement = {
                "proved": "showed",
                "proven": "shown",
                "proves": "shows",
                "prove": "show",
            }[verb]
            return f"{replacement}{between} delivered a clean result"

        def _adjectival_replacement(match: re.Match[str]) -> str:
            target = match.group("target")
            aux = match.group("aux").lower()
            if aux in {"is", "was", "'s"}:
                return f"{target} looks clean so far"
            return f"{target} look clean so far"

        def _passive_replacement(match: re.Match[str]) -> str:
            target = match.group("target")
            aux = match.group("aux").lower()
            if aux in {"is", "was", "'s"}:
                verb = "has"
            elif aux in {"are", "were", "'re"}:
                verb = "have"
            else:
                verb = aux
            return f"{target} {verb} a clean track record so far"

        def _active_replacement(match: re.Match[str]) -> str:
            verb = match.group("verb").lower()
            replacement = {
                "cleared": "gave",
                "clears": "gives",
                "clear": "gives",
            }[verb]
            return f"{replacement} {match.group('target')} a clean track record"

        def _proven_noun_replacement(match: re.Match[str]) -> str:
            return f"clean-so-far {match.group('noun')}"

        def _proven_target_replacement(match: re.Match[str]) -> str:
            return f"clean-so-far {match.group('target')}"

        softened = _CLEARANCE_PROOF_RE.sub(_proof_replacement, text)
        softened = _CLEARANCE_ADJECTIVAL_RE.sub(
            _adjectival_replacement, softened
        )
        softened = _CLEARANCE_PASSIVE_RE.sub(_passive_replacement, softened)
        softened = _CLEARANCE_ACTIVE_RE.sub(_active_replacement, softened)
        softened = _CLEARANCE_PROVEN_NOUN_RE.sub(
            _proven_noun_replacement, softened
        )
        softened = _CLEARANCE_PROVEN_TARGET_RE.sub(
            _proven_target_replacement, softened
        )
        softened = _CLEARANCE_PROVEN_CLEAN_RE.sub("clean-so-far", softened)
        return softened

    def _clearance_issues(
        self,
        ctx: AuditContext,
        acts: Sequence[SpeechAct],
        *,
        allow_hidden_pass: bool,
    ) -> list[AuditIssue]:
        if not allow_hidden_pass:
            return []
        issues: list[AuditIssue] = []
        seen: set[tuple[str, ...]] = set()
        for act in acts:
            if act.kind != "claim_proven_clean":
                continue
            key = (act.scope_ref or "",) + (act.candidate_target_sets[0] if act.candidate_target_sets else ())
            if key in seen:
                continue
            seen.add(key)
            target_ids = list(act.targets)
            display = ", ".join(self._display_name(ctx, target) for target in target_ids) or "the team"
            scope_text = act.scope_ref or "the public outcome"
            issues.append(
                AuditIssue(
                    code="absolute_clearance_claim",
                    rule_name=self.name,
                    severity=self.clearance_severity,
                    step=ctx.step,
                    timeline_id=ctx.timeline_id,
                    message=(
                        f"Draft claims {scope_text} proved {display} clean, but "
                        "with hidden passes a clean outcome is not deductive."
                    ),
                    subject_key=("facts:clearance:" + (act.scope_ref or "outcome") + ":" + ",".join(target_ids)),
                    entity_ids=target_ids,
                    evidence={
                        "scope_ref": act.scope_ref,
                        "targets": target_ids,
                        "allow_hidden_pass": True,
                        "act": act.to_dict(),
                    },
                    suggestion=(
                        f"Replace the absolute claim with the observable outcome "
                        f"(for example that {scope_text} succeeded) and do not "
                        "clear individual players while hidden passes are allowed."
                    ),
                )
            )
        return issues

    # -- Rule entry point -------------------------------------------------
    def check(self, ctx: AuditContext) -> Sequence[AuditIssue]:
        text = ctx.target_text or ""
        if not text.strip():
            return []
        constraints = self._active_constraints(ctx)
        team_size = self._team_size(constraints)
        acts = self._speech_acts(ctx)
        issues: list[AuditIssue] = []
        if team_size is not None:
            issues.extend(self._slot_issues(ctx, text, team_size=team_size))
            issues.extend(self._roster_size_issues(ctx, acts, team_size=team_size))
        if acts:
            ledger = self._action_ledger(ctx)
            issues.extend(self._action_history_issues(ctx, acts, ledger=ledger))
            issues.extend(
                self._clearance_issues(
                    ctx,
                    acts,
                    allow_hidden_pass=self._allow_hidden_pass(constraints),
                )
            )
        return issues


__all__ = ["StateAndLedgerFactRule"]
