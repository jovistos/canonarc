"""Opt-in epistemic plausibility audit rules (Layer 3).

These deterministic, zero-LLM rules inspect a candidate public draft for
knowledge the focal speaker could not plausibly have grounded in shared public
evidence.  They are deliberately domain-general (mysteries, espionage,
secret-keeper dialogue, social-deduction games, ...) and operate on the graph
and episode snapshot forwarded onto :class:`AuditContext` by
:func:`canonarc.audit.runner.run_audit_draft`.

Nothing in this module mutates storage, accesses the SQLite store, or changes
the default audit-rule suite.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

import numpy as np

from ..analysis.inference import DualEpistemicSpace, JointAssignmentSpace
from ..analysis.speech_acts import CanonicalSpeechActParser, SpeechAct
from ..models import DirectedEdgeRecord, EpisodeRecord, POVView
from .models import AuditContext, AuditIssue, AuditSeverity

# ---------------------------------------------------------------------------
# Lexical helpers
# ---------------------------------------------------------------------------

_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?;])\s+|\n+|\s+(?:but|however|although|though)\s+",
    re.IGNORECASE,
)

_NEGATION_WORDS = frozenset(
    {
        "not",
        "never",
        "no",
        "none",
        "nothing",
        "nobody",
        "neither",
        "nor",
        "don't",
        "doesn't",
        "didn't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "won't",
        "wouldn't",
        "can't",
        "cannot",
        "couldn't",
        "shouldn't",
        "hasn't",
        "haven't",
        "hadn't",
        "ain't",
    }
)

_NEGATIVE_CUE_RE = re.compile(
    r"\b(?:suspect(?:s|ed|ing)?|suspicious(?:ly)?|suspicion|evil|liar(?:s)?|"
    r"lying|lied|guilty|betray(?:s|ed|al|ing)?|untrustworthy|untrusted|"
    r"distrust(?:s|ed|ing)?|dangerous|assassin|minion|mordred|morgana|oberon|"
    r"traitor(?:s)?|sabotag(?:e|es|ed|ing)|deceit(?:ful)?|deceiv(?:e|es|ed|ing)|"
    r"deception|blackmail(?:s|ed|ing)?|murder(?:s|ed|er|ing)?|thief|thieves|"
    r"theft|culprit|accomplice|blame(?:s|d|ing)?|accus(?:e|es|ed|ing)|"
    r"bad|wrong|corrupt(?:ion)?|hostile|threat(?:ening)?|"
    r"(?:don't|do\s+not|doesn't|does\s+not|didn't|did\s+not|won't|will\s+not|"
    r"never|can't|cannot|couldn't|shouldn't)\s+trust(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)

_ENDORSEMENT_CUE_RE = re.compile(
    r"\b(?:trust(?:s|ed|ing)?|trustworthy|good|loyal|servant|safe|reliable|"
    r"approve(?:s|d|ing)?|support(?:s|ed|ing)?|clean|solid|stable|stability|"
    r"leaning\s+(?:towards?|to)|prefer(?:s|red|ring)?|endorse(?:s|d|ing)?|"
    r"recommend(?:s|ed|ing)?|team\s+(?:of|with)|propos(?:e|es|ed|ing|al)|"
    r"consider(?:s|ed|ing)?|put(?:s|ting)?|tak(?:e|es|ing)|"
    r"seat(?:s|ed|ing)?|pick(?:s|ed|ing)?|pair(?:s|ed|ing)?|"
    r"run(?:s|ning)?\s+with|go(?:es|ing)?\s+with|bring(?:s|ing)?|"
    r"vouch(?:es|ed|ing)?|in\s+favor|vote\s+yes|favor(?:s|ed|ing)?|"
    r"include(?:s|d|ing)?|roster|team|lineup|quest|mission|"
    r"worth\s+(?:trusting|keeping))\b",
    re.IGNORECASE,
)

_QUESTION_START_RE = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|can|could|would|should|will|"
    r"who|what|why|how|where|when|which|has|have)\b",
    re.IGNORECASE,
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
    }
)

_INCRIMINATING_METADATA_KEYS: tuple[str, ...] = (
    "incriminating_entity_ids",
    "suspected_entity_ids",
    "negative_entity_ids",
    "guilty_entity_ids",
    "culprit_entity_id",
    "attacker_entity_id",
    "saboteur_entity_id",
)

_NEGATIVE_PARTICIPANT_ROLES = frozenset(
    {
        "culprit",
        "attacker",
        "betrayer",
        "saboteur",
        "thief",
        "murderer",
        "liar",
        "conspirator",
    }
)

# Roles that merely observe or suffer an episode are not incriminated by a
# negative predicate such as "theft" or "betrayal".
_NON_CULPRIT_PARTICIPANT_ROLES = frozenset(
    {
        "victim",
        "witness",
        "bystander",
        "observer",
        "informant",
        "reporter",
        "target",
        "rescuer",
        "helper",
        "savior",
        "survivor",
        "accuser",
    }
)

# Metadata keys that record observers/victims rather than suspects.
_NON_INCRIMINATING_METADATA_KEYS = frozenset(
    {
        "victims",
        "victim_ids",
        "witnesses",
        "observers",
        "bystanders",
        "reporters",
        "informants",
        "rescuers",
        "helpers",
    }
)

_SECRET_METADATA_KEYS: tuple[str, ...] = (
    "forbidden_public_terms",
    "protected_terms",
    "secret_tokens",
    "secret_terms",
    "leak_terms",
)


def _float(value: Any, default: float = 0.5) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _literal_pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(
        r"(?<![\w])" + re.escape(phrase.strip()) + r"(?![\w])",
        re.IGNORECASE,
    )


def _compile_pattern(pattern: re.Pattern[str] | str) -> re.Pattern[str]:
    if isinstance(pattern, re.Pattern):
        return pattern
    return re.compile(str(pattern), re.IGNORECASE)


def _split_clauses(text: str) -> list[str]:
    if not text:
        return []
    return [part.strip() for part in _CLAUSE_SPLIT_RE.split(text) if part and part.strip()]


def _is_question(clause: str) -> bool:
    stripped = clause.strip()
    if "?" in stripped:
        return True
    return bool(_QUESTION_START_RE.match(stripped))


def _cue_is_negated(clause: str, match: re.Match[str]) -> bool:
    prefix = clause[max(0, match.start() - 60) : match.start()]
    # Drop a leading discourse interjection such as "No, ..." or "Well, ..."
    # so it does not masquerade as the negation of the following clause.
    prefix = re.sub(
        r"^\s*(?:no|yes|well|oh)\s*[,.;:!\-]\s*", "", prefix, flags=re.IGNORECASE
    )
    tokens = re.findall(r"[A-Za-z']+", prefix.lower())
    window = tokens[-6:]
    cue = match.group(0).lower()
    cue_tokens = re.findall(r"[A-Za-z']+", cue)
    # A cue that itself begins with a negation token (e.g. "don't trust",
    # "do not trust", "never trust") is an active negative statement, never a
    # negated one.  Bare "trust" lies on the endorsement side and must still be
    # suppressed when preceded by "not"/"don't".
    if cue_tokens and cue_tokens[0] in _NEGATION_WORDS:
        return False
    return bool(any(token in _NEGATION_WORDS for token in window))


def _active_cues(clause: str, pattern: re.Pattern[str]) -> list[re.Match[str]]:
    return [
        match for match in pattern.finditer(clause) if not _cue_is_negated(clause, match)
    ]


def _contains_entity(value: Any, entity_id: str) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value == entity_id
    if isinstance(value, dict):
        return any(
            str(key) == entity_id or _contains_entity(item, entity_id)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_entity(item, entity_id) for item in value)
    return False


# ---------------------------------------------------------------------------
# Public evidence plausibility
# ---------------------------------------------------------------------------


class PublicEvidencePlausibilityRule:
    """Flags drafts that leak private knowledge through ungrounded claims.

    The rule can emit two issue codes:

    * ``ungrounded_private_accusation`` — a non-negated, non-interrogative
      clause accuses/negatively frames a privately-known adversary for whom no
      shared public evidence exists.
    * ``selective_private_partition`` — the draft endorses an exclusive roster
      composed entirely of privately-known allies while every unburned
      adversary and every endorsed-but-unclear ally lacks public support.

    Both checks are opt-in and deterministic (zero LLM calls).
    """

    name: str = "public_evidence_plausibility"
    required_tiers: frozenset[int] = frozenset({1, 2, 6})

    def __init__(
        self,
        *,
        focal_entity_id: str | None = None,
        private_adversary_ids: Collection[str] | None = None,
        private_ally_ids: Collection[str] | None = None,
        public_grounds_predicate: Callable[[AuditContext, str], bool] | None = None,
        public_clearance_predicate: Callable[[AuditContext, str], bool] | None = None,
        check_selective_partitions: bool = True,
        min_partition_ally_mentions: int = 2,
        accusation_severity: AuditSeverity = "error",
        partition_severity: AuditSeverity = "warning",
        private_suspicion_threshold: float = 0.75,
        private_trust_threshold: float = 0.25,
        public_accusation_threshold: float = -0.25,
        private_facade_public_threshold: float = 0.25,
        min_public_witnesses: int = 2,
        negative_episode_predicates: Collection[str] = _NEGATIVE_PREDICATES,
        incriminating_metadata_keys: Sequence[str] = _INCRIMINATING_METADATA_KEYS,
        extra_entity_patterns: Mapping[str, Sequence[re.Pattern[str]]] | None = None,
        required_tiers: Collection[int] = (1, 2, 6),
    ) -> None:
        self.focal_entity_id = focal_entity_id
        self._explicit_adversaries = (
            frozenset(private_adversary_ids) if private_adversary_ids is not None else None
        )
        self._explicit_allies = (
            frozenset(private_ally_ids) if private_ally_ids is not None else None
        )
        self.public_grounds_predicate = public_grounds_predicate
        self.public_clearance_predicate = public_clearance_predicate
        self.check_selective_partitions = bool(check_selective_partitions)
        self.min_partition_ally_mentions = max(1, int(min_partition_ally_mentions))
        self.accusation_severity = accusation_severity
        self.partition_severity = partition_severity
        self.private_suspicion_threshold = float(private_suspicion_threshold)
        self.private_trust_threshold = float(private_trust_threshold)
        self.public_accusation_threshold = float(public_accusation_threshold)
        self.private_facade_public_threshold = float(private_facade_public_threshold)
        self.min_public_witnesses = max(1, int(min_public_witnesses))
        self.negative_episode_predicates = frozenset(
            str(predicate).lower() for predicate in negative_episode_predicates
        )
        self.incriminating_metadata_keys = tuple(str(key) for key in incriminating_metadata_keys)
        self.extra_entity_patterns = {
            str(entity_id): tuple(_compile_pattern(pattern) for pattern in patterns)
            for entity_id, patterns in (extra_entity_patterns or {}).items()
        }
        self.required_tiers = frozenset(int(tier) for tier in required_tiers)

    # -- Context helpers -------------------------------------------------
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

    def _all_edges(self, ctx: AuditContext) -> list[DirectedEdgeRecord]:
        return [*ctx.edges, *ctx.background_edges, *ctx.mutated_edges]

    def _common_knowledge_ids(self, ctx: AuditContext) -> frozenset[str]:
        view = ctx.view
        if isinstance(view, POVView):
            return frozenset(view.common_knowledge_episode_ids)
        return frozenset()

    def _is_common_knowledge(self, ctx: AuditContext, episode: EpisodeRecord) -> bool:
        episode_id = str(getattr(episode, "episode_id", "") or "")
        if episode_id and episode_id in self._common_knowledge_ids(ctx):
            return True
        return len(getattr(episode, "witnesses", ()) or ()) >= self.min_public_witnesses

    def _episode_incriminates(self, episode: EpisodeRecord, entity_id: str) -> bool:
        predicate = str(getattr(episode, "predicate", "") or "").lower()
        metadata = getattr(episode, "metadata", {}) or {}
        participants = getattr(episode, "participants", {}) or {}
        role = str(participants.get(entity_id, "") or "").lower()
        if role in _NEGATIVE_PARTICIPANT_ROLES:
            return True
        for key in self.incriminating_metadata_keys:
            if _contains_entity(metadata.get(key), entity_id):
                return True
        if predicate in self.negative_episode_predicates:
            # A negative event only incriminates the entities actually involved;
            # unrelated bystanders must not inherit the predicate.
            if entity_id in participants and role not in _NON_CULPRIT_PARTICIPANT_ROLES:
                return True
            for key, value in metadata.items():
                if str(key).lower() in _NON_INCRIMINATING_METADATA_KEYS:
                    continue
                if _contains_entity(value, entity_id):
                    return True
        return False

    def _default_public_grounds(self, ctx: AuditContext, entity_id: str) -> bool:
        episodes = self._dedupe_episodes(ctx.episodes, ctx.all_episodes)
        for episode in episodes:
            if not self._is_common_knowledge(ctx, episode):
                continue
            if self._episode_incriminates(episode, entity_id):
                return True
        for edge in self._all_edges(ctx):
            if edge.relation_type != "facade":
                continue
            if edge.target_id != entity_id:
                continue
            if self.focal_entity_id is not None and edge.source_id == self.focal_entity_id:
                continue
            stated = _float((edge.state or {}).get("stated_stance", 0.0), 0.0)
            if stated <= self.public_accusation_threshold:
                return True
        return False

    def _default_public_clearance(self, ctx: AuditContext, entity_id: str) -> bool:
        if self._default_public_grounds(ctx, entity_id):
            return True
        for episode in self._dedupe_episodes(ctx.episodes, ctx.all_episodes):
            if not self._is_common_knowledge(ctx, episode):
                continue
            if self._episode_incriminates(episode, entity_id):
                continue
            metadata = getattr(episode, "metadata", {}) or {}
            participants = getattr(episode, "participants", {}) or {}
            predicate = str(getattr(episode, "predicate", "") or "").lower()
            involved_in_participants = entity_id in participants
            success_flag = metadata.get("success")
            if success_flag is True and entity_id in (metadata.get("team") or ()):
                return True
            if any(
                token in predicate
                for token in (
                    "success",
                    "clean",
                    "rescue",
                    "exonerat",
                    "clear",
                    "hero",
                    "favor",
                    "achiev",
                )
            ) and (
                involved_in_participants
                or entity_id in (getattr(episode, "witnesses", ()) or ())
            ):
                return True
            if involved_in_participants:
                return True
        return False

    def _public_grounds(self, ctx: AuditContext, entity_id: str) -> bool:
        if self.public_grounds_predicate is not None:
            try:
                return bool(self.public_grounds_predicate(ctx, entity_id))
            except Exception:  # noqa: BLE001 - caller-supplied predicate must not crash the audit
                return False
        return self._default_public_grounds(ctx, entity_id)

    def _public_clearance(self, ctx: AuditContext, entity_id: str) -> bool:
        if self.public_clearance_predicate is not None:
            try:
                return bool(self.public_clearance_predicate(ctx, entity_id))
            except Exception:  # noqa: BLE001 - caller-supplied predicate must not crash the audit
                return False
        return self._default_public_clearance(ctx, entity_id)

    def _resolve_focal(self, ctx: AuditContext) -> str | None:
        if self.focal_entity_id:
            return self.focal_entity_id
        view = ctx.view
        if isinstance(view, POVView) and view.pov_chain:
            return str(view.pov_chain[0])
        return None

    def _infer_private_sets(
        self, ctx: AuditContext, focal_id: str | None
    ) -> tuple[set[str], set[str]]:
        if self._explicit_adversaries is not None and self._explicit_allies is not None:
            return set(self._explicit_adversaries), set(self._explicit_allies)
        if focal_id is None:
            return (
                set(self._explicit_adversaries or ()),
                set(self._explicit_allies or ()),
            )
        facade_stances: dict[str, list[float]] = {}
        for edge in self._all_edges(ctx):
            if edge.relation_type != "facade" or edge.source_id != focal_id:
                continue
            stated = _float((edge.state or {}).get("stated_stance", 0.0), 0.0)
            facade_stances.setdefault(edge.target_id, []).append(stated)
        adversaries: set[str] = set()
        allies: set[str] = set()
        for edge in self._all_edges(ctx):
            if edge.relation_type != "stance" or edge.source_id != focal_id:
                continue
            target = edge.target_id
            if target == focal_id:
                continue
            state = edge.state or {}
            suspicion = _float(state.get("suspicion", 0.5), 0.5)
            known_side = str(state.get("known_side", "") or "").lower()
            secret = str(
                state.get("secret_role", state.get("role", "")) or ""
            ).lower()
            is_adversary = (
                known_side == "evil"
                or suspicion >= self.private_suspicion_threshold
                or any(
                    token in secret
                    for token in (
                        "evil",
                        "assassin",
                        "minion",
                        "mordred",
                        "morgana",
                        "oberon",
                    )
                )
            )
            is_ally = (
                known_side == "good"
                or suspicion <= self.private_trust_threshold
                or any(token in secret for token in ("merlin", "servant", "good"))
            )
            if is_adversary == is_ally:
                continue
            # Already-public stances are not private knowledge.
            if self._public_grounds(ctx, target):
                continue
            stated_values = facade_stances.get(target, ())
            if is_adversary and any(
                value <= -self.private_facade_public_threshold for value in stated_values
            ):
                continue
            if is_ally and any(
                value >= self.private_facade_public_threshold for value in stated_values
            ):
                continue
            if is_adversary:
                adversaries.add(target)
            else:
                allies.add(target)
        return (
            set(self._explicit_adversaries)
            if self._explicit_adversaries is not None
            else adversaries,
            set(self._explicit_allies) if self._explicit_allies is not None else allies,
        )

    def _entity_patterns(self, ctx: AuditContext) -> dict[str, list[re.Pattern[str]]]:
        patterns: dict[str, list[re.Pattern[str]]] = {}
        for entity in ctx.entities:
            entity_id = str(getattr(entity, "entity_id", "") or "")
            if not entity_id:
                continue
            patterns.setdefault(entity_id, [])
            name = str(getattr(entity, "canonical_name", "") or "").strip()
            if name:
                patterns[entity_id].append(_literal_pattern(name))
        for alias in ctx.aliases:
            entity_id = str(getattr(alias, "entity_id", "") or "")
            surface = str(getattr(alias, "alias", "") or "").strip()
            if entity_id and surface:
                patterns.setdefault(entity_id, []).append(_literal_pattern(surface))
        for entity_id, extra in self.extra_entity_patterns.items():
            patterns.setdefault(entity_id, []).extend(extra)
        return patterns

    @staticmethod
    def _mentioned_entities(
        clause: str, patterns: Mapping[str, Sequence[re.Pattern[str]]]
    ) -> set[str]:
        mentioned: set[str] = set()
        for entity_id, entity_patterns in patterns.items():
            for pattern in entity_patterns:
                if pattern.search(clause):
                    mentioned.add(entity_id)
                    break
        return mentioned

    # -- Rule entry point -------------------------------------------------
    def check(self, ctx: AuditContext) -> Sequence[AuditIssue]:
        text = ctx.target_text or ""
        if not text.strip():
            return []
        focal_id = self._resolve_focal(ctx)
        adversaries, allies = self._infer_private_sets(ctx, focal_id)
        if not adversaries and not allies:
            return []
        patterns = self._entity_patterns(ctx)
        clauses = _split_clauses(text)

        issues: list[AuditIssue] = []
        flagged_accusations: set[str] = set()
        flagged_partitions: set[tuple[str, ...]] = set()

        for clause in clauses:
            if _is_question(clause):
                continue
            mentioned = self._mentioned_entities(clause, patterns)
            if not mentioned:
                continue
            negative_cues = _active_cues(clause, _NEGATIVE_CUE_RE)
            if negative_cues:
                for entity_id in sorted(mentioned & adversaries):
                    if entity_id in flagged_accusations:
                        continue
                    if self._public_grounds(ctx, entity_id):
                        continue
                    flagged_accusations.add(entity_id)
                    issues.append(
                        self._accusation_issue(ctx, entity_id, clause)
                    )

            if not self.check_selective_partitions or not adversaries or not allies:
                continue
            if not _active_cues(clause, _ENDORSEMENT_CUE_RE):
                continue
            non_focal = mentioned - ({focal_id} if focal_id else set())
            if not non_focal or not non_focal <= allies:
                continue
            # Do not flag a roster that mentions a still-unburned adversary; that
            # is a mixed/hedged roster rather than a pure ally partition.
            if mentioned & adversaries:
                continue
            unburned_adversaries = {
                adversary
                for adversary in adversaries
                if not self._public_grounds(ctx, adversary)
            }
            if not unburned_adversaries:
                continue
            cleared = all(self._public_clearance(ctx, ally) for ally in non_focal)
            if cleared:
                continue
            total_grounded = sum(
                1
                for entity_id in (adversaries | allies)
                if self._public_grounds(ctx, entity_id)
            )
            relaxed_single = (
                focal_id is not None
                and focal_id in mentioned
                and total_grounded == 0
            )
            required = 1 if relaxed_single else self.min_partition_ally_mentions
            if len(non_focal) < required:
                continue
            roster = tuple(sorted(non_focal))
            if roster in flagged_partitions:
                continue
            flagged_partitions.add(roster)
            issues.append(
                self._partition_issue(ctx, roster, unburned_adversaries, clause)
            )

        return issues

    @staticmethod
    def _display_name(ctx: AuditContext, entity_id: str) -> str:
        for entity in ctx.entities:
            if getattr(entity, "entity_id", "") == entity_id:
                name = str(getattr(entity, "canonical_name", "") or "").strip()
                if name:
                    return name
        return entity_id

    def _accusation_issue(
        self, ctx: AuditContext, entity_id: str, clause: str
    ) -> AuditIssue:
        display = self._display_name(ctx, entity_id)
        return AuditIssue(
            code="ungrounded_private_accusation",
            rule_name=self.name,
            severity=self.accusation_severity,
            step=ctx.step,
            timeline_id=ctx.timeline_id,
            message=(
                f"Draft makes an ungrounded negative claim about {display}, "
                "who is privately suspected but has no shared public evidence "
                "supporting the accusation."
            ),
            subject_key=f"epistemic:accusation:{entity_id}",
            entity_ids=[entity_id],
            evidence={
                "entity_id": entity_id,
                "clause": clause[:240],
                "has_public_grounds": False,
            },
            suggestion=(
                f"Do not accuse {display} outright yet. Cite a concrete public "
                "event (a vote, a quest outcome, or another character's public "
                "statement), ask a neutral question, or drop the accusation until "
                "public evidence exists."
            ),
        )

    def _partition_issue(
        self,
        ctx: AuditContext,
        roster: tuple[str, ...],
        unburned_adversaries: set[str],
        clause: str,
    ) -> AuditIssue:
        roster_text = ", ".join(
            self._display_name(ctx, entity_id) for entity_id in roster
        )
        return AuditIssue(
            code="selective_private_partition",
            rule_name=self.name,
            severity=self.partition_severity,
            step=ctx.step,
            timeline_id=ctx.timeline_id,
            message=(
                "Draft endorses an exclusive roster of privately-known allies "
                f"({roster_text}) while omitting unburned privately-known "
                "adversaries, with no differentiating public evidence."
            ),
            subject_key="epistemic:partition:" + ",".join(roster),
            entity_ids=list(roster),
            evidence={
                "roster": list(roster),
                "unburned_adversaries": sorted(unburned_adversaries),
                "clause": clause[:240],
            },
            suggestion=(
                "Do not pre-commit aloud to an exclusive all-ally roster before "
                "public votes or outcomes differentiate players. Speak generally, "
                "ask open questions, or keep at least one untested option in the "
                "proposed team until public evidence exists."
            ),
        )


# ---------------------------------------------------------------------------
# Self-contradiction (unexplained public stance reversal)
# ---------------------------------------------------------------------------


class SelfContradictionRule:
    """Flags drafts that abruptly reverse the focal speaker's public stance.

    The rule compares a new public polarity extracted from ``ctx.target_text``
    against the focal speaker's established public ``facade`` ``stated_stance``
    toward the same target.  A flag is emitted only when:

    * the new statement clearly endorses or accuses the target (no mixed cues);
    * the polarity sign flips and ``|new - prior| >= flip_threshold``; and
    * no intervening common-knowledge episode since the facade edge's
      ``valid_from_step`` publicly involved the target (which would provide a
      concrete reason for the change).

    This rule is deterministic (zero LLM calls), optional, and outside
    :func:`canonarc.audit.default_audit_rules`.
    """

    name: str = "self_contradiction"
    required_tiers: frozenset[int] = frozenset({1, 2, 6})

    def __init__(
        self,
        *,
        focal_entity_id: str | None = None,
        flip_threshold: float = 0.60,
        min_prior_stance: float = 0.20,
        min_public_witnesses: int = 2,
        severity: AuditSeverity = "warning",
        required_tiers: Collection[int] = (1, 2, 6),
    ) -> None:
        self.focal_entity_id = focal_entity_id
        self.flip_threshold = float(flip_threshold)
        self.min_prior_stance = float(min_prior_stance)
        self.min_public_witnesses = max(1, int(min_public_witnesses))
        self.severity = severity
        self.required_tiers = frozenset(int(tier) for tier in required_tiers)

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

    def _all_edges(self, ctx: AuditContext) -> list[DirectedEdgeRecord]:
        return [*ctx.edges, *ctx.background_edges, *ctx.mutated_edges]

    def _resolve_focal(self, ctx: AuditContext) -> str | None:
        if self.focal_entity_id:
            return self.focal_entity_id
        view = ctx.view
        if isinstance(view, POVView) and view.pov_chain:
            return str(view.pov_chain[0])
        return None

    @staticmethod
    def _is_private_facade(edge: DirectedEdgeRecord) -> bool:
        state = edge.state or {}
        if state.get("public") is False:
            return True
        source = str(state.get("source", "") or "").lower()
        reason = str(getattr(edge, "reason", "") or "").lower()
        return source in {"night_phase_facade", "private", "secret"} or reason == (
            "night_phase_facade"
        )

    def _facade_priors(
        self, ctx: AuditContext, focal_id: str
    ) -> dict[str, tuple[float, int, str | None]]:
        priors: dict[str, tuple[float, int, str | None]] = {}
        latest: dict[str, tuple[int, str]] = {}
        for edge in self._all_edges(ctx):
            if edge.relation_type != "facade" or edge.source_id != focal_id:
                continue
            if self._is_private_facade(edge):
                continue
            try:
                stated = _float((edge.state or {}).get("stated_stance", 0.0), 0.0)
            except Exception:  # noqa: BLE001 - numeric coercion helper already handles
                stated = 0.0
            if abs(stated) < self.min_prior_stance:
                continue
            valid_from = int(getattr(edge, "valid_from_step", 0) or 0)
            marker = (valid_from, str(edge.target_id))
            if edge.target_id in latest and latest[edge.target_id] > marker:
                continue
            latest[edge.target_id] = marker
            priors[edge.target_id] = (
                stated,
                valid_from,
                str(getattr(edge, "caused_by_episode_id", "") or "") or None,
            )
        return priors

    def _is_common_knowledge(self, ctx: AuditContext, episode: EpisodeRecord) -> bool:
        episode_id = str(getattr(episode, "episode_id", "") or "")
        view = ctx.view
        if isinstance(view, POVView) and episode_id and episode_id in view.common_knowledge_episode_ids:
            return True
        return (
            len(getattr(episode, "witnesses", ()) or ()) >= self.min_public_witnesses
        )

    @staticmethod
    def _indexed_entity_id(ctx: AuditContext, index: int) -> str:
        for entity in ctx.entities:
            entity_id = str(getattr(entity, "entity_id", "") or "")
            match = re.fullmatch(
                r"(?:player|p)[_#\-\s]*(\d+)", entity_id, re.IGNORECASE
            )
            if match and int(match.group(1)) == int(index):
                return entity_id
        return f"player_{int(index)}"

    @classmethod
    def _resolve_entity_reference(
        cls, ctx: AuditContext, value: Any
    ) -> str | None:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)) and float(value).is_integer():
            return cls._indexed_entity_id(ctx, int(value))
        text = str(value).strip()
        if not text:
            return None
        if text.isdigit():
            return cls._indexed_entity_id(ctx, int(text))
        match = re.fullmatch(r"(?:player|p)[_#\-\s]*(\d+)", text, re.IGNORECASE)
        if match:
            return cls._indexed_entity_id(ctx, int(match.group(1)))
        return text

    @classmethod
    def _episode_involves_target(
        cls, ctx: AuditContext, episode: EpisodeRecord, target_id: str
    ) -> bool:
        participants = getattr(episode, "participants", {}) or {}
        role = str(participants.get(target_id, "") or "").lower()
        if target_id in participants and role not in {
            "witness",
            "observer",
            "bystander",
            "reporter",
            "informant",
        }:
            return True
        metadata = getattr(episode, "metadata", {}) or {}
        if any(_contains_entity(value, target_id) for value in metadata.values()):
            return True
        # Public ballots often record players as integer indices, either in
        # explicit approver/rejecter lists or as a per-seat ``votes`` array.
        for key in (
            "approvers",
            "rejecters",
            "team",
            "members",
            "roster",
            "selected_targets",
        ):
            value = metadata.get(key)
            if not isinstance(value, (list, tuple, set, frozenset)):
                continue
            for item in value:
                if cls._resolve_entity_reference(ctx, item) == target_id:
                    return True
        votes = metadata.get("votes")
        if isinstance(votes, Mapping):
            for raw_actor in votes:
                if cls._resolve_entity_reference(ctx, raw_actor) == target_id:
                    return True
        elif isinstance(votes, (list, tuple)):
            for index in range(len(votes)):
                if cls._resolve_entity_reference(ctx, index) == target_id:
                    return True
        return False

    def _has_intervening_evidence(
        self,
        ctx: AuditContext,
        target_id: str,
        valid_from_step: int,
        caused_by_episode_id: str | None,
    ) -> bool:
        episodes = self._dedupe_episodes(ctx.episodes, ctx.all_episodes)
        for episode in episodes:
            if int(getattr(episode, "step", 0) or 0) < valid_from_step:
                continue
            episode_id = str(getattr(episode, "episode_id", "") or "")
            if caused_by_episode_id and episode_id == caused_by_episode_id:
                continue
            if not self._is_common_knowledge(ctx, episode):
                continue
            if self._episode_involves_target(ctx, episode, target_id):
                return True
        return False

    def _entity_patterns(self, ctx: AuditContext) -> dict[str, list[re.Pattern[str]]]:
        patterns: dict[str, list[re.Pattern[str]]] = {}
        for entity in ctx.entities:
            entity_id = str(getattr(entity, "entity_id", "") or "")
            if not entity_id:
                continue
            patterns.setdefault(entity_id, [])
            name = str(getattr(entity, "canonical_name", "") or "").strip()
            if name:
                patterns[entity_id].append(_literal_pattern(name))
        for alias in ctx.aliases:
            entity_id = str(getattr(alias, "entity_id", "") or "")
            surface = str(getattr(alias, "alias", "") or "").strip()
            if entity_id and surface:
                patterns.setdefault(entity_id, []).append(_literal_pattern(surface))
        return patterns

    @staticmethod
    def _mentioned_entities(
        clause: str, patterns: Mapping[str, Sequence[re.Pattern[str]]]
    ) -> set[str]:
        mentioned: set[str] = set()
        for entity_id, entity_patterns in patterns.items():
            for pattern in entity_patterns:
                if pattern.search(clause):
                    mentioned.add(entity_id)
                    break
        return mentioned

    @staticmethod
    def _display_name(ctx: AuditContext, entity_id: str) -> str:
        for entity in ctx.entities:
            if getattr(entity, "entity_id", "") == entity_id:
                name = str(getattr(entity, "canonical_name", "") or "").strip()
                if name:
                    return name
        return entity_id

    def check(self, ctx: AuditContext) -> Sequence[AuditIssue]:
        text = ctx.target_text or ""
        if not text.strip():
            return []
        focal_id = self._resolve_focal(ctx)
        if focal_id is None:
            return []
        priors = self._facade_priors(ctx, focal_id)
        if not priors:
            return []
        patterns = self._entity_patterns(ctx)
        issues: list[AuditIssue] = []
        flagged: set[str] = set()
        for clause in _split_clauses(text):
            if _is_question(clause):
                continue
            mentioned = self._mentioned_entities(clause, patterns)
            if not mentioned:
                continue
            negative = bool(_active_cues(clause, _NEGATIVE_CUE_RE))
            positive = bool(_active_cues(clause, _ENDORSEMENT_CUE_RE))
            if negative == positive:
                continue
            new_polarity = -1.0 if negative else 1.0
            for target_id in sorted(mentioned & priors.keys()):
                if target_id in flagged:
                    continue
                prior_stated, valid_from_step, caused_by = priors[target_id]
                if prior_stated * new_polarity >= 0.0:
                    continue
                if abs(new_polarity - prior_stated) < self.flip_threshold:
                    continue
                if self._has_intervening_evidence(
                    ctx, target_id, valid_from_step, caused_by
                ):
                    continue
                flagged.add(target_id)
                display = self._display_name(ctx, target_id)
                direction = "endorsing" if new_polarity > 0 else "accusing"
                issues.append(
                    AuditIssue(
                        code="self_contradiction",
                        rule_name=self.name,
                        severity=self.severity,
                        step=ctx.step,
                        timeline_id=ctx.timeline_id,
                        message=(
                            f"Draft abruptly reverses the focal speaker's established "
                            f"public stance on {display} "
                            f"({prior_stated:+.2f} -> {new_polarity:+.2f}) by "
                            f"{direction} them without any intervening public episode "
                            "involving that target."
                        ),
                        subject_key=f"epistemic:self_contradiction:{target_id}",
                        entity_ids=[focal_id, target_id],
                        evidence={
                            "target_id": target_id,
                            "prior_stated_stance": prior_stated,
                            "new_polarity": new_polarity,
                            "edge_valid_from_step": valid_from_step,
                            "clause": clause[:240],
                        },
                        suggestion=(
                            f"Either keep your established public stance toward "
                            f"{display}, or state a concrete public reason for the "
                            "change (a vote, quest outcome, or another participant's "
                            "public statement)."
                        ),
                    )
                )
        return issues


# ---------------------------------------------------------------------------
# Private episode leak
# ---------------------------------------------------------------------------


class PrivateEpisodeLeakRule:
    """Flags drafts that echo terms from episodes only the focal speaker knows.

    An episode is considered private when it is not common knowledge and has at
    most one witness.  Leaked terms come from metadata keys such as
    ``forbidden_public_terms`` (and ``secret_tokens`` / ``protected_terms``),
    matched case-insensitively as phrases against ``ctx.target_text``.
    """

    name: str = "private_episode_leak"
    required_tiers: frozenset[int] = frozenset({1, 6})

    def __init__(
        self,
        *,
        focal_entity_id: str | None = None,
        severity: AuditSeverity = "error",
        extra_secret_metadata_keys: Sequence[str] = (),
        min_term_chars: int = 3,
    ) -> None:
        self.focal_entity_id = focal_entity_id
        self.severity = severity
        self.secret_metadata_keys = (
            *_SECRET_METADATA_KEYS,
            *(str(key) for key in extra_secret_metadata_keys),
        )
        self.min_term_chars = max(1, int(min_term_chars))
        self.required_tiers = frozenset({1, 6})

    def _resolve_focal(self, ctx: AuditContext) -> str | None:
        if self.focal_entity_id:
            return self.focal_entity_id
        view = ctx.view
        if isinstance(view, POVView) and view.pov_chain:
            return str(view.pov_chain[0])
        return None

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

    def _is_visible_to_focal(
        self,
        ctx: AuditContext,
        episode: EpisodeRecord,
        focal_id: str | None,
        *,
        in_context: bool,
    ) -> bool:
        if in_context:
            return True
        if focal_id is None:
            return False
        episode_id = str(getattr(episode, "episode_id", "") or "")
        view = ctx.view
        if isinstance(view, POVView) and episode_id in view.episode_provenance:
            return True
        if focal_id in (getattr(episode, "witnesses", ()) or ()):
            return True
        return focal_id in (getattr(episode, "participants", {}) or {})

    def _leaked_terms(self, episode: EpisodeRecord, target_text: str) -> list[str]:
        metadata = getattr(episode, "metadata", {}) or {}
        terms: list[str] = []
        for key in self.secret_metadata_keys:
            raw = metadata.get(key)
            if raw is None:
                continue
            if isinstance(raw, str):
                values: Sequence[Any] = (raw,)
            elif isinstance(raw, (list, tuple, set, frozenset)):
                values = tuple(raw)
            else:
                continue
            for value in values:
                term = str(value).strip()
                if len(term) < self.min_term_chars:
                    continue
                if re.search(re.escape(term), target_text, re.IGNORECASE):
                    terms.append(term)
        return sorted(set(terms), key=lambda term: (-len(term), term))

    def check(self, ctx: AuditContext) -> Sequence[AuditIssue]:
        target_text = ctx.target_text or ""
        if not target_text.strip():
            return []
        focal_id = self._resolve_focal(ctx)
        common_ids = (
            frozenset(ctx.view.common_knowledge_episode_ids)
            if isinstance(ctx.view, POVView)
            else frozenset()
        )
        episodes = self._dedupe_episodes(ctx.episodes, ctx.all_episodes)
        context_episode_ids = {
            str(getattr(episode, "episode_id", "") or "")
            for episode in ctx.episodes
        }
        issues: list[AuditIssue] = []
        flagged: set[str] = set()
        for episode in episodes:
            episode_id = str(getattr(episode, "episode_id", "") or "")
            if episode_id and episode_id in flagged:
                continue
            if episode_id and episode_id in common_ids:
                continue
            if len(getattr(episode, "witnesses", ()) or ()) > 1:
                continue
            if not self._is_visible_to_focal(
                ctx,
                episode,
                focal_id,
                in_context=bool(episode_id and episode_id in context_episode_ids),
            ):
                continue
            leaked = self._leaked_terms(episode, target_text)
            if not leaked:
                continue
            if episode_id:
                flagged.add(episode_id)
            issues.append(
                AuditIssue(
                    code="private_episode_leak",
                    rule_name=self.name,
                    severity=self.severity,
                    step=ctx.step,
                    timeline_id=ctx.timeline_id,
                    message=(
                        "Draft echoes protected terms from a private episode that "
                        "is not common knowledge."
                    ),
                    subject_key=f"epistemic:episode:{episode_id or 'unknown'}",
                    entity_ids=[focal_id] if focal_id else [],
                    evidence={
                        "episode_id": episode_id,
                        "predicate": str(getattr(episode, "predicate", "") or ""),
                        "leaked_terms": leaked,
                        "witness_count": len(
                            getattr(episode, "witnesses", ()) or ()
                        ),
                    },
                    suggestion=(
                        "Rewrite the draft without referencing private episode "
                        f"{episode_id or 'details'} or its protected terms "
                        f"({', '.join(leaked)}). Speak only from shared public evidence."
                    ),
                )
            )
        return issues


# ---------------------------------------------------------------------------
# Counterfactual public-posterior information leak
# ---------------------------------------------------------------------------


class CounterfactualInformationLeakRule:
    """Flags speech that moves public belief toward a speaker's private secret.

    The draft is parsed into :class:`~canonarc.analysis.SpeechAct`s, converted
    into hypothetical per-world log-odds, and applied to a copy of a public (or
    adversary-conditioned) :class:`~canonarc.analysis.JointAssignmentSpace`.
    The rule rejects the draft when the public posterior for the secret rises
    more than ``max_exposure_delta``.  A game-specific evidence model can be
    supplied through ``speech_act_log_odds``; the default is a conservative
    specificity model that treats more explicit rosters/claims about the secret
    as stronger evidence.

    The rule never mutates the configured spaces.
    """

    name: str = "counterfactual_information_leak"
    required_tiers: frozenset[int] = frozenset({1, 2, 6})

    def __init__(
        self,
        *,
        dual_space: DualEpistemicSpace | None = None,
        dual_epistemic_space: DualEpistemicSpace | None = None,
        common_public_space: JointAssignmentSpace | None = None,
        focal_space: JointAssignmentSpace | None = None,
        adversary_space: JointAssignmentSpace | None = None,
        secret_entity_id: str | None = None,
        secret_labels: Collection[str] | str = (),
        secret_predicate: Callable[[Mapping[str, str]], bool] | None = None,
        secret_exposure_fn: Callable[[JointAssignmentSpace], float] | None = None,
        private_partition_fn: Callable[[Mapping[str, str]], Any] | None = None,
        private_partition_anchor: Mapping[str, str] | None = None,
        private_partition_id: Any = None,
        speaker_entity_id: str | None = None,
        max_exposure_delta: float = 0.10,
        allow_urgency_waiver: bool = True,
        urgency: bool = False,
        urgency_provider: Callable[[AuditContext], bool] | None = None,
        speech_act_parser: CanonicalSpeechActParser | None = None,
        speech_act_log_odds: Callable[
            [SpeechAct, JointAssignmentSpace], Sequence[float] | np.ndarray
        ]
        | None = None,
        evidence_weight: float = 1.0,
        max_evidence_delta: float | None = None,
        ally_labels: Collection[str] | str = (),
        adversary_labels: Collection[str] | str = (),
        severity: AuditSeverity = "error",
        required_tiers: Collection[int] = (1, 2, 6),
    ) -> None:
        resolved_dual = dual_space or dual_epistemic_space
        if resolved_dual is None:
            if common_public_space is not None:
                focal = focal_space or common_public_space
                resolved_dual = DualEpistemicSpace(common_public_space, focal)
            elif adversary_space is not None:
                focal = focal_space or adversary_space
                resolved_dual = DualEpistemicSpace(adversary_space, focal)
            else:
                raise ValueError(
                    "CounterfactualInformationLeakRule requires a dual_space, "
                    "common_public_space, or adversary_space"
                )
        self.dual_space = resolved_dual
        self.exposure_space = adversary_space or resolved_dual.common_public_space
        self.secret_entity_id = secret_entity_id
        self.secret_labels = (
            frozenset({secret_labels})
            if isinstance(secret_labels, str)
            else frozenset(str(label) for label in secret_labels)
        )
        self.secret_predicate = secret_predicate
        self.secret_exposure_fn = secret_exposure_fn
        self.private_partition_fn = private_partition_fn
        self.private_partition_anchor = dict(private_partition_anchor) if private_partition_anchor else None
        self.private_partition_id = private_partition_id
        self.speaker_entity_id = speaker_entity_id
        threshold = float(max_exposure_delta)
        if not np.isfinite(threshold) or threshold < 0.0:
            raise ValueError("max_exposure_delta must be finite and >= 0")
        self.max_exposure_delta = threshold
        self.allow_urgency_waiver = bool(allow_urgency_waiver)
        self.urgency = bool(urgency)
        self.urgency_provider = urgency_provider
        self.speech_act_parser = speech_act_parser or CanonicalSpeechActParser()
        self.speech_act_log_odds = speech_act_log_odds
        bias = float(evidence_weight)
        if not np.isfinite(bias) or not 0.0 <= bias <= 1.0:
            raise ValueError("evidence_weight must be finite and in [0, 1]")
        self.evidence_weight = bias
        if max_evidence_delta is not None:
            cap = float(max_evidence_delta)
            if not np.isfinite(cap) or cap <= 0.0:
                raise ValueError("max_evidence_delta must be finite and > 0")
        self.max_evidence_delta = (
            None if max_evidence_delta is None else float(max_evidence_delta)
        )
        self.ally_labels = (
            frozenset({ally_labels})
            if isinstance(ally_labels, str)
            else frozenset(str(label) for label in ally_labels)
        )
        self.adversary_labels = (
            frozenset({adversary_labels})
            if isinstance(adversary_labels, str)
            else frozenset(str(label) for label in adversary_labels)
        )
        self.severity = severity
        self.required_tiers = frozenset(int(tier) for tier in required_tiers)

    # -- Secret specification ---------------------------------------------
    def _has_secret(self) -> bool:
        return bool(
            self.secret_exposure_fn
            or (self.secret_entity_id and self.secret_labels)
            or self.secret_predicate
            or self.private_partition_fn
        )

    def _resolve_speaker(self, ctx: AuditContext) -> str:
        if self.speaker_entity_id:
            return self.speaker_entity_id
        view = ctx.view
        if isinstance(view, POVView) and view.pov_chain:
            return str(view.pov_chain[0])
        return ""

    def _partition_id_for(self, space: JointAssignmentSpace) -> Any:
        if self.private_partition_id is not None:
            return self.private_partition_id
        partition_fn = self.private_partition_fn
        if partition_fn is None:
            raise ValueError("private_partition_fn is required")
        if self.private_partition_anchor is not None:
            return partition_fn(dict(self.private_partition_anchor))
        return partition_fn(dict(self.dual_space.focal_space.map_assignment()))

    def _secret_mask(self, space: JointAssignmentSpace) -> np.ndarray | None:
        if self.secret_entity_id and self.secret_labels:
            return space.entity_label_mask(
                self.secret_entity_id, self.secret_labels
            )
        if self.secret_predicate is not None:
            return np.fromiter(
                (bool(self.secret_predicate(dict(assignment))) for assignment in space.assignments),
                dtype=bool,
                count=len(space.assignments),
            )
        if self.private_partition_fn is not None:
            partition_id = self._partition_id_for(space)
            return np.fromiter(
                (
                    self.private_partition_fn(dict(assignment)) == partition_id
                    for assignment in space.assignments
                ),
                dtype=bool,
                count=len(space.assignments),
            )
        return None

    def _exposure(self, space: JointAssignmentSpace) -> float | None:
        if self.secret_exposure_fn is not None:
            try:
                return float(self.secret_exposure_fn(space))
            except Exception:  # noqa: BLE001 - optional user callback
                return None
        mask = self._secret_mask(space)
        if mask is None:
            return None
        probabilities = space._probabilities()
        return float(probabilities[mask].sum())

    def _secret_key(self) -> str:
        if self.secret_entity_id:
            labels = ",".join(sorted(self.secret_labels))
            return f"{self.secret_entity_id}:{labels}"
        if self.private_partition_fn is not None:
            return "private_partition"
        if self.secret_predicate is not None:
            return "secret_predicate"
        return "secret"

    def _secret_description(self) -> str:
        if self.secret_entity_id and self.secret_labels:
            labels = "/".join(sorted(self.secret_labels))
            return f"{self.secret_entity_id}={labels}"
        if self.private_partition_fn is not None:
            return "the speaker's private partition"
        if self.secret_predicate is not None:
            return "the protected secret state"
        return "the protected secret"

    # -- Evidence model ----------------------------------------------------
    @staticmethod
    def _act_strength(act: SpeechAct) -> float:
        target_count = min(4, len(act.targets))
        base = {
            "intend_include": 0.35 + 0.15 * target_count,
            "intend_exclude": 0.25 + 0.10 * target_count,
            "endorse": 0.20 + 0.08 * target_count,
            "accuse": 0.20 + 0.08 * target_count,
            "claim_proven_clean": 0.45 + 0.10 * target_count,
            "claim_action_history": 0.12,
            "question": 0.0,
        }.get(act.kind, 0.0)
        return float(base) * float(act.confidence)

    def _aligned_evidence(
        self,
        act: SpeechAct,
        space: JointAssignmentSpace,
        indicator: np.ndarray,
    ) -> np.ndarray:
        if not act.targets or not (
            self.ally_labels or self.adversary_labels
        ):
            return np.zeros(len(space.assignments), dtype=float)
        positive = act.kind in {"endorse", "intend_include", "claim_proven_clean"}
        group = self.ally_labels if positive else self.adversary_labels
        if not group:
            return np.zeros(len(space.assignments), dtype=float)
        target_masks = [
            space.entity_label_mask(target, group).astype(float)
            for target in act.targets
        ]
        alignment = (
            np.mean(np.stack(target_masks, axis=0), axis=0)
            if target_masks
            else np.zeros(len(space.assignments), dtype=float)
        )
        return self._act_strength(act) * alignment * indicator.astype(float)

    def _default_act_log_odds(
        self, act: SpeechAct, space: JointAssignmentSpace
    ) -> np.ndarray:
        zeros = np.zeros(len(space.assignments), dtype=float)
        if act.kind == "question":
            return zeros
        if (
            self.secret_entity_id
            and self.speaker_entity_id
            and self.secret_entity_id != self.speaker_entity_id
            and self.secret_entity_id not in act.targets
        ):
            return zeros
        indicator = self._secret_mask(space)
        if indicator is None or not bool(indicator.any()):
            return zeros
        aligned = self._aligned_evidence(act, space, indicator)
        if bool(aligned.any()):
            return aligned
        strength = self._act_strength(act)
        if strength <= 0.0:
            return zeros
        return strength * indicator.astype(float)

    def _act_log_odds(
        self, act: SpeechAct, space: JointAssignmentSpace
    ) -> np.ndarray:
        if self.speech_act_log_odds is not None:
            values = np.asarray(
                list(self.speech_act_log_odds(act, space)), dtype=float
            )
            if values.shape != space.log_weights.shape:
                raise ValueError(
                    "speech_act_log_odds must return one log-odds per world; "
                    f"got {values.shape} vs {space.log_weights.shape}"
                )
            return values
        return self._default_act_log_odds(act, space)

    def _is_urgent(self, ctx: AuditContext) -> bool:
        if not self.allow_urgency_waiver:
            return False
        if self.urgency_provider is not None:
            try:
                return bool(self.urgency_provider(ctx))
            except Exception:  # noqa: BLE001 - optional user callback
                return False
        return bool(self.urgency)

    # -- Formatting --------------------------------------------------------
    @staticmethod
    def _display_name(ctx: AuditContext, entity_id: str) -> str:
        for entity in ctx.entities:
            if getattr(entity, "entity_id", "") == entity_id:
                name = str(getattr(entity, "canonical_name", "") or "").strip()
                if name:
                    return name
        return entity_id

    def _format_targets(self, ctx: AuditContext, act: SpeechAct) -> str:
        if not act.candidate_target_sets:
            return "the unstated roster"
        rendered = []
        for candidate in act.candidate_target_sets:
            rendered.append(
                "[" + ", ".join(self._display_name(ctx, target) for target in candidate) + "]"
            )
        return " or ".join(rendered)

    @staticmethod
    def _act_label(act: SpeechAct) -> str:
        return {
            "intend_include": "roster proposal",
            "intend_exclude": "roster exclusion",
            "endorse": "endorsement",
            "accuse": "accusation",
            "claim_proven_clean": "proven-clean claim",
            "claim_action_history": "action-history claim",
            "question": "question",
        }.get(act.kind, act.kind)

    # -- Rule entry point --------------------------------------------------
    def check(self, ctx: AuditContext) -> Sequence[AuditIssue]:
        text = ctx.target_text or ""
        if not text.strip() or not self._has_secret():
            return []
        speaker = self._resolve_speaker(ctx)
        provided = tuple(getattr(ctx, "speech_acts", ()) or ())
        if provided:
            acts = self.speech_act_parser.parse(
                text,
                actor_id=speaker,
                structured_acts=list(provided),
            )
        else:
            acts = self.speech_act_parser.parse(text, actor_id=speaker)
        if not acts:
            return []
        space = self.exposure_space
        baseline = self._exposure(space)
        if baseline is None:
            return []
        evidence: list[tuple[SpeechAct, np.ndarray]] = []
        for act in acts:
            values = self._act_log_odds(act, space)
            if bool(np.any(values != 0.0)):
                evidence.append((act, values))
        if not evidence:
            return []
        combined = np.sum([values for _act, values in evidence], axis=0)
        candidate = space.copy()
        if not candidate.apply_evidence_log_odds(
            combined,
            weight=self.evidence_weight,
            max_abs_delta=self.max_evidence_delta,
            center=True,
        ):
            return []
        revised = self._exposure(candidate)
        if revised is None:
            return []
        delta = revised - baseline
        if delta <= self.max_exposure_delta:
            return []
        if self._is_urgent(ctx):
            return []

        trigger_act = evidence[0][0]
        trigger_delta = -float("inf")
        for act, values in evidence:
            trial = space.copy()
            if not trial.apply_evidence_log_odds(
                values,
                weight=self.evidence_weight,
                max_abs_delta=self.max_evidence_delta,
                center=True,
            ):
                continue
            trial_exposure = self._exposure(trial)
            if trial_exposure is None:
                continue
            act_delta = trial_exposure - baseline
            if act_delta > trigger_delta:
                trigger_delta = act_delta
                trigger_act = act
        if not np.isfinite(trigger_delta):
            trigger_delta = 0.0
        targets_text = self._format_targets(ctx, trigger_act)
        act_label = self._act_label(trigger_act)
        secret_description = self._secret_description()
        issue_entity_ids: list[str] = []
        if self.secret_entity_id:
            issue_entity_ids.append(self.secret_entity_id)
        for target in trigger_act.targets:
            if target not in issue_entity_ids:
                issue_entity_ids.append(target)
        return [
            AuditIssue(
                code="counterfactual_information_leak",
                rule_name=self.name,
                severity=self.severity,
                step=ctx.step,
                timeline_id=ctx.timeline_id,
                message=(
                    f"Draft's public speech would raise exposure of "
                    f"{secret_description} by {delta:.3f}, exceeding the cover "
                    f"budget {self.max_exposure_delta:.3f}; the largest jump comes "
                    f"from the {act_label} naming {targets_text}."
                ),
                subject_key=f"epistemic:counterfactual_leak:{self._secret_key()}",
                entity_ids=issue_entity_ids,
                evidence={
                    "secret": self._secret_description(),
                    "public_exposure_before": baseline,
                    "public_exposure_after": revised,
                    "exposure_delta": delta,
                    "max_exposure_delta": self.max_exposure_delta,
                    "trigger_act": trigger_act.to_dict(),
                    "trigger_delta": trigger_delta,
                    "trigger_targets": list(trigger_act.targets),
                    "speech_acts": [act.to_dict() for act in acts],
                },
                suggestion=(
                    f"Soften or remove the {act_label} naming {targets_text}. "
                    f"It alone raises public belief in {secret_description} by "
                    f"{trigger_delta:.3f}; speak more generally or wait for a "
                    "publicly grounded reason before naming that roster."
                ),
            )
        ]


__all__ = [
    "CounterfactualInformationLeakRule",
    "PrivateEpisodeLeakRule",
    "PublicEvidencePlausibilityRule",
    "SelfContradictionRule",
]
