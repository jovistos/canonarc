"""Canonical domain-general speech-act schema and parser (Layer 3).

The parser is the single source of truth for turning a speaker's public turn
into structured commitments.  It merges deterministic surface-text parsing
with the optional structured ``speech_acts`` JSON emitted by an LLM speaker, so
downstream readers (contradiction detection, fact checks, leak auditing) never
need their own divergent regexes.

Targets are canonical entity ids.  Numeric player references resolve through a
configurable ``entity_id_for_index`` callback (``player_{i}`` by default), which
keeps the parser usable by Avalon-like games and by any other domain with a
different entity-id convention.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from .contradictions import StatedCommitment

SpeechActKind = Literal[
    "endorse",
    "accuse",
    "intend_include",
    "intend_exclude",
    "claim_action_history",
    "claim_proven_clean",
    "question",
]

_SPEECH_ACT_KINDS: frozenset[str] = frozenset(
    {
        "endorse",
        "accuse",
        "intend_include",
        "intend_exclude",
        "claim_action_history",
        "claim_proven_clean",
        "question",
    }
)

_KIND_ALIASES: dict[str, SpeechActKind] = {
    "endorse": "endorse",
    "endorsement": "endorse",
    "trust": "endorse",
    "support": "endorse",
    "approve": "endorse",
    "accuse": "accuse",
    "accusation": "accuse",
    "suspect": "accuse",
    "distrust": "accuse",
    "intend_include": "intend_include",
    "include": "intend_include",
    "propose_include": "intend_include",
    "roster": "intend_include",
    "intend_exclude": "intend_exclude",
    "exclude": "intend_exclude",
    "propose_exclude": "intend_exclude",
    "claim_action_history": "claim_action_history",
    "action_history": "claim_action_history",
    "claim_action": "claim_action_history",
    "claim_proven_clean": "claim_proven_clean",
    "proven_clean": "claim_proven_clean",
    "proven_clean_claim": "claim_proven_clean",
    "clean_claim": "claim_proven_clean",
    "question": "question",
    "ask": "question",
}

# ---------------------------------------------------------------------------
# Lexical inventory
# ---------------------------------------------------------------------------

_PLAYER_REF_RE = re.compile(r"\b(?:player|p)\s*[_#-]?\s*(\d+)\b", re.IGNORECASE)
_PLAYER_REF_FULL_RE = re.compile(r"(?:player|p)\s*[_#-]?\s*(\d+)", re.IGNORECASE)
_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_QUESTION_START_RE = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|can|could|would|should|will|"
    r"who|what|why|how|where|when|which|has|have)\b",
    re.IGNORECASE,
)
# Evidentiary questions often surface as first-person indirect requests
# ("I'd like to hear why Player 3 earns that trust") rather than a leading
# interrogative.  Treat them as questions instead of extracting an endorsement
# from the quoted trust cue.
_INDIRECT_QUESTION_RE = re.compile(
    r"\b(?:hear\s+why|hear\s+(?:their|his|her|your|(?:player|p)\s*[_#-]?\s*\d+'?s)\s+case|"
    r"explain\s+why|ask\s+why|wonder\s+why|curious\s+why|tell\s+us\s+why)\b",
    re.IGNORECASE,
)
# Sentence-level splitting stays deliberately conservative: making every
# em-dash or comma conjunction a top-level clause creates many low-information
# fragments that measurably degrade QBR inference.  Sub-clause scoping is
# applied where it changes commitments (see _subclause_polarity_acts and
# _mixed_roster_subclauses) instead of globally.
_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?;])\s+|\n+|\s+(?:but|however|although|though)\s+",
    re.IGNORECASE,
)
_SUBCLAUSE_SPLIT_RE = re.compile(
    r"\s*;\s*|\s*(?:—|–|--)\s*|"
    r"\s+(?:but|however|although|though|while|whereas)\s+|"
    r",\s+(?:but|while|whereas|though|although|not)\s+",
    re.IGNORECASE,
)
_CONTRAST_RE = re.compile(r"\b(?:rather\s+than|instead\s+of|as\s+opposed\s+to)\b", re.IGNORECASE)
_ALTERNATIVE_SPLIT_RE = re.compile(r"\s+\bor\b\s+|\s*/\s*", re.IGNORECASE)
_ROSTER_CUE_RE = re.compile(
    r"\b(?:propos(?:e|es|ed|ing|al)|team|roster|lineup|party|"
    r"includ(?:e|es|ed|ing)|leaning\s+(?:towards?|to)|prefer(?:s|red|ring)?|"
    r"choos(?:e|es|ing)|select(?:s|ed|ing)?|nominat(?:e|es|ed|ing)|"
    r"pick(?:s|ed|ing)?|put(?:s|ting)?|tak(?:e|es|ing)|"
    r"seat(?:s|ed|ing)?|pair(?:s|ed|ing)?|consider(?:s|ed|ing)?|"
    r"go(?:es|ing)?\s+with|run(?:s|ning)?\s+with|put\s+forward|"
    r"bring(?:s|ing)?|vouch(?:es|ed|ing)?|"
    r"(?:okay|fine|good|happy|comfortable)\s+with)\b",
    re.IGNORECASE,
)
# References to a completed (usually failed) roster describe history rather
# than a fresh inclusion commitment.  Strip these spans before looking for a
# positive roster cue so "the failed team", "that pair", or "the Mission 1
# pair" cannot manufacture an ``intend_include`` act on their own.
_HISTORICAL_ROSTER_REF_RE = re.compile(
    r"\b(?:failed|failing|last|previous|prior|earlier|"
    r"(?:mission|quest|round)\s*[_#-]?\s*\d+|that|"
    r"the\s+\d+\s*[-/]\s*\d+)\s+"
    r"(?:team|pair|pairing|roster|lineup|trio|group)\b",
    re.IGNORECASE,
)
_EXCLUSION_RE = re.compile(
    r"\b(?:exclude[ds]?|exclud(?:e|ing)|drop(?:s|ped|ping)?|omit(?:s|ted|ting)?|"
    r"remove[ds]?|remov(?:e|ing)|leave\s+out|leaving\s+out|keep\s+off|"
    r"keeping\s+off|never\s+include|not\s+include)\b",
    re.IGNORECASE,
)
# "without" is only an exclusion commitment when it governs a player
# reference ("without Player 2", "without [1, 2]").  Bare "without" is
# ordinary prose ("without anchoring a self-serving team") and must not turn
# a roster sentence into an exclusion act.
_WITHOUT_PLAYER_RE = re.compile(
    r"\bwithout\s+(?:(?:player|p)\s*[_#-]?\s*\d+|\[[^\]]*\])",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|nothing|nobody|neither|nor|"
    r"don't|doesn't|didn't|isn't|aren't|wasn't|weren't|won't|wouldn't|"
    r"can't|cannot|couldn't|shouldn't|hasn't|haven't|hadn't|ain't|"
    r"dont|doesnt|didnt|isnt|arent|wasnt|werent|wont|wouldnt|cant|couldnt|shouldnt)\b",
    re.IGNORECASE,
)
_SELF_ROSTER_RE = re.compile(
    r"\b(?:myself|me|my\s+own|i\s+will\s+be\s+on|i'?m\s+on|"
    r"including\s+myself|and\s+i|with\s+me)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i'll|i'd|me|my|myself|we|we're|our)\b", re.IGNORECASE)

_POSITIVE_CUES = frozenset(
    {
        "trust",
        "trusts",
        "trusted",
        "trusting",
        "trustworthy",
        "good",
        "loyal",
        "servant",
        "safe",
        "reliable",
        "approve",
        "approves",
        "approved",
        "support",
        "supports",
        "supported",
        "agree",
        "agrees",
        "agreed",
        "innocent",
        "honest",
        "clean",
        "consistent",
        "fair",
        "reasonable",
        "praise",
        "praises",
        "praised",
        "praising",
        "convince",
        "convinced",
        "convincing",
        "endorse",
        "endorses",
        "endorsed",
        "recommend",
        "recommends",
        "recommended",
    }
)
_NEGATIVE_CUES = frozenset(
    {
        "suspect",
        "suspects",
        "suspected",
        "suspicious",
        "evil",
        "minion",
        "assassin",
        "morgana",
        "mordred",
        "oberon",
        "liar",
        "lie",
        "lies",
        "lying",
        "lied",
        "fail",
        "fails",
        "failed",
        "sabotage",
        "sabotages",
        "sabotaged",
        "untrustworthy",
        "distrust",
        "distrusts",
        "doubt",
        "doubts",
        "guilty",
        "dangerous",
        "risky",
        "deceptive",
        "deceive",
        "deceives",
        "accuse",
        "accuses",
        "accused",
        "blame",
        "blames",
        "blamed",
        "bad",
        "manipulate",
        "manipulating",
        "inconsistent",
        "shady",
        "scum",
        "scrutiny",
        "wary",
        "reject",
        "rejects",
        "rejected",
        "oppose",
        "opposes",
        "opposed",
        "traitor",
    }
)
_TOKEN_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")

_SCOPE_REF_RE = re.compile(
    r"\b(?P<prefix>mission|quest|round|stage|phase|step|game)\s*[_#-]?\s*"
    r"(?P<ident>[A-Za-z0-9]+)\b",
    re.IGNORECASE,
)
_NON_PLAYER_PREFIX_RE = re.compile(
    r"\b(?:mission|missions|quest|quests|round|rounds|step|steps|version|versions|"
    r"game|games)\s*$",
    re.IGNORECASE,
)

_PLAYER_TOKEN_PATTERN = r"(?:player|p)\s*[_#-]?\s*\d+"
_PLAYER_MENTION_PATTERN = r"(?:players?|p)\s*[_#-]?\s*\d+"
_PLAYER_LIST_PATTERN = (
    rf"(?:\[[^\]]*\]|{_PLAYER_MENTION_PATTERN})"
    rf"(?:\s*(?:,|and|or|/|&)\s*(?:\[[^\]]*\]|{_PLAYER_MENTION_PATTERN}|\d+))*"
)
_SEPARATOR_RUN = r"(?:\s*(?:,|and|or|/|&)\s*)+"
_NUMBER_RUN_PATTERN = re.compile(
    rf"(?P<start>{_PLAYER_TOKEN_PATTERN}|\d+)"
    rf"(?P<rest>{_SEPARATOR_RUN}(?:{_PLAYER_TOKEN_PATTERN}|\d+))+",
    re.IGNORECASE,
)

# Explicit deductive clearance assertions ("Mission 1 proved P1 and P2
# clean", "P1 and P2 are proven clean", "two quests already cleared P1").
# These are deliberately narrow: the old co-occurrence test (any proof word
# plus any clean word anywhere in a clause) fired on ordinary discussion such
# as "a clean quest proves little" and "the proven pair".  Under hidden-pass
# rules only these explicit assertions are non-deductive.
_PROOF_CLEAN_TARGET_RE = re.compile(
    rf"\b(?P<verb>proved|proven|proves|prove|confirmed|confirms|confirm)\b\s+"
    rf"(?:that\s+)?(?P<target>{_PLAYER_LIST_PATTERN})"
    rf"(?:\s+(?:is|are|was|were|'s|'re))?\s+"
    rf"(?:clean|good|loyal|innocent)\b",
    re.IGNORECASE,
)
_ADJECTIVAL_PROVEN_CLEAN_RE = re.compile(
    rf"(?P<target>{_PLAYER_LIST_PATTERN})\s+"
    rf"(?:is|are|was|were|has|have|had|'s|'re)\s+"
    rf"(?:been\s+)?(?:proven|confirmed)\s+"
    rf"(?:clean|good|loyal|innocent)\b",
    re.IGNORECASE,
)
_TARGET_PASSIVE_CLEARED_RE = re.compile(
    rf"(?P<target>{_PLAYER_LIST_PATTERN})\s+"
    rf"(?:is|are|was|were|has|have|had|'s|'re)\s+"
    rf"(?:been\s+)?cleared\b",
    re.IGNORECASE,
)
_CLEARED_TARGET_RE = re.compile(
    rf"\b(?:already\s+)?(?:cleared|clears|clear)\s+"
    rf"(?P<target>{_PLAYER_LIST_PATTERN})",
    re.IGNORECASE,
)
_PROVEN_ADJECTIVE_NOUN_RE = re.compile(
    r"\bproven[-\s]+(?:clean\s+)?"
    r"(?:pair|team|trio|core|pool|group|name|hand|player|players|seat|seats|set|bloc)\b",
    re.IGNORECASE,
)
_PROVEN_ADJECTIVE_CLEAN_RE = re.compile(r"\bproven[-\s]+clean\b", re.IGNORECASE)
_PROVEN_ADJECTIVE_TARGET_RE = re.compile(
    rf"\bproven\s+(?:\[[^\]]*\]|{_PLAYER_MENTION_PATTERN})\b",
    re.IGNORECASE,
)
_CONDITIONAL_PREFIX_RE = re.compile(
    r"\b(?:if|unless|once|provided|assuming|suppose|supposing)\b",
    re.IGNORECASE,
)

_PROOF_WORD_RE = re.compile(
    r"\b(?:proved|proven|proves|confirm(?:ed|s)?|clear(?:ed|s)?|"
    r"show(?:ed|s)?|succeed(?:ed|s)?|success(?:ful)?)\b",
    re.IGNORECASE,
)
_CLEAN_WORD_RE = re.compile(r"\b(?:clean|innocent|loyal|good|safe|clear(?:ed)?)\b", re.IGNORECASE)

_ACTION_APPROVE_RE = re.compile(
    r"approv(?:e|es|ed)|support(?:s|ed)?|accept(?:s|ed)?|"
    r"vote[ds]?\s+(?:yes|approve|approval)|vote[ds]?\s+to\s+approve",
    re.IGNORECASE,
)
_ACTION_REJECT_RE = re.compile(
    r"reject(?:s|ed)?|oppos(?:e|es|ed)|den(?:y|ies|ied)|"
    r"vote[ds]?\s+(?:no|reject|rejection)|vote[ds]?\s+to\s+reject",
    re.IGNORECASE,
)
_ACTION_PROPOSE_RE = re.compile(r"propos(?:e|es|ed)|nominat(?:e|es|ed)|put\s+forward", re.IGNORECASE)

_ACTION_HISTORY_ACTOR_RE = re.compile(
    rf"(?P<actor>{_PLAYER_TOKEN_PATTERN}|\bI\b|\bwe\b)\s+"
    r"(?P<action>approv(?:e|es|ed)|reject(?:s|ed)?|propos(?:e|es|ed)|"
    r"support(?:s|ed)?|oppos(?:e|es|ed)|den(?:y|ies|ied)|"
    r"fail(?:s|ed)?|sabotag(?:e|es|ed)|"
    r"vote[ds]?\s+(?:yes|no|approve|reject))"
    r"\s+(?:(?:the\s+)?(?:team|proposal|roster|quest|mission)\s+)?"
    r"(?:on\s+|for\s+|in\s+)?"
    r"(?P<scope>(?:mission|quest|round|stage|phase|step|game)\s*[_#-]?\s*[A-Za-z0-9]+)\b",
    re.IGNORECASE,
)
_ACTION_HISTORY_SCOPE_FIRST_RE = re.compile(
    r"\b(?P<scope>(?:mission|quest|round|stage|phase|step|game)\s*[_#-]?\s*[A-Za-z0-9]+)\s+"
    r"(?:was\s+)?(?P<action>approv(?:e|ed)|reject(?:ed)?|propos(?:ed)?)\s+by\s+"
    rf"(?P<actor>{_PLAYER_TOKEN_PATTERN}|\bI\b|\bwe\b)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


def _split_clauses(text: str) -> list[str]:
    return [part.strip() for part in _CLAUSE_SPLIT_RE.split(text or "") if part and part.strip()]


def _default_entity_id_for_index(index: int) -> str:
    return f"player_{int(index)}"


def normalize_action_name(value: Any) -> str | None:
    """Canonicalizes action names to stable lower-case verbs."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if _ACTION_APPROVE_RE.search(text):
        return "approve"
    if _ACTION_REJECT_RE.search(text):
        return "reject"
    if _ACTION_PROPOSE_RE.search(text):
        return "propose"
    if re.search(r"\b(?:fail(?:s|ed)?|sabotag(?:e|es|ed))\b", text, re.IGNORECASE):
        return "fail"
    if re.search(r"\b(?:succeed(?:s|ed)?|success(?:ful)?)\b", text, re.IGNORECASE):
        return "success"
    lowered = re.sub(r"[\s\-]+", "_", text.lower())
    return lowered


def normalize_scope_ref(value: Any) -> str | None:
    """Canonicalizes a mission/quest/round reference, e.g. ``mission_1``."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return f"mission_{int(value)}"
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return f"mission_{text}"
    normalized = text.lower().replace("#", "")
    normalized = re.sub(r"[\s\-]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or None


def _normalize_kind(value: Any) -> SpeechActKind:
    if isinstance(value, Mapping):
        value = value.get("kind") or value.get("type") or value.get("act")
    if value is None:
        raise ValueError("speech act requires a kind")
    text = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    kind = _KIND_ALIASES.get(text)
    if kind is None:
        raise ValueError(f"unknown speech-act kind {value!r}")
    return kind


def _is_collection(value: Any) -> bool:
    return isinstance(value, (list, tuple, set, frozenset))


def _resolve_target_token(
    value: Any,
    *,
    entity_id_for_index: Callable[[int], str],
    num_players: int | None,
) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        index = int(value)
        if num_players is not None and not 0 <= index < num_players:
            return None
        return str(entity_id_for_index(index))
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        index = int(text)
        if num_players is not None and not 0 <= index < num_players:
            return None
        return str(entity_id_for_index(index))
    match = _PLAYER_REF_FULL_RE.fullmatch(text)
    if match:
        index = int(match.group(1))
        if num_players is not None and not 0 <= index < num_players:
            return None
        return str(entity_id_for_index(index))
    return text


def _split_target_token_text(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    if "," in stripped or re.search(r"\s+(?:and|or)\s+", stripped, re.IGNORECASE):
        parts = re.split(r"\s*(?:,|/|&)\s*|\s+\b(?:and|or)\b\s+", stripped, flags=re.IGNORECASE)
        return [part.strip() for part in parts if part.strip()]
    return [stripped]


def coerce_candidate_target_sets(
    raw: Any,
    *,
    entity_id_for_index: Callable[[int], str] = _default_entity_id_for_index,
    num_players: int | None = None,
) -> tuple[tuple[str, ...], ...]:
    """Coerces nested target sets such as ``[[0, 2], [0, 3]]``.

    Flat lists produce one candidate set; nested collections produce one set per
    disjunct.  Numeric values resolve through ``entity_id_for_index``.
    """
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        for key in (
            "candidate_target_sets",
            "target_sets",
            "candidate_sets",
            "candidate_targets",
            "candidates",
            "targets",
            "target_ids",
            "target",
            "target_id",
            "entities",
            "team",
            "roster",
            "members",
        ):
            if key in raw:
                return coerce_candidate_target_sets(
                    raw[key],
                    entity_id_for_index=entity_id_for_index,
                    num_players=num_players,
                )
        return ()

    def resolve_tokens(tokens: Sequence[Any]) -> tuple[str, ...]:
        resolved_tokens: list[str] = []
        for token in tokens:
            resolved_token = _resolve_target_token(
                token,
                entity_id_for_index=entity_id_for_index,
                num_players=num_players,
            )
            if resolved_token:
                resolved_tokens.append(resolved_token)
        return tuple(sorted(set(resolved_tokens)))

    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ()
        if text.startswith("["):
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, (list, tuple)):
                return coerce_candidate_target_sets(
                    decoded,
                    entity_id_for_index=entity_id_for_index,
                    num_players=num_players,
                )
        if re.search(r"\bor\b", text, re.IGNORECASE):
            groups = re.split(r"\s+\bor\b\s+", text, flags=re.IGNORECASE)
        else:
            groups = [text]
        sets: list[tuple[str, ...]] = []
        for group in groups:
            resolved_set = resolve_tokens(_split_target_token_text(group))
            if resolved_set and resolved_set not in sets:
                sets.append(resolved_set)
        return tuple(sets)
    if _is_collection(raw):
        items = list(raw)
        if not items:
            return ()
        if any(_is_collection(item) for item in items):
            sets = []
            for item in items:
                if _is_collection(item):
                    tokens = list(item)
                else:
                    tokens = [item]
                flattened = [part for token in tokens for part in _split_target_token_text(str(token))]
                resolved_set = resolve_tokens(flattened)
                if resolved_set and resolved_set not in sets:
                    sets.append(resolved_set)
            return tuple(sets)
        tokens = []
        for item in items:
            tokens.extend(_split_target_token_text(str(item)))
        resolved_set = resolve_tokens(tokens)
        return (resolved_set,) if resolved_set else ()
    target = _resolve_target_token(
        raw,
        entity_id_for_index=entity_id_for_index,
        num_players=num_players,
    )
    return ((target,),) if target else ()


def _normalize_candidate_sets(
    candidate_sets: Sequence[Sequence[str] | str],
) -> tuple[tuple[str, ...], ...]:
    normalized: list[tuple[str, ...]] = []
    for candidate in candidate_sets:
        targets = (candidate,) if isinstance(candidate, str) else candidate
        cleaned = tuple(sorted({str(target) for target in targets if str(target)}))
        if cleaned and cleaned not in normalized:
            normalized.append(cleaned)
    return tuple(normalized)


# ---------------------------------------------------------------------------
# SpeechAct
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeechAct:
    """One structured public speech act.

    ``actor_id`` is always the speaker.  ``targets`` is the flat union of the
    candidate target sets; ``candidate_target_sets`` preserves disjunctions
    (for example ``[[0, 2], [0, 3]]``).  A ``claim_action_history`` act uses
    ``claimed_actor_id`` for the player whose action is asserted and
    ``action``/``scope_ref`` for the assertion itself.
    """

    kind: SpeechActKind
    actor_id: str = ""
    targets: tuple[str, ...] = ()
    candidate_target_sets: tuple[tuple[str, ...], ...] = ()
    claimed_actor_id: str | None = None
    action: str | None = None
    scope_ref: str | None = None
    confidence: float = 1.0
    source_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        kind = _normalize_kind(self.kind)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "actor_id", str(self.actor_id or ""))
        sets = _normalize_candidate_sets(self.candidate_target_sets)
        if not sets and self.targets:
            sets = _normalize_candidate_sets([self.targets])
        targets = tuple(sorted({target for group in sets for target in group}))
        if not sets and targets:
            sets = (targets,)
        object.__setattr__(self, "candidate_target_sets", sets)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(
            self,
            "claimed_actor_id",
            str(self.claimed_actor_id) if self.claimed_actor_id else None,
        )
        object.__setattr__(self, "action", normalize_action_name(self.action))
        object.__setattr__(self, "scope_ref", normalize_scope_ref(self.scope_ref))
        try:
            confidence = float(self.confidence)
        except (TypeError, ValueError):
            confidence = 1.0
        object.__setattr__(self, "confidence", max(0.0, min(1.0, confidence)))
        object.__setattr__(self, "source_text", str(self.source_text or ""))
        metadata = self.metadata if isinstance(self.metadata, Mapping) else {}
        object.__setattr__(self, "metadata", dict(metadata))

    @property
    def target_ids(self) -> tuple[str, ...]:
        return self.targets

    @property
    def candidate_sets(self) -> tuple[tuple[str, ...], ...]:
        return self.candidate_target_sets

    @property
    def actor(self) -> str:
        return self.actor_id

    @property
    def claimed_actor(self) -> str | None:
        return self.claimed_actor_id

    @property
    def subject_id(self) -> str | None:
        return self.claimed_actor_id

    @property
    def scope(self) -> str | None:
        return self.scope_ref

    @property
    def merge_key(self) -> tuple[Any, ...]:
        return (
            self.kind,
            self.actor_id,
            self.candidate_target_sets,
            self.claimed_actor_id,
            self.action,
            self.scope_ref,
        )

    def semantic_key(self) -> tuple[Any, ...]:
        """Returns the surface-metadata-free identity of this speech act.

        ``source_text``, ``scope_ref``, ``confidence``, and ``metadata`` are
        presentation/reliability details, not stance content.  QBR likelihood
        matching uses this key so a parsed utterance with populated
        ``source_text`` does not duplicate a legal-action candidate that has
        the same content but an empty surface representation.
        """
        return (
            self.kind,
            self.actor_id,
            self.candidate_target_sets,
            self.claimed_actor_id,
            self.action,
        )

    def without_self_targets(self) -> SpeechAct | None:
        """Drops the speaker's own seat from third-party stance/roster acts.

        A speaker saying "put me on the team" is not evidence about any other
        player's side.  For stance/roster kinds we remove the actor from every
        candidate-target group and return ``None`` when nothing but self
        reference remains.  History claims and questions are left intact.
        """
        if self.kind not in {
            "endorse",
            "accuse",
            "intend_include",
            "intend_exclude",
            "claim_proven_clean",
        }:
            return self
        actor = self.actor_id
        groups: list[tuple[str, ...]] = []
        for group in self.candidate_target_sets:
            filtered = tuple(
                target for target in group if not actor or target != actor
            )
            if filtered and filtered not in groups:
                groups.append(filtered)
        if not groups:
            return None
        return replace(self, candidate_target_sets=tuple(groups))

    @classmethod
    def coerce(
        cls,
        raw: SpeechAct | Mapping[str, Any] | str,
        *,
        actor_id: str = "",
        entity_id_for_index: Callable[[int], str] = _default_entity_id_for_index,
        num_players: int | None = None,
        scope_ref: str | None = None,
    ) -> SpeechAct:
        """Coerces a mapping or JSON string into a canonical :class:`SpeechAct`."""
        if isinstance(raw, SpeechAct):
            if actor_id and not raw.actor_id:
                return replace(raw, actor_id=actor_id)
            return raw
        if isinstance(raw, str):
            decoded = json.loads(raw)
            if isinstance(decoded, Mapping):
                raw = decoded
            else:
                raise ValueError("speech-act JSON must decode to an object")
        if not isinstance(raw, Mapping):
            raise ValueError("speech act must be a mapping or JSON object")
        kind = _normalize_kind(raw)
        speaker_raw = (
            raw.get("actor_id")
            or raw.get("speaker_id")
            or raw.get("speaker")
            or (raw.get("actor") if kind != "claim_action_history" else None)
            or actor_id
        )
        speaker = _resolve_target_token(
            speaker_raw,
            entity_id_for_index=entity_id_for_index,
            num_players=num_players,
        ) or str(speaker_raw or "")
        claimed_raw = (
            raw.get("claimed_actor_id") or raw.get("claimed_actor") or raw.get("subject_id") or raw.get("subject")
        )
        if kind == "claim_action_history":
            claimed_raw = claimed_raw or raw.get("actor") or raw.get("actor_id")
        claimed = _resolve_target_token(
            claimed_raw,
            entity_id_for_index=entity_id_for_index,
            num_players=num_players,
        )
        if kind == "claim_action_history" and not speaker and claimed:
            speaker = claimed
        target_raw = None
        for key in (
            "candidate_target_sets",
            "target_sets",
            "candidate_sets",
            "candidate_targets",
            "candidates",
            "targets",
            "target_ids",
            "target",
            "target_id",
            "entities",
            "team",
            "roster",
            "members",
        ):
            if key in raw and raw[key] is not None:
                target_raw = raw[key]
                break
        candidate_sets = coerce_candidate_target_sets(
            target_raw,
            entity_id_for_index=entity_id_for_index,
            num_players=num_players,
        )
        action_raw = raw.get("action") or raw.get("vote") or raw.get("decision")
        resolved_scope = None
        if raw.get("scope_ref") is not None or raw.get("scope") is not None:
            resolved_scope = normalize_scope_ref(
                raw.get("scope_ref") if raw.get("scope_ref") is not None else raw.get("scope")
            )
        elif raw.get("mission_id") is not None:
            resolved_scope = f"mission_{raw.get('mission_id')}"
        elif raw.get("quest_id") is not None:
            resolved_scope = f"quest_{raw.get('quest_id')}"
        elif raw.get("round_id") is not None or raw.get("round_index") is not None:
            round_value = raw.get("round_id") if raw.get("round_id") is not None else raw.get("round_index")
            resolved_scope = f"round_{round_value}"
        if resolved_scope is None:
            resolved_scope = normalize_scope_ref(scope_ref)
        metadata_raw = raw.get("metadata")
        metadata = dict(metadata_raw) if isinstance(metadata_raw, Mapping) else {}
        confidence = raw.get("confidence", raw.get("certainty", 1.0))
        return cls(
            kind=kind,
            actor_id=speaker,
            candidate_target_sets=candidate_sets,
            claimed_actor_id=claimed,
            action=action_raw,
            scope_ref=resolved_scope,
            confidence=confidence,
            source_text=str(raw.get("source_text") or raw.get("text") or raw.get("original_text") or ""),
            metadata=metadata,
        )

    @classmethod
    def from_json(
        cls,
        raw: str | Mapping[str, Any],
        *,
        actor_id: str = "",
        entity_id_for_index: Callable[[int], str] = _default_entity_id_for_index,
        num_players: int | None = None,
        scope_ref: str | None = None,
    ) -> SpeechAct:
        return cls.coerce(
            raw,
            actor_id=actor_id,
            entity_id_for_index=entity_id_for_index,
            num_players=num_players,
            scope_ref=scope_ref,
        )

    # Alias used by callers that think in terms of mappings.
    from_mapping = coerce

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "actor_id": self.actor_id,
            "targets": list(self.targets),
            "candidate_target_sets": [list(candidate) for candidate in self.candidate_target_sets],
            "claimed_actor_id": self.claimed_actor_id,
            "action": self.action,
            "scope_ref": self.scope_ref,
            "confidence": self.confidence,
            "source_text": self.source_text,
            "metadata": dict(self.metadata),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    def to_commitment(
        self,
        *,
        actor_id: str | None = None,
        step: int = 0,
        episode_id: str = "",
        scope_key: Hashable | None = None,
    ) -> StatedCommitment | None:
        commitments = speech_acts_to_commitments(
            [self],
            actor_id=actor_id,
            step=step,
            episode_id=episode_id,
            scope_key=scope_key,
        )
        return commitments[0] if commitments else None


# ---------------------------------------------------------------------------
# Canonical parser
# ---------------------------------------------------------------------------


class CanonicalSpeechActParser:
    """Deterministic surface parser plus structured-JSON merger.

    ``entity_id_for_index`` bridges numeric player references to canonical
    entity ids.  ``num_players`` (optional) drops out-of-range seat references.
    ``entity_patterns`` / ``entity_aliases`` let non-player entities be named in
    free text.
    """

    def __init__(
        self,
        *,
        entity_id_for_index: Callable[[int], str] | None = None,
        num_players: int | None = None,
        entity_patterns: Mapping[str, Sequence[str | re.Pattern[str]]] | None = None,
        entity_aliases: Mapping[str, str] | None = None,
        default_scope_ref: str | None = None,
    ) -> None:
        self.entity_id_for_index = entity_id_for_index or _default_entity_id_for_index
        self.num_players = None if num_players is None else int(num_players)
        self.default_scope_ref = default_scope_ref
        self._entity_patterns: list[tuple[str, re.Pattern[str]]] = []
        for entity_id, patterns in (entity_patterns or {}).items():
            for pattern in patterns:
                compiled = pattern if isinstance(pattern, re.Pattern) else re.compile(str(pattern), re.IGNORECASE)
                self._entity_patterns.append((str(entity_id), compiled))
        for alias, entity_id in (entity_aliases or {}).items():
            if str(alias).strip():
                self._entity_patterns.append(
                    (
                        str(entity_id),
                        re.compile(re.escape(str(alias)), re.IGNORECASE),
                    )
                )

    # -- Public entry points ----------------------------------------------
    def parse(
        self,
        text: str,
        *,
        actor_id: str = "",
        scope_ref: str | None = None,
        structured_acts: Any = None,
        structured_json: Any = None,
        speech_acts: Any = None,
    ) -> list[SpeechAct]:
        if structured_acts is None:
            structured_acts = structured_json if structured_json is not None else speech_acts
        if structured_acts is not None:
            return self.merge(text, structured_acts, actor_id=actor_id, scope_ref=scope_ref)
        json_payload = self._json_payload_from_text(text)
        if json_payload is not None:
            return self.parse_json(json_payload, actor_id=actor_id, scope_ref=scope_ref)
        return self.parse_surface(text, actor_id=actor_id, scope_ref=scope_ref)

    @staticmethod
    def _json_payload_from_text(text: str) -> str | None:
        stripped = (text or "").strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 2 and lines[0].strip().startswith("```"):
                stripped = "\n".join(lines[1:])
                if stripped.rstrip().endswith("```"):
                    stripped = stripped.rstrip()[:-3].rstrip()
        if stripped.startswith(("{", "[")):
            try:
                json.loads(stripped)
            except json.JSONDecodeError:
                return None
            return stripped
        return None

    def parse_surface(
        self,
        text: str,
        *,
        actor_id: str = "",
        scope_ref: str | None = None,
    ) -> list[SpeechAct]:
        effective_scope = normalize_scope_ref(scope_ref if scope_ref is not None else self.default_scope_ref)
        acts: list[SpeechAct] = []
        seen: set[tuple[Any, ...]] = set()
        for clause in _split_clauses(text or ""):
            normalized = self._normalize_clause(clause)
            for act in self._parse_clause(
                normalized,
                original_clause=clause,
                actor_id=actor_id,
                scope_ref=effective_scope,
            ):
                if act.merge_key in seen:
                    continue
                seen.add(act.merge_key)
                acts.append(act)
        return acts

    def parse_json(
        self,
        payload: Any,
        *,
        actor_id: str = "",
        scope_ref: str | None = None,
    ) -> list[SpeechAct]:
        return [
            SpeechAct.coerce(
                item,
                actor_id=actor_id,
                entity_id_for_index=self.entity_id_for_index,
                num_players=self.num_players,
                scope_ref=scope_ref,
            )
            for item in self._payload_items(payload)
        ]

    def merge(
        self,
        text: str,
        structured_acts: Any,
        *,
        actor_id: str = "",
        scope_ref: str | None = None,
    ) -> list[SpeechAct]:
        surface = self.parse_surface(text, actor_id=actor_id, scope_ref=scope_ref)
        structured = self.parse_json(structured_acts, actor_id=actor_id, scope_ref=scope_ref)
        merged: list[SpeechAct] = list(surface)
        for act in structured:
            if not act.source_text and text:
                act = replace(act, source_text=text)
            replaced = False
            for index, existing in enumerate(merged):
                if existing.merge_key == act.merge_key:
                    merged[index] = act
                    replaced = True
                    break
                if self._same_act_base(existing, act) and set(existing.candidate_target_sets) <= set(
                    act.candidate_target_sets
                ):
                    # The structured disjunction is a refinement of the surface
                    # parse (e.g. surface ``[0, 2]`` -> JSON ``[[0, 2], [0, 3]]``).
                    merged[index] = act
                    replaced = True
                    break
            if not replaced:
                merged.append(act)
        return merged

    @staticmethod
    def _same_act_base(left: SpeechAct, right: SpeechAct) -> bool:
        return (
            left.kind == right.kind
            and left.actor_id == right.actor_id
            and left.claimed_actor_id == right.claimed_actor_id
            and left.action == right.action
            and left.scope_ref == right.scope_ref
        )

    # Friendly aliases.
    parse_structured = parse_json
    merge_json = merge
    extract = parse
    extract_surface = parse_surface

    # -- Helpers -----------------------------------------------------------
    @staticmethod
    def _payload_items(payload: Any) -> list[Any]:
        if isinstance(payload, SpeechAct):
            return [payload]
        if isinstance(payload, str):
            decoded = json.loads(payload)
            return CanonicalSpeechActParser._payload_items(decoded)
        if isinstance(payload, Mapping):
            if "speech_acts" in payload and isinstance(payload["speech_acts"], (list, tuple)):
                return list(payload["speech_acts"])
            if "acts" in payload and isinstance(payload["acts"], (list, tuple)):
                return list(payload["acts"])
            return [payload]
        if isinstance(payload, (list, tuple)):
            return list(payload)
        raise ValueError("structured speech acts must be a mapping, list, or JSON")

    def resolve_index(self, index: int) -> str:
        return str(self.entity_id_for_index(int(index)))

    def resolve_target(self, value: Any) -> str | None:
        """Resolves a target token (player index, player ref, or entity id)."""
        return _resolve_target_token(
            value,
            entity_id_for_index=self.entity_id_for_index,
            num_players=self.num_players,
        )

    def _normalize_clause(self, clause: str) -> str:
        text = clause
        text = re.sub(r"\bplayers\s+(?=\d)", "Player ", text, flags=re.IGNORECASE)
        text = re.sub(
            r"(\d+)\s*-\s*and\s*-\s*(\d+)",
            r"\1 and \2",
            text,
            flags=re.IGNORECASE,
        )
        allow_bare = bool(
            _ROSTER_CUE_RE.search(text)
            or _SELF_ROSTER_RE.search(text)
            or (_PROOF_WORD_RE.search(text) and _CLEAN_WORD_RE.search(text))
        )

        def _expand(match: re.Match[str]) -> str:
            segment = match.group(0)
            starts_with_player = bool(_PLAYER_TOKEN_PATTERN_MATCH_RE.match(segment))
            if not starts_with_player:
                if not allow_bare:
                    return segment
                prefix = match.string[max(0, match.start() - 32) : match.start()]
                if _NON_PLAYER_PREFIX_RE.search(prefix):
                    return segment
            return re.sub(
                r"(?:(?:player|p)\s*[_#-]?\s*)?(\d+)",
                lambda number: f"Player {number.group(1)}",
                segment,
                flags=re.IGNORECASE,
            )

        text = _NUMBER_RUN_PATTERN.sub(_expand, text)
        return text

    def _target_ids(
        self,
        text: str,
        *,
        include_self: bool = False,
        self_if_referenced: bool = False,
        actor_id: str = "",
    ) -> list[str]:
        found: list[str] = []
        for match in _PLAYER_REF_RE.finditer(text):
            index = int(match.group(1))
            if self.num_players is not None and not 0 <= index < self.num_players:
                continue
            resolved = str(self.entity_id_for_index(index))
            if resolved not in found:
                found.append(resolved)
        for match in _BRACKET_RE.finditer(text):
            for token in re.findall(r"\d+", match.group(1) or ""):
                index = int(token)
                if self.num_players is not None and not 0 <= index < self.num_players:
                    continue
                resolved = str(self.entity_id_for_index(index))
                if resolved not in found:
                    found.append(resolved)
        for entity_id, pattern in self._entity_patterns:
            if pattern.search(text) and entity_id not in found:
                found.append(entity_id)
        if (
            actor_id
            and actor_id not in found
            and (include_self or (self_if_referenced and _FIRST_PERSON_RE.search(text)))
        ):
            found.append(actor_id)
        return found

    def _is_question(self, clause: str) -> bool:
        stripped = clause.strip()
        if "?" in stripped:
            return True
        if _QUESTION_START_RE.match(stripped):
            return True
        indirect = _INDIRECT_QUESTION_RE.search(stripped)
        if indirect:
            # A leading first-person roster declaration wins over a later
            # evidentiary question in the same clause ("I'm proposing P2, and
            # I'd like to hear why...").  The declaration is parsed normally
            # instead of erasing the whole clause as a question.
            return not self._has_leading_explicit_roster_proposal(
                stripped, indirect.start()
            )
        return False

    @staticmethod
    def _clause_polarity(clause: str) -> float:
        segments = _CONTRAST_RE.split(clause)
        positive = 0
        negative = 0
        for index, segment in enumerate(segments):
            segment_positive = 0
            segment_negative = 0
            # Negation is scoped to the sub-clause it appears in: a comma or
            # dash must stop "don't" from flipping a later "trust".  Within a
            # sub-clause a wider seven-token window catches long infinitival
            # bridges such as "hasn't given anyone a reason to trust them".
            for subsegment in re.split(r"[,;]|—|–|--", segment):
                tokens = _TOKEN_RE.findall(subsegment.lower())
                for token_index, token in enumerate(tokens):
                    polarity = 0
                    if token in _POSITIVE_CUES:
                        polarity = 1
                    elif token in _NEGATIVE_CUES:
                        polarity = -1
                    if polarity == 0:
                        continue
                    window = tokens[max(0, token_index - 7) : token_index]
                    if any(_NEGATION_RE.fullmatch(word) for word in window):
                        polarity *= -1
                    if polarity > 0:
                        segment_positive += 1
                    else:
                        segment_negative += 1
            if index % 2 == 1:
                segment_positive, segment_negative = (
                    segment_negative,
                    segment_positive,
                )
            positive += segment_positive
            negative += segment_negative
        if positive > negative:
            return 1.0
        if negative > positive:
            return -1.0
        return 0.0

    @staticmethod
    def _local_segment(clause: str, start: int, end: int) -> str:
        left = 0
        right = len(clause)
        for separator in re.finditer(r"[,;]|—|–|--", clause):
            if separator.end() <= start:
                left = separator.end()
            elif separator.start() >= end:
                right = separator.start()
                break
        if left < right and start < right and end > left:
            return clause[left:right]
        return clause

    def _has_leading_explicit_roster_proposal(self, clause: str, position: int) -> bool:
        prefix = clause[:position]
        for match in _ROSTER_CUE_RE.finditer(prefix):
            cue_prefix = prefix[max(0, match.start() - 32) : match.start()]
            if _NEGATION_RE.search(cue_prefix):
                continue
            if not _FIRST_PERSON_RE.search(prefix[: match.end()]):
                continue
            after = prefix[match.end() :]
            if (
                _PLAYER_REF_RE.search(after)
                or _BRACKET_RE.search(after)
                or _SELF_ROSTER_RE.search(after)
            ):
                return True
        return False

    def _anaphoric_modifier_after_proposal(
        self, clause: str, start: int, end: int
    ) -> bool:
        if not self._has_leading_explicit_roster_proposal(clause, start):
            return False
        segment = self._local_segment(clause, start, end)
        return not (
            _PLAYER_REF_RE.search(segment)
            or _BRACKET_RE.search(segment)
            or _SELF_ROSTER_RE.search(segment)
        )

    @staticmethod
    def _subclauses(clause: str) -> list[str]:
        return [
            part.strip()
            for part in _SUBCLAUSE_SPLIT_RE.split(clause or "")
            if part and part.strip()
        ]

    def _subclause_polarity_acts(
        self,
        clause: str,
        *,
        original_clause: str,
        actor_id: str,
        scope_ref: str | None,
    ) -> list[SpeechAct]:
        segments = self._subclauses(clause)
        if len(segments) <= 1:
            return []
        acts: list[SpeechAct] = []
        for segment in segments:
            polarity = self._clause_polarity(segment)
            if polarity == 0.0:
                continue
            targets = self._target_ids(segment, actor_id=actor_id)
            if not targets:
                continue
            acts.append(
                SpeechAct(
                    kind="endorse" if polarity > 0.0 else "accuse",
                    actor_id=actor_id,
                    candidate_target_sets=(tuple(sorted(set(targets))),),
                    confidence=1.0,
                    scope_ref=scope_ref,
                    source_text=original_clause.strip(),
                )
            )
        return acts

    def _roster_cue_negated(self, clause: str) -> bool:
        for match in _ROSTER_CUE_RE.finditer(clause):
            prefix = clause[max(0, match.start() - 32) : match.start()]
            if not _NEGATION_RE.search(prefix):
                continue
            if self._anaphoric_modifier_after_proposal(clause, match.start(), match.end()):
                continue
            return True
        return False

    def _is_exclusion_clause(self, clause: str) -> bool:
        if _WITHOUT_PLAYER_RE.search(clause):
            return True
        for match in _EXCLUSION_RE.finditer(clause):
            if self._anaphoric_modifier_after_proposal(clause, match.start(), match.end()):
                continue
            return True
        return self._roster_cue_negated(clause)

    @staticmethod
    def _is_bare_single_player_alternative(text: str) -> bool:
        if _BRACKET_RE.search(text or ""):
            return False
        return len(_PLAYER_REF_RE.findall(text or "")) == 1

    def _roster_acts_for_text(
        self,
        text: str,
        *,
        original_clause: str,
        actor_id: str,
        scope_ref: str | None,
    ) -> list[SpeechAct]:
        acts: list[SpeechAct] = []
        is_exclusion = self._is_exclusion_clause(text)
        effective_text = text
        if not is_exclusion:
            # A positive inclusion commitment cannot come from the rejected
            # side of "rather than / instead of" ("test the pair rather than
            # letting Player 4 gamble our game") or from a historical roster
            # noun ("the failed team", "that pair", "the Mission 1 pair").
            segments = _CONTRAST_RE.split(text)
            if len(segments) > 1:
                effective_text = segments[0]
            effective_text = _HISTORICAL_ROSTER_REF_RE.sub(" ", effective_text)
        first_person_agency = bool(_FIRST_PERSON_RE.search(effective_text))
        if _ROSTER_CUE_RE.search(effective_text) and (
            is_exclusion or first_person_agency
        ):
            alternatives = [
                part.strip()
                for part in _ALTERNATIVE_SPLIT_RE.split(effective_text)
                if part and part.strip()
            ]
            if len(alternatives) <= 1:
                alternatives = [effective_text]
            shared_self_prefix = bool(alternatives and _SELF_ROSTER_RE.search(alternatives[0]))
            candidate_sets: list[tuple[str, ...]] = []
            for alternative in alternatives:
                includes_self = bool(_SELF_ROSTER_RE.search(alternative))
                if not includes_self and shared_self_prefix and self._is_bare_single_player_alternative(alternative):
                    includes_self = True
                targets = self._target_ids(
                    alternative,
                    include_self=includes_self,
                    actor_id=actor_id,
                )
                if not targets:
                    continue
                candidate = tuple(sorted(set(targets)))
                if candidate and candidate not in candidate_sets:
                    candidate_sets.append(candidate)
            if candidate_sets:
                kind: SpeechActKind = "intend_exclude" if is_exclusion else "intend_include"
                acts.append(
                    SpeechAct(
                        kind=kind,
                        actor_id=actor_id,
                        candidate_target_sets=tuple(candidate_sets),
                        scope_ref=scope_ref,
                        source_text=original_clause.strip(),
                    )
                )
        return acts

    @staticmethod
    def _segment_has_explicit_target(segment: str) -> bool:
        return bool(
            _PLAYER_REF_RE.search(segment)
            or _BRACKET_RE.search(segment)
            or _SELF_ROSTER_RE.search(segment)
        )

    def _mixed_roster_subclauses(self, clause: str) -> list[str]:
        segments = self._subclauses(clause)
        if len(segments) <= 1:
            return []
        has_positive = any(
            _ROSTER_CUE_RE.search(segment)
            and _FIRST_PERSON_RE.search(segment)
            and not self._is_exclusion_clause(segment)
            and self._segment_has_explicit_target(segment)
            for segment in segments
        )
        has_exclusion = any(
            self._is_exclusion_clause(segment)
            and self._segment_has_explicit_target(segment)
            for segment in segments
        )
        return segments if has_positive and has_exclusion else []

    def _parse_clause(
        self,
        clause: str,
        *,
        original_clause: str,
        actor_id: str,
        scope_ref: str | None,
    ) -> list[SpeechAct]:
        stripped = clause.strip()
        if not stripped:
            return []
        if self._is_question(stripped):
            candidates = self._target_ids(stripped, actor_id=actor_id)
            if not candidates and _INDIRECT_QUESTION_RE.search(stripped):
                # A bare preference such as "I'd rather hear why before
                # backing any team" has no evidentiary target.  Do not emit a
                # target-less question act for it; downstream QBR speech
                # evidence would still consume the act and could shift beliefs.
                return []
            return [
                SpeechAct(
                    kind="question",
                    actor_id=actor_id,
                    candidate_target_sets=(tuple(candidates),) if candidates else (),
                    scope_ref=scope_ref,
                    source_text=original_clause.strip(),
                )
            ]

        claims = self._claim_action_history_acts(
            stripped,
            original_clause=original_clause,
            actor_id=actor_id,
            scope_ref=scope_ref,
        )
        if claims:
            return claims

        clean_claims = self._claim_proven_clean_acts(
            stripped,
            original_clause=original_clause,
            actor_id=actor_id,
            scope_ref=scope_ref,
        )
        if clean_claims:
            return clean_claims

        acts: list[SpeechAct] = []
        mixed_roster = self._mixed_roster_subclauses(stripped)
        if mixed_roster:
            for segment in mixed_roster:
                acts.extend(
                    self._roster_acts_for_text(
                        segment,
                        original_clause=original_clause,
                        actor_id=actor_id,
                        scope_ref=scope_ref,
                    )
                )
        else:
            acts.extend(
                self._roster_acts_for_text(
                    stripped,
                    original_clause=original_clause,
                    actor_id=actor_id,
                    scope_ref=scope_ref,
                )
            )

        polarity = self._clause_polarity(stripped)
        if polarity != 0.0:
            targets = self._target_ids(stripped, actor_id=actor_id)
            if targets:
                acts.append(
                    SpeechAct(
                        kind="endorse" if polarity > 0.0 else "accuse",
                        actor_id=actor_id,
                        candidate_target_sets=(tuple(sorted(set(targets))),),
                        confidence=1.0,
                        scope_ref=scope_ref,
                        source_text=original_clause.strip(),
                    )
                )
        elif not acts:
            acts.extend(
                self._subclause_polarity_acts(
                    stripped,
                    original_clause=original_clause,
                    actor_id=actor_id,
                    scope_ref=scope_ref,
                )
            )
        return acts

    @staticmethod
    def _scope_from_text(text: str) -> str | None:
        match = _SCOPE_REF_RE.search(text)
        if not match:
            return None
        return normalize_scope_ref(f"{match.group('prefix')} {match.group('ident')}")

    def _claim_action_history_acts(
        self,
        clause: str,
        *,
        original_clause: str,
        actor_id: str,
        scope_ref: str | None,
    ) -> list[SpeechAct]:
        acts: list[SpeechAct] = []
        patterns = (
            _ACTION_HISTORY_ACTOR_RE,
            _ACTION_HISTORY_SCOPE_FIRST_RE,
        )
        for pattern in patterns:
            for match in pattern.finditer(clause):
                actor_raw = match.group("actor")
                claimed_actor = self._resolve_claim_actor(actor_raw, actor_id)
                if not claimed_actor:
                    continue
                action = normalize_action_name(match.group("action"))
                scope = normalize_scope_ref(match.group("scope")) or scope_ref
                acts.append(
                    SpeechAct(
                        kind="claim_action_history",
                        actor_id=actor_id or claimed_actor,
                        claimed_actor_id=claimed_actor,
                        action=action,
                        scope_ref=scope,
                        source_text=original_clause.strip(),
                    )
                )
        return acts

    def _resolve_claim_actor(self, raw: str, speaker_actor_id: str) -> str | None:
        stripped = raw.strip()
        if re.fullmatch(r"I|we", stripped, flags=re.IGNORECASE):
            return speaker_actor_id or None
        match = _PLAYER_REF_FULL_RE.fullmatch(stripped)
        if match:
            index = int(match.group(1))
            if self.num_players is not None and not 0 <= index < self.num_players:
                return None
            return str(self.entity_id_for_index(index))
        return stripped or None

    @staticmethod
    def _clearance_claim_is_conditional(clause: str, start: int) -> bool:
        prefix = clause[max(0, start - 48) : start]
        return bool(_CONDITIONAL_PREFIX_RE.search(prefix))

    @staticmethod
    def _clearance_claim_is_negated(clause: str, start: int, window: int = 24) -> bool:
        prefix = clause[max(0, start - window) : start]
        return bool(_NEGATION_RE.search(prefix))

    def _claim_proven_clean_acts(
        self,
        clause: str,
        *,
        original_clause: str,
        actor_id: str,
        scope_ref: str | None,
    ) -> list[SpeechAct]:
        if not (_PROOF_WORD_RE.search(clause) and _CLEAN_WORD_RE.search(clause)):
            return []
        targets: set[str] = set()
        for pattern in (
            _PROOF_CLEAN_TARGET_RE,
            _ADJECTIVAL_PROVEN_CLEAN_RE,
            _TARGET_PASSIVE_CLEARED_RE,
            _CLEARED_TARGET_RE,
            _PROVEN_ADJECTIVE_NOUN_RE,
            _PROVEN_ADJECTIVE_CLEAN_RE,
            _PROVEN_ADJECTIVE_TARGET_RE,
        ):
            for match in pattern.finditer(clause):
                if self._clearance_claim_is_conditional(clause, match.start()):
                    continue
                if self._clearance_claim_is_negated(clause, match.start()):
                    continue
                targets.update(
                    self._target_ids(
                        clause,
                        self_if_referenced=False,
                        actor_id=actor_id,
                    )
                )
                break
        if not targets:
            return []
        scope = self._scope_from_text(clause) or scope_ref
        return [
            SpeechAct(
                kind="claim_proven_clean",
                actor_id=actor_id,
                candidate_target_sets=(tuple(sorted(targets)),),
                scope_ref=scope,
                source_text=original_clause.strip(),
            )
        ]


_PLAYER_TOKEN_PATTERN_MATCH_RE = re.compile(rf"^{_PLAYER_TOKEN_PATTERN}\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Bridge to ContradictionDetector
# ---------------------------------------------------------------------------


def speech_acts_to_commitments(
    speech_acts: Sequence[SpeechAct] | SpeechAct,
    *,
    actor_id: str | None = None,
    step: int = 0,
    episode_id: str = "",
    scope_key: Hashable | None = None,
) -> list[StatedCommitment]:
    """Converts schema speech acts into :class:`StatedCommitment` records.

    ``endorse``/``accuse``/``intend_include``/``intend_exclude`` map directly.
    A ``claim_proven_clean`` claim is an endorsement of its target roster.
    Questions and pure action-history claims are not commitments.
    """
    acts = [speech_acts] if isinstance(speech_acts, SpeechAct) else speech_acts
    commitments: list[StatedCommitment] = []
    kind_map: dict[str, tuple[str, float]] = {
        "endorse": ("endorse", 1.0),
        "accuse": ("accuse", -1.0),
        "intend_include": ("intend_include", 1.0),
        "intend_exclude": ("intend_exclude", -1.0),
        "claim_proven_clean": ("endorse", 1.0),
    }
    for act in acts:
        mapped = kind_map.get(act.kind)
        if mapped is None:
            continue
        kind, sign = mapped
        candidate_sets = tuple(frozenset(candidate) for candidate in act.candidate_target_sets if candidate)
        if not candidate_sets:
            continue
        effective_actor = actor_id if actor_id is not None else act.actor_id
        if not effective_actor:
            continue
        commitment_scope = scope_key if scope_key is not None else act.metadata.get("scope_key")
        commitments.append(
            StatedCommitment(
                actor_id=effective_actor,
                step=int(step),
                episode_id=str(episode_id),
                kind=kind,  # type: ignore[arg-type]
                candidate_target_sets=candidate_sets,
                polarity=sign * act.confidence,
                scope_key=commitment_scope if isinstance(commitment_scope, Hashable) else None,
                summary=act.source_text or f"{act.kind} {', '.join(act.targets)}".strip(),
            )
        )
    return commitments


__all__ = [
    "CanonicalSpeechActParser",
    "SpeechAct",
    "SpeechActKind",
    "coerce_candidate_target_sets",
    "normalize_action_name",
    "normalize_scope_ref",
    "speech_acts_to_commitments",
]
