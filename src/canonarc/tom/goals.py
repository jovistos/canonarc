"""POV-conditioned abductive goal and motive inversion (Layer 3).

``infer_actor_goals`` is an AutoToM-inspired action-to-goal inverter that pulls
observed actor actions from the observer's single POV and attributed actor
beliefs from a nested POV, scores closed/open hypothesis likelihoods with one or
two structured JSON LLM calls, and performs the Bayesian update in NumPy.

Everything here consumes only the public :class:`~canonarc.engine.timeline.Timeline`
surface (never ``timeline.store``) and never mutates the SQLite schema.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..engine.config import RetrievalQuery
from ..epistemics import POVSpec
from ..extractors import call_and_parse_json, strip_json_fences
from ..keys import edge_subject_key
from ..models import EpistemicUpdate
from .types import RecapLinkerClient

if TYPE_CHECKING:
    from ..engine.timeline import Timeline

GoalInferenceClient = RecapLinkerClient

_GOAL_SYSTEM_PROMPT = (
    "You are a precise, calibrated abductive theory-of-mind reasoner. "
    "You infer hidden goals, motives, or identities strictly from the evidence "
    "available to the given observer. Never invent unseen facts. "
    "Give comparative, calibrated likelihoods rather than verbalized certainty. "
    "Return strict JSON only."
)


# POV-conditioned LLM action-to-goal inversion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoalInferenceResult:
    """Structured posterior from :func:`infer_actor_goals`."""

    observer_id: str
    actor_id: str
    hypotheses: tuple[str, ...] = ()
    posterior: dict[str, float] = field(default_factory=dict)
    prior: dict[str, float] = field(default_factory=dict)
    likelihoods: dict[str, float] = field(default_factory=dict)
    entropy: float = 0.0
    normalized_entropy: float = 0.0
    map_hypothesis: str = ""
    committed: bool = False
    updates: tuple[EpistemicUpdate, ...] = ()
    evidence_episode_ids: tuple[str, ...] = ()
    attributed_belief_episode_ids: tuple[str, ...] = ()
    open_set: bool = False


def _episode_involves(episode: Any, actor_id: str) -> bool:
    participants = getattr(episode, "participants", None) or {}
    return actor_id in participants


@dataclass(frozen=True)
class _ActionEvidence:
    episode_id: str
    step: int
    predicate: str
    summary: str


def _collect_pov_evidence(
    timeline: Timeline,
    *,
    observer_id: str,
    actor_id: str,
    max_episodes: int,
) -> tuple[list[_ActionEvidence], list[_ActionEvidence], int]:
    """Two POV queries (Gotcha #1): observed actions and attributed actor beliefs."""
    snapshot = timeline.snapshot()
    step = int(snapshot.step)
    query_step = step + 1

    def _query(pov: POVSpec) -> list[Any]:
        context = timeline.retrieve_context(
            query_step,
            RetrievalQuery(
                pov=pov,
                top_k_episodes=max_episodes,
                top_k_voice=0,
                fallback_on_empty_mentions="all",
                skip_semantic_scoring=True,
            ),
        )
        return list(getattr(context, "episodes", ()) or ())

    observed = [
        event
        for event in _query(
            POVSpec.single(
                observer_id,
                epistemic_default="closed",
                include_epistemic_gaps=True,
            )
        )
        if _episode_involves(event, actor_id)
    ]
    attributed = _query(
        POVSpec.nested(
            observer_id,
            actor_id,
            epistemic_default="closed",
            include_epistemic_gaps=True,
        )
    )

    def _to_evidence(events: Sequence[Any]) -> list[_ActionEvidence]:
        ordered = sorted(
            events,
            key=lambda event: (
                int(getattr(event, "step", 0)),
                int(getattr(event, "seq", 0)),
                str(getattr(event, "episode_id", "")),
            ),
        )
        return [
            _ActionEvidence(
                episode_id=str(getattr(event, "episode_id", "")),
                step=int(getattr(event, "step", 0)),
                predicate=str(getattr(event, "predicate", "")),
                summary=str(getattr(event, "summary", "")),
            )
            for event in ordered
        ]

    return _to_evidence(observed), _to_evidence(attributed), step


def _format_evidence(evidence: Sequence[_ActionEvidence]) -> str:
    if not evidence:
        return "- (none)"
    return "\n".join(
        f"- [{entry.episode_id}] step {entry.step} ({entry.predicate}): {entry.summary}" for entry in evidence
    )


def _build_hypothesis_prompt(
    *,
    observer_id: str,
    actor_id: str,
    actions: Sequence[_ActionEvidence],
    beliefs: Sequence[_ActionEvidence],
    max_hypotheses: int,
    null_hypothesis: str | None,
) -> str:
    lines = [
        "Infer plausible hidden goals, motives, or identities that would explain the actor's observed behavior from the OBSERVER's point of view.",
        "",
        f"Observer: {observer_id}",
        f"Actor: {actor_id}",
        "",
        "Observed actor actions (only events the observer witnessed or learned about):",
        _format_evidence(actions),
        "",
        "What the observer believes the actor knew or believed at those times:",
        _format_evidence(beliefs),
        "",
        "Instructions:",
        f"- Propose up to {max_hypotheses} distinct candidate hypotheses.",
        "- Each hypothesis must be a short, concrete phrase (a hidden goal, motive, loyalty, or identity).",
        "- Do NOT include a routine/no-hidden-agenda baseline; it is added automatically.",
        "- Do not invent events not listed above.",
        "",
        "Return strict JSON:",
        '{"hypotheses": ["<hypothesis>", "..."]}',
    ]
    if null_hypothesis:
        lines.append(f"(The system will separately add the null hypothesis: {null_hypothesis!r}.)")
    return "\n".join(lines)


def _build_likelihood_prompt(
    *,
    observer_id: str,
    actor_id: str,
    actions: Sequence[_ActionEvidence],
    beliefs: Sequence[_ActionEvidence],
    hypotheses: Sequence[str],
) -> str:
    hypothesis_lines = "\n".join(f"{index + 1}. {hypothesis}" for index, hypothesis in enumerate(hypotheses))
    return "\n".join(
        [
            "Score how well each candidate hypothesis explains the actor's observed behavior, given what the observer believes the actor knew.",
            "",
            f"Observer: {observer_id}",
            f"Actor: {actor_id}",
            "",
            "Observed actor actions:",
            _format_evidence(actions),
            "",
            "Actor beliefs attributed by the observer:",
            _format_evidence(beliefs),
            "",
            "Candidate hypotheses:",
            hypothesis_lines,
            "",
            "Instructions:",
            "- For each hypothesis return a likelihood in [0, 1]: how probable the observed action pattern is if that hypothesis were true.",
            "- These are relative likelihoods, not guaranteed probabilities; use the full range and keep them calibrated.",
            "- Include every hypothesis exactly once using its exact text.",
            "- Do not invent evidence.",
            "",
            "Return strict JSON:",
            '{"likelihoods": [{"hypothesis": "<exact text>", "likelihood": 0.0, "rationale": "<short>"}]}',
        ]
    )


def _parse_json_payload(raw: Any) -> Any:
    payload = raw
    if isinstance(payload, str):
        cleaned = strip_json_fences(payload)
        if not cleaned:
            return None
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
    return payload


def _parse_hypotheses(raw: Any) -> list[str]:
    payload = _parse_json_payload(raw)
    if isinstance(payload, Mapping):
        items = payload.get("hypotheses")
        if items is None:
            items = payload.get("candidate_hypotheses")
    elif isinstance(payload, list):
        items = payload
    else:
        return []
    if not isinstance(items, list):
        return []
    hypotheses: list[str] = []
    for item in items:
        text: str | None = None
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, Mapping):
            candidate = item.get("hypothesis") or item.get("goal") or item.get("label")
            if isinstance(candidate, str):
                text = candidate.strip()
        if text and text not in hypotheses:
            hypotheses.append(text)
    return hypotheses


def _parse_likelihoods(raw: Any, hypotheses: Sequence[str]) -> dict[str, float | None]:
    payload = _parse_json_payload(raw)
    if isinstance(payload, Mapping):
        inner: Any = payload
        for key in ("likelihoods", "scores", "likelihood_scores"):
            if key in payload:
                inner = payload[key]
                break
    elif isinstance(payload, list):
        inner = payload
    else:
        return {hypothesis: None for hypothesis in hypotheses}

    values: dict[str, float] = {}
    if isinstance(inner, Mapping):
        for key, value in inner.items():
            if not isinstance(key, str):
                continue
            numeric = _coerce_likelihood(value)
            if numeric is not None:
                values[key.strip()] = numeric
    elif isinstance(inner, list):
        for item in inner:
            if not isinstance(item, Mapping):
                continue
            hypothesis_text = item.get("hypothesis") or item.get("goal") or item.get("label")
            if not isinstance(hypothesis_text, str):
                continue
            numeric = _coerce_likelihood(
                item.get("likelihood")
                if "likelihood" in item
                else item.get(
                    "score",
                    item.get("probability", item.get("likelihood_score")),
                )
            )
            if numeric is not None:
                values[hypothesis_text.strip()] = numeric

    lowered = {key.lower(): value for key, value in values.items()}
    result: dict[str, float | None] = {}
    for hypothesis in hypotheses:
        if hypothesis in values:
            result[hypothesis] = values[hypothesis]
        else:
            result[hypothesis] = lowered.get(hypothesis.lower())
    return result


def _coerce_likelihood(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric < 0.0:
        return None
    return min(1.0, numeric)


def _invoke_goal_client(
    client: GoalInferenceClient,
    prompt: str,
    *,
    max_tokens: int | None,
    temperature: float | None,
    max_retries: int = 1,
) -> Any:
    def _parse_strict(content: str) -> Any:
        cleaned = strip_json_fences(content)
        if not cleaned:
            raise ValueError("Empty JSON response from goal inference client.")
        return json.loads(cleaned)

    try:
        parsed, _, _ = call_and_parse_json(
            client,
            prompt,
            _parse_strict,
            system_prompt=_GOAL_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
        )
        return parsed
    except Exception:  # noqa: BLE001
        return None


def _normalize_prior(hypotheses: Sequence[str], prior: Mapping[str, float] | None) -> np.ndarray:
    count = len(hypotheses)
    if prior is None:
        return np.full(count, 1.0 / count, dtype=float)
    values = np.empty(count, dtype=float)
    for index, hypothesis in enumerate(hypotheses):
        if hypothesis in prior:
            raw = float(prior[hypothesis])
        else:
            raw = 1e-6
        if not math.isfinite(raw) or raw < 0.0:
            raise ValueError(f"prior value for {hypothesis!r} must be finite and >= 0")
        values[index] = raw
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("prior must have positive total mass over hypotheses")
    return values / total


def _build_goal_updates(
    *,
    observer_id: str,
    actor_id: str,
    relation_type: str,
    hypotheses: Sequence[str],
    posterior: Mapping[str, float],
    map_hypothesis: str,
    entropy: float,
    normalized_entropy: float,
    evidence_ids: Sequence[str],
    belief_ids: Sequence[str],
    step: int,
) -> EpistemicUpdate:
    payload: dict[str, Any] = {
        "relation_type": relation_type,
        "map_hypothesis": map_hypothesis,
        "posterior": {hypothesis: float(posterior.get(hypothesis, 0.0)) for hypothesis in hypotheses},
        "entropy": float(entropy),
        "normalized_entropy": float(normalized_entropy),
    }
    return EpistemicUpdate(
        scope="chain",
        observer_chain=[observer_id],
        target_type="edge",
        target_key=edge_subject_key(observer_id, actor_id, relation_type),
        status="active",
        source="inference",
        as_of_step=step,
        believed_payload=payload,
        metadata={
            "method": "infer_actor_goals",
            "evidence_episode_ids": list(evidence_ids),
            "attributed_belief_episode_ids": list(belief_ids),
            "hypothesis_count": len(hypotheses),
        },
    )


def _resolve_goal_hypotheses(
    client: GoalInferenceClient,
    *,
    observer_id: str,
    actor_id: str,
    actions: Sequence[_ActionEvidence],
    attributed_beliefs: Sequence[_ActionEvidence],
    candidate_hypotheses: Sequence[str],
    num_generated_hypotheses: int,
    null_hypothesis: str | None,
    max_tokens: int | None,
    llm_temperature: float | None,
) -> tuple[list[str], bool]:
    """Resolves explicit or LLM-generated candidate hypotheses plus optional null."""
    open_set = False
    explicit = list(
        dict.fromkeys(
            str(hypothesis).strip()
            for hypothesis in candidate_hypotheses
            if isinstance(hypothesis, str) and str(hypothesis).strip()
        )
    )
    if not explicit:
        open_set = True
        if not actions:
            return [], True
        generated_raw = _invoke_goal_client(
            client,
            _build_hypothesis_prompt(
                observer_id=observer_id,
                actor_id=actor_id,
                actions=actions,
                beliefs=attributed_beliefs,
                max_hypotheses=max(1, int(num_generated_hypotheses)),
                null_hypothesis=null_hypothesis,
            ),
            max_tokens=max_tokens,
            temperature=llm_temperature,
        )
        generated = _parse_hypotheses(generated_raw)
        explicit = list(
            dict.fromkeys(generated[: max(1, int(num_generated_hypotheses))])
        )

    hypotheses = list(explicit)
    if null_hypothesis and null_hypothesis not in hypotheses:
        hypotheses.append(null_hypothesis)
    return list(dict.fromkeys(hypotheses)), open_set


def _score_goal_likelihoods(
    client: GoalInferenceClient,
    *,
    observer_id: str,
    actor_id: str,
    actions: Sequence[_ActionEvidence],
    attributed_beliefs: Sequence[_ActionEvidence],
    hypotheses: Sequence[str],
    likelihood_floor: float,
    max_tokens: int | None,
    llm_temperature: float | None,
) -> np.ndarray:
    """Computes per-hypothesis likelihoods from observed actions via LLM scoring."""
    if not actions:
        return np.ones(len(hypotheses), dtype=float)
    raw_likelihoods = _invoke_goal_client(
        client,
        _build_likelihood_prompt(
            observer_id=observer_id,
            actor_id=actor_id,
            actions=actions,
            beliefs=attributed_beliefs,
            hypotheses=hypotheses,
        ),
        max_tokens=max_tokens,
        temperature=llm_temperature,
    )
    parsed_likelihoods = _parse_likelihoods(raw_likelihoods, hypotheses)
    return np.array(
        [
            max(float(likelihood_floor), parsed_likelihoods[hypothesis] or 0.0)
            for hypothesis in hypotheses
        ],
        dtype=float,
    )


def _compute_goal_posterior(
    hypotheses: Sequence[str],
    likelihoods: np.ndarray,
    *,
    prior: Mapping[str, float] | None,
    likelihood_floor: float,
    posterior_temperature: float,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    """Combines normalized prior and likelihoods into posterior weights and entropy."""
    prior_values = _normalize_prior(hypotheses, prior)
    with np.errstate(divide="ignore"):
        log_prior = np.log(prior_values)
        log_likelihood = np.log(np.clip(likelihoods, likelihood_floor, 1.0))
    log_posterior = log_prior + log_likelihood / float(posterior_temperature)
    max_log = float(np.max(log_posterior))
    if not math.isfinite(max_log):
        log_posterior = log_prior
        max_log = float(np.max(log_posterior))
    weights = np.exp(log_posterior - max_log)
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0.0:
        weights = np.full(len(hypotheses), 1.0 / len(hypotheses), dtype=float)
    else:
        weights = weights / total

    entropy = float(-np.sum(weights[weights > 0.0] * np.log(weights[weights > 0.0])))
    normalized_entropy = (
        float(entropy / math.log(len(hypotheses))) if len(hypotheses) > 1 else 0.0
    )
    map_index = int(np.argmax(weights))
    return prior_values, weights, entropy, normalized_entropy, map_index


def infer_actor_goals(
    timeline: Timeline,
    *,
    observer_id: str,
    actor_id: str,
    client: GoalInferenceClient,
    candidate_hypotheses: Sequence[str] = (),
    num_generated_hypotheses: int = 4,
    null_hypothesis: str | None = "routine behavior / no hidden agenda",
    max_episodes: int = 20,
    prior: Mapping[str, float] | None = None,
    likelihood_floor: float = 1e-3,
    posterior_temperature: float = 1.0,
    commit_entropy_threshold: float = 0.5,
    min_posterior: float = 0.65,
    relation_type: str = "inferred_goal",
    apply: bool = False,
    max_tokens: int | None = 1024,
    llm_temperature: float | None = 0.0,
) -> GoalInferenceResult:
    """Infers an actor's hidden goal/identity from an observer's POV.

    Closed-set callers pass ``candidate_hypotheses`` and pay **one** JSON LLM
    call.  Open-set callers (no candidates) pay **two** calls: one to propose
    hypotheses and one to score likelihoods.  The Bayesian update itself is
    exact NumPy math.
    """
    if not math.isfinite(float(posterior_temperature)) or float(posterior_temperature) <= 0.0:
        raise ValueError("posterior_temperature must be finite and > 0")
    if not (0.0 < float(likelihood_floor) <= 1.0):
        raise ValueError("likelihood_floor must be in (0, 1]")
    if int(max_episodes) < 1:
        raise ValueError("max_episodes must be >= 1")
    if not math.isfinite(float(commit_entropy_threshold)) or not (0.0 <= float(commit_entropy_threshold) <= 1.0):
        raise ValueError("commit_entropy_threshold must be in [0, 1]")

    actions, attributed_beliefs, step = _collect_pov_evidence(
        timeline,
        observer_id=observer_id,
        actor_id=actor_id,
        max_episodes=int(max_episodes),
    )
    hypotheses, open_set = _resolve_goal_hypotheses(
        client,
        observer_id=observer_id,
        actor_id=actor_id,
        actions=actions,
        attributed_beliefs=attributed_beliefs,
        candidate_hypotheses=candidate_hypotheses,
        num_generated_hypotheses=num_generated_hypotheses,
        null_hypothesis=null_hypothesis,
        max_tokens=max_tokens,
        llm_temperature=llm_temperature,
    )
    if not hypotheses:
        return GoalInferenceResult(
            observer_id=observer_id,
            actor_id=actor_id,
            open_set=open_set,
        )

    evidence_ids = tuple(entry.episode_id for entry in actions)
    belief_ids = tuple(entry.episode_id for entry in attributed_beliefs)
    likelihoods = _score_goal_likelihoods(
        client,
        observer_id=observer_id,
        actor_id=actor_id,
        actions=actions,
        attributed_beliefs=attributed_beliefs,
        hypotheses=hypotheses,
        likelihood_floor=likelihood_floor,
        max_tokens=max_tokens,
        llm_temperature=llm_temperature,
    )
    prior_values, weights, entropy, normalized_entropy, map_index = _compute_goal_posterior(
        hypotheses,
        likelihoods,
        prior=prior,
        likelihood_floor=likelihood_floor,
        posterior_temperature=posterior_temperature,
    )
    map_hypothesis = hypotheses[map_index]
    posterior = {hypothesis: float(weights[index]) for index, hypothesis in enumerate(hypotheses)}
    likelihood_map = {hypothesis: float(likelihoods[index]) for index, hypothesis in enumerate(hypotheses)}
    prior_map = {hypothesis: float(prior_values[index]) for index, hypothesis in enumerate(hypotheses)}

    confident = normalized_entropy <= float(commit_entropy_threshold) or float(weights[map_index]) >= float(
        min_posterior
    )
    updates: tuple[EpistemicUpdate, ...] = ()
    if confident:
        updates = (
            _build_goal_updates(
                observer_id=observer_id,
                actor_id=actor_id,
                relation_type=relation_type,
                hypotheses=hypotheses,
                posterior=posterior,
                map_hypothesis=map_hypothesis,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
                evidence_ids=evidence_ids,
                belief_ids=belief_ids,
                step=step,
            ),
        )

    committed = False
    if apply and updates:
        timeline.epistemics.record(step, list(updates))
        committed = True

    return GoalInferenceResult(
        observer_id=observer_id,
        actor_id=actor_id,
        hypotheses=tuple(hypotheses),
        posterior=posterior,
        prior=prior_map,
        likelihoods=likelihood_map,
        entropy=entropy,
        normalized_entropy=normalized_entropy,
        map_hypothesis=map_hypothesis,
        committed=committed,
        updates=updates,
        evidence_episode_ids=evidence_ids,
        attributed_belief_episode_ids=belief_ids,
        open_set=open_set,
    )


__all__ = [
    "GoalInferenceClient",
    "GoalInferenceResult",
    "infer_actor_goals",
]
