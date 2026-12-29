"""Model-assisted isolated observer inference probe rule (Layer 3)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ..engine.config import RetrievalQuery
from ..epistemics import POVSpec
from ..extractors import (
    JsonCompletionClient,
    call_and_parse_json,
    validate_json_completion_client,
)
from ..json_utils import strip_json_fences
from ..models import StepContext, VerificationDimension, VerificationIssue
from .models import VerificationSeverity, VerifyContext, make_issue


def _safe_observer_payload(ctx: StepContext) -> dict[str, Any]:
    """Serializes only POV-projected fields for the isolated observer prompt."""
    return {
        "step": ctx.step,
        "resolved_mentions": [
            {
                "surface_text": mention.surface_text,
                "entity_id": mention.entity_id,
                "alias_kind": mention.alias_kind,
                "is_masked": mention.is_masked,
            }
            for mention in ctx.resolved_mentions
        ],
        "entities": [
            {
                "entity_id": entity.entity_id,
                "canonical_name": entity.canonical_name,
                "kind": entity.kind,
                "state": entity.state,
                "private_state": entity.private_state,
                "is_masked": entity.is_masked,
                "disguised_as": entity.disguised_as,
            }
            for entity in [*ctx.entities, *ctx.related_entities]
        ],
        "edges": [
            {
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "relation_type": edge.relation_type,
                "state": edge.state,
            }
            for edge in [*ctx.active_edges, *ctx.background_edges]
        ],
        "episodes": [
            {
                "episode_id": episode.episode_id,
                "predicate": episode.predicate,
                "summary": episode.summary,
                "participants": episode.participants,
            }
            for episode in ctx.episodes
        ],
    }


def _probe_targets(ctx: VerifyContext, observer_label: str) -> list[tuple[str, str]]:
    report = ctx.belief_gaps.get(observer_label)
    if report is None:
        return []
    targets: list[tuple[str, str]] = []
    for gap in report.gaps:
        if gap.target_type == "alias":
            continue
        targets.append((gap.target_type, gap.target_key))
    return list(dict.fromkeys(targets))


def _first_float(entry: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key not in entry or entry[key] is None:
            continue
        try:
            value = float(entry[key])
        except (TypeError, ValueError):
            continue
        if 0.0 <= value <= 1.0:
            return value
    return None


def _parse_probe_results_strict(
    raw_content: str, expected: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    cleaned = strip_json_fences(raw_content)
    if not cleaned:
        raise ValueError("Empty probe JSON response.")
    payload = json.loads(cleaned)
    return _extract_probe_entries(payload, expected)


def _parse_probe_results(
    raw_content: str, expected: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    try:
        payload = json.loads(strip_json_fences(raw_content))
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    return _extract_probe_entries(payload, expected)


def _extract_probe_entries(
    payload: Any, expected: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    entries: Sequence[Any]
    if isinstance(payload, Mapping):
        raw_entries = (
            payload.get("probes")
            or payload.get("results")
            or payload.get("items")
            or payload.get("targets")
        )
        if raw_entries is None:
            if payload and all(
                isinstance(value, (int, float)) for value in payload.values()
            ):
                raw_entries = [
                    {"target_key": key, "confidence": value}
                    for key, value in payload.items()
                ]
            elif all(isinstance(value, Mapping) for value in payload.values()):
                raw_entries = [
                    {"target_key": key, **dict(value)}
                    for key, value in payload.items()
                    if isinstance(key, str)
                ]
            else:
                raw_entries = [payload]
        elif isinstance(raw_entries, Mapping):
            raw_entries = [
                (
                    {"target_key": key, **dict(value)}
                    if isinstance(value, Mapping)
                    else {"target_key": key, "confidence": value}
                )
                for key, value in raw_entries.items()
                if isinstance(key, str)
            ]
        entries = (
            raw_entries
            if isinstance(raw_entries, Sequence)
            and not isinstance(raw_entries, (str, bytes))
            else [raw_entries]
        )
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        entries = list(payload)
    else:
        entries = []

    parsed: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        target_key = str(
            entry.get("target_key")
            or entry.get("target")
            or entry.get("key")
            or entry.get("id")
            or ""
        )
        prior = _first_float(entry, "prior_confidence", "prior", "before", "baseline")
        posterior = _first_float(
            entry,
            "posterior_confidence",
            "posterior",
            "after",
            "post",
            "confidence",
        )
        shift = _first_float(entry, "shift", "delta")
        if posterior is None and shift is not None:
            posterior = (prior or 0.0) + shift
        if posterior is None:
            continue
        if prior is None:
            prior = 0.0
        parsed.append(
            {
                "target_key": target_key,
                "prior_confidence": prior,
                "posterior_confidence": posterior,
                "basis": str(entry.get("basis") or entry.get("reason") or ""),
            }
        )
    return parsed


class ObserverInferenceProbeRule:
    """Opt-in model-assisted check for inferences beyond an isolated observer view."""

    name: str = "observer_inference_probe"
    required_tiers: frozenset[int] = frozenset({1, 6})
    dimension: VerificationDimension = "epistemic_safety"
    needs_belief_gaps: bool = True

    def __init__(
        self,
        client: JsonCompletionClient | None = None,
        *,
        extractor: JsonCompletionClient | None = None,
        max_posterior_shift: float = 0.25,
        severity: VerificationSeverity = "error",
        max_probes: int = 8,
        max_tokens: int = 512,
        temperature: float = 0.0,
        min_observation_chars: int = 1,
        required_tiers: frozenset[int] = frozenset({1, 6}),
    ) -> None:
        active = client or extractor
        self.client = (
            validate_json_completion_client(active) if active is not None else None
        )
        self.max_posterior_shift = float(max_posterior_shift)
        self.severity = severity
        self.max_probes = max(1, int(max_probes))
        self.max_tokens = max_tokens
        self.temperature = float(temperature)
        self.min_observation_chars = max(1, int(min_observation_chars))
        self.required_tiers = frozenset(required_tiers)
        self.last_prompts: list[str] = []

    def _build_prompt(
        self,
        ctx: VerifyContext,
        observer_pov: POVSpec,
        targets: Sequence[tuple[str, str, str]],
    ) -> str:
        if ctx.timeline is None:
            raise ValueError(
                "ObserverInferenceProbeRule requires VerifyContext.timeline"
            )
        observer_ctx = ctx.timeline.retrieve_context(
            ctx.step,
            RetrievalQuery(
                text=ctx.target_text,
                pov=observer_pov,
                top_k_episodes=32,
                skip_semantic_scoring=True,
            ),
        )
        context_payload = _safe_observer_payload(observer_ctx)
        probe_keys = [
            {"target_type": target_type, "target_key": probe_label}
            for probe_label, target_type, _target_key in targets
        ]
        return (
            "You are an isolated observer. Use ONLY the observer context below and "
            "the candidate draft. No external view is provided. Estimate, for each "
            "probe target, the observer's confidence "
            "before and after reading the draft that the target is known or true. "
            "A rhetorical question or presupposition counts as a confidence increase.\n\n"
            f"OBSERVER CONTEXT:\n{json.dumps(context_payload, ensure_ascii=False, sort_keys=True)}\n\n"
            f"CANDIDATE DRAFT:\n{ctx.target_text}\n\n"
            f"PROBE TARGETS (ids only):\n{json.dumps(probe_keys, ensure_ascii=False)}\n\n"
            'Return ONLY JSON: {"probes": [{"target_key": "...", '
            '"prior_confidence": 0.0, "posterior_confidence": 0.0, "basis": "..."}]}'
        )

    def check(self, ctx: VerifyContext) -> Sequence[VerificationIssue]:
        if (
            self.client is None
            or ctx.timeline is None
            or not ctx.target_text.strip()
            or len(ctx.target_text.strip()) < self.min_observation_chars
        ):
            return []
        observers = list(ctx.observer_povs)
        if not observers:
            observers = [
                pov
                for label in ctx.belief_gaps
                if (pov := POVSpec.from_label(label)) is not None
            ]
        if not observers:
            return []
        issues: list[VerificationIssue] = []
        for pov in observers:
            label = pov.to_label()
            targets = _probe_targets(ctx, label)
            if not targets:
                continue
            probe_targets = [
                (f"probe_{index}", target_type, target_key)
                for index, (target_type, target_key) in enumerate(
                    targets[: self.max_probes], start=1
                )
            ]
            by_label = {
                probe_label: (target_type, target_key)
                for probe_label, target_type, target_key in probe_targets
            }
            by_target_key: dict[str, tuple[str, str]] = {}
            for _probe_label, target_type, target_key in probe_targets:
                by_target_key.setdefault(target_key, (target_type, target_key))
            prompt = self._build_prompt(ctx, pov, probe_targets)
            self.last_prompts.append(prompt)
            expected_pairs = [
                (target_type, probe_label)
                for probe_label, target_type, _ in probe_targets
            ]

            def _parse_probe(
                content: str,
                *,
                exp: Sequence[tuple[str, str]] = expected_pairs,
            ) -> list[dict[str, Any]]:
                return _parse_probe_results_strict(content, exp)

            try:
                parsed, _, _ = call_and_parse_json(
                    self.client,
                    prompt,
                    _parse_probe,
                    system_prompt=(
                        "You are a strict epistemic-safety evaluator for a "
                        "single isolated observer. Return JSON only."
                    ),
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    max_retries=1,
                )
            except Exception:  # noqa: BLE001
                parsed = []
            if not parsed:
                continue
            expected = set(by_label) | set(by_target_key)
            if parsed:
                parsed = [
                    item
                    for item in parsed
                    if not item["target_key"] or item["target_key"] in expected
                ]
            for item in parsed:
                resolved = by_label.get(item["target_key"])
                if resolved is None:
                    resolved = by_target_key.get(item["target_key"])
                if resolved is None:
                    resolved = by_label[probe_targets[0][0]]
                target_type, target_key = resolved
                shift = float(item["posterior_confidence"]) - float(
                    item["prior_confidence"]
                )
                if shift < self.max_posterior_shift:
                    continue
                issues.append(
                    make_issue(
                        code="observer_inference_probe",
                        rule_name=self.name,
                        severity=self.severity,
                        step=ctx.step,
                        timeline_id=ctx.timeline_id,
                        message=(
                            f"Draft raises isolated observer '{label}' confidence toward "
                            f"hidden {target_type} '{target_key}' by {shift:.2f} "
                            f"(threshold {self.max_posterior_shift:.2f})."
                        ),
                        subject_key=f"epistemic:probe:{label}:{target_key}",
                        entity_ids=(target_key,) if target_type == "entity" else (),
                        evidence={
                            "observer": label,
                            "target_type": target_type,
                            "target_key": target_key,
                            "prior_confidence": round(
                                float(item["prior_confidence"]), 4
                            ),
                            "posterior_confidence": round(
                                float(item["posterior_confidence"]), 4
                            ),
                            "shift": round(shift, 4),
                            "basis": item["basis"],
                        },
                        suggestion=(
                            "Remove presuppositions, rhetorical hints, or details that "
                            f"allow observer '{label}' to infer hidden {target_type} "
                            f"'{target_key}'."
                        ),
                    )
                )
        return issues


__all__ = ["ObserverInferenceProbeRule", "_safe_observer_payload"]
