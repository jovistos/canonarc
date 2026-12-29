from __future__ import annotations

import datetime
import hashlib
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from ..models import StepDelta
from .protocols import DeltaExtractor, validate_json_completion_client
from .usage import (
    TokenUsage,
    UsageCollector,
    record_usage,
    suppress_usage_recording,
)


class CachedDeltaExtractor:
    """Content-addressed disk-caching wrapper around any DeltaExtractor."""

    # Marks this adapter as emitting authoritative ``record_usage`` events.
    emits_usage: bool = True

    def __init__(
        self,
        extractor: DeltaExtractor,
        cache_dir: str | Path,
        *,
        model_id: str | None = None,
        system_prompt: str | None = None,
        bypass_cache: bool = False,
    ) -> None:
        self.extractor = extractor
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id or getattr(extractor, "model", None) or type(extractor).__name__
        self.system_prompt = system_prompt or getattr(extractor, "system_prompt", "")
        self.bypass_cache = bypass_cache

        self._lock = threading.RLock()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.billable_usage: TokenUsage = TokenUsage()
        self.historical_usage: TokenUsage = TokenUsage()
        self.step_usage_log: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        """Model identifier alias matching OpenAICompatibleExtractor / CallableExtractor."""
        return self.model_id

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        """Passes generic JSON completions through to the wrapped JsonCompletionClient."""
        client = validate_json_completion_client(self.extractor)
        with suppress_usage_recording():
            content, usage = client.call_json_api(
                prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        record_usage(usage, model=self.model_id)
        return content, usage

    def compute_cache_key(
        self,
        system_prompt: str,
        user_prompt: str,
        scene_text: str,
    ) -> str:
        effective_system = system_prompt if system_prompt else self.system_prompt
        raw_material = (
            f"model={self.model_id}\0"
            f"system={effective_system}\0"
            f"prompt={user_prompt.strip()}\0"
            f"scene_text={scene_text.strip()}"
        )
        return hashlib.sha256(raw_material.encode("utf-8")).hexdigest()

    def _cache_file_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    @staticmethod
    def _measure_inner_usage(
        inner_usage: UsageCollector,
        *,
        wall_ms: float,
    ) -> TokenUsage:
        """Resolves the billable usage for one cache miss.

        The local collector is the authoritative, thread-isolated source for extractors
        that emit through ``record_usage`` (all built-in adapters). Custom extractors that
        do not emit events fall back to a single call measured by wall-clock latency, so
        concurrent misses never diff shared mutable counters.
        """
        events = inner_usage.events
        if events:
            measured = TokenUsage()
            for event in events:
                measured.add(event.usage)
            if measured.latency_ms <= 0:
                measured.latency_ms = round(wall_ms, 3)
            return measured
        return TokenUsage(api_calls=1, latency_ms=round(wall_ms, 3))

    def _call_inner_for_miss(
        self,
        system_prompt: str,
        user_prompt: str,
        scene_text: str,
    ) -> tuple[StepDelta, TokenUsage]:
        t0 = time.perf_counter()
        # The local collector shadows the outer transaction sink via ContextVar, so
        # inner emissions are captured thread-locally and never double-counted.
        inner_usage = UsageCollector()
        with inner_usage.stage("inner"):
            delta = self.extractor.extract_delta(system_prompt, user_prompt, scene_text)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return delta, self._measure_inner_usage(inner_usage, wall_ms=wall_ms)

    def extract_delta(
        self,
        system_prompt: str,
        user_prompt: str,
        scene_text: str,
    ) -> StepDelta:
        cache_key = self.compute_cache_key(system_prompt, user_prompt, scene_text)
        cache_path = self._cache_file_path(cache_key)

        if not self.bypass_cache and cache_path.is_file():
            try:
                cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
                delta = StepDelta.model_validate(cached_payload["delta"])
                saved_usage = TokenUsage.from_dict(cached_payload.get("usage"))
                with self._lock:
                    self.cache_hits += 1
                    self.billable_usage.cache_hits += 1
                    self.historical_usage.add(saved_usage)
                    self.historical_usage.cache_hits += 1
                    self.step_usage_log.append(
                        {
                            "cache_key": cache_key,
                            "cached": True,
                            "model": self.model_id,
                            "scene_preview": scene_text.strip()[:90],
                            "usage": saved_usage.to_dict(),
                        }
                    )
                record_usage(TokenUsage(cache_hits=1), model=self.model_id)
                return delta
            except Exception:  # noqa: BLE001, S110
                pass

        delta, call_usage = self._call_inner_for_miss(
            system_prompt,
            user_prompt,
            scene_text,
        )

        with self._lock:
            self.cache_misses += 1
            self.billable_usage.add(call_usage)
            self.billable_usage.cache_misses += 1
            self.historical_usage.add(call_usage)
            self.historical_usage.cache_misses += 1

        billable_event = TokenUsage.from_dict(call_usage.to_dict())
        billable_event.cache_misses += 1
        record_usage(billable_event, model=self.model_id)

        record = {
            "cache_key": cache_key,
            "model": self.model_id,
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
            "prompt_sha256": hashlib.sha256(user_prompt.strip().encode("utf-8")).hexdigest(),
            "scene_text_sha256": hashlib.sha256(scene_text.strip().encode("utf-8")).hexdigest(),
            "scene_text": scene_text,
            "usage": call_usage.to_dict(),
            "delta": delta.model_dump(mode="json"),
        }
        tmp_path = cache_path.with_name(f".{cache_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_path.write_text(
                json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            tmp_path.replace(cache_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        with self._lock:
            self.step_usage_log.append(
                {
                    "cache_key": cache_key,
                    "cached": False,
                    "model": self.model_id,
                    "scene_preview": scene_text.strip()[:90],
                    "usage": call_usage.to_dict(),
                }
            )
        return delta
