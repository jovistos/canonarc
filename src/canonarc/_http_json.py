"""Shared zero-dependency JSON HTTP transport with transient retry & backoff (Layer 1)."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class HTTPStatusError(RuntimeError):
    """Raised when an HTTP endpoint returns a non-retryable status code."""

    def __init__(self, url: str, status_code: int, body_text: str) -> None:
        super().__init__(f"HTTP {status_code} from {url}: {body_text}")
        self.url = url
        self.status_code = status_code
        self.body_text = body_text


def request_json(
    url: str,
    *,
    method: str = "GET",
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 60.0,
    max_attempts: int = 4,
    base_backoff_s: float = 2.0,
    on_http_error: Callable[[int, str], Mapping[str, Any] | None] | None = None,
) -> tuple[dict[str, Any], float]:
    """Executes a JSON HTTP request with exponential backoff on transient failures.

    ``on_http_error(status_code, body_text)`` may return a replacement payload dict
    for one immediate retry (used e.g. when a gateway rejects ``response_format``).
    Returns ``(decoded_json_dict, elapsed_ms)``.
    """
    eff_headers = {"Content-Type": "application/json", **(headers or {})}
    current_payload = dict(payload) if payload is not None else None
    attempts = max(1, int(max_attempts))

    def _send(body_dict: dict[str, Any] | None) -> tuple[dict[str, Any], float]:
        data = json.dumps(body_dict).encode("utf-8") if body_dict is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=eff_headers,
            method=method,
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            parsed: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        return parsed, (time.perf_counter() - t0) * 1000.0

    attempt = 0
    fallback_used = False
    while attempt < attempts:
        try:
            return _send(current_payload)
        except urllib.error.HTTPError as exc:
            err_text = ""
            try:
                err_text = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001, S110
                pass
            if on_http_error is not None and not fallback_used:
                fallback_payload = on_http_error(exc.code, err_text)
                if fallback_payload is not None:
                    fallback_used = True
                    current_payload = dict(fallback_payload)
                    continue
            if (
                exc.code in TRANSIENT_HTTP_CODES
                and attempt + 1 < attempts
                and "limit: 0" not in err_text
            ):
                time.sleep(base_backoff_s * (2**attempt))
                attempt += 1
                continue
            raise HTTPStatusError(url, exc.code, err_text) from exc
        except (
            urllib.error.URLError,
            OSError,
            TimeoutError,
            http.client.HTTPException,
        ):
            if attempt + 1 < attempts:
                time.sleep(base_backoff_s * (2**attempt))
                attempt += 1
                continue
            raise
    raise RuntimeError(f"Exhausted {attempts} HTTP attempts to {url}")


__all__ = ["TRANSIENT_HTTP_CODES", "HTTPStatusError", "request_json"]
