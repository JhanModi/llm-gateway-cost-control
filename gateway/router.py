"""Send a chat completion to a tier's providers in order: failover, circuit
breakers, context-window guard and truncation detection."""

from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from gateway.breaker import CircuitBreaker
from gateway.config import ProviderConfig
from gateway.errors import GatewayError
from gateway.logs import log_event

UPSTREAM_ERROR_MAX = 500
MAX_RETRY_AFTER_S = 3600.0

CONTEXT_LENGTH_RE = re.compile(
    r"context[ _-]?length|context window|maximum context|reduce the length"
    r"|too many tokens|prompt is too long|prompt is longer than"
    r"|exceeds? the (model'?s )?(maximum|context)",
    re.IGNORECASE,
)

# Attempt results that are not HTTP status codes.
TIMEOUT = "timeout"
CONNECT_ERROR = "connect_error"
INVALID_RESPONSE = "invalid_response"
CIRCUIT_OPEN = "circuit_open"
TOO_LONG = "too_long"      # request doesn't fit the provider's context window
TRUNCATED = "truncated"    # reply was cut off by the provider's context window

# Results that say nothing about provider health and that waiting won't fix.
FIT_RESULTS = frozenset({TOO_LONG, TRUNCATED})


@dataclass
class Attempt:
    provider: str
    result: str  # HTTP status as str, or one of the constants above
    latency_ms: int = 0
    # TODO(step 4, PII redaction): upstream error text can echo parts of the
    # user's prompt. Redaction must cover log lines too, including this field.
    upstream_error: str | None = None

    def log_dict(self) -> dict:
        d = {"provider": self.provider, "status": self.result, "latency_ms": self.latency_ms}
        if self.upstream_error:
            d["upstream_error"] = self.upstream_error
        return d


@dataclass
class RouteResult:
    data: dict[str, Any]
    provider: ProviderConfig
    truncated: bool = False


@dataclass
class _Truncated:
    data: dict[str, Any]
    provider: ProviderConfig


def build_payload(
    provider: ProviderConfig,
    messages: list[dict],
    params: dict[str, Any],
    max_tokens: int | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": provider.model, "messages": messages, **params}
    if max_tokens is not None:
        payload[provider.max_tokens_param] = max_tokens
    # extra_body is merged last so provider overrides win over client params.
    payload.update(provider.extra_body)
    return payload


def parse_retry_after(value: str | None) -> float | None:
    """Seconds from a Retry-After header (delta-seconds or HTTP-date), else None."""
    if not value:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    if seconds != seconds or seconds <= 0:  # NaN or non-positive
        return None
    return min(seconds, MAX_RETRY_AFTER_S)


def _upstream_error_text(resp: httpx.Response) -> tuple[str | None, str | None]:
    """(message, code) from an upstream error body, for logs/classification only."""
    try:
        data = resp.json()
    except ValueError:
        text = resp.text.strip()
        return (text[:UPSTREAM_ERROR_MAX] or None), None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            code = err.get("code")
            return (
                msg[:UPSTREAM_ERROR_MAX] if isinstance(msg, str) else None,
                code if isinstance(code, str) else None,
            )
        if isinstance(err, str):
            return err[:UPSTREAM_ERROR_MAX], None
    return str(data)[:UPSTREAM_ERROR_MAX], None


def _is_context_length_error(message: str | None, code: str | None) -> bool:
    return code == "context_length_exceeded" or bool(message and CONTEXT_LENGTH_RE.search(message))


def context_length_error() -> GatewayError:
    return GatewayError(
        400,
        "The request does not fit the context window of any available provider. "
        "Shorten the messages or lower max_tokens.",
        "invalid_request_error",
        "context_length_exceeded",
    )


def _client_error(status: int, provider: str) -> GatewayError:
    """Gateway-owned error for an upstream 400/404/422. Never includes upstream text."""
    if status == 404:
        text = "The upstream provider could not find the requested model or resource."
    else:
        text = "The upstream provider rejected the request as invalid."
    return GatewayError(
        status, text, "invalid_request_error", "upstream_rejected", provider=provider
    )


def _is_window_cut(data: dict[str, Any], allowed_tokens: int) -> bool:
    """finish_reason "length" with fewer completion tokens than the client allowed."""
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return False
    if choices[0].get("finish_reason") != "length":
        return False
    usage = data.get("usage")
    completion = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return isinstance(completion, int) and completion < allowed_tokens


async def route(
    *,
    client: httpx.AsyncClient,
    providers: tuple[ProviderConfig, ...],
    breakers: dict[str, CircuitBreaker],
    messages: list[dict],
    params: dict[str, Any],
    max_tokens: int | None,
    est_prompt_tokens: int,
    output_reserve: int,
    deadline: float,
    attempts: list[Attempt],
    request_id: str,
) -> RouteResult:
    """Try providers in order. Appends to `attempts` as it goes.

    Returns the first good response; a window-truncated response only if no
    provider does better. Raises GatewayError for a non-retryable client error,
    400 context_length_exceeded if nothing fits, or 503 all_providers_failed.
    """
    needed = est_prompt_tokens + output_reserve
    truncated: _Truncated | None = None

    for provider in providers:
        if provider.max_context_tokens is not None and needed > provider.max_context_tokens:
            attempts.append(Attempt(provider.name, TOO_LONG))
            continue

        breaker = breakers[provider.name]
        if not breaker.allow():
            attempts.append(Attempt(provider.name, CIRCUIT_OPEN))
            continue

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            breaker.release()
            break

        attempt = Attempt(provider.name, "")
        attempts.append(attempt)
        try:
            data = await _attempt(
                client, provider, breaker, attempt,
                build_payload(provider, messages, params, max_tokens),
                min(provider.timeout_s, remaining), request_id,
            )
        finally:
            breaker.release()  # no-op unless the attempt never recorded an outcome

        if data is None:
            continue
        if _is_window_cut(data, output_reserve):
            attempt.result = TRUNCATED
            if truncated is None:
                truncated = _Truncated(data, provider)
            continue
        return RouteResult(data=data, provider=provider)

    if truncated is not None:
        return RouteResult(data=truncated.data, provider=truncated.provider, truncated=True)

    if attempts and all(a.result == TOO_LONG for a in attempts):
        raise context_length_error()

    summary = ", ".join(f"{a.provider} ({a.result})" for a in attempts) or "none attempted"
    headers = {}
    wait = _known_wait(attempts, breakers)
    if wait is not None:
        headers["Retry-After"] = str(wait)
    raise GatewayError(
        503,
        f"All providers failed: {summary}.",
        "upstream_error",
        "all_providers_failed",
        headers=headers,
    )


def _known_wait(attempts: list[Attempt], breakers: dict[str, CircuitBreaker]) -> int | None:
    """Smallest whole-second wait if every relevant provider's breaker is open."""
    waits = []
    for a in attempts:
        if a.result in FIT_RESULTS:
            continue
        retry_in = breakers[a.provider].retry_in_s()
        if retry_in is None:
            return None
        waits.append(retry_in)
    if not waits:
        return None
    return max(1, math.ceil(min(waits)))


async def _attempt(
    client: httpx.AsyncClient,
    provider: ProviderConfig,
    breaker: CircuitBreaker,
    attempt: Attempt,
    payload: dict[str, Any],
    timeout_s: float,
    request_id: str,
) -> dict[str, Any] | None:
    """One upstream call. Returns data on success, None to fail over, raises to stop."""
    headers = {}
    if provider.api_key:
        headers["Authorization"] = f"Bearer {provider.api_key}"
    url = f"{provider.base_url}/chat/completions"

    start = time.monotonic()
    try:
        # asyncio.timeout bounds the whole call; httpx's own timeout is per phase.
        async with asyncio.timeout(timeout_s):
            resp = await client.post(
                url, json=payload, headers=headers, timeout=httpx.Timeout(timeout_s)
            )
            await resp.aread()
    except (TimeoutError, httpx.TimeoutException):
        attempt.result = TIMEOUT
        attempt.latency_ms = _ms_since(start)
        breaker.record_failure()
        return None
    except httpx.HTTPError as e:
        attempt.result = CONNECT_ERROR
        attempt.latency_ms = _ms_since(start)
        attempt.upstream_error = type(e).__name__
        breaker.record_failure()
        return None

    attempt.latency_ms = _ms_since(start)
    status = resp.status_code
    attempt.result = str(status)

    if status == 200:
        try:
            data = resp.json()
        except ValueError:
            data = None
        if isinstance(data, dict) and isinstance(data.get("choices"), list):
            # A window-cut reply still means the provider is healthy.
            breaker.record_success()
            return data
        attempt.result = INVALID_RESPONSE
        attempt.upstream_error = resp.text[:UPSTREAM_ERROR_MAX]
        breaker.record_failure()
        return None

    message, code = _upstream_error_text(resp)
    attempt.upstream_error = message

    if status in (400, 404, 422):
        # The provider is healthy either way.
        breaker.record_success()
        if _is_context_length_error(message, code):
            # Our estimate guessed low; another provider may have a bigger window.
            attempt.result = TOO_LONG
            return None
        raise _client_error(status, provider.name)

    if status == 429:
        retry_after = parse_retry_after(resp.headers.get("retry-after"))
        if retry_after is not None:
            breaker.record_rate_limited(retry_after)
        else:
            breaker.record_failure()
        return None

    if status in (401, 403):
        log_event(
            "error",
            "upstream_auth_failed",
            {
                "request_id": request_id,
                "provider": provider.name,
                "status": status,
                "upstream_error": message,
                "hint": f"check the API key in {provider.api_key_env or '(no key configured)'}",
            },
        )

    # 401/403, 5xx and anything else unexpected: fail over.
    breaker.record_failure()
    return None


def _ms_since(start: float) -> int:
    return round((time.monotonic() - start) * 1000)
