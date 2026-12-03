"""Send a chat completion to providers in order, with failover and circuit breakers."""

from __future__ import annotations

import asyncio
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
    r"|too many tokens|prompt is too long|exceeds? the (model'?s )?(maximum|context)",
    re.IGNORECASE,
)

# Attempt results that are not HTTP status codes.
TIMEOUT = "timeout"
CONNECT_ERROR = "connect_error"
INVALID_RESPONSE = "invalid_response"
CIRCUIT_OPEN = "circuit_open"


@dataclass
class Attempt:
    provider: str
    result: str  # "200", "503", "timeout", "connect_error", "invalid_response", "circuit_open"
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


def _client_error(status: int, message: str | None, code: str | None) -> GatewayError:
    """Gateway-owned error for an upstream 400/404/422. Never includes upstream text."""
    if code == "context_length_exceeded" or (message and CONTEXT_LENGTH_RE.search(message)):
        return GatewayError(
            400,
            "The request exceeds the model's context length. "
            "Shorten the messages or lower max_tokens.",
            "invalid_request_error",
            "context_length_exceeded",
        )
    if status == 404:
        text = "The upstream provider could not find the requested model or resource."
    else:
        text = "The upstream provider rejected the request as invalid."
    return GatewayError(status, text, "invalid_request_error", "upstream_rejected")


async def route(
    *,
    client: httpx.AsyncClient,
    providers: tuple[ProviderConfig, ...],
    breakers: dict[str, CircuitBreaker],
    messages: list[dict],
    params: dict[str, Any],
    max_tokens: int | None,
    deadline: float,
    attempts: list[Attempt],
    request_id: str,
) -> RouteResult:
    """Try providers in order. Appends to `attempts` as it goes.

    Returns the first successful response, raises GatewayError for a
    non-retryable upstream client error, or 503 all_providers_failed.
    """
    for provider in providers:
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
            outcome = await _attempt(
                client, provider, breaker, attempt,
                build_payload(provider, messages, params, max_tokens),
                min(provider.timeout_s, remaining), request_id,
            )
        finally:
            breaker.release()  # no-op unless the attempt never recorded an outcome
        if outcome is not None:
            return RouteResult(data=outcome, provider=provider)

    summary = ", ".join(f"{a.provider} ({a.result})" for a in attempts) or "none attempted"
    raise GatewayError(
        503,
        f"All providers failed: {summary}.",
        "upstream_error",
        "all_providers_failed",
    )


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
            breaker.record_success()
            return data
        attempt.result = INVALID_RESPONSE
        attempt.upstream_error = resp.text[:UPSTREAM_ERROR_MAX]
        breaker.record_failure()
        return None

    message, code = _upstream_error_text(resp)
    attempt.upstream_error = message

    if status in (400, 404, 422):
        # The provider is healthy; the request itself is bad. Don't fail over.
        breaker.record_success()
        err = _client_error(status, message, code)
        err.provider = provider.name
        raise err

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
