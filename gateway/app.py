"""OpenAI-compatible LLM gateway (step 3: tiers, auto routing, context guard; 3b: auto routers)."""

from __future__ import annotations

import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from gateway.breaker import CircuitBreaker
from gateway.config import AUTO, MODEL_NAMES, Settings, load_settings
from gateway.errors import GatewayError, error_body, error_response, internal_error, invalid_request
from gateway.logs import log_event, log_exception, log_request, setup_logging
from gateway.router import Attempt, route
from gateway.auto_routers import decide
from gateway.routing import estimate_prompt_tokens

# Optional OpenAI params forwarded upstream unchanged (max tokens handled separately).
FORWARDED_PARAMS = (
    "temperature",
    "top_p",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "user",
    "n",
)
# Provider-specific reasoning output removed so every provider returns the same shape.
REASONING_FIELDS = ("reasoning", "reasoning_content")

REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
NO_PROVIDER = "none"
MODELS_CREATED = 1_700_000_000


# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------


class Message(BaseModel):
    # Message-level extras (name, tool_call_id, ...) are passed through as-is.
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    # Unknown top-level fields are kept in model_extra so we can log them.
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[Message] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    stream: bool | None = False

    # Allowlisted pass-through params.
    top_p: float | None = Field(default=None, ge=0, le=1)
    stop: str | list[str] | None = None
    seed: int | None = None
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    user: str | None = None

    # Recognised but not supported yet (rejected with 400).
    tools: list[Any] | None = None
    tool_choice: Any = None
    n: int | None = Field(default=None, ge=1)


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    settings = load_settings()
    app.state.settings = settings
    app.state.breakers = {
        p.name: CircuitBreaker(settings.breaker_threshold, settings.breaker_cooldown_s)
        for p in settings.providers
    }
    disabled = [
        {"name": p.name, "reason": p.disabled_reason}
        for p in settings.providers
        if not p.enabled
    ]
    if disabled:
        log_event("warning", "providers_disabled", {"providers": disabled})
    startup = {"auto_router": settings.auto_router}
    if settings.auto_router == "llm_judge":
        judge_provider = settings.judge_provider_config()
        startup["judge_provider"] = judge_provider.name if judge_provider else None
        startup["judge_timeout_ms"] = settings.judge_timeout_ms
        if judge_provider is None:
            log_event("warning", "judge_unavailable",
                      {"detail": "no enabled judge provider; llm_judge will route everything to premium"})
    log_event("info", "auto_router", startup)
    app.state.client = httpx.AsyncClient()
    try:
        yield
    finally:
        await app.state.client.aclose()


app = FastAPI(title="LLM Gateway", lifespan=lifespan, docs_url=None, redoc_url=None)


def _request_id_from(request: Request) -> str:
    incoming = request.headers.get("x-request-id")
    if incoming and REQUEST_ID_RE.fullmatch(incoming):
        return incoming
    return str(uuid.uuid4())


@app.middleware("http")
async def gateway_middleware(request: Request, call_next):
    start = time.monotonic()
    request_id = _request_id_from(request)
    request.state.request_id = request_id
    request.state.start = start
    request.state.log = {}
    request.state.attempts = []
    request.state.served_by = None
    request.state.extra_headers = {}

    try:
        response = await call_next(request)
    except Exception:
        # Never leak tracebacks to the client; log them server-side.
        log_exception(request_id)
        response = internal_error()
        request.state.log["error_code"] = "internal_error"

    latency_ms = round((time.monotonic() - start) * 1000)
    attempts: list[Attempt] = request.state.attempts
    served_by: str | None = request.state.served_by

    response.headers["x-request-id"] = request_id
    response.headers["x-gateway-provider"] = served_by or NO_PROVIDER
    response.headers["x-gateway-latency-ms"] = str(latency_ms)
    response.headers["x-gateway-cache"] = "miss"
    if attempts:
        response.headers["x-gateway-attempts"] = ",".join(
            f"{a.provider}:{a.result}" for a in attempts
        )
    for name, value in request.state.extra_headers.items():
        response.headers[name] = value

    fields = {
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "provider": served_by,
        "requested_model": None,
        "upstream_model": None,
        "status": response.status_code,
        "latency_ms": latency_ms,
        "prompt_tokens": None,
        "completion_tokens": None,
    }
    fields.update(request.state.log)
    if attempts:
        fields["attempts"] = [a.log_dict() for a in attempts]
    log_request(fields)
    return response


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------


@app.exception_handler(GatewayError)
async def handle_gateway_error(request: Request, exc: GatewayError):
    request.state.log["error_code"] = exc.code
    if exc.provider:
        request.state.served_by = exc.provider
    return error_response(exc)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = [str(p) for p in first.get("loc", ()) if p != "body"]
    param = ".".join(loc) or None
    if first.get("type") == "json_invalid":
        message = "Request body is not valid JSON."
        param = None
    else:
        detail = first.get("msg", "Invalid request.")
        message = f"Invalid value for '{param}': {detail}" if param else detail
    request.state.log["error_code"] = "invalid_request"
    return JSONResponse(
        status_code=400,
        content=error_body(message, "invalid_request_error", "invalid_request", param),
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/health/providers")
async def health_providers(request: Request):
    settings: Settings = request.app.state.settings
    breakers: dict[str, CircuitBreaker] = request.app.state.breakers
    rows = []
    for p in settings.providers:
        row = {
            "name": p.name,
            "model": p.model,
            "quality": p.quality,
            "max_context_tokens": p.max_context_tokens,
            "enabled": p.enabled,
            "disabled_reason": p.disabled_reason,
        }
        if p.enabled:
            row.update(breakers[p.name].snapshot())
        else:
            row.update(state="disabled", reason=None, consecutive_failures=0, retry_in_s=None)
        rows.append(row)
    return {"providers": rows}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "created": MODELS_CREATED, "owned_by": "gateway"}
            for name in MODEL_NAMES
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    settings: Settings = request.app.state.settings
    log = request.state.log

    log["requested_model"] = body.model
    ignored = sorted((body.model_extra or {}).keys())
    if ignored:
        log["ignored_params"] = ignored

    if body.model not in MODEL_NAMES:
        raise invalid_request(
            f"Unknown model {body.model!r}. Valid models: {', '.join(MODEL_NAMES)}.",
            "model_not_found",
            "model",
        )
    _reject_unsupported(body)
    max_tokens = _normalize_max_tokens(body)

    params = {
        name: getattr(body, name) for name in FORWARDED_PARAMS if getattr(body, name) is not None
    }
    messages = [m.model_dump(exclude_none=True) for m in body.messages]
    est_tokens = estimate_prompt_tokens(messages)

    if body.model == AUTO:
        decision = await decide(
            settings.auto_router,
            messages,
            settings=settings,
            client=request.app.state.client,
            breakers=request.app.state.breakers,
            deadline=request.state.start + settings.total_timeout_s,
        )
        tier, route_label = decision.tier, decision.route_label
        log["auto_router"] = decision.router
        log["route_reason"] = decision.reason
        if decision.judge is not None:
            log["judge_outcome"] = decision.judge.outcome
            log["judge_ms"] = decision.judge.latency_ms
            if decision.judge.error:
                # Upstream detail stays in logs only (CLAUDE.md: never returned to clients).
                log["judge_error"] = decision.judge.error
    else:
        tier, route_label = body.model, f"{body.model}:explicit"
        log["route_reason"] = "explicit"
    log["tier"] = tier
    log["est_prompt_tokens"] = est_tokens
    request.state.extra_headers["x-gateway-route"] = route_label

    result = await route(
        client=request.app.state.client,
        providers=settings.tier_providers(tier),
        breakers=request.app.state.breakers,
        messages=messages,
        params=params,
        max_tokens=max_tokens,
        est_prompt_tokens=est_tokens,
        output_reserve=max_tokens if max_tokens is not None else settings.default_output_reserve,
        deadline=request.state.start + settings.total_timeout_s,
        attempts=request.state.attempts,
        request_id=request.state.request_id,
    )

    data = result.data
    provider = result.provider
    request.state.served_by = provider.name

    degraded = tier == "premium" and provider.quality != "premium"
    log["degraded"] = degraded
    if degraded:
        request.state.extra_headers["x-gateway-degraded"] = "true"
    if result.truncated:
        log["truncated"] = True
        request.state.extra_headers["x-gateway-truncated"] = "context_window"

    log["upstream_model"] = data.get("model") if isinstance(data.get("model"), str) else provider.model
    usage = data.get("usage") or {}
    if isinstance(usage, dict):
        log["prompt_tokens"] = usage.get("prompt_tokens")
        log["completion_tokens"] = usage.get("completion_tokens")
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
            log["reasoning_tokens"] = details["reasoning_tokens"]
    _strip_reasoning(data)
    return JSONResponse(content=data)


def _strip_reasoning(data: dict[str, Any]) -> None:
    for choice in data.get("choices") or []:
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(message, dict):
            for name in REASONING_FIELDS:
                message.pop(name, None)


def _reject_unsupported(body: ChatCompletionRequest) -> None:
    if body.stream:
        raise invalid_request(
            "Streaming not supported yet. Send the request with stream=false.",
            "streaming_not_supported",
            "stream",
        )
    if body.tools is not None or body.tool_choice is not None:
        param = "tools" if body.tools is not None else "tool_choice"
        raise invalid_request(
            "Tool calling (tools / tool_choice) is not supported yet.",
            "tools_not_supported",
            param,
        )
    if body.n is not None and body.n > 1:
        raise invalid_request(
            "Multiple choices (n > 1) are not supported yet.", "n_not_supported", "n"
        )


def _normalize_max_tokens(body: ChatCompletionRequest) -> int | None:
    a, b = body.max_tokens, body.max_completion_tokens
    if a is not None and b is not None and a != b:
        raise invalid_request(
            "max_tokens and max_completion_tokens were both sent with different values. "
            "Send only one.",
            "conflicting_parameters",
            "max_completion_tokens",
        )
    return b if b is not None else a
