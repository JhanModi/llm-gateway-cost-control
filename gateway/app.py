"""OpenAI-compatible LLM gateway (step 1: single upstream, no streaming)."""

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

from gateway.config import Settings, load_settings
from gateway.errors import (
    GatewayError,
    error_body,
    error_response,
    internal_error,
    invalid_request,
)
from gateway.logs import log_exception, log_request, setup_logging

# Optional OpenAI params forwarded upstream unchanged.
FORWARDED_PARAMS = (
    "temperature",
    "max_tokens",
    "top_p",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "user",
    "n",
)

REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
UPSTREAM_MESSAGE_MAX = 500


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
    app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(settings.timeout_s))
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
    start = time.perf_counter()
    request_id = _request_id_from(request)
    request.state.request_id = request_id
    request.state.log = {}

    try:
        response = await call_next(request)
    except Exception:
        # Never leak tracebacks to the client; log them server-side.
        log_exception(request_id)
        response = internal_error()
        request.state.log["error_code"] = "internal_error"

    latency_ms = round((time.perf_counter() - start) * 1000)
    settings: Settings | None = getattr(request.app.state, "settings", None)
    provider = settings.provider_name if settings else "unknown"

    response.headers["x-request-id"] = request_id
    response.headers["x-gateway-provider"] = provider
    response.headers["x-gateway-latency-ms"] = str(latency_ms)
    response.headers["x-gateway-cache"] = "miss"

    fields = {
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "provider": provider,
        "requested_model": None,
        "upstream_model": None,
        "status": response.status_code,
        "latency_ms": latency_ms,
        "prompt_tokens": None,
        "completion_tokens": None,
    }
    fields.update(request.state.log)
    log_request(fields)
    return response


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------


@app.exception_handler(GatewayError)
async def handle_gateway_error(request: Request, exc: GatewayError):
    request.state.log["error_code"] = exc.code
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


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    settings: Settings = request.app.state.settings
    client: httpx.AsyncClient = request.app.state.client
    log = request.state.log

    log["requested_model"] = body.model
    log["upstream_model"] = settings.upstream_model
    ignored = sorted((body.model_extra or {}).keys())
    if ignored:
        log["ignored_params"] = ignored

    _reject_unsupported(body)

    payload: dict[str, Any] = {
        "model": settings.upstream_model,
        "messages": [m.model_dump(exclude_none=True) for m in body.messages],
    }
    for name in FORWARDED_PARAMS:
        value = getattr(body, name)
        if value is not None:
            payload[name] = value

    data = await _call_upstream(client, settings, payload)

    usage = data.get("usage") or {}
    if isinstance(usage, dict):
        log["prompt_tokens"] = usage.get("prompt_tokens")
        log["completion_tokens"] = usage.get("completion_tokens")
    if isinstance(data.get("model"), str):
        log["upstream_model"] = data["model"]
    return JSONResponse(content=data)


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


async def _call_upstream(
    client: httpx.AsyncClient, settings: Settings, payload: dict[str, Any]
) -> dict[str, Any]:
    url = f"{settings.upstream_base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {settings.upstream_api_key}"}

    try:
        resp = await client.post(url, json=payload, headers=headers)
    except httpx.TimeoutException:
        raise GatewayError(
            504, "The upstream provider timed out.", "upstream_error", "upstream_timeout"
        )
    except httpx.HTTPError:
        raise GatewayError(
            502,
            "The upstream provider could not be reached.",
            "upstream_error",
            "upstream_unavailable",
        )

    status = resp.status_code
    if status == 200:
        try:
            data = resp.json()
        except ValueError:
            data = None
        if not isinstance(data, dict) or "choices" not in data:
            raise GatewayError(
                502,
                "The upstream provider returned an invalid response.",
                "upstream_error",
                "upstream_bad_gateway",
            )
        return data

    if status == 429:
        headers_out = {}
        if "retry-after" in resp.headers:
            headers_out["Retry-After"] = resp.headers["retry-after"]
        raise GatewayError(
            429,
            "The upstream provider is rate limiting requests. Retry later.",
            "rate_limit_error",
            "rate_limit_exceeded",
            headers=headers_out,
        )
    if status == 503:
        raise GatewayError(
            503,
            "The upstream provider is temporarily unavailable.",
            "upstream_error",
            "upstream_unavailable",
        )
    if status >= 500:
        raise GatewayError(
            502,
            f"The upstream provider returned an error (HTTP {status}).",
            "upstream_error",
            "upstream_bad_gateway",
        )
    if status in (401, 403):
        raise GatewayError(
            502,
            "The gateway could not authenticate with the upstream provider.",
            "upstream_error",
            "upstream_auth_failed",
        )
    if status in (400, 404, 422):
        detail = _upstream_message(resp)
        message = "The upstream provider rejected the request."
        if detail:
            message = f"{message} {detail}"
        raise GatewayError(status, message, "invalid_request_error", "upstream_rejected")

    raise GatewayError(
        502,
        f"The upstream provider returned an unexpected status (HTTP {status}).",
        "upstream_error",
        "upstream_bad_gateway",
    )


def _upstream_message(resp: httpx.Response) -> str | None:
    try:
        data = resp.json()
    except ValueError:
        return None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"][:UPSTREAM_MESSAGE_MAX]
    return None
