"""A tiny fake of the OpenAI /v1/chat/completions endpoint, controllable for tests.

Controls
--------
Environment variables (read at startup and on reset):
  FAKE_FAIL_STATUS   e.g. 503 or 429: every chat request fails with this status
  FAKE_DELAY_MS      delay every chat request by N milliseconds

Admin endpoints (runtime):
  POST /admin/config  JSON, all fields optional:
      fail_status    int | null   HTTP status to fail with (null = succeed)
      fail_count     int | null   fail this many times, then succeed (null = always)
      delay_ms       int          delay before responding
      error_message  str | null   message in the error body (default includes MARKER)
      error_code     str | null   error.code in the error body
      retry_after    str | null   Retry-After header on failures (default: none)
      invalid_json   bool         reply 200 with a non-JSON body
      reasoning      str | null   add message.reasoning / reasoning_content and
                                  usage.completion_tokens_details.reasoning_tokens
      truncate_at    int | null   simulate a context-window cut: finish_reason
                                  "length" with this many completion tokens
      reply          str | null   fixed reply content instead of "Echo: <last user message>"
  POST /admin/reset          restore the startup (env) configuration, zero the stats
  GET  /admin/stats          {"request_count": N}
  GET  /admin/last_request   body + headers of the last chat request received
  GET  /admin/requests       bodies of all chat requests since reset (oldest first, max 100)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

FAKE_CREATED = 1_700_000_000  # fixed timestamp keeps responses deterministic
# Appears in every default error message, so tests can prove the gateway never
# passes upstream error text through to clients.
MARKER = "FAKE-UPSTREAM-DETAIL"


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


class AdminConfig(BaseModel):
    fail_status: int | None = None
    fail_count: int | None = None
    delay_ms: int = 0
    error_message: str | None = None
    error_code: str | None = None
    retry_after: str | None = None
    invalid_json: bool = False
    reasoning: str | None = None
    truncate_at: int | None = None
    reply: str | None = None


class State:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.config = AdminConfig(
            fail_status=_env_int("FAKE_FAIL_STATUS"),
            delay_ms=_env_int("FAKE_DELAY_MS") or 0,
        )
        self.last_request: dict[str, Any] | None = None
        self.requests: list[dict[str, Any]] = []
        self.request_count = 0


state = State()
app = FastAPI(title="Fake OpenAI provider", docs_url=None, redoc_url=None)


def estimate_tokens(text: str) -> int:
    """Rough OpenAI-like heuristic: ~4 characters per token."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def _error(status: int, message: str, type_: str, code: str | None, headers=None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": type_, "param": None, "code": code}},
        headers=headers,
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/admin/config")
async def admin_config(cfg: AdminConfig):
    state.config = cfg
    return {"ok": True}


@app.post("/admin/reset")
async def admin_reset():
    state.reset()
    return {"ok": True}


@app.get("/admin/stats")
async def admin_stats():
    return {"request_count": state.request_count}


@app.get("/admin/requests")
async def admin_requests():
    return {"requests": state.requests}


@app.get("/admin/last_request")
async def admin_last_request():
    return {"request_count": state.request_count, "last_request": state.last_request}


def _should_fail(cfg: AdminConfig) -> bool:
    if cfg.fail_status is None:
        return False
    if cfg.fail_count is None:
        return True
    if cfg.fail_count > 0:
        cfg.fail_count -= 1
        return True
    return False


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    raw = await request.body()
    try:
        body = json.loads(raw)
    except ValueError:
        return _error(400, "Invalid JSON body.", "invalid_request_error", "invalid_json")

    state.request_count += 1
    state.last_request = {"body": body, "headers": dict(request.headers)}
    state.requests = (state.requests + [body])[-100:]
    cfg = state.config

    if cfg.delay_ms > 0:
        await asyncio.sleep(cfg.delay_ms / 1000)

    if _should_fail(cfg):
        status = cfg.fail_status
        message = cfg.error_message or f"Fake provider failure (HTTP {status}). {MARKER}"
        headers = {"Retry-After": cfg.retry_after} if cfg.retry_after is not None else None
        type_ = "rate_limit_error" if status == 429 else (
            "invalid_request_error" if 400 <= status < 500 else "server_error"
        )
        code = cfg.error_code or ("rate_limit_exceeded" if status == 429 else "fake_failure")
        return _error(status, message, type_, code, headers)

    if cfg.invalid_json:
        return PlainTextResponse(f"<html>not json {MARKER}</html>", status_code=200)

    messages = body.get("messages") or []
    if not isinstance(messages, list) or not messages:
        return _error(400, "'messages' is required.", "invalid_request_error", "invalid_messages")

    last_user = next(
        (
            _content_text(m.get("content"))
            for m in reversed(messages)
            if isinstance(m, dict) and m.get("role") == "user"
        ),
        "",
    )
    reply = cfg.reply if cfg.reply is not None else f"Echo: {last_user}"

    prompt_tokens = sum(
        4 + estimate_tokens(_content_text(m.get("content")))
        for m in messages
        if isinstance(m, dict)
    )
    completion_tokens = estimate_tokens(reply)
    model = body.get("model", "fake-model")

    finish_reason = "stop"
    if cfg.truncate_at is not None:
        completion_tokens = cfg.truncate_at
        reply = reply[: max(1, cfg.truncate_at * 4)]
        finish_reason = "length"

    message: dict[str, Any] = {"role": "assistant", "content": reply}
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cfg.reasoning is not None:
        message["reasoning"] = cfg.reasoning
        message["reasoning_content"] = cfg.reasoning
        usage["completion_tokens_details"] = {"reasoning_tokens": estimate_tokens(cfg.reasoning)}

    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
    return {
        "id": f"chatcmpl-fake-{digest}",
        "object": "chat.completion",
        "created": FAKE_CREATED,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage,
    }
