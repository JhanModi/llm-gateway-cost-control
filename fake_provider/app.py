"""A tiny fake of the OpenAI /v1/chat/completions endpoint, controllable for tests.

Controls
--------
Environment variables (read at startup):
  FAKE_FAIL_STATUS   e.g. 503 or 429: every chat request fails with this status
  FAKE_DELAY_MS      delay every chat request by N milliseconds

Admin endpoints (runtime):
  POST /admin/config  {"fail_status": 503|429|null, "delay_ms": N, "fail_count": N|null}
                      fail_count = fail this many times, then succeed (null = always)
  POST /admin/reset   restore the startup (env) configuration, clear history
  GET  /admin/last_request   body + headers of the last chat request received
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

FAKE_CREATED = 1_700_000_000  # fixed timestamp keeps responses deterministic


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


class State:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.fail_status: int | None = _env_int("FAKE_FAIL_STATUS")
        self.delay_ms: int = _env_int("FAKE_DELAY_MS") or 0
        self.fail_count: int | None = None
        self.last_request: dict[str, Any] | None = None
        self.request_count: int = 0


state = State()
app = FastAPI(title="Fake OpenAI provider", docs_url=None, redoc_url=None)


class AdminConfig(BaseModel):
    fail_status: int | None = None
    delay_ms: int = 0
    fail_count: int | None = None


def estimate_tokens(text: str) -> int:
    """Rough OpenAI-like heuristic: ~4 characters per token."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return ""


def _error(status: int, message: str, type_: str, code: str, headers=None) -> JSONResponse:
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
    state.fail_status = cfg.fail_status
    state.delay_ms = cfg.delay_ms
    state.fail_count = cfg.fail_count
    return {"ok": True}


@app.post("/admin/reset")
async def admin_reset():
    state.reset()
    return {"ok": True}


@app.get("/admin/last_request")
async def admin_last_request():
    return {"request_count": state.request_count, "last_request": state.last_request}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    raw = await request.body()
    try:
        body = json.loads(raw)
    except ValueError:
        return _error(400, "Invalid JSON body.", "invalid_request_error", "invalid_json")

    state.request_count += 1
    state.last_request = {"body": body, "headers": dict(request.headers)}

    if state.delay_ms > 0:
        await asyncio.sleep(state.delay_ms / 1000)

    if state.fail_status is not None and (state.fail_count is None or state.fail_count > 0):
        if state.fail_count is not None:
            state.fail_count -= 1
        status = state.fail_status
        if status == 429:
            return _error(
                429, "Rate limit reached (fake).", "rate_limit_error", "rate_limit_exceeded",
                headers={"Retry-After": "1"},
            )
        return _error(
            status, f"Fake provider failure (HTTP {status}).", "server_error", "fake_failure"
        )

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
    reply = f"Echo: {last_user}"

    prompt_tokens = sum(
        4 + estimate_tokens(_content_text(m.get("content")))
        for m in messages
        if isinstance(m, dict)
    )
    completion_tokens = estimate_tokens(reply)
    model = body.get("model", "fake-model")

    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
    return {
        "id": f"chatcmpl-fake-{digest}",
        "object": "chat.completion",
        "created": FAKE_CREATED,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
