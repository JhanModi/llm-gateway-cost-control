"""Smoke test against the real provider configured in .env. Runs only with LIVE=1."""

from __future__ import annotations

import httpx
import pytest


@pytest.mark.live
def test_live_chat_completion(live_gateway):
    resp = httpx.post(
        f"{live_gateway.url}/v1/chat/completions",
        json={
            "model": "anything",
            "messages": [{"role": "user", "content": "Reply with the single word: pong"}],
            "max_tokens": 200,
            "temperature": 0,
        },
        timeout=60,
    )
    assert resp.status_code == 200, resp.text
    for name in ("x-request-id", "x-gateway-provider", "x-gateway-latency-ms", "x-gateway-cache"):
        assert name in resp.headers

    data = resp.json()
    assert data["object"] == "chat.completion"
    content = data["choices"][0]["message"]["content"]
    assert isinstance(content, str) and content.strip()
    assert data["usage"]["prompt_tokens"] > 0
    assert data["usage"]["completion_tokens"] > 0
