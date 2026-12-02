"""Shared assertions for black-box tests (HTTP-level only)."""

from __future__ import annotations

import httpx

GATEWAY_HEADERS = (
    "x-request-id",
    "x-gateway-provider",
    "x-gateway-latency-ms",
    "x-gateway-cache",
)


def chat_body(content: str = "Hello, gateway!", **extra) -> dict:
    return {
        "model": "gpt-whatever",
        "messages": [{"role": "user", "content": content}],
        **extra,
    }


def assert_gateway_headers(resp: httpx.Response, provider: str = "fake") -> None:
    for name in GATEWAY_HEADERS:
        assert name in resp.headers, f"missing header {name}"
    assert resp.headers["x-gateway-cache"] == "miss"
    assert resp.headers["x-gateway-provider"] == provider
    assert resp.headers["x-gateway-latency-ms"].isdigit()
    assert resp.headers["x-request-id"]


def assert_error_shape(resp: httpx.Response, status: int, code: str | None = None) -> dict:
    assert resp.status_code == status, resp.text
    assert resp.headers["content-type"].startswith("application/json")
    assert "Traceback" not in resp.text
    data = resp.json()
    assert set(data) == {"error"}
    err = data["error"]
    assert set(err) == {"message", "type", "param", "code"}
    assert isinstance(err["message"], str) and err["message"]
    assert isinstance(err["type"], str) and err["type"]
    if code is not None:
        assert err["code"] == code, err
    assert_gateway_headers(resp)
    return err
