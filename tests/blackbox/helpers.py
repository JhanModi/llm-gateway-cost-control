"""Shared assertions for black-box tests (HTTP-level only)."""

from __future__ import annotations

import httpx

GATEWAY_HEADERS = (
    "x-request-id",
    "x-gateway-provider",
    "x-gateway-latency-ms",
    "x-gateway-cache",
)

# The fake provider puts this in every default error message / invalid body.
UPSTREAM_MARKER = "FAKE-UPSTREAM-DETAIL"


def chat_body(content: str = "Hello, gateway!", model: str = "fast", **extra) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        **extra,
    }


def assert_gateway_headers(resp: httpx.Response, provider: str | None = None) -> None:
    for name in GATEWAY_HEADERS:
        assert name in resp.headers, f"missing header {name}"
    assert resp.headers["x-gateway-cache"] == "miss"
    assert resp.headers["x-gateway-latency-ms"].isdigit()
    assert resp.headers["x-request-id"]
    if provider is not None:
        assert resp.headers["x-gateway-provider"] == provider


def assert_no_upstream_text(resp: httpx.Response) -> None:
    assert UPSTREAM_MARKER not in resp.text
    for value in resp.headers.values():
        assert UPSTREAM_MARKER not in value


def assert_error_shape(resp: httpx.Response, status: int, code: str | None = None) -> dict:
    assert resp.status_code == status, resp.text
    assert resp.headers["content-type"].startswith("application/json")
    assert "Traceback" not in resp.text
    assert_no_upstream_text(resp)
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
