"""Error handling: unsupported features, upstream failures, bad input."""

from __future__ import annotations

import pytest

from helpers import assert_error_shape, chat_body


def test_stream_true_is_rejected(client, fake_admin):
    resp = client.post("/v1/chat/completions", json=chat_body(stream=True))
    err = assert_error_shape(resp, 400, "streaming_not_supported")
    assert err["type"] == "invalid_request_error"
    assert err["param"] == "stream"
    assert "streaming not supported yet" in err["message"].lower()
    assert fake_admin.last_request() is None  # never reached the provider


@pytest.mark.parametrize(
    "extra, param",
    [
        ({"tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}, "tools"),
        ({"tool_choice": "auto"}, "tool_choice"),
    ],
)
def test_tools_are_rejected(client, fake_admin, extra, param):
    resp = client.post("/v1/chat/completions", json=chat_body(**extra))
    err = assert_error_shape(resp, 400, "tools_not_supported")
    assert err["type"] == "invalid_request_error"
    assert err["param"] == param
    assert "not supported yet" in err["message"]
    assert fake_admin.last_request() is None


def test_n_greater_than_one_is_rejected(client, fake_admin):
    resp = client.post("/v1/chat/completions", json=chat_body(n=3))
    err = assert_error_shape(resp, 400, "n_not_supported")
    assert err["param"] == "n"
    assert "not supported yet" in err["message"]
    assert fake_admin.last_request() is None


def test_n_equal_one_is_allowed(client):
    resp = client.post("/v1/chat/completions", json=chat_body(n=1))
    assert resp.status_code == 200, resp.text


def test_upstream_503_becomes_structured_503(client, fake_admin):
    fake_admin.configure(fail_status=503)
    resp = client.post("/v1/chat/completions", json=chat_body())
    err = assert_error_shape(resp, 503, "upstream_unavailable")
    assert err["type"] == "upstream_error"


def test_upstream_500_becomes_structured_502(client, fake_admin):
    fake_admin.configure(fail_status=500)
    resp = client.post("/v1/chat/completions", json=chat_body())
    err = assert_error_shape(resp, 502, "upstream_bad_gateway")
    assert err["type"] == "upstream_error"


def test_upstream_429_becomes_structured_429(client, fake_admin):
    fake_admin.configure(fail_status=429)
    resp = client.post("/v1/chat/completions", json=chat_body())
    err = assert_error_shape(resp, 429, "rate_limit_exceeded")
    assert err["type"] == "rate_limit_error"
    assert resp.headers.get("retry-after") == "1"


def test_upstream_timeout_becomes_structured_504(client, fake_admin):
    fake_admin.configure(delay_ms=2500)  # gateway timeout is 1s in tests
    resp = client.post("/v1/chat/completions", json=chat_body())
    err = assert_error_shape(resp, 504, "upstream_timeout")
    assert err["type"] == "upstream_error"


def test_fail_count_then_recovers(client, fake_admin):
    fake_admin.configure(fail_status=503, fail_count=1)
    assert client.post("/v1/chat/completions", json=chat_body()).status_code == 503
    assert client.post("/v1/chat/completions", json=chat_body()).status_code == 200


@pytest.mark.parametrize(
    "content, param",
    [
        ('{"model": "x", "messages": [', None),                       # invalid JSON
        ('{"model": "x"}', "messages"),                               # missing messages
        ('{"model": "x", "messages": []}', "messages"),               # empty messages
        ('{"model": "x", "messages": "hi"}', "messages"),             # wrong type
        ('{"messages": [{"role": "user", "content": "hi"}]}', "model"),  # missing model
        ('{"model": "x", "messages": [{"role": "robot", "content": "hi"}]}', "messages.0.role"),
        ('{"model": "x", "messages": [{"role": "user", "content": "hi"}], "temperature": 5}',
         "temperature"),
        ('[1, 2, 3]', None),                                          # not an object
    ],
)
def test_malformed_body_returns_structured_400(client, fake_admin, content, param):
    resp = client.post(
        "/v1/chat/completions",
        content=content,
        headers={"content-type": "application/json"},
    )
    err = assert_error_shape(resp, 400, "invalid_request")
    assert err["type"] == "invalid_request_error"
    if param is not None:
        assert err["param"] == param
    assert fake_admin.last_request() is None


def test_unknown_route_has_headers(client):
    resp = client.get("/nope")
    assert resp.status_code == 404
    assert "Traceback" not in resp.text
    assert resp.headers["x-gateway-cache"] == "miss"
