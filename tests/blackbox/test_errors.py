"""Client-side errors: unsupported features, bad input, upstream 4xx mapping."""

from __future__ import annotations

import uuid

import pytest

from helpers import UPSTREAM_MARKER, assert_error_shape, chat_body


def test_stream_true_is_rejected(client, fake_a):
    resp = client.post("/v1/chat/completions", json=chat_body(stream=True))
    err = assert_error_shape(resp, 400, "streaming_not_supported")
    assert err["type"] == "invalid_request_error"
    assert err["param"] == "stream"
    assert "streaming not supported yet" in err["message"].lower()
    assert fake_a.request_count() == 0  # never reached a provider


@pytest.mark.parametrize(
    "extra, param",
    [
        ({"tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}, "tools"),
        ({"tool_choice": "auto"}, "tool_choice"),
    ],
)
def test_tools_are_rejected(client, fake_a, extra, param):
    resp = client.post("/v1/chat/completions", json=chat_body(**extra))
    err = assert_error_shape(resp, 400, "tools_not_supported")
    assert err["type"] == "invalid_request_error"
    assert err["param"] == param
    assert "not supported yet" in err["message"]
    assert fake_a.request_count() == 0


def test_n_greater_than_one_is_rejected(client, fake_a):
    resp = client.post("/v1/chat/completions", json=chat_body(n=3))
    err = assert_error_shape(resp, 400, "n_not_supported")
    assert err["param"] == "n"
    assert "not supported yet" in err["message"]
    assert fake_a.request_count() == 0


def test_n_equal_one_is_allowed(client):
    resp = client.post("/v1/chat/completions", json=chat_body(n=1))
    assert resp.status_code == 200, resp.text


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
        ('{"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}',
         "max_tokens"),
        ('[1, 2, 3]', None),                                          # not an object
    ],
)
def test_malformed_body_returns_structured_400(client, fake_a, content, param):
    resp = client.post(
        "/v1/chat/completions",
        content=content,
        headers={"content-type": "application/json"},
    )
    err = assert_error_shape(resp, 400, "invalid_request")
    assert err["type"] == "invalid_request_error"
    if param is not None:
        assert err["param"] == param
    assert fake_a.request_count() == 0


def test_unknown_route_has_headers(client):
    resp = client.get("/nope")
    assert resp.status_code == 404
    assert "Traceback" not in resp.text
    assert resp.headers["x-gateway-cache"] == "miss"


# ---------------------------------------------------------------------------
# Upstream 400/404/422: returned immediately with the gateway's own message
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 404, 422])
def test_upstream_client_error_is_returned_without_failover(client, fake_a, fake_b, status):
    fake_a.configure(fail_status=status)
    resp = client.post("/v1/chat/completions", json=chat_body())

    err = assert_error_shape(resp, status, "upstream_rejected")
    assert err["type"] == "invalid_request_error"
    assert resp.headers["x-gateway-attempts"] == f"a:{status}"
    assert resp.headers["x-gateway-provider"] == "a"
    assert fake_b.request_count() == 0


@pytest.mark.parametrize(
    "cfg",
    [
        {"error_code": "context_length_exceeded"},
        {"error_message": "This model's maximum context length is 8192 tokens. "
                          f"However, your messages resulted in 9000 tokens. {UPSTREAM_MARKER}"},
        {"error_message": f"Please reduce the length of the messages. {UPSTREAM_MARKER}"},
    ],
)
def test_upstream_context_length_error_fails_over(client, fake_a, fake_b, cfg):
    # Our estimate said it fits, but a disagrees: b (bigger window) should serve it.
    fake_a.configure(fail_status=400, **cfg)
    resp = client.post("/v1/chat/completions", json=chat_body())
    assert resp.status_code == 200, resp.text
    assert resp.headers["x-gateway-attempts"] == "a:too_long,b:200"
    assert fake_b.request_count() == 1


def test_upstream_context_length_error_everywhere_returns_400(client, fake_a, fake_b):
    for fake in (fake_a, fake_b):
        fake.configure(fail_status=400, error_code="context_length_exceeded")
    resp = client.post("/v1/chat/completions", json=chat_body())
    err = assert_error_shape(resp, 400, "context_length_exceeded")
    assert err["type"] == "invalid_request_error"
    assert resp.headers["x-gateway-attempts"] == "a:too_long,b:too_long"


def test_raw_upstream_message_is_logged_not_returned(client, gateway, fake_a):
    secret = f"{UPSTREAM_MARKER}-{uuid.uuid4()}"
    fake_a.configure(fail_status=400, error_message=f"bad param near: {secret}")
    rid = f"upstream-msg-{uuid.uuid4()}"
    resp = client.post("/v1/chat/completions", json=chat_body(), headers={"x-request-id": rid})

    assert_error_shape(resp, 400, "upstream_rejected")
    assert secret not in resp.text
    line = gateway.request_log(rid)
    assert secret in line["attempts"][0]["upstream_error"]
    assert line["error_code"] == "upstream_rejected"
