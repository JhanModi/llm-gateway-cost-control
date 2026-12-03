"""Request normalization: max tokens translation and per-provider extra_body.

Provider a uses max_tokens_param="max_tokens"; provider b uses
"max_completion_tokens" and has extra_body (see conftest.B_EXTRA_BODY).
"""

from __future__ import annotations

import pytest

from conftest import B_EXTRA_BODY
from helpers import assert_error_shape, chat_body

CLIENT_VARIANTS = [
    pytest.param({"max_tokens": 50}, id="client-max_tokens"),
    pytest.param({"max_completion_tokens": 50}, id="client-max_completion_tokens"),
    pytest.param({"max_tokens": 50, "max_completion_tokens": 50}, id="client-both-equal"),
]


@pytest.mark.parametrize("client_params", CLIENT_VARIANTS)
def test_max_tokens_translated_for_provider_a(client, fake_a, client_params):
    resp = client.post("/v1/chat/completions", json=chat_body(**client_params))
    assert resp.headers["x-gateway-provider"] == "a", resp.text
    body = fake_a.last_request()["body"]
    assert body["max_tokens"] == 50
    assert "max_completion_tokens" not in body


@pytest.mark.parametrize("client_params", CLIENT_VARIANTS)
def test_max_tokens_translated_for_provider_b(client, fake_a, fake_b, client_params):
    fake_a.configure(fail_status=503)
    resp = client.post("/v1/chat/completions", json=chat_body(**client_params))
    assert resp.headers["x-gateway-provider"] == "b", resp.text
    body = fake_b.last_request()["body"]
    assert body["max_completion_tokens"] == 50
    assert "max_tokens" not in body


def test_conflicting_max_tokens_is_rejected(client, fake_a):
    resp = client.post(
        "/v1/chat/completions", json=chat_body(max_tokens=50, max_completion_tokens=60)
    )
    err = assert_error_shape(resp, 400, "conflicting_parameters")
    assert err["type"] == "invalid_request_error"
    assert fake_a.request_count() == 0


def test_no_max_tokens_sends_neither(client, fake_a):
    client.post("/v1/chat/completions", json=chat_body())
    body = fake_a.last_request()["body"]
    assert "max_tokens" not in body
    assert "max_completion_tokens" not in body


def test_extra_body_arrives_and_overrides_client_values(client, fake_a, fake_b):
    fake_a.configure(fail_status=503)
    resp = client.post(
        "/v1/chat/completions",
        json=chat_body(seed=1, temperature=0.3, reasoning_effort="high"),
    )
    assert resp.headers["x-gateway-provider"] == "b", resp.text

    body = fake_b.last_request()["body"]
    assert body["seed"] == B_EXTRA_BODY["seed"]  # extra_body beat the client's seed=1
    assert body["reasoning_effort"] == B_EXTRA_BODY["reasoning_effort"]
    assert body["temperature"] == 0.3  # untouched client param still forwarded
    assert body["model"] == "model-b"


def test_provider_without_extra_body_gets_client_values(client, fake_a):
    client.post("/v1/chat/completions", json=chat_body(seed=1))
    body = fake_a.last_request()["body"]
    assert body["seed"] == 1
    assert "reasoning_effort" not in body
