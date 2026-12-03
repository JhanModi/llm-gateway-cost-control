"""Step 3: tiers, auto routing, degraded premium, context guard, truncation,
reasoning stripping, Retry-After on all-failed 503.

Main gateway: a = fast class (window 1000), b = premium class (window 8000);
tiers fast = [a, b], premium = [b, a]; default output reserve 512.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from conftest import A_CONTEXT_TOKENS, DEFAULT_OUTPUT_RESERVE
from helpers import assert_error_shape, chat_body


def _post(c, content="Hello!", model="fast", **kw):
    headers = kw.pop("headers", None)
    return c.post("/v1/chat/completions", json=chat_body(content, model=model, **kw), headers=headers)


# ---------------------------------------------------------------------------
# Tiers
# ---------------------------------------------------------------------------


def test_fast_goes_to_fast_provider(client):
    resp = _post(client, model="fast")
    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "a"
    assert resp.headers["x-gateway-route"] == "fast:explicit"
    assert "x-gateway-degraded" not in resp.headers


def test_premium_goes_to_premium_provider(client):
    resp = _post(client, model="premium")
    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "b"
    assert resp.headers["x-gateway-route"] == "premium:explicit"
    assert resp.headers["x-gateway-attempts"] == "b:200"
    assert "x-gateway-degraded" not in resp.headers


def test_unknown_model_is_rejected(client, fake_a, fake_b):
    resp = _post(client, model="gpt-4o")
    err = assert_error_shape(resp, 400, "model_not_found")
    assert err["param"] == "model"
    assert "auto, fast, premium" in err["message"]
    assert fake_a.request_count() == 0 and fake_b.request_count() == 0


def test_models_endpoint_lists_tiers(client):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert [m["id"] for m in data["data"]] == ["auto", "fast", "premium"]
    for m in data["data"]:
        assert m["object"] == "model"
        assert m["owned_by"] == "gateway"
        assert isinstance(m["created"], int)


def test_premium_degrades_to_fast_provider_with_header(client, fake_b):
    fake_b.configure(fail_status=503)
    resp = _post(client, model="premium")
    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "a"
    assert resp.headers["x-gateway-attempts"] == "b:503,a:200"
    assert resp.headers["x-gateway-degraded"] == "true"


def test_fast_served_by_premium_is_not_degraded(client, fake_a):
    fake_a.configure(fail_status=503)
    resp = _post(client, model="fast")
    assert resp.headers["x-gateway-provider"] == "b"
    assert "x-gateway-degraded" not in resp.headers


def test_allow_degraded_false_returns_503(strict_gateway, fake_a, fake_b):
    fake_b.configure(fail_status=503)
    resp = httpx.post(
        f"{strict_gateway.url}/v1/chat/completions", json=chat_body(model="premium"), timeout=10
    )
    err = assert_error_shape(resp, 503, "all_providers_failed")
    assert resp.headers["x-gateway-attempts"] == "b:503"
    assert "x-gateway-degraded" not in resp.headers
    assert fake_a.request_count() == 0
    assert "b (503)" in err["message"]


# ---------------------------------------------------------------------------
# Auto routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt, route, provider",
    [
        ("What are your opening hours on Saturday?", "auto>fast:rules_v1/short_simple", "a"),
        ("Translate 'thank you for your patience' into Spanish.", "auto>fast:rules_v1/simple_task", "a"),
        (
            "Analyze our Q3 churn step by step and compare the two retention plans.",
            "auto>premium:rules_v1/complex_ask",
            "b",
        ),
        ("```python\nprint(sum(range(10)))\n```\nWhat does this output?", "auto>premium:rules_v1/code", "b"),
    ],
)
def test_auto_routes_with_reason(client, gateway, prompt, route, provider):
    rid = f"auto-{uuid.uuid4()}"
    resp = _post(client, prompt, model="auto", headers={"x-request-id": rid})
    assert resp.status_code == 200, resp.text
    assert resp.headers["x-gateway-route"] == route
    assert resp.headers["x-gateway-provider"] == provider

    line = gateway.request_log(rid)
    assert line["requested_model"] == "auto"
    assert line["tier"] == route.split(">")[1].split(":")[0]
    assert line["route_reason"] == route.split("/")[1]
    assert line["auto_router"] == "rules_v1"


def test_auto_long_conversation_goes_premium(client):
    messages = []
    for i in range(7):
        messages += [{"role": "user", "content": f"ok {i}"}, {"role": "assistant", "content": "ok"}]
    resp = client.post("/v1/chat/completions", json={"model": "auto", "messages": messages})
    assert resp.headers["x-gateway-route"] == "auto>premium:rules_v1/long_conversation"


def test_auto_is_deterministic(client):
    prompt = "Can you summarize this paragraph for me? It is about our refund policy."
    routes = {_post(client, prompt, model="auto").headers["x-gateway-route"] for _ in range(5)}
    assert len(routes) == 1


# ---------------------------------------------------------------------------
# Context-window guard
# ---------------------------------------------------------------------------


def test_oversized_prompt_skips_small_context_provider(client, fake_a):
    prompt = "word " * 500  # ~625 tokens + 512 reserve > a's 1000
    resp = _post(client, prompt)
    assert resp.status_code == 200, resp.text
    assert resp.headers["x-gateway-attempts"] == "a:too_long,b:200"
    assert resp.headers["x-gateway-provider"] == "b"
    assert fake_a.request_count() == 0


def test_output_reserve_counts_toward_fit(client):
    prompt = "x" * 1600  # ~400 tokens: fits a with the default 512 reserve...
    assert _post(client, prompt).headers["x-gateway-attempts"] == "a:200"
    # ...but not when the client asks for 700 output tokens.
    resp = _post(client, prompt, max_tokens=700)
    assert resp.headers["x-gateway-attempts"] == "a:too_long,b:200"


def test_prompt_too_big_for_every_provider_is_400(client, fake_a, fake_b):
    resp = _post(client, "x" * 40_000)  # ~10000 tokens > b's 8000
    err = assert_error_shape(resp, 400, "context_length_exceeded")
    assert err["type"] == "invalid_request_error"
    assert resp.headers["x-gateway-attempts"] == "a:too_long,b:too_long"
    assert fake_a.request_count() == 0 and fake_b.request_count() == 0


def test_non_latin_text_is_counted_conservatively(client):
    # 700 non-ASCII chars count as 700 tokens -> 700 + 512 reserve > 1000.
    cjk = "请帮我查询订单状态。" * 70
    assert len(cjk) == 700
    resp = _post(client, cjk)
    assert resp.headers["x-gateway-attempts"] == "a:too_long,b:200"

    # The same length in ASCII is ~175 tokens and fits a.
    resp = _post(client, "a" * 700)
    assert resp.headers["x-gateway-attempts"] == "a:200"
    assert DEFAULT_OUTPUT_RESERVE + 700 > A_CONTEXT_TOKENS


# ---------------------------------------------------------------------------
# Output truncation by the context window
# ---------------------------------------------------------------------------


def test_window_cut_reply_fails_over(client, gateway, fake_a, fake_b):
    fake_a.configure(truncate_at=5)  # finish_reason length at 5 tokens, client allowed 100
    rid = f"trunc-{uuid.uuid4()}"
    resp = _post(client, max_tokens=100, headers={"x-request-id": rid})
    assert resp.status_code == 200
    assert resp.headers["x-gateway-attempts"] == "a:truncated,b:200"
    assert resp.headers["x-gateway-provider"] == "b"
    assert "x-gateway-truncated" not in resp.headers
    assert resp.json()["choices"][0]["finish_reason"] == "stop"


def test_window_cut_everywhere_returns_truncated_reply(client, fake_a, fake_b):
    fake_a.configure(truncate_at=5)
    fake_b.configure(truncate_at=7)
    resp = _post(client, max_tokens=100)
    assert resp.status_code == 200
    assert resp.headers["x-gateway-attempts"] == "a:truncated,b:truncated"
    assert resp.headers["x-gateway-truncated"] == "context_window"
    assert resp.headers["x-gateway-provider"] == "a"  # first truncated reply is kept
    assert resp.json()["choices"][0]["finish_reason"] == "length"


def test_length_stop_at_client_limit_is_not_truncation(client, fake_a):
    fake_a.configure(truncate_at=100)
    resp = _post(client, max_tokens=100)
    assert resp.headers["x-gateway-attempts"] == "a:200"
    assert "x-gateway-truncated" not in resp.headers


def test_window_cut_uses_default_reserve_when_client_sets_no_limit(client, fake_a):
    fake_a.configure(truncate_at=DEFAULT_OUTPUT_RESERVE - 1)
    assert _post(client).headers["x-gateway-attempts"] == "a:truncated,b:200"
    fake_a.configure(truncate_at=DEFAULT_OUTPUT_RESERVE)
    assert _post(client).headers["x-gateway-attempts"] == "a:200"


def test_window_cut_does_not_trip_breaker(breaker_client, fake_a):
    fake_a.configure(truncate_at=5)
    for _ in range(4):
        _post(breaker_client, max_tokens=100)
    rows = breaker_client.get("/health/providers").json()["providers"]
    a = next(r for r in rows if r["name"] == "a")
    assert a["state"] == "closed"
    assert a["consecutive_failures"] == 0


# ---------------------------------------------------------------------------
# Reasoning fields
# ---------------------------------------------------------------------------


def test_reasoning_fields_are_stripped_and_tokens_logged(client, gateway, fake_a):
    fake_a.configure(reasoning="Let me think about this carefully before answering.")
    rid = f"reason-{uuid.uuid4()}"
    resp = _post(client, headers={"x-request-id": rid})
    assert resp.status_code == 200

    message = resp.json()["choices"][0]["message"]
    assert "reasoning" not in message
    assert "reasoning_content" not in message
    assert message["content"].startswith("Echo:")
    assert "think about this" not in resp.text
    # usage passes through unchanged (including the details block)
    assert resp.json()["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0

    line = gateway.request_log(rid)
    assert line["reasoning_tokens"] == resp.json()["usage"]["completion_tokens_details"]["reasoning_tokens"]


# ---------------------------------------------------------------------------
# Retry-After on all-providers-failed (fresh gateways: breakers change state)
# ---------------------------------------------------------------------------


def test_all_rate_limited_503_has_smallest_retry_after(breaker_client, fake_a, fake_b):
    fake_a.configure(fail_status=429, retry_after="5")
    fake_b.configure(fail_status=429, retry_after="3")
    resp = _post(breaker_client)
    assert_error_shape(resp, 503, "all_providers_failed")
    assert resp.headers["x-gateway-attempts"] == "a:429,b:429"
    assert resp.headers["retry-after"] == "3"

    # Both breakers are now open: skipped, still with a Retry-After.
    resp = _post(breaker_client)
    assert resp.headers["x-gateway-attempts"] == "a:circuit_open,b:circuit_open"
    assert int(resp.headers["retry-after"]) in (2, 3)


def test_429_without_retry_after_gives_no_retry_after(breaker_client, fake_a, fake_b):
    fake_a.configure(fail_status=429)
    fake_b.configure(fail_status=429)
    resp = _post(breaker_client)
    assert_error_shape(resp, 503, "all_providers_failed")
    assert "retry-after" not in resp.headers


def test_mixed_failure_gives_no_retry_after(breaker_client, fake_a, fake_b):
    fake_a.configure(fail_status=429, retry_after="5")
    fake_b.configure(fail_status=503)  # wait unknown
    resp = _post(breaker_client)
    assert_error_shape(resp, 503, "all_providers_failed")
    assert "retry-after" not in resp.headers
