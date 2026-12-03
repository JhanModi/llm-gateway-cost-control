"""Failover across providers a -> b (main gateway, breaker effectively off)."""

from __future__ import annotations

import time
import uuid

import pytest

from conftest import TOTAL_TIMEOUT_S, free_port, provider_b, start_gateway
from helpers import UPSTREAM_MARKER, assert_error_shape, assert_no_upstream_text, chat_body


def _post(client, **kw):
    return client.post("/v1/chat/completions", json=chat_body("failover please"), **kw)


def test_a_503_is_served_by_b(client, fake_a, fake_b):
    fake_a.configure(fail_status=503)
    resp = _post(client)

    assert resp.status_code == 200, resp.text
    assert resp.headers["x-gateway-attempts"] == "a:503,b:200"
    assert resp.headers["x-gateway-provider"] == "b"
    assert resp.json()["model"] == "model-b"
    assert "failover please" in resp.json()["choices"][0]["message"]["content"]
    assert fake_a.request_count() == 1
    assert fake_b.request_count() == 1


@pytest.mark.parametrize("status", [500, 502, 504])
def test_a_5xx_is_served_by_b(client, fake_a, status):
    fake_a.configure(fail_status=status)
    resp = _post(client)
    assert resp.status_code == 200
    assert resp.headers["x-gateway-attempts"] == f"a:{status},b:200"


def test_a_429_is_served_by_b(client, fake_a):
    fake_a.configure(fail_status=429)
    resp = _post(client)
    assert resp.status_code == 200
    assert resp.headers["x-gateway-attempts"] == "a:429,b:200"
    assert resp.headers["x-gateway-provider"] == "b"


def test_a_timeout_is_served_by_b_within_deadline(client, fake_a):
    fake_a.configure(delay_ms=5000)  # a's timeout_s is 2
    start = time.monotonic()
    resp = _post(client)
    elapsed = time.monotonic() - start

    assert resp.status_code == 200, resp.text
    assert resp.headers["x-gateway-attempts"] == "a:timeout,b:200"
    assert resp.headers["x-gateway-provider"] == "b"
    assert elapsed < TOTAL_TIMEOUT_S
    assert int(resp.headers["x-gateway-latency-ms"]) < TOTAL_TIMEOUT_S * 1000


def test_total_deadline_caps_later_attempts(client, fake_a, fake_b):
    # a uses its full 2s; b only gets the 1s left of the 3s total deadline.
    fake_a.configure(delay_ms=5000)
    fake_b.configure(delay_ms=5000)
    start = time.monotonic()
    resp = _post(client)
    elapsed = time.monotonic() - start

    err = assert_error_shape(resp, 503, "all_providers_failed")
    assert resp.headers["x-gateway-attempts"] == "a:timeout,b:timeout"
    assert "a (timeout)" in err["message"] and "b (timeout)" in err["message"]
    assert TOTAL_TIMEOUT_S - 0.3 <= elapsed < TOTAL_TIMEOUT_S + 0.7


def test_both_down_returns_all_providers_failed(client, fake_a, fake_b):
    fake_a.configure(fail_status=503)
    fake_b.configure(fail_status=429)
    resp = _post(client)

    err = assert_error_shape(resp, 503, "all_providers_failed")
    assert err["type"] == "upstream_error"
    assert err["message"] == "All providers failed: a (503), b (429)."
    assert resp.headers["x-gateway-attempts"] == "a:503,b:429"
    assert resp.headers["x-gateway-provider"] == "none"


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_fails_over_and_logs_error(client, gateway, fake_a, status):
    fake_a.configure(fail_status=status)
    rid = f"auth-{uuid.uuid4()}"
    resp = _post(client, headers={"x-request-id": rid})

    assert resp.status_code == 200
    assert resp.headers["x-gateway-attempts"] == f"a:{status},b:200"
    assert_no_upstream_text(resp)

    line = gateway.wait_for_log(
        lambda l: l.get("event") == "upstream_auth_failed" and l.get("request_id") == rid
    )
    assert line["level"] == "error"
    assert line["provider"] == "a"
    assert line["status"] == status
    assert UPSTREAM_MARKER in line["upstream_error"]


def test_invalid_json_from_a_is_served_by_b(client, fake_a):
    fake_a.configure(invalid_json=True)
    resp = _post(client)
    assert resp.status_code == 200
    assert resp.headers["x-gateway-attempts"] == "a:invalid_response,b:200"
    assert_no_upstream_text(resp)


def test_connect_error_is_served_by_next(fake_b_service, fake_b, tmp_path):
    dead = {
        "name": "dead",
        "base_url": f"http://127.0.0.1:{free_port()}/v1",
        "api_key_env": "",
        "model": "nothing",
        "quality": "fast",
        "max_tokens_param": "max_tokens",
        # Windows retries a refused localhost connect for ~2s before failing.
        "timeout_s": 10,
    }
    gw = start_gateway(tmp_path, [dead, provider_b(fake_b_service.url)])
    try:
        import httpx

        resp = httpx.post(f"{gw.url}/v1/chat/completions", json=chat_body(), timeout=10)
        assert resp.status_code == 200, resp.text
        assert resp.headers["x-gateway-attempts"] == "dead:connect_error,b:200"
    finally:
        gw.process.terminate()
        gw.process.wait(timeout=10)


FAILURE_CONFIGS = [
    {"fail_status": 400},
    {"fail_status": 401},
    {"fail_status": 403},
    {"fail_status": 404},
    {"fail_status": 422},
    # No Retry-After here: it would (correctly) open breakers on this shared
    # gateway. Retry-After is covered in test_breaker.py with fresh gateways.
    {"fail_status": 429},
    {"fail_status": 500},
    {"fail_status": 503},
    {"invalid_json": True},
]


@pytest.mark.parametrize("cfg", FAILURE_CONFIGS, ids=lambda c: "-".join(map(str, c.values())))
def test_no_raw_upstream_text_in_any_response(client, fake_a, fake_b, cfg):
    fake_a.configure(**cfg)
    fake_b.configure(**cfg)
    resp = _post(client)
    assert resp.status_code >= 400
    assert_no_upstream_text(resp)
    assert_error_shape(resp, resp.status_code)
