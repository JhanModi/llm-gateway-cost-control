"""Circuit breaker behaviour. Each test gets a fresh gateway (threshold 3, cooldown 1s)."""

from __future__ import annotations

import threading
import time

import httpx

from conftest import BREAKER_COOLDOWN_S
from helpers import chat_body


def _post(c):
    return c.post("/v1/chat/completions", json=chat_body())


def _provider_row(c, name: str) -> dict:
    rows = c.get("/health/providers").json()["providers"]
    return next(r for r in rows if r["name"] == name)


def test_breaker_opens_after_three_failures_then_allows_one_trial(breaker_client, fake_a):
    c = breaker_client
    fake_a.configure(fail_status=503)

    for i in range(3):
        resp = _post(c)
        assert resp.status_code == 200
        assert resp.headers["x-gateway-attempts"] == "a:503,b:200"
    assert fake_a.request_count() == 3

    row = _provider_row(c, "a")
    assert row["state"] == "open"
    assert row["reason"] == "failures"
    assert row["consecutive_failures"] == 3
    assert 0 < row["retry_in_s"] <= BREAKER_COOLDOWN_S

    # Open: a is skipped entirely.
    resp = _post(c)
    assert resp.status_code == 200
    assert resp.headers["x-gateway-attempts"] == "a:circuit_open,b:200"
    assert fake_a.request_count() == 3

    # After the cooldown exactly one trial reaches a; it fails, so it reopens.
    time.sleep(BREAKER_COOLDOWN_S + 0.2)
    assert _provider_row(c, "a")["state"] == "half_open"
    resp = _post(c)
    assert resp.headers["x-gateway-attempts"] == "a:503,b:200"
    assert fake_a.request_count() == 4
    assert _provider_row(c, "a")["state"] == "open"

    resp = _post(c)
    assert resp.headers["x-gateway-attempts"] == "a:circuit_open,b:200"
    assert fake_a.request_count() == 4


def test_successful_trial_closes_breaker(breaker_client, fake_a):
    c = breaker_client
    fake_a.configure(fail_status=503)
    for _ in range(3):
        _post(c)
    assert _provider_row(c, "a")["state"] == "open"

    fake_a.configure()  # healthy again
    time.sleep(BREAKER_COOLDOWN_S + 0.2)
    resp = _post(c)
    assert resp.headers["x-gateway-attempts"] == "a:200"

    row = _provider_row(c, "a")
    assert row["state"] == "closed"
    assert row["consecutive_failures"] == 0
    assert row["reason"] is None


def test_half_open_lets_only_one_concurrent_trial_through(breaker_client, breaker_gateway, fake_a):
    c = breaker_client
    fake_a.configure(fail_status=503)
    for _ in range(3):
        _post(c)
    before = fake_a.request_count()

    fake_a.configure(delay_ms=800)  # healthy but slow, so the trial is in flight
    time.sleep(BREAKER_COOLDOWN_S + 0.2)

    results: list[str] = []

    def worker():
        r = httpx.post(f"{breaker_gateway.url}/v1/chat/completions", json=chat_body(), timeout=10)
        results.append(r.headers["x-gateway-attempts"])

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
        time.sleep(0.05)
    for t in threads:
        t.join()

    assert fake_a.request_count() - before == 1
    assert results.count("a:200") == 1
    assert results.count("a:circuit_open,b:200") == 3


def test_success_resets_consecutive_failures(breaker_client, fake_a):
    c = breaker_client
    fake_a.configure(fail_status=503, fail_count=2)
    _post(c)
    _post(c)
    assert _provider_row(c, "a")["consecutive_failures"] == 2
    resp = _post(c)  # a recovers
    assert resp.headers["x-gateway-attempts"] == "a:200"
    assert _provider_row(c, "a")["consecutive_failures"] == 0
    assert _provider_row(c, "a")["state"] == "closed"


def test_429_with_retry_after_opens_breaker_immediately(breaker_client, fake_a):
    c = breaker_client
    fake_a.configure(fail_status=429, retry_after="2")

    resp = _post(c)
    assert resp.headers["x-gateway-attempts"] == "a:429,b:200"

    row = _provider_row(c, "a")
    assert row["state"] == "open"  # after ONE failure, despite threshold 3
    assert row["reason"] == "rate_limited"
    assert 1.0 < row["retry_in_s"] <= 2.0  # Retry-After, not the 1s cooldown

    # Still open after the normal cooldown would have expired.
    time.sleep(BREAKER_COOLDOWN_S + 0.2)
    resp = _post(c)
    assert resp.headers["x-gateway-attempts"] == "a:circuit_open,b:200"
    assert fake_a.request_count() == 1

    # Once Retry-After has passed, one trial reaches a.
    fake_a.configure()
    time.sleep(1.0)
    resp = _post(c)
    assert resp.headers["x-gateway-attempts"] == "a:200"
    assert fake_a.request_count() == 2
    assert _provider_row(c, "a")["state"] == "closed"


def test_429_without_retry_after_counts_as_normal_failure(breaker_client, fake_a):
    c = breaker_client
    fake_a.configure(fail_status=429)

    _post(c)
    row = _provider_row(c, "a")
    assert row["state"] == "closed"
    assert row["consecutive_failures"] == 1

    _post(c)
    _post(c)
    row = _provider_row(c, "a")
    assert row["state"] == "open"
    assert row["reason"] == "failures"


def test_client_errors_do_not_trip_breaker(breaker_client, fake_a):
    c = breaker_client
    fake_a.configure(fail_status=400)
    for _ in range(4):
        assert _post(c).status_code == 400
    row = _provider_row(c, "a")
    assert row["state"] == "closed"
    assert row["consecutive_failures"] == 0
