"""Live tests against real providers. Run only with LIVE=1.

They use the repo's providers.toml so they test the real configuration.
"""

from __future__ import annotations

import tomllib

import httpx
import pytest
from dotenv import dotenv_values

from conftest import REPO_ROOT, _stop, free_port, start_gateway, start_service

pytestmark = pytest.mark.live

OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"


def _repo_provider(name: str) -> dict:
    with open(REPO_ROOT / "providers.toml", "rb") as f:
        providers = tomllib.load(f)["providers"]
    return dict(next(p for p in providers if p["name"] == name))


def _require_ollama(model: str) -> None:
    try:
        tags = httpx.get(OLLAMA_TAGS_URL, timeout=3).json()
    except (httpx.HTTPError, ValueError):
        pytest.skip(f"Ollama is not running at {OLLAMA_TAGS_URL}; start it with `ollama serve`")
    names = {m.get("name") for m in tags.get("models", [])}
    if model not in names:
        pytest.skip(f"Ollama is running but model {model!r} is not pulled; run `ollama pull {model}`")


def _require_groq_key() -> None:
    import os

    if not (os.environ.get("GROQ_API_KEY") or dotenv_values(REPO_ROOT / ".env").get("GROQ_API_KEY")):
        pytest.skip("GROQ_API_KEY is not set in the environment or .env")


SIMPLE_PROMPT = "Reply with the single word: pong"
COMPLEX_PROMPT = (
    "Analyze the trade-offs between a monthly and an annual subscription plan for a "
    "small SaaS company, step by step. Keep it under 120 words."
)


def _chat(url: str, model: str = "fast", prompt: str = SIMPLE_PROMPT, timeout: float = 90):
    return httpx.post(
        f"{url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512,  # generous: reasoning tokens count against this budget
        },
        timeout=timeout,
    )


def _default_gateway(tmp_path, env: dict[str, str] | None = None):
    # Repo-root providers.toml (GATEWAY_PROVIDERS_FILE unset) and the real .env.
    return start_service(
        "gateway.app:app", env or {}, tmp_path / "gateway.log", drop_env=("GATEWAY_PROVIDERS_FILE",)
    )


RULES_V1 = {"GATEWAY_AUTO_ROUTER": "rules_v1"}


def _assert_ok(resp: httpx.Response) -> None:
    assert resp.status_code == 200, resp.text
    for name in ("x-request-id", "x-gateway-provider", "x-gateway-latency-ms", "x-gateway-cache"):
        assert name in resp.headers
    data = resp.json()
    assert data["object"] == "chat.completion"
    message = data["choices"][0]["message"]
    assert isinstance(message["content"], str) and message["content"].strip()
    assert "reasoning" not in message and "reasoning_content" not in message
    assert data["usage"]["prompt_tokens"] > 0
    assert data["usage"]["completion_tokens"] > 0


def test_live_premium_is_groq(tmp_path):
    _require_groq_key()
    svc = _default_gateway(tmp_path)
    try:
        resp = _chat(svc.url, model="premium")
        _assert_ok(resp)
        assert resp.headers["x-gateway-provider"] == "groq"
        assert resp.headers["x-gateway-attempts"] == "groq:200"
    finally:
        _stop(svc.process)


def test_live_auto_simple_prompt_served_by_ollama(tmp_path):
    _require_ollama(_repo_provider("ollama")["model"])
    svc = _default_gateway(tmp_path, RULES_V1)
    try:
        resp = _chat(svc.url, model="auto", prompt=SIMPLE_PROMPT)
        _assert_ok(resp)
        assert resp.headers["x-gateway-route"] == "auto>fast:rules_v1/short_simple"
        assert resp.headers["x-gateway-provider"] == "ollama"
    finally:
        _stop(svc.process)


def test_live_auto_complex_prompt_served_by_groq(tmp_path):
    _require_groq_key()
    svc = _default_gateway(tmp_path, RULES_V1)
    try:
        resp = _chat(svc.url, model="auto", prompt=COMPLEX_PROMPT)
        _assert_ok(resp)
        assert resp.headers["x-gateway-route"] == "auto>premium:rules_v1/complex_ask"
        assert resp.headers["x-gateway-provider"] == "groq"
        assert "x-gateway-degraded" not in resp.headers
    finally:
        _stop(svc.process)


def test_live_ollama_smoke(tmp_path):
    ollama = _repo_provider("ollama")
    _require_ollama(ollama["model"])
    svc = start_gateway(tmp_path, [ollama])
    try:
        resp = _chat(svc.url)
        _assert_ok(resp)
        assert resp.headers["x-gateway-provider"] == "ollama"
    finally:
        _stop(svc.process)


def test_live_failover_dead_groq_to_ollama(tmp_path):
    ollama = _repo_provider("ollama")
    _require_ollama(ollama["model"])
    dead_groq = _repo_provider("groq")
    dead_groq.update(base_url=f"http://127.0.0.1:{free_port()}/v1", api_key_env="")
    svc = start_gateway(tmp_path, [dead_groq, ollama])
    try:
        resp = _chat(svc.url)
        _assert_ok(resp)
        assert resp.headers["x-gateway-provider"] == "ollama"
        assert resp.headers["x-gateway-attempts"] == "groq:connect_error,ollama:200"
    finally:
        _stop(svc.process)


def test_live_llm_judge_decides_auto(tmp_path):
    """Real qwen judge: a valid one-word verdict (or a safe premium fallback) is reported."""
    _require_ollama(_repo_provider("ollama")["model"])
    _require_groq_key()
    # Generous judge timeout here: this test checks wiring, not the latency budget.
    svc = _default_gateway(tmp_path, {"GATEWAY_AUTO_ROUTER": "llm_judge", "GATEWAY_JUDGE_TIMEOUT_MS": "10000"})
    try:
        resp = _chat(svc.url, model="auto", prompt=SIMPLE_PROMPT)
        _assert_ok(resp)
        route = resp.headers["x-gateway-route"]
        assert route in ("auto>fast:llm_judge/verdict", "auto>premium:llm_judge/verdict"), route
        log = svc.request_log(resp.headers["x-request-id"])
        assert log["judge_outcome"] == "verdict" and isinstance(log["judge_ms"], int)
    finally:
        _stop(svc.process)
