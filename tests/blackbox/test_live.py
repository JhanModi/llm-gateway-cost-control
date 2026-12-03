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


def _chat(url: str, timeout: float = 90) -> httpx.Response:
    return httpx.post(
        f"{url}/v1/chat/completions",
        json={
            "model": "anything",
            "messages": [{"role": "user", "content": "Reply with the single word: pong"}],
            "max_tokens": 512,  # generous: reasoning tokens count against this budget
        },
        timeout=timeout,
    )


def _assert_ok(resp: httpx.Response) -> None:
    assert resp.status_code == 200, resp.text
    for name in ("x-request-id", "x-gateway-provider", "x-gateway-latency-ms", "x-gateway-cache"):
        assert name in resp.headers
    data = resp.json()
    assert data["object"] == "chat.completion"
    content = data["choices"][0]["message"]["content"]
    assert isinstance(content, str) and content.strip()
    assert data["usage"]["prompt_tokens"] > 0
    assert data["usage"]["completion_tokens"] > 0


def test_live_groq_default_config(tmp_path):
    _require_groq_key()
    # Default providers.toml from the repo root (GATEWAY_PROVIDERS_FILE unset).
    svc = start_service(
        "gateway.app:app", {}, tmp_path / "gateway.log", drop_env=("GATEWAY_PROVIDERS_FILE",)
    )
    try:
        resp = _chat(svc.url)
        _assert_ok(resp)
        assert resp.headers["x-gateway-provider"] == "groq"
        assert resp.headers["x-gateway-attempts"] == "groq:200"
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
