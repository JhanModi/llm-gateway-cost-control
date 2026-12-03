"""providers.toml handling: disabled providers and invalid config."""

from __future__ import annotations

import os
import subprocess
import sys

import httpx
import pytest

from conftest import REPO_ROOT, _stop, provider_a, provider_b, start_gateway, write_providers_toml
from helpers import chat_body


def test_missing_key_disables_provider_and_warns_once(fake_a_service, fake_b_service, fake_b, tmp_path):
    providers = [
        provider_a(fake_a_service.url, api_key_env="NOT_SET_KEY_A"),
        provider_b(fake_b_service.url, name="b2", api_key_env="NOT_SET_KEY_B2"),
        provider_b(fake_b_service.url),
    ]
    env = {"NOT_SET_KEY_A": "", "NOT_SET_KEY_B2": ""}
    gw = start_gateway(tmp_path, providers, env)
    try:
        warnings = [
            l for l in gw.log_lines()
            if l.get("event") == "providers_disabled"
        ]
        assert len(warnings) == 1
        assert warnings[0]["level"] == "warning"
        assert warnings[0]["providers"] == [
            {"name": "a", "reason": "missing env var NOT_SET_KEY_A"},
            {"name": "b2", "reason": "missing env var NOT_SET_KEY_B2"},
        ]

        rows = httpx.get(f"{gw.url}/health/providers", timeout=5).json()["providers"]
        by_name = {r["name"]: r for r in rows}
        assert by_name["a"]["enabled"] is False
        assert by_name["a"]["state"] == "disabled"
        assert by_name["a"]["disabled_reason"] == "missing env var NOT_SET_KEY_A"
        assert by_name["b"]["enabled"] is True

        resp = httpx.post(f"{gw.url}/v1/chat/completions", json=chat_body(), timeout=10)
        assert resp.status_code == 200
        assert resp.headers["x-gateway-attempts"] == "b:200"  # disabled ones not attempted
    finally:
        _stop(gw.process)


def _run_gateway_expecting_failure(toml_path, extra_env=None) -> str:
    """Start the app's lifespan via uvicorn and expect it to exit with an error."""
    env = {**os.environ, "GATEWAY_PROVIDERS_FILE": str(toml_path), **(extra_env or {})}
    proc = subprocess.run(
        [sys.executable, "-m", "uvicorn", "gateway.app:app", "--port", "0", "--log-level", "error"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode != 0
    return proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda p: p.update(max_tokens_param="tokens"), "max_tokens_param"),
        (lambda p: p.update(timeout_s=0), "timeout_s"),
        (lambda p: p.update(name="Bad Name"), "name must match"),
        (lambda p: p.update(extra_body={"model": "x"}), "extra_body may not set"),
        (lambda p: p.pop("api_key_env"), "api_key_env is required"),
    ],
)
def test_invalid_provider_config_refuses_to_start(tmp_path, mutate, expected):
    p = provider_b("http://127.0.0.1:1")
    mutate(p)
    out = _run_gateway_expecting_failure(write_providers_toml(tmp_path / "p.toml", [p]))
    assert expected in out


def test_no_usable_providers_refuses_to_start(tmp_path):
    p = provider_a("http://127.0.0.1:1", api_key_env="NOT_SET_KEY_A")
    out = _run_gateway_expecting_failure(
        write_providers_toml(tmp_path / "p.toml", [p]), {"NOT_SET_KEY_A": ""}
    )
    assert "no usable providers" in out


def test_duplicate_names_refuse_to_start(tmp_path):
    p = provider_b("http://127.0.0.1:1")
    out = _run_gateway_expecting_failure(write_providers_toml(tmp_path / "p.toml", [p, p]))
    assert "duplicate provider names" in out


@pytest.mark.parametrize(
    "tiers, expected",
    [
        ({"fast": {"providers": ["b"]}}, "missing [tiers.premium]"),
        ({"fast": {"providers": ["b"]}, "premium": {"providers": ["nope"]}}, "unknown providers"),
        ({"fast": {"providers": []}, "premium": {"providers": ["b"]}}, "non-empty list"),
        ({"fast": {"providers": ["b"]}, "premium": {"providers": ["b"]},
          "turbo": {"providers": ["b"]}}, "unknown tiers"),
    ],
)
def test_invalid_tiers_refuse_to_start(tmp_path, tiers, expected):
    p = provider_b("http://127.0.0.1:1")
    out = _run_gateway_expecting_failure(write_providers_toml(tmp_path / "p.toml", [p], tiers))
    assert expected in out


def test_missing_quality_refuses_to_start(tmp_path):
    p = provider_b("http://127.0.0.1:1")
    p.pop("quality")
    out = _run_gateway_expecting_failure(write_providers_toml(tmp_path / "p.toml", [p]))
    assert "quality" in out


@pytest.mark.parametrize(
    "env, expected",
    [
        ({"GATEWAY_AUTO_ROUTER": "smart"}, "GATEWAY_AUTO_ROUTER must be one of"),
        ({"GATEWAY_JUDGE_PROVIDER": "nope"}, "GATEWAY_JUDGE_PROVIDER 'nope' is not a provider"),
        ({"GATEWAY_JUDGE_TIMEOUT_MS": "0"}, "GATEWAY_JUDGE_TIMEOUT_MS must be > 0"),
    ],
)
def test_invalid_router_settings_refuse_to_start(tmp_path, env, expected):
    p = provider_b("http://127.0.0.1:1")
    out = _run_gateway_expecting_failure(write_providers_toml(tmp_path / "p.toml", [p]), env)
    assert expected in out
