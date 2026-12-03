"""Black-box fixtures: run fake providers and the gateway as real local processes.

Rule: nothing in this directory may import from `gateway/`. Everything is
exercised over HTTP (plus reading the gateway's stdout log file).
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTUP_TIMEOUT_S = 20

# Timing used by the main test gateway. Kept small so timeout tests are quick.
PROVIDER_TIMEOUT_S = 2
TOTAL_TIMEOUT_S = 3

_live_processes: list[subprocess.Popen] = []


# ---------------------------------------------------------------------------
# LIVE marker handling
# ---------------------------------------------------------------------------


def _is_live_enabled() -> bool:
    return os.environ.get("LIVE", "").strip() == "1"


def pytest_collection_modifyitems(config, items):
    if _is_live_enabled():
        return
    skip_live = pytest.mark.skip(reason="live test: set LIVE=1 to run against real providers")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


# ---------------------------------------------------------------------------
# Process management
# ---------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class Service:
    url: str
    log_path: Path
    process: subprocess.Popen

    def log_text(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def log_lines(self) -> list[dict]:
        """Parsed JSON log lines written so far (non-JSON lines are skipped)."""
        lines = []
        for raw in self.log_text().splitlines():
            raw = raw.strip()
            if raw.startswith("{"):
                try:
                    lines.append(json.loads(raw))
                except ValueError:
                    pass
        return lines

    def wait_for_log(self, predicate, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for line in self.log_lines():
                if predicate(line):
                    return line
            time.sleep(0.05)
        raise AssertionError(f"no matching log line in:\n{self.log_text()}")

    def request_log(self, request_id: str) -> dict:
        return self.wait_for_log(
            lambda l: l.get("event") == "request" and l.get("request_id") == request_id
        )


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    # On Windows terminate() is TerminateProcess (immediate); on POSIX it is SIGTERM.
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


@atexit.register
def _stop_all() -> None:
    # Safety net so an interrupted run never leaves uvicorn holding a port.
    for proc in _live_processes:
        _stop(proc)


def start_service(
    app: str, env_overrides: dict[str, str], log_path: Path, drop_env=()
) -> Service:
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env.update(env_overrides)
    env["PYTHONUNBUFFERED"] = "1"

    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", app,
                "--host", "127.0.0.1", "--port", str(port),
                "--no-access-log", "--log-level", "warning",
            ],
            cwd=REPO_ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    _live_processes.append(proc)

    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"{app} exited during startup (code {proc.returncode}):\n"
                + log_path.read_text(encoding="utf-8", errors="replace")
            )
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return Service(url=url, log_path=log_path, process=proc)
        except httpx.HTTPError:
            pass
        time.sleep(0.1)

    _stop(proc)
    raise RuntimeError(
        f"{app} did not become healthy within {STARTUP_TIMEOUT_S}s:\n"
        + log_path.read_text(encoding="utf-8", errors="replace")
    )


# ---------------------------------------------------------------------------
# providers.toml writer (no extra dependency needed for this tiny subset)
# ---------------------------------------------------------------------------


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)  # JSON string escaping is valid TOML basic-string syntax
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"unsupported TOML value: {v!r}")


def default_tiers(providers: list[dict]) -> dict:
    names = [p["name"] for p in providers]
    return {"fast": {"providers": names}, "premium": {"providers": names}}


def write_providers_toml(path: Path, providers: list[dict], tiers: dict | None = None) -> Path:
    out = []
    for p in providers:
        out.append("[[providers]]")
        for k, v in p.items():
            if k != "extra_body":
                out.append(f"{k} = {_toml_value(v)}")
        if p.get("extra_body"):
            out.append("[providers.extra_body]")
            for k, v in p["extra_body"].items():
                out.append(f"{k} = {_toml_value(v)}")
        out.append("")
    for name, tier in (tiers if tiers is not None else default_tiers(providers)).items():
        out.append(f"[tiers.{name}]")
        for k, v in tier.items():
            out.append(f"{k} = {_toml_value(v)}")
        out.append("")
    path.write_text("\n".join(out), encoding="utf-8")
    return path


GATEWAY_ENV_VARS = (
    "GATEWAY_PROVIDERS_FILE",
    "GATEWAY_TOTAL_TIMEOUT_S",
    "GATEWAY_BREAKER_THRESHOLD",
    "GATEWAY_BREAKER_COOLDOWN_S",
    "GATEWAY_DEFAULT_OUTPUT_RESERVE",
    "GATEWAY_AUTO_ROUTER",
    "GATEWAY_JUDGE_TIMEOUT_MS",
    "GATEWAY_JUDGE_PROVIDER",
)


def start_gateway(
    tmp_dir: Path,
    providers: list[dict],
    env: dict[str, str] | None = None,
    tiers: dict | None = None,
) -> Service:
    toml_path = write_providers_toml(tmp_dir / "providers.toml", providers, tiers)
    overrides = {"GATEWAY_PROVIDERS_FILE": str(toml_path), **(env or {})}
    return start_service(
        "gateway.app:app", overrides, tmp_dir / "gateway.log", drop_env=GATEWAY_ENV_VARS
    )


# ---------------------------------------------------------------------------
# Fake providers
# ---------------------------------------------------------------------------


class FakeAdmin:
    def __init__(self, svc: Service) -> None:
        self.svc = svc
        self.url = svc.url

    def configure(self, **cfg) -> None:
        httpx.post(f"{self.url}/admin/config", json=cfg, timeout=5).raise_for_status()

    def reset(self) -> None:
        httpx.post(f"{self.url}/admin/reset", timeout=5).raise_for_status()

    def request_count(self) -> int:
        r = httpx.get(f"{self.url}/admin/stats", timeout=5)
        r.raise_for_status()
        return r.json()["request_count"]

    def requests(self) -> list[dict]:
        """Bodies of all chat requests since the last reset, oldest first."""
        r = httpx.get(f"{self.url}/admin/requests", timeout=5)
        r.raise_for_status()
        return r.json()["requests"]

    def last_request(self) -> dict | None:
        r = httpx.get(f"{self.url}/admin/last_request", timeout=5)
        r.raise_for_status()
        return r.json()["last_request"]


FAKE_ENV_VARS = ("FAKE_FAIL_STATUS", "FAKE_DELAY_MS")


def _start_fake(tmp_path_factory, name: str) -> Service:
    log_path = tmp_path_factory.mktemp(f"fake_{name}") / "fake.log"
    return start_service("fake_provider.app:app", {}, log_path, drop_env=FAKE_ENV_VARS)


@pytest.fixture(scope="session")
def fake_a_service(tmp_path_factory):
    svc = _start_fake(tmp_path_factory, "a")
    yield svc
    _stop(svc.process)


@pytest.fixture(scope="session")
def fake_b_service(tmp_path_factory):
    svc = _start_fake(tmp_path_factory, "b")
    yield svc
    _stop(svc.process)


@pytest.fixture
def fake_a(fake_a_service) -> FakeAdmin:
    admin = FakeAdmin(fake_a_service)
    admin.reset()
    return admin


@pytest.fixture
def fake_b(fake_b_service) -> FakeAdmin:
    admin = FakeAdmin(fake_b_service)
    admin.reset()
    return admin


# Extra body configured on provider b in the main test gateway.
B_EXTRA_BODY = {"seed": 7, "reasoning_effort": "none"}

# a: fast class, small window. b: premium class, bigger window.
A_CONTEXT_TOKENS = 1000
B_CONTEXT_TOKENS = 8000
DEFAULT_OUTPUT_RESERVE = 512

# fast = [a, b], premium = [b, a]
TIERS = {"fast": {"providers": ["a", "b"]}, "premium": {"providers": ["b", "a"]}}


def provider_a(url: str, **over) -> dict:
    return {
        "name": "a",
        "base_url": f"{url}/v1",
        "api_key_env": "FAKE_A_KEY",
        "model": "model-a",
        "max_tokens_param": "max_tokens",
        "timeout_s": PROVIDER_TIMEOUT_S,
        "quality": "fast",
        "max_context_tokens": A_CONTEXT_TOKENS,
        **over,
    }


def provider_b(url: str, **over) -> dict:
    return {
        "name": "b",
        "base_url": f"{url}/v1",
        "api_key_env": "",
        "model": "model-b",
        "max_tokens_param": "max_completion_tokens",
        "timeout_s": PROVIDER_TIMEOUT_S,
        "quality": "premium",
        "max_context_tokens": B_CONTEXT_TOKENS,
        "extra_body": B_EXTRA_BODY,
        **over,
    }


BASE_GATEWAY_ENV = {
    "FAKE_A_KEY": "key-a",
    "GATEWAY_TOTAL_TIMEOUT_S": str(TOTAL_TIMEOUT_S),
    "GATEWAY_DEFAULT_OUTPUT_RESERVE": str(DEFAULT_OUTPUT_RESERVE),
    # Explicit, so a GATEWAY_AUTO_ROUTER in the developer's .env never changes test routing.
    "GATEWAY_AUTO_ROUTER": "rules_v1",
}


# ---------------------------------------------------------------------------
# Gateways
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def gateway(fake_a_service, fake_b_service, tmp_path_factory):
    """Main gateway: providers a then b. Breaker effectively disabled so that
    failures in one test never change routing in another."""
    svc = start_gateway(
        tmp_path_factory.mktemp("gateway"),
        [provider_a(fake_a_service.url), provider_b(fake_b_service.url)],
        {**BASE_GATEWAY_ENV, "GATEWAY_BREAKER_THRESHOLD": "1000"},
        TIERS,
    )
    yield svc
    _stop(svc.process)


BREAKER_COOLDOWN_S = 1.0


@pytest.fixture
def breaker_gateway(fake_a_service, fake_b_service, tmp_path):
    """Fresh gateway per test with a real breaker: threshold 3, cooldown 1s."""
    svc = start_gateway(
        tmp_path,
        [provider_a(fake_a_service.url), provider_b(fake_b_service.url)],
        {
            **BASE_GATEWAY_ENV,
            "GATEWAY_BREAKER_THRESHOLD": "3",
            "GATEWAY_BREAKER_COOLDOWN_S": str(BREAKER_COOLDOWN_S),
        },
        TIERS,
    )
    yield svc
    _stop(svc.process)


@pytest.fixture
def client(gateway, fake_a, fake_b):
    with httpx.Client(base_url=gateway.url, timeout=15) as c:
        yield c


@pytest.fixture
def breaker_client(breaker_gateway, fake_a, fake_b):
    with httpx.Client(base_url=breaker_gateway.url, timeout=15) as c:
        yield c


@pytest.fixture
def strict_gateway(fake_a_service, fake_b_service, tmp_path):
    """Fresh gateway whose premium tier forbids degrading to a fast provider."""
    tiers = {
        "fast": {"providers": ["a", "b"]},
        "premium": {"providers": ["b", "a"], "allow_degraded": False},
    }
    svc = start_gateway(
        tmp_path,
        [provider_a(fake_a_service.url), provider_b(fake_b_service.url)],
        {**BASE_GATEWAY_ENV, "GATEWAY_BREAKER_THRESHOLD": "1000"},
        tiers,
    )
    yield svc
    _stop(svc.process)


JUDGE_TIMEOUT_MS = 500


@pytest.fixture(scope="session")
def judge_gateway(fake_a_service, fake_b_service, tmp_path_factory):
    """auto -> llm_judge. The judge asks fake a (first fast-class provider of the fast tier)."""
    svc = start_gateway(
        tmp_path_factory.mktemp("judge_gateway"),
        [provider_a(fake_a_service.url), provider_b(fake_b_service.url)],
        {
            **BASE_GATEWAY_ENV,
            "GATEWAY_BREAKER_THRESHOLD": "1000",
            "GATEWAY_AUTO_ROUTER": "llm_judge",
            "GATEWAY_JUDGE_TIMEOUT_MS": str(JUDGE_TIMEOUT_MS),
        },
        TIERS,
    )
    yield svc
    _stop(svc.process)
