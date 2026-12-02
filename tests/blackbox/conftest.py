"""Black-box fixtures: run fake_provider and the gateway as real local processes.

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

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTUP_TIMEOUT_S = 20

_live_processes: list[subprocess.Popen] = []


def _is_live_enabled() -> bool:
    return os.environ.get("LIVE", "").strip() == "1"


def pytest_collection_modifyitems(config, items):
    if _is_live_enabled():
        return
    skip_live = pytest.mark.skip(reason="live test: set LIVE=1 to run against the real provider")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class Service:
    url: str
    log_path: Path
    process: subprocess.Popen

    def log_lines(self) -> list[dict]:
        """Parsed JSON log lines written so far (non-JSON lines are skipped)."""
        lines = []
        for raw in self.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if raw.startswith("{"):
                try:
                    lines.append(json.loads(raw))
                except ValueError:
                    pass
        return lines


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


def _start(app: str, env_overrides: dict[str, str], log_path: Path, drop_env=()) -> Service:
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env.update(env_overrides)
    env["PYTHONUNBUFFERED"] = "1"

    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    log_file = open(log_path, "w", encoding="utf-8")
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
    log_file.close()  # the child has its own handle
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


FAKE_ENV_VARS = ("FAKE_FAIL_STATUS", "FAKE_DELAY_MS")
UPSTREAM_ENV_VARS = (
    "UPSTREAM_BASE_URL",
    "UPSTREAM_API_KEY",
    "UPSTREAM_MODEL",
    "UPSTREAM_PROVIDER_NAME",
    "UPSTREAM_TIMEOUT_S",
)

GATEWAY_TIMEOUT_S = 1


@pytest.fixture(scope="session")
def fake_provider(tmp_path_factory):
    log_path = tmp_path_factory.mktemp("fake") / "fake_provider.log"
    svc = _start("fake_provider.app:app", {}, log_path, drop_env=FAKE_ENV_VARS)
    yield svc
    _stop(svc.process)


@pytest.fixture(scope="session")
def gateway(fake_provider, tmp_path_factory):
    log_path = tmp_path_factory.mktemp("gateway") / "gateway.log"
    env = {
        "UPSTREAM_BASE_URL": f"{fake_provider.url}/v1",
        "UPSTREAM_API_KEY": "test-key",
        "UPSTREAM_MODEL": "fake-model",
        "UPSTREAM_PROVIDER_NAME": "fake",
        "UPSTREAM_TIMEOUT_S": str(GATEWAY_TIMEOUT_S),
    }
    svc = _start("gateway.app:app", env, log_path)
    yield svc
    _stop(svc.process)


@pytest.fixture(scope="session")
def live_gateway(tmp_path_factory):
    """Gateway configured from the real .env (no UPSTREAM_* overrides)."""
    log_path = tmp_path_factory.mktemp("live_gateway") / "gateway.log"
    svc = _start("gateway.app:app", {}, log_path)
    yield svc
    _stop(svc.process)


@pytest.fixture(autouse=True)
def _reset_fake_provider(request):
    if "fake_provider" in request.fixturenames or "gateway" in request.fixturenames:
        fake = request.getfixturevalue("fake_provider")
        httpx.post(f"{fake.url}/admin/reset", timeout=5).raise_for_status()
    yield


@pytest.fixture
def client(gateway):
    with httpx.Client(base_url=gateway.url, timeout=10) as c:
        yield c


@pytest.fixture
def fake_admin(fake_provider):
    class Admin:
        def configure(self, **cfg) -> None:
            httpx.post(f"{fake_provider.url}/admin/config", json=cfg, timeout=5).raise_for_status()

        def last_request(self) -> dict | None:
            r = httpx.get(f"{fake_provider.url}/admin/last_request", timeout=5)
            r.raise_for_status()
            return r.json()["last_request"]

    return Admin()
