"""examples/quickstart.py runs against the gateway + fake provider."""

from __future__ import annotations

import os
import subprocess
import sys

from conftest import REPO_ROOT


def test_quickstart_example_runs(gateway, fake_a):
    env = {**os.environ, "GATEWAY_URL": f"{gateway.url}/v1", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "quickstart.py"), "quickstart ping"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Echo: quickstart ping" in proc.stdout
    assert "model=model-a" in proc.stdout
    # The SDK's max_completion_tokens reached provider a as max_tokens.
    assert fake_a.last_request()["body"]["max_tokens"] == 200
