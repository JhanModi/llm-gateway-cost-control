"""evals/routing.py runs as a CLI (subprocess; no gateway imports here)."""

from __future__ import annotations

import json
import subprocess
import sys

from conftest import REPO_ROOT


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "evals.routing", *args],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60,
    )


def test_eval_runs_on_repo_file_without_revealing_unlabeled_predictions():
    rows = [l for l in (REPO_ROOT / "evals" / "routing.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) >= 50
    proc = _run()
    assert proc.returncode == 0, proc.stderr
    unlabeled = sum(1 for l in rows if not json.loads(l).get("label"))
    assert f"unlabeled: {unlabeled}" in proc.stdout
    if unlabeled == len(rows):
        assert "fast:" not in proc.stdout and "premium:" not in proc.stdout
        assert "accuracy" not in proc.stdout


def test_eval_reports_under_and_over_routing(tmp_path):
    f = tmp_path / "e.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"id": "u1", "prompt": "hello", "label": "premium"},            # routed fast -> under
        {"id": "o1", "prompt": "Analyze this step by step", "label": "fast"},  # routed premium -> over
        {"id": "ok", "prompt": "hi", "label": "fast"},
        {"prompt": "appended row without id or category", "label": ""},
    ]) + "\n", encoding="utf-8")
    proc = _run("--file", str(f))
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "labeled: 3   unlabeled: 1" in out
    assert "accuracy: 1/3" in out
    assert "UNDER-routed" in out and "u1" in out.split("UNDER-routed")[1].split("OVER-routed")[0]
    assert "o1" in out.split("OVER-routed")[1]


def test_eval_rejects_bad_label(tmp_path):
    f = tmp_path / "bad.jsonl"
    f.write_text('{"prompt": "x", "label": "medium"}\n', encoding="utf-8")
    proc = _run("--file", str(f))
    assert proc.returncode == 2
    assert "label must be" in proc.stderr
