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


def _section(out: str, title: str) -> str:
    """Text of one '=== title: N labeled ===' group section."""
    return out.split(f"=== {title}:")[1].split("\n=== ")[0].split("\naccuracy by category")[0]


def test_eval_reports_needs_tools_and_other_rows_separately(tmp_path):
    f = tmp_path / "g.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"id": "tu", "prompt": "hello", "label": "premium", "needs_tools": True},       # under, tools
        {"id": "tk", "prompt": "hi there", "label": "fast", "needs_tools": True},       # correct, tools
        {"id": "oo", "prompt": "Analyze this step by step", "label": "fast"},           # over, other
        {"id": "ok", "prompt": "hi", "label": "fast", "needs_tools": False},            # correct, other
        {"id": "ul", "prompt": "unlabeled tools row", "label": "", "needs_tools": True},
    ]) + "\n", encoding="utf-8")
    proc = _run("--file", str(f))
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "labeled: 4   unlabeled: 1   needs_tools: 3" in out

    all_rows = _section(out, "all rows")
    assert "4 labeled" in out.split("=== all rows:")[1].split("\n")[0]
    assert "accuracy: 2/4" in all_rows and "tu" in all_rows and "oo" in all_rows

    tools = _section(out, "needs_tools rows")
    assert "accuracy: 1/2" in tools
    assert "tu" in tools.split("UNDER-routed")[1].split("OVER-routed")[0]
    assert "oo" not in tools and "ul" not in tools

    other = _section(out, "other rows (no needs_tools)")
    assert "accuracy: 1/2" in other
    assert "oo" in other.split("OVER-routed")[1]
    assert "tu" not in other


def test_eval_group_with_no_labeled_rows(tmp_path):
    f = tmp_path / "n.jsonl"
    f.write_text(json.dumps({"id": "a", "prompt": "hi", "label": "fast"}) + "\n", encoding="utf-8")
    proc = _run("--file", str(f))
    assert proc.returncode == 0, proc.stderr
    assert "no labeled rows in this group" in _section(proc.stdout, "needs_tools rows")


def test_eval_rejects_non_boolean_needs_tools(tmp_path):
    f = tmp_path / "bad.jsonl"
    f.write_text('{"prompt": "x", "label": "", "needs_tools": "yes"}\n', encoding="utf-8")
    proc = _run("--file", str(f))
    assert proc.returncode == 2
    assert "needs_tools must be true or false" in proc.stderr
