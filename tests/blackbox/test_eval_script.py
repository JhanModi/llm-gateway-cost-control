"""evals/routing.py and evals/split.py run as CLIs (subprocess; no gateway imports here).

Eval runs use tmp files and skip llm_judge unless a test is about it, so they never
depend on a local model.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from conftest import REPO_ROOT, free_port, provider_a, provider_b, write_providers_toml

NO_JUDGE = "always_fast,always_premium,rules_v1,rules_v2"


def _run(*args: str, module: str = "evals.routing", env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})},
    )


def _write(path, rows) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _section(out: str, title: str) -> str:
    """Text of one '=== dev / <title>: N labeled ... ===' table section."""
    return out.split(f"=== dev / {title}:")[1].split("\n===")[0].split("\nnote tags in")[0]


def _router_line(section: str, router: str) -> str:
    return next(l for l in section.splitlines() if l.strip().startswith(router + " "))


# ---------------------------------------------------------------- repo file

def test_repo_file_is_labeled_split_and_meta_matches():
    rows = [json.loads(l) for l in (REPO_ROOT / "evals" / "routing.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    assert len(rows) >= 64
    assert all(r.get("label") in ("fast", "premium") for r in rows)
    assert all(r.get("split") in ("dev", "test") for r in rows)
    proc = _run("--routers", "always_fast,rules_v1")
    assert proc.returncode == 0, proc.stderr
    assert "labels were judged on this config" in proc.stdout
    assert "split: dev" in proc.stdout


def test_test_split_requires_final():
    proc = _run("--split", "test")
    assert proc.returncode == 2
    assert "Pass --final" in proc.stderr


# ---------------------------------------------------------------- report contents

ROWS = [
    {"id": "tu", "prompt": "hello", "label": "premium", "needs_tools": True, "split": "dev",
     "note": "[lookup] needs the order record"},                                     # rules_v1: under, tools
    {"id": "tk", "prompt": "hi there", "label": "fast", "needs_tools": True, "split": "dev",
     "note": "[ok] fine"},
    {"id": "oo", "prompt": "Analyze this step by step", "label": "fast", "split": "dev",
     "note": "[ok] trivial despite wording"},                                        # rules_v1: over, other
    {"id": "ok", "prompt": "hi", "label": "fast", "needs_tools": False, "split": "dev", "note": "no tag here"},
    {"id": "tt", "prompt": "a test row", "label": "premium", "split": "test"},       # never scored on dev
    {"id": "ul", "prompt": "unlabeled tools row", "label": "", "needs_tools": True},
]


def test_report_baselines_rates_groups_notes_and_tags(tmp_path):
    f = tmp_path / "e.jsonl"
    _write(f, ROWS)
    proc = _run("--file", str(f), "--routers", NO_JUDGE)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "labeled: 5   unlabeled: 1   needs_tools: 3" in out
    assert "split: dev   rows scored: 4" in out
    assert "tt " not in out.split("=== dev")[1]                   # test row never shown on dev
    assert "fast tier:" in out and "extra_body=" in out

    all_rows = _section(out, "all rows")
    assert "4 labeled (1 premium, 3 fast)" in out
    # Baselines: always_fast under-routes everything, always_premium costs everything.
    assert "100.0% 1/1" in _router_line(all_rows, "always_fast")
    assert "  0.0% 0/4" in _router_line(all_rows, "always_fast")
    assert "  0.0% 0/1" in _router_line(all_rows, "always_premium")
    assert "100.0% 4/4" in _router_line(all_rows, "always_premium")
    v1 = _router_line(all_rows, "rules_v1")
    assert " 50.0%" in v1 and "100.0% 1/1" in v1                 # accuracy 2/4, under 1/1
    assert "[" in v1 and "]" in v1                              # Wilson interval shown

    tools = _section(out, "needs_tools rows")
    assert "2 labeled (1 premium, 1 fast)" in tools
    other = _section(out, "other rows (no needs_tools)")
    assert "2 labeled (0 premium, 2 fast)" in other

    errors = out.split("--- rules_v1: errors ---")[1].split("--- rules_v2")[0]
    under = errors.split("UNDER-routed")[1].split("OVER-routed")[0]
    assert "[needs_tools rows]" in under and "tu" in under
    assert "note: [lookup] needs the order record" in under
    assert "note tags: lookup 1" in under
    over = errors.split("OVER-routed")[1]
    assert "[other rows (no needs_tools)]" in over and "oo" in over
    assert "note: [ok] trivial despite wording" in over
    assert "note tags in dev (4 rows): ok 2" in out and "(no tag) 1" in out
    assert "--- always_fast: errors ---" not in out             # baselines' lists only with --errors


def test_llm_judge_skipped_when_judge_provider_unreachable(tmp_path):
    f = tmp_path / "e.jsonl"
    _write(f, ROWS)
    toml = write_providers_toml(tmp_path / "p.toml", [
        provider_a(f"http://127.0.0.1:{free_port()}", api_key_env="", timeout_s=10),
        provider_b("http://127.0.0.1:1"),
    ])
    proc = _run("--file", str(f), "--routers", "rules_v1,llm_judge",
                env={"GATEWAY_PROVIDERS_FILE": str(toml)})
    assert proc.returncode == 0, proc.stderr
    assert "llm_judge      skipped: judge provider 'a' not reachable" in proc.stdout


def test_eval_rejects_bad_label(tmp_path):
    f = tmp_path / "bad.jsonl"
    f.write_text('{"prompt": "x", "label": "medium"}\n', encoding="utf-8")
    proc = _run("--file", str(f))
    assert proc.returncode == 2
    assert "label must be" in proc.stderr


def test_eval_rejects_non_boolean_needs_tools(tmp_path):
    f = tmp_path / "bad.jsonl"
    f.write_text('{"prompt": "x", "label": "", "needs_tools": "yes"}\n', encoding="utf-8")
    proc = _run("--file", str(f))
    assert proc.returncode == 2
    assert "needs_tools must be true or false" in proc.stderr


def test_eval_rejects_bad_split(tmp_path):
    f = tmp_path / "bad.jsonl"
    f.write_text('{"prompt": "x", "label": "fast", "split": "train"}\n', encoding="utf-8")
    proc = _run("--file", str(f))
    assert proc.returncode == 2
    assert "split must be" in proc.stderr


# ---------------------------------------------------------------- split

def test_split_is_stratified_deterministic_and_assigned_once(tmp_path):
    rows = []
    for cat in ("a", "b"):
        for label in ("fast", "premium"):
            for i in range(5):
                rows.append({"id": f"{cat}-{label}-{i}", "category": cat, "prompt": "x", "label": label})
    rows.append({"id": "unl", "category": "a", "prompt": "x", "label": ""})
    f1, f2 = tmp_path / "1.jsonl", tmp_path / "2.jsonl"
    _write(f1, rows)
    _write(f2, rows)
    assert _run("--file", str(f1), module="evals.split").returncode == 0
    assert _run("--file", str(f2), module="evals.split").returncode == 0
    assert f1.read_text(encoding="utf-8") == f2.read_text(encoding="utf-8")   # fixed seed

    out = [json.loads(l) for l in f1.read_text(encoding="utf-8").splitlines()]
    for cat in ("a", "b"):
        for label in ("fast", "premium"):
            splits = [r["split"] for r in out if r["category"] == cat and r["label"] == label]
            assert splits.count("dev") == 3 and splits.count("test") == 2   # 60/40 per stratum
    assert "split" not in out[-1]                                          # unlabeled: not split

    # Re-running never reassigns; newly labeled rows get a split.
    before = f1.read_text(encoding="utf-8")
    proc = _run("--file", str(f1), module="evals.split")
    assert "assigned 0 rows" in proc.stdout and f1.read_text(encoding="utf-8") == before
    out[-1]["label"] = "fast"
    _write(f1, out)
    proc = _run("--file", str(f1), module="evals.split")
    assert "assigned 1 rows" in proc.stdout
    again = [json.loads(l) for l in f1.read_text(encoding="utf-8").splitlines()]
    assert [r.get("split") for r in again[:-1]] == [r["split"] for r in out[:-1]]
    assert "-fast-" not in proc.stdout                                     # counts only, no ids
