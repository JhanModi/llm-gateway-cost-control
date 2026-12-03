"""evals/label.py runs as a CLI against a real gateway (subprocess; no gateway imports)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from conftest import REPO_ROOT, free_port

MULTILINE = "Attached below is a mail:\n\nHey, deliver by the 18th.\n\nKind regards"

ROWS = [
    {"id": "done", "category": "support_faq",
     "messages": [{"role": "user", "content": "already labeled"}], "label": "fast"},
    {"id": "r1", "category": "support_faq",
     "messages": [{"role": "user", "content": "how do I reset my password"}], "label": ""},
    {"id": "r2", "category": "analysis",
     "messages": [{"role": "user", "content": "compare these two plans"}], "label": ""},
    {"prompt": MULTILINE, "label": ""},  # appended-style row: no id, no category
    {"id": "r4", "category": "code",
     "messages": [{"role": "user", "content": "मेरा पासवर्ड रीसेट नहीं हो रहा"}], "label": "",
     "needs_tools": True},
]


def _write(path, rows) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _read(path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _run(path, url: str, keys: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "evals.label", "--file", str(path), "--url", url],
        cwd=REPO_ROOT, input=keys, capture_output=True, text=True, encoding="utf-8",
        timeout=60, env={**os.environ, "PYTHONIOENCODING": "utf-8", "COLUMNS": "80"},
    )


@pytest.fixture
def eval_file(tmp_path):
    f = tmp_path / "routing.jsonl"
    _write(f, ROWS)
    return f


def test_labels_saved_with_notes_skips_and_quit(gateway, fake_a, fake_b, eval_file):
    original_lines = eval_file.read_text(encoding="utf-8").splitlines()
    # r1: fast + note | r2: unknown key, then premium, no note | prompt row: skip | then quit
    keys = "f\nsimple faq\nx\np\n\ns\nq\n"
    proc = _run(eval_file, f"{gateway.url}/v1", keys)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout

    rows = _read(eval_file)
    assert rows[1] == {**ROWS[1], "label": "fast", "note": "simple faq"}
    assert rows[2] == {**ROWS[2], "label": "premium"}          # empty note -> no "note" key
    assert rows[3] == ROWS[3] and rows[4] == ROWS[4]           # skipped / not reached
    lines = eval_file.read_text(encoding="utf-8").splitlines()
    assert lines[0] == original_lines[0]                       # untouched rows byte-identical
    assert lines[3:] == original_lines[3:]

    # The fast tier's real answer and latency were shown; the already-labeled row was not.
    assert "Echo: how do I reset my password" in out
    assert "FAST tier answer" in out and " ms" in out and "served by a" in out
    assert "already labeled" not in out
    assert "needs_tools: yes" not in out.split("row r2")[0]       # untagged rows show no tag
    assert "unknown key 'x'" in out
    assert "skipped line 4" in out

    # Never "auto", never the classifier's decision.
    for reason in ("short_simple", "simple_task", "complex_ask", "no_complex_signals", "auto>"):
        assert reason not in out
    chat_logs = [l for l in gateway.log_lines()
                 if l.get("event") == "request" and str(l.get("request_id", "")).startswith("label-")]
    assert chat_logs and all(l["requested_model"] == "fast" for l in chat_logs)
    assert fake_b.request_count() == 0                         # premium never asked without "c"


def test_compare_fetches_premium_once_and_preserves_multiline_prompt(gateway, fake_a, fake_b, eval_file):
    _write(eval_file, [ROWS[0], ROWS[3]])                      # only the multi-line, id-less row is unlabeled
    proc = _run(eval_file, f"{gateway.url}/v1", "c\nc\nf\nneeds date lookup\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    assert "--- FAST tier answer" in out and "--- PREMIUM tier answer" in out  # COLUMNS=80 -> stacked
    assert fake_b.request_count() == 1                         # second "c" re-shows, no new request
    assert "No more unlabeled rows" in out

    saved = _read(eval_file)[1]
    assert saved["prompt"] == MULTILINE                        # line breaks survive the rewrite
    assert saved["label"] == "fast" and saved["note"] == "needs date lookup"
    assert "id" not in saved and "category" not in saved       # nothing added beyond label/note


def test_non_latin_prompt_and_eof_quits_cleanly(gateway, fake_a, fake_b, tmp_path):
    f = tmp_path / "r.jsonl"
    _write(f, [ROWS[4]])
    before = f.read_bytes()
    proc = _run(f, f"{gateway.url}/v1", "")                    # EOF at the first prompt
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "मेरा पासवर्ड" in proc.stdout
    assert "needs_tools: yes" in proc.stdout
    assert f.read_bytes() == before


def test_unreachable_gateway_prints_start_command(eval_file):
    port = free_port()
    before = eval_file.read_bytes()
    proc = _run(eval_file, f"http://127.0.0.1:{port}/v1", "f\n")
    assert proc.returncode == 1
    assert f"uv run uvicorn gateway.app:app --host 127.0.0.1 --port {port}" in proc.stdout
    assert eval_file.read_bytes() == before


def test_invalid_file_exits_2(gateway, tmp_path):
    f = tmp_path / "bad.jsonl"
    f.write_text('{"label": ""}\n', encoding="utf-8")
    proc = _run(f, f"{gateway.url}/v1", "q\n")
    assert proc.returncode == 2
    assert "needs a non-empty 'messages' list or a 'prompt' string" in proc.stderr
