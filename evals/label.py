"""Label routing-eval rows by looking at what the fast tier actually answers.

    uv run python -m evals.label [--file evals/routing.jsonl] [--url http://127.0.0.1:8000/v1]

Needs a running gateway (GATEWAY_URL env var, same meaning as in examples/quickstart.py).
Walks unlabeled rows in file order (rows appended to the file are picked up too),
shows each conversation, sends it through the gateway with model="fast" and shows
the answer and latency. Keys (then Enter):

    f  label fast        p  label premium
    c  also fetch the premium answer and compare
    s  skip this row     q  quit

After f or p you may type a one-line note (saved as "note"; Enter to skip).
Every label is written to the file immediately, so quitting loses nothing.

This tool is an HTTP client only: it never imports gateway code, never sends
model="auto", and never shows the auto classifier's decision.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import textwrap
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

DEFAULT_FILE = Path(__file__).with_name("routing.jsonl")
DEFAULT_URL = "http://127.0.0.1:8000/v1"
REQUEST_TIMEOUT_S = 90.0  # above the gateway's own total deadline (45 s default)
SIDE_BY_SIDE_MIN_COLS = 110
KEYS_HELP = "[f]ast  [p]remium  [c]ompare with premium  [s]kip  [q]uit"


class LabelFileError(Exception):
    pass


@dataclass
class Row:
    key: str            # identity used to find the row again on disk
    display_id: str
    category: str
    messages: list[dict]
    obj: dict


@dataclass
class Answer:
    ok: bool
    text: str
    wall_ms: int
    provider: str = "-"
    gateway_ms: str = "-"
    attempts: str = "-"
    finish_reason: str = "-"
    truncated: bool = False


# ---------------------------------------------------------------- file handling

def _row_key(obj: dict, raw: str) -> str:
    return f"id:{obj['id']}" if obj.get("id") else f"raw:{raw.strip()}"


def _messages_of(obj: dict) -> list[dict] | None:
    messages = obj.get("messages")
    if messages is None and isinstance(obj.get("prompt"), str):
        messages = [{"role": "user", "content": obj["prompt"]}]
    return messages if isinstance(messages, list) and messages else None


def read_lines(path: Path) -> tuple[list[str], str]:
    """Return the file's lines (without endings) and the newline style to write back."""
    with path.open(encoding="utf-8", newline="") as fh:
        text = fh.read()
    newline = "\r\n" if "\r\n" in text else "\n"
    return text.splitlines(), newline


def load_rows(path: Path) -> list[Row]:
    lines, _ = read_lines(path)
    rows = []
    for lineno, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LabelFileError(f"line {lineno}: invalid JSON ({e.msg})") from None
        if not isinstance(obj, dict):
            raise LabelFileError(f"line {lineno}: expected a JSON object")
        messages = _messages_of(obj)
        if messages is None:
            raise LabelFileError(f"line {lineno}: needs a non-empty 'messages' list or a 'prompt' string")
        rows.append(Row(
            key=_row_key(obj, raw),
            display_id=str(obj.get("id") or f"line {lineno}"),
            category=str(obj.get("category") or "uncategorized"),
            messages=messages,
            obj=obj,
        ))
    return rows


def is_labeled(row: Row) -> bool:
    label = row.obj.get("label")
    return isinstance(label, str) and bool(label.strip())


def save_label(path: Path, row: Row, label: str, note: str) -> None:
    """Re-read the file, update only this row's line, write atomically.

    Re-reading first means rows appended (or edited) in an editor while this tool
    is running are kept. Every other line is written back byte-for-byte.
    """
    lines, newline = read_lines(path)
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and _row_key(obj, raw) == row.key:
            obj["label"] = label
            if note:
                obj["note"] = note
            lines[i] = json.dumps(obj, ensure_ascii=False)
            break
    else:
        raise LabelFileError(f"row {row.display_id} is no longer in {path} (edited on disk?); label not saved")

    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        fh.write(newline.join(lines) + newline)
    os.replace(tmp, path)


# ---------------------------------------------------------------- gateway calls

def start_command(base_url: str) -> str:
    parts = urlsplit(base_url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return f"uv run uvicorn gateway.app:app --host {host} --port {port}"


def print_unreachable(base_url: str, err: Exception) -> None:
    print(f"\nThe gateway is not reachable at {base_url} ({type(err).__name__}).")
    print("Start it in another terminal (from the repo root), then re-run this tool:\n")
    print(f"    {start_command(base_url)}\n")
    print("Or point this tool elsewhere with --url or the GATEWAY_URL env var.")


def check_gateway(client: httpx.Client, base_url: str) -> bool:
    try:
        client.get(f"{base_url}/models", timeout=10)
        return True
    except httpx.TransportError as e:
        print_unreachable(base_url, e)
        return False


def ask_gateway(client: httpx.Client, base_url: str, tier: str, row: Row) -> Answer:
    assert tier in ("fast", "premium")  # never "auto": the classifier must stay out of labeling
    rid_part = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in row.display_id)[:40]
    headers = {"x-request-id": f"label-{rid_part}-{tier}-{uuid.uuid4().hex[:8]}"}
    started = time.perf_counter()
    resp = client.post(
        f"{base_url}/chat/completions",
        json={"model": tier, "messages": row.messages},
        headers=headers,
        timeout=REQUEST_TIMEOUT_S,
    )
    wall_ms = round((time.perf_counter() - started) * 1000)
    meta = dict(
        wall_ms=wall_ms,
        provider=resp.headers.get("x-gateway-provider", "-"),
        gateway_ms=resp.headers.get("x-gateway-latency-ms", "-"),
        attempts=resp.headers.get("x-gateway-attempts", "-"),
        truncated=resp.headers.get("x-gateway-truncated") is not None,
    )
    try:
        data = resp.json()
    except ValueError:
        data = {}
    if resp.status_code != 200:
        err = data.get("error", {}) if isinstance(data, dict) else {}
        msg = f"[gateway error {resp.status_code} {err.get('code', '')}] {err.get('message', resp.text[:200])}"
        return Answer(ok=False, text=msg, **meta)
    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or "(empty answer)"
    return Answer(ok=True, text=text, finish_reason=str(choice.get("finish_reason")), **meta)


# ---------------------------------------------------------------- display

def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else str(content)


def _width() -> int:
    return shutil.get_terminal_size((100, 24)).columns


def show_row(row: Row, position: int, remaining: int) -> None:
    w = min(_width(), 120)
    print("\n" + "=" * w)
    tools = "   needs_tools: yes" if row.obj.get("needs_tools") is True else ""
    print(f"row {row.display_id}   category: {row.category}{tools}   ({position} of {remaining} unlabeled)")
    print("=" * w)
    for m in row.messages:
        print(f"[{m.get('role', '?')}]")
        for line in _content_text(m.get("content")).splitlines() or [""]:
            print(f"    {line}")


def _meta_line(a: Answer) -> str:
    bits = [f"{a.wall_ms} ms", f"served by {a.provider}", f"attempts {a.attempts}"]
    if a.finish_reason not in ("-", "stop"):
        bits.append(f"finish_reason {a.finish_reason}")
    if a.truncated:
        bits.append("TRUNCATED (context window)")
    return " | ".join(bits)


def show_answer(tier: str, a: Answer) -> None:
    print(f"\n--- {tier.upper()} tier answer ({_meta_line(a)}) ---")
    print(a.text)


def _wrap_block(text: str, width: int) -> list[str]:
    out = []
    for line in text.splitlines() or [""]:
        out.extend(textwrap.wrap(line, width) or [""])
    return out


def show_comparison(fast: Answer, premium: Answer) -> None:
    cols = _width()
    if cols < SIDE_BY_SIDE_MIN_COLS:  # too narrow for columns: stack them
        show_answer("fast", fast)
        show_answer("premium", premium)
        return
    col = (min(cols, 200) - 3) // 2
    left = [f"FAST  ({fast.wall_ms} ms, {fast.provider})", "-" * col, *_wrap_block(fast.text, col)]
    right = [f"PREMIUM  ({premium.wall_ms} ms, {premium.provider})", "-" * col, *_wrap_block(premium.text, col)]
    print()
    for i in range(max(len(left), len(right))):
        l = left[i] if i < len(left) else ""
        r = right[i] if i < len(right) else ""
        print(f"{l:<{col}} | {r}")
    for tier, a in (("fast", fast), ("premium", premium)):
        if a.finish_reason not in ("-", "stop") or a.truncated:
            print(f"note: {tier} {_meta_line(a)}")


# ---------------------------------------------------------------- main loop

def _input(prompt: str) -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None


def run(path: Path, base_url: str) -> int:
    try:
        rows = load_rows(path)
    except (OSError, LabelFileError) as e:
        print(f"error: {path}: {e}", file=sys.stderr)
        return 2
    print(f"Labeling {path}: {len(rows)} rows, {sum(not is_labeled(r) for r in rows)} unlabeled")
    print(f"Gateway: {base_url}  (answers come from model=\"fast\"; \"c\" also asks model=\"premium\")")

    skipped: set[str] = set()
    labeled_now = 0
    with httpx.Client() as client:
        if not check_gateway(client, base_url):
            return 1
        while True:
            try:
                rows = load_rows(path)  # re-read so appended rows are picked up
            except (OSError, LabelFileError) as e:
                print(f"error: {path}: {e}", file=sys.stderr)
                return 2
            todo = [r for r in rows if not is_labeled(r) and r.key not in skipped]
            if not todo:
                print(f"\nNo more unlabeled rows to show. Labeled {labeled_now} this session"
                      + (f", skipped {len(skipped)}." if skipped else "."))
                return 0
            row = todo[0]
            show_row(row, labeled_now + len(skipped) + 1, labeled_now + len(skipped) + len(todo))
            try:
                fast = ask_gateway(client, base_url, "fast", row)
            except httpx.TransportError as e:
                print_unreachable(base_url, e)
                return 1
            show_answer("fast", fast)
            premium: Answer | None = None

            while True:
                choice = _input(f"\n{KEYS_HELP} > ")
                if choice is None:
                    choice = "q"
                choice = choice.strip().lower()
                if choice in ("f", "p"):
                    label = "fast" if choice == "f" else "premium"
                    note = (_input("note (optional, Enter to skip) > ") or "").strip()
                    try:
                        save_label(path, row, label, note)
                    except (OSError, LabelFileError) as e:
                        print(f"error: {e}", file=sys.stderr)
                        return 2
                    labeled_now += 1
                    print(f"saved: {row.display_id} = {label}" + (f"  (note: {note})" if note else ""))
                    break
                if choice == "c":
                    if premium is None:
                        try:
                            premium = ask_gateway(client, base_url, "premium", row)
                        except httpx.TransportError as e:
                            print_unreachable(base_url, e)
                            return 1
                    show_comparison(fast, premium)
                    continue
                if choice == "s":
                    skipped.add(row.key)
                    print(f"skipped {row.display_id}")
                    break
                if choice == "q":
                    print(f"\nQuit. Labeled {labeled_now} this session; every label is already saved.")
                    return 0
                print(f"unknown key {choice!r}. Use one of: f p c s q")


def main(argv: list[str] | None = None) -> int:
    # Prompts include non-Latin scripts; never crash on a console that can't encode them.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--url", default=os.environ.get("GATEWAY_URL", DEFAULT_URL),
                        help=f"gateway base URL including /v1 (default: $GATEWAY_URL or {DEFAULT_URL})")
    args = parser.parse_args(argv)
    return run(args.file, args.url.rstrip("/"))


if __name__ == "__main__":
    sys.exit(main())
