"""Evaluate the auto-routing classifier against hand-labeled prompts.

    uv run python -m evals.routing [--file evals/routing.jsonl]

Each JSONL row: {"id": ..., "category": ..., "messages": [...], "label": "fast" | "premium" | ""}
- "prompt": "..." may be used instead of "messages" for a single user turn.
- "id" and "category" are optional; extra fields are ignored.
- Rows with an empty or missing label are counted but NOT classified or shown,
  so routing output can't bias the labeling.

Reports accuracy, a confusion matrix, and the two error types separately:
  under-routed: label premium, routed fast    -> quality risk
  over-routed:  label fast,    routed premium -> wasted cost
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from gateway.routing import classify, content_text

DEFAULT_FILE = Path(__file__).with_name("routing.jsonl")
TIERS = ("fast", "premium")
PREVIEW_CHARS = 70


@dataclass
class Row:
    id: str
    category: str
    messages: list[dict]
    label: str  # "" = unlabeled


class EvalFileError(Exception):
    pass


def load_rows(path: Path) -> list[Row]:
    rows: list[Row] = []
    seen_ids: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            raise EvalFileError(f"line {lineno}: invalid JSON ({e.msg})") from None
        if not isinstance(obj, dict):
            raise EvalFileError(f"line {lineno}: expected a JSON object")

        messages = obj.get("messages")
        if messages is None and isinstance(obj.get("prompt"), str):
            messages = [{"role": "user", "content": obj["prompt"]}]
        if not isinstance(messages, list) or not messages:
            raise EvalFileError(f"line {lineno}: needs a non-empty 'messages' list or a 'prompt' string")

        label = obj.get("label") or ""
        if not isinstance(label, str):
            raise EvalFileError(f"line {lineno}: label must be a string")
        label = label.strip().lower()
        if label and label not in TIERS:
            raise EvalFileError(f"line {lineno}: label must be 'fast', 'premium' or empty, got {label!r}")

        row_id = str(obj.get("id") or f"line{lineno}")
        if row_id in seen_ids:
            raise EvalFileError(f"line {lineno}: duplicate id {row_id!r}")
        seen_ids.add(row_id)

        rows.append(Row(row_id, str(obj.get("category") or "uncategorized"), messages, label))
    return rows


def _preview(messages: list[dict]) -> str:
    last_user = next(
        (content_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), ""
    )
    text = " ".join(last_user.split())
    return text if len(text) <= PREVIEW_CHARS else text[: PREVIEW_CHARS - 1] + "…"


def report(rows: list[Row], out=sys.stdout) -> int:
    labeled = [r for r in rows if r.label]
    unlabeled = len(rows) - len(labeled)
    p = lambda *a: print(*a, file=out)  # noqa: E731

    p(f"rows: {len(rows)}   labeled: {len(labeled)}   unlabeled: {unlabeled}")
    if not labeled:
        p('\nNo labeled rows yet. Set "label" to "fast" or "premium" and re-run.')
        return 0

    results = []
    for r in labeled:
        d = classify(r.messages)
        results.append((r, d.tier, d.reason))

    correct = sum(1 for r, pred, _ in results if pred == r.label)
    p(f"\naccuracy: {correct}/{len(results)} = {correct / len(results):.1%}")

    matrix = Counter((r.label, pred) for r, pred, _ in results)
    p("\nconfusion matrix (rows = label, columns = routed to)")
    p(f"{'':>16}{'fast':>10}{'premium':>10}")
    for label in TIERS:
        p(f"{'label ' + label:>16}{matrix[(label, 'fast')]:>10}{matrix[(label, 'premium')]:>10}")

    under = [(r, reason) for r, pred, reason in results if r.label == "premium" and pred == "fast"]
    over = [(r, reason) for r, pred, reason in results if r.label == "fast" and pred == "premium"]
    n_premium = sum(1 for r in labeled if r.label == "premium")
    n_fast = len(labeled) - n_premium

    p(f"\nUNDER-routed (needed premium, sent to fast = quality risk): {len(under)}/{n_premium}")
    for r, reason in under:
        p(f"  {r.id:<8} {r.category:<22} {reason:<20} {_preview(r.messages)}")
    p(f"\nOVER-routed (fast was enough, sent to premium = wasted cost): {len(over)}/{n_fast}")
    for r, reason in over:
        p(f"  {r.id:<8} {r.category:<22} {reason:<20} {_preview(r.messages)}")

    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r, pred, _ in results:
        by_cat[r.category].append(pred == r.label)
    p("\naccuracy by category")
    for cat in sorted(by_cat):
        ok = by_cat[cat]
        p(f"  {cat:<24} {sum(ok)}/{len(ok)}")

    by_reason = Counter(reason for _, _, reason in results)
    wrong_by_reason = Counter(reason for r, pred, reason in results if pred != r.label)
    p("\nreason codes (wrong / used)")
    for reason, n in by_reason.most_common():
        p(f"  {reason:<24} {wrong_by_reason[reason]}/{n}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args(argv)
    try:
        rows = load_rows(args.file)
    except (OSError, EvalFileError) as e:
        print(f"error: {args.file}: {e}", file=sys.stderr)
        return 2
    print(f"Routing eval: {args.file}")
    return report(rows)


if __name__ == "__main__":
    sys.exit(main())
