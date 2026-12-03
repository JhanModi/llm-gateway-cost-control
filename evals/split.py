"""Assign routing-eval rows to a fixed dev/test split, once.

    uv run python -m evals.split [--file evals/routing.jsonl]

- Stratified by (category, label), fixed seed, ~60/40 dev/test.
- Rows that already have "split" are never reassigned. Re-running only splits
  rows without one (e.g. rows appended later), with the same rule.
- Unlabeled rows are not split (their stratum is unknown yet).
- Prints counts only, never row ids next to labels.

Tuning may only look at dev rows. Test rows are scored once per candidate at the
end (`python -m evals.routing --split test --final`).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_FILE = Path(__file__).with_name("routing.jsonl")
SEED = 20261203
DEV_FRACTION = 0.6
SPLITS = ("dev", "test")


def _n_dev(n: int) -> int:
    """round-half-up of 0.6*n, so a 1-row stratum goes to dev and a 2-row one splits 1/1."""
    return int(n * DEV_FRACTION + 0.5)


def assign(rows: list[dict], seed: int = SEED) -> int:
    """Set "split" on rows that are labeled and have none. Returns how many were assigned."""
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        label = (r.get("label") or "").strip().lower()
        if r.get("split") in SPLITS or not label:
            continue
        strata[(str(r.get("category") or "uncategorized"), label)].append(r)
    assigned = 0
    for key in sorted(strata):
        group = sorted(strata[key], key=lambda r: str(r.get("id") or json.dumps(r, sort_keys=True)))
        rng = random.Random(f"{seed}:{key[0]}:{key[1]}")
        rng.shuffle(group)
        k = _n_dev(len(group))
        for i, r in enumerate(group):
            r["split"] = "dev" if i < k else "test"
            assigned += 1
    return assigned


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args(argv)

    with args.file.open(encoding="utf-8", newline="") as fh:
        text = fh.read()
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    rows, idx = [], []
    for i, raw in enumerate(lines):
        if raw.strip():
            rows.append(json.loads(raw))
            idx.append(i)

    n = assign(rows)
    if n:
        for i, r in zip(idx, rows):
            lines[i] = json.dumps(r, ensure_ascii=False)
        tmp = args.file.with_name(args.file.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            fh.write(newline.join(lines) + newline)
        tmp.replace(args.file)

    print(f"assigned {n} rows (seed {SEED}); totals:")
    by = Counter(r.get("split", "unsplit") for r in rows)
    print("  " + "  ".join(f"{s}: {by[s]}" for s in (*SPLITS, "unsplit") if by[s]))
    for field in ("label", "category"):
        c = Counter((r.get("split", "unsplit"), str(r.get(field) or "")) for r in rows)
        print(f"by {field}:")
        for v in sorted({k[1] for k in c}):
            print(f"  {v:<24} dev {c[('dev', v)]:>3}   test {c[('test', v)]:>3}")
    t = Counter((r.get("split", "unsplit"), bool(r.get("needs_tools"))) for r in rows)
    print(f"needs_tools: dev {t[('dev', True)]}   test {t[('test', True)]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
