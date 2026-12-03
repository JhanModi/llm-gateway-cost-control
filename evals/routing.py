"""Evaluate auto routers against hand-labeled prompts.

    uv run python -m evals.routing                       # dev split (default)
    uv run python -m evals.routing --split test --final  # ONCE per candidate, at the end

Rows (evals/routing.jsonl): {"id", "category", "messages" | "prompt", "label", "note",
"needs_tools", "split"}. Unlabeled rows are counted but never classified or shown.

Routers: always_fast and always_premium (baselines), rules_v1, rules_v2, llm_judge.
The routers run through gateway.auto_routers.decide, the same code the gateway uses.
llm_judge needs the judge provider (the local fast model) running; otherwise it is skipped.

Headline numbers per router:
  under-routing rate = premium-labeled rows sent to fast / premium-labeled rows  (quality risk)
  premium share      = rows sent to premium / all rows                           (cost proxy)
both with Wilson 95% intervals; plus accuracy and added routing latency p50/p95.

Success criterion (fixed before tuning, docs/decisions.md D3b.3): under-routing on test
<= 15%; among routers meeting it, lowest premium share wins; if none, always_premium.

Test-split discipline: `--split test` requires `--final`. Each final run is appended to
evals/test_runs.jsonl with the git commit and a fingerprint of every router. Scoring an
unchanged router on test a second time is refused unless --force (logged as a re-run).
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime as dt
import hashlib
import inspect
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from gateway import judge as judge_mod
from gateway import routing as routing_mod
from gateway.auto_routers import decide
from gateway.breaker import CircuitBreaker
from gateway.config import ConfigError, Settings, load_settings
from gateway.routing import content_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = Path(__file__).with_name("routing.jsonl")
META_FILE = Path(__file__).with_name("labels.meta.json")
TEST_RUNS_FILE = Path(__file__).with_name("test_runs.jsonl")
TIERS = ("fast", "premium")
SPLITS = ("dev", "test")
ROUTERS = ("always_fast", "always_premium", "rules_v1", "rules_v2", "llm_judge")
BASELINES = ("always_fast", "always_premium")
UNDER_ROUTING_MAX = 0.15
PREVIEW_CHARS = 60
NOTE_TAG_RE = re.compile(r"^\s*\[([^\]]+)\]")
FROZEN_PATHS = ("gateway/routing.py", "gateway/judge.py", "gateway/auto_routers.py", "providers.toml")


@dataclass
class Row:
    id: str
    category: str
    messages: list[dict]
    label: str  # "" = unlabeled
    needs_tools: bool = False
    split: str = ""
    note: str = ""

    @property
    def tag(self) -> str | None:
        m = NOTE_TAG_RE.match(self.note)
        return m.group(1).strip().lower() if m else None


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

        needs_tools = obj.get("needs_tools", False)
        if not isinstance(needs_tools, bool):
            raise EvalFileError(f"line {lineno}: needs_tools must be true or false, got {needs_tools!r}")

        split = obj.get("split") or ""
        if split and split not in SPLITS:
            raise EvalFileError(f"line {lineno}: split must be 'dev', 'test' or absent, got {split!r}")

        row_id = str(obj.get("id") or f"line{lineno}")
        if row_id in seen_ids:
            raise EvalFileError(f"line {lineno}: duplicate id {row_id!r}")
        seen_ids.add(row_id)

        rows.append(Row(row_id, str(obj.get("category") or "uncategorized"), messages, label,
                        needs_tools, split, str(obj.get("note") or "")))
    return rows


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, math.ceil(q * len(s)) - 1)  # nearest-rank
    return s[idx]


@dataclass
class Prediction:
    row: Row
    tier: str
    reason: str
    ms: float
    judge_outcome: str | None = None


@dataclass
class Metrics:
    n: int
    correct: int
    n_premium: int
    under: int
    over: int
    routed_premium: int
    p50_ms: float
    p95_ms: float

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0

    @property
    def under_rate(self) -> float:
        return self.under / self.n_premium if self.n_premium else 0.0

    @property
    def premium_share(self) -> float:
        return self.routed_premium / self.n if self.n else 0.0

    def as_dict(self) -> dict:
        lo_u, hi_u = wilson(self.under, self.n_premium)
        lo_s, hi_s = wilson(self.routed_premium, self.n)
        return {
            "n": self.n, "accuracy": round(self.accuracy, 4),
            "under": self.under, "n_premium": self.n_premium, "under_rate": round(self.under_rate, 4),
            "under_ci95": [round(lo_u, 3), round(hi_u, 3)],
            "routed_premium": self.routed_premium, "premium_share": round(self.premium_share, 4),
            "premium_share_ci95": [round(lo_s, 3), round(hi_s, 3)],
            "over": self.over, "p50_ms": round(self.p50_ms, 2), "p95_ms": round(self.p95_ms, 2),
        }


def metrics(preds: list[Prediction]) -> Metrics:
    ms = [p.ms for p in preds]
    return Metrics(
        n=len(preds),
        correct=sum(p.tier == p.row.label for p in preds),
        n_premium=sum(p.row.label == "premium" for p in preds),
        under=sum(p.row.label == "premium" and p.tier == "fast" for p in preds),
        over=sum(p.row.label == "fast" and p.tier == "premium" for p in preds),
        routed_premium=sum(p.tier == "premium" for p in preds),
        p50_ms=percentile(ms, 0.50),
        p95_ms=percentile(ms, 0.95),
    )


# ---------------------------------------------------------------- running routers

@dataclass
class RouterRun:
    name: str
    preds: list[Prediction] = field(default_factory=list)
    skipped: str | None = None
    warmup_ms: float | None = None


async def _probe_judge(settings: Settings, client: httpx.AsyncClient) -> tuple[str | None, float | None]:
    """Warm-up call (excluded from stats). Returns (skip_reason, warmup_ms)."""
    provider = settings.judge_provider_config()
    if provider is None:
        return "no enabled judge provider", None
    t0 = time.perf_counter()
    res = await judge_mod.judge(client, provider, [{"role": "user", "content": "hello"}], timeout_s=120)
    warm = (time.perf_counter() - t0) * 1000
    if res.outcome in (judge_mod.ERROR, judge_mod.TIMEOUT):
        return f"judge provider {provider.name!r} not reachable ({res.outcome} {res.error or ''})".strip(), warm
    return None, warm


async def run_routers(rows: list[Row], routers: tuple[str, ...], settings: Settings) -> list[RouterRun]:
    runs = []
    async with httpx.AsyncClient() as client:
        for name in routers:
            run = RouterRun(name)
            if name == "llm_judge":
                run.skipped, run.warmup_ms = await _probe_judge(settings, client)
                if run.skipped:
                    runs.append(run)
                    continue
            breakers = {p.name: CircuitBreaker(10**9, 1) for p in settings.providers}
            for r in rows:
                t0 = time.perf_counter()
                d = await decide(name, r.messages, settings=settings, client=client,
                                 breakers=breakers, deadline=time.monotonic() + 3600)
                ms = (time.perf_counter() - t0) * 1000
                run.preds.append(Prediction(r, d.tier, d.reason, ms, d.judge.outcome if d.judge else None))
            runs.append(run)
    return runs


# ---------------------------------------------------------------- config header / fingerprints

def fast_config(settings: Settings) -> dict:
    tier = list(settings.tiers["fast"].providers)
    first = settings.provider(tier[0])
    return {"fast_tier": tier, "fast_provider": {"name": first.name, "model": first.model,
                                                  "extra_body": first.extra_body}}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def fingerprints(settings: Settings) -> dict[str, str]:
    src = inspect.getsource(routing_mod)
    v1, v2 = src.split("# rules_v2:", 1)
    judge_cfg = settings.judge_provider_config()
    judge_desc = json.dumps({
        "rubric": judge_mod.JUDGE_SYSTEM, "version": judge_mod.JUDGE_RUBRIC_VERSION,
        "head": judge_mod.HEAD_CHARS, "tail": judge_mod.TAIL_CHARS, "max_tokens": judge_mod.JUDGE_MAX_TOKENS,
        "model": judge_cfg.model if judge_cfg else None,
        "extra_body": judge_cfg.extra_body if judge_cfg else None,
        "timeout_ms": settings.judge_timeout_ms,
    }, sort_keys=True)
    return {
        "always_fast": "fixed", "always_premium": "fixed",
        "rules_v1": _sha(v1), "rules_v2": f"{routing_mod.RULES_V2_VERSION}:{_sha(v2)}",
        "llm_judge": f"{judge_mod.JUDGE_RUBRIC_VERSION}:{_sha(judge_desc)}",
    }


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# ---------------------------------------------------------------- printing

def _preview(messages: list[dict]) -> str:
    last_user = next(
        (content_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), ""
    )
    text = " ".join(last_user.split())
    return text if len(text) <= PREVIEW_CHARS else text[: PREVIEW_CHARS - 1] + "…"


def _pct(x: float) -> str:
    return f"{x * 100:5.1f}%"


def _ci(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"[{lo * 100:.0f}-{hi * 100:.0f}]"


GROUPS = (
    ("all rows", lambda r: True),
    ("needs_tools rows", lambda r: r.needs_tools),
    ("other rows (no needs_tools)", lambda r: not r.needs_tools),
)


def print_table(title: str, runs: list[RouterRun], keep, p) -> dict[str, dict]:
    out: dict[str, dict] = {}
    sample = next((r.preds for r in runs if r.preds), [])
    rows = [x.row for x in sample if keep(x.row)]
    n_prem = sum(r.label == "premium" for r in rows)
    p(f"\n=== {title}: {len(rows)} labeled ({n_prem} premium, {len(rows) - n_prem} fast) ===")
    if not rows:
        p("  (no labeled rows in this group)")
        return out
    p(f"  {'router':<15}{'accuracy':>9}   {'under-routing':<24}{'premium share':<24}{'p50 ms':>8}{'p95 ms':>9}")
    for run in runs:
        if run.skipped:
            p(f"  {run.name:<15}skipped: {run.skipped}")
            continue
        m = metrics([x for x in run.preds if keep(x.row)])
        out[run.name] = m.as_dict()
        under = f"{_pct(m.under_rate)} {m.under}/{m.n_premium} {_ci(m.under, m.n_premium)}"
        share = f"{_pct(m.premium_share)} {m.routed_premium}/{m.n} {_ci(m.routed_premium, m.n)}"
        p(f"  {run.name:<15}{_pct(m.accuracy):>9}   {under:<24}{share:<24}{m.p50_ms:>8.2f}{m.p95_ms:>9.2f}")
    return out


def print_errors(run: RouterRun, p) -> None:
    p(f"\n--- {run.name}: errors ---")
    for kind, want, got in (("UNDER-routed (needed premium, sent to fast)", "premium", "fast"),
                            ("OVER-routed (fast was enough, sent to premium)", "fast", "premium")):
        errs = [x for x in run.preds if x.row.label == want and x.tier == got]
        p(f"{kind}: {len(errs)}")
        for gname, keep in GROUPS[1:]:
            sub = [x for x in errs if keep(x.row)]
            if not sub:
                continue
            p(f"  [{gname}]")
            for x in sub:
                p(f"    {x.row.id:<6} {x.row.category:<21} {x.reason:<28} {_preview(x.row.messages)}")
                if x.row.note:
                    p(f"           note: {x.row.note}")
        tags = Counter(x.row.tag or "(no tag)" for x in errs)
        if errs:
            p("  note tags: " + ", ".join(f"{t} {n}" for t, n in tags.most_common()))
    reasons = Counter(x.reason for x in run.preds)
    wrong = Counter(x.reason for x in run.preds if x.tier != x.row.label)
    p("reason codes (wrong / used): " + ", ".join(f"{r} {wrong[r]}/{n}" for r, n in reasons.most_common()))
    if run.name == "llm_judge":
        outcomes = Counter(x.judge_outcome or "skipped_judge" for x in run.preds)
        p("judge outcomes: " + ", ".join(f"{o} {n}" for o, n in outcomes.most_common())
          + (f"   (warm-up call, excluded: {run.warmup_ms:.0f} ms)" if run.warmup_ms is not None else ""))


def choose(results: dict[str, dict]) -> tuple[str, str]:
    """Apply the fixed success criterion to all-rows test results."""
    ok = {r: m for r, m in results.items() if m["n_premium"] and m["under_rate"] <= UNDER_ROUTING_MAX}
    if not ok:
        return "always_premium", f"no router has under-routing <= {UNDER_ROUTING_MAX:.0%}"
    best = min(ok, key=lambda r: (ok[r]["premium_share"], ok[r]["under_rate"], ROUTERS.index(r)))
    return best, (f"under-routing {ok[best]['under_rate']:.1%} <= {UNDER_ROUTING_MAX:.0%}, "
                  f"lowest premium share ({ok[best]['premium_share']:.1%}) among {sorted(ok)}")


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--final", action="store_true", help="required to score the test split")
    parser.add_argument("--force", action="store_true", help="allow re-scoring unchanged routers on test")
    parser.add_argument("--routers", default=",".join(ROUTERS),
                        help=f"comma-separated subset of {','.join(ROUTERS)}")
    parser.add_argument("--judge-timeout-ms", type=int, default=None,
                        help="override GATEWAY_JUDGE_TIMEOUT_MS (dev exploration only)")
    parser.add_argument("--errors", action="store_true", help="also print error lists for baselines")
    args = parser.parse_args(argv)
    p = print

    routers = tuple(r.strip() for r in args.routers.split(",") if r.strip())
    bad = [r for r in routers if r not in ROUTERS]
    if bad:
        print(f"error: unknown routers {bad}; valid: {list(ROUTERS)}", file=sys.stderr)
        return 2
    if args.split == "test" and not args.final:
        print("error: the test split is scored once per candidate, at the end. "
              "Pass --final to do that (it is recorded in evals/test_runs.jsonl).", file=sys.stderr)
        return 2
    if args.final and args.split != "test":
        print("error: --final only applies to --split test", file=sys.stderr)
        return 2
    if args.final and args.judge_timeout_ms is not None:
        print("error: --judge-timeout-ms is for dev exploration; the final run uses the configured timeout",
              file=sys.stderr)
        return 2

    try:
        all_rows = load_rows(args.file)
    except (OSError, EvalFileError) as e:
        print(f"error: {args.file}: {e}", file=sys.stderr)
        return 2
    try:
        settings = load_settings()
    except ConfigError as e:
        print(f"error: gateway config: {e}", file=sys.stderr)
        return 2
    if args.judge_timeout_ms is not None:
        settings = dataclasses.replace(settings, judge_timeout_ms=args.judge_timeout_ms)

    labeled = [r for r in all_rows if r.label]
    n_tools = sum(r.needs_tools for r in all_rows)
    p(f"Routing eval: {args.file}")
    p(f"rows: {len(all_rows)}   labeled: {len(labeled)}   unlabeled: {len(all_rows) - len(labeled)}"
      f"   needs_tools: {n_tools}")
    if not labeled:
        p('\nNo labeled rows yet. Set "label" to "fast" or "premium" and re-run.')
        return 0
    rows = [r for r in labeled if r.split == args.split]
    unsplit = sum(1 for r in labeled if not r.split)
    p(f"split: {args.split}   rows scored: {len(rows)}"
      + (f"   (labeled rows without a split, not scored: {unsplit}; run `python -m evals.split`)" if unsplit else ""))

    cfg = fast_config(settings)
    p(f"fast tier: {cfg['fast_tier']}   first provider: {cfg['fast_provider']['name']} "
      f"model={cfg['fast_provider']['model']} extra_body={json.dumps(cfg['fast_provider']['extra_body'])}")
    try:
        meta = json.loads(META_FILE.read_text(encoding="utf-8"))
        labeled_cfg = {"fast_tier": meta["fast_tier"], "fast_provider": meta["fast_provider"]}
        if labeled_cfg != cfg:
            p(f"⚠ labels were judged on a different fast config: {json.dumps(labeled_cfg)}")
        else:
            p(f"labels were judged on this config (commit {meta.get('labeled_in_commit', '?')})")
    except (OSError, ValueError, KeyError):
        p("⚠ evals/labels.meta.json missing or invalid: can't confirm which fast config the labels match")
    if "llm_judge" in routers:
        jp = settings.judge_provider_config()
        p(f"judge: provider={jp.name if jp else None} timeout={settings.judge_timeout_ms} ms "
          f"rubric={judge_mod.JUDGE_RUBRIC_VERSION}")
    if not rows:
        p(f"\nNo labeled rows in the {args.split} split.")
        return 0

    fps = fingerprints(settings)
    if args.final:
        dirty = _git("status", "--porcelain", "--", *FROZEN_PATHS)
        if dirty and not args.force:
            print(f"error: uncommitted changes in router code/config; commit the frozen candidates first:\n{dirty}",
                  file=sys.stderr)
            return 2
        previous = []
        if TEST_RUNS_FILE.exists():
            previous = [json.loads(l) for l in TEST_RUNS_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
        seen = {(e["router"], e["fingerprint"]) for e in previous if "router" in e and not e.get("skipped")}
        repeats = [r for r in routers if (r, fps[r]) in seen]
        if repeats and not args.force:
            print(f"error: already scored on test with the same fingerprint: {repeats}. "
                  "Test rows are scored once per candidate (use --force to re-run; it is logged).",
                  file=sys.stderr)
            return 2

    runs = asyncio.run(run_routers(rows, routers, settings))

    tables = {}
    for gname, keep in GROUPS:
        tables[gname] = print_table(f"{args.split} / {gname}", runs, keep, p)

    tags = Counter(r.tag or "(no tag)" for r in rows)
    p(f"\nnote tags in {args.split} ({len(rows)} rows): " + ", ".join(f"{t} {n}" for t, n in tags.most_common()))

    for run in runs:
        if run.skipped or (run.name in BASELINES and not args.errors):
            continue
        print_errors(run, p)

    if args.final:
        winner, why = choose(tables["all rows"])
        p(f"\nsuccess criterion: under-routing on test <= {UNDER_ROUTING_MAX:.0%}, then lowest premium share")
        p(f"chosen router: {winner}  ({why})")
        commit, dirty = _git("rev-parse", "--short", "HEAD"), bool(_git("status", "--porcelain", "--", *FROZEN_PATHS))
        ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        with TEST_RUNS_FILE.open("a", encoding="utf-8") as fh:
            for run in runs:
                entry = {"ts": ts, "commit": commit, "dirty": dirty, "router": run.name,
                         "fingerprint": fps[run.name], "forced": args.force,
                         "skipped": run.skipped, "judge_timeout_ms": settings.judge_timeout_ms,
                         "results": {g: t.get(run.name) for g, t in tables.items()}}
                fh.write(json.dumps(entry) + "\n")
            fh.write(json.dumps({"ts": ts, "commit": commit, "chosen": winner, "why": why}) + "\n")
        p(f"recorded in {TEST_RUNS_FILE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
