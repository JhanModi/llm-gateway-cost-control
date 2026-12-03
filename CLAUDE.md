# LLM Gateway — project rules

An OpenAI-compatible HTTP service that sits between apps and LLM providers.
Built in small, numbered steps.

## Stack
- Python 3.12, managed with **uv**. FastAPI + httpx.
- Pin exact dependency versions (`==`) in `pyproject.toml`; commit `uv.lock`.
- `[tool.uv] exclude-newer` keeps resolution to releases at least ~2 weeks old.
- **Ask before adding any new dependency** (runtime or dev).

## Layout
- `gateway/` — the service.
- `fake_provider/` — test double that mimics the OpenAI chat completions API.
- `tests/blackbox/` — tests.

## Testing rules
- **Black-box rule:** tests in `tests/blackbox/` may ONLY talk to the gateway
  (and fake provider) over HTTP. They must never import anything from `gateway/`.
- Tests use `fake_provider` by default.
- Tests that hit a real provider are marked `@pytest.mark.live` and are skipped
  unless `LIVE=1` is set.
- Must work on Windows (cmd/PowerShell) as well as POSIX: start subprocesses via
  `sys.executable`, terminate them reliably, no shell-specific syntax.

## Secrets
- Secrets live in `.env` only. `.env` is in `.gitignore`. Keep `.env.example`
  up to date (no real values).
- **Ask before editing `.env`.** Never print secret values.

## Upstream errors
- Upstream error messages are never returned to clients. Log them with the
  `request_id`; return the gateway's own message and code.

## Decisions log
- Every step appends its decisions to `docs/decisions.md`: one short entry per
  decision with context, decision, alternatives, evidence.

## Definition of done (every step)
- All tests passing (actually run them — never claim done without running).
- A short summary of what changed.
- Any open questions.
