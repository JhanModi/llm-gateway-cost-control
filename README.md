# LLM Gateway

An OpenAI-compatible HTTP service that sits between your apps and LLM providers.
Apps talk to the gateway exactly as they would talk to OpenAI. Each request goes to a
**tier**: `fast`, `premium`, or `auto`, where the gateway picks the tier. Within a tier, providers are
tried in order with failover, circuit breakers and a context-window guard. Responses come
back in OpenAI format with consistent errors, tracing headers and structured logs.

**Status: step 3 of 8.** Tiers, rule-based auto routing, context-window guard,
failover and circuit breakers. Non-streaming chat completions only.
Design decisions and the experiments behind them are in [docs/decisions.md](docs/decisions.md).

## Features
- `POST /v1/chat/completions` accepts the OpenAI request format.
  - `model` must be `fast`, `premium` or `auto`. See [Tiers and routing](#tiers-and-routing).
    Anything else gets 400 `model_not_found`.
  - Forwarded unchanged: `temperature`, `top_p`, `stop`, `seed`, `presence_penalty`,
    `frequency_penalty`, `user`, `n` (only `n=1`).
  - `max_tokens` or `max_completion_tokens` is accepted and sent under the name each provider
    expects (`max_tokens_param`). Sending both with different values returns 400 `conflicting_parameters`.
  - Rejected with 400 "not supported yet": `stream=true` (`streaming_not_supported`),
    `tools` / `tool_choice` (`tools_not_supported`), `n > 1` (`n_not_supported`).
  - Any other unknown field is ignored (not forwarded) and named in the log line as `ignored_params`.
  - Message roles: `system`, `developer`, `user`, `assistant`, `tool`.
  - Reasoning fields (`reasoning`, `reasoning_content`) are removed from responses, so every provider
    returns the same shape. `reasoning_tokens` is logged when the provider reports it.
- `GET /v1/models` lists `auto`, `fast` and `premium` in OpenAI format.
- `GET /health` → `{"status": "ok"}`
- `GET /health/providers` → each provider's quality class, context window, enabled flag and breaker state.

### Response headers
| Header | Value |
|---|---|
| `x-request-id` | the client's id if at most 128 chars of `[A-Za-z0-9._-]`, otherwise a new UUID4 |
| `x-gateway-provider` | the provider that produced the response, or `none` |
| `x-gateway-latency-ms` | total time in the gateway |
| `x-gateway-cache` | always `miss` for now |
| `x-gateway-attempts` | chat requests only: each provider tried and its result, e.g. `groq:503,ollama:200` |
| `x-gateway-route` | how the tier was chosen: `fast:explicit`, `premium:explicit`, or `auto>fast:short_simple` |
| `x-gateway-degraded` | `true` when a `premium` request was served by a fast-class provider |
| `x-gateway-truncated` | `context_window` when the reply was cut off by a context window and no provider did better |
| `Retry-After` | on an all-failed 503, when every tried provider has a known wait |

Attempt results are an HTTP status or one of:
- `timeout`, `connect_error`;
- `invalid_response` (a 200 that isn't valid OpenAI JSON);
- `circuit_open` (skipped by the breaker);
- `too_long` (the request doesn't fit the provider's context window);
- `truncated` (the reply was cut off by the provider's context window).

### Errors
Every error has the OpenAI shape `{"error": {"message", "type", "param", "code"}}`.
Upstream error messages are **never** returned to clients. They are logged with the
`request_id`, and the client gets the gateway's own message and code.

| Situation | Status | `code` |
|---|---|---|
| Malformed body / invalid JSON | 400 | `invalid_request` |
| Unknown `model` | 400 | `model_not_found` (message lists the valid names) |
| Unsupported feature | 400 | `streaming_not_supported`, `tools_not_supported`, `n_not_supported` |
| Both max token params, different values | 400 | `conflicting_parameters` |
| Upstream 400/404/422 (no failover) | same | `upstream_rejected` |
| Request fits no provider's context window | 400 | `context_length_exceeded` |
| Every provider failed or was skipped | 503 | `all_providers_failed` (message lists names + statuses only; `Retry-After` when the wait is known) |
| Unexpected gateway bug | 500 | `internal_error` |

## Tiers and routing
- **`fast` / `premium`:** use that tier's provider list from `providers.toml`.
  - Failover stays within the list.
  - A premium request served by a fast-class provider gets `x-gateway-degraded: true`.
  - With `allow_degraded = false` on the tier it gets 503 instead.
- **`auto`:** a deterministic rule-based classifier picks the tier. First match wins:

  | Rule | Route : reason |
  |---|---|
  | estimated tokens > 3000 | `premium:long_context` |
  | code fence, code-like text or a stack trace, or a "write/debug/fix … code/function/query" ask | `premium:code` |
  | analyze / step by step / compare / pros and cons / trade-off / evaluate / plan / design / why … | `premium:complex_ask` |
  | more than 6 user turns | `premium:long_conversation` |
  | translate / summarize / extract / classify / rewrite / proofread | `fast:simple_task` |
  | estimated tokens < 300 | `fast:short_simple` |
  | anything else | `fast:no_complex_signals` |

  The decision is shown in `x-gateway-route` (e.g. `auto>premium:code`) and logged as `tier` and `route_reason`.
- **Context-window guard:**
  - The gateway estimates prompt tokens: ASCII chars ÷ 4, each non-ASCII char counted as 1 token, plus a small per-message overhead.
  - It adds a reply reserve: the client's max tokens, or `GATEWAY_DEFAULT_OUTPUT_RESERVE`.
  - Providers whose `max_context_tokens` is too small are skipped (`too_long`).
  - An upstream context-length error also fails over as `too_long`.
  - If nothing fits, the client gets 400 `context_length_exceeded`.
- **Truncation:**
  - A reply with `finish_reason: "length"` and fewer completion tokens than the client allowed was cut off by the context window. Ollama does this silently: 3774 prompt + 322 completion = 4096.
  - That attempt is marked `truncated` and the next provider is tried.
  - If none does better, the truncated reply is returned with `x-gateway-truncated: context_window`.
  - Window skips and truncations don't count as breaker failures.

### Routing eval
```
uv run python -m evals.routing
```
- `evals/routing.jsonl` holds hand-labeled prompts (`"label": "fast" | "premium"`).
- The script reports accuracy, a confusion matrix, and the two error types separately:
  **under-routed** (needed premium, sent to fast = quality risk) and **over-routed**
  (fast was enough, sent to premium = wasted cost).
- Unlabeled rows are counted but not shown.
- Rows may use `"prompt": "..."` instead of `messages`, and `id`/`category` are optional.
- `"needs_tools": true` marks requests that need data access or actions (order lookups,
  account changes, internal docs). Accuracy and the error lists are reported for all rows,
  needs_tools rows, and the rest.

### Labeling helper
With the gateway running (`uv run uvicorn gateway.app:app --host 127.0.0.1 --port 8000`):
```
uv run python -m evals.label
```
- Walks unlabeled rows in order, sends each through the gateway with `model="fast"`,
  and shows the answer, latency and serving provider. Label from what fast actually produced.
- Keys (then Enter): `f` fast, `p` premium, `c` also fetch premium for comparison,
  `s` skip, `q` quit. After `f`/`p` an optional one-line note is saved as `"note"`.
- Each label is saved immediately; quitting loses nothing. It never uses `model="auto"`
  and never shows the classifier's decision.
- `--url` or `GATEWAY_URL` (default `http://127.0.0.1:8000/v1`), `--file` for another JSONL.

## Providers: `providers.toml`
Providers and tiers live in `providers.toml`. The path is set by `GATEWAY_PROVIDERS_FILE`
(default `providers.toml`). Keys stay in `.env`, and each provider names its variable.

```toml
[[providers]]
name = "groq"
base_url = "https://api.groq.com/openai/v1"
api_key_env = "GROQ_API_KEY"          # "" = no key
model = "openai/gpt-oss-120b"
max_tokens_param = "max_completion_tokens"   # or "max_tokens"
timeout_s = 30
quality = "premium"                   # "fast" or "premium"
max_context_tokens = 131072           # optional context-window guard

[providers.extra_body]                # optional, merged last: wins over client params
reasoning_effort = "low"

[tiers.fast]
providers = ["ollama", "groq"]        # ordered; failover stays within the list

[tiers.premium]
providers = ["groq", "ollama"]
allow_degraded = true                 # false: never serve premium from a fast provider
```

The default config has two providers:
- **groq**: premium, `openai/gpt-oss-120b`, 131072-token window, `reasoning_effort = "low"`.
- **ollama**: fast, `http://127.0.0.1:11434/v1`, `qwen3.5:4b`, 4096-token window (Ollama's runtime context, not the model card's).
  `reasoning_effort = "none"` turns thinking off, and `keep_alive = -1` keeps the model loaded.
  Free the memory with `ollama stop qwen3.5:4b`.

Local URLs use `127.0.0.1` rather than `localhost`, because on Windows `localhost` may resolve to IPv6 first.

- A provider whose `api_key_env` variable is missing is **disabled**, not fatal. The gateway logs
  one WARNING at startup listing disabled providers and shows them in `/health/providers`.
  It refuses to start only if no provider is usable or the file is invalid.
- `extra_body` may not set `model`, `messages` or `stream`.

### Environment variables
| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | none | key for the `groq` provider (any name works, set via `api_key_env`) |
| `GATEWAY_PROVIDERS_FILE` | `providers.toml` | provider and tier config path |
| `GATEWAY_TOTAL_TIMEOUT_S` | 45 | deadline across all attempts of one request |
| `GATEWAY_BREAKER_THRESHOLD` | 3 | consecutive failures that open a provider's breaker |
| `GATEWAY_BREAKER_COOLDOWN_S` | 30 | how long an opened breaker skips the provider |
| `GATEWAY_DEFAULT_OUTPUT_RESERVE` | 512 | reply tokens reserved by the context guard when the client sets no max tokens |

## Failover and circuit breakers
- **Fail over** (try the next provider in the tier) on: connection error, timeout, 429, 5xx,
  401/403 or an invalid 200 body. 401/403 also logs an ERROR line (`upstream_auth_failed`),
  because it means our key or config is wrong.
- **Don't fail over** on 400/404/422 (the request itself is bad), except context-length errors,
  which fail over as `too_long`.
- **Deadline:** each attempt gets `min(provider timeout_s, time left of GATEWAY_TOTAL_TIMEOUT_S)`.
- **Circuit breaker (per provider):**
  - After `GATEWAY_BREAKER_THRESHOLD` consecutive failures the breaker opens and the provider
    is skipped for `GATEWAY_BREAKER_COOLDOWN_S`.
  - A 429 **with** `Retry-After` opens it immediately for that long, ignoring the threshold
    (reason `rate_limited`). A 429 without it counts as a normal failure.
  - After the cooldown the breaker is `half_open`: exactly one trial request goes through.
    Success closes the breaker; failure reopens it.
  - 400/404/422, `too_long` and `truncated` don't count as failures.
- **All failed:** the client gets 503 `all_providers_failed`. `Retry-After` (smallest wait,
  rounded up) is added only when every tried provider's breaker is open. A 429 without
  `Retry-After` leaves the wait unknown, so no header.
- **Note:** breaker state is in memory and per process. Several gateway processes each
  keep their own state. It will move to Redis in a later step.
- **Windows note:** connecting to a closed local port takes about 2 s on Windows (the OS retries
  before refusing). A dead local provider therefore costs about 2 s before failover.

## Logging
One JSON line per request on stdout (`"event": "request"`):
`request_id, provider, requested_model, tier, route_reason, upstream_model, status,
latency_ms, est_prompt_tokens, prompt_tokens, completion_tokens, reasoning_tokens, degraded,
attempts[{provider, status, latency_ms, upstream_error}]`, plus `ignored_params`, `truncated`
and `error_code` when relevant. Separate lines are written for `providers_disabled` (WARNING,
at startup) and `upstream_auth_failed` (ERROR).

> **PII warning:** `upstream_error` holds the provider's raw error text, which can echo parts of
> the user's prompt. **Step 4 (PII redaction) must cover log lines too**, not just requests and
> responses.

## Layout
```
gateway/         the service (FastAPI + httpx); routing.py = token estimate + auto classifier
fake_provider/   controllable fake OpenAI endpoint used by the tests
examples/        quickstart using the official openai SDK
evals/           routing eval (routing.jsonl, routing.py, label.py)
docs/            decisions.md: one entry per design decision
tests/blackbox/  tests that only talk HTTP to the running processes
providers.toml   providers and tiers
```

## Setup
Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 if needed.
Dependencies are pinned, and `[tool.uv] exclude-newer` only allows releases at least about 2 weeks old.

```
uv sync
```
Copy `.env.example` to `.env` and set `GROQ_API_KEY`:

```powershell
Copy-Item .env.example .env      # PowerShell
```
```
copy .env.example .env           :: cmd
cp .env.example .env             # bash
```

For the fast tier, install [Ollama](https://ollama.com) and run `ollama pull qwen3.5:4b`.

## Run
```
uv run uvicorn gateway.app:app --port 8000
```
Check provider state:
```
curl http://127.0.0.1:8000/health/providers
```

### Fake provider
```
uv run uvicorn fake_provider.app:app --port 9000
```
Point a provider's `base_url` at `http://127.0.0.1:9000/v1`; any model works, and `api_key_env` can be empty.
Controls:
- env vars `FAKE_FAIL_STATUS` and `FAKE_DELAY_MS`;
- `POST /admin/config` (`fail_status`, `fail_count`, `delay_ms`, `error_message`, `error_code`, `retry_after`, `invalid_json`, `reasoning`, `truncate_at`);
- `POST /admin/reset`, `GET /admin/stats`, `GET /admin/last_request`.

## Tests
Tests start two fake providers (`a`: fast class, small window; `b`: premium class) and the
gateway as real processes on free ports, and only talk to them over HTTP. Live tests
(`@pytest.mark.live`) use the real `providers.toml` and `.env` and are skipped unless `LIVE=1`.
The Ollama live tests skip with a message if Ollama isn't running or the model isn't pulled.

**PowerShell**
```powershell
uv run pytest
```
```powershell
$env:LIVE = "1"; uv run pytest -m live; Remove-Item Env:LIVE
```

**cmd**
```
uv run pytest
set LIVE=1&& uv run pytest -m live
set LIVE=
```

**bash**
```bash
uv run pytest
LIVE=1 uv run pytest -m live
```

## Example: official OpenAI Python SDK
See [examples/quickstart.py](examples/quickstart.py), which is tested against the gateway and a fake provider:

```
uv run python examples/quickstart.py "Say hello in five words."
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="auto",  # "fast", "premium", or "auto"
    messages=[{"role": "user", "content": "Say hello in five words."}],
    max_completion_tokens=200,
)
print(resp.choices[0].message.content)
```
The gateway does not check client API keys yet. The SDK just requires a non-empty value.

## Notes on reasoning models
- **qwen3.5:4b via Ollama** puts its thinking in `message.reasoning`, and thinking tokens count against
  `max_tokens`. `reasoning_effort = "none"` turns thinking off (`think = false` does not, through the
  OpenAI-compatible endpoint).
- **gpt-oss-120b via Groq** also returns `message.reasoning`. `reasoning_effort` accepts only
  `low`, `medium` or `high`.
- The gateway strips both fields from responses (D3.7).
- **Cold start:** the first Ollama request after the model unloads takes 3.5–4.2 s, and up to 38 s
  when read from a cold disk. Warm requests take 0.11 s. `keep_alive = -1` keeps the model loaded
  until `ollama stop` or an Ollama restart (D3.9).
