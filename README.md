# LLM Gateway

An OpenAI-compatible HTTP service that sits between your apps and LLM providers.
Apps talk to the gateway exactly as they would talk to OpenAI. The gateway sends each
request to the configured providers in order, failing over when one is down, and
returns the response in OpenAI format with consistent errors, tracing headers and
structured logs.

**Status: step 2 of 8.** Multiple providers, failover, circuit breakers.
Non-streaming chat completions only.

## Features
- `POST /v1/chat/completions` accepts the OpenAI request format.
  - The client's `model` is accepted but ignored for now: each provider uses its configured model.
  - Forwarded unchanged: `temperature`, `top_p`, `stop`, `seed`, `presence_penalty`,
    `frequency_penalty`, `user`, `n` (only `n=1`).
  - `max_tokens` or `max_completion_tokens` is accepted and sent under the name each provider
    expects (`max_tokens_param`). Sending both with different values returns 400 `conflicting_parameters`.
  - Rejected with 400 "not supported yet": `stream=true` (`streaming_not_supported`),
    `tools` / `tool_choice` (`tools_not_supported`), `n > 1` (`n_not_supported`).
  - Any other unknown field is ignored (not forwarded) and named in the log line as `ignored_params`.
  - Message roles: `system`, `developer`, `user`, `assistant`, `tool`.
- **Failover** in `providers.toml` order. See [Failover](#failover-and-circuit-breakers).
- `GET /health` → `{"status": "ok"}`
- `GET /health/providers` → each provider's enabled flag and breaker state.

### Response headers
| Header | Value |
|---|---|
| `x-request-id` | the client's id if at most 128 chars of `[A-Za-z0-9._-]`, otherwise a new UUID4 |
| `x-gateway-provider` | the provider that produced the response, or `none` |
| `x-gateway-latency-ms` | total time in the gateway |
| `x-gateway-cache` | always `miss` for now |
| `x-gateway-attempts` | chat requests only: each provider tried and its result, e.g. `groq:503,ollama:200` |

Attempt results are an HTTP status, `timeout`, `connect_error`, `invalid_response`
(a 200 that isn't valid OpenAI JSON) or `circuit_open` (skipped by the breaker).

### Errors
Every error has the OpenAI shape `{"error": {"message", "type", "param", "code"}}`.
Upstream error messages are **never** returned to clients. They are logged with the
`request_id`, and the client gets the gateway's own message and code.

| Situation | Status | `code` |
|---|---|---|
| Malformed body / invalid JSON | 400 | `invalid_request` |
| Unsupported feature | 400 | `streaming_not_supported`, `tools_not_supported`, `n_not_supported` |
| Both max token params, different values | 400 | `conflicting_parameters` |
| Upstream 400/404/422 (no failover) | same | `upstream_rejected` |
| Upstream context-length error | 400 | `context_length_exceeded` |
| Every provider failed or was skipped | 503 | `all_providers_failed` (message lists provider names + statuses only) |
| Unexpected gateway bug | 500 | `internal_error` |

## Providers: `providers.toml`
Providers are listed in failover order. The path is set by `GATEWAY_PROVIDERS_FILE`
(default `providers.toml`). Keys stay in `.env`, and each provider names its variable.

```toml
[[providers]]
name = "groq"
base_url = "https://api.groq.com/openai/v1"
api_key_env = "GROQ_API_KEY"          # "" = no key
model = "openai/gpt-oss-120b"
max_tokens_param = "max_completion_tokens"   # or "max_tokens"
timeout_s = 30

[providers.extra_body]                # optional, merged last: wins over client params
reasoning_effort = "low"
```

The default config is **groq** (`openai/gpt-oss-120b`, `reasoning_effort = "low"`) and then **ollama**
(`http://127.0.0.1:11434/v1`, `qwen3.5:4b`, `reasoning_effort = "none"` to turn off thinking).
It uses `127.0.0.1` rather than `localhost`, because on Windows `localhost` may resolve to IPv6 first.

- A provider whose `api_key_env` variable is missing is **disabled**, not fatal. The gateway logs
  one WARNING at startup listing disabled providers and shows them in `/health/providers`.
  It refuses to start only if no provider is usable or the file is invalid.
- `extra_body` may not set `model`, `messages` or `stream`.

### Environment variables
| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | none | key for the `groq` provider (any name works, set via `api_key_env`) |
| `GATEWAY_PROVIDERS_FILE` | `providers.toml` | provider config path |
| `GATEWAY_TOTAL_TIMEOUT_S` | 45 | deadline across all attempts of one request |
| `GATEWAY_BREAKER_THRESHOLD` | 3 | consecutive failures that open a provider's breaker |
| `GATEWAY_BREAKER_COOLDOWN_S` | 30 | how long an opened breaker skips the provider |

## Failover and circuit breakers
- **Fail over** (try the next provider) on: connection error, timeout, 429, 5xx, 401/403 or an
  invalid 200 body. 401/403 also logs an ERROR line (`upstream_auth_failed`), because it means
  our key or config is wrong.
- **Don't fail over** on 400/404/422. The request itself is bad, so the error is returned immediately.
- **Deadline:** each attempt gets `min(provider timeout_s, time left of GATEWAY_TOTAL_TIMEOUT_S)`.
- **Circuit breaker (per provider):**
  - After `GATEWAY_BREAKER_THRESHOLD` consecutive failures the breaker opens and the provider
    is skipped for `GATEWAY_BREAKER_COOLDOWN_S`.
  - A 429 **with** `Retry-After` opens it immediately for that long, ignoring the threshold
    (reason `rate_limited`). A 429 without it counts as a normal failure (reason `failures`).
  - After the cooldown the breaker is `half_open`: exactly one trial request goes through.
    Success closes the breaker; failure reopens it.
  - 400/404/422 don't count as failures, because the provider answered.
- **Note:** breaker state is in memory and per process. Several gateway processes each
  keep their own state. It will move to Redis in a later step.
- **Windows note:** connecting to a closed local port takes about 2 s on Windows (the OS retries
  before refusing). A dead local provider therefore costs about 2 s before failover.

## Logging
One JSON line per request on stdout (`"event": "request"`):
`request_id, provider, requested_model, upstream_model, status, latency_ms,
prompt_tokens, completion_tokens, attempts[{provider, status, latency_ms, upstream_error}]`,
plus `ignored_params` and `error_code` when relevant. Separate lines are written for
`providers_disabled` (WARNING, at startup) and `upstream_auth_failed` (ERROR).

> **PII warning:** `upstream_error` holds the provider's raw error text, which can echo parts of
> the user's prompt. **Step 4 (PII redaction) must cover log lines too**, not just requests and
> responses.

## Layout
```
gateway/         the service (FastAPI + httpx)
fake_provider/   controllable fake OpenAI endpoint used by the tests
examples/        quickstart using the official openai SDK
tests/blackbox/  tests that only talk HTTP to the running processes
providers.toml   provider list (failover order)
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

For the Ollama fallback, install [Ollama](https://ollama.com) and run `ollama pull qwen3.5:4b`.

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
- `POST /admin/config` (`fail_status`, `fail_count`, `delay_ms`, `error_message`, `error_code`, `retry_after`, `invalid_json`);
- `POST /admin/reset`, `GET /admin/stats`, `GET /admin/last_request`.

## Tests
Tests start two fake providers (`a`, `b`) and the gateway as real processes on free
ports, and only talk to them over HTTP. Live tests (`@pytest.mark.live`) use the real
`providers.toml` and `.env` and are skipped unless `LIVE=1`. The Ollama live tests skip
with a message if Ollama isn't running or the model isn't pulled.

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
    model="gpt-oss-120b",  # ignored for now: each provider uses its configured model
    messages=[{"role": "user", "content": "Say hello in five words."}],
    max_completion_tokens=200,
)
print(resp.choices[0].message.content)
```
The gateway does not check client API keys yet. The SDK just requires a non-empty value.

## Notes on reasoning models
- **qwen3.5:4b via Ollama** returns its thinking in a separate `message.reasoning` field, not in
  `content`. Thinking tokens count against `max_tokens`: with a small cap, `content` can come
  back empty with `finish_reason: "length"`. `reasoning_effort = "none"` turns thinking off
  (`think = false` does not, through the OpenAI-compatible endpoint).
- **gpt-oss-120b via Groq** also returns `message.reasoning`. `reasoning_effort` accepts
  only `low`, `medium` or `high`. `include_reasoning = false` hides the field.
- The gateway currently passes `reasoning` through unchanged.
