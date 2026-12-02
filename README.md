# LLM Gateway

An OpenAI-compatible HTTP service that sits between your apps and LLM providers.
Apps talk to the gateway exactly as they would talk to OpenAI. The gateway forwards
the request to the configured upstream provider (currently one, e.g. Groq) and returns
the response in OpenAI format, with consistent errors, tracing headers and structured logs.

**Status: step 1 of 8.** One upstream, non-streaming chat completions only.

## Features (step 1)
- `POST /v1/chat/completions`: OpenAI request format. The `model` field is accepted, but
  the gateway always uses `UPSTREAM_MODEL` for now.
  - Forwarded unchanged: `temperature`, `max_tokens`, `top_p`, `stop`, `seed`,
    `presence_penalty`, `frequency_penalty`, `user`, `n` (only `n=1`).
  - Rejected with 400 "not supported yet": `stream=true` (`streaming_not_supported`),
    `tools` / `tool_choice` (`tools_not_supported`), `n > 1` (`n_not_supported`).
  - Any other unknown field is ignored (not forwarded) and named in the log line as `ignored_params`.
  - Message roles: `system`, `developer`, `user`, `assistant`, `tool`.
- `GET /health` → `{"status": "ok"}`
- Headers on every response: `x-request-id`, `x-gateway-provider`,
  `x-gateway-latency-ms`, `x-gateway-cache` (always `miss` for now). An incoming
  `x-request-id` is kept only if it is at most 128 chars of `[A-Za-z0-9._-]`. Otherwise the gateway
  generates a UUID4.
- One JSON log line per request on stdout: `request_id, provider, requested_model,
  upstream_model, status, latency_ms, prompt_tokens, completion_tokens` (+ `ignored_params`,
  `error_code` when relevant).

### Errors
Every error has the OpenAI shape `{"error": {"message", "type", "param", "code"}}` and never contains a stack trace.

| Situation | Status | `code` |
|---|---|---|
| Malformed body / invalid JSON | 400 | `invalid_request` |
| Unsupported feature | 400 | `streaming_not_supported`, `tools_not_supported`, `n_not_supported` |
| Upstream timeout | 504 | `upstream_timeout` |
| Upstream unreachable / 503 | 502 / 503 | `upstream_unavailable` |
| Upstream 429 | 429 | `rate_limit_exceeded` (forwards `Retry-After`) |
| Other upstream 5xx | 502 | `upstream_bad_gateway` |
| Upstream 401/403 (bad gateway key) | 502 | `upstream_auth_failed` |
| Upstream 400/404/422 | same | `upstream_rejected` |
| Unexpected gateway bug | 500 | `internal_error` |

## Layout
```
gateway/         the service (FastAPI + httpx)
fake_provider/   controllable fake OpenAI endpoint used by the tests
tests/blackbox/  tests that only talk HTTP to the running processes
```

## Setup
Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 if needed.

```
uv sync
```
Then copy `.env.example` to `.env` and set `UPSTREAM_API_KEY`:

```powershell
Copy-Item .env.example .env      # PowerShell
```
```
copy .env.example .env           :: cmd
cp .env.example .env             # bash
```

| Variable | Required | Meaning |
|---|---|---|
| `UPSTREAM_BASE_URL` | yes | e.g. `https://api.groq.com/openai/v1` |
| `UPSTREAM_API_KEY` | yes | provider API key |
| `UPSTREAM_MODEL` | yes | e.g. `openai/gpt-oss-120b` |
| `UPSTREAM_PROVIDER_NAME` | no | value of `x-gateway-provider` (defaults to the upstream hostname) |
| `UPSTREAM_TIMEOUT_S` | no | upstream request timeout in seconds (default 30) |

## Run
```
uv run uvicorn gateway.app:app --port 8000
```
To run against the fake provider instead of a real one:
```
uv run uvicorn fake_provider.app:app --port 9000
```
Then set `UPSTREAM_BASE_URL=http://127.0.0.1:9000/v1` (any key and model work).

Fake provider controls: env vars `FAKE_FAIL_STATUS` (e.g. 503, 429) and `FAKE_DELAY_MS`, or at runtime
`POST /admin/config {"fail_status": 503, "delay_ms": 0, "fail_count": null}`,
`POST /admin/reset`, `GET /admin/last_request`.

## Tests
The tests start the fake provider and the gateway as real processes on free ports and
talk to them over HTTP. Live tests (`@pytest.mark.live`) call the real provider from
`.env` and are skipped unless `LIVE=1`.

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
```python
# pip install openai
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",  # the gateway
    api_key="unused",  # the gateway holds the real upstream key
)

resp = client.chat.completions.create(
    model="gpt-oss-120b",  # currently overridden by UPSTREAM_MODEL
    messages=[{"role": "user", "content": "Say hello in five words."}],
    max_tokens=200,
)
print(resp.choices[0].message.content)
print(resp.usage)
```
The gateway does not check client API keys yet. The SDK just requires a non-empty value.
