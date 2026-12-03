# Decisions

One short entry per decision. Every step appends its decisions here.
Format: **Context**, **Decision**, **Alternatives**, **Evidence**.

---

## Step 1: gateway skeleton

### D1.1 Stack: Python 3.12 + uv + FastAPI + httpx
- **Context:** an OpenAI-compatible HTTP proxy with async upstream calls.
- **Decision:** FastAPI for the HTTP layer and validation (pydantic), httpx `AsyncClient` for upstream calls, uv for env and lock management.
- **Alternatives:** aiohttp (less built-in validation); Starlette alone (more hand-written validation).
- **Evidence:** project requirement.

### D1.2 Supply chain: `exclude-newer` two weeks back, exact pins
- **Context:** freshly published releases are the highest-risk window for compromised packages.
- **Decision:** `[tool.uv] exclude-newer = "2026-11-18T00:00:00Z"` (14 days before step 1). Direct dependencies are pinned with `==` from that resolution, and `uv.lock` is committed.
- **Alternatives:** latest at install time (rejected by the user).
- **Evidence:** fastapi 0.163.2, uvicorn 0.54.0, httpx 0.28.1, pydantic 2.14.3, python-dotenv 1.2.4, pytest 9.2.0; step 2 added openai 3.54.0.

### D1.3 Black-box tests run real processes
- **Context:** tests must not import `gateway/`. They must exercise the real HTTP surface.
- **Decision:** fixtures start the fake provider(s) and the gateway with `sys.executable -m uvicorn` on free ports. Tests talk HTTP and read the gateway's stdout log file.
- **Alternatives:** FastAPI `TestClient` (in-process, would import `gateway`).
- **Evidence:** the full suite runs in about 40–55 s on Windows.

### D1.4 Windows-safe process handling
- **Context:** the developer is on Windows (cmd and PowerShell). Orphaned uvicorn processes would hold ports.
- **Decision:**
  - subprocesses use `CREATE_NEW_PROCESS_GROUP`;
  - teardown is `terminate()` (TerminateProcess on Windows), then `kill()` as a fallback;
  - an `atexit` safety net stops anything left over;
  - no `--reload` or workers, so there are no child processes;
  - `PYTHONUNBUFFERED=1` so log lines appear immediately.
- **Alternatives:** CTRL_BREAK signals (less reliable).
- **Evidence:** after every suite run, `Get-CimInstance Win32_Process` finds 0 uvicorn processes.

### D1.5 Validation errors return 400, not 422
- **Context:** FastAPI's default is 422 with its own error shape.
- **Decision:** a custom handler returns 400 with the OpenAI error shape, code `invalid_request`, and `param` set to the dotted field path.
- **Alternatives:** keep 422 (the spec allowed either).
- **Evidence:** OpenAI's API returns 400 for invalid requests, and SDK clients expect that shape.

### D1.6 `x-request-id` is accepted only if safe
- **Context:** echoing arbitrary client headers risks log and header injection.
- **Decision:** keep the incoming id only if it is 1–128 chars of `[A-Za-z0-9._-]`; otherwise generate a UUID4.
- **Alternatives:** always generate (loses client tracing); sanitize (lossy and surprising).
- **Evidence:** tests cover 500 chars, 129 chars, encoded and escaped CRLF, `<script>`, spaces, and a raw newline sent over a socket.

### D1.7 Unknown request params: allowlist, reject, or log
- **Context:** silently dropping params hides client bugs, and forwarding everything breaks some providers.
- **Decision:**
  - Forward unchanged: `temperature`, `top_p`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`, `user`, `n=1`.
  - Reject with 400: `stream`, `tools`/`tool_choice`, `n>1`.
  - Ignore anything else, but name it in the log as `ignored_params`.
- **Alternatives:** pass everything through; reject unknowns.
- **Evidence:** user decision.

### D1.8 Client `model` is overridden
- **Context:** in step 1 there was only one upstream.
- **Decision:** the provider's configured model is always used. Both `requested_model` and `upstream_model` are logged.
- **Alternatives:** pass through (breaks when the client names an OpenAI model).
- **Evidence:** superseded by D3.1 (tiers).

### D1.9 Groq model: `openai/gpt-oss-120b`
- **Context:** the user preferred gpt-oss-120b.
- **Decision:** use `openai/gpt-oss-120b`.
- **Alternatives:** `openai/gpt-oss-20b`, `openai/gpt-oss-safeguard-20b`.
- **Evidence:** Groq `/models` listed all three as active. `GET /models/openai/gpt-oss-120b` reports `context_window` 131072 and `max_completion_tokens` 65536.

---

## Step 2: multiple providers and failover

### D2.1 Upstream error text never reaches clients
- **Context:** upstream errors can leak internals and echo prompts.
- **Decision:** clients get the gateway's own message and code. The raw upstream text (cut to 500 chars) goes into the per-attempt `upstream_error` log field with the `request_id`.
- **Alternatives:** pass upstream messages through (step 1 behavior for 400/404/422).
- **Evidence:** every default fake error contains `FAKE-UPSTREAM-DETAIL`, and the tests assert it never appears in a response body or header. **TODO (step 4):** `upstream_error` can contain PII, so redaction must cover logs too.

### D2.2 Provider config in `providers.toml`
- **Context:** multiple providers, each with its own key, model, token param and timeout.
- **Decision:**
  - providers are listed in TOML, parsed with stdlib `tomllib`, and the list order is the failover order;
  - keys stay in `.env`, and each provider names its variable in `api_key_env`;
  - `extra_body` is merged last, so it wins over client params.
- **Alternatives:** env-only config (doesn't scale); YAML (new dependency).
- **Evidence:** user requirement.

### D2.3 A missing key disables the provider
- **Context:** developers may have only some keys.
- **Decision:** a provider whose `api_key_env` variable is unset is disabled. One startup WARNING lists every disabled provider. The gateway refuses to start only if no provider is usable.
- **Alternatives:** fail fast.
- **Evidence:** `test_config.py`.

### D2.4 Failover triggers
- **Context:** we need to tell "this provider is down" apart from "this request is bad".
- **Decision:**
  - Fail over on connect error, timeout, 429, 5xx, 401/403 (also logged at ERROR), or an invalid 200 body.
  - Return immediately on 400/404/422; step 3 adds an exception for context-length errors (D3.4).
- **Alternatives:** retry the same provider.
- **Evidence:** user requirement; `test_failover.py`.

### D2.5 Total deadline enforced with `asyncio.timeout`
- **Context:** httpx timeouts apply to each phase (connect, read, write), not to the whole call. A server that sends its reply slowly could run past them.
- **Decision:** each attempt is wrapped in `asyncio.timeout(min(provider timeout_s, time left of GATEWAY_TOTAL_TIMEOUT_S))`.
- **Alternatives:** httpx timeouts only.
- **Evidence:** in `test_total_deadline_caps_later_attempts`, a uses 2 s, b gets the 1 s left of a 3 s deadline, and the total stays within 3 ± 0.7 s.

### D2.6 Circuit breaker, plus 429 `Retry-After`
- **Context:** avoid hammering a provider that is down or rate limiting.
- **Decision:**
  - The breaker is in memory, per provider and per process.
  - It opens after 3 consecutive failures for a 30 s cooldown, then goes half-open and lets exactly one trial through.
  - A 429 with `Retry-After` opens it immediately for that long (reason `rate_limited`). A 429 without it counts as a normal failure.
  - 400/404/422 count as healthy.
- **Alternatives:** Redis-backed state (planned for later); sliding-window error rate.
- **Evidence:** `test_breaker.py`, including the single concurrent trial and Retry-After winning over the cooldown.

### D2.7 Breaker tests use fresh gateways
- **Context:** breaker state is shared across requests, so one test's failures changed routing in later tests. A 429 with `Retry-After: 1` in a shared-gateway test opened both breakers and failed 6 later tests.
- **Decision:** the shared gateway uses threshold 1000, and breaker tests start a fresh gateway per test.
- **Alternatives:** a test-only admin endpoint to reset breakers (adds a production surface).
- **Evidence:** the full suite became stable after the change.

### D2.8 Ollama thinking off: `reasoning_effort = "none"`
- **Context:** qwen3.5:4b thinks by default. Thinking is slow and uses up the `max_tokens` budget: with `max_tokens: 40`, all 40 went to reasoning, giving `content: ''` and `finish_reason: "length"`.
- **Decision:** the ollama provider sets `extra_body.reasoning_effort = "none"`.
- **Alternatives tested** (through Ollama's OpenAI endpoint):

  | Parameter | Disables thinking? |
  |---|---|
  | `reasoning_effort: "none"` | yes |
  | `reasoning: {effort: "none"}` | yes |
  | `think: false` | no |
  | `chat_template_kwargs.enable_thinking: false` | no |

- **Evidence:** "What is 17*3? Answer briefly.", model warm, 3 runs each:

  | | Run 1 | Run 2 | Run 3 | Completion tokens |
  |---|---|---|---|---|
  | Thinking on | 2.77 s | 1.35 s | 1.58 s | 91–192 |
  | Thinking off | 0.14 s | 0.13 s | 0.13 s | 3 |

  Same answer ("51").

### D2.9 Groq gpt-oss reasoning effort: `low`
- **Context:** gpt-oss-120b returns a separate `message.reasoning`.
- **Decision:** the groq provider sets `extra_body.reasoning_effort = "low"`, the lowest value Groq accepts.
- **Alternatives:** `none` and `minimal` both get 400 ("must be one of low, medium, or high"). `include_reasoning: false` hides the field but saves no tokens.
- **Evidence:** default 25 completion tokens (0.81 s), `low` 17 (0.39 s), `medium` 36 (0.52 s). All answered "51.".

### D2.10 Use `127.0.0.1`, not `localhost`
- **Context:** on Windows, `localhost` can resolve to IPv6 `::1` first, adding delay or failing against IPv4-only listeners.
- **Decision:** every local URL (Ollama, fakes, examples) uses `127.0.0.1`.
- **Alternatives:** none worth the risk.
- **Evidence:** user requirement.

### D2.11 Windows takes about 2 s to refuse a connection to a dead local port
- **Context:** the connect-error failover test expected `dead:connect_error`, but saw `dead:timeout` with `timeout_s = 2`.
- **Decision:** treat this as expected on Windows. The test gives the dead provider `timeout_s = 10`. The README notes that a dead local provider costs about 2 s before failover.
- **Alternatives:** shorter connect timeout (would misclassify slow-but-alive hosts).
- **Evidence:** Windows TCP retries a refused SYN before failing (about 2 s), while POSIX fails immediately. The test passed after the change.

---

## Step 3: tiers, auto routing, context guard

### D3.1 Clients choose a tier, not a model
- **Context:** clients shouldn't need to know provider model ids.
- **Decision:**
  - `model` must be `fast`, `premium` or `auto`; anything else gets 400 `model_not_found`.
  - Each provider has `quality = fast | premium`.
  - Each tier has an ordered provider list, and failover stays within it. Defaults: fast = [ollama, groq], premium = [groq, ollama].
  - `GET /v1/models` lists the three names.
- **Alternatives:** pass-through model names with an alias map.
- **Evidence:** user requirement.

### D3.2 Degraded premium
- **Context:** when premium providers are down, a fast provider can still answer, at lower quality.
- **Decision:** premium served by a fast-class provider gets `x-gateway-degraded: true`. `allow_degraded = false` on a tier removes lower-class providers from its list, so the client gets 503 instead. Fast served by premium is not "degraded".
- **Alternatives:** always 503; silent degrade.
- **Evidence:** user requirement.

### D3.3 Ollama context overflow: input errors, output is cut silently
- **Context:** we needed to know whether Ollama errors or silently truncates when a request doesn't fit its context window.
- **Decision:** qwen3.5:4b on Ollama gets `max_context_tokens = 4096`. The guard counts the prompt **plus** a reply reserve.
- **Alternatives:** trust the model card's 262144 (wrong: Ollama runs with 4096 unless configured otherwise).
- **Evidence:** Ollama 0.40.19, fact at the start, question at the end, prompt length varied:

  | Prompt (Ollama's count) | Result |
  |---|---|
  | 1545 / 3045 / 3645 / 3945 tokens | 200, fact recalled |
  | about 4250+ tokens | **HTTP 400** "the prompt is longer than the context length currently available to the model…" |
  | 3774 prompt + `max_tokens: 1500` | 200, but `completion_tokens` 322 and `finish_reason: "length"`: **3774 + 322 = 4096**. The output was silently cut at the window. |

  `ollama show` reports context length 262144, but `ollama ps` shows the runtime context is 4096.

### D3.4 An upstream context-length 400 fails over as `too_long`
- **Context:** our token estimate can guess low (D3.6), and other providers may have bigger windows.
- **Decision:** an upstream 400 recognized as context-length (code `context_length_exceeded`, or message patterns) becomes attempt result `too_long` and fails over. It doesn't count as a breaker failure. If every provider is `too_long`, the client gets 400 `context_length_exceeded`.
- **Alternatives:** return immediately (step 2 behavior).
- **Evidence:** the D3.3 probe; `test_routing.py`.

### D3.5 A cut-off reply fails over as `truncated`
- **Context:** D3.3 showed Ollama cuts output off at the window with no error.
- **Decision:**
  - A response with `finish_reason: "length"` and `completion_tokens` below what the client allowed (its max tokens, or the default reserve) is treated as a window cut.
  - It becomes attempt result `truncated` and fails over to the next provider that fits. It doesn't count as a breaker failure.
  - If nothing better is available, the truncated response is returned with `x-gateway-truncated: context_window`.
- **Alternatives:** always return it (silent quality loss); treat it as an error.
- **Evidence:** the 3774 + 322 = 4096 probe in D3.3.

### D3.6 Token estimate: ASCII chars ÷ 4, other chars 1 each
- **Context:** the guard needs an estimate without a tokenizer dependency. chars ÷ 4 over-counted English by 15–18% (estimated 4646 vs 3945 actual), but it under-counts CJK and other non-Latin text badly.
- **Decision:** `ceil(ascii_chars / 4) + non_ascii_chars`, plus 4 per message and 3 overall, plus the reply reserve (client max tokens, or `GATEWAY_DEFAULT_OUTPUT_RESERVE`, default 512). Over-counting is the safe direction.
- **Alternatives:** tiktoken (new dependency, and the wrong tokenizer for qwen anyway).
- **Evidence:** the D3.3 probe; the non-Latin test in `test_routing.py`.

### D3.7 Strip reasoning fields from responses
- **Context:** Groq returns `message.reasoning`; Ollama does too when thinking is on. Clients should get the same shape from every provider.
- **Decision:** remove `reasoning` and `reasoning_content` from every `choices[].message`. Log `reasoning_tokens` from `usage.completion_tokens_details` when present.
- **Alternatives:** pass through; expose under a gateway-specific field.
- **Evidence:** D2.8, D2.9.

### D3.8 `Retry-After` on an all-failed 503 only when the wait is known
- **Context:** clients benefit from knowing when to retry, but only if we actually know.
- **Decision:** set `Retry-After` (whole seconds, rounded up, smallest wait) only when every tried provider's breaker is open, whether from earlier failures or a 429 with `Retry-After`. `too_long`/`truncated` skips are ignored. A 429 without `Retry-After` leaves the wait unknown, so there's no header.
- **Alternatives:** a fixed guess such as 1 s.
- **Evidence:** user requirement; `test_routing.py`.

### D3.9 Keep qwen3.5:4b loaded: `keep_alive = -1` via `extra_body`
- **Context:** the first request after the model unloads pays the load cost. The default `keep_alive` is 5 minutes.
- **Decision:** the ollama provider sets `extra_body.keep_alive = -1` (an integer), which keeps the model loaded until `ollama stop qwen3.5:4b` or an Ollama restart. It costs about 3.1 GB of GPU memory permanently while loaded. No `OLLAMA_KEEP_ALIVE` env var is needed.
- **Alternatives:** `OLLAMA_KEEP_ALIVE` server env var (global); a finite value like `"30m"`.
- **Evidence:**
  - Ollama's OpenAI endpoint honors per-request `keep_alive`, as `/api/ps` `expires_at` shows:

    | `keep_alive` | Result |
    |---|---|
    | `"10s"` / `10` | about 10 s |
    | `"30m"` | 30 min |
    | `-1` | year 2319, i.e. forever |
    | `"-1"` (string) | HTTP 400 |
    | omitted | 5 min |

  - Cold vs warm (`ollama stop`, then the same short prompt, thinking off):

    | | Run 1 | Run 2 | Run 3 |
    |---|---|---|---|
    | Cold | 3.49 s | 3.57 s | 4.17 s |
    | Warm | 0.11 s | 0.11 s | 0.11 s |

    One earlier cold load from disk (OS file cache cold) took 38.3 s. That is still under the 45 s total deadline, but with little room.
  - After an Ollama restart, the first request is still cold. A startup warm-up is an open question.

### D3.10 Auto routing: deterministic rules with reason codes
- **Context:** we need cheap, explainable routing between tiers.
- **Decision:** a first-match rule list in `gateway/routing.py` over these signals: estimated tokens, user turns, code fences or code-like text, and keyword asks in the last user message. Every decision has a reason code and is shown in `x-gateway-route` (e.g. `auto>fast:short_simple`).
- **Alternatives:** LLM classifier (cost, latency, nondeterminism); embeddings (new dependency).
- **Evidence:** `evals/routing.jsonl` (to be labeled by the user). **Rules are not tuned against it until it is labeled.**

### D3.11 Routing eval: unlabeled set, predictions hidden until labeled
- **Context:** rule-based routing needs a measured error rate. Under-routing (quality risk) and over-routing (wasted cost) have different costs, so they're reported separately.
- **Decision:**
  - `evals/routing.jsonl` holds 50 drafted prompts with empty `label`s. The user labels them and will append about 10 of their own.
  - `uv run python -m evals.routing` prints accuracy, a confusion matrix, under- and over-routed lists, and per-category and per-reason breakdowns.
  - Unlabeled rows are counted but never classified or printed, so routing output can't bias the labels.
  - The rules are not tuned against this file until it is labeled.
- **Composition:**
  - About 18 misleading rows: simple asks containing trigger words ("Why is my order late?", "Which plan is cheapest?", "Compare the price of…", "Analyze this: is 'thanks, great job' positive…", "Walk me through step by step…", a function-key question), complex asks with no trigger words (prorated billing math, a transport puzzle, invoice audit, cohort significance, monolith split, revenue dip, webhook debugging), and light-keyword asks that are actually hard (summarizing a liability change, transcreating Japanese wordplay).
  - Non-English prompts in Spanish, Hindi, French and Japanese.
  - Natural phrasing, including lowercase and missing punctuation.
- **Alternatives:** label it ourselves (would bias towards the rules); show predictions (biases labeling).
- **Evidence:** `test_eval_script.py`.

### D3.12 Tier test setup
- **Context:** black-box tests need both quality classes, a small context window, and degraded paths.
- **Decision:**
  - Fake `a` is fast class with a 1000-token window; fake `b` is premium with 8000.
  - Tiers are fast = [a, b] and premium = [b, a], so the step 1–2 tests keep their a → b order by using `model: "fast"`.
  - `allow_degraded = false` and Retry-After tests run on fresh gateways.
- **Alternatives:** separate gateways per feature (slower suite).
- **Evidence:** the full suite passes; see the step 3 summary.

## Step 3 follow-up: labeling the routing eval

### D3.13 Labels are judged from the fast tier's actual output
- **Context:** a label means "the fast tier is good enough for this prompt" or "it isn't". Guessing that from the prompt alone tends to over-label anything that sounds hard as premium, and anything that sounds easy as fast.
- **Decision:**
  - `uv run python -m evals.label` walks the unlabeled rows in file order, including appended ones. For each row it sends the conversation through the running gateway with `model="fast"` and shows the answer, the latency and which provider served it. The label is judged from that answer.
  - `c` also fetches `model="premium"` for comparison: side by side at 110+ columns, stacked when narrower. It is fetched at most once per row.
  - It never sends `model="auto"` and never shows a route or reason code, so the classifier can't bias the labels.
  - After `f` or `p`, an optional one-line `note` is saved to the row.
  - Each label is saved immediately. The tool re-reads the file, rewrites only that row's line and replaces the file atomically. Rows appended in an editor mid-session are kept, and every other line stays byte-identical.
  - The tool is an HTTP client only and imports nothing from `gateway/`. If the gateway is unreachable, it prints the exact `uv run uvicorn …` command for the configured URL.
- **Caveats:**
  - If ollama fails, the fast tier fails over to groq, so the "fast answer" may come from a premium model. Every answer shows `served by …` and its attempts. Labels judged on a groq answer should be redone.
  - The first request after an Ollama restart is a cold start of about 4 s. That isn't representative of fast-tier latency.
- **Alternatives:** label from the prompt text alone (guesswork); label from `auto` (biased by the classifier); single-keypress input via `msvcrt` (Windows-only, and can't be driven from a test).
- **Evidence:** `test_label_script.py` checks that labels and notes persist after quitting, untouched rows stay byte-identical, multi-line prompts survive the rewrite, the gateway only ever sees `requested_model == "fast"`, premium is called only on `c`, and an unreachable gateway prints the start command.

### D3.14 User-written eval rows are appended unlabeled
- **Context:** the user supplied 14 prompts of their own: support, account and internal-ops requests, several assuming tools or data the gateway doesn't have.
- **Decision:** they are appended as `u01`–`u14` in the user's order, with `category: "user_added"` so that a category picked by us can't pre-judge them. `label` is empty and the text is verbatim apart from removing the list numbers. Prompt 11 keeps its line breaks.
- **Alternatives:** file them under the existing categories (that's a judgement call the user should make while labeling).
- **Evidence:** `evals/routing.jsonl`; `uv run python -m evals.routing` reports 64 rows, 0 labeled.

### D3.15 `needs_tools` tag; eval reports three groups
- **Context:** some prompts ask for data access or actions the gateway can't perform, such as looking up an order, revoking access or reading internal docs. Neither tier can actually do these, so routing accuracy on them means something different. The router still has only two tiers, so labels stay `fast` or `premium`.
- **Decision:**
  - Rows that need external records or actions get `"needs_tools": true`. A missing tag means false, and any value other than true or false makes the eval exit with code 2. This is a fact about the request, not a routing judgment, so we tag it ourselves.
  - `evals.routing` reports accuracy, the confusion matrix and the under- and over-routed lists for **all rows**, **needs_tools rows** and **other rows**. Accuracy by category and the reason codes stay all-rows only.
  - `evals.label` shows `needs_tools: yes` in the row header.
- **Rule used for tagging:** the request depends on records or systems that aren't in the prompt (a specific order, ticket, account, bill, customer record, report, internal docs or codebase) or asks for an action on them. General company or product questions (plans, prices, discounts, shipping, helpline, location, refund policy) and how-to questions are not tagged. A model can answer those generically or point to the right place.
- **Tagged (13):**
  - r02: why order #48213 is late.
  - r08: a double charge on the user's card.
  - r20: why this month's bill went up (French).
  - r49: changing the shipping address of order 55102.
  - u04, u06, u07, u09, u10, u11, u13, u14, as listed by the user.
  - u12: "check the documentations" to find the double-charge bug. It meets the same rule as u07, and is flagged to the user in case leaving it off the list was deliberate.
- **Not tagged, borderline:**
  - r04 (VAT invoice): a question about whether it's possible.
  - r17 (Spanish refund): a policy question, like u08.
  - r50 (webhook failures): troubleshooting from what's in the conversation.
  - u01–u03, u05, u08: company FAQ.
- **Alternatives:** a third tier or label value (the router has no such tier); leave untagged (mixes two kinds of error in one accuracy number).
- **Evidence:** `test_eval_script.py` (group sections, an empty group, rejection of a non-boolean value); `test_label_script.py` (header shows the tag). `uv run python -m evals.routing` reports `needs_tools: 13`.

## Step 3b: routing tuning as an experiment

Entries D3b.1–D3b.8 were written and committed **before** the test split was scored.

### D3b.1 Success criterion, fixed before tuning
- **Context:** we need a rule that picks a router without looking at the results first.
- **Decision:** on the **test** split, under-routing (premium-labeled rows sent to fast) must be **≤ 15%**. Among routers that meet that, the **lowest premium share** wins (rows sent to premium out of all rows, our cost proxy). If none meets it, `auto` defaults to `always_premium`. Ties go to the lower under-routing rate, then to the simpler router (order: always_fast, always_premium, rules_v1, rules_v2, llm_judge).
- **Alternatives:** maximise accuracy (treats a quality miss and a cost miss as equal; they aren't); a cost-weighted score (needs prices we don't have yet).
- **Evidence:** `evals/routing.py` `choose()`. Test has 15 premium-labeled rows, so ≤ 15% means **at most 2 misses**.

### D3b.2 Fixed dev/test split: category × label, seed 20261203
- **Context:** tuning and scoring on the same 64 rows would overstate every candidate.
- **Decision:**
  - `evals/split.py` stratifies by (category, label). It shuffles each stratum with a seed derived from `20261203` and the stratum, and puts `round_half_up(0.6·n)` rows in dev.
  - Result: **37 dev / 27 test**. Dev has 19 premium and 18 fast; test has 15 premium and 12 fast. needs_tools: 9 dev, 4 test.
  - A split is assigned once and never reassigned. Unlabeled rows aren't split. Rows appended later get a split the next time it runs.
  - Committed (d30714d) before any dev row was read.
- **Alternatives:** category-only stratification, the user's first spec. It was changed to category × label so the number of premium rows in test doesn't depend on the draw.
- **Evidence:** `test_eval_script.py::test_split_is_stratified_deterministic_and_assigned_once`.

### D3b.3 Test-split discipline is enforced by the tool
- **Decision:**
  - `--split test` is refused without `--final`.
  - `--final` is refused if the router code or config (`gateway/routing.py`, `judge.py`, `auto_routers.py`, `providers.toml`) has uncommitted changes.
  - Each final run is appended to `evals/test_runs.jsonl`: commit, timestamp, a fingerprint of each router (rules_v1 source, rules_v2 version and source, judge rubric, model, extra_body and timeout), and the results.
  - Scoring a router whose fingerprint has already been scored on test is refused unless `--force`, which is logged.
- **Alternatives:** an honour system (no audit trail).

### D3b.4 Holdout caveat: I had seen every test prompt's wording
- **Context:** I wrote the r-rows and appended the u-rows, so I had read all 64 prompts before they were labeled. What the test split holds out from me is its **labels and notes**, not its wording.
- **Decision:**
  - Labels were checked by counts only before the split (34 premium / 30 fast).
  - After the split, only dev rows were printed, with their labels and notes.
  - Every rules_v2 pattern and every judge rubric bullet cites in a code comment the dev rows behind it, including each alternative inside a pattern (each veto word, verb and noun). A pattern with no dev row behind it was not added.
  - Patterns supported by a single dev row on a clearly risky shape were left out: r28 (invoice arithmetic), r44 (travel-time maths), r47 (onboarding plan).
- **Residual risk:** knowing the test wording could still bias which dev-backed patterns felt worth adding. The citations make every pattern auditable against dev.

### D3b.5 Routers and `GATEWAY_AUTO_ROUTER`
- **Decision:**
  - Values: `rules_v1` (frozen step 3 rules), `rules_v2`, `llm_judge`, `always_premium`, `always_fast`. Any other value refuses to start.
  - The eval runs routers through the same `gateway.auto_routers.decide` the gateway uses.
- **rules_v2 (`rules_v2.1`):**
  - The default is premium.
  - **Vetoes, which force premium:** long context, more than one user turn, code or traces, money and billing words, "helpline", "liability", and a translation that asks to keep a tone or adapt wordplay.
  - **Fast evidence, 9 narrow patterns:** short plain translation, extracting dates or phone numbers, gist or status update, a short "how do I", "write a … function that", ticket/order status by #id, a one-sentence "find/pull the …", positive-or-negative sentiment, "pros and cons".
  - Length caps: 40 est. tokens for questions, 120 for asks over provided text.
  - **On dev:** 0/19 under-routed, 64.9% premium share. It over-routes r14 and r28, which the money veto catches ("invoice"), plus r44, r47 and u12. That's in-sample, so it isn't evidence of generalisation.
- **Alternatives:** keep v1's default-fast design. On dev it under-routes 13/19 (68%).

### D3b.6 llm_judge design and safety
- **Decision:**
  - The judge asks the first fast-class provider of the fast tier: `qwen3.5:4b` via Ollama, with its `extra_body` (`reasoning_effort=none`, so no thinking), `temperature=0`, `seed=0`, `max_tokens=5`.
  - The rubric (`judge_v1`) has 6 fast bullets and 10 premium bullets, each mapped to dev rows in `gateway/judge.py`.
  - The conversation goes in as role-prefixed lines inside `<request>…</request>`. Any planted `<request>`/`</request>` tag is replaced with `[tag]`, and the system prompt says the content is data, not instructions.
  - Inputs over 2000 chars keep the first 1500 and last 500, with a `[...truncated...]` marker.
  - Requests estimated above 3000 tokens skip the judge and go premium (`long_context`).
  - **Strict parse:** after trim and lowercase, the answer must be exactly `fast` or `premium`. Anything else is `unparseable` and goes premium.
  - **Failures:** an HTTP error, connect error or bad body is `error` and goes premium. A timeout is `timeout` and goes premium. If there's no enabled judge provider, or its breaker isn't closed, the outcome is `unavailable`, it goes premium, and no call is made.
  - Judge calls never record on the provider's breaker, so a slow judge can't trip the fast tier, and they never consume its half-open trial.
  - Judge time counts against the request's total deadline.
  - The cause goes to the log (`judge_outcome`, `judge_ms`, `judge_error`) and is never sent to the client.
- **Users can steer the judge.** Text in the request can push it either way. The data framing and tag neutralisation make that harder, but a 4B model can't be relied on to resist it. The worst case is mitigated by design:
  - Every failure path, and "unsure", goes premium.
  - A user who talks the judge into `premium` costs money, not quality.
  - A user who talks it into `fast` for a hard request gets the same answer they'd get by sending `model: "fast"` directly, which they can already do. So steering can't reach anything the API doesn't already allow.
- **Timeout:** it starts at 1000 ms (`GATEWAY_JUDGE_TIMEOUT_MS`). Measured on dev with the model warm: p50 216 ms, p95 285 ms, with a 10 s cap to see the natural distribution. A second dev run at 1000 ms gave p50 221 ms and p95 270 ms. All 37 verdicts parsed, and there were no timeouts. **The timeout stays at 1000 ms**, about 3.5× p95, decided on dev.
- **Cold model:** after an Ollama restart, the first call took about 3.5–4 s (D3.9), so it times out and goes premium. That's safe, and step 4's warm-up (P4.1) is the fix.
- **Evidence:** `test_auto_routers.py`, including injection, truncation, long context, 503, slow, unreachable, breaker open, and judge errors not tripping the breaker.

### D3b.7 Route header format; headers become an API contract
- **Decision:**
  - `x-gateway-route` for auto is `auto>{tier}:{router}/{reason}`, e.g. `auto>premium:llm_judge/verdict`, `auto>fast:rules_v2/evidence_translate_short`, `auto>premium:rules_v1/code`. Explicit tiers stay `fast:explicit` and `premium:explicit`.
  - The log gains `auto_router`; `route_reason` holds the reason alone.
  - This changed step 3's `auto>premium:code`. That was fine because no real clients exist yet.
- **Going forward:** once real clients exist, header formats (`x-gateway-*`) are an API contract. Changes then need versioning: add a new header or a versioned value and deprecate the old one with notice, rather than changing it in place.

### D3b.8 Report: baselines, two headline rates, notes, fast config
- **Decision:**
  - `evals/routing.py` scores `always_fast` and `always_premium` next to every candidate.
  - **Headline numbers:** under-routing rate and premium share, each with a Wilson 95% interval, plus accuracy and the router's added latency (p50/p95, nearest-rank).
  - **Groups:** all, needs_tools and other.
  - **Error lists:** each row's `note`, grouped by needs_tools, with `[tag]` counts.
  - **Header:** the fast tier's provider, model and `extra_body`, checked against `evals/labels.meta.json` (the config the labels were judged on). It warns if they differ.
  - The default is `--split dev`.

## Pending for step 4 (recorded, not built)

### P4.1 Background warm-up at startup
- **Context:** after an Ollama restart, the first fast-tier request takes about 3.5–4 s, and 38 s on one cold-disk load (D3.9). That's close to the 45 s total deadline.
- **Proposal:** at gateway startup, send a 1-token request to each provider that has `keep_alive` in its `extra_body`, as a background task. It must not delay readiness, and a failure is logged, not fatal.
- **Open:** whether to also re-warm when the breaker closes after an outage.

### P4.2 Return the most complete truncated reply
- **Context:** when every provider's reply is cut off by its context window, the router returns the first truncated reply (D3.5).
- **Proposal:** keep the truncated reply with the most `completion_tokens` (tie: earlier in tier order), and still send `x-gateway-truncated: context_window`.

### P4.3 Non-English routing keywords
- **Context:** the classifier's keyword rules are English-only. For example, the French row's `pourquoi` ("why") won't match the `why` rule.
- **Proposal:** none yet. Wait for the labeled eval data. If the under-routed non-English rows show keyword misses, add per-language keyword lists. Otherwise, rely on length and structure signals.
