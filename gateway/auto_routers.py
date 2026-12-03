"""Routers for model="auto", selected with GATEWAY_AUTO_ROUTER.

Every decision is (tier, router, reason). The route header is
`auto>{tier}:{router}/{reason}`, e.g. `auto>premium:llm_judge/verdict`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from gateway.breaker import CircuitBreaker
from gateway.config import Settings
from gateway.judge import JudgeResult, judge, unavailable
from gateway.routing import LONG_CONTEXT_TOKENS, classify, classify_v2, estimate_prompt_tokens


@dataclass(frozen=True)
class AutoDecision:
    tier: str
    router: str
    reason: str
    est_tokens: int
    judge: JudgeResult | None = None

    @property
    def route_label(self) -> str:
        return f"auto>{self.tier}:{self.router}/{self.reason}"


async def decide(
    router: str,
    messages: list[dict],
    *,
    settings: Settings,
    client: httpx.AsyncClient,
    breakers: dict[str, CircuitBreaker],
    deadline: float,
) -> AutoDecision:
    if router == "rules_v1":
        d = classify(messages)
        return AutoDecision(d.tier, router, d.reason, d.est_tokens)
    if router == "rules_v2":
        d = classify_v2(messages)
        return AutoDecision(d.tier, router, d.reason, d.est_tokens)

    est = estimate_prompt_tokens(messages)
    if router == "always_premium":
        return AutoDecision("premium", router, "fixed", est)
    if router == "always_fast":
        return AutoDecision("fast", router, "fixed", est)
    if router != "llm_judge":
        raise ValueError(f"unknown auto router {router!r}")

    # Too long for the fast model anyway: don't spend a judge call on it.
    if est > LONG_CONTEXT_TOKENS:
        return AutoDecision("premium", router, "long_context", est)

    provider = settings.judge_provider_config()
    if provider is None or not breakers[provider.name].is_closed():
        result = unavailable()
    else:
        remaining = deadline - time.monotonic()
        timeout_s = min(settings.judge_timeout_ms / 1000, remaining)
        result = await judge(client, provider, messages, timeout_s)
    return AutoDecision(result.tier, router, result.outcome, est, result)
