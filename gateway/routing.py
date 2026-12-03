"""Token estimation and the deterministic `auto` tier classifier.

Every auto decision returns (tier, reason). Rules are checked in order; the
first match wins. Thresholds and keyword lists are deliberately simple and
explainable. Do not tune them against evals/routing.jsonl until it is labeled.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Token estimation (no tokenizer dependency; over-counting is the safe side)
# ---------------------------------------------------------------------------

PER_MESSAGE_OVERHEAD = 4
PER_REQUEST_OVERHEAD = 3


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return ""


def estimate_text_tokens(text: str) -> int:
    """ASCII: ~4 chars per token. Non-ASCII: 1 token per character."""
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    return math.ceil(ascii_chars / 4) + (len(text) - ascii_chars)


def estimate_prompt_tokens(messages: list[dict]) -> int:
    total = PER_REQUEST_OVERHEAD
    for m in messages:
        total += PER_MESSAGE_OVERHEAD + estimate_text_tokens(content_text(m.get("content")))
    return total


# ---------------------------------------------------------------------------
# Auto classifier
# ---------------------------------------------------------------------------

LONG_CONTEXT_TOKENS = 3000   # above this, premium (long inputs need the bigger model)
SHORT_TOKENS = 300           # below this with no other signal, fast
MAX_FAST_USER_TURNS = 6      # longer conversations go premium

CODE_FENCE_RE = re.compile(r"```")
CODE_LIKE_RE = re.compile(
    r"Traceback \(most recent call last\)"
    r"|^\s*(def|class|import|from \S+ import|function|const|let|var|public|private|#include)\b"
    r"|^\s*(SELECT|INSERT|UPDATE|DELETE)\s.+\b(FROM|INTO|SET)\b",
    re.MULTILINE,
)
CODE_ASK_RE = re.compile(
    r"\b(write|implement|debug|refactor|fix|optimi[sz]e|review)\b.{0,40}"
    r"\b(code|function|script|class|method|query|regex|program|bug|endpoint|unit tests?)\b"
    r"|\b(sql|regex|python|javascript|typescript|java|bash|powershell)\b.{0,30}"
    r"\b(query|script|function|code|snippet)\b",
    re.IGNORECASE | re.DOTALL,
)
COMPLEX_ASK_RE = re.compile(
    r"\b(analy[sz]e|analysis|step[- ]by[- ]step|compare|comparison|pros and cons"
    r"|trade-?offs?|evaluate|assess|recommend|strategy|plan|design|architecture"
    r"|prove|derive|root cause|why)\b",
    re.IGNORECASE,
)
LIGHT_ASK_RE = re.compile(
    r"\b(translate|translation|summari[sz]e|summary|tl;?dr|extract|classify|categori[sz]e"
    r"|rewrite|rephrase|proofread|fix (the |my )?grammar|spell ?check)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    tier: str
    reason: str
    est_tokens: int


def classify(messages: list[dict]) -> RouteDecision:
    """Deterministic auto-routing decision for a list of chat messages."""
    est = estimate_prompt_tokens(messages)
    user_msgs = [content_text(m.get("content")) for m in messages if m.get("role") == "user"]
    last_user = user_msgs[-1] if user_msgs else ""
    all_text = "\n".join(content_text(m.get("content")) for m in messages)

    if est > LONG_CONTEXT_TOKENS:
        return RouteDecision("premium", "long_context", est)
    if CODE_FENCE_RE.search(all_text) or CODE_LIKE_RE.search(all_text) or CODE_ASK_RE.search(last_user):
        return RouteDecision("premium", "code", est)
    if COMPLEX_ASK_RE.search(last_user):
        return RouteDecision("premium", "complex_ask", est)
    if len(user_msgs) > MAX_FAST_USER_TURNS:
        return RouteDecision("premium", "long_conversation", est)
    if LIGHT_ASK_RE.search(last_user):
        return RouteDecision("fast", "simple_task", est)
    if est < SHORT_TOKENS:
        return RouteDecision("fast", "short_simple", est)
    return RouteDecision("fast", "no_complex_signals", est)
