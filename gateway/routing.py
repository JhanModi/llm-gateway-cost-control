"""Token estimation and the deterministic `auto` rule classifiers.

Every decision returns (tier, reason). Rules are checked in order; the first
match wins.
- classify (rules_v1): written before any labels existed. Frozen.
- classify_v2 (rules_v2): default premium; fast only on positive evidence.
  Tuned on dev-split rows only; every pattern cites the dev rows behind it.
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


# ---------------------------------------------------------------------------
# rules_v2: default premium, fast only on positive evidence of simplicity.
#
# Every pattern cites the dev-split rows behind it. "For": dev rows labeled fast
# that it sends to fast. "Against": dev rows labeled premium that it keeps on
# premium. A pattern (or alternative inside one) with no dev row behind it does
# not go in. Test-split rows were never read while writing these.
# ---------------------------------------------------------------------------

RULES_V2_VERSION = "rules_v2.1"

# Length caps (est. tokens, see estimate_prompt_tokens).
FAST_QUESTION_MAX_TOKENS = 40    # short asks. For: r01, r02, r16, r29, r34, r36, r41, u04, u09, u14 (all <= 30)
FAST_WITH_TEXT_MAX_TOKENS = 120  # asks over provided text. For: r13, r14, r23, r25 (<= 108). Against: r24 (128)

# --- Vetoes: any match -> premium -------------------------------------------

# Money, billing and company-policy facts: the fast model invents amounts, policies
# and refund outcomes. Against: r04 ("invoice", "VAT"), r08 ("charged", "charges",
# "$"), r11 ("invoice"), r17 ("devolver el dinero"), r40 ("prices", "$"), r45
# ("billing"), u02 ("discounts"), u08 ("refund"). Cost on dev: two fast rows also
# match and are over-routed, r14 ("invoice template") and r28 ("invoices", "$").
# Accepted: under-routing is the constraint, premium share is only minimised under it.
V2_MONEY_RE = re.compile(
    r"\b(refund|charged|charges|invoice|billing|discounts|vat|prices|dinero|devolver)\b|\$",
    re.IGNORECASE,
)
# Company contact facts the fast model makes up. Against: u03 ("helpline number").
V2_COMPANY_FACT_RE = re.compile(r"\bhelpline\b", re.IGNORECASE)
# Legal exposure. Against: r12 ("liability"). r23 (fast) pulls dates out of contract
# text without this word, so the veto is on the ask, not the genre.
V2_LEGAL_RE = re.compile(r"\bliability\b", re.IGNORECASE)
# Errors / traces / code. Against: r31 (Traceback). Reuses rules_v1's CODE_FENCE_RE and
# CODE_LIKE_RE.
# Multi-turn conversations. Against: r49 (address change mid-conversation).
V2_MAX_USER_TURNS = 1
# Translation that must keep a tone or adapt wordplay is craft. Against: r18 ("tone",
# "wordplay", "adapt", "playful", "marketing", "literal").
V2_CRAFT_RE = re.compile(r"\b(tone|wordplay|adapt|playful|marketing|literal)\b", re.IGNORECASE)

# --- Fast evidence: first match -> fast (only if no veto applied) -----------

V2_FAST_PATTERNS: tuple[tuple[str, re.Pattern, int], ...] = (
    # Plain short translation. For: r16 ("Translate to German: ..."). Against: r18 (craft veto).
    ("translate_short",
     re.compile(r"^\s*translate\b.{0,40}\bto\b", re.IGNORECASE | re.DOTALL),
     FAST_QUESTION_MAX_TOKENS),
    # Pull named items out of provided text. For: r23 ("extract all the dates and
    # deadlines"), r25 ("get the phone numbers"). Against: r24 ("group them by root
    # cause": no such item, and longer).
    ("extract_items",
     re.compile(r"\b(extract|get)\b.{0,30}\b(phone numbers|dates|deadlines)\b", re.IGNORECASE | re.DOTALL),
     FAST_WITH_TEXT_MAX_TOKENS),
    # Gist / status update of a short plain text. For: r13 ("gist of this review"),
    # r14 ("short status update"). Against: r11 ("tl;dr", money veto), r12 ("summarize",
    # legal veto): "summarize"/"tl;dr" alone are not evidence.
    ("gist_short_text",
     re.compile(r"\b(gist|status update)\b", re.IGNORECASE),
     FAST_WITH_TEXT_MAX_TOKENS),
    # Short "how do I ..." how-to. For: r01 ("hi, how do i reset my password"), r34
    # ("how do i center a div"). Against: r45 ("walk me through ... how to change the
    # billing email": different opening, and money veto).
    ("how_do_i_short",
     re.compile(r"^\s*(hi[,!.\s]+)?how do i\b", re.IGNORECASE),
     FAST_QUESTION_MAX_TOKENS),
    # One small self-contained function. For: r29 ("write a python function that ...").
    # Against: r31 (code veto), r35 (not this shape).
    ("write_small_function",
     re.compile(r"^\s*write an? (\w+ )?function that\b", re.IGNORECASE),
     FAST_QUESTION_MAX_TOKENS),
    # Status of one ticket/order by id: the fast model honestly says it can't see the
    # record. For: u04 ("ticket #34342"), r02 ("Order #48213"). Against: r08 (money
    # veto), r49 (multi-turn veto), u11 ("Order #CLTQ67571": not digits, long, "refund").
    ("record_status_by_id",
     re.compile(r"\b(ticket|order)\s*#\s*\d{3,}\b", re.IGNORECASE),
     FAST_QUESTION_MAX_TOKENS),
    # A bare one-sentence retrieval request: the fast model honestly says it has no
    # access. For: u09 ("Pull the latest report ..."), u14 ("Find me the file ...").
    # Against: u13 (fetch AND analyze, multi-sentence), u11 (fetch AND draft).
    ("bare_retrieval",
     re.compile(r"^\s*(find|pull)( me)? the\b[^.?!\n]*[.?!]?\s*$", re.IGNORECASE),
     FAST_QUESTION_MAX_TOKENS),
    # Binary sentiment of a quoted phrase. For: r36 ("positive or negative").
    ("sentiment_binary",
     re.compile(r"\bpositive or negative\b", re.IGNORECASE),
     FAST_QUESTION_MAX_TOKENS),
    # Generic pros and cons. For: r41 ("pros and cons of remote vs hybrid").
    # Against: r40 ("evaluate whether we should raise prices": money veto, not this shape).
    ("pros_cons_generic",
     re.compile(r"^\s*pros and cons\b", re.IGNORECASE),
     FAST_QUESTION_MAX_TOKENS),
)


def classify_v2(messages: list[dict]) -> RouteDecision:
    """rules_v2: premium unless a vetted fast pattern matches and no veto applies."""
    est = estimate_prompt_tokens(messages)
    user_msgs = [content_text(m.get("content")) for m in messages if m.get("role") == "user"]
    last_user = user_msgs[-1] if user_msgs else ""
    all_text = "\n".join(content_text(m.get("content")) for m in messages)

    if est > LONG_CONTEXT_TOKENS:
        return RouteDecision("premium", "long_context", est)
    if len(user_msgs) > V2_MAX_USER_TURNS:
        return RouteDecision("premium", "veto_multi_turn", est)
    if CODE_FENCE_RE.search(all_text) or CODE_LIKE_RE.search(all_text):
        return RouteDecision("premium", "veto_code_or_trace", est)
    if V2_MONEY_RE.search(all_text):
        return RouteDecision("premium", "veto_money_policy", est)
    if V2_COMPANY_FACT_RE.search(all_text):
        return RouteDecision("premium", "veto_company_fact", est)
    if V2_LEGAL_RE.search(all_text):
        return RouteDecision("premium", "veto_legal", est)

    for name, pattern, max_tokens in V2_FAST_PATTERNS:
        if est <= max_tokens and pattern.search(last_user):
            if name == "translate_short" and V2_CRAFT_RE.search(last_user):
                return RouteDecision("premium", "veto_craft_translation", est)
            return RouteDecision("fast", f"evidence_{name}", est)
    return RouteDecision("premium", "default_premium", est)
