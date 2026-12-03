"""In-memory, per-provider circuit breaker.

State is per process. It will move to Redis in a later step so that multiple
gateway instances share it.
"""

from __future__ import annotations

import time
from typing import Callable

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"

REASON_FAILURES = "failures"
REASON_RATE_LIMITED = "rate_limited"


class CircuitBreaker:
    def __init__(
        self,
        threshold: int,
        cooldown_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self.state = CLOSED
        self.reason: str | None = None
        self.consecutive_failures = 0
        self.open_until = 0.0
        self._trial_in_flight = False

    def _refresh(self) -> None:
        if self.state == OPEN and self._clock() >= self.open_until:
            self.state = HALF_OPEN
            self._trial_in_flight = False

    def allow(self) -> bool:
        """May a request be sent to this provider now? Reserves the half-open trial."""
        self._refresh()
        if self.state == CLOSED:
            return True
        if self.state == HALF_OPEN and not self._trial_in_flight:
            self._trial_in_flight = True
            return True
        return False

    def is_closed(self) -> bool:
        """Healthy right now? Read-only: never reserves the half-open trial
        (used by side traffic such as the routing judge)."""
        self._refresh()
        return self.state == CLOSED

    def release(self) -> None:
        """Free an unfinished half-open trial (e.g. the request was cancelled)."""
        self._trial_in_flight = False

    def record_success(self) -> None:
        self.state = CLOSED
        self.reason = None
        self.consecutive_failures = 0
        self._trial_in_flight = False

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.state == HALF_OPEN or self.consecutive_failures >= self.threshold:
            self._open(self.cooldown_s, REASON_FAILURES)
        self._trial_in_flight = False

    def record_rate_limited(self, retry_after_s: float) -> None:
        """Provider said 'come back in N seconds': open now, ignoring the threshold."""
        self.consecutive_failures += 1
        self._open(retry_after_s, REASON_RATE_LIMITED)
        self._trial_in_flight = False

    def _open(self, duration_s: float, reason: str) -> None:
        self.state = OPEN
        self.reason = reason
        self.open_until = self._clock() + duration_s

    def retry_in_s(self) -> float | None:
        """Seconds until a request may be tried again, or None if it may be tried now.

        A half-open breaker whose single trial is in flight reports 1s.
        """
        self._refresh()
        if self.state == OPEN:
            return max(0.0, self.open_until - self._clock())
        if self.state == HALF_OPEN and self._trial_in_flight:
            return 1.0
        return None

    def snapshot(self) -> dict:
        self._refresh()
        retry_in = None
        if self.state == OPEN:
            retry_in = round(max(0.0, self.open_until - self._clock()), 3)
        return {
            "state": self.state,
            "reason": self.reason if self.state != CLOSED else None,
            "consecutive_failures": self.consecutive_failures,
            "retry_in_s": retry_in,
        }
