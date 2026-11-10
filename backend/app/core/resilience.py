"""Fault-tolerance primitives: circuit breaker and timed calls.

Every call that crosses a network boundary to a model goes through a breaker, so a degraded
dependency fails fast instead of piling up latency across the fleet.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    pass


class CircuitBreaker:
    def __init__(self, name: str, fail_max: int = 5, reset_timeout_s: float = 30.0):
        self.name = name
        self.fail_max = fail_max
        self.reset_timeout_s = reset_timeout_s
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if time.monotonic() - self._opened_at >= self.reset_timeout_s:
            return "half-open"
        return "open"

    async def call(self, fn: Callable[[], Awaitable[T]], timeout_s: float | None = None) -> T:
        if self.state == "open":
            raise CircuitOpenError(f"circuit '{self.name}' is open")
        try:
            result = await (asyncio.wait_for(fn(), timeout_s) if timeout_s else fn())
        except Exception:
            self._failures += 1
            if self._failures >= self.fail_max or self.state == "half-open":
                self._opened_at = time.monotonic()
            raise
        self._failures = 0
        self._opened_at = None
        return result
