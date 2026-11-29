"""
A shared Groq token budget, one per Groq MODEL (Groq limits tokens per minute per model, not per key).

llm-service (answers, request analysis) and memory-service (summaries, facts) share the same buckets through one Redis
(GROQ_BUDGET_REDIS_URL, keys `groq:budget:<model>:*`). The two services keep identical copies of this module.

  * After every Groq response the REAL numbers are stored: `x-ratelimit-remaining-tokens` and `x-ratelimit-reset-tokens`
    (key TTL = the reset time).
  * Groq's headers are the source of truth: x-ratelimit-remaining-tokens, x-ratelimit-reset-tokens
  and retry-after are stored
    per model after every call, a 429 included (key TTL = the reset). A wait is Groq's own reset time.
  * Before every call the caller asks `acquire(model, estimate, purpose)`: 0.0 = granted (the
  estimate is claimed), else the
    seconds until it would fit. Only where no header is known yet, a sliding 60 s window of our own
    claims is checked against
    GROQ_TPM_LIMIT. The estimate is input + min(max_tokens, GROQ_OUTPUT_ESTIMATE_TOKENS): Groq does not count the whole
    max_tokens, and the claim is settled to the real usage afterwards.
  * No fixed hold-back: priority is by behaviour (answers do not wait behind background work,
  analysis is skipped instead of
    blocking, memory jobs run whenever budget exists and retry later otherwise).
Redis trouble never blocks a call: it falls back to the in-process window.
"""

import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from prometheus_client import Counter, Gauge

PREFIX = "groq:budget:"
ANSWER = "answer"
BUDGET_REMAINING = Gauge(
    "groq_budget_remaining",
    "Groq tokens left in the current minute, from the last response headers",
    ["model"],
)
ANALYSIS_SKIPPED = Counter(
    "groq_analysis_skipped_total",
    "Request analyses skipped so they do not eat the answer reserve",
)
BUDGET_WAITS = Counter(
    "groq_budget_waits_total",
    "Calls that found a Groq model's budget short",
    ["purpose"],
)

_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")


def parse_reset_seconds(value: Any) -> float | None:
    """Groq's reset header ("7.66s", "1m30.5s", "120ms" or a bare number) in seconds; None when it cannot be read."""
    if value is None:
        return None
    text = str(value).strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    parts = _DURATION.findall(text)
    if not parts:
        return None
    unit = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(n) * unit[u] for n, u in parts)


def read_headers(headers: Any) -> tuple[int, float] | None:
    """(remaining tokens, reset seconds) from a response's headers, else None."""
    try:
        remaining = headers.get("x-ratelimit-remaining-tokens")
        reset = parse_reset_seconds(headers.get("x-ratelimit-reset-tokens"))
        if remaining is None or reset is None:
            return None
        return int(float(str(remaining))), reset
    except (AttributeError, TypeError, ValueError):
        return None


class GroqBudget:
    def __init__(
        self,
        redis: Any = None,
        *,
        tpm_limit: int = 8000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.redis = redis
        self.tpm_limit = tpm_limit
        self.output_estimate = 600  # GROQ_OUTPUT_ESTIMATE_TOKENS
        self._now = clock
        self._window: dict[str, list[tuple[float, int]]] = (
            {}
        )  # in-process copy when Redis is unavailable

    # --- from the provider -------------------------------------------------------------------------------------------
    async def record(self, model: str, remaining: int, reset_s: float) -> None:
        BUDGET_REMAINING.labels(model=model).set(remaining)
        if self.redis is None:
            return
        try:
            await self.redis.set(
                f"{PREFIX}{model}:remaining",
                max(0, remaining),
                ex=max(1, int(reset_s + 0.999)),
            )
        except Exception:  # noqa: BLE001
            pass

    async def record_headers(self, model: str, headers: Any) -> bool:
        retry = None
        try:
            retry = parse_reset_seconds(headers.get("retry-after"))
        except (AttributeError, TypeError):
            retry = None
        if (
            retry and self.redis is not None
        ):  # a 429 said when to come back: nothing is sent to this model before that
            try:
                await self.redis.set(
                    f"{PREFIX}{model}:retry", 1, ex=max(1, int(retry + 0.999))
                )
            except Exception:  # noqa: BLE001
                pass
        got = read_headers(headers)
        if got is None:
            return retry is not None
        await self.record(model, got[0], got[1])
        return True

    async def record_error(self, model: str, exc: Exception) -> None:
        """A 429 carries the same headers: after it the bucket is known to be (nearly) empty."""
        headers = getattr(getattr(exc, "response", None), "headers", None)
        if headers is not None:
            await self.record_headers(model, headers)

    async def settle(self, model: str, estimate: int, actual: int) -> None:
        """Give back (or take) the difference between what was claimed and what the call really
        used (no headers case)."""
        if self.redis is None or estimate == actual:
            return
        try:
            if await self.redis.exists(f"{PREFIX}{model}:remaining"):
                await self.redis.incrby(f"{PREFIX}{model}:remaining", estimate - actual)
        except Exception:  # noqa: BLE001
            pass

    async def settle_window(self, model: str, estimate: int, actual: int) -> None:
        """A finished call used `actual` tokens, not the `estimate` it claimed (prompt +
        max_tokens): shrink its claim in the
        sliding window so it stops blocking the next message for a minute."""
        if estimate == actual:
            return
        if self.redis is not None:
            try:
                key = f"{PREFIX}{model}:win"
                for member, score in reversed(
                    await self.redis.zrange(key, 0, -1, withscores=True)
                ):
                    text = member.decode() if isinstance(member, bytes) else member
                    ident, tokens = text.split(":")[0], int(text.split(":")[1])
                    if tokens == estimate:
                        await self.redis.zrem(key, text)
                        await self.redis.zadd(key, {f"{ident}:{max(actual, 0)}": score})
                        return
                return
            except Exception:  # noqa: BLE001
                pass
        window = self._window.get(model, [])
        for i in range(len(window) - 1, -1, -1):
            if window[i][1] == estimate:
                window[i] = (window[i][0], max(actual, 0))
                return

    async def available(self, model: str, purpose: str = ANSWER) -> int | None:
        """Tokens this purpose could claim right now (None when there is no ceiling to measure against)."""
        known = await self.known_remaining(model)
        if known is not None:
            return known[0]
        if self.tpm_limit <= 0:
            return None
        entries = await self._load_window(model, self._now())
        return self.tpm_limit - sum(t for _, t in entries)

    # --- before a call -----------------------------------------------------------------------------------------------
    async def known_remaining(self, model: str) -> tuple[int, float] | None:
        """(tokens left, seconds until reset) while the last response's headers are still current."""
        if self.redis is None:
            return None
        try:
            key = f"{PREFIX}{model}:remaining"
            raw = await self.redis.get(key)
            if raw is None:
                return None
            ttl = await self.redis.ttl(key)
            return int(raw), float(ttl if ttl and ttl > 0 else 1)
        except Exception:  # noqa: BLE001
            return None

    async def acquire(self, model: str, estimate: int, purpose: str = ANSWER) -> float:
        """0.0 = granted and claimed; else the seconds until `estimate` tokens would fit for this purpose."""
        wait_retry = await self._retry_after(model)
        if wait_retry > 0:
            BUDGET_WAITS.labels(purpose=purpose).inc()
            return wait_retry
        known = await self.known_remaining(model)
        if known is not None:
            left, reset = known
            if estimate <= left:
                try:
                    await self.redis.decrby(f"{PREFIX}{model}:remaining", estimate)
                    BUDGET_REMAINING.labels(model=model).set(left - estimate)
                except Exception:  # noqa: BLE001
                    pass
                return 0.0
            BUDGET_WAITS.labels(purpose=purpose).inc()
            return max(reset, 0.1)
        wait = await self._window_acquire(model, estimate)
        if wait > 0:
            BUDGET_WAITS.labels(purpose=purpose).inc()
        return wait

    async def _retry_after(self, model: str) -> float:
        """Seconds left of a retry-after Groq sent for this model (0.0 when none)."""
        if self.redis is None:
            return 0.0
        try:
            key = f"{PREFIX}{model}:retry"
            if not await self.redis.exists(key):
                return 0.0
            ttl = await self.redis.ttl(key)
            return float(ttl) if ttl and ttl > 0 else 0.0
        except Exception:  # noqa: BLE001
            return 0.0

    async def _window_acquire(self, model: str, estimate: int) -> float:
        if self.tpm_limit <= 0:
            return 0.0  # no ceiling configured
        now = self._now()
        limit = self.tpm_limit
        entries = await self._load_window(model, now)
        used = sum(t for _, t in entries)
        if used + estimate <= limit or not entries:
            await self._store_claim(model, now, estimate)
            return 0.0
        # wait until enough of the oldest claims age out of the 60 s window
        need = used + estimate - limit
        freed = 0
        for ts, tokens in sorted(entries):
            freed += tokens
            if freed >= need:
                return max(ts + 60.0 - now, 0.1)
        return 60.0

    async def _load_window(self, model: str, now: float) -> list[tuple[float, int]]:
        if self.redis is not None:
            try:
                key = f"{PREFIX}{model}:win"
                await self.redis.zremrangebyscore(key, 0, now - 60.0)
                members = await self.redis.zrange(key, 0, -1, withscores=True)
                out = []
                for member, score in members:
                    text = member.decode() if isinstance(member, bytes) else member
                    out.append((float(score), int(text.split(":")[1])))
                return out
            except Exception:  # noqa: BLE001
                pass
        window = [(t, n) for t, n in self._window.get(model, []) if t > now - 60.0]
        self._window[model] = window
        return list(window)

    async def _store_claim(self, model: str, now: float, tokens: int) -> None:
        if self.redis is not None:
            try:
                key = f"{PREFIX}{model}:win"
                await self.redis.zadd(key, {f"{uuid.uuid4().hex[:8]}:{tokens}": now})
                await self.redis.expire(key, 90)
                return
            except Exception:  # noqa: BLE001
                pass
        self._window.setdefault(model, []).append((now, tokens))


def estimate_tokens(
    input_tokens: int, max_tokens: int, output_estimate: int = 600
) -> int:
    """What a call is expected to count: its input plus a realistic output, never the whole max_tokens."""
    return input_tokens + max(0, min(max_tokens, output_estimate))


def budget_from_settings(redis_url: str, tpm_limit: int) -> GroqBudget:
    """A budget on the shared Redis; with no Redis reachable it still works from its in-process window."""
    redis = None
    try:
        import redis.asyncio as aioredis

        redis = (
            aioredis.from_url(
                redis_url,
                decode_responses=False,
                socket_timeout=0.5,
                socket_connect_timeout=0.5,
            )
            if redis_url
            else None
        )
    except Exception:  # noqa: BLE001
        redis = None
    return GroqBudget(redis, tpm_limit=tpm_limit)


class GroqBudgetDeferred(Exception):
    """Groq's budget (or a 429) says wait: re-queue the job after `wait_s` seconds. Not a failure,
    it uses no attempt."""

    def __init__(self, wait_s: float, model: str = "") -> None:
        super().__init__(
            f"Groq budget for {model or 'the model'} is short for {wait_s:.1f}s; deferred"
        )
        self.wait_s = wait_s


MEMORY_JOBS_DEFERRED = Counter(
    "memory_jobs_deferred_total",
    "Memory jobs re-queued because Groq was busy",
    ["type"],
)
MEMORY_JOBS_SUCCEEDED = Counter(
    "memory_jobs_succeeded_total", "Memory jobs that ran to the end", ["type"]
)
MEMORY_JOB_EMPTY_OUTPUT = Counter(
    "memory_job_empty_output_total",
    "Memory LLM jobs whose first answer was empty (retried once with a doubled cap)",
    ["type"],
)
MEMORY_JOBS_DROPPED = Counter(
    "memory_jobs_dropped_total",
    "Memory jobs dropped after MEMORY_JOB_MAX_AGE_MIN of deferrals",
    ["type"],
)

_BUDGET: "GroqBudget | None" = None


def get_budget() -> GroqBudget:
    """The process-wide budget, built from settings on first use."""
    global _BUDGET
    if _BUDGET is None:
        from app.core.config import settings

        _BUDGET = budget_from_settings(
            settings.GROQ_BUDGET_REDIS_URL, settings.GROQ_TPM_LIMIT
        )
        _BUDGET.output_estimate = settings.GROQ_OUTPUT_ESTIMATE_TOKENS
    return _BUDGET
