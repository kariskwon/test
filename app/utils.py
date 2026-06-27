"""Shared utilities: exponential backoff + small numeric helpers."""
from __future__ import annotations

import asyncio
import functools
import logging
import math
import random
from typing import Awaitable, Callable, TypeVar

logger = logging.getLogger("quant")

T = TypeVar("T")


def async_retry(
    *,
    attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    """Decorator implementing exponential backoff with jitter for coroutines.

    Delays follow ``base_delay * 2**n`` (capped at ``max_delay``) with full
    jitter, the standard mitigation for API rate-limit (HTTP 429) responses.
    """

    def decorator(func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            last_exc: BaseException | None = None
            for n in range(attempts):
                try:
                    return await func(*args, **kwargs)
                except exceptions as exc:  # noqa: BLE001 - deliberate broad retry
                    last_exc = exc
                    if n == attempts - 1:
                        break
                    delay = min(max_delay, base_delay * (2 ** n))
                    delay = random.uniform(0, delay)  # full jitter
                    logger.warning(
                        "%s failed (attempt %d/%d): %s — retrying in %.1fs",
                        func.__name__, n + 1, attempts, exc, delay,
                    )
                    await asyncio.sleep(delay)
            assert last_exc is not None
            raise last_exc

        return wrapper

    return decorator


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into the inclusive ``[low, high]`` range."""
    if math.isnan(value):
        return low
    return max(low, min(high, value))


def scale_to_100(value: float, low: float, high: float) -> float:
    """Linearly map ``value`` from ``[low, high]`` onto a 0–100 score."""
    if high == low:
        return 50.0
    return clamp((value - low) / (high - low) * 100.0, 0.0, 100.0)


def safe_float(value, default: float = 0.0) -> float:
    """Coerce a possibly-NaN/None numeric into a plain float."""
    try:
        f = float(value)
        return default if math.isnan(f) or math.isinf(f) else round(f, 6)
    except (TypeError, ValueError):
        return default
