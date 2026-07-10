"""Shared Tenacity retry policy for all outbound calls (pykrx / FDR / Naver).

Every external network call in this project goes through `with_retry`, which
gives us exponential backoff + jitter and structured logging on each retry,
without every service module re-implementing its own backoff loop.
"""
from __future__ import annotations

import logging
from typing import Callable, TypeVar

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
    before_sleep_log,
)

from app.config import get_settings

logger = logging.getLogger("krx_multi_agent.retry")

T = TypeVar("T")

def with_retry(fn: Callable[..., T]) -> Callable[..., T]:
    """Decorator applying the project-wide exponential-backoff retry policy.

    Retries on any Exception because upstream failure modes vary widely
    (HTTP 5xx, connection resets, KRX maintenance-window HTML instead of
    JSON, malformed rows) -- the caller is expected to fall back to the
    next data source once retries are exhausted, not to crash.
    """
    settings = get_settings()
    return retry(
        reraise=True,
        stop=stop_after_attempt(settings.retry_attempts),
        wait=wait_exponential_jitter(initial=settings.retry_backoff_base, max=20.0),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )(fn)
