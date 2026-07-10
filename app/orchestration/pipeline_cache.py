"""Caches the latest completed pipeline run and prevents overlapping runs.

The `/api/v1/krx/top20` endpoint serves this cache (triggering a fresh run
only if the cache is empty or older than `stale_after_seconds`), while the
08:30 KST scheduler always forces a fresh run and updates the cache for
the rest of the day.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Optional

from app.models.schemas import AgentStatus, Top20Response
from app.orchestration.graph import run_pipeline

logger = logging.getLogger("krx_multi_agent.pipeline_cache")


class PipelineCache:
    def __init__(self, stale_after_seconds: int = 900) -> None:
        self._lock = asyncio.Lock()
        self._result: Optional[Top20Response] = None
        self._last_run_at: Optional[datetime] = None
        self._status: AgentStatus = AgentStatus.IDLE
        self._stale_after = timedelta(seconds=stale_after_seconds)

    @property
    def status(self) -> AgentStatus:
        return self._status

    @property
    def last_run_at(self) -> Optional[datetime]:
        return self._last_run_at

    def _is_stale(self) -> bool:
        if self._result is None or self._last_run_at is None:
            return True
        return datetime.utcnow() - self._last_run_at > self._stale_after

    async def get_or_run(self, force: bool = False) -> Top20Response:
        if not force and not self._is_stale():
            return self._result  # type: ignore[return-value]
        return await self.run_now()

    async def run_now(self) -> Top20Response:
        async with self._lock:
            # Re-check after acquiring the lock: another caller may have just refreshed it.
            if self._result is not None and self._last_run_at is not None and not self._is_stale():
                return self._result
            self._status = AgentStatus.RUNNING
            try:
                result = await run_pipeline()
                self._result = result
                self._last_run_at = datetime.utcnow()
                self._status = AgentStatus.SUCCESS
                return result
            except Exception:
                self._status = AgentStatus.FAILED
                logger.exception("Pipeline run failed")
                raise

    def peek(self) -> Optional[Top20Response]:
        return self._result


pipeline_cache = PipelineCache()
