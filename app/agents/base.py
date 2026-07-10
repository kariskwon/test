"""Shared agent telemetry registry.

Every agent reports into this in-memory registry via the `agent_run`
context manager so `/api/v1/krx/agents/status` reflects live pipeline
health without each agent hand-rolling its own bookkeeping.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import datetime
from threading import Lock
from typing import Dict, Iterator

from app.models.schemas import AgentStatus, AgentStatusInfo


class _RunRecorder:
    """Mutable box an agent uses to report its own outcome before the
    `agent_run` context manager exits and writes the final status."""

    def __init__(self) -> None:
        self.processed = 0
        self.detail: dict = {}
        self.degraded = False

    def report(self, *, processed: int = 0, detail: dict | None = None, degraded: bool = False) -> None:
        self.processed = processed
        self.detail = detail or {}
        self.degraded = degraded


class AgentRegistry:
    def __init__(self) -> None:
        self._lock = Lock()
        self._agents: Dict[str, AgentStatusInfo] = {}

    def _ensure(self, name: str) -> AgentStatusInfo:
        if name not in self._agents:
            self._agents[name] = AgentStatusInfo(name=name, status=AgentStatus.IDLE)
        return self._agents[name]

    def start(self, name: str) -> None:
        with self._lock:
            info = self._ensure(name)
            info.status = AgentStatus.RUNNING
            info.last_run_started = datetime.utcnow()

    def finish(
        self,
        name: str,
        *,
        status: AgentStatus,
        processed: int,
        error: str | None,
        duration_ms: float,
        detail: dict,
    ) -> None:
        with self._lock:
            info = self._ensure(name)
            info.status = status
            info.last_run_finished = datetime.utcnow()
            info.duration_ms = duration_ms
            info.processed_count = processed
            info.detail = detail
            if error:
                info.error_count += 1
                info.last_error = error

    def snapshot(self) -> list[AgentStatusInfo]:
        with self._lock:
            return [info.model_copy(deep=True) for info in self._agents.values()]

    def get(self, name: str) -> AgentStatusInfo:
        with self._lock:
            return self._ensure(name).model_copy(deep=True)


registry = AgentRegistry()


@contextmanager
def agent_run(name: str) -> Iterator[_RunRecorder]:
    registry.start(name)
    started = time.perf_counter()
    recorder = _RunRecorder()
    error: str | None = None
    status = AgentStatus.SUCCESS
    try:
        yield recorder
    except Exception as exc:  # noqa: BLE001 - recorded then re-raised for the caller
        status = AgentStatus.FAILED
        error = str(exc)
        raise
    finally:
        if error is None and recorder.degraded:
            status = AgentStatus.DEGRADED
        duration_ms = (time.perf_counter() - started) * 1000
        registry.finish(
            name,
            status=status,
            processed=recorder.processed,
            error=error,
            duration_ms=duration_ms,
            detail=recorder.detail,
        )
