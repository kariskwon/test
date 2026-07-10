"""FastAPI routes for the KRX Top20 multi-agent service."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query

from app.agents.base import registry as agent_registry
from app.agents.synthesizer import debate_store
from app.models.schemas import (
    AgentDebateResponse,
    AgentsStatusResponse,
    AgentStatus,
    Top20Response,
)
from app.orchestration.pipeline_cache import pipeline_cache
from app.scheduler import next_run_time_str

logger = logging.getLogger("krx_multi_agent.api")

router = APIRouter(prefix="/api/v1/krx", tags=["krx"])


@router.get("/top20", response_model=Top20Response, summary="단기(1개월) 상승 유망 TOP 20")
async def get_top20(refresh: bool = Query(False, description="true면 캐시를 무시하고 즉시 재계산")) -> Top20Response:
    try:
        return await pipeline_cache.get_or_run(force=refresh)
    except Exception as exc:
        logger.exception("Failed to produce Top20 list")
        raise HTTPException(status_code=502, detail=f"파이프라인 실행 실패: {exc}") from exc


@router.get("/agents/status", response_model=AgentsStatusResponse, summary="6개 에이전트 실시간 상태")
async def get_agents_status() -> AgentsStatusResponse:
    agents = agent_registry.snapshot()
    statuses = {a.status for a in agents}
    if not agents:
        pipeline_status = AgentStatus.IDLE
    elif AgentStatus.FAILED in statuses:
        pipeline_status = AgentStatus.FAILED
    elif AgentStatus.RUNNING in statuses:
        pipeline_status = AgentStatus.RUNNING
    elif AgentStatus.DEGRADED in statuses:
        pipeline_status = AgentStatus.DEGRADED
    else:
        pipeline_status = AgentStatus.SUCCESS

    return AgentsStatusResponse(
        pipeline_status=pipeline_status,
        last_full_run=pipeline_cache.last_run_at,
        next_scheduled_run_kst=next_run_time_str(),
        agents=agents,
    )


@router.get("/agent-debate", response_model=AgentDebateResponse, summary="에이전트간 의견 불일치 및 조율 로그")
async def get_agent_debate(ticker: str | None = Query(None, description="특정 종목코드로 필터")) -> AgentDebateResponse:
    entries, as_of = debate_store.snapshot()
    if ticker:
        entries = [e for e in entries if e.ticker == ticker]
    return AgentDebateResponse(as_of=as_of, total_debates=len(entries), debates=entries)


@router.post("/run", response_model=Top20Response, summary="파이프라인 수동 즉시 실행 (관리자/디버그용)")
async def trigger_run() -> Top20Response:
    try:
        return await pipeline_cache.run_now()
    except Exception as exc:
        logger.exception("Manual pipeline trigger failed")
        raise HTTPException(status_code=502, detail=f"파이프라인 실행 실패: {exc}") from exc
