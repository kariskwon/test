"""FastAPI surface for the multi-agent quant recommendation system.

Endpoints
---------
POST /api/v1/recommendations  — run the swarm and return the ranked TOP-N
GET  /api/v1/recommendations  — return the most recent run (cached)
GET  /api/v1/agent-status     — per-agent execution status
GET  /api/v1/market-summary   — macro regime snapshot
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .config import DEFAULT_UNIVERSE, settings
from .graph import build_graph
from .schemas import (
    AgentStatus,
    AgentStatusResponse,
    MarketSummaryResponse,
    RecommendationRequest,
    RecommendationResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("quant")

app = FastAPI(
    title="Multi-Agent Quant Stock Recommender",
    description="Six collaborating AI agents ranking the highest short-term-upside US/KR stocks & ETFs.",
    version=__version__,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory cache of the latest pipeline run (single-process demo store).
_LAST_RUN: Dict[str, Any] = {
    "generated_at": None,
    "state": "idle",
    "result": None,
    "agent_status": {},
    "market_summary": {},
}
_RUN_LOCK = asyncio.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


async def _run_pipeline(tickers: List[str], horizon: int) -> Dict[str, Any]:
    graph = build_graph()
    initial = {
        "tickers": tickers,
        "horizon_days": horizon,
        "raw_data": {}, "technical": {}, "sentiment": {},
        "macro": {}, "risk": {}, "debate_logs": {}, "agent_status": {},
    }
    return await graph.ainvoke(initial)


@app.get("/", tags=["meta"])
async def root() -> Dict[str, Any]:
    return {
        "service": "multi-agent-quant",
        "version": __version__,
        "llm_enabled": settings.has_llm,
        "endpoints": [
            "POST /api/v1/recommendations",
            "GET /api/v1/recommendations",
            "GET /api/v1/agent-status",
            "GET /api/v1/market-summary",
        ],
    }


@app.post("/api/v1/recommendations", response_model=RecommendationResponse, tags=["recommendations"])
async def create_recommendations(req: RecommendationRequest) -> RecommendationResponse:
    """Run the full six-agent pipeline and return the ranked TOP-N list."""
    tickers = req.tickers or DEFAULT_UNIVERSE
    horizon = req.horizon_days or settings.horizon_days
    top_n = req.top_n or settings.top_n

    async with _RUN_LOCK:
        _LAST_RUN["state"] = "running"
        try:
            result = await _run_pipeline(tickers, horizon)
        except Exception as exc:  # noqa: BLE001
            _LAST_RUN["state"] = "error"
            logger.exception("Pipeline failed")
            raise HTTPException(status_code=500, detail=f"pipeline error: {exc}") from exc

        recs = result.get("recommendations", [])[:top_n]
        for i, r in enumerate(recs, start=1):
            r["rank"] = i

        _LAST_RUN.update(
            generated_at=_now(),
            state="completed",
            result=recs,
            agent_status=result.get("agent_status", {}),
            market_summary=result.get("market_summary", {}),
        )

    return RecommendationResponse(
        generated_at=_LAST_RUN["generated_at"],
        horizon_days=horizon,
        universe_size=len(tickers),
        count=len(recs),
        recommendations=recs,
    )


@app.get("/api/v1/recommendations", response_model=RecommendationResponse, tags=["recommendations"])
async def get_recommendations() -> RecommendationResponse:
    """Return the most recent recommendation run (404 if none yet)."""
    if not _LAST_RUN["result"]:
        raise HTTPException(status_code=404, detail="No run yet — POST to this endpoint first.")
    recs = _LAST_RUN["result"]
    return RecommendationResponse(
        generated_at=_LAST_RUN["generated_at"],
        horizon_days=recs[0]["horizon_days"] if recs else settings.horizon_days,
        universe_size=len(recs),
        count=len(recs),
        recommendations=recs,
    )


@app.get("/api/v1/agent-status", response_model=AgentStatusResponse, tags=["status"])
async def agent_status() -> AgentStatusResponse:
    """Per-agent execution status from the latest run."""
    order = [
        "DataCollectorAgent", "TechnicalIndicatorAgent", "SentimentSensingAgent",
        "MacroEconomicAgent", "RiskEvaluationAgent", "SynthesizerConsensusAgent",
    ]
    status_map = _LAST_RUN["agent_status"]
    agents = [
        AgentStatus(
            name=name,
            status=status_map.get(name, {}).get("status", "pending"),
            detail=status_map.get(name, {}).get("detail"),
            duration_ms=status_map.get(name, {}).get("duration_ms"),
        )
        for name in order
    ]
    return AgentStatusResponse(
        generated_at=_LAST_RUN["generated_at"],
        pipeline_state=_LAST_RUN["state"],
        agents=agents,
    )


@app.get("/api/v1/market-summary", response_model=MarketSummaryResponse, tags=["status"])
async def market_summary() -> MarketSummaryResponse:
    """Macro regime snapshot from the latest run."""
    s = _LAST_RUN["market_summary"]
    if not s:
        raise HTTPException(status_code=404, detail="No run yet — POST /api/v1/recommendations first.")
    commentary = (
        f"Market regime '{s.get('regime')}' with VIX {s.get('vix')}, "
        f"US10Y {s.get('us10y')}%, DXY {s.get('dxy')}. "
        f"Fear & Greed proxy at {s.get('fear_greed')}/100."
    )
    return MarketSummaryResponse(
        generated_at=_LAST_RUN["generated_at"],
        regime=s.get("regime", "unknown"),
        us10y=s.get("us10y"),
        dxy=s.get("dxy"),
        vix=s.get("vix"),
        fear_greed=s.get("fear_greed"),
        sector_momentum=s.get("sector_momentum", {}),
        commentary=commentary,
    )


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
