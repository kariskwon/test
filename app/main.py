"""FastAPI application entrypoint.

Run with:  uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as krx_router
from app.scheduler import shutdown_scheduler, start_scheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("krx_multi_agent.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    start_scheduler()
    logger.info("KRX Top20 Multi-Agent service started")
    yield
    shutdown_scheduler()
    logger.info("KRX Top20 Multi-Agent service stopped")


app = FastAPI(
    title="KRX Top20 외국인 수급 멀티에이전트 시스템",
    description=(
        "외국인/기관 순매수 강도를 핵심 변수로, 6개 전문 에이전트(데이터수집·수급모멘텀·"
        "기술적분석·시장심리·리스크관리·수석합의)가 협업해 KOSPI/KOSDAQ 단기(1개월) "
        "상승 유망 TOP 20을 매일 08:30 KST에 산출합니다."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(krx_router)


@app.get("/", tags=["health"])
async def health() -> dict:
    return {"status": "ok", "service": "krx-top20-multi-agent"}
