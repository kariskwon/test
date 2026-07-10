"""Pydantic response/state models shared across agents and the API layer."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DataSource(str, Enum):
    PYKRX = "pykrx"
    FDR = "finance_datareader"
    NAVER = "naver_finance"
    SYNTHETIC = "synthetic_fallback"


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    SUCCESS = "success"
    DEGRADED = "degraded"   # ran, but fell back to a lower-quality data source
    FAILED = "failed"


class DataValidationReport(BaseModel):
    ticker: str
    rows_collected: int
    null_ratio: float
    stale: bool
    source: DataSource
    warnings: List[str] = Field(default_factory=list)


class FlowScore(BaseModel):
    ticker: str
    foreign_net_5d: float
    foreign_net_10d: float
    foreign_net_20d: float
    foreign_roc_10d: float = Field(..., description="5일 대비 10일 누적 순매수 변화율(%)")
    foreign_velocity: float = Field(..., description="누적 순매수 가속도 (2차 차분)")
    inst_net_5d: float
    inst_net_10d: float
    inst_net_20d: float
    foreign_buy_to_mcap_ratio: float = Field(..., description="시총 대비 외국인 매수대금 비율(%)")
    concentration_vector: List[float] = Field(
        default_factory=list, description="[연속매수일수, 가속도, 매수집중도] 정규화 벡터"
    )
    flow_score: float = Field(..., ge=0, le=100)


class TechSignal(BaseModel):
    ticker: str
    rsi_14: float
    macd_hist: float
    macd_bullish_divergence: bool
    bb_bandwidth: float
    bb_squeeze: bool
    bb_upper_ride: bool
    ichimoku_tenkan_kijun_golden_cross: bool
    ichimoku_cloud_breakout: bool
    atr_14: float
    keltner_breakout: bool
    tech_score: float = Field(..., ge=0, le=100)
    signal_log: List[str] = Field(default_factory=list)


class SentimentReading(BaseModel):
    ticker: str
    naver_board_activity: float = Field(..., description="토론방 게시글 활동 지수 (0~100, 정규화)")
    news_sentiment: float = Field(..., ge=-1.0, le=1.0)
    youtube_trend_score: float = Field(..., ge=0, le=100)
    credit_balance_growth_rate: float = Field(..., description="신용융자 잔고 증가율(%)")
    credit_overheat: bool
    sentiment_index: float = Field(..., ge=-1.0, le=1.0)
    fear_greed_stage: str


class RiskAssessment(BaseModel):
    ticker: str
    beta_vs_kospi: float
    monthly_var_95: float = Field(..., description="1개월 기대 VaR (95%, 음수=손실률)")
    expected_return_monthly: float
    volatility_annual: float
    kelly_weight: float = Field(..., description="켈리 공식 기반 권장 비중 (cap 적용)")
    atr_14: float
    entry_price: float
    stop_loss_price: float
    target_price: float
    risk_reward_ratio: float
    risk_score: float = Field(..., ge=0, le=100, description="100=저위험/우호적, 0=고위험")


class DebateEntry(BaseModel):
    ticker: str
    topic: str
    positions: Dict[str, float] = Field(..., description="에이전트별 점수 스냅샷")
    disagreement_spread: float
    resolution: str
    penalty_applied: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class RankedStock(BaseModel):
    rank: int
    ticker: str
    name: str
    market: str
    close_price: float
    composite_score: float = Field(..., ge=0, le=100)
    flow_score: float
    tech_score: float
    sentiment_score: float
    risk_score: float
    entry_price: float
    stop_loss_price: float
    target_price: float
    risk_reward_ratio: float
    kelly_weight: float
    fear_greed_stage: str
    key_signals: List[str] = Field(default_factory=list)
    had_debate: bool = False


class Top20Response(BaseModel):
    as_of: datetime
    publish_time_kst: str
    universe_scanned: int
    data_source_summary: Dict[str, int]
    ahp_weights: Dict[str, float]
    results: List[RankedStock]


class AgentStatusInfo(BaseModel):
    name: str
    status: AgentStatus
    last_run_started: Optional[datetime] = None
    last_run_finished: Optional[datetime] = None
    duration_ms: Optional[float] = None
    processed_count: int = 0
    error_count: int = 0
    last_error: Optional[str] = None
    detail: Dict[str, Any] = Field(default_factory=dict)


class AgentsStatusResponse(BaseModel):
    pipeline_status: AgentStatus
    last_full_run: Optional[datetime] = None
    next_scheduled_run_kst: Optional[str] = None
    agents: List[AgentStatusInfo]


class AgentDebateResponse(BaseModel):
    as_of: Optional[datetime] = None
    total_debates: int
    debates: List[DebateEntry]
