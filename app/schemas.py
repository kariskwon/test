"""Pydantic response models for the REST API."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DebateLog(BaseModel):
    agent: str = Field(..., description="Name of the agent voicing the opinion.")
    stance: str = Field(..., description="bullish | neutral | bearish")
    score: float = Field(..., description="Agent's normalised 0–100 sub-score.")
    opinion: str = Field(..., description="Human-readable rationale.")


class Recommendation(BaseModel):
    rank: int
    ticker: str
    name: Optional[str] = None
    market: str = Field(..., description="US or KR")
    horizon_days: int
    consensus_score: float = Field(..., description="Final MCDA score, 0–100.")
    probability_up: float = Field(..., description="Modelled probability of a rise (0–1).")

    current_price: float
    target_price: float
    stop_loss: float
    expected_return_pct: float
    suggested_weight_pct: float = Field(..., description="Kelly-derived position size, %.")

    agent_scores: Dict[str, float] = Field(default_factory=dict)
    indicators: Dict[str, Any] = Field(default_factory=dict)
    debate_logs: List[DebateLog] = Field(default_factory=list)


class RecommendationRequest(BaseModel):
    tickers: Optional[List[str]] = Field(
        default=None, description="Override the default candidate universe."
    )
    horizon_days: Optional[int] = Field(
        default=None, description="Forecast horizon in trading days (default ~21)."
    )
    top_n: Optional[int] = Field(default=None, description="Number of names to return.")


class RecommendationResponse(BaseModel):
    generated_at: str
    horizon_days: int
    universe_size: int
    count: int
    recommendations: List[Recommendation]


class AgentStatus(BaseModel):
    name: str
    status: str
    detail: Optional[str] = None
    duration_ms: Optional[float] = None


class AgentStatusResponse(BaseModel):
    generated_at: Optional[str] = None
    pipeline_state: str
    agents: List[AgentStatus]


class MarketSummaryResponse(BaseModel):
    generated_at: Optional[str] = None
    regime: str
    us10y: Optional[float] = None
    dxy: Optional[float] = None
    vix: Optional[float] = None
    fear_greed: Optional[float] = None
    sector_momentum: Dict[str, float] = Field(default_factory=dict)
    commentary: str = ""
