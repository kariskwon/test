"""Agent 6 -- ChiefConsensus_SynthesizerAgent.

Combines the four upstream agents' scores via AHP (Analytic Hierarchy
Process) weights -- 수급 35% / 기술 25% / 심리 15% / 리스크 25%, configured
in `app.config.Settings.ahp_weights` -- into one composite score per
ticker, then ranks and truncates to the daily Top 20.

Debate mechanism: whenever the four normalized sub-scores for a ticker
disagree by more than `debate_disagreement_threshold` points (default 30),
that is logged as a `DebateEntry` -- which agents disagreed, by how much,
and how it was resolved (a small composite-score haircut, on the
principle that unresolved conflicting signals warrant extra caution
rather than a naive average). The debate history is kept for
`/api/v1/krx/agent-debate`.
"""
from __future__ import annotations

import logging
from datetime import datetime
from threading import Lock
from typing import Dict, List

import numpy as np

from app.agents.base import agent_run
from app.agents.data_collector import CollectionResult
from app.config import get_settings
from app.models.schemas import (
    DebateEntry,
    FlowScore,
    RankedStock,
    RiskAssessment,
    SentimentReading,
    TechSignal,
    Top20Response,
)

logger = logging.getLogger("krx_multi_agent.synthesizer")

AGENT_NAME = "ChiefConsensus_SynthesizerAgent"


class DebateHistoryStore:
    """In-memory ring buffer of the most recent debate log, refreshed each
    pipeline run and exposed via `/api/v1/krx/agent-debate`."""

    def __init__(self, max_entries: int = 500) -> None:
        self._lock = Lock()
        self._entries: List[DebateEntry] = []
        self._as_of: datetime | None = None
        self._max_entries = max_entries

    def replace(self, entries: List[DebateEntry], as_of: datetime) -> None:
        with self._lock:
            self._entries = entries[-self._max_entries :]
            self._as_of = as_of

    def snapshot(self) -> tuple[List[DebateEntry], datetime | None]:
        with self._lock:
            return list(self._entries), self._as_of


debate_store = DebateHistoryStore()


def _sentiment_to_100(sentiment_index: float) -> float:
    return float(np.clip((sentiment_index + 1.0) / 2.0 * 100.0, 0, 100))


def _resolve_debate(ticker: str, sub_scores: Dict[str, float], spread: float, threshold: float, penalty: float) -> DebateEntry:
    weakest = min(sub_scores, key=sub_scores.get)
    strongest = max(sub_scores, key=sub_scores.get)
    resolution = (
        f"'{strongest}' 점수({sub_scores[strongest]:.1f})와 '{weakest}' 점수({sub_scores[weakest]:.1f})가 "
        f"{spread:.1f}점 이상 괴리(임계값 {threshold:.0f}) -> 리스크 관리 우선 원칙에 따라 "
        f"합성 점수에 {penalty:.0%} 페널티를 적용하고 사람 검토 대상으로 플래그."
    )
    return DebateEntry(
        ticker=ticker,
        topic=f"{strongest} vs {weakest} 신호 불일치",
        positions=sub_scores,
        disagreement_spread=spread,
        resolution=resolution,
        penalty_applied=penalty,
    )


def _key_signals(tech: TechSignal, flow: FlowScore, sentiment: SentimentReading) -> List[str]:
    signals = list(tech.signal_log[:2])
    if flow.foreign_roc_10d > 20:
        signals.append(f"외국인 순매수 모멘텀 +{flow.foreign_roc_10d:.1f}%")
    if flow.foreign_buy_to_mcap_ratio > 0.5:
        signals.append(f"시총 대비 외국인 매집강도 {flow.foreign_buy_to_mcap_ratio:.2f}%")
    signals.append(f"투자심리: {sentiment.fear_greed_stage}")
    return signals[:5]


def synthesize(
    collection: CollectionResult,
    flow_scores: Dict[str, FlowScore],
    tech_signals: Dict[str, TechSignal],
    sentiments: Dict[str, SentimentReading],
    risks: Dict[str, RiskAssessment],
) -> Top20Response:
    settings = get_settings()
    weights = settings.ahp_weights

    with agent_run(AGENT_NAME) as recorder:
        common_tickers = (
            set(flow_scores) & set(tech_signals) & set(sentiments) & set(risks) & set(collection.tickers)
        )

        ranked: List[RankedStock] = []
        debates: List[DebateEntry] = []

        for ticker in common_tickers:
            flow, tech, sent, risk = flow_scores[ticker], tech_signals[ticker], sentiments[ticker], risks[ticker]
            data = collection.tickers[ticker]

            sub_scores = {
                "flow": flow.flow_score,
                "tech": tech.tech_score,
                "sentiment": _sentiment_to_100(sent.sentiment_index),
                "risk": risk.risk_score,
            }
            composite = (
                weights["flow"] * sub_scores["flow"]
                + weights["tech"] * sub_scores["tech"]
                + weights["sentiment"] * sub_scores["sentiment"]
                + weights["risk"] * sub_scores["risk"]
            )

            spread = max(sub_scores.values()) - min(sub_scores.values())
            had_debate = spread >= settings.debate_disagreement_threshold
            if had_debate:
                entry = _resolve_debate(
                    ticker, sub_scores, spread, settings.debate_disagreement_threshold, settings.debate_conflict_penalty
                )
                debates.append(entry)
                composite *= 1.0 - settings.debate_conflict_penalty

            close_price = float(data.ohlcv["close"].iloc[-1]) if not data.ohlcv.empty else 0.0

            ranked.append(
                RankedStock(
                    rank=0,  # assigned after sort
                    ticker=ticker,
                    name=data.name,
                    market=data.market,
                    close_price=close_price,
                    composite_score=float(np.clip(composite, 0, 100)),
                    flow_score=flow.flow_score,
                    tech_score=tech.tech_score,
                    sentiment_score=sub_scores["sentiment"],
                    risk_score=risk.risk_score,
                    entry_price=risk.entry_price,
                    stop_loss_price=risk.stop_loss_price,
                    target_price=risk.target_price,
                    risk_reward_ratio=risk.risk_reward_ratio,
                    kelly_weight=risk.kelly_weight,
                    fear_greed_stage=sent.fear_greed_stage,
                    key_signals=_key_signals(tech, flow, sent),
                    had_debate=had_debate,
                )
            )

        ranked.sort(key=lambda r: r.composite_score, reverse=True)
        top = ranked[: settings.top_n]
        for i, r in enumerate(top, start=1):
            r.rank = i

        as_of = datetime.utcnow()
        debate_store.replace(debates, as_of)

        response = Top20Response(
            as_of=as_of,
            publish_time_kst=f"{settings.publish_hour_kst:02d}:{settings.publish_minute_kst:02d} KST",
            universe_scanned=len(collection.tickers),
            data_source_summary=collection.source_summary,
            ahp_weights=weights,
            results=top,
        )

        recorder.report(
            processed=len(top),
            detail={
                "candidates_evaluated": len(common_tickers),
                "debates_triggered": len(debates),
            },
        )
        return response
