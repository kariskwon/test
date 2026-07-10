"""Agent 3 -- TechIndicator_ExpertAgent.

Computes the four indicator families a discretionary desk actually
watches together rather than in isolation:
  - RSI(14) + MACD histogram, with a genuine bullish-divergence detector
  - Bollinger Bands: bandwidth squeeze + upper-band-ride validation
  - Ichimoku: 전환선/기준선 golden cross + cloud-breakout confirmation
  - ATR(14) + a Keltner-channel breakout (volatility-adjusted momentum)

Each family contributes a 0-100 sub-score; the weighted sum is
`tech_score`. A human-readable `signal_log` is attached so the
synthesizer / API consumers can see *why* a stock scored the way it did.
"""
from __future__ import annotations

import logging
from typing import Dict

import numpy as np

from app.agents.base import agent_run
from app.agents.data_collector import CollectionResult
from app.models.schemas import TechSignal
from app.utils import indicators as ind

logger = logging.getLogger("krx_multi_agent.tech_indicator")

AGENT_NAME = "TechIndicator_ExpertAgent"

_W_RSI_MACD = 0.30
_W_BOLLINGER = 0.20
_W_ICHIMOKU = 0.30
_W_ATR_KELTNER = 0.20


def _rsi_macd_score(rsi_val: float, macd_hist_val: float, macd_hist_series, divergence: bool) -> tuple[float, list[str]]:
    log = []
    score = 50.0
    if 50 <= rsi_val <= 70:
        score += 20
        log.append(f"RSI {rsi_val:.1f}: 상승 모멘텀 구간")
    elif rsi_val > 70:
        score += 5
        log.append(f"RSI {rsi_val:.1f}: 과매수 근접, 조정 리스크")
    elif rsi_val < 30:
        score -= 10
        log.append(f"RSI {rsi_val:.1f}: 약세 구간")

    hist_prev = macd_hist_series.iloc[-2] if len(macd_hist_series) >= 2 else 0.0
    if macd_hist_val > 0 and macd_hist_val > hist_prev:
        score += 20
        log.append("MACD 히스토그램 양전환 및 확대: 추세 강화")
    elif macd_hist_val > 0:
        score += 10
        log.append("MACD 히스토그램 양수 유지")
    elif macd_hist_val < 0 and macd_hist_val > hist_prev:
        score += 5
        log.append("MACD 히스토그램 음수지만 반등 조짐")

    if divergence:
        score += 15
        log.append("RSI 강세 다이버전스 포착: 추세 반전 가능성")

    return float(np.clip(score, 0, 100)), log


def _bollinger_score(bandwidth_series, percent_b_series, squeeze: bool) -> tuple[float, bool, list[str]]:
    log = []
    score = 50.0
    percent_b = float(percent_b_series.iloc[-1]) if not percent_b_series.empty and np.isfinite(percent_b_series.iloc[-1]) else 0.5
    upper_ride = bool((percent_b_series.tail(3) >= 0.95).sum() >= 2)

    if squeeze:
        score += 20
        log.append("볼린저밴드 스퀴즈: 변동성 축소 후 확장 임박")
    if upper_ride:
        score += 25
        log.append("볼린저 상단밴드 라이딩: 강한 추세 지속 신호")
    elif percent_b > 0.8:
        score += 10
        log.append("볼린저 상단 근접: 상승 압력 우호적")
    elif percent_b < 0.2:
        score -= 10
        log.append("볼린저 하단 근접: 하방 압력")

    return float(np.clip(score, 0, 100)), upper_ride, log


def _ichimoku_score(golden_cross: bool, cloud_breakout: bool) -> tuple[float, list[str]]:
    log = []
    score = 40.0
    if golden_cross:
        score += 30
        log.append("일목균형표 전환선-기준선 골든크로스")
    if cloud_breakout:
        score += 30
        log.append("후행스팬 구름대 상향 돌파 확인")
    return float(np.clip(score, 0, 100)), log


def _atr_keltner_score(breakout: bool, atr_pct: float) -> tuple[float, list[str]]:
    log = []
    score = 50.0
    if breakout:
        score += 30
        log.append("켈트너 채널 상단 돌파: 변동성 동반 모멘텀 확인")
    if atr_pct > 5.0:
        score -= 10
        log.append(f"ATR {atr_pct:.1f}%: 과도한 변동성 주의")
    elif 1.5 <= atr_pct <= 4.0:
        score += 10
        log.append(f"ATR {atr_pct:.1f}%: 건전한 변동성 범위")
    return float(np.clip(score, 0, 100)), log


def analyze(collection: CollectionResult) -> Dict[str, TechSignal]:
    with agent_run(AGENT_NAME) as recorder:
        results: Dict[str, TechSignal] = {}
        skipped = 0
        for ticker, data in collection.tickers.items():
            ohlcv = data.ohlcv
            if len(ohlcv) < 30:
                skipped += 1
                continue
            close, high, low = ohlcv["close"], ohlcv["high"], ohlcv["low"]

            rsi_series = ind.rsi(close)
            macd_df = ind.macd(close)
            divergence = ind.detect_bullish_divergence(close, rsi_series)
            bb = ind.bollinger_bands(close)
            squeeze = ind.is_squeeze(bb["bb_bandwidth"])
            ichi = ind.ichimoku(high, low, close)
            ichi_sig = ind.ichimoku_signals(ichi, close)
            atr_series = ind.atr(high, low, close)
            kc = ind.keltner_channel(high, low, close)
            breakout = bool(close.iloc[-1] > kc["kc_upper"].iloc[-1]) if np.isfinite(kc["kc_upper"].iloc[-1]) else False
            atr_pct = float(atr_series.iloc[-1] / close.iloc[-1] * 100) if close.iloc[-1] else 0.0

            rsi_val = float(rsi_series.iloc[-1])
            macd_hist_val = float(macd_df["macd_hist"].iloc[-1])

            s1, log1 = _rsi_macd_score(rsi_val, macd_hist_val, macd_df["macd_hist"], divergence)
            s2, upper_ride, log2 = _bollinger_score(bb["bb_bandwidth"], bb["bb_percent_b"], squeeze)
            s3, log3 = _ichimoku_score(ichi_sig["golden_cross"], ichi_sig["cloud_breakout"])
            s4, log4 = _atr_keltner_score(breakout, atr_pct)

            tech_score = (
                _W_RSI_MACD * s1 + _W_BOLLINGER * s2 + _W_ICHIMOKU * s3 + _W_ATR_KELTNER * s4
            )

            results[ticker] = TechSignal(
                ticker=ticker,
                rsi_14=rsi_val,
                macd_hist=macd_hist_val,
                macd_bullish_divergence=divergence,
                bb_bandwidth=float(bb["bb_bandwidth"].iloc[-1]) if np.isfinite(bb["bb_bandwidth"].iloc[-1]) else 0.0,
                bb_squeeze=squeeze,
                bb_upper_ride=upper_ride,
                ichimoku_tenkan_kijun_golden_cross=ichi_sig["golden_cross"],
                ichimoku_cloud_breakout=ichi_sig["cloud_breakout"],
                atr_14=float(atr_series.iloc[-1]),
                keltner_breakout=breakout,
                tech_score=float(np.clip(tech_score, 0, 100)),
                signal_log=log1 + log2 + log3 + log4,
            )

        recorder.report(processed=len(results), degraded=skipped > 0, detail={"skipped_insufficient_history": skipped})
        return results
