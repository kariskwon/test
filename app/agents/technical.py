"""Agent 2 — TechnicalIndicatorAgent.

Computes a battery of professional indicators (RSI, MACD divergence/histogram,
Bollinger squeeze/%B, Ichimoku Cloud, ATR/Keltner, Slow Stochastic, Volume
Profile) and reduces them to per-indicator match scores plus a blended 0–100
technical score and a discrete signal vector.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict

import numpy as np
import pandas as pd

from .. import indicators as ind
from ..state import QuantState
from ..utils import safe_float, scale_to_100

logger = logging.getLogger("quant")

AGENT = "TechnicalIndicatorAgent"


def _analyse(df: pd.DataFrame) -> Dict:
    close = df["Close"]
    price = float(close.iloc[-1])

    rsi = ind.rsi(df)
    macd = ind.macd(df)
    bb = ind.bollinger(df)
    atr = ind.atr(df)
    kc = ind.keltner(df)
    stoch = ind.stochastic(df)
    cloud = ind.ichimoku(df)
    vp = ind.volume_profile(df)

    last = lambda s: safe_float(s.iloc[-1]) if len(s) else 0.0  # noqa: E731

    rsi_v = last(rsi)
    macd_v, sig_v, hist_v = last(macd["macd"]), last(macd["signal"]), last(macd["histogram"])
    pct_b = last(bb["bb_pct_b"])
    bb_width = last(bb["bb_width"])
    # Squeeze: Bollinger bands inside Keltner channels (low volatility coiling).
    squeeze = bool(last(bb["bb_upper"]) < last(kc["kc_upper"]) and last(bb["bb_lower"]) > last(kc["kc_lower"]))
    stoch_k, stoch_d = last(stoch["stoch_k"]), last(stoch["stoch_d"])
    tenkan, kijun = last(cloud["tenkan"]), last(cloud["kijun"])
    span_a, span_b = last(cloud["span_a"]), last(cloud["span_b"])
    atr_v = last(atr)
    atr_pct = atr_v / price if price else 0.0

    # ── Per-indicator scores (0–100, higher = more bullish) ──────────
    # RSI: reward momentum out of oversold, penalise overbought extremes.
    rsi_score = 100 - abs(rsi_v - 55) * 2 if rsi_v <= 70 else max(0, 100 - (rsi_v - 50) * 2.5)
    macd_score = scale_to_100(hist_v, -price * 0.01, price * 0.01)
    macd_cross = macd_v > sig_v
    bb_score = scale_to_100(pct_b, 0.0, 1.0)  # near upper band → strength
    squeeze_bonus = 10 if squeeze else 0
    stoch_score = scale_to_100(stoch_k, 20, 90) if stoch_k > stoch_d else scale_to_100(stoch_k, 0, 70)
    above_cloud = price > max(span_a, span_b)
    cloud_score = 80 if above_cloud else (30 if price < min(span_a, span_b) else 55)
    tk_cross = tenkan > kijun
    vp_score = scale_to_100(vp["buy_pressure"], -0.6, 0.6)

    weights = {
        "rsi": 0.18, "macd": 0.22, "bollinger": 0.12,
        "ichimoku": 0.18, "stochastic": 0.12, "volume_profile": 0.18,
    }
    technical_score = (
        weights["rsi"] * max(0.0, min(100.0, rsi_score))
        + weights["macd"] * macd_score
        + weights["bollinger"] * min(100.0, bb_score + squeeze_bonus)
        + weights["ichimoku"] * (cloud_score + (8 if tk_cross else 0))
        + weights["stochastic"] * stoch_score
        + weights["volume_profile"] * vp_score
    )
    technical_score = float(np.clip(technical_score, 0, 100))

    bullish_signals = sum([macd_cross, above_cloud, tk_cross, pct_b > 0.5, vp["buy_pressure"] > 0])
    signal = "BUY" if bullish_signals >= 4 else ("SELL" if bullish_signals <= 1 else "HOLD")

    return {
        "technical_score": round(technical_score, 2),
        "signal": signal,
        "bullish_signal_count": int(bullish_signals),
        "indicators": {
            "rsi": round(rsi_v, 2),
            "macd": round(macd_v, 4),
            "macd_signal": round(sig_v, 4),
            "macd_histogram": round(hist_v, 4),
            "macd_bullish_cross": macd_cross,
            "bb_pct_b": round(pct_b, 3),
            "bb_width": round(bb_width, 4),
            "bb_squeeze": squeeze,
            "stoch_k": round(stoch_k, 2),
            "stoch_d": round(stoch_d, 2),
            "ichimoku_tenkan": round(tenkan, 2),
            "ichimoku_kijun": round(kijun, 2),
            "ichimoku_above_cloud": above_cloud,
            "ichimoku_tk_cross": tk_cross,
            "atr": round(atr_v, 4),
            "atr_pct": round(atr_pct, 4),
            "buy_pressure": round(vp["buy_pressure"], 3),
        },
    }


async def run(state: QuantState) -> Dict:
    t0 = time.perf_counter()
    raw = state["raw_data"]

    async def _one(ticker: str) -> tuple[str, Dict]:
        res = await asyncio.to_thread(_analyse, raw[ticker]["frame"])
        return ticker, res

    pairs = await asyncio.gather(*(_one(t) for t in raw))
    technical = {t: r for t, r in pairs}

    debate = {
        t: [{
            "agent": AGENT,
            "stance": "bullish" if r["technical_score"] >= 60 else ("bearish" if r["technical_score"] < 40 else "neutral"),
            "score": r["technical_score"],
            "opinion": (
                f"Signal {r['signal']} ({r['bullish_signal_count']}/5 bullish). "
                f"RSI {r['indicators']['rsi']:.0f}, MACD hist "
                f"{r['indicators']['macd_histogram']:+.3f}, "
                f"{'above' if r['indicators']['ichimoku_above_cloud'] else 'below'} Ichimoku cloud, "
                f"%B {r['indicators']['bb_pct_b']:.2f}"
                + (", BB squeeze building" if r['indicators']['bb_squeeze'] else "")
                + "."
            ),
        }]
        for t, r in technical.items()
    }

    logger.info("%s done: %d tickers", AGENT, len(technical))
    return {
        "technical": technical,
        "debate_logs": debate,
        "agent_status": {
            AGENT: {
                "status": "completed",
                "detail": f"{len(technical)} tickers analysed",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        },
    }
