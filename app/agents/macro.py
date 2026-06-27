"""Agent 4 — MacroEconomicAgent.

Reads the macro backdrop — US 10-year Treasury yield (^TNX), Dollar Index
(DX-Y.NYB), volatility (^VIX) — and derives a market regime, a Fear & Greed
proxy, and per-ticker sector-momentum weights. The macro influence weight is
combined into the consensus by the SynthesizerConsensusAgent.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict

import numpy as np

from ..config import settings
from ..state import QuantState
from ..utils import async_retry, clamp, scale_to_100

logger = logging.getLogger("quant")

AGENT = "MacroEconomicAgent"

_MACRO_SYMBOLS = {"us10y": "^TNX", "dxy": "DX-Y.NYB", "vix": "^VIX"}
_FALLBACK = {"us10y": 4.25, "dxy": 104.0, "vix": 15.5}


@async_retry(attempts=3, base_delay=2.0, max_delay=12.0)
async def _last_close(symbol: str) -> float:
    import yfinance as yf

    def _blocking() -> float:
        df = yf.download(symbol, period="5d", interval="1d", progress=False, auto_adjust=True, threads=False)
        return float(df["Close"].dropna().iloc[-1])

    return await asyncio.to_thread(_blocking)


async def _fetch_macro() -> Dict[str, float]:
    if settings.force_offline:
        return dict(_FALLBACK)
    out: Dict[str, float] = {}
    for key, sym in _MACRO_SYMBOLS.items():
        try:
            out[key] = await _last_close(sym)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: macro fetch failed for %s (%s)", AGENT, sym, exc)
            out[key] = _FALLBACK[key]
    return out


def _sector_momentum(state: QuantState) -> Dict[str, float]:
    """Per-ticker trailing momentum (21-bar return) as a sector-flow proxy."""
    mom: Dict[str, float] = {}
    for t, meta in state["raw_data"].items():
        close = meta["frame"]["Close"]
        if len(close) > 22:
            mom[t] = float(close.iloc[-1] / close.iloc[-22] - 1.0)
        else:
            mom[t] = 0.0
    return mom


def _regime(vix: float, us10y: float) -> str:
    if vix >= 28:
        return "risk-off / high-volatility"
    if vix <= 15 and us10y < 4.5:
        return "risk-on / goldilocks"
    if us10y >= 4.8:
        return "tight-policy / rate-pressure"
    return "neutral / mixed"


async def run(state: QuantState) -> Dict:
    t0 = time.perf_counter()
    macro = await _fetch_macro()
    vix, us10y, dxy = macro["vix"], macro["us10y"], macro["dxy"]

    # Fear & Greed proxy (0 = extreme fear, 100 = extreme greed): inverse VIX.
    fear_greed = round(clamp(100 - (vix - 10) * 4, 0, 100), 1)
    regime = _regime(vix, us10y)

    # Global macro weight in [0,1]: high VIX / high yields → lower risk appetite.
    macro_weight = round(clamp(0.5 + (fear_greed - 50) / 200 - (us10y - 4.25) * 0.05, 0.1, 0.95), 3)

    momentum = _sector_momentum(state)
    mom_values = np.array(list(momentum.values())) if momentum else np.array([0.0])
    lo, hi = float(mom_values.min()), float(mom_values.max())

    per_ticker = {}
    for t, m in momentum.items():
        mom_score = scale_to_100(m, lo, hi)
        # Macro-adjusted score blends sector momentum with the regime appetite.
        macro_score = round(0.6 * mom_score + 0.4 * fear_greed, 2)
        per_ticker[t] = {
            "momentum_21d": round(m, 4),
            "momentum_score": round(mom_score, 2),
            "macro_score": macro_score,
        }

    debate = {
        t: [{
            "agent": AGENT,
            "stance": "bullish" if v["macro_score"] >= 60 else ("bearish" if v["macro_score"] < 40 else "neutral"),
            "score": v["macro_score"],
            "opinion": (
                f"Regime '{regime}' (VIX {vix:.1f}, US10Y {us10y:.2f}%, DXY {dxy:.1f}, "
                f"F&G {fear_greed:.0f}); 21d momentum {v['momentum_21d']:+.1%}."
            ),
        }]
        for t, v in per_ticker.items()
    }

    summary = {
        "regime": regime,
        "us10y": round(us10y, 3),
        "dxy": round(dxy, 2),
        "vix": round(vix, 2),
        "fear_greed": fear_greed,
        "macro_weight": macro_weight,
        "sector_momentum": {t: per_ticker[t]["momentum_21d"] for t in per_ticker},
    }

    logger.info("%s done: regime=%s F&G=%.0f", AGENT, regime, fear_greed)
    return {
        "macro": {"_global": summary, **per_ticker},
        "market_summary": summary,
        "debate_logs": debate,
        "agent_status": {
            AGENT: {
                "status": "completed",
                "detail": f"regime={regime}",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        },
    }
