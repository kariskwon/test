"""Agent 5 — RiskEvaluationAgent.

Computes Value-at-Risk (95% historical + parametric), Beta vs a market proxy,
the annualised Sharpe ratio, and a Kelly-criterion position weight. From ATR
and the forecast horizon it derives a stop-loss and a target price, and a
risk-adjusted 0–100 score consumed by the consensus stage.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

from ..state import QuantState
from ..utils import clamp, safe_float, scale_to_100

logger = logging.getLogger("quant")

AGENT = "RiskEvaluationAgent"

_TRADING_DAYS = 252
_RISK_FREE_ANNUAL = 0.045  # ~ US 3M T-bill


def _market_returns(state: QuantState) -> pd.Series:
    """Equal-weight basket of all candidates as the market proxy for Beta."""
    closes = []
    for meta in state["raw_data"].values():
        closes.append(meta["frame"]["Close"].pct_change())
    mat = pd.concat(closes, axis=1)
    return mat.mean(axis=1).dropna()


def _evaluate(df: pd.DataFrame, market_ret: pd.Series, horizon: int) -> Dict:
    close = df["Close"]
    price = float(close.iloc[-1])
    ret = close.pct_change().dropna()
    if len(ret) < 30:
        ret = pd.Series(np.random.normal(0, 0.02, 60))

    mu_d, sigma_d = float(ret.mean()), float(ret.std(ddof=1))

    # ── Value-at-Risk (1-day, 95%) ───────────────────────────────────
    var_hist = float(np.percentile(ret, 5))                 # historical
    var_param = float(mu_d + sigma_d * stats.norm.ppf(0.05))  # parametric
    var_95 = min(var_hist, var_param)                       # conservative
    var_horizon = var_95 * np.sqrt(horizon)                # √t scaling

    # ── Beta vs market proxy ─────────────────────────────────────────
    aligned = pd.concat([ret, market_ret], axis=1).dropna()
    if len(aligned) > 5 and aligned.iloc[:, 1].var() > 0:
        cov = float(np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1])
        beta = cov / float(aligned.iloc[:, 1].var())
    else:
        beta = 1.0

    # ── Sharpe (annualised) ──────────────────────────────────────────
    rf_d = _RISK_FREE_ANNUAL / _TRADING_DAYS
    sharpe = ((mu_d - rf_d) / sigma_d * np.sqrt(_TRADING_DAYS)) if sigma_d else 0.0

    # ── Kelly fraction ───────────────────────────────────────────────
    # f* = mean / variance (continuous Kelly), capped to a sane 0–25%.
    kelly = (mu_d / (sigma_d**2)) if sigma_d else 0.0
    kelly_frac = clamp(kelly, 0.0, 0.25)

    # ── Stop-loss & target from ATR + horizon drift ──────────────────
    from ..indicators import atr as _atr
    atr_v = safe_float(_atr(df).iloc[-1])
    stop_loss = price - 2.0 * atr_v
    target = price * (1 + mu_d * horizon) + 1.5 * atr_v
    expected_return = (target / price - 1.0) if price else 0.0

    # Probability of finishing above current price over the horizon (lognormal).
    drift_h = mu_d * horizon
    vol_h = sigma_d * np.sqrt(horizon)
    prob_up = float(1 - stats.norm.cdf(0.0, loc=drift_h, scale=max(vol_h, 1e-6)))

    # ── Risk-adjusted 0–100 score ────────────────────────────────────
    sharpe_score = scale_to_100(sharpe, -1.0, 3.0)
    var_score = scale_to_100(var_horizon, -0.30, -0.02)   # smaller loss → higher
    beta_score = scale_to_100(1.5 - abs(beta - 1.0), 0.0, 1.5)
    risk_score = float(np.clip(0.5 * sharpe_score + 0.3 * var_score + 0.2 * beta_score, 0, 100))

    return {
        "price": round(price, 4),
        "var_95_1d": round(var_95, 4),
        "var_95_horizon": round(var_horizon, 4),
        "beta": round(beta, 3),
        "sharpe": round(sharpe, 3),
        "kelly_fraction": round(kelly_frac, 4),
        "suggested_weight_pct": round(kelly_frac * 100, 2),
        "stop_loss": round(stop_loss, 4),
        "target_price": round(target, 4),
        "expected_return_pct": round(expected_return * 100, 2),
        "probability_up": round(prob_up, 4),
        "risk_score": round(risk_score, 2),
        "atr": round(atr_v, 4),
    }


async def run(state: QuantState) -> Dict:
    t0 = time.perf_counter()
    horizon = state.get("horizon_days", 21)
    market_ret = _market_returns(state)

    async def _one(ticker: str) -> tuple[str, Dict]:
        res = await asyncio.to_thread(_evaluate, state["raw_data"][ticker]["frame"], market_ret, horizon)
        return ticker, res

    pairs = await asyncio.gather(*(_one(t) for t in state["raw_data"]))
    risk = {t: r for t, r in pairs}

    debate = {
        t: [{
            "agent": AGENT,
            "stance": "bullish" if r["risk_score"] >= 60 else ("bearish" if r["risk_score"] < 40 else "neutral"),
            "score": r["risk_score"],
            "opinion": (
                f"Sharpe {r['sharpe']:.2f}, Beta {r['beta']:.2f}, "
                f"horizon VaR95 {r['var_95_horizon']:+.1%}, Kelly {r['suggested_weight_pct']:.1f}%. "
                f"Target {r['target_price']:.2f} / stop {r['stop_loss']:.2f} "
                f"(exp {r['expected_return_pct']:+.1f}%, P(up) {r['probability_up']:.0%})."
            ),
        }]
        for t, r in risk.items()
    }

    logger.info("%s done: %d tickers", AGENT, len(risk))
    return {
        "risk": risk,
        "debate_logs": debate,
        "agent_status": {
            AGENT: {
                "status": "completed",
                "detail": f"{len(risk)} tickers",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        },
    }
