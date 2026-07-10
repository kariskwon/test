"""Agent 5 -- Portfolio_RiskCtrlAgent.

Per-ticker risk/sizing model:
  - Beta vs. KOSPI (covariance of daily log-returns / index variance)
  - 1-month parametric VaR (95% by default) scaled from daily volatility
  - Kelly-criterion position weight (capped -- full Kelly is not
    investable in practice), using the trailing win-rate/edge from daily
    returns as the estimator
  - ATR(14)-based trailing stop and target price, and the resulting
    risk/reward ratio

`risk_score` (0-100, 100 = most risk-adjusted-favorable) is what feeds
the AHP synthesis; it rewards low VaR/beta and a good R:R ratio, not
raw expected return, since that is scored separately by other agents.
"""
from __future__ import annotations

import logging
from math import sqrt
from typing import Dict

import numpy as np
import pandas as pd

from app.agents.base import agent_run
from app.agents.data_collector import CollectionResult
from app.config import get_settings
from app.models.schemas import RiskAssessment
from app.utils.indicators import atr as atr_indicator

logger = logging.getLogger("krx_multi_agent.risk_agent")

AGENT_NAME = "Portfolio_RiskCtrlAgent"

_TRADING_DAYS_PER_MONTH = 21
_TRADING_DAYS_PER_YEAR = 252
_Z_95 = 1.645  # one-sided normal z-score for 95% VaR


def _beta(stock_returns: pd.Series, index_returns: pd.Series) -> float:
    aligned = pd.concat([stock_returns, index_returns], axis=1).dropna()
    if len(aligned) < 10 or aligned.iloc[:, 1].var() == 0:
        return 1.0
    cov = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
    var = aligned.iloc[:, 1].var()
    return float(cov / var)


def _kelly_weight(returns: pd.Series, cap: float) -> float:
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    if len(wins) == 0 or len(losses) == 0:
        return 0.0
    win_rate = len(wins) / len(returns)
    avg_win = wins.mean()
    avg_loss = abs(losses.mean())
    if avg_loss == 0:
        return 0.0
    b = avg_win / avg_loss
    kelly = win_rate - (1 - win_rate) / b
    return float(np.clip(kelly, 0.0, cap))


def _score_from_risk(var_95: float, beta: float, rr_ratio: float) -> float:
    # Lower (more negative) VaR is worse; beta far from 1 (either side) adds
    # risk; a richer risk/reward ratio partially offsets both.
    var_component = np.clip(100 + var_95 * 800, 0, 100)  # var_95 is negative, e.g. -0.12 -> 100-96=4
    beta_penalty = np.clip(abs(beta - 1.0) * 25, 0, 40)
    rr_bonus = np.clip((rr_ratio - 1.0) * 15, -20, 25)
    score = 0.55 * var_component - beta_penalty + rr_bonus + 20
    return float(np.clip(score, 0, 100))


def analyze(collection: CollectionResult) -> Dict[str, RiskAssessment]:
    settings = get_settings()
    with agent_run(AGENT_NAME) as recorder:
        index_close = collection.kospi_index["close"]
        index_returns = np.log(index_close / index_close.shift(1))

        results: Dict[str, RiskAssessment] = {}
        skipped = 0
        for ticker, data in collection.tickers.items():
            ohlcv = data.ohlcv
            if len(ohlcv) < 25:
                skipped += 1
                continue
            close = ohlcv["close"]
            returns = np.log(close / close.shift(1)).dropna()
            if returns.empty:
                skipped += 1
                continue

            daily_vol = float(returns.std())
            annual_vol = daily_vol * sqrt(_TRADING_DAYS_PER_YEAR)
            monthly_mu = float(returns.mean()) * _TRADING_DAYS_PER_MONTH
            monthly_sigma = daily_vol * sqrt(_TRADING_DAYS_PER_MONTH)
            var_95 = monthly_mu - _Z_95 * monthly_sigma  # negative => expected loss at 95% confidence

            beta = _beta(returns, index_returns)
            kelly = _kelly_weight(returns, settings.kelly_fraction_cap)

            atr_series = atr_indicator(ohlcv["high"], ohlcv["low"], close)
            atr_val = float(atr_series.iloc[-1])
            entry_price = float(close.iloc[-1])
            stop_loss = max(entry_price - settings.atr_stop_multiplier * atr_val, 0.01)
            target = entry_price + settings.atr_target_multiplier * atr_val
            risk = entry_price - stop_loss
            reward = target - entry_price
            rr_ratio = float(reward / risk) if risk > 0 else 0.0

            risk_score = _score_from_risk(var_95, beta, rr_ratio)

            results[ticker] = RiskAssessment(
                ticker=ticker,
                beta_vs_kospi=beta,
                monthly_var_95=var_95,
                expected_return_monthly=monthly_mu,
                volatility_annual=annual_vol,
                kelly_weight=kelly,
                atr_14=atr_val,
                entry_price=entry_price,
                stop_loss_price=round(stop_loss, 1),
                target_price=round(target, 1),
                risk_reward_ratio=round(rr_ratio, 2),
                risk_score=risk_score,
            )

        recorder.report(processed=len(results), degraded=skipped > 0, detail={"skipped_insufficient_history": skipped})
        return results
