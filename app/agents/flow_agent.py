"""Agent 2 -- Foreigner_Institution_FlowAgent (★ core signal).

Goes beyond same-day net-buy figures: computes 5/10/20-day cumulative
foreign & institutional net-buy volume, the rate of change between those
windows ("momentum"), the day-over-day change in that momentum
("acceleration" / volume velocity), and foreign buy value as a share of
market cap (accumulation intensity). All raw features are ranked
cross-sectionally across the scan universe (percentile, 0-100) before
being weighted into `flow_score`, so the score reflects relative
conviction across today's candidate set rather than an absolute scale
that would be meaningless ticker-to-ticker.
"""
from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd

from app.agents.base import agent_run
from app.agents.data_collector import CollectionResult
from app.models.schemas import FlowScore

logger = logging.getLogger("krx_multi_agent.flow_agent")

AGENT_NAME = "Foreigner_Institution_FlowAgent"

# Sub-weights within the composite flow_score (must sum to 1.0).
_W_MOMENTUM = 0.35
_W_ACCELERATION = 0.20
_W_MCAP_RATIO = 0.25
_W_INSTITUTION = 0.20


def _consecutive_buy_days(net_series: pd.Series) -> int:
    streak = 0
    for value in reversed(net_series.tolist()):
        if value > 0:
            streak += 1
        else:
            break
    return streak


def _percentile_rank(series: pd.Series) -> pd.Series:
    if series.nunique(dropna=True) <= 1:
        return pd.Series(50.0, index=series.index)
    return series.rank(pct=True, na_option="bottom") * 100.0


def _raw_features(ticker: str, investor: pd.DataFrame, market_cap: float) -> dict:
    foreign_vol = investor["foreign_net_volume"].astype(float)
    foreign_val = investor["foreign_net_value"].astype(float)
    inst_vol = investor["inst_net_volume"].astype(float)

    cum5 = foreign_vol.tail(5).sum()
    cum10 = foreign_vol.tail(10).sum()
    cum20 = foreign_vol.tail(20).sum()

    roll5 = foreign_vol.rolling(5).sum()
    roll10 = foreign_vol.rolling(10).sum()
    velocity_series = roll5.diff()
    acceleration_series = velocity_series.diff()
    velocity = float(velocity_series.iloc[-1]) if not velocity_series.empty and pd.notna(velocity_series.iloc[-1]) else 0.0
    acceleration = float(acceleration_series.iloc[-1]) if not acceleration_series.empty and pd.notna(acceleration_series.iloc[-1]) else 0.0

    pace5 = cum5 / 5.0
    pace10_prior = (roll10.iloc[-1] - cum5) / 5.0 if not roll10.empty and pd.notna(roll10.iloc[-1]) else 0.0
    denom = abs(pace10_prior) if abs(pace10_prior) > 1e-6 else max(abs(pace5), 1.0)
    roc_10d = ((pace5 - pace10_prior) / denom) * 100.0

    inst5 = inst_vol.tail(5).sum()
    inst10 = inst_vol.tail(10).sum()
    inst20 = inst_vol.tail(20).sum()

    mcap_ratio = (foreign_val.tail(20).sum() / market_cap * 100.0) if market_cap else 0.0
    consecutive_days = _consecutive_buy_days(foreign_vol.tail(20))

    return {
        "ticker": ticker,
        "foreign_net_5d": float(cum5),
        "foreign_net_10d": float(cum10),
        "foreign_net_20d": float(cum20),
        "foreign_roc_10d": float(roc_10d),
        "foreign_velocity": float(velocity),
        "foreign_acceleration": float(acceleration),
        "inst_net_5d": float(inst5),
        "inst_net_10d": float(inst10),
        "inst_net_20d": float(inst20),
        "foreign_buy_to_mcap_ratio": float(mcap_ratio),
        "consecutive_buy_days": consecutive_days,
    }


def analyze(collection: CollectionResult) -> Dict[str, FlowScore]:
    with agent_run(AGENT_NAME) as recorder:
        rows = []
        for ticker, data in collection.tickers.items():
            if data.investor.empty:
                continue
            rows.append(_raw_features(ticker, data.investor, data.market_cap))

        if not rows:
            recorder.report(processed=0, detail={"reason": "no investor data available"})
            return {}

        df = pd.DataFrame(rows).set_index("ticker")

        rank_momentum = _percentile_rank(df["foreign_roc_10d"])
        rank_accel = _percentile_rank(df["foreign_acceleration"])
        rank_mcap = _percentile_rank(df["foreign_buy_to_mcap_ratio"])
        rank_inst = _percentile_rank(df["inst_net_10d"])

        composite = (
            _W_MOMENTUM * rank_momentum
            + _W_ACCELERATION * rank_accel
            + _W_MCAP_RATIO * rank_mcap
            + _W_INSTITUTION * rank_inst
        )

        results: Dict[str, FlowScore] = {}
        for ticker, row in df.iterrows():
            vec = [
                min(row["consecutive_buy_days"] / 20.0, 1.0),
                float(np.clip((rank_accel.loc[ticker] - 50.0) / 50.0, -1.0, 1.0)),
                float(np.clip((rank_mcap.loc[ticker] - 50.0) / 50.0, -1.0, 1.0)),
            ]
            results[ticker] = FlowScore(
                ticker=ticker,
                foreign_net_5d=row["foreign_net_5d"],
                foreign_net_10d=row["foreign_net_10d"],
                foreign_net_20d=row["foreign_net_20d"],
                foreign_roc_10d=row["foreign_roc_10d"],
                foreign_velocity=row["foreign_acceleration"],
                inst_net_5d=row["inst_net_5d"],
                inst_net_10d=row["inst_net_10d"],
                inst_net_20d=row["inst_net_20d"],
                foreign_buy_to_mcap_ratio=row["foreign_buy_to_mcap_ratio"],
                concentration_vector=vec,
                flow_score=float(np.clip(composite.loc[ticker], 0.0, 100.0)),
            )

        recorder.report(processed=len(results), detail={"avg_flow_score": float(composite.mean())})
        return results
