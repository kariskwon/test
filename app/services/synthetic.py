"""Deterministic synthetic market-data generator.

This is the last tier in the data-collection fallback chain
(pykrx -> FinanceDataReader -> Naver -> synthetic). It exists so the
service is demoable and testable in network-restricted environments
(CI, sandboxes, offline dev) without ever pretending to be live data --
every payload produced through this path is tagged
`DataSource.SYNTHETIC` end to end.

Generation is seeded from the ticker string so results are stable across
repeated calls within the same date, which keeps API responses coherent
instead of re-randomizing on every request.
"""
from __future__ import annotations

import hashlib
from datetime import datetime

import numpy as np
import pandas as pd


def _seed_for(ticker: str, salt: str = "") -> int:
    digest = hashlib.sha256(f"{ticker}:{salt}".encode()).hexdigest()
    return int(digest[:8], 16)


def _trading_dates(end_date: datetime, days: int) -> pd.DatetimeIndex:
    all_days = pd.bdate_range(end=end_date, periods=int(days * 1.55))
    return all_days[-days:]


def synthetic_base_price(ticker: str) -> float:
    rng = np.random.RandomState(_seed_for(ticker, "price"))
    # Log-uniform between ~3,000 and ~450,000 KRW covers penny KOSDAQ names
    # through mega-cap KOSPI names like Samsung Electronics.
    return float(np.exp(rng.uniform(np.log(3000), np.log(450000))))


def synthetic_market_cap(ticker: str, close_price: float, rng: np.random.RandomState) -> float:
    shares_out = rng.uniform(5e6, 6e9)
    return close_price * shares_out


def generate_ohlcv(ticker: str, end_date: datetime, days: int) -> pd.DataFrame:
    rng = np.random.RandomState(_seed_for(ticker, "ohlcv"))
    dates = _trading_dates(end_date, days)
    base_price = synthetic_base_price(ticker)

    # A slow-moving trend regime (bull/sideways/bear) plus daily noise gives
    # each ticker a distinct, internally-consistent character run to run.
    drift = rng.uniform(-0.0015, 0.0025)
    vol = rng.uniform(0.012, 0.035)
    shocks = rng.normal(loc=drift, scale=vol, size=len(dates))
    # inject a short accumulation streak so some names plausibly show
    # foreign-buying-driven breakouts, mirroring real momentum clusters
    streak_start = rng.randint(max(1, len(dates) - 15), len(dates))
    shocks[streak_start:] += rng.uniform(0.003, 0.012)

    log_returns = np.cumsum(shocks)
    close = base_price * np.exp(log_returns)
    high = close * (1 + np.abs(rng.normal(0.004, 0.004, size=len(dates))))
    low = close * (1 - np.abs(rng.normal(0.004, 0.004, size=len(dates))))
    open_ = low + (high - low) * rng.uniform(0.2, 0.8, size=len(dates))
    base_volume = rng.uniform(5e4, 3e6)
    volume = np.abs(rng.normal(base_volume, base_volume * 0.35, size=len(dates))).astype(np.int64)

    df = pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    df["market_cap"] = df["close"] * (synthetic_market_cap(ticker, close[-1], rng) / close[-1])
    return df.set_index("date")


def generate_investor_trading(ticker: str, end_date: datetime, days: int) -> pd.DataFrame:
    rng = np.random.RandomState(_seed_for(ticker, "flow"))
    dates = _trading_dates(end_date, days)

    # Correlate foreign conviction with the same "accumulation streak" bias
    # so downstream flow-momentum features have real signal to detect.
    base_bias = rng.uniform(-1.0, 1.0)
    streak_start = rng.randint(max(1, len(dates) - 15), len(dates))
    foreign_bias = np.full(len(dates), base_bias)
    foreign_bias[streak_start:] += rng.uniform(0.8, 2.2)

    scale = rng.uniform(2e8, 8e9)
    foreign_net_value = rng.normal(0, scale, size=len(dates)) + foreign_bias * scale * 0.6
    inst_net_value = rng.normal(0, scale * 0.7, size=len(dates)) + foreign_bias * scale * 0.25
    individual_net_value = -(foreign_net_value + inst_net_value) + rng.normal(0, scale * 0.15, size=len(dates))

    price_proxy = max(1.0, synthetic_base_price(ticker))
    foreign_net_volume = (foreign_net_value / price_proxy).astype(np.int64)
    inst_net_volume = (inst_net_value / price_proxy).astype(np.int64)

    return pd.DataFrame(
        {
            "date": dates,
            "foreign_net_value": foreign_net_value,
            "foreign_net_volume": foreign_net_volume,
            "inst_net_value": inst_net_value,
            "inst_net_volume": inst_net_volume,
            "individual_net_value": individual_net_value,
        }
    ).set_index("date")


def generate_credit_and_short(ticker: str, end_date: datetime, days: int) -> pd.DataFrame:
    rng = np.random.RandomState(_seed_for(ticker, "credit"))
    dates = _trading_dates(end_date, days)
    credit_ratio = np.clip(rng.normal(1.8, 0.9, size=len(dates)).cumsum() / np.arange(1, len(dates) + 1) + rng.uniform(0.5, 3.5), 0.1, 12.0)
    short_ratio = np.clip(np.abs(rng.normal(2.5, 1.5, size=len(dates))), 0.0, 25.0)
    return pd.DataFrame(
        {"date": dates, "credit_balance_ratio": credit_ratio, "short_volume_ratio": short_ratio}
    ).set_index("date")


def generate_kospi_index(end_date: datetime, days: int) -> pd.DataFrame:
    rng = np.random.RandomState(_seed_for("__KOSPI_INDEX__", str(end_date.date())))
    dates = _trading_dates(end_date, days)
    shocks = rng.normal(0.0003, 0.009, size=len(dates))
    close = 2650 * np.exp(np.cumsum(shocks))
    return pd.DataFrame({"date": dates, "close": close}).set_index("date")
