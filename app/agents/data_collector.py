"""Agent 1 — DataCollectorAgent.

Fetches daily OHLCV history (asynchronously, with exponential backoff) from
Yahoo Finance and produces a cleaned DataFrame plus the volume-weighted average
price (VWAP). If the network is unavailable or ``QUANT_FORCE_OFFLINE`` is set,
it synthesises a realistic geometric-Brownian-motion series so the entire
pipeline remains runnable end-to-end.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict, List

import numpy as np
import pandas as pd

from ..config import settings, _market_of
from ..indicators import vwap
from ..state import QuantState
from ..utils import async_retry

logger = logging.getLogger("quant")

AGENT = "DataCollectorAgent"


def _synthetic_ohlcv(ticker: str, days: int) -> pd.DataFrame:
    """Generate a plausible OHLCV series via geometric Brownian motion."""
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
    n = days
    mu, sigma = 0.0004, 0.018  # daily drift / vol
    start = 50 + rng.uniform(0, 250)
    returns = rng.normal(mu, sigma, n)
    close = start * np.exp(np.cumsum(returns))
    intraday = np.abs(rng.normal(0, sigma, n))
    high = close * (1 + intraday)
    low = close * (1 - intraday)
    open_ = np.concatenate([[close[0]], close[:-1]])
    volume = rng.integers(1_000_000, 30_000_000, n).astype(float)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


@async_retry(attempts=4, base_delay=2.0, max_delay=16.0)
async def _download(ticker: str, period_days: int) -> pd.DataFrame:
    """Download a single ticker in a worker thread (yfinance is blocking)."""
    import yfinance as yf

    def _blocking() -> pd.DataFrame:
        df = yf.download(
            ticker,
            period=f"{period_days}d",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    df = await asyncio.to_thread(_blocking)
    if df is None or df.empty:
        raise ValueError(f"empty frame for {ticker}")
    return df


async def _collect_one(ticker: str, period_days: int) -> Dict:
    source = "synthetic"
    if not settings.force_offline:
        try:
            df = await _download(ticker, period_days)
            source = "yfinance"
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: live fetch failed for %s (%s) — using synthetic", AGENT, ticker, exc)
            df = _synthetic_ohlcv(ticker, period_days)
    else:
        df = _synthetic_ohlcv(ticker, period_days)

    df = df.copy()
    df["VWAP"] = vwap(df)
    last = df.iloc[-1]
    return {
        "frame": df,
        "source": source,
        "market": _market_of(ticker),
        "last_close": float(last["Close"]),
        "last_vwap": float(last["VWAP"]),
        "bars": int(len(df)),
    }


async def run(state: QuantState) -> Dict:
    """Node entrypoint: collect OHLCV for every requested ticker."""
    t0 = time.perf_counter()
    tickers: List[str] = state["tickers"]
    period = settings.lookback_days

    results = await asyncio.gather(*(_collect_one(t, period) for t in tickers))
    raw_data = {t: r for t, r in zip(tickers, results)}

    live = sum(1 for r in results if r["source"] == "yfinance")
    detail = f"{len(tickers)} tickers ({live} live, {len(tickers) - live} synthetic)"
    logger.info("%s done: %s", AGENT, detail)

    return {
        "raw_data": raw_data,
        "agent_status": {
            AGENT: {
                "status": "completed",
                "detail": detail,
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        },
    }
