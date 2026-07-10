"""Agent 1 -- KRX_DataCollectorAgent.

Collects OHLCV, investor (foreign/institution/individual) net-buy flow,
credit-balance ratio and short-selling ratio for the scan universe, with
the pykrx -> FinanceDataReader -> Naver -> synthetic fallback chain
defined in `app.services.krx_client`. Runs tickers concurrently via
`asyncio.to_thread` (the underlying clients are all synchronous/blocking)
behind a semaphore so we don't hammer upstream endpoints.

Output: a dict of `CollectedTicker` plus a list of `DataValidationReport`
that downstream agents and the API layer can surface for data-quality
transparency.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from app.agents.base import agent_run
from app.config import get_settings
from app.models.schemas import DataSource, DataValidationReport
from app.services import krx_client

logger = logging.getLogger("krx_multi_agent.data_collector")

AGENT_NAME = "KRX_DataCollectorAgent"

_MAX_CONCURRENCY = 8


@dataclass
class CollectedTicker:
    ticker: str
    name: str
    market: str
    ohlcv: pd.DataFrame
    investor: pd.DataFrame
    credit_short: pd.DataFrame
    market_cap: float
    sources: Dict[str, DataSource]
    validation: DataValidationReport


@dataclass
class CollectionResult:
    tickers: Dict[str, CollectedTicker]
    kospi_index: pd.DataFrame
    kospi_source: DataSource
    validations: List[DataValidationReport] = field(default_factory=list)
    source_summary: Dict[str, int] = field(default_factory=dict)


def _validate(ticker: str, ohlcv: pd.DataFrame, investor: pd.DataFrame, source: DataSource) -> DataValidationReport:
    warnings: List[str] = []
    rows = len(ohlcv)
    null_ratio = float(ohlcv.isna().mean().mean()) if rows else 1.0
    last_date = ohlcv.index.max() if rows else None
    stale = bool(last_date is not None and (datetime.now() - last_date.to_pydatetime()).days > 7)

    if rows < 20:
        warnings.append(f"OHLCV rows below minimum window ({rows} < 20)")
    if null_ratio > 0.05:
        warnings.append(f"High null ratio in OHLCV: {null_ratio:.2%}")
    if investor.empty:
        warnings.append("Investor trading data missing")
    if stale:
        warnings.append("Latest OHLCV bar is older than 7 calendar days")

    return DataValidationReport(
        ticker=ticker, rows_collected=rows, null_ratio=null_ratio, stale=stale, source=source, warnings=warnings
    )


async def _collect_one(item: dict, days: int, sem: asyncio.Semaphore) -> Optional[CollectedTicker]:
    ticker, name, market = item["ticker"], item["name"], item["market"]
    async with sem:
        try:
            ohlcv, ohlcv_src = await asyncio.to_thread(krx_client.get_ohlcv, ticker, days)
            investor, inv_src = await asyncio.to_thread(krx_client.get_investor_trading, ticker, days)
            credit_short, cs_src = await asyncio.to_thread(krx_client.get_credit_and_short, ticker, days)
            close_price = float(ohlcv["close"].iloc[-1]) if not ohlcv.empty else 0.0
            market_cap, mcap_src = await asyncio.to_thread(krx_client.get_market_cap, ticker, close_price)
        except Exception as exc:
            logger.error("Data collection failed entirely for %s (%s): %s", ticker, name, exc)
            return None

        validation = _validate(ticker, ohlcv, investor, ohlcv_src)
        return CollectedTicker(
            ticker=ticker,
            name=name,
            market=market,
            ohlcv=ohlcv,
            investor=investor,
            credit_short=credit_short,
            market_cap=market_cap,
            sources={"ohlcv": ohlcv_src, "investor": inv_src, "credit_short": cs_src, "market_cap": mcap_src},
            validation=validation,
        )


async def collect() -> CollectionResult:
    settings = get_settings()
    with agent_run(AGENT_NAME) as recorder:
        universe, universe_src = await asyncio.to_thread(krx_client.get_universe, settings.universe_size)
        kospi_index, kospi_src = await asyncio.to_thread(krx_client.get_kospi_index, settings.ohlcv_lookback_days)

        sem = asyncio.Semaphore(_MAX_CONCURRENCY)
        tasks = [_collect_one(item, settings.ohlcv_lookback_days, sem) for item in universe]
        collected = await asyncio.gather(*tasks)

        result = CollectionResult(tickers={}, kospi_index=kospi_index, kospi_source=kospi_src)
        source_counts: Dict[str, int] = {}
        for c in collected:
            if c is None:
                continue
            result.tickers[c.ticker] = c
            result.validations.append(c.validation)
            src_name = c.validation.source.value
            source_counts[src_name] = source_counts.get(src_name, 0) + 1

        result.source_summary = source_counts
        degraded = universe_src != DataSource.PYKRX or any(s != DataSource.PYKRX for s in source_counts)
        recorder.report(
            processed=len(result.tickers),
            degraded=degraded,
            detail={
                "universe_source": universe_src.value,
                "kospi_index_source": kospi_src.value,
                "source_summary": source_counts,
                "validation_warnings": sum(len(v.warnings) for v in result.validations),
            },
        )
        logger.info("Collected %d/%d tickers (%s)", len(result.tickers), len(universe), source_counts)
        return result
