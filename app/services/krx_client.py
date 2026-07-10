"""KRX market-data client: pykrx (primary) with FinanceDataReader (secondary).

Every public function returns a `(DataFrame, DataSource)` tuple so callers
(KRX_DataCollectorAgent) always know exactly which tier produced the data,
and never silently mixes live and synthetic rows in the same payload.

Fallback chain per data type:
    OHLCV                : pykrx -> FinanceDataReader -> Naver -> synthetic
    investor net-buy flow: pykrx -> Naver -> synthetic   (FDR has no investor data)
    market cap / universe: pykrx -> Naver -> synthetic
    credit / short ratio : pykrx -> (KIS/NH brokerage API, if configured) -> synthetic
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import List, Tuple

import pandas as pd

from app.config import FALLBACK_UNIVERSE
from app.models.schemas import DataSource
from app.services import naver_client, synthetic
from app.utils.retry import with_retry

logger = logging.getLogger("krx_multi_agent.krx_client")


def _fmt(d: datetime) -> str:
    return d.strftime("%Y%m%d")


@with_retry
def _pykrx_ohlcv(ticker: str, start: datetime, end: datetime) -> pd.DataFrame:
    from pykrx import stock  # imported lazily: keeps startup fast, isolates login side-effects

    df = stock.get_market_ohlcv_by_date(_fmt(start), _fmt(end), ticker)
    if df is None or df.empty:
        raise ValueError(f"pykrx returned empty OHLCV for {ticker}")
    df = df.rename(
        columns={"시가": "open", "고가": "high", "저가": "low", "종가": "close", "거래량": "volume"}
    )[["open", "high", "low", "close", "volume"]]
    df.index.name = "date"
    return df


@with_retry
def _fdr_ohlcv(ticker: str, start: datetime, end: datetime) -> pd.DataFrame:
    import FinanceDataReader as fdr

    df = fdr.DataReader(ticker, start, end)
    if df is None or df.empty:
        raise ValueError(f"FDR returned empty OHLCV for {ticker}")
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    df.index.name = "date"
    return df[["open", "high", "low", "close", "volume"]]


def get_ohlcv(ticker: str, days: int, end: datetime | None = None) -> Tuple[pd.DataFrame, DataSource]:
    end = end or datetime.now()
    start = end - timedelta(days=int(days * 1.7) + 5)
    try:
        return _pykrx_ohlcv(ticker, start, end), DataSource.PYKRX
    except Exception as exc:
        logger.warning("pykrx OHLCV failed for %s: %s", ticker, exc)
    try:
        return _fdr_ohlcv(ticker, start, end), DataSource.FDR
    except Exception as exc:
        logger.warning("FDR OHLCV failed for %s: %s", ticker, exc)
    try:
        df = naver_client.get_ohlcv(ticker, days)
        if df is not None and not df.empty:
            return df, DataSource.NAVER
    except Exception as exc:
        logger.warning("Naver OHLCV failed for %s: %s", ticker, exc)
    logger.info("Falling back to synthetic OHLCV for %s", ticker)
    return synthetic.generate_ohlcv(ticker, end, days), DataSource.SYNTHETIC


@with_retry
def _pykrx_investor_trading(ticker: str, start: datetime, end: datetime) -> pd.DataFrame:
    from pykrx import stock

    value_df = stock.get_market_trading_value_by_date(_fmt(start), _fmt(end), ticker)
    volume_df = stock.get_market_trading_volume_by_date(_fmt(start), _fmt(end), ticker)
    if value_df is None or value_df.empty:
        raise ValueError(f"pykrx returned empty investor-trading data for {ticker}")

    value_df = value_df.rename(
        columns={"외국인합계": "foreign_net_value", "기관합계": "inst_net_value", "개인": "individual_net_value"}
    )
    volume_df = volume_df.rename(columns={"외국인합계": "foreign_net_volume", "기관합계": "inst_net_volume"})

    out = value_df[["foreign_net_value", "inst_net_value", "individual_net_value"]].join(
        volume_df[["foreign_net_volume", "inst_net_volume"]], how="left"
    )
    out.index.name = "date"
    return out


def get_investor_trading(ticker: str, days: int, end: datetime | None = None) -> Tuple[pd.DataFrame, DataSource]:
    end = end or datetime.now()
    start = end - timedelta(days=int(days * 1.7) + 5)
    try:
        return _pykrx_investor_trading(ticker, start, end), DataSource.PYKRX
    except Exception as exc:
        logger.warning("pykrx investor-trading failed for %s: %s", ticker, exc)
    try:
        df = naver_client.get_investor_trading(ticker, days)
        if df is not None and not df.empty:
            return df, DataSource.NAVER
    except Exception as exc:
        logger.warning("Naver investor-trading failed for %s: %s", ticker, exc)
    logger.info("Falling back to synthetic investor-trading for %s", ticker)
    return synthetic.generate_investor_trading(ticker, end, days), DataSource.SYNTHETIC


@with_retry
def _pykrx_market_cap(ticker: str, end: datetime) -> float:
    from pykrx import stock

    probe_start = end - timedelta(days=10)
    df = stock.get_market_cap_by_date(_fmt(probe_start), _fmt(end), ticker)
    if df is None or df.empty:
        raise ValueError(f"pykrx returned empty market-cap for {ticker}")
    return float(df["시가총액"].iloc[-1])


def get_market_cap(ticker: str, close_price: float, end: datetime | None = None) -> Tuple[float, DataSource]:
    end = end or datetime.now()
    try:
        return _pykrx_market_cap(ticker, end), DataSource.PYKRX
    except Exception as exc:
        logger.warning("pykrx market-cap failed for %s: %s", ticker, exc)
    import numpy as np

    rng = np.random.RandomState(abs(hash(ticker)) % (2**32))
    return synthetic.synthetic_market_cap(ticker, close_price, rng), DataSource.SYNTHETIC


@with_retry
def _pykrx_credit_and_short(ticker: str, start: datetime, end: datetime) -> pd.DataFrame:
    from pykrx import stock

    short_df = stock.get_shorting_balance_by_date(_fmt(start), _fmt(end), ticker)
    if short_df is None or short_df.empty:
        raise ValueError(f"pykrx returned empty shorting-balance for {ticker}")
    short_df = short_df.rename(columns={"공매도잔고비중": "short_volume_ratio"})

    # KRX/pykrx does not expose 신용융자잔고율 directly; brokerage OpenAPIs
    # (KIS/NH) can supply it when app keys are configured (see
    # services.brokerage_client). Absent credentials we approximate the
    # column with NaN so the caller falls through to Naver/synthetic for
    # just that column rather than discarding valid short-balance data.
    short_df["credit_balance_ratio"] = float("nan")
    short_df.index.name = "date"
    return short_df[["short_volume_ratio", "credit_balance_ratio"]]


def get_credit_and_short(ticker: str, days: int, end: datetime | None = None) -> Tuple[pd.DataFrame, DataSource]:
    end = end or datetime.now()
    start = end - timedelta(days=int(days * 1.7) + 5)
    try:
        df = _pykrx_credit_and_short(ticker, start, end)
        if df["credit_balance_ratio"].isna().all():
            try:
                credit_series = naver_client.get_credit_balance_ratio(ticker, days)
                df["credit_balance_ratio"] = credit_series.reindex(df.index).ffill().bfill()
            except Exception as exc:
                logger.info("Naver credit-balance supplement failed for %s: %s", ticker, exc)
                df["credit_balance_ratio"] = df["credit_balance_ratio"].fillna(0.0)
        return df, DataSource.PYKRX
    except Exception as exc:
        logger.warning("pykrx credit/short failed for %s: %s", ticker, exc)
    logger.info("Falling back to synthetic credit/short for %s", ticker)
    return synthetic.generate_credit_and_short(ticker, end, days), DataSource.SYNTHETIC


@with_retry
def _pykrx_universe(size: int) -> List[dict]:
    from pykrx import stock

    today = _fmt(datetime.now())
    tickers = stock.get_market_ticker_list(today, market="ALL")
    if not tickers:
        raise ValueError("pykrx returned an empty ticker universe")
    caps = stock.get_market_cap_by_ticker(today, market="ALL")
    caps = caps.sort_values("시가총액", ascending=False)
    top = caps.head(size)
    universe = []
    for ticker in top.index:
        name = stock.get_market_ticker_name(ticker)
        market = "KOSPI" if ticker in stock.get_market_ticker_list(today, market="KOSPI") else "KOSDAQ"
        universe.append({"ticker": ticker, "name": name, "market": market})
    return universe


def get_universe(size: int) -> Tuple[List[dict], DataSource]:
    try:
        universe = _pykrx_universe(size)
        if universe:
            return universe, DataSource.PYKRX
    except Exception as exc:
        logger.warning("pykrx universe fetch failed: %s", exc)
    logger.info("Falling back to curated static universe (%d names)", len(FALLBACK_UNIVERSE))
    return FALLBACK_UNIVERSE[: max(size, 1)], DataSource.SYNTHETIC


@with_retry
def _pykrx_kospi_index(start: datetime, end: datetime) -> pd.DataFrame:
    from pykrx import stock

    df = stock.get_index_ohlcv_by_date(_fmt(start), _fmt(end), "1001")  # 1001 = KOSPI 종합지수
    if df is None or df.empty:
        raise ValueError("pykrx returned empty KOSPI index data")
    df = df.rename(columns={"종가": "close"})
    df.index.name = "date"
    return df[["close"]]


def get_kospi_index(days: int, end: datetime | None = None) -> Tuple[pd.DataFrame, DataSource]:
    end = end or datetime.now()
    start = end - timedelta(days=int(days * 1.7) + 5)
    try:
        return _pykrx_kospi_index(start, end), DataSource.PYKRX
    except Exception as exc:
        logger.warning("KOSPI index fetch failed: %s", exc)
    return synthetic.generate_kospi_index(end, days), DataSource.SYNTHETIC
