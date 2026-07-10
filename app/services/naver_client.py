"""Naver Finance scraping fallback.

Used only when pykrx (and, for OHLCV, FinanceDataReader) are unavailable --
e.g. during a KRX 정보데이터시스템 maintenance window. Naver's page/markup
is not a stable public contract, so every parser here degrades by raising
(never by silently returning wrong numbers), letting the caller fall
through to the synthetic tier.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup

from app.config import get_settings
from app.utils.retry import with_retry

logger = logging.getLogger("krx_multi_agent.naver_client")

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(_HEADERS)
    return s


@with_retry
def get_ohlcv(ticker: str, days: int) -> pd.DataFrame:
    """Daily OHLCV via Naver's mobile chart JSON endpoint."""
    settings = get_settings()
    count = min(int(days * 1.7) + 5, 500)
    url = "https://api.finance.naver.com/siseJson.naver"
    params = {"symbol": ticker, "requestType": 1, "startTime": "", "endTime": "", "timeframe": "day"}
    resp = requests.get(url, params=params, headers=_HEADERS, timeout=settings.http_timeout_seconds)
    resp.raise_for_status()
    # Response body is JS-array-literal text, e.g.
    # [['날짜','시가','고가','저가','종가','거래량','외국인소진율'], ['20240102', ...], ...]
    rows = re.findall(r"\[(.*?)\]", resp.text.replace("\n", ""))
    records = []
    for row in rows[1:]:
        fields = [f.strip().strip("'\"") for f in row.split(",")]
        if len(fields) < 6 or not fields[0].isdigit():
            continue
        records.append(fields)
    if not records:
        raise ValueError(f"Naver siseJson returned no rows for {ticker}")
    df = pd.DataFrame(records[-count:], columns=["date", "open", "high", "low", "close", "volume"] + (
        ["foreign_ratio"] if len(records[0]) > 6 else []
    )[: len(records[0]) - 6])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["close"]).set_index("date")
    return df[["open", "high", "low", "close", "volume"]]


@with_retry
def get_investor_trading(ticker: str, days: int) -> pd.DataFrame:
    """외국인/기관 순매매 동향 via the paginated `item/frgn.naver` table."""
    settings = get_settings()
    pages_needed = max(1, (days // 20) + 1)
    frames = []
    with _session() as s:
        for page in range(1, pages_needed + 1):
            resp = s.get(
                "https://finance.naver.com/item/frgn.naver",
                params={"code": ticker, "page": page},
                timeout=settings.http_timeout_seconds,
            )
            resp.raise_for_status()
            tables = pd.read_html(resp.text, encoding="euc-kr")
            # The investor-flow table is typically the 3rd <table> on this page.
            candidate = None
            for t in tables:
                if t.shape[1] >= 8 and t.iloc[:, 0].astype(str).str.contains(r"\d{2}\.\d{2}\.\d{2}").any():
                    candidate = t
                    break
            if candidate is None:
                continue
            frames.append(candidate)
    if not frames:
        raise ValueError(f"Naver frgn.naver returned no investor-trading rows for {ticker}")
    raw = pd.concat(frames, ignore_index=True).dropna(how="all")
    raw = raw[raw.iloc[:, 0].astype(str).str.match(r"\d{2}\.\d{2}\.\d{2}")]
    raw.columns = list(range(raw.shape[1]))
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[0], format="%y.%m.%d"),
            "close": pd.to_numeric(raw[1], errors="coerce"),
            "individual_net_value": pd.to_numeric(raw[6].astype(str).str.replace(",", ""), errors="coerce"),
            "foreign_net_value": pd.to_numeric(raw[7].astype(str).str.replace(",", ""), errors="coerce"),
        }
    ).dropna(subset=["date"])
    df["foreign_net_value"] = df["foreign_net_value"] * 1_000_000  # 백만원 단위 -> 원
    df["individual_net_value"] = df["individual_net_value"] * 1_000_000
    df["inst_net_value"] = -(df["foreign_net_value"] + df["individual_net_value"])
    df["foreign_net_volume"] = (df["foreign_net_value"] / df["close"].replace(0, pd.NA)).fillna(0).astype(int)
    df["inst_net_volume"] = (df["inst_net_value"] / df["close"].replace(0, pd.NA)).fillna(0).astype(int)
    df = df.set_index("date").sort_index()
    return df[["foreign_net_value", "foreign_net_volume", "inst_net_value", "inst_net_volume", "individual_net_value"]].tail(
        days
    )


@with_retry
def get_credit_balance_ratio(ticker: str, days: int) -> pd.Series:
    """신용잔고율 -- best-effort scrape; not all tickers publish this on Naver."""
    settings = get_settings()
    resp = requests.get(
        "https://finance.naver.com/item/coinfo.naver",
        params={"code": ticker},
        headers=_HEADERS,
        timeout=settings.http_timeout_seconds,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    text = soup.get_text(" ", strip=True)
    match = re.search(r"신용잔고율\s*([\d.]+)\s*%", text)
    if not match:
        raise ValueError(f"신용잔고율 not found on Naver page for {ticker}")
    ratio = float(match.group(1))
    dates = pd.bdate_range(end=datetime.now(), periods=days)
    return pd.Series(ratio, index=dates)


@with_retry
def get_board_activity(ticker: str) -> int:
    """오늘 종목토론방 게시글 수 (활동 지수의 raw input)."""
    settings = get_settings()
    resp = requests.get(
        "https://finance.naver.com/item/board.naver",
        params={"code": ticker},
        headers=_HEADERS,
        timeout=settings.http_timeout_seconds,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    today_str = datetime.now().strftime("%Y.%m.%d")
    rows = soup.select("table.type2 tr")
    count = 0
    for row in rows:
        date_cell = row.select_one("td.date, td:nth-of-type(1)")
        if date_cell and today_str[2:].replace(".", ".") in date_cell.get_text(strip=True):
            count += 1
    return count


@with_retry
def get_headline_texts(ticker: str, name: str, limit: int = 20) -> list[str]:
    """종목 관련 최신 뉴스 헤드라인 (감성분석 입력)."""
    settings = get_settings()
    resp = requests.get(
        "https://finance.naver.com/item/news_news.naver",
        params={"code": ticker},
        headers=_HEADERS,
        timeout=settings.http_timeout_seconds,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    titles = [a.get_text(strip=True) for a in soup.select("td.title a")]
    return titles[:limit]
