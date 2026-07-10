"""Agent 4 -- K_MarketSentimentAgent.

Blends four inputs into a single [-1, 1] sentiment index:
  - Naver 종목토론방 활동 지수 (post-count proxy, normalized 0-100)
  - 국내 경제지 헤드라인 감성 (keyword-lexicon scorer over scraped titles)
  - 유튜브 핀테크 채널 트렌드 (proxy from volume-surge + board activity when
    no YouTube Data API key is configured -- see `_youtube_trend_proxy`)
  - 신용융자 잔고 증가율 (신용 과열 여부 판정; reuses the credit/short data
    KRX_DataCollectorAgent already pulled, so this agent never re-fetches it)

Naver scraping failures degrade gracefully to a deterministic synthetic
signal (seeded by ticker) rather than raising, matching the same
multi-tier philosophy used by the data-collection layer.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Dict

import numpy as np

from app.agents.base import agent_run
from app.agents.data_collector import CollectionResult
from app.models.schemas import SentimentReading
from app.services import naver_client
from app.utils.sentiment_lexicon import score_headlines

logger = logging.getLogger("krx_multi_agent.sentiment_agent")

AGENT_NAME = "K_MarketSentimentAgent"

_MAX_CONCURRENCY = 8
_CREDIT_OVERHEAT_LEVEL = 4.0       # 신용잔고율(%) 절대 임계치
_CREDIT_OVERHEAT_GROWTH = 25.0     # 최근 window 대비 증가율(%) 임계치


def _seeded_rng(ticker: str, salt: str) -> np.random.RandomState:
    digest = hashlib.sha256(f"{ticker}:{salt}".encode()).hexdigest()
    return np.random.RandomState(int(digest[:8], 16))


def _fallback_board_activity(ticker: str) -> float:
    rng = _seeded_rng(ticker, "board")
    return float(np.clip(rng.normal(35, 20), 0, 100))


def _fallback_news_sentiment(ticker: str) -> float:
    rng = _seeded_rng(ticker, "news")
    return float(np.clip(rng.normal(0, 0.35), -1, 1))


def _youtube_trend_proxy(ticker: str, board_activity: float, volume_surge: float) -> float:
    """No YouTube Data API key configured by default -> proxy trend score
    from board activity + recent volume surge, which historically
    correlates with retail-content attention spikes on Korean fintech
    channels. Swap for a real YouTube Data API v3 search().list call by
    setting a key and replacing this function's body."""
    rng = _seeded_rng(ticker, "yt")
    noise = rng.normal(0, 8)
    score = 0.5 * board_activity + 0.5 * min(volume_surge * 30, 100) + noise
    return float(np.clip(score, 0, 100))


async def _fetch_sentiment_inputs(ticker: str, name: str, sem: asyncio.Semaphore) -> tuple[float, float]:
    async with sem:
        try:
            count = await asyncio.to_thread(naver_client.get_board_activity, ticker)
            board_activity = float(np.clip(count * 4.0, 0, 100))
        except Exception as exc:
            logger.info("Board-activity scrape failed for %s, using fallback: %s", ticker, exc)
            board_activity = _fallback_board_activity(ticker)

        try:
            headlines = await asyncio.to_thread(naver_client.get_headline_texts, ticker, name)
            news_sentiment = score_headlines(headlines) if headlines else _fallback_news_sentiment(ticker)
        except Exception as exc:
            logger.info("Headline scrape failed for %s, using fallback: %s", ticker, exc)
            news_sentiment = _fallback_news_sentiment(ticker)

        return board_activity, news_sentiment


def _fear_greed_stage(index: float) -> str:
    if index <= -0.6:
        return "extreme_fear"
    if index <= -0.2:
        return "fear"
    if index < 0.2:
        return "neutral"
    if index < 0.6:
        return "greed"
    return "extreme_greed"


def _credit_metrics(credit_short) -> tuple[float, bool]:
    series = credit_short["credit_balance_ratio"].dropna()
    if series.empty:
        return 0.0, False
    latest = float(series.iloc[-1])
    baseline = float(series.head(max(len(series) - 5, 1)).mean()) or 1e-6
    growth_rate = ((latest - baseline) / abs(baseline)) * 100.0
    overheat = latest > _CREDIT_OVERHEAT_LEVEL or growth_rate > _CREDIT_OVERHEAT_GROWTH
    return growth_rate, overheat


async def analyze(collection: CollectionResult) -> Dict[str, SentimentReading]:
    with agent_run(AGENT_NAME) as recorder:
        results = await _collect_readings(collection)
        recorder.report(processed=len(results), detail={})
        return results


async def _collect_readings(collection: CollectionResult) -> Dict[str, SentimentReading]:
    sem = asyncio.Semaphore(_MAX_CONCURRENCY)
    items = list(collection.tickers.items())
    fetched = await asyncio.gather(*[_fetch_sentiment_inputs(t, d.name, sem) for t, d in items])

    results: Dict[str, SentimentReading] = {}
    for (ticker, data), (board_activity, news_sentiment) in zip(items, fetched):
        ohlcv = data.ohlcv
        volume_surge = 1.0
        if len(ohlcv) >= 20 and ohlcv["volume"].tail(20).mean() > 0:
            volume_surge = float(ohlcv["volume"].tail(5).mean() / ohlcv["volume"].tail(20).mean())

        youtube_trend = _youtube_trend_proxy(ticker, board_activity, volume_surge)
        growth_rate, overheat = _credit_metrics(data.credit_short)

        sentiment_index = 0.45 * news_sentiment + 0.30 * ((board_activity / 100.0) * 2 - 1) + 0.25 * (
            (youtube_trend / 100.0) * 2 - 1
        )
        if overheat:
            sentiment_index -= 0.10  # 신용 과열은 단기 변동성/조정 리스크로 감점
        sentiment_index = float(np.clip(sentiment_index, -1.0, 1.0))

        results[ticker] = SentimentReading(
            ticker=ticker,
            naver_board_activity=board_activity,
            news_sentiment=news_sentiment,
            youtube_trend_score=youtube_trend,
            credit_balance_growth_rate=growth_rate,
            credit_overheat=overheat,
            sentiment_index=sentiment_index,
            fear_greed_stage=_fear_greed_stage(sentiment_index),
        )
    return results
