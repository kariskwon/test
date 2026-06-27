"""Agent 3 — SentimentSensingAgent.

Gathers recent headlines (Yahoo Finance news, with a synthetic fallback) and
scores market psychology with an LLM (Anthropic Claude, ``claude-opus-4-8``).
The model returns a structured JSON verdict per ticker: a sentiment score in
[-1, +1] plus the salient keywords. Without an API key (or on network failure)
a deterministic lexical heuristic provides a graceful fallback.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Dict, List

from ..config import settings
from ..state import QuantState
from ..utils import async_retry, clamp

logger = logging.getLogger("quant")

AGENT = "SentimentSensingAgent"

_POSITIVE = {"beat", "surge", "record", "upgrade", "growth", "rally", "bullish",
             "outperform", "strong", "breakout", "demand", "expansion", "buyback"}
_NEGATIVE = {"miss", "plunge", "downgrade", "lawsuit", "probe", "weak", "bearish",
             "recall", "cut", "layoff", "slump", "warning", "selloff", "default"}

_SYNTHETIC_HEADLINES = [
    "{t} posts quarterly results ahead of analyst expectations",
    "Analysts debate {t} valuation as momentum builds",
    "{t} unveils new product roadmap; demand outlook discussed",
    "Institutional flows into {t} rise amid sector rotation",
    "Macro headwinds weigh on {t} despite resilient guidance",
]


async def _fetch_headlines(ticker: str) -> List[str]:
    """Pull recent headlines from yfinance; fall back to synthetic ones."""
    if settings.force_offline:
        return [h.format(t=ticker) for h in _SYNTHETIC_HEADLINES]
    try:
        import yfinance as yf

        def _blocking() -> List[str]:
            news = yf.Ticker(ticker).news or []
            titles = [n.get("title") or n.get("content", {}).get("title", "") for n in news]
            return [t for t in titles if t][:8]

        titles = await asyncio.to_thread(_blocking)
        return titles or [h.format(t=ticker) for h in _SYNTHETIC_HEADLINES]
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s: headline fetch failed for %s (%s)", AGENT, ticker, exc)
        return [h.format(t=ticker) for h in _SYNTHETIC_HEADLINES]


def _heuristic(headlines: List[str]) -> Dict:
    text = " ".join(headlines).lower()
    pos = sum(text.count(w) for w in _POSITIVE)
    neg = sum(text.count(w) for w in _NEGATIVE)
    total = pos + neg
    score = (pos - neg) / total if total else 0.0
    keywords = sorted({w for w in (_POSITIVE | _NEGATIVE) if w in text})[:5]
    return {"score": clamp(score, -1.0, 1.0), "keywords": keywords or ["neutral"], "engine": "heuristic"}


@async_retry(attempts=3, base_delay=2.0, max_delay=12.0)
async def _llm_batch(client, items: Dict[str, List[str]]) -> Dict[str, Dict]:
    """Score a batch of tickers in a single Claude call (structured JSON out)."""
    payload = {t: heads for t, heads in items.items()}
    prompt = (
        "You are a financial sentiment analyst. For each ticker below, read the "
        "headlines and judge near-term (1-month) market sentiment.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Return ONLY JSON mapping each ticker to "
        '{\"score\": <float -1..1>, \"keywords\": [<up to 5 strings>]}.'
    )
    schema = {
        "type": "object",
        "additionalProperties": {
            "type": "object",
            "properties": {
                "score": {"type": "number"},
                "keywords": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["score", "keywords"],
            "additionalProperties": False,
        },
    }
    resp = await client.messages.create(
        model=settings.sentiment_model,
        max_tokens=2000,
        output_config={"format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": prompt}],
    )
    text = next((b.text for b in resp.content if b.type == "text"), "{}")
    parsed = json.loads(text)
    out: Dict[str, Dict] = {}
    for t in items:
        entry = parsed.get(t, {})
        out[t] = {
            "score": clamp(float(entry.get("score", 0.0)), -1.0, 1.0),
            "keywords": [str(k) for k in entry.get("keywords", [])][:5] or ["neutral"],
            "engine": "claude",
        }
    return out


async def run(state: QuantState) -> Dict:
    t0 = time.perf_counter()
    tickers: List[str] = list(state["raw_data"].keys())

    headlines = dict(zip(tickers, await asyncio.gather(*(_fetch_headlines(t) for t in tickers))))

    engine = "heuristic"
    scored: Dict[str, Dict] = {}
    if settings.has_llm:
        try:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(api_key=settings.anthropic_api_key)
            # Batch in chunks to keep each prompt compact.
            chunk = 12
            keys = list(headlines.keys())
            for i in range(0, len(keys), chunk):
                sub = {k: headlines[k] for k in keys[i:i + chunk]}
                scored.update(await _llm_batch(client, sub))
            engine = "claude"
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: LLM path failed (%s) — falling back to heuristic", AGENT, exc)
            scored = {}

    for t in tickers:
        if t not in scored:
            scored[t] = _heuristic(headlines[t])

    sentiment = {
        t: {
            "score": round(scored[t]["score"], 3),
            "score_100": round((scored[t]["score"] + 1) * 50, 2),
            "keywords": scored[t]["keywords"],
            "engine": scored[t]["engine"],
            "headline_count": len(headlines[t]),
        }
        for t in tickers
    }

    debate = {
        t: [{
            "agent": AGENT,
            "stance": "bullish" if sentiment[t]["score"] > 0.15 else ("bearish" if sentiment[t]["score"] < -0.15 else "neutral"),
            "score": sentiment[t]["score_100"],
            "opinion": (
                f"Sentiment {sentiment[t]['score']:+.2f} via {sentiment[t]['engine']} "
                f"({sentiment[t]['headline_count']} headlines); "
                f"themes: {', '.join(sentiment[t]['keywords'])}."
            ),
        }]
        for t in tickers
    }

    logger.info("%s done: %d tickers via %s", AGENT, len(sentiment), engine)
    return {
        "sentiment": sentiment,
        "debate_logs": debate,
        "agent_status": {
            AGENT: {
                "status": "completed",
                "detail": f"{len(sentiment)} tickers via {engine}",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        },
    }
