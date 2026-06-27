"""Agent 6 — SynthesizerConsensusAgent (Lead).

Combines the four analytical sub-scores (technical, sentiment, macro, risk) via
a weighted MCDA (Multi-Criteria Decision Analysis) into a single 0–100
consensus score, ranks every candidate, and emits the final TOP-N report with
each name's full debate log and indicator block.
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List

from ..config import _market_of, settings
from ..state import QuantState

logger = logging.getLogger("quant")

AGENT = "SynthesizerConsensusAgent"

_NAMES = {
    "NVDA": "NVIDIA", "AAPL": "Apple", "MSFT": "Microsoft", "AMZN": "Amazon",
    "META": "Meta Platforms", "GOOGL": "Alphabet", "TSLA": "Tesla", "AMD": "AMD",
    "005930.KS": "Samsung Electronics", "000660.KS": "SK hynix",
    "373220.KS": "LG Energy Solution", "035420.KS": "NAVER", "035720.KS": "Kakao",
}


def _consensus(scores: Dict[str, float]) -> float:
    w = settings
    blended = (
        w.weight_technical * scores["technical"]
        + w.weight_sentiment * scores["sentiment"]
        + w.weight_macro * scores["macro"]
        + w.weight_risk * scores["risk"]
    )
    return round(blended, 2)


async def run(state: QuantState) -> Dict:
    t0 = time.perf_counter()
    horizon = state.get("horizon_days", 21)
    technical = state["technical"]
    sentiment = state["sentiment"]
    macro = state["macro"]
    risk = state["risk"]
    debate_logs = state.get("debate_logs", {})

    rows: List[Dict] = []
    for t in technical:
        agent_scores = {
            "technical": float(technical[t]["technical_score"]),
            "sentiment": float(sentiment.get(t, {}).get("score_100", 50.0)),
            "macro": float(macro.get(t, {}).get("macro_score", 50.0)),
            "risk": float(risk.get(t, {}).get("risk_score", 50.0)),
        }
        consensus = _consensus(agent_scores)
        r = risk.get(t, {})
        rows.append({
            "ticker": t,
            "name": _NAMES.get(t, t),
            "market": _market_of(t),
            "horizon_days": horizon,
            "consensus_score": consensus,
            "probability_up": r.get("probability_up", 0.5),
            "current_price": r.get("price", 0.0),
            "target_price": r.get("target_price", 0.0),
            "stop_loss": r.get("stop_loss", 0.0),
            "expected_return_pct": r.get("expected_return_pct", 0.0),
            "suggested_weight_pct": r.get("suggested_weight_pct", 0.0),
            "agent_scores": {k: round(v, 2) for k, v in agent_scores.items()},
            "indicators": {
                **technical[t]["indicators"],
                "sentiment_score": sentiment.get(t, {}).get("score", 0.0),
                "sentiment_keywords": sentiment.get(t, {}).get("keywords", []),
                "macro_momentum_21d": macro.get(t, {}).get("momentum_21d", 0.0),
                "beta": r.get("beta", 1.0),
                "sharpe": r.get("sharpe", 0.0),
                "var_95_horizon": r.get("var_95_horizon", 0.0),
                "atr": r.get("atr", 0.0),
            },
            "debate_logs": debate_logs.get(t, []),
        })

    # Rank by consensus (desc), tie-break on probability of rising.
    rows.sort(key=lambda x: (x["consensus_score"], x["probability_up"]), reverse=True)
    top = rows[: settings.top_n]
    for i, row in enumerate(top, start=1):
        row["rank"] = i

    logger.info("%s done: ranked %d, returning top %d", AGENT, len(rows), len(top))
    return {
        "recommendations": top,
        "agent_status": {
            AGENT: {
                "status": "completed",
                "detail": f"ranked {len(rows)} → top {len(top)}",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        },
    }
