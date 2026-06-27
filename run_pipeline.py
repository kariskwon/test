"""Standalone CLI: run the multi-agent pipeline once and print the TOP-20.

Usage::

    python run_pipeline.py                 # default US+KR universe
    QUANT_FORCE_OFFLINE=1 python run_pipeline.py   # no network needed
"""
from __future__ import annotations

import asyncio
import json
import logging

from app.config import DEFAULT_UNIVERSE, settings
from app.graph import build_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


async def main() -> None:
    graph = build_graph()
    state = {
        "tickers": DEFAULT_UNIVERSE,
        "horizon_days": settings.horizon_days,
        "raw_data": {}, "technical": {}, "sentiment": {},
        "macro": {}, "risk": {}, "debate_logs": {}, "agent_status": {},
    }
    result = await graph.ainvoke(state)
    recs = result["recommendations"]

    print("\n" + "=" * 78)
    print(f"  TOP {len(recs)} short-term upside candidates "
          f"(horizon {settings.horizon_days}d) — market regime: "
          f"{result['market_summary'].get('regime')}")
    print("=" * 78)
    print(f"{'#':>2}  {'TICKER':<11} {'MKT':<3} {'SCORE':>6} {'P(up)':>6} "
          f"{'EXP%':>6} {'WGT%':>5}  NAME")
    for r in recs:
        print(f"{r['rank']:>2}  {r['ticker']:<11} {r['market']:<3} "
              f"{r['consensus_score']:>6.1f} {r['probability_up']:>6.0%} "
              f"{r['expected_return_pct']:>6.1f} {r['suggested_weight_pct']:>5.1f}  {r['name']}")

    print("\nTop pick — full JSON debate record:")
    print(json.dumps(recs[0], indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    asyncio.run(main())
