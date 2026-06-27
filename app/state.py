"""LangGraph shared state and the dict-merge reducer used for parallel fan-out.

The three analysis agents (technical / sentiment / macro) run concurrently and
each writes to its own top-level key, but they *also* append to the shared
``debate_logs`` and ``agent_status`` maps. LangGraph requires a reducer for any
key that concurrent nodes may write — ``merge_state`` deep-merges dicts and
concatenates per-ticker debate-log lists so nothing is lost.
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, List, TypedDict


def merge_state(left: Dict[str, Any] | None, right: Dict[str, Any] | None) -> Dict[str, Any]:
    """Deep-merge two state fragments produced by parallel branches."""
    left = dict(left or {})
    right = right or {}
    for key, value in right.items():
        if key in left and isinstance(left[key], list) and isinstance(value, list):
            left[key] = left[key] + value
        elif key in left and isinstance(left[key], dict) and isinstance(value, dict):
            left[key] = merge_state(left[key], value)
        else:
            left[key] = value
    return left


class QuantState(TypedDict, total=False):
    """State object threaded through the multi-agent graph."""

    # Inputs
    tickers: List[str]
    horizon_days: int

    # Per-agent outputs (keyed by ticker unless noted)
    raw_data: Annotated[Dict[str, Any], merge_state]      # OHLCV + meta
    technical: Annotated[Dict[str, Any], merge_state]     # indicator scores/signals
    sentiment: Annotated[Dict[str, Any], merge_state]     # score + keywords
    macro: Annotated[Dict[str, Any], merge_state]         # global + sector momentum
    risk: Annotated[Dict[str, Any], merge_state]          # VaR/beta/sharpe/kelly

    # Cross-cutting
    debate_logs: Annotated[Dict[str, List[Dict[str, Any]]], merge_state]
    agent_status: Annotated[Dict[str, Any], merge_state]

    # Final products
    recommendations: List[Dict[str, Any]]
    market_summary: Dict[str, Any]
