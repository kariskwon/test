"""LangGraph workflow assembling the six-agent swarm.

Topology::

                         ┌─▶ technical ─┐
    data_collector ──────┼─▶ sentiment ─┼──▶ risk ──▶ synthesizer ──▶ END
                         └─▶ macro ─────┘

The three analysis agents run concurrently after collection; ``risk`` is a join
point (LangGraph waits for all three predecessors) and the lead synthesizer
produces the ranked TOP-N report.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from langgraph.graph import END, StateGraph

from .agents import data_collector, macro, risk, sentiment, synthesizer, technical
from .state import QuantState

logger = logging.getLogger("quant")


@lru_cache(maxsize=1)
def build_graph():
    """Compile (once) and return the executable multi-agent graph."""
    g = StateGraph(QuantState)

    g.add_node("data_collector", data_collector.run)
    g.add_node("technical", technical.run)
    g.add_node("sentiment", sentiment.run)
    g.add_node("macro", macro.run)
    g.add_node("risk", risk.run)
    g.add_node("synthesizer", synthesizer.run)

    g.set_entry_point("data_collector")

    # Fan-out: collection → the three analysis agents (run in parallel).
    for branch in ("technical", "sentiment", "macro"):
        g.add_edge("data_collector", branch)
        g.add_edge(branch, "risk")  # fan-in / join at risk evaluation

    g.add_edge("risk", "synthesizer")
    g.add_edge("synthesizer", END)

    compiled = g.compile()
    logger.info("Quant multi-agent graph compiled.")
    return compiled
