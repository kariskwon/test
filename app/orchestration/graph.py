"""LangGraph DAG wiring the six agents together.

    START -> KRX_DataCollectorAgent
             -> Foreigner_Institution_FlowAgent   \
             -> TechIndicator_ExpertAgent          |-> ChiefConsensus_SynthesizerAgent -> END
             -> K_MarketSentimentAgent             |
             -> Portfolio_RiskCtrlAgent           /

Agents 2-5 fan out from the collector and run concurrently (LangGraph's
Pregel executor runs same-superstep nodes together); the synthesizer is a
fan-in node that only executes once all four have written their piece of
state. State is a plain TypedDict so each node only needs to return the
keys it owns -- LangGraph merges them into the shared state automatically.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents import data_collector, flow_agent, risk_agent, sentiment_agent, synthesizer, tech_indicator
from app.models.schemas import Top20Response

logger = logging.getLogger("krx_multi_agent.orchestration")


class PipelineState(TypedDict, total=False):
    collection: data_collector.CollectionResult
    flow_scores: Dict[str, Any]
    tech_signals: Dict[str, Any]
    sentiments: Dict[str, Any]
    risks: Dict[str, Any]
    result: Top20Response


async def _collect_node(state: PipelineState) -> PipelineState:
    collection = await data_collector.collect()
    return {"collection": collection}


async def _flow_node(state: PipelineState) -> PipelineState:
    scores = flow_agent.analyze(state["collection"])
    return {"flow_scores": scores}


async def _tech_node(state: PipelineState) -> PipelineState:
    signals = tech_indicator.analyze(state["collection"])
    return {"tech_signals": signals}


async def _sentiment_node(state: PipelineState) -> PipelineState:
    readings = await sentiment_agent.analyze(state["collection"])
    return {"sentiments": readings}


async def _risk_node(state: PipelineState) -> PipelineState:
    risks = risk_agent.analyze(state["collection"])
    return {"risks": risks}


async def _synthesize_node(state: PipelineState) -> PipelineState:
    result = synthesizer.synthesize(
        state["collection"], state["flow_scores"], state["tech_signals"], state["sentiments"], state["risks"]
    )
    return {"result": result}


def build_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("collect", _collect_node)
    graph.add_node("flow", _flow_node)
    graph.add_node("tech", _tech_node)
    graph.add_node("sentiment", _sentiment_node)
    graph.add_node("risk", _risk_node)
    graph.add_node("synthesize", _synthesize_node)

    graph.add_edge(START, "collect")
    for branch in ("flow", "tech", "sentiment", "risk"):
        graph.add_edge("collect", branch)
        graph.add_edge(branch, "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()


_compiled_graph = None


def get_compiled_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


async def run_pipeline() -> Top20Response:
    graph = get_compiled_graph()
    logger.info("KRX Top20 multi-agent pipeline starting")
    initial_state: PipelineState = {"flow_scores": {}, "tech_signals": {}, "sentiments": {}, "risks": {}}
    final_state: PipelineState = await graph.ainvoke(initial_state)
    logger.info(
        "Pipeline complete: %d tickers scanned, %d in final Top list",
        final_state["collection"].tickers.__len__(),
        len(final_state["result"].results),
    )
    return final_state["result"]
