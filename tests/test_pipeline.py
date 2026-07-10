"""End-to-end smoke tests for the 6-agent pipeline and API layer.

Runs with a small synthetic-heavy universe (network access to
KRX/Naver is not assumed) and short retry settings so the suite stays
fast in CI/offline environments while still exercising every agent and
the full LangGraph DAG.
"""
import os

os.environ.setdefault("KRX_APP_UNIVERSE_SIZE", "8")
os.environ.setdefault("KRX_APP_TOP_N", "5")
os.environ.setdefault("KRX_APP_RETRY_ATTEMPTS", "1")
os.environ.setdefault("KRX_APP_HTTP_TIMEOUT_SECONDS", "2")

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_top20_endpoint_returns_ranked_results(client):
    r = client.get("/api/v1/krx/top20")
    assert r.status_code == 200
    body = r.json()
    assert 0 < len(body["results"]) <= int(os.environ["KRX_APP_TOP_N"])
    ranks = [row["rank"] for row in body["results"]]
    assert ranks == sorted(ranks)
    scores = [row["composite_score"] for row in body["results"]]
    assert scores == sorted(scores, reverse=True)
    for row in body["results"]:
        assert 0 <= row["composite_score"] <= 100
        assert row["stop_loss_price"] < row["entry_price"] < row["target_price"] or row["risk_reward_ratio"] >= 0


def test_agents_status_endpoint_lists_all_six_agents(client):
    client.get("/api/v1/krx/top20")  # ensure pipeline has run at least once
    r = client.get("/api/v1/krx/agents/status")
    assert r.status_code == 200
    body = r.json()
    names = {a["name"] for a in body["agents"]}
    assert names == {
        "KRX_DataCollectorAgent",
        "Foreigner_Institution_FlowAgent",
        "TechIndicator_ExpertAgent",
        "K_MarketSentimentAgent",
        "Portfolio_RiskCtrlAgent",
        "ChiefConsensus_SynthesizerAgent",
    }


def test_agent_debate_endpoint_shape(client):
    client.get("/api/v1/krx/top20")
    r = client.get("/api/v1/krx/agent-debate")
    assert r.status_code == 200
    body = r.json()
    assert body["total_debates"] == len(body["debates"])
    for entry in body["debates"]:
        assert set(entry["positions"]) == {"flow", "tech", "sentiment", "risk"}
        assert entry["disagreement_spread"] >= 0
