# Multi-Agent Quant Stock Recommender 🦾📈

A backend system and data pipeline that ranks the **TOP 20 US / Korean stocks &
ETFs** with the highest probability of a short-term (~1 month) rise, using a
**six-agent collaborative swarm** orchestrated with **LangGraph** and powered by
**Anthropic Claude (`claude-opus-4-8`)** for market-sentiment analysis.

The system is **immediately runnable** — every external dependency (market data,
news, the LLM) has a graceful fallback, so it produces a complete ranked report
even with no API key and no network access.

---

## 1. The Six-Agent Architecture

| # | Agent | Role | Output |
|---|-------|------|--------|
| 1 | **DataCollectorAgent** | Async OHLCV download (Yahoo Finance) + VWAP, with exponential-backoff retries and synthetic-data fallback | Cleaned OHLCV+VWAP DataFrame |
| 2 | **TechnicalIndicatorAgent** | RSI, MACD (divergence/histogram), Bollinger (squeeze & %B), Ichimoku Cloud, ATR/Keltner, Slow Stochastic, Volume Profile | Indicator scores + signal vector |
| 3 | **SentimentSensingAgent** | Headline ingestion + **Claude** sentiment scoring (heuristic fallback) | Score −1…+1 + keywords |
| 4 | **MacroEconomicAgent** | US10Y, DXY, VIX, Fear&Greed proxy, sector momentum | Macro weight + momentum score |
| 5 | **RiskEvaluationAgent** | VaR (95%), Beta, Sharpe, **Kelly** sizing, stop-loss / target | Risk score + price boundaries |
| 6 | **SynthesizerConsensusAgent** *(Lead)* | Weighted **MCDA** fusion of all sub-scores | Ranked TOP-20 JSON report |

**Workflow graph** (LangGraph, async, with a parallel fan-out):

```
                     ┌─▶ TechnicalIndicator ─┐
 DataCollector ──────┼─▶ SentimentSensing  ──┼──▶ RiskEvaluation ──▶ Synthesizer ──▶ TOP 20
                     └─▶ MacroEconomic ──────┘
```

---

## 2. Quick Start

```bash
# 1. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. (optional) configure the LLM + settings
cp .env.example .env        # add ANTHROPIC_API_KEY for live Claude sentiment

# 3a. Run once from the CLI (works fully offline)
QUANT_FORCE_OFFLINE=1 python run_pipeline.py

# 3b. Or start the REST API
uvicorn app.main:app --reload --port 8000
```

> **No API key?** The `SentimentSensingAgent` automatically falls back to a
> deterministic lexical heuristic. **No network?** Set `QUANT_FORCE_OFFLINE=1`
> (or just let the live fetch fail) and the `DataCollectorAgent` synthesises a
> realistic GBM price series so the whole pipeline still produces a TOP-20.

---

## 3. REST API

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/recommendations` | Run the swarm; returns ranked TOP-N (`{tickers?, horizon_days?, top_n?}` body, all optional) |
| `GET`  | `/api/v1/recommendations` | Most recent run (cached) |
| `GET`  | `/api/v1/agent-status` | Per-agent status + timing |
| `GET`  | `/api/v1/market-summary` | Macro regime snapshot |

Interactive docs at **`http://localhost:8000/docs`**.

```bash
curl -X POST http://localhost:8000/api/v1/recommendations \
     -H 'content-type: application/json' -d '{"horizon_days": 21}'
```

### Response shape (per recommendation)

Each entry carries the consensus score, price targets, every agent's numeric
sub-score, the full **indicator block**, and the per-agent **debate logs**:

```jsonc
{
  "rank": 1,
  "ticker": "NVDA",
  "name": "NVIDIA",
  "market": "US",
  "horizon_days": 21,
  "consensus_score": 84.2,
  "probability_up": 0.63,
  "current_price": 121.4,
  "target_price": 134.8,
  "stop_loss": 112.1,
  "expected_return_pct": 11.0,
  "suggested_weight_pct": 8.5,
  "agent_scores": { "technical": 81.0, "sentiment": 72.0, "macro": 66.0, "risk": 70.5 },
  "indicators": { "rsi": 58.1, "macd_histogram": 0.42, "ichimoku_above_cloud": true, "...": "..." },
  "debate_logs": [
    { "agent": "TechnicalIndicatorAgent", "stance": "bullish", "score": 81.0, "opinion": "Signal BUY (4/5 bullish)..." },
    { "agent": "SentimentSensingAgent",  "stance": "bullish", "score": 72.0, "opinion": "Sentiment +0.44 via claude..." },
    { "agent": "MacroEconomicAgent",     "stance": "neutral", "score": 66.0, "opinion": "Regime 'risk-on'..." },
    { "agent": "RiskEvaluationAgent",    "stance": "bullish", "score": 70.5, "opinion": "Sharpe 1.8, Kelly 8.5%..." }
  ]
}
```

---

## 4. Technical & Mathematical Notes

* **Indicators** use real formulas via `pandas-ta`, each with a vectorised
  manual fallback (`app/indicators.py`) — no magic constants.
* **Risk** uses historical + parametric VaR (conservative min), covariance
  Beta, annualised Sharpe, and continuous **Kelly** `f* = μ/σ²` (capped 0–25%).
* **Concurrency**: every agent is `async`; the three analysis agents run in
  parallel and per-ticker work is dispatched with `asyncio.gather`.
* **Resilience**: all outbound calls are wrapped in an exponential-backoff
  decorator with full jitter (`app/utils.async_retry`) to absorb API rate limits.
* **Consensus**: MCDA weights (technical 0.35 / risk 0.25 / sentiment 0.20 /
  macro 0.20) are configurable in `app/config.py`.

---

## 5. Disclaimer

This is an engineering/research artifact, **not investment advice**. Markets are
risky; do your own due diligence.
