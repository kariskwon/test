"""Runtime configuration and the candidate ticker universe."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

load_dotenv()


# ── Candidate universe ────────────────────────────────────────────────
# A curated short-term-momentum watchlist spanning the US market (NYSE/Nasdaq)
# and the Korean market (KOSPI/KOSDAQ, Yahoo suffix ``.KS`` / ``.KQ``).
# The SynthesizerConsensusAgent ranks these down to the final TOP 20.
US_UNIVERSE: List[str] = [
    "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AMD",
    "AVGO", "NFLX", "CRM", "ADBE", "COST", "PLTR", "MU", "SMCI",
    "QQQ", "SPY", "SOXX", "ARKK",
]

KR_UNIVERSE: List[str] = [
    "005930.KS",  # Samsung Electronics
    "000660.KS",  # SK hynix
    "373220.KS",  # LG Energy Solution
    "207940.KS",  # Samsung Biologics
    "005380.KS",  # Hyundai Motor
    "035420.KS",  # NAVER
    "035720.KS",  # Kakao
    "051910.KS",  # LG Chem
    "006400.KS",  # Samsung SDI
    "247540.KQ",  # Ecopro BM
    "091990.KQ",  # Celltrion Healthcare
    "122630.KS",  # KODEX Leverage ETF
]

DEFAULT_UNIVERSE: List[str] = US_UNIVERSE + KR_UNIVERSE


def _market_of(ticker: str) -> str:
    """Classify a ticker as a US or KR instrument by its Yahoo suffix."""
    return "KR" if ticker.endswith((".KS", ".KQ")) else "US"


@dataclass
class Settings:
    """Process-wide settings, populated from the environment."""

    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    sentiment_model: str = field(default_factory=lambda: os.getenv("QUANT_SENTIMENT_MODEL", "claude-opus-4-8"))
    alphavantage_api_key: str = field(default_factory=lambda: os.getenv("ALPHAVANTAGE_API_KEY", ""))
    horizon_days: int = field(default_factory=lambda: int(os.getenv("QUANT_HORIZON_DAYS", "21")))
    lookback_days: int = field(default_factory=lambda: int(os.getenv("QUANT_LOOKBACK_DAYS", "400")))
    force_offline: bool = field(default_factory=lambda: os.getenv("QUANT_FORCE_OFFLINE", "0") == "1")

    # MCDA weights for the final consensus (must sum to 1.0).
    weight_technical: float = 0.35
    weight_sentiment: float = 0.20
    weight_macro: float = 0.20
    weight_risk: float = 0.25

    top_n: int = 20

    @property
    def has_llm(self) -> bool:
        return bool(self.anthropic_api_key)


settings = Settings()
