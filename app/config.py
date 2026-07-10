"""Application configuration.

All tunables (universe size, AHP weights, scheduler time, data-source
timeouts) live here so agents never hardcode magic numbers.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="KRX_APP_", extra="ignore")

    # --- Universe -----------------------------------------------------
    universe_size: int = 60          # number of candidate tickers scanned per run
    top_n: int = 20                  # size of the final ranked output

    # --- Data collection ------------------------------------------------
    ohlcv_lookback_days: int = 60    # trading-day window pulled for OHLCV/investor flow
    http_timeout_seconds: float = 10.0
    retry_attempts: int = 4
    retry_backoff_base: float = 1.5  # seconds, exponential base

    # --- AHP weights for ChiefConsensus_SynthesizerAgent -----------------
    weight_flow: float = 0.35
    weight_tech: float = 0.25
    weight_sentiment: float = 0.15
    weight_risk: float = 0.25

    # --- Debate thresholds ------------------------------------------------
    debate_disagreement_threshold: float = 30.0  # score-point spread that triggers a debate
    debate_conflict_penalty: float = 0.08         # composite score haircut per unresolved conflict

    # --- Risk model -------------------------------------------------------
    risk_free_rate_annual: float = 0.032   # ~KOFR/CD91 proxy
    var_confidence: float = 0.95
    kelly_fraction_cap: float = 0.25       # cap "full Kelly" position sizing (half/quarter-Kelly discipline)
    atr_stop_multiplier: float = 2.0
    atr_target_multiplier: float = 3.0     # -> default 1.5 R:R

    # --- Scheduler ----------------------------------------------------
    publish_hour_kst: int = 8
    publish_minute_kst: int = 30
    timezone: str = "Asia/Seoul"

    # --- External API keys (optional; system degrades gracefully) --------
    kis_app_key: str = ""
    kis_app_secret: str = ""
    nh_api_key: str = ""

    @property
    def ahp_weights(self) -> dict:
        return {
            "flow": self.weight_flow,
            "tech": self.weight_tech,
            "sentiment": self.weight_sentiment,
            "risk": self.weight_risk,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()


# A small, liquid, sector-diversified KOSPI/KOSDAQ universe used whenever a
# live full-market ticker list cannot be retrieved (network outage, KRX
# maintenance window, etc). Kept short and explicit rather than an opaque
# external file so the service is runnable offline out of the box.
FALLBACK_UNIVERSE: List[dict] = [
    {"ticker": "005930", "name": "삼성전자", "market": "KOSPI"},
    {"ticker": "000660", "name": "SK하이닉스", "market": "KOSPI"},
    {"ticker": "373220", "name": "LG에너지솔루션", "market": "KOSPI"},
    {"ticker": "207940", "name": "삼성바이오로직스", "market": "KOSPI"},
    {"ticker": "005380", "name": "현대차", "market": "KOSPI"},
    {"ticker": "000270", "name": "기아", "market": "KOSPI"},
    {"ticker": "035420", "name": "NAVER", "market": "KOSPI"},
    {"ticker": "035720", "name": "카카오", "market": "KOSPI"},
    {"ticker": "005490", "name": "POSCO홀딩스", "market": "KOSPI"},
    {"ticker": "051910", "name": "LG화학", "market": "KOSPI"},
    {"ticker": "068270", "name": "셀트리온", "market": "KOSPI"},
    {"ticker": "006400", "name": "삼성SDI", "market": "KOSPI"},
    {"ticker": "012330", "name": "현대모비스", "market": "KOSPI"},
    {"ticker": "105560", "name": "KB금융", "market": "KOSPI"},
    {"ticker": "055550", "name": "신한지주", "market": "KOSPI"},
    {"ticker": "096770", "name": "SK이노베이션", "market": "KOSPI"},
    {"ticker": "066570", "name": "LG전자", "market": "KOSPI"},
    {"ticker": "028260", "name": "삼성물산", "market": "KOSPI"},
    {"ticker": "329180", "name": "HD현대중공업", "market": "KOSPI"},
    {"ticker": "012450", "name": "한화에어로스페이스", "market": "KOSPI"},
    {"ticker": "086520", "name": "에코프로", "market": "KOSDAQ"},
    {"ticker": "247540", "name": "에코프로비엠", "market": "KOSDAQ"},
    {"ticker": "196170", "name": "알테오젠", "market": "KOSDAQ"},
    {"ticker": "028300", "name": "HLB", "market": "KOSDAQ"},
    {"ticker": "323410", "name": "카카오뱅크", "market": "KOSPI"},
    {"ticker": "259960", "name": "크래프톤", "market": "KOSPI"},
    {"ticker": "009150", "name": "삼성전기", "market": "KOSPI"},
    {"ticker": "017670", "name": "SK텔레콤", "market": "KOSPI"},
    {"ticker": "033780", "name": "KT&G", "market": "KOSPI"},
    {"ticker": "316140", "name": "우리금융지주", "market": "KOSPI"},
    {"ticker": "086790", "name": "하나금융지주", "market": "KOSPI"},
    {"ticker": "003550", "name": "LG", "market": "KOSPI"},
    {"ticker": "034020", "name": "두산에너빌리티", "market": "KOSPI"},
    {"ticker": "015760", "name": "한국전력", "market": "KOSPI"},
    {"ticker": "010130", "name": "고려아연", "market": "KOSPI"},
    {"ticker": "011200", "name": "HMM", "market": "KOSPI"},
    {"ticker": "032830", "name": "삼성생명", "market": "KOSPI"},
    {"ticker": "018260", "name": "삼성에스디에스", "market": "KOSPI"},
    {"ticker": "011070", "name": "LG이노텍", "market": "KOSPI"},
    {"ticker": "010950", "name": "S-Oil", "market": "KOSPI"},
    {"ticker": "064350", "name": "현대로템", "market": "KOSPI"},
    {"ticker": "042700", "name": "한미반도체", "market": "KOSDAQ"},
    {"ticker": "091990", "name": "셀트리온헬스케어", "market": "KOSDAQ"},
    {"ticker": "058470", "name": "리노공업", "market": "KOSDAQ"},
    {"ticker": "263750", "name": "펄어비스", "market": "KOSDAQ"},
    {"ticker": "141080", "name": "레고켐바이오", "market": "KOSDAQ"},
    {"ticker": "240810", "name": "원익IPS", "market": "KOSDAQ"},
    {"ticker": "112040", "name": "위메이드", "market": "KOSDAQ"},
    {"ticker": "357780", "name": "솔브레인", "market": "KOSDAQ"},
    {"ticker": "039030", "name": "이오테크닉스", "market": "KOSDAQ"},
    {"ticker": "222080", "name": "씨아이에스", "market": "KOSDAQ"},
    {"ticker": "277810", "name": "레인보우로보틱스", "market": "KOSDAQ"},
    {"ticker": "277070", "name": "레몬", "market": "KOSDAQ"},
    {"ticker": "089030", "name": "테크윙", "market": "KOSDAQ"},
    {"ticker": "950130", "name": "엑세스바이오", "market": "KOSDAQ"},
    {"ticker": "365340", "name": "성일하이텍", "market": "KOSDAQ"},
    {"ticker": "403870", "name": "HPSP", "market": "KOSDAQ"},
    {"ticker": "348370", "name": "에스씨엠생명과학", "market": "KOSDAQ"},
    {"ticker": "336260", "name": "두산", "market": "KOSPI"},
    {"ticker": "302440", "name": "SK바이오사이언스", "market": "KOSPI"},
]
