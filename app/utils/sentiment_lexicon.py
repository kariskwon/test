"""Lightweight Korean financial-news keyword sentiment scorer.

Deterministic and dependency-free (no external NLP model call needed),
covering the "국내 주요 경제지 헤드라인 감성 분석" requirement out of the
box. Swap in an LLM-based classifier later by replacing `score_headlines`
with a call to your model of choice -- the rest of K_MarketSentimentAgent
only depends on the [-1, 1] output contract.
"""
from __future__ import annotations

from typing import Iterable

POSITIVE_TERMS = [
    "급등", "강세", "상승", "돌파", "신고가", "매수", "호실적", "수주", "실적개선",
    "역대 최대", "흑자전환", "목표주가 상향", "순매수", "매집", "긍정", "호재",
    "기대", "성장", "확대", "선방", "개선", "반등", "훈풍", "투자유치", "잭팟",
]
NEGATIVE_TERMS = [
    "급락", "약세", "하락", "붕괴", "신저가", "매도", "부진", "적자", "실적악화",
    "목표주가 하향", "순매도", "우려", "리스크", "위기", "악재", "쇼크", "감산",
    "구조조정", "소송", "제재", "규제", "경고", "폭락", "패닉", "손실",
]


def score_headline(text: str) -> float:
    pos_hits = sum(1 for term in POSITIVE_TERMS if term in text)
    neg_hits = sum(1 for term in NEGATIVE_TERMS if term in text)
    total = pos_hits + neg_hits
    if total == 0:
        return 0.0
    return (pos_hits - neg_hits) / total


def score_headlines(texts: Iterable[str]) -> float:
    texts = list(texts)
    if not texts:
        return 0.0
    scores = [score_headline(t) for t in texts]
    non_zero = [s for s in scores if s != 0.0]
    if not non_zero:
        return 0.0
    return sum(non_zero) / len(non_zero)
