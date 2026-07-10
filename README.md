# KRX Top20 외국인 수급 멀티에이전트 시스템

국내 KOSPI/KOSDAQ 시장에서 **외국인 순매수 강도**를 핵심 변수로, 6개의 전문
에이전트가 협업하여 향후 1개월 내 상승 확률이 높은 **TOP 20 종목**을 매일
08:30 KST에 산출하는 FastAPI + LangGraph 백엔드입니다.

## 아키텍처

```
START
  └─▶ KRX_DataCollectorAgent            (OHLCV, 투자자별 매매동향, 신용/공매도)
        ├─▶ Foreigner_Institution_FlowAgent   ★핵심: 수급 모멘텀/가속도
        ├─▶ TechIndicator_ExpertAgent          RSI/MACD, 볼린저, 일목균형표, ATR/켈트너
        ├─▶ K_MarketSentimentAgent             토론방/뉴스/유튜브/신용잔고 심리
        └─▶ Portfolio_RiskCtrlAgent            VaR, 베타, 켈리공식, 손절/목표가
              └─▶ ChiefConsensus_SynthesizerAgent   AHP 가중합 + Debate 조율 → TOP 20
```

LangGraph `StateGraph`로 구현되어 있으며 (`app/orchestration/graph.py`),
데이터 수집 이후 4개 분석 에이전트는 동시에(fan-out) 실행되고, 수석 합의
에이전트는 4개 결과가 모두 준비된 뒤(fan-in) 실행됩니다.

### 데이터 소스 폴백 체인

모든 외부 호출은 `Tenacity` 지수 백오프(재시도)로 감싸여 있으며, 각 계층이
모두 실패해도 서비스가 죽지 않고 다음 계층으로 자동 전환됩니다. 최종 폴백은
티커별로 결정적(seed 고정)인 synthetic 데이터로, 오프라인/네트워크 제한
환경에서도 시스템이 즉시 동작하도록 보장합니다 (`DataSource.SYNTHETIC`으로
명확히 태깅되어 API 응답에 노출됩니다).

| 데이터 | 1차 | 2차 | 3차 | 4차(최종) |
|---|---|---|---|---|
| OHLCV | pykrx | FinanceDataReader | Naver Finance | synthetic |
| 투자자별 매매동향 | pykrx | - | Naver Finance | synthetic |
| 시가총액 / 유니버스 | pykrx | - | - | synthetic (curated 60종목) |
| 신용잔고율 / 공매도비중 | pykrx | KIS/NH OpenAPI(키 설정 시) | Naver | synthetic |

> 신용융자잔고율은 KRX/pykrx가 표준으로 제공하지 않는 데이터입니다.
> `app/config.py`의 `kis_app_key` / `nh_api_key`를 설정하면 증권사 OpenAPI
> 연동 지점(`app/services/krx_client.py`)을 확장해 실거래 데이터로 교체할 수
> 있습니다.

## 실행 방법

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 필요 시 값 조정

uvicorn app.main:app --reload --port 8000
```

기동 시 APScheduler가 매일 08:30 KST(`Asia/Seoul`)에 파이프라인을 실행해
캐시를 갱신합니다. `/api/v1/krx/top20`은 캐시가 없거나 오래된 경우
(`stale_after_seconds`, 기본 15분) 즉시 파이프라인을 실행해 응답합니다.

## API

- `GET /api/v1/krx/top20?refresh=false` — 단기(1개월) 상승 유망 TOP 20 (정렬된 JSON)
- `GET /api/v1/krx/agents/status` — 6개 에이전트 실시간 상태(성공/저하/실패, 처리 건수, 최근 오류)
- `GET /api/v1/krx/agent-debate?ticker=005930` — 에이전트간 의견 불일치 및 조율(Debate) 히스토리
- `POST /api/v1/krx/run` — 파이프라인 즉시 강제 재실행(관리자/디버그용)

## 스코어링 로직

- **Foreigner_Institution_FlowAgent**: 5/10/20일 누적 외국인·기관 순매수 수량,
  5일 평균 대비 이전 페이스의 변화율(모멘텀), 5일 누적의 2차 차분(가속도),
  시가총액 대비 외국인 매수대금 비율을 유니버스 내 백분위로 정규화 후 가중합.
- **TechIndicator_ExpertAgent**: RSI+MACD(다이버전스 포함), 볼린저(스퀴즈/상단
  라이딩), 일목균형표(골든크로스/구름대 돌파), ATR 기반 켈트너 채널 돌파를
  각각 0-100 서브스코어로 계산 후 가중합.
- **K_MarketSentimentAgent**: 네이버 토론방 활동, 헤드라인 감성(키워드 렉시콘),
  유튜브 트렌드(프록시), 신용잔고 과열 여부를 결합해 -1.0~+1.0 정서지수 산출.
- **Portfolio_RiskCtrlAgent**: 일별 로그수익률 기반 KOSPI 베타, 파라메트릭
  1개월 VaR(95%), 켈리공식(상한 캡 적용) 비중, ATR 기반 손절/목표가·손익비.
- **ChiefConsensus_SynthesizerAgent**: AHP 가중치(수급 35% / 기술 25% / 심리
  15% / 리스크 25%)로 합성 점수를 계산. 4개 서브스코어의 최대-최소 스프레드가
  임계값(기본 30점)을 넘으면 Debate로 기록하고 합성 점수에 페널티를 적용.

## 테스트

```bash
pytest tests/ -q
```

`tests/test_indicators.py`는 지표 계산의 수학적 불변식(RSI 범위, MACD 항등식,
밴드 대소관계 등)을 검증하고, `tests/test_pipeline.py`는 축소된 유니버스로
파이프라인 전체와 3개 API 엔드포인트를 종단간 검증합니다. 네트워크가 없는
환경에서도 synthetic 폴백 경로로 통과합니다.

## 주의사항

- 본 시스템의 출력은 투자 참고 자료이며, 투자 판단과 결과에 대한 책임은
  이용자 본인에게 있습니다.
- `pandas-ta`는 PyPI에 Python 3.12+ 휠만 배포되어 있어 하드 의존성으로 두지
  않았습니다(`app/utils/indicators.py`가 순수 pandas/numpy로 모든 지표를
  자체 구현하며, 설치되어 있으면 자동으로 우선 사용합니다).
