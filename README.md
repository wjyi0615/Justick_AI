# 딱대 | 가락시장 농산물 도매가 예측

**서버 없이 매일 스스로 갱신되는 예측 서비스: 공공 API 수집 → 학습·평가 → 승격 게이트 → 자동 배포**

사이트: **https://wjyi0615.github.io/Justick_AI/** (매일 06:31·12:31 KST 갱신)

[![딱대](app/frontend/public/og.png)](https://wjyi0615.github.io/Justick_AI/)

가락시장 10개 품목(배추·양배추·상추·대파·무·감자·고구마·양파·토마토·풋고추)의 등급별 도매가를 매일 받아 1~7일·14일·28일 뒤 가격을 예측합니다. 예측은 **"어제 가격 그대로"(직전 가격)보다 정확할 때만** 게시하고, 아니면 사이트에 "예측 보류"로 표시합니다. 2025년 캡스톤 팀 프로젝트를 2026년에 혼자 다시 만들었습니다([2025년 원본](docs/capstone-2025.md)).

> 예측은 과거 데이터로 학습한 참고용이며 실제 가격과 다를 수 있습니다.

## 한눈에

2026-12-17 [실행 50012178557](https://github.com/wjyi0615/Justick_AI/actions/runs/50012178557) 기준 (데이터 2026-12-16까지)

| 항목 | 값 |
| --- | --- |
| 시리즈 | 10개 품목, 16개 품목·등급 (양파 상은 거래가 거의 없어 평가하지 않음) |
| 게시 단위 | 시리즈마다 1~7일·14일·28일 3묶음 = 48묶음 |
| 게시된 예측 | DLinear 15 · XGBoost 12 · HistGradientBoosting 10 · 직전 가격(보류) 11 |
| 데이터 | 2018-01-03 ~ 2026-12-16, 빠진 거래일 없음 |
| 학습 시간 | 후보 3개 × 16개 시리즈, walk-forward 5구간 약 71초 (GitHub Actions) |
| 운영비 | 0원 (공공 API, GitHub Actions·Pages) |

## 어떻게 동작하나

```mermaid
flowchart LR
    API["공공데이터포털<br/>katSale 정산정보"] -->|"매일 수집"| MD[("market-data<br/>품목별 CSV")]
    MD --> T["학습·평가<br/>HGB · XGBoost · DLinear<br/>walk-forward"]
    T --> G{"승격 게이트<br/>직전 가격보다<br/>정확한가"}
    T -->|"실험 기록"| ML[("mlflow-data<br/>MLflow")]
    G -->|"게시할 예측"| P["정적 JSON →<br/>GitHub Pages"]
    G -->|"매일의 예측"| FL[("forecast-log")]
    P -.->|"실패·지연"| AL["GitHub Issues 알림"]
```

1. **수집** ([`app/ingest`](app/ingest)): 가락시장 정산 거래를 품목·등급별 물량가중 평균가와 반입량으로 집계합니다. 정산이 나중에 정정되기도 해서 최근 일주일은 매번 다시 받습니다.
2. **학습·평가** ([`rebuild/`](rebuild)): 후보 모델 3개를 품목·등급마다 학습하고, 지난 기간을 30일 구간 4개로 나눠 "그 전 데이터만 보고 맞혀 보기"(walk-forward)로 평가합니다.
3. **승격 게이트** ([`app/backend/promotion.py`](app/backend/promotion.py)): 묶음마다 선정 구간과 최근 60일 **둘 다**에서 직전 가격보다 오차가 작아야 게시합니다.
4. **배포** ([`daily-site.yml`](.github/workflows/daily-site.yml)): API 응답을 정적 JSON으로 내보내 React 사이트와 함께 Pages에 올립니다. 학습이나 빌드가 실패하면 배포하지 않고 이전 사이트를 유지합니다.
5. **기록·알림**: 가격, MLflow 실험 기록, 매일의 예측을 git 브랜치 3개에 커밋하고, 실행 실패·수집 실패·데이터 지연·실행 누락은 GitHub 이슈로 엽니다([`app/ops`](app/ops)).

## 설계에서 중요했던 판단

- **직전 가격을 기준선으로.** 2026-12-14 측정에서 평가 구간에서는 33개 묶음이 모두 직전 가격을 이겼지만, 고를 때 쓰지 않은 최근 60일에서는 22개만 이겼습니다. 그래서 최근 60일 거부권을 넣었습니다([결정 0002](docs/decisions/0002-walk-forward.md)). 지금도 48묶음 중 11개는 보류로 나갑니다.
- **데이터가 이상할 때 먼저 의심하기.** 2026-12-12 배추 반입량이 평소의 일부라 덜 받아 온 줄 알았지만, 다시 받아도 같아서 시장이 거의 쉰 날로 확인했습니다. 그런 날에서 출발한 예측 오차는 61%(평소 20%)라, 학습·예측에서 빼고 가격 기록에는 "거래 적음"으로 남깁니다([결정 0003](docs/decisions/0003-near-closure-days.md)).
- **서버 없이 재현 가능하게.** 실행마다 데이터 커밋, 코드 커밋, 학습 코드 해시, 후보 점수, 선택 이유를 MLflow에 남겨, 어느 날 어떤 모델이 왜 게시됐는지 다시 따라갈 수 있습니다.
- **과거 재현과 실전을 섞지 않기.** 상세 화면의 "예측 실적"은 최근 60일 과거 재현과 매일 쌓이는 실전 기록을 따로 보여 줍니다. 실전 14일 예측은 2026-12-28, 28일 예측은 2027-01-11부터 채점됩니다.
- **작물 정보는 표 하나에.** 수집·학습·API·화면이 모두 [`rebuild/crops.py`](rebuild/crops.py)를 읽습니다. 품목 추가는 이 표 한 줄과 아이콘 하나입니다.

## 운영하며 해결한 문제

| 문제 | 해결 |
| --- | --- |
| 원본 크롤러가 Selenium으로 대시보드를 클릭해 엑셀을 받음 | 공식 정산정보 API로 교체 ([#9](https://github.com/wjyi0615/Justick_AI/pull/9)) |
| 정산 정정 거래 때문에 평균가가 음수 (감자 상 2021-04-03 등) | 금액·물량 0 이하 거래 제외 ([#13](https://github.com/wjyi0615/Justick_AI/pull/13)) |
| 매일 새로 학습한 모델을 무조건 게시 | 승격 게이트와 MLflow 레지스트리 ([#18](https://github.com/wjyi0615/Justick_AI/pull/18), [#19](https://github.com/wjyi0615/Justick_AI/pull/19)), 최근 60일 거부권 ([#40](https://github.com/wjyi0615/Justick_AI/pull/40)) |
| 시장이 거의 쉰 날의 몇 건짜리 가격에서 예측이 출발 | 거의 쉰 날을 학습·예측에서 제외 ([#45](https://github.com/wjyi0615/Justick_AI/pull/45)) |
| GitHub 예약 실행 누락, 공공 API 연결이 몇 분씩 끊김 | 하루 두 번 실행, 요청당 10분 재시도, 2번 연속 실패할 때만 알림 ([#15](https://github.com/wjyi0615/Justick_AI/pull/15), [#56](https://github.com/wjyi0615/Justick_AI/pull/56), [#60](https://github.com/wjyi0615/Justick_AI/pull/60)) |
| 작물 정보가 4곳에 중복, 작물 추가가 어려움 | 작물 표 하나로 정리 후 4개 품목 추가, 정리 전후 결과 동일 확인 ([#51](https://github.com/wjyi0615/Justick_AI/pull/51), [#52](https://github.com/wjyi0615/Justick_AI/pull/52)) |

## 실행

로컬 데모 (2025 스냅샷, 외부 호출 없음):

```bash
docker compose up --build   # http://localhost:8080
```

공공 API 데이터로 직접 실행:

```bash
pip install -r app/requirements.txt -r rebuild/requirements-mlflow.txt -r rebuild/requirements-xgboost.txt
export DATA_GO_KR_KEY=...   # data.go.kr 인증키. Git에 커밋하지 않습니다.
python -m app.ingest.kat_sale --out-dir app-state/market
python -m app.backend.batch --source-dir app-state/market \
  --model hist-gradient-boosting --model xgboost --mlflow-uri sqlite:///mlflow.db
```

테스트: `OMP_NUM_THREADS=2 python -m pytest rebuild/tests app/tests -q`

## 저장소 구조

```text
Justick_AI/
├── rebuild/          # 학습 라이브러리: crops(작물 표) · data · models · evaluate · record · justick(실행)
├── app/
│   ├── ingest/       # 공공 API 수집, 품목 조사
│   ├── backend/      # 배치, 승격 게이트, 실적 모니터링, API, 정적 내보내기
│   ├── ops/          # 알림, 데이터 품질, 가락시장 휴장일
│   ├── frontend/     # React 사이트
│   ├── deploy/       # Docker, Nginx (로컬 데모)
│   └── tests/
├── docs/             # 아키텍처, 운영 상세, 설계 결정, 2025 원본 기록
├── data/             # 2025년 팀 연구 데이터·노트북 (원본 보존)
└── .github/          # 매일 실행, 감시, CI 워크플로
```

데이터 브랜치(워크플로가 커밋): `market-data`(가격 CSV), `mlflow-data`(MLflow DB), `forecast-log`(매일의 예측).

문서: [아키텍처](docs/architecture.md) · [운영 상세](docs/operations.md) (수집, MLflow, 승격 기준, 실적 모니터링, 한계) · [설계 결정](docs/decisions) · [개발 상태](docs/development-status.md) · [로드맵](docs/roadmap.md) · [2025년 캡스톤 원본](docs/capstone-2025.md)

2026년 재구성은 원래 팀 코드를 복제하지 않고 공개된 인터페이스와 흐름을 참고해 새로 작성했습니다. 화면은 팀 [Justick_front](https://github.com/Cha-nu/Justick_front)의 레이아웃·이미지·폰트를 허락을 받아 복원했습니다([복원 기록](docs/frontend-restoration.md)).
