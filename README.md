# Justick AI | 딱대

**가락시장 농산물 도매가격 예측 서비스: 공공 API 일일 수집 → 학습·평가 → 승격 게이트 → 자동 배포**

사이트: **https://wjyi0615.github.io/Justick_AI/** (매일 06:31·12:31 KST 갱신)

2025년 중앙대학교 캡스톤디자인(2) 3인 팀 프로젝트에서 AI 모듈을 맡았고, 2026년에 서비스를 혼자 다시 구성했습니다. 서버 없이 GitHub Actions와 Pages만으로 매일 가락시장 정산 데이터를 받아 배추·양파·감자·무·고구마·토마토의 등급별 가격을 학습하고, 단순 기준선(직전 가격)보다 정확한 모델의 예측만 게시합니다.

## 구조

```mermaid
flowchart LR
    API["공공데이터포털<br/>aT 정산정보 API"] -->|"매일 수집 · 재시도<br/>정정 거래 제외"| MD[("market-data 브랜치<br/>품목별 CSV")]
    MD --> T["학습·평가<br/>HGB · XGBoost · DLinear<br/>walk-forward, 1~7·14·28일"]
    T --> G{"승격 게이트<br/>선정 구간과 최근 60일 모두<br/>직전 가격보다 정확한가"}
    T -->|"run · 지표 · 계보"| ML[("mlflow-data 브랜치<br/>MLflow SQLite")]
    G -->|"champion 별칭"| ML
    G -->|"게시할 예측"| S["FastAPI 응답을<br/>정적 JSON으로 내보내기"]
    S --> P["GitHub Pages<br/>React 사이트"]
```

| 단계 | 구현 |
| --- | --- |
| 작물 목록 | [`rebuild/crops.py`](rebuild/crops.py): 품목마다 키·한글 이름·katSale 코드·포장 단위·등급·학습 여부를 한 줄로. 수집·학습·API·사이트가 모두 이 표를 읽고, 사이트는 `/api/catalog`로 게시된 품목·등급만 그림. 품목 추가는 이 표 한 줄과 아이콘 `{이름}컬.png` 하나 |
| 수집 | [`app/ingest/kat_sale.py`](app/ingest/kat_sale.py): 가락시장(110001) 품목·일자별 정산 거래를 등급별 물량가중 평균가와 거래량(톤)으로 집계. 이미 받은 날짜는 건너뛰어 호출 한도에 걸려도 다음 실행이 이어 받음 |
| 학습·평가 | [`rebuild/`](rebuild): 데이터·특성 [`data.py`](rebuild/data.py), 모델 [`models.py`](rebuild/models.py), 평가 [`evaluate.py`](rebuild/evaluate.py), 기록 [`record.py`](rebuild/record.py), 실행 [`justick.py`](rebuild/justick.py). walk-forward 평가(30일 선정 구간 4개 + 최근 60일 확인 구간, 구간마다 그 전 데이터로만 학습), 정확한 달력 날짜 기준 1~7일·14일·28일 예측(1~7일은 후보마다 모델 하나), persistence 대비 MAE·RMSE·R². 모델은 `MODELS` 표 한 곳에 등록 |
| 승격 | [`app/backend/promotion.py`](app/backend/promotion.py): 점수 = 기간별 `모델 MAE ÷ 직전 가격 MAE` 평균. 선정 구간과 최근 60일 모두 1 미만이어야 게시하고, 모든 후보가 탈락하면 직전 가격을 그렇게 표시해 게시 |
| 메타데이터 | 배치를 상위 run, 시리즈를 하위 run으로 MLflow에 기록. 데이터·코드 커밋, 실행 주소, 지표, 데이터 품질, 라이브러리 버전. champion이 바뀔 때마다 레지스트리 버전 생성. 예측값은 예측 기록에 두고 각 행이 MLflow run을 가리킴 |
| 실적 모니터링 | [`app/backend/monitoring.py`](app/backend/monitoring.py): 매일 모든 후보와 직전 가격의 예측을 `forecast-log` 브랜치에 쌓고, 대상일 가격이 들어오면 채점. 게시 모델의 최근 60일 과거 재현과 따로 보여 줌 |
| 배포 | [`.github/workflows/daily-site.yml`](.github/workflows/daily-site.yml): 수집 → 학습 → 정적 빌드 → Pages. 수집이 실패하면 저장된 데이터로 계속하고, 학습이나 빌드가 실패하면 배포하지 않아 이전 사이트 유지 |
| 알림 | [`app/ops/alerts.py`](app/ops/alerts.py): GitHub Issue(`alert` 라벨)로 실행 실패(학습·배포), 수집 실패(공공 API 수집이 2번 연속 실패, 횟수는 `market-data`의 `ingest-status.json`), 시장 데이터 지연(최신 거래일이 휴장일을 빼고 2거래일 이상 밀림), 실행 누락(성공 실행이 36시간 넘게 없음, [`watchdog.yml`](.github/workflows/watchdog.yml)이 6시간마다 확인). 알림마다 이슈 하나를 열어 두고 갱신하며, 해결되면 댓글을 달고 닫음 |
| 거의 쉰 날 | [`rebuild/data.py`](rebuild/data.py) `near_closures`: 전 품목 반입량이 직전 20거래일 중앙값의 10% 미만인 날. 학습·평가·예측과 직전 가격 기준에서 빼고, 사이트 가격 기록에는 "거래 적음"으로 남김 |
| 시장 달력 | [`app/ops/market_calendar.py`](app/ops/market_calendar.py): 가락시장 휴장일(일요일, 1월 1·2일, 설·추석 당일과 다음날·대체 휴일, 8월 첫 토요일). 공휴일과 다름: 그 밖의 공휴일과 설·추석 전날은 거래. 2018~2026 저장 데이터의 휴장 71일 중 61일을 맞히고, 거래일을 휴장으로 잘못 본 날은 없음 |

## 수치 (2026-12-15 [실행 49453135636](https://github.com/wjyi0615/Justick_AI/actions/runs/49453135636) 기준)

| 항목 | 값 |
| --- | --- |
| 시리즈 | 6개 품목 × 2개 등급 = 12개 중 11개 게시 (양파 상은 최근 90일 거래가 거의 없어 평가 불가). 2026-12-17부터 대파·양배추·상추 특, 풋고추 상·특 5개가 더해져 16개 게시 |
| 예측 단위 | 시리즈마다 1~7일·14일·28일 3개 묶음 = 33개. 묶음마다 직전 가격보다 정확한 후보만 게시 |
| 게시된 예측의 출처 (33개 묶음) | XGBoost 11 · HGB 10 · DLinear 5 · 직전 가격 7 (선정 구간이나 최근 60일에서 직전 가격보다 부정확해 게이트가 막은 묶음) |
| 데이터 | 2018-01-03 ~ 2026-12-14, 빠진 거래일 없음. API 조회 가능 기간 처음부터 품목·일자당 1회 이상 호출 |
| walk-forward 효과 (12/14 데이터, [결정 0002](docs/decisions/0002-walk-forward.md)) | 고를 때 쓴 구간에서는 33개 묶음 모두 직전 가격보다 나았지만(평균 점수 0.84), 고를 때 안 쓴 최근 60일에서는 22개만 나았음(평균 0.98). 최근 60일 거부권으로 7개 묶음을 직전 가격으로 보류 |
| 데이터 확장 효과 (12/12 측정) | 2022–2024 백필 후 학습 표본 약 1,410 → 2,170개(1일 예측 기준). 7일 예측이 직전 가격보다 나은 시리즈 6 → 8개. 무 특·토마토는 오히려 점수가 나빠짐 |
| 학습 시간 | 후보 3개 × 11개 시리즈, walk-forward 5구간 학습·평가·설명 약 61초 (GitHub Actions "Train and publish"). walk-forward 이전에는 약 25초 |
| 비용 | 0원 (공공 API 무료, GitHub Actions·Pages) |

## 운영하며 해결한 문제

| 문제 | 근거 | 해결 |
| --- | --- | --- |
| 원본 크롤러가 Selenium으로 대시보드를 클릭해 엑셀을 받음 | 날짜 번호·고정 대기 시간 하드코딩 | 공식 정산정보 API로 교체 ([#9](https://github.com/wjyi0615/Justick_AI/pull/9)) |
| 정기 실행이 최근 7일만 받아 공백 있는 데이터로 배포될 뻔함 | 2018–2021 백필 직후 발견 | 저장된 마지막 날짜부터 이어 받기, 실패 시 배포 중단 ([#11](https://github.com/wjyi0615/Justick_AI/pull/11)) |
| API 응답 타임아웃 한 번에 하루 파이프라인 중단 | 수천 건 백필 도중 `httpx.ReadTimeout` | 전송 오류·5xx 재시도 ([#12](https://github.com/wjyi0615/Justick_AI/pull/12)) |
| 정산 정정 거래 때문에 평균가가 음수 | 감자 상 2021-04-03, 무 상 2018-02-24 | 금액·물량 0 이하 거래 제외, 해당 일자 재수집 ([#13](https://github.com/wjyi0615/Justick_AI/pull/13)) |
| 희소한 등급 하나 때문에 전체 게시 실패 | 양파 상 최근 90일 거래 2일 | 평가 불가 시리즈만 건너뛰고 나머지 게시 ([#14](https://github.com/wjyi0615/Justick_AI/pull/14), [#17](https://github.com/wjyi0615/Justick_AI/pull/17)) |
| GitHub 예약 실행 누락 | 2026-12-11 06:31 실행 기록 없음 | 하루 두 번 실행, 이미 받은 날짜는 건너뜀 ([#15](https://github.com/wjyi0615/Justick_AI/pull/15)) |
| 이미 받은 날은 다시 받지 않아, 나중에 정정된 정산이 반영되지 않음 | 정정 거래는 [#13](https://github.com/wjyi0615/Justick_AI/pull/13)에서 확인 | 최근 7일은 저장돼 있어도 다시 받음 ([#43](https://github.com/wjyi0615/Justick_AI/pull/43)). 2026-12-12(토) 배추 특 5.6t을 덜 받은 날로 의심했지만, 다시 받아도 같아 시장이 거의 쉰 날로 확인(2018 이후 전체 반입량이 평소의 10% 미만인 날 20일, 대부분 토요일) |
| 시장이 거의 쉰 날의 몇 건짜리 가격에서 예측이 출발 | 2018년 이후 전체 반입량이 평소의 10% 미만인 날 20일. 그런 날에서 출발한 예측 오차 61%, 평소 20%. 최근 1년 중 12일 해당 | 그런 날은 학습·평가·예측에서 빼고 가격 기록에는 남김. 평균 정확도는 거의 같음 ([결정 0003](docs/decisions/0003-near-closure-days.md)) |
| 매일 새로 학습한 모델을 무조건 게시 | 도입 당시 7일 예측이 직전 가격보다 나은 시리즈 11개 중 6개 | 승격 게이트와 MLflow 레지스트리 ([#18](https://github.com/wjyi0615/Justick_AI/pull/18), [#19](https://github.com/wjyi0615/Justick_AI/pull/19)) |

## 실행

로컬 데모(2025 스냅샷, 외부 호출 없음):

```bash
docker compose up --build   # http://localhost:8080
```

공공 API 데이터로 직접 실행:

```bash
pip install -r app/requirements.txt -r rebuild/requirements-mlflow.txt -r rebuild/requirements-xgboost.txt
export DATA_GO_KR_KEY=...   # data.go.kr 인증키. Git에 커밋하지 않습니다.
python -m app.ingest.kat_sale --out-dir app-state/market            # 저장된 날짜 이후부터 어제(KST)까지
python -m app.backend.batch --source-dir app-state/market \
  --model hist-gradient-boosting --model xgboost --mlflow-uri sqlite:///mlflow.db
```

테스트: `OMP_NUM_THREADS=2 python -m pytest rebuild/tests app/tests -q`

## 상세

### 데이터 수집

출처는 공공데이터포털 「한국농수산식품유통공사_전국 공영도매시장 정산정보」(`katSale/trades`)입니다. 가격은 kg 단위 거래의 총가격을 총물량으로 나눈 값에 화면 단위(배추·고구마 10kg, 양파 1kg, 감자·무 20kg, 토마토 5kg)를 곱합니다. 대파(10kg)·양배추(8kg)·풋고추(10kg)·상추(4kg)는 [품목 조사](.github/workflows/item-survey.yml)로 골라 수집 중이며, 2018년부터 다 받은 뒤 학습과 화면에 추가합니다. 등급 특은 `SPECIAL`, 상은 `HIGH`입니다. 금액이나 물량이 0 이하인 정정 거래는 제외합니다. 이 값은 2025년 농넷 기반 `data/Data_250610` 스냅샷과 집계 기준이 달라 두 출처를 한 시계열에 섞지 않습니다. 개발계정 일일 호출 한도는 10,000건입니다.

### 매일 자동 갱신

워크플로는 품목마다 저장된 마지막 날짜의 1주일 전부터 어제까지 받아 `market-data` 브랜치에 쌓고(없으면 2018-01-01부터), 학습·승격 후 프론트를 정적 사이트로 빌드합니다. 사이트는 FastAPI 응답을 그대로 JSON으로 내보낸 파일을 읽으므로([`export_static.py`](app/backend/export_static.py)) API와 사이트의 응답 형식이 같습니다. 호출 한도에 걸리면 받은 데이터만 저장하고, 저장된 데이터로 학습·배포를 계속하며 실행 실패 알림을 엽니다.

처음 한 번 필요한 설정: Settings → Secrets and variables → Actions에 `DATA_GO_KR_KEY` 등록, Settings → Pages → Source를 **GitHub Actions**로 설정. 수동 실행(Run workflow)에서는 기간과 `publish` 여부를 지정할 수 있습니다.

### 실행 메타데이터 (MLflow)

`mlflow-data` 브랜치의 `mlflow.db`(SQLite) 하나에 모든 값이 들어 있습니다. 모델 파일과 artifact는 저장하지 않습니다(MLflow가 artifact 위치를 절대 경로로 저장해 실행 서버 밖에서 깨지기 때문).

- 태그: `market_data_commit`, `code_commit`, `workflow_run`, `trigger`, `source`, `version.*`
- 파라미터: 품목·등급, 모델 키와 하이퍼파라미터, 데이터·학습 코드 SHA-256, walk-forward 구간 설정과 기준일
- 지표: 예측 기간(`h1`~`h7`, `h14`, `h28`)별 모델과 persistence의 MAE·RMSE·R²(선정 구간 합산), 최근 60일 MAE(`h*_report_*`), 학습·평가 표본 수. 예측값은 `forecast-log`의 `forecast_log.csv`에 있고, 각 행의 `mlflow_run_id`가 그 예측을 낸 run입니다.
- 배치 run: 게시·건너뛴 시리즈 수와 이유, 시리즈별 데이터 품질(`quality.{품목}.{등급}.*`: 행 수, 최신 거래일 뒤로 밀린 거래일 수 `stale_days`, 최근 30일 빠진 거래일 수, 최근 30일 최대 하루 변동률). 같은 내용을 상태 디렉터리의 `quality.json`에도 씁니다. 공휴일은 구분하지 않아 빠진 날로 셉니다. 학습이 실패한 배치도 기록
- 레지스트리 `justick-{품목}-{등급}-h{1-7|14|28}`: 묶음마다 `champion` 별칭, 버전 태그에 선택 이유·이전 champion·후보 점수·학습 데이터 커밋. 예측 단위를 바꾸기 전의 `justick-{품목}-{등급}`, `-h1`, `-h7`은 이력으로 남겨 두고 더 이상 갱신하지 않습니다.

```bash
git fetch origin mlflow-data && git worktree add mlflow-data origin/mlflow-data
mlflow ui --backend-store-uri sqlite:///mlflow-data/mlflow.db
```

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow-data/mlflow.db")
runs = mlflow.search_runs(experiment_names=["justick-rebuild"], filter_string="tags.trigger = 'schedule'")
runs[runs["metrics.h7_model_mae"] < runs["metrics.h7_baseline_mae"]][["tags.crop", "tags.grade", "start_time"]]
```

### 모델 선택과 승격 기준

- 후보(매일 실행: HGB, XGBoost, DLinear)를 같은 walk-forward 구간으로 평가합니다. 1~7일·14일·28일 묶음마다 점수(묶음 안 기간별 `모델 MAE ÷ 직전 가격 MAE` 평균)를 선정 구간(30일 × 4)과 최근 60일에서 각각 계산하고, 둘 다 1 미만인 후보 중 선정 구간 점수가 가장 좋은 모델을 게시합니다.
- 한 묶음의 후보가 모두 탈락하면 그 묶음은 마지막 관측 가격을 예측값으로 게시하고, 상세 화면의 "ML 실험 및 모델 성능"에 이유와 후보 점수를 보여 줍니다.
- 현재 champion이 여전히 1 미만이면 다른 후보가 2% 넘게 좋을 때만 교체해 매일 모델이 바뀌는 것을 막습니다.
- 로컬 배치는 `--model`을 반복해 후보를 지정합니다. 지정하지 않으면 HGB 하나만 평가합니다.

### 예측 실적 모니터링

상세 화면의 "예측 실적"은 두 기록을 섞지 않고 나란히 보여 줍니다.

- **최근 60일 확인 (과거 재현)**: 최근 60일을 학습에서 빼고, 그 이전 데이터로만 학습한 모델이 그 60일을 예측한 결과입니다. 모델 순위는 그 전 4개월로 정하지만, 이 60일에서도 직전 가격보다 나아야 게시하므로 약간 좋게 나올 수 있습니다.
- **실전**: 매일 게시한 예측을 [`forecast-log`](https://github.com/wjyi0615/Justick_AI/tree/forecast-log) 브랜치의 `forecast_log.csv`에 기록하고(행마다 예측한 MLflow run을 함께 기록), 대상일 경매 가격이 들어오면 채점합니다. 게시하지 않은 후보와 직전 가격도 같이 기록해, 후보끼리의 실전 오차도 비교합니다. 같은 기준일에 다시 실행하면 그날 기록만 바뀝니다.
- 지표: 직전 가격의 평균 오차를 100%로 둔 오차 비율, 가격이 실제로 움직인 경우 중 방향 적중률(최근 7거래일 흐름이 이어진다고 본 단순 추세의 적중률과 함께), 건수. 실전 건수가 20건 미만이면 "표본 적음"으로 표시합니다.
- 실전 기록은 2026-12-15 실행부터 쌓입니다. 그 이전 MLflow 기록에서 되살리지는 않았습니다(당시 게시 모델 단위가 지금과 달라서).

### 학습 파이프라인 (`rebuild/`)

시간 순서 학습·평가 분리, 정확한 달력 날짜 기준 1~7일·14일·28일 예측, 데이터·코드 해시와 학습 조건 기록, 예측·검증 CSV와 HTML 보고서를 생성합니다. 매일 후보 모델은 HGB, XGBoost, DLinear이며, 1~7일·14일·28일 묶음마다 선정 구간과 최근 60일 모두에서 직전 가격보다 정확한 후보만 게시합니다. LSTM(2025년 신경망 구성)도 같은 기준으로 비교해 봤지만, 이득에 비해 학습 시간이 20배 이상 늘어 매일 실행에서는 뺐습니다. 2025년의 EWC 지속학습과 4~6월 한정 학습은 재현하지 않았고, 이유는 [설계 결정 0001](docs/decisions/0001-model-candidates.md)에 있습니다. 실행법: [rebuild/README.md](rebuild/README.md)

### 화면

React + Vite UI는 원래 팀 [Justick_front](https://github.com/Cha-nu/Justick_front)의 레이아웃·이미지·폰트를 복원했습니다([복원 기록](docs/frontend-restoration.md)). 상세 화면은 기간 버튼·확대가 되는 주식 차트형(일별 평균가, 주봉·월봉, 반입량 막대)이며, 1~7일·14일·28일 예측과 과거 평균 오차 범위를 함께 표시합니다. 예측마다 "예측 근거"로 가격 수준·변동성·반입량·계절·요일 요인이 예측값을 얼마나 올리고 내렸는지 보여 줍니다(트리 모델은 SHAP, DLinear는 선형 항을 그대로 분해). 차트 아래에는 일자별 가격표가 있고, 거래량이 평소의 절반 이하인 날은 표시합니다. 날씨는 Open-Meteo로 표시하고, 소매가격은 연동하지 않았습니다.

### 한계

- 예측은 과거 데이터로 학습한 실험 결과이며, 게이트는 과거 구간에서 직전 가격보다 나은지를 볼 뿐 미래 정확도를 보장하지 않습니다.
- 학습은 매일 처음부터 다시 하며, 2025년의 EWC 지속학습은 재현하지 않았습니다([이유](docs/decisions/0001-model-candidates.md)).
- 백엔드는 FastAPI/SQLite로, 원래 Spring/MySQL과 다릅니다.

## 저장소 구조

```text
Justick_AI/
├── app/
│   ├── ingest/           # 공공 API 수집
│   ├── backend/          # 배치, 승격 게이트, API, 정적 내보내기, SQLite
│   ├── frontend/         # React 사이트
│   ├── deploy/           # Docker, Nginx, systemd (로컬 데모)
│   └── tests/
├── rebuild/              # 학습·평가·모델 비교
├── data/                 # 2025년 연구 데이터·실험 기록 (원본 보존)
├── docs/                 # 아키텍처, 상태, 로드맵, 발표 자료
└── .github/              # CI, 매일 실행 워크플로, 데이터 브랜치 스크립트
```

브랜치: `main`(코드), `market-data`(수집 CSV), `mlflow-data`(MLflow DB), `forecast-log`(매일의 예측 기록). 데이터 브랜치는 워크플로가 커밋합니다. 문서: [아키텍처](docs/architecture.md) · [개발 상태](docs/development-status.md) · [로드맵](docs/roadmap.md)

## 2025년 캡스톤 원본

중앙대학교 캡스톤디자인(2), 2025.03–2025.06, 3인 팀 프로젝트. 농산물 도매가격과 반입량을 분석해 가격 예측 결과를 제공하는 서비스였고, AI 모듈(시계열 모델 비교, 학습 및 갱신 방식 연구)을 담당했습니다.

| 구성 요소 | 저장소 |
| --- | --- |
| AI 연구 및 모델 | [Justick_AI](https://github.com/wjyi0615/Justick_AI) |
| 데이터 수집 · 예측 실행 · 업로드 | [Justick_system](https://github.com/Cha-nu/Justick_system) |
| 프론트엔드 | [Justick_front](https://github.com/Cha-nu/Justick_front/) |
| 배포 및 스케줄러 설정 | [Justick_server](https://github.com/Cha-nu/Justick_server) |

- 품목별 HIGH(상), SPECIAL(특) 등급의 가격 및 반입량 분석
- XGBoost, LSTM, DLinear 등 모델 비교와 EWC 기반 지속학습 실험
- 1·7·28일 예측 결과를 결합하는 Prediction Manager 및 모델 갱신 코드

| 연구 단계 | 코드 및 데이터 |
| --- | --- |
| 초기 EDA / 모델 비교 | [Data_250409](data/Data_250409/) |
| 지속학습 실험 | [Data_250520](data/Data_250520/) |
| 품목별 모델 비교 | [Data_250601](data/Data_250601/) |
| 학습 · 갱신 · CSV 출력 | [Data_250605](data/Data_250605/) |
| 최종 과거 데이터 스냅샷 | [Data_250610](data/Data_250610/) |

[기존 README 보관본](docs/legacy-readme.md) · [기말 발표 자료](docs/presentations/week15_%EA%B8%B0%EB%A7%90%EB%B0%9C%ED%91%9C_%EB%86%8D%EC%82%B0%EB%AC%BC%20%EA%B0%80%EA%B2%A9%20%EC%98%88%EC%B8%A1%20%EC%84%9C%EB%B9%84%EC%8A%A4.pdf) · 기존 웹 주소 [justick.iptime.org](http://justick.iptime.org/) (가동 여부 미확인)

2026년 재구성은 원래 팀 코드를 복제하지 않고 공개된 인터페이스와 흐름을 참고해 새로 작성했습니다.
