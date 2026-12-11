# Justick AI | 딱대

**가락시장 농산물 가격 예측 · 지속학습 · ML 파이프라인**

중앙대학교 캡스톤디자인(2), 2025.03–2025.06 · 3인 팀 프로젝트

농산물 도매가격과 반입량을 분석하여 배추, 양파, 감자, 무, 고구마, 토마토의 가격 예측 결과를 제공하는 서비스입니다. AI 모듈을 담당하여 시계열 모델 비교, 학습 및 갱신 방식을 연구했습니다.

## 서비스 구성

```mermaid
flowchart LR
    A["가락시장 데이터"] --> B["Crawler / Preprocessing"]
    B --> C["Justick AI / Prediction Manager"]
    C --> D["Prediction CSV"]
    D --> E["Backend API / Database"]
    E --> F["React Web"]
    G["systemd timers"] --> B
```

| 구성 요소 | 저장소 |
| --- | --- |
| AI 연구 및 모델 | [Justick_AI](https://github.com/wjyi0615/Justick_AI) |
| 데이터 수집 · 예측 실행 · 업로드 | [Justick_system](https://github.com/Cha-nu/Justick_system) |
| 프론트엔드 | [Justick_front](https://github.com/Cha-nu/Justick_front/) |
| 배포 및 스케줄러 설정 | [Justick_server](https://github.com/Cha-nu/Justick_server) |

기존 웹 주소: [justick.iptime.org](http://justick.iptime.org/) (현재 서비스 가동 여부 미확인)

## 2025년 캡스톤 연구

- 품목별 HIGH(상), SPECIAL(특) 등급의 가격 및 반입량 분석
- XGBoost, LSTM, DLinear 등 모델 비교와 EWC 기반 지속학습 실험
- 1·7·28일 예측 결과를 결합하는 Prediction Manager 및 모델 갱신 코드
- 예측 결과를 CSV로 출력하고 팀 시스템에서 API로 전송

| 연구 단계 | 코드 및 데이터 |
| --- | --- |
| 초기 EDA / 모델 비교 | [Data_250409](data/Data_250409/) |
| 지속학습 실험 | [Data_250520](data/Data_250520/) |
| 품목별 모델 비교 | [Data_250601](data/Data_250601/) |
| 학습 · 갱신 · CSV 출력 | [Data_250605](data/Data_250605/) |
| 최종 과거 데이터 스냅샷 | [Data_250610](data/Data_250610/) |

[기존 README 보관본](docs/legacy-readme.md) · [기말 발표 자료](docs/presentations/week15_%EA%B8%B0%EB%A7%90%EB%B0%9C%ED%91%9C_%EB%86%8D%EC%82%B0%EB%AC%BC%20%EA%B0%80%EA%B2%A9%20%EC%98%88%EC%B8%A1%20%EC%84%9C%EB%B9%84%EC%8A%A4.pdf)

## 저장소 구조

```text
Justick_AI/
├── data/                 # 2025년 날짜별 데이터·실험 기록 (원본 보존)
├── rebuild/              # 재현 가능한 ML 학습·평가·모델 비교
├── app/
│   ├── backend/          # 배치 처리, API, SQLite
│   ├── frontend/         # React 대시보드
│   ├── deploy/           # Docker, Nginx, systemd
│   └── tests/            # API 및 브라우저 검증
├── docs/
│   └── presentations/    # 기존 캡스톤 발표 자료
├── .github/workflows/    # CI
└── compose.yaml
```

기본 데이터셋은 [data/Data_250610/](data/Data_250610/)의 6개 CSV입니다. 다른 연구 스냅샷은 [data/README.md](data/README.md)에서 확인할 수 있습니다. 생성되는 모델·실험 결과는 기존과 같이 `rebuild/runs/` 또는 `app-state/`에 저장되며 원본 데이터를 덮어쓰지 않습니다.

## 2026년 통합 재구현: Justick Integrated Demo

기존 팀 서비스의 데이터 수집·예측·API·웹·배포 구조를 참고하여 독립 실행형 데모를 새로 작성했습니다. 원본 팀원 코드는 복제하지 않았으며 위 저장소에 원래 기여를 명시합니다.

```bash
docker compose up --build
```

실행 후 [http://localhost:8080](http://localhost:8080)에서 과거 가격 조회, 1·7·28일 예측, 모델 평가와 실행 이력을 확인할 수 있습니다.

```mermaid
flowchart LR
    A[Historical CSV] --> B[Batch / ML Pipeline]
    B --> C[SQLite / Artifacts]
    C --> D[FastAPI]
    D --> E[Nginx / React]
```

- [app/](app/README.md): 배치, API, React, Docker/Nginx, 선택적 systemd 타이머
- [rebuild/](rebuild/README.md): 시계열 검증, 모델 학습, 실험 메타데이터 및 선택적 MLflow
- 원본 연구 파일과 팀 프로젝트 링크는 그대로 보존
- [아키텍처](docs/architecture.md) · [개발 로드맵](docs/roadmap.md) · [검증 및 개발 상태](docs/development-status.md)

새 백엔드는 FastAPI/SQLite이며 원래 Spring/MySQL 구현과 다릅니다. 실시간 크롤러, 소매가격·날씨, 기존 UI와 온라인 EWC 업데이트는 재현하지 않았습니다. 신규 CSV를 넣어 배치 재실행은 가능하지만, 현재 시장 예측 서비스로 검증된 것이 아닙니다.

## 가락시장 데이터 수집

`app/ingest/kat_sale.py`는 공공데이터포털의 「한국농수산식품유통공사_전국 공영도매시장 정산정보」 API에서 가락시장(110001) 정산 데이터를 받아 품목별 `*_separated.csv`로 저장합니다. 등급 특은 `SPECIAL`, 상은 `HIGH`입니다. 가격은 kg 단위 거래의 총가격을 총물량으로 나눈 물량가중 평균에 화면 단위(배추·고구마 10kg, 양파 1kg, 감자·무 20kg, 토마토 5kg)를 곱한 값이고, `intake`는 해당 등급의 거래량(톤)입니다. 조회 가능 기간은 2018년부터입니다.

```bash
export DATA_GO_KR_KEY=...   # data.go.kr 인증키. Git에 커밋하지 않습니다.
python -m app.ingest.kat_sale --start 2018-01-01 --end 2026-12-09   # 백필, 중단 후 다시 실행하면 이어서 받음
python -m app.ingest.kat_sale                                       # 기본값: 어제(KST) 하루
python -m app.backend.batch --source-dir app-state/market
```

이 값은 2025년 농넷 기반 `data/Data_250610` 스냅샷과 집계 기준이 달라 같은 날짜라도 값이 다릅니다. 두 출처를 한 시계열에 섞지 않습니다. 개발계정 일일 호출 한도는 10,000건이고, 전체 백필은 품목·일자당 1회 이상 호출하므로 이틀 이상 나눠 실행해야 합니다.

## 매일 자동 갱신 (GitHub Actions + Pages)

`.github/workflows/daily-site.yml`이 매일 06:31과 12:31(KST)에 실행됩니다. GitHub가 예약 실행을 건너뛰는 경우에 대비한 것이며, 이미 받은 날짜는 건너뛰므로 두 번째 실행은 대개 바로 끝납니다. 품목마다 저장된 마지막 날짜의 1주일 전부터 어제까지 정산 데이터를 받아 `market-data` 브랜치에 쌓고(데이터가 없으면 2018-01-01부터), 12개 품목·등급을 학습한 뒤, 프론트를 정적 사이트로 빌드해 GitHub Pages에 배포합니다. 사이트는 FastAPI 응답을 그대로 JSON 파일로 내보낸 것을 읽습니다(`app/backend/export_static.py`). 서버는 필요 없습니다.

일일 호출 한도에 걸리면 그때까지 받은 데이터만 저장하고 학습·배포는 건너뜁니다. 다음 실행이 이어서 받으므로, 처음 백필도 며칠에 걸쳐 저절로 끝나고 빈 기간이 있는 데이터로는 배포하지 않습니다. 실패하면 이전 사이트가 그대로 남습니다.

처음 한 번 필요한 설정:
1. Settings → Secrets and variables → Actions에 `DATA_GO_KR_KEY` 등록
2. Settings → Pages → Source를 **GitHub Actions**로 설정

수동 실행(Run workflow)에서는 기간과 `publish` 여부를 지정할 수 있습니다.

## 실행 메타데이터 (MLflow)

매일 실행은 배치 하나를 상위 run으로, 시리즈별 학습을 하위 run으로 `mlflow-data` 브랜치의 `mlflow.db`(SQLite)에 기록합니다. 조회에 필요한 값은 모두 DB 안에 있어 파일 하나로 어디서든 열 수 있습니다.

- 태그: `market_data_commit`(학습에 쓴 `market-data` 커밋), `code_commit`, `workflow_run`, `trigger`, `source`, 라이브러리 버전(`version.*`)
- 파라미터: 품목·등급, 모델 키와 하이퍼파라미터, 데이터·학습 코드 SHA-256, holdout 기준일
- 지표: 기간별(`h1`·`h7`·`h28`) 모델과 persistence의 MAE·RMSE·R², 학습·평가 표본 수, 예측값(`forecast_h*`)
- 배치 run: 게시·건너뛴 시리즈 수와 건너뛴 이유

```bash
git fetch origin mlflow-data && git worktree add mlflow-data origin/mlflow-data
pip install -r rebuild/requirements-mlflow.txt
mlflow ui --backend-store-uri sqlite:///mlflow-data/mlflow.db
```

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow-data/mlflow.db")
runs = mlflow.search_runs(experiment_names=["justick-rebuild"], filter_string="tags.trigger = 'schedule'")
runs[runs["metrics.h7_model_mae"] < runs["metrics.h7_baseline_mae"]][["tags.crop", "tags.grade", "start_time"]]
```

로컬 배치도 `--mlflow-uri`와 `--mlflow-tag KEY=VALUE`로 같은 기록을 남길 수 있습니다.

### 모델 선택과 승격 기준

시리즈마다 후보 모델(매일 실행: HGB, XGBoost)을 같은 holdout으로 평가하고, 기간(1·7·28일)별 `모델 MAE ÷ 직전 가격 MAE`의 평균을 점수로 씁니다(`app/backend/promotion.py`).

- 점수가 1 이상인 후보는 게시하지 않습니다. 모두 1 이상이면 마지막 관측 가격을 예측값으로 게시하고 화면에 그렇게 표시합니다.
- 현재 champion이 여전히 1 미만이면, 다른 후보가 2% 넘게 좋을 때만 교체합니다.
- champion이 바뀔 때마다 MLflow 모델 레지스트리(`justick-{품목}-{등급}`)에 버전을 만들고 `champion` 별칭을 옮깁니다. 버전 태그에 선택 이유, 이전 champion, 후보 점수, 학습 데이터 커밋이 남습니다. 모델 파일은 저장하지 않으며, 버전은 해당 MLflow run과 연결됩니다.
- 로컬 배치는 `--model`을 반복해 후보를 지정합니다. 지정하지 않으면 HGB 하나만 평가합니다.

## 2026년 재구현: Reproducible ML Pipeline

기존 노트북 및 서비스 코드는 보존하고, 과거 데이터를 이용해 별도의 재현 가능한 오프라인 학습 파이프라인을 추가했습니다. 기존 LSTM/EWC 배포 모델의 동일한 재구현이 아니라, 데이터 누수 방지와 실험 추적을 검증하기 위한 새로운 기준 구현입니다.

- 시간 순서 기반 학습·평가 분리 및 정확한 달력 날짜 기준 1·7·28일 예측
- 기준 모델(마지막 관측 가격)과 Gradient Boosting 모델 비교
- 데이터 해시, 코드 버전, 학습 조건, 평가 지표, 모델 파일 기록
- 예측 CSV, 검증 CSV, 메타데이터 JSON, HTML 결과 보고서 생성
- 선택적 MLflow 실험 기록 연동
- 공통 모델 인터페이스 및 선택적 XGBoost 비교 실험 (기본 웹 모델은 기존 Gradient Boosting 유지)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r rebuild/requirements.txt
python rebuild/justick.py --crop cabbage --grade HIGH --out rebuild/runs
```

자세한 실행법과 평가 방법: [rebuild/README.md](rebuild/README.md)

재구현은 과거 데이터에 대한 오프라인 실험이며, 실시간 서비스 연결, 원래 모델 체크포인트 재현, 운영 배포 및 실제 시장의 미래 예측 정확도를 보장하지 않습니다.

### Original frontend

The React + Vite UI restores the team's original [Justick_front](https://github.com/Cha-nu/Justick_front) layout, assets and font while using the integrated historical API. See [frontend restoration and local development](docs/frontend-restoration.md) for attribution, verification and remaining live-data limitations.
