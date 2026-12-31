# Justick architecture

## 2025 original (team project)

The original linked repositories cover crawler, preprocessing, prediction manager, upload, web and deployment settings. See the [root README](../README.md) for credits. Historical experiments include XGBoost, LSTM/EWC and DLinear. The original web service is not verified to be running.

## 2026 daily pipeline

```mermaid
flowchart TD
  A[data.go.kr katSale API] --> B[app/ingest/kat_sale.py]
  B --> C[(market-data branch: per-crop CSV)]
  C --> D[app/backend/batch.py]
  D --> E[rebuild: features, walk-forward windows, final refit per candidate]
  E --> F[app/backend/promotion.py: score vs persistence, champion margin]
  E -. nested runs .-> G[(S3: MLflow SQLite)]
  F -. champion alias .-> G
  F --> H[app/backend/store.py: atomic SQLite publication]
  H --> I[app/backend/export_static.py: API responses as JSON]
  I --> J[GitHub Pages: React site]
  H --> K[FastAPI + Nginx: local Docker demo]
```

`.github/workflows/daily-site.yml` runs the top path at 06:31 and 12:31 KST. Data branches (`market-data`, `forecast-log`) are checked out and saved by `.github/scripts/data-branch.sh`; the MLflow database moves to and from a private S3 bucket through `.github/scripts/mlflow-store.sh` (`infra/mlflow-store.yaml`), and candidate runs older than 7 days are moved to write-once archives under `mlflow/archive/` (`app/ops/mlflow_archive.py`). The fetch first checks that the runner can reach katSale; if the fetch fails, the run skips training and dispatches itself again on a new runner, at most twice, and the last attempt trains on stored data ([decision 0005](decisions/0005-blocked-runners.md)).

### Boundaries

- `rebuild/crops.py`: the crop registry (key, Korean name, katSale codes, package size, grades, trained or fetch-only). Ingest, training, the API and the site read it; adding a crop is one entry and an icon at `app/frontend/public/icons/{name}컬.png`.
- `app/ingest/kat_sale.py`: Garak (110001) settlements per crop and day, or whole days split by crop from 13 crops on ([decision 0006](decisions/0006-fetch-by-day.md)), retries transport errors and 5xx, excludes correction trades, aggregates kg trades per grade, merges into CSV and resumes from stored days.
- `rebuild/`, one file per concern: `data.py` reads a series and builds features and examples, and `near_closures` finds market days with almost no intake (the batch leaves them out of training and forecasts); `models.py` holds the candidates (`MODELS` maps model keys to builders) and `explain()`; `evaluate.py` holds walk-forward evaluation (`Windows`: selection windows and a recent report window), horizon blocks and metrics; `record.py` holds hashes, the HTML report and MLflow logging; `justick.py` runs one series (horizons 1–7, 14 and 28, no Sunday targets) through evaluation and the final refit. `explain()` splits each forecast into input groups (tree SHAP for HGB/XGBoost, exact linear terms for DLinear).
- `app/backend/batch.py`: trains every candidate per series, skips series with `InsufficientData`, publishes all selections in one transaction, then updates the registry for changed champions.
- `app/backend/promotion.py`: relative-MAE score per block (1–7, 14, 28) on the selection windows, a veto when the recent window loses to persistence, selection with a 2% champion margin, persistence forecast, combining the chosen blocks into one forecast, registry helpers.
- `app/ops/` holds operations code that the service does not depend on; `app/backend` and `app/ingest` import it, never the other way round.
- `app/ops/market_calendar.py`: Garak trading days (closures differ from public holidays). `app/ops/quality.py`: per-series data quality on that calendar.
- `app/ops/alerts.py`: alerts from step outcomes (a failed fetch alone does not fail the run; `ingest-status.json` on `market-data` counts failed fetches in a row and three, a run and both retries, raise their own alert), `quality.json` and the watchdog's hours since the last success; one GitHub issue per alert, opened, updated and closed.
- `app/backend/monitoring.py`: forecast log rows (every candidate and persistence per as-of day, the published one marked), same-day replacement, the published model's report-window rows, and scores against persistence and a trend baseline. `/api/performance` reports backtest and live separately.
- `app/backend/store.py`: prices, runs, forecasts and active pointer; rejects replacing a newer snapshot.
- `app/backend/api.py`: `/api/home/{grade}` holds every main-page card in one answer; `/api/catalog` lists the registry crops and grades that were published, in site order, and the site builds its lists from it, so a grade too thin to publish (onion HIGH on katSale) has no card; history aggregates with the usual intake, daily history for the chart (`/api/history`), active forecast with selection and explanations, run history; no model execution per request.
- `app/backend/export_static.py`: writes each response the frontend requests, through the FastAPI app, for the static site.
- `app/backend/item_pages.py`: a page file per crop and grade (own title, description and address) and `sitemap.xml`, so detail addresses answer 200 on GitHub Pages. The pages also carry the prices as plain HTML for search engines; the app replaces it on start.
- `app/frontend/`: React site; `VITE_STATIC` reads exported JSON, `VITE_DATA_SOURCE` selects source labels.

### Provenance

Dataset SHA-256 identifies the input CSV and the as-of date the included subset. In daily runs, the `market_data_commit` tag points to the exact `market-data` commit used, and `code_commit` to the workflow's commit. Run IDs link published forecasts, MLflow runs and registry versions. Registry versions record a model configuration (`justick://{model_key}`), not a model file; models are retrained daily from recorded data and code. Evaluation and final refitted models are distinct.

## 폴더 구조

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

데이터 브랜치(워크플로가 커밋): `market-data`(가격 CSV), `forecast-log`(매일의 예측). MLflow DB는 S3 버킷에 두고, 7일 지난 후보 run은 같은 버킷의 `mlflow/archive/`로 옮깁니다([`infra/`](../infra/mlflow-store.yaml)).

문서: [운영 상세](operations.md) (수집, MLflow, 승격 기준, 실적 모니터링, 한계) · [설계 결정](decisions) · [개발 상태](development-status.md) · [로드맵](roadmap.md) · [2025년 캡스톤 원본](capstone-2025.md)

2026년 재구성은 원래 팀 코드를 복제하지 않고 공개된 인터페이스와 흐름을 참고해 새로 작성했습니다. 화면은 팀 [Justick_front](https://github.com/Cha-nu/Justick_front)의 레이아웃·이미지·폰트를 허락을 받아 복원했습니다([복원 기록](frontend-restoration.md)).
