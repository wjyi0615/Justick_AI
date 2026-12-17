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
  E -. nested runs .-> G[(mlflow-data branch: MLflow SQLite)]
  F -. champion alias .-> G
  F --> H[app/backend/store.py: atomic SQLite publication]
  H --> I[app/backend/export_static.py: API responses as JSON]
  I --> J[GitHub Pages: React site]
  H --> K[FastAPI + Nginx: local Docker demo]
```

`.github/workflows/daily-site.yml` runs the top path at 06:31 and 12:31 KST. Data branches (`market-data`, `mlflow-data`, `forecast-log`) are checked out and saved by `.github/scripts/data-branch.sh`.

### Boundaries

- `rebuild/crops.py`: the crop registry (key, Korean name, katSale codes, package size, grades, trained or fetch-only). Ingest, training, the API and the site read it; adding a crop is one entry and an icon at `app/frontend/public/icons/{name}컬.png`.
- `app/ingest/kat_sale.py`: Garak (110001) settlements per crop and day, retries transport errors and 5xx, excludes correction trades, aggregates kg trades per grade, merges into CSV and resumes from stored days.
- `rebuild/`, one file per concern: `data.py` reads a series and builds features and examples, and `near_closures` finds market days with almost no intake (the batch leaves them out of training and forecasts); `models.py` holds the candidates (`MODELS` maps model keys to builders) and `explain()`; `evaluate.py` holds walk-forward evaluation (`Windows`: selection windows and a recent report window), horizon blocks and metrics; `record.py` holds hashes, the HTML report and MLflow logging; `justick.py` runs one series (horizons 1–7, 14 and 28, no Sunday targets) through evaluation and the final refit. `explain()` splits each forecast into input groups (tree SHAP for HGB/XGBoost, exact linear terms for DLinear).
- `app/backend/batch.py`: trains every candidate per series, skips series with `InsufficientData`, publishes all selections in one transaction, then updates the registry for changed champions.
- `app/backend/promotion.py`: relative-MAE score per block (1–7, 14, 28) on the selection windows, a veto when the recent window loses to persistence, selection with a 2% champion margin, persistence forecast, combining the chosen blocks into one forecast, registry helpers.
- `app/ops/` holds operations code that the service does not depend on; `app/backend` and `app/ingest` import it, never the other way round.
- `app/ops/market_calendar.py`: Garak trading days (closures differ from public holidays). `app/ops/quality.py`: per-series data quality on that calendar.
- `app/ops/alerts.py`: alerts from step outcomes (a failed fetch alone does not fail the run; `ingest-status.json` on `market-data` counts failed fetches in a row and two raise their own alert), `quality.json` and the watchdog's hours since the last success; one GitHub issue per alert, opened, updated and closed.
- `app/backend/monitoring.py`: forecast log rows (every candidate and persistence per as-of day, the published one marked), same-day replacement, the published model's report-window rows, and scores against persistence and a trend baseline. `/api/performance` reports backtest and live separately.
- `app/backend/store.py`: prices, runs, forecasts and active pointer; rejects replacing a newer snapshot.
- `app/backend/api.py`: `/api/catalog` lists the registry crops and grades that were published, in site order, and the site builds its lists from it, so a grade too thin to publish (onion HIGH on katSale) has no card; history aggregates with the usual intake, daily history for the chart (`/api/history`), active forecast with selection and explanations, run history; no model execution per request.
- `app/backend/export_static.py`: writes each response the frontend requests, through the FastAPI app, for the static site.
- `app/frontend/`: React site; `VITE_STATIC` reads exported JSON, `VITE_DATA_SOURCE` selects source labels.

### Provenance

Dataset SHA-256 identifies the input CSV and the as-of date the included subset. In daily runs, the `market_data_commit` tag points to the exact `market-data` commit used, and `code_commit` to the workflow's commit. Run IDs link published forecasts, MLflow runs and registry versions. Registry versions record a model configuration (`justick://{model_key}`), not a model file; models are retrained daily from recorded data and code. Evaluation and final refitted models are distinct.
