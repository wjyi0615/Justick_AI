# Justick architecture

## 2025 original (team project)

The original linked repositories cover crawler, preprocessing, prediction manager, upload, web and deployment settings. See the [root README](../README.md) for credits. Historical experiments include XGBoost, LSTM/EWC and DLinear. The original web service is not verified to be running.

## 2026 daily pipeline

```mermaid
flowchart TD
  A[data.go.kr katSale API] --> B[app/ingest/kat_sale.py]
  B --> C[(market-data branch: per-crop CSV)]
  C --> D[app/backend/batch.py]
  D --> E[rebuild/justick.py: features, holdout, final refit per candidate]
  E --> F[app/backend/promotion.py: score vs persistence, champion margin]
  E -. nested runs .-> G[(mlflow-data branch: MLflow SQLite)]
  F -. champion alias .-> G
  F --> H[app/backend/store.py: atomic SQLite publication]
  H --> I[app/backend/export_static.py: API responses as JSON]
  I --> J[GitHub Pages: React site]
  H --> K[FastAPI + Nginx: local Docker demo]
```

`.github/workflows/daily-site.yml` runs the top path at 06:31 and 12:31 KST. Data branches are checked out and saved by `.github/scripts/data-branch.sh`.

### Boundaries

- `app/ingest/kat_sale.py`: Garak (110001) settlements per crop and day, retries transport errors and 5xx, excludes correction trades, aggregates kg trades per grade, merges into CSV and resumes from stored days.
- `rebuild/justick.py`: feature/target construction, fixed-model holdout, final refit, run metadata, optional MLflow logging. `MODELS` maps model keys to builders.
- `app/backend/batch.py`: trains every candidate per series, skips series with `InsufficientData`, publishes all selections in one transaction, then updates the registry for changed champions.
- `app/backend/promotion.py`: relative-MAE score, selection with a 2% champion margin, persistence forecast, registry helpers.
- `app/backend/store.py`: prices, runs, forecasts and active pointer; rejects replacing a newer snapshot.
- `app/backend/api.py`: history aggregates, active forecast with selection, run history; no model execution per request.
- `app/backend/export_static.py`: writes each response the frontend requests, through the FastAPI app, for the static site.
- `app/frontend/`: React site; `VITE_STATIC` reads exported JSON, `VITE_DATA_SOURCE` selects source labels.

### Provenance

Dataset SHA-256 identifies the input CSV and the as-of date the included subset. In daily runs, the `market_data_commit` tag points to the exact `market-data` commit used, and `code_commit` to the workflow's commit. Run IDs link published forecasts, MLflow runs and registry versions. Registry versions record a model configuration (`justick://{model_key}`), not a model file; models are retrained daily from recorded data and code. Evaluation and final refitted models are distinct.
