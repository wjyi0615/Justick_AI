# Justick architecture

## 2025 original (team project)

The original linked repositories cover crawler, preprocessing, prediction manager, upload, web and deployment settings. See [root README](../README.md) for credits. Historical experiments include XGBoost, LSTM/EWC and DLinear. The original web service is not verified to be running.

## 2026 independent implementation

```mermaid
flowchart TD
  A[Historical CSV or complete local snapshot] --> B[Batch]
  B --> C[Validation and causal features]
  C --> D[Calendar-horizon training and holdout evaluation]
  D --> E[Run metadata and model artifacts]
  D --> F[Atomic SQLite publication]
  F --> G[Read-only FastAPI]
  G --> H[Nginx and React dashboard]
  E -. optional standalone logging .-> I[MLflow]
```

### Boundaries

- `rebuild/justick.py`: common feature/target construction, fixed-model holdout, final refit, artifacts and experiment metadata.
- `app/backend/batch.py`: complete local snapshot import; all requested series trained before transactional publication.
- `app/backend/store.py`: prices, runs, forecasts and active pointer. Active older-snapshot replacement is rejected.
- `app/backend/api.py`: history aggregates, active forecasts and experiment history; no model execution per request.
- `app/frontend/`: historical dashboard, selectors, comparison metrics.
- `compose.yaml`: batch, API and reverse proxy/web; local port only.
- `app/tests/browser_smoke.py`: HTTP and Chromium checks plus real screenshots and numerical evidence.

### Provenance

Dataset SHA-256 identifies the complete input CSV, as-of date identifies the included subset. Run ID links artifacts and published forecast rows. The training module SHA-256 identifies the Python training code even in a Docker image without Git. Git commit and tracked-file dirty status are available only when Git metadata is present. Model files have hashes; these are not signed attestations. Evaluation and final refitted models are distinct. Model registry, promotion, rollback and online serving are future work.

## Phase 2 estimator boundary

`ForecastModel` defines fit, predict and get_params; `model_factory` selects a tabular estimator by stable key. `save_model` and `load_model` use trusted local joblib artifacts. Both current estimators use the same calendar-horizon examples and holdout. `rebuild/compare.py` verifies input dataset and identical evaluation rows before writing a comparison table. This is a comparison workflow, not model registry or serving. The default batch remains unchanged; optional XGBoost has a separate dependency file and CI. Sequence model adapters are future work.
