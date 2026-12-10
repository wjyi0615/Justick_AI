# Reproducible ML Pipeline (2026 follow-up)

This is an **offline reconstruction**, not a replacement for the original 2025 LSTM/EWC production workflow. The historical notebooks, team repositories and model code remain unchanged.

## Run locally

Python 3.11 or 3.12, CPU only. No API keys, external services, or GPU required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r rebuild/requirements.txt
python rebuild/justick.py --crop cabbage --grade HIGH --out rebuild/runs
python -m pytest rebuild/tests -q
```

Use another crop (`cabbage`, `onion`, `potato`, `radish`, `sweetpotato`, `tomato`) or `--grade SPECIAL`. The default reads the checked-in June 10, 2025 data. `--as-of 2025-05-20` truncates the history. `--holdout-days 90` and `--horizons 1 7 28` are configurable. Open the printed `report.html` locally.

### Artifacts

| Artifact | Meaning |
| --- | --- |
| metadata.json | Dataset SHA-256, Git commit/dirty state, features, seed, parameters, evaluation, artifact hashes |
| holdout_predictions.csv | Origin/target dates, actual price, baseline and model forecast |
| forecast.csv | Point forecast for each selected calendar horizon, using the last historical observation |
| evaluation_h*.joblib | Model fitted only on labels available at the cutoff |
| forecast_h*.joblib | Model refitted on all available labeled history |
| report.html | Evaluation table, actual/predicted curves and provenance |

Model files are pickle-based; only load trusted artifacts. No tracked production data or credentials should be written to generated reports.

## Evaluation design

The original date-based files and EWC experiments are preserved. This reconstruction uses a simple gradient boosting regressor and persistence baseline (last known price). Features use only prices and intake observed at or before the forecast origin. Lags count observations, not calendar days. Labels are joined on the exact future calendar date; dates without market observations are omitted from evaluation.

Training uses target dates at or before the cutoff. Holdout uses forecast origins strictly after the cutoff. Straddling samples are excluded, and the fitted evaluation model is fixed throughout the holdout. Past observations within the holdout become available at their actual origin dates. This is a rolling-origin evaluation with fixed model parameters, not a single 90-day multi-step forecast and not a simulation of online EWC updates.

After evaluation a separate final model is refitted on all labeled history up to the as-of date. A future target can fall on a non-trading day. The output is an experimental forecast, not a live quotation. No claims about performance are made until a run produces its metrics.

The legacy PredictionManager emits 28 consecutive dates by merging forecasts and the team uploader expects year/month/day/avg_price/rate. The new CSV shares these fields but adds horizon_days and contains only the selected point forecasts. It is **not a drop-in replacement** and does not send requests to the old API.

## Optional MLflow

```bash
pip install -r rebuild/requirements-mlflow.txt
python rebuild/justick.py --crop cabbage --grade HIGH --mlflow-uri sqlite:///rebuild/runs/mlflow.db
mlflow ui --backend-store-uri sqlite:///rebuild/runs/mlflow.db
```

Run parameters, metrics and generated artifacts are logged through the MLflow client. Use a local trusted tracking URI; this may upload experiment artifacts to that configured store. MLflow is an optional integration, not a custom metadata platform or production model registry.

## Follow-up scope

Original LSTM/EWC checkpoints and their historical performance are not reproduced here. Real-time crawling, online updates, model promotion, server deployment and the original web UI are outside this reconstruction. The original contributors' repositories are linked in the main README.
