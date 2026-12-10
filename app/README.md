# Justick integrated reconstruction (2026)

One-repository demonstration inspired by the 2025 team project. The original project and individual contributions remain credited in the root README. No teammate repository files are vendored; their public interfaces and workflow were used as references.

## Run on Mac or Linux

With Docker Desktop or Docker Engine and Compose:

```sh
docker compose up --build
```

Open http://localhost:8080 after batch processing and API startup. The batch loads six checked-in historical CSVs, trains 12 crop/grade combinations and publishes to SQLite. It does not contact the legacy site or external market APIs. To stop without deleting the experiment history, use `docker compose down`.

A subsequent batch can run with `docker compose run --rm batch`. For new observations, mount a directory of complete historical CSV snapshots read-only and pass it explicitly:

```sh
docker compose run --rm -v "$PWD/new-snapshots:/input:ro" batch python -m app.backend.batch --source-dir /input
```

Each file must be named like `cabbage_separated.csv` with year, month, day, rate, avg_price and intake columns; use the same units and source semantics as the historical data. This is an import boundary, not a live crawler. Data provenance and license for newly provided files are the operator's responsibility.

For local development: install `app/requirements.txt`, run `python -m app.backend.batch --crop cabbage --grade HIGH`, then `uvicorn app.backend.api:app_factory --factory`. In another terminal, run `npm install && npm run dev` from `app/frontend`.

## Architecture

- **Batch:** validate local snapshots, run the reproducible training and evaluation pipeline, publish observations, forecasts and experiment metadata in one SQLite transaction.
- **API:** read-only FastAPI endpoints for daily/weekly/monthly historical data, forecast results, experiment history and active model provenance.
- **Web:** new React dashboard, crop and grade selection, historical price chart, point forecasts and baseline comparison.
- **Deployment:** Docker Compose, Nginx reverse proxy, health check and optional Linux systemd timer example. The timer repeats the historical import unless new data is provided; it is not automatically installed.
- **ML:** uses the independent 2026 gradient boosting pipeline, not the original LSTM/EWC checkpoints. Optional MLflow logging remains available via the standalone rebuild CLI.

The demo is local-only by default and has no authentication. Do not expose it publicly without implementing security controls. SQLite replaces the legacy Spring/MySQL backend in this reconstruction. Retail price/weather widgets, the old crawler, live API uploads, original UI styling and continuous online EWC updates are not reproduced. Historical 1/7/28 point forecasts are not a 28-day continuous price curve. Training history is stored, but no automated model promotion threshold or production rollback is implemented.

## Tests

```sh
pip install -r app/requirements.txt
OMP_NUM_THREADS=2 python -m pytest rebuild/tests app/tests -q
cd app/frontend && npm install && npm run build
```

See [original implementation references](../README.md) and [evaluation protocol](../rebuild/README.md).

## Browser and metric evidence

With the Compose demo running and 12 series published, install `playwright==1.51.0`, run `python -m playwright install chromium`, then `python app/tests/browser_smoke.py` from the repository root. This checks all published series and interactive selectors and writes `evidence/metrics.csv`, `forecast-evidence.json`, `summary.md` and screenshots. The integrated CI uploads the generated files; a workflow definition alone is not evidence of execution.
