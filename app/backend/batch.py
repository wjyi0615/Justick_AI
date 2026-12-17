"""Import local CSV snapshots, train, and publish to the demo database."""
import argparse
import contextlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from rebuild.crops import BOTH, TRAINED, trained_series
from rebuild.data import DATA_DIR, InsufficientData, load_series, near_closures, source_csv
from rebuild.evaluate import block_label
from rebuild.models import MODEL_KEYS
from rebuild.record import sha256
from rebuild.justick import run
from app.backend.promotion import (block_ratio, choose, combine, current_champion, record_champion,
                                   registered_name)
from app.backend.monitoring import backtest_rows, log_rows, merge_log, read_log
from app.backend.quality import quality
from app.backend.store import publish

@contextlib.contextmanager
def batch_run(mlflow_uri, tags):
    """Parent MLflow run for one batch. Yields a registry client (None without MLflow)
    and a callback that records the batch outcome."""
    if not mlflow_uri:
        yield None, lambda published, skipped, checks: None
        return
    import mlflow
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("justick-rebuild")
    with mlflow.start_run(run_name="batch"):
        mlflow.set_tags({**tags, "kind": "batch"})

        def record(published, skipped, checks):
            mlflow.log_metrics({"published_series": published, "skipped_series": len(skipped),
                                **{f"quality.{series}.{key}": value for series, q in checks.items()
                                   for key, value in q.items() if not isinstance(value, str)}})
            mlflow.set_tags({f"quality.{series}.latest_date": q["latest_date"] for series, q in checks.items()})
            mlflow.set_tag("skipped", "; ".join(skipped) or "none")

        yield mlflow.MlflowClient(), record


def select(series, metas, champions):
    """Metadata and forecast to publish for one series. Each horizon block is chosen on its own
    against persistence (selection windows and the recent window), keeping champions[block]
    unless clearly beaten."""
    blocks = next(iter(metas.values()))["blocks"]
    decisions = {}
    for block in blocks:
        label = block_label(block)
        decision, reason = choose({key: block_ratio(meta, block) for key, meta in metas.items()},
                                  {key: block_ratio(meta, block, "report") for key, meta in metas.items()},
                                  champions.get(label))
        decisions[label] = (decision, reason, champions.get(label))
    forecasts = {key: pd.read_csv(Path(meta["run_dir"]) / "forecast.csv") for key, meta in metas.items()}
    return combine(series, metas, forecasts, decisions)


def batch(source_dir, state_dir, crops=TRAINED, grades=BOTH, as_of=None, mlflow_uri=None, mlflow_tags=None,
          model_keys=MODEL_KEYS[:1], forecast_log=None, today=None, keep_near_closures=False):
    """`forecast_log`: CSV that keeps every day's forecasts for monitoring; appended on success.
    `today` (default: now in Seoul) dates the data-quality checks written to quality.json.
    Near-closure days are left out of training and forecasts unless `keep_near_closures`;
    the published price history keeps them."""
    tags = mlflow_tags or {}
    today = today or datetime.now(ZoneInfo("Asia/Seoul")).date()
    closures = frozenset() if keep_near_closures else near_closures(source_dir)
    checks = {}
    with batch_run(mlflow_uri, tags) as (client, record):
        bundles, skipped, changes, logged = [], [], [], []
        for crop, grade in trained_series(crops, grades):
            source = source_csv(crop, source_dir)
            if not source.exists():  # the 2025 snapshot has the first six crops only
                skipped.append(f"{crop}/{grade}: no {source.name}")
                continue
            metas = {}
            series = load_series(source, grade, as_of)
            checks[f"{crop}.{grade}"] = quality(series, today)
            trading = series[~series["date"].isin(closures)].reset_index(drop=True)
            try:
                for key in model_keys:
                    run_dir = run(crop, grade, source, state_dir / "runs", as_of=as_of,
                                  mlflow_uri=mlflow_uri, mlflow_tags=tags, model_key=key, excluded_days=closures)
                    metas[key] = {**json.loads((run_dir / "metadata.json").read_text()), "run_dir": str(run_dir)}
            except InsufficientData as exc:
                skipped.append(f"{crop}/{grade}: {exc}")
                continue
            if any(sha256(source) != meta["dataset_sha256"] for meta in metas.values()):
                raise RuntimeError("Source changed before publication")
            names = {block_label(b): registered_name(crop, grade, block_label(b))
                     for b in next(iter(metas.values()))["blocks"]}
            champions = {label: current_champion(client, name) if client else None for label, name in names.items()}
            meta, forecast = select(trading, metas, champions)
            bundles.append((series, meta, forecast, backtest_rows(metas, meta)))
            logged.append(log_rows(trading, metas, meta))
            for label, name in names.items():
                if meta["selection"]["blocks"][label]["decision"] != champions[label]:
                    changes.append((name, meta, meta["selection"]["blocks"][label]))
        if not bundles:
            raise InsufficientData("No series had enough data: " + "; ".join(skipped))
        log = merge_log(read_log(forecast_log), pd.concat(logged, ignore_index=True))
        publish(state_dir / "justick.db", bundles, log)
        if forecast_log:
            forecast_log.parent.mkdir(parents=True, exist_ok=True)
            log.to_csv(forecast_log, index=False)
        (state_dir / "quality.json").write_text(json.dumps({"checked_on": str(today), "series": checks}, indent=2))
        record(len(bundles), skipped, checks)
        for name, meta, selection in changes if client else ():
            record_champion(client, name, selection["decision"], selection["mlflow_run_id"], {
                **tags, "as_of": meta["as_of"], "reason": selection["reason"],
                "previous_champion": selection["previous_champion"] or "none",
                "candidates": json.dumps(selection["candidates"], sort_keys=True)})
    print(f"Published {len(bundles)} crop/grade series")
    for line in skipped:
        print(f"Skipped {line}")
    return skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--state-dir", type=Path, default=Path(os.getenv("JUSTICK_STATE", "app-state")))
    parser.add_argument("--crop", choices=TRAINED, action="append")
    parser.add_argument("--grade", choices=BOTH, action="append")
    parser.add_argument("--as-of", help="Historical snapshot date YYYY-MM-DD")
    parser.add_argument("--model", choices=MODEL_KEYS, action="append",
                        help="Candidate model; repeat to compare. Default: the first registered model")
    parser.add_argument("--mlflow-uri", default=os.getenv("JUSTICK_MLFLOW_URI"),
                        help="MLflow tracking URI; needs rebuild/requirements-mlflow.txt")
    parser.add_argument("--mlflow-tag", action="append", default=[], metavar="KEY=VALUE",
                        help="Lineage tag for the batch and every series run")
    parser.add_argument("--keep-near-closures", action="store_true",
                        help="Train on near-closure days too (for comparison)")
    parser.add_argument("--forecast-log", type=Path,
                        help="CSV of every day's forecasts, appended after a successful publish")
    args = parser.parse_args()
    tags = dict(tag.split("=", 1) for tag in args.mlflow_tag)
    batch(args.source_dir, args.state_dir, args.crop or TRAINED, args.grade or BOTH, args.as_of,
          args.mlflow_uri, tags, tuple(args.model or MODEL_KEYS[:1]),
          args.forecast_log, keep_near_closures=args.keep_near_closures)

if __name__ == "__main__":
    main()
