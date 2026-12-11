"""Import local CSV snapshots, train, and publish to the demo database."""
import argparse
import contextlib
import json
import os
from pathlib import Path

import pandas as pd

from rebuild.justick import CROPS, DATA_DIR, GRADES, InsufficientData, load_series, run, sha256, source_csv
from app.backend.store import publish

@contextlib.contextmanager
def batch_run(mlflow_uri, tags):
    """Parent MLflow run for one batch; yields a callback that records its outcome."""
    if not mlflow_uri:
        yield lambda published, skipped: None
        return
    import mlflow
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("justick-rebuild")
    with mlflow.start_run(run_name="batch"):
        mlflow.set_tags({**tags, "kind": "batch"})

        def record(published, skipped):
            mlflow.log_metrics({"published_series": published, "skipped_series": len(skipped)})
            mlflow.set_tag("skipped", "; ".join(skipped) or "none")

        yield record


def batch(source_dir, state_dir, crops=CROPS, grades=GRADES, as_of=None, mlflow_uri=None, mlflow_tags=None):
    tags = mlflow_tags or {}
    with batch_run(mlflow_uri, tags) as record:
        bundles, skipped = [], []
        for crop in crops:
            source = source_csv(crop, source_dir)
            for grade in grades:
                try:
                    run_dir = run(crop, grade, source, state_dir / "runs", as_of=as_of,
                                  mlflow_uri=mlflow_uri, mlflow_tags=tags)
                except InsufficientData as exc:
                    skipped.append(f"{crop}/{grade}: {exc}")
                    continue
                meta = json.loads((run_dir / "metadata.json").read_text())
                series = load_series(source, grade, as_of)
                if sha256(source) != meta["dataset_sha256"]:
                    raise RuntimeError("Source changed before publication")
                forecast = pd.read_csv(run_dir / "forecast.csv")
                bundles.append((series, meta, forecast))
        if not bundles:
            raise InsufficientData("No series had enough data: " + "; ".join(skipped))
        publish(state_dir / "justick.db", bundles)
        record(len(bundles), skipped)
    print(f"Published {len(bundles)} crop/grade series")
    for line in skipped:
        print(f"Skipped {line}")
    return skipped

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--state-dir", type=Path, default=Path(os.getenv("JUSTICK_STATE", "app-state")))
    parser.add_argument("--crop", choices=CROPS, action="append")
    parser.add_argument("--grade", choices=GRADES, action="append")
    parser.add_argument("--as-of", help="Historical snapshot date YYYY-MM-DD")
    parser.add_argument("--mlflow-uri", default=os.getenv("JUSTICK_MLFLOW_URI"),
                        help="MLflow tracking URI; needs rebuild/requirements-mlflow.txt")
    parser.add_argument("--mlflow-tag", action="append", default=[], metavar="KEY=VALUE",
                        help="Lineage tag for the batch and every series run")
    args = parser.parse_args()
    tags = dict(tag.split("=", 1) for tag in args.mlflow_tag)
    batch(args.source_dir, args.state_dir, args.crop or CROPS, args.grade or GRADES, args.as_of,
          args.mlflow_uri, tags)

if __name__ == "__main__":
    main()
