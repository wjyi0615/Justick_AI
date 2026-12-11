import json

import pandas as pd
import pytest

from app.backend.batch import batch
from rebuild.justick import DATA_DIR

mlflow = pytest.importorskip("mlflow")


def test_batch_logs_one_parent_and_a_nested_run_per_series(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    tags = {"market_data_commit": "abc123", "workflow_run": "https://example.invalid/run/1"}
    batch(DATA_DIR, tmp_path / "state", ["cabbage"], ["HIGH", "SPECIAL"], mlflow_uri=uri, mlflow_tags=tags)

    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["justick-rebuild"], output_format="list")
    parents = [r for r in runs if r.data.tags.get("kind") == "batch"]
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId")]
    assert len(parents) == 1 and len(children) == 2
    parent = parents[0]
    assert parent.data.metrics["published_series"] == 2
    assert parent.data.tags["skipped"] == "none"
    assert parent.data.tags["market_data_commit"] == "abc123"

    for child in children:
        assert child.data.tags["mlflow.parentRunId"] == parent.info.run_id
        assert child.data.tags["market_data_commit"] == "abc123"
        run_dir = tmp_path / "state" / "runs" / child.data.tags["mlflow.runName"]
        metadata = json.loads((run_dir / "metadata.json").read_text())
        assert child.data.params["dataset_sha256"] == metadata["dataset_sha256"]
        h1 = next(e for e in metadata["evaluation"] if e["horizon_days"] == 1)
        assert child.data.metrics["h1_model_mae"] == pytest.approx(h1["model"]["mae"])
        assert child.data.metrics["h1_test_samples"] == h1["test_samples"]
        forecast = pd.read_csv(run_dir / "forecast.csv").set_index("horizon_days")["avg_price"]
        assert child.data.metrics["forecast_h28"] == forecast[28]
        assert child.data.tags["version.sklearn"] == metadata["versions"]["sklearn"]
        assert mlflow.MlflowClient().list_artifacts(child.info.run_id) == []
