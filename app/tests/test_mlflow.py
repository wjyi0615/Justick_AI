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
    # Data quality of what was trained on, per series, on the batch run.
    assert parent.data.metrics["quality.cabbage.HIGH.rows"] > 0
    assert "quality.cabbage.SPECIAL.stale_days" in parent.data.metrics

    for child in children:
        assert child.data.tags["mlflow.parentRunId"] == parent.info.run_id
        assert child.data.tags["market_data_commit"] == "abc123"
        run_dir = tmp_path / "state" / "runs" / child.data.tags["mlflow.runName"]
        metadata = json.loads((run_dir / "metadata.json").read_text())
        assert child.data.params["dataset_sha256"] == metadata["dataset_sha256"]
        h1 = next(e for e in metadata["evaluation"] if e["horizon_days"] == 1)
        assert child.data.metrics["h1_model_mae"] == pytest.approx(h1["model"]["mae"])
        assert child.data.metrics["h1_test_samples"] == h1["test_samples"]
        # Forecast values live in the forecast log, not in MLflow metrics.
        assert not any(key.startswith("forecast_h") for key in child.data.metrics)
        assert child.data.tags["version.sklearn"] == metadata["versions"]["sklearn"]
        assert mlflow.MlflowClient().list_artifacts(child.info.run_id) == []


def test_forecast_log_rows_point_to_their_mlflow_runs(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    log = tmp_path / "forecast_log.csv"
    batch(DATA_DIR, tmp_path / "state", ["cabbage"], ["HIGH"], mlflow_uri=uri, forecast_log=log)
    rows = pd.read_csv(log, keep_default_na=False)
    mlflow.set_tracking_uri(uri)
    children = {r.info.run_id for r in mlflow.search_runs(experiment_names=["justick-rebuild"], output_format="list")
                if r.data.tags.get("mlflow.parentRunId")}
    assert set(rows[rows.model_key != "persistence"].mlflow_run_id) <= children
    assert set(rows[rows.model_key == "persistence"].mlflow_run_id) == {""}


def test_registry_records_a_champion_per_horizon_once_and_keeps_it_on_the_same_data(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    for day in ("1", "2"):
        batch(DATA_DIR, tmp_path / f"state{day}", ["cabbage"], ["SPECIAL"], mlflow_uri=uri,
              mlflow_tags={"trigger": f"test{day}"})
    client = mlflow.MlflowClient(tracking_uri=uri)

    from app.backend.api import create_app
    from fastapi.testclient import TestClient
    with TestClient(create_app(tmp_path / "state2" / "justick.db")) as api:
        blocks = api.get("/api/forecast/cabbage/SPECIAL").json()["selection"]["blocks"]
    for label in ("1-7", "14", "28"):
        name = f"justick-cabbage-special-h{label}"
        versions = client.search_model_versions(f"name='{name}'")
        champion = client.get_model_version_by_alias(name, "champion")
        assert len(versions) == 1 and champion.version == versions[0].version
        assert champion.tags["trigger"] == "test1"
        assert champion.tags["reason"] in ("first selection", "no candidate beat persistence",
                                             "lost to persistence in the recent window")
        assert blocks[label]["decision"] == champion.tags["model_key"]
        assert blocks[label]["previous_champion"] == champion.tags["model_key"]
        if champion.tags["model_key"] != "persistence":
            assert champion.run_id
