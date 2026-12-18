import time

import pytest

mlflow = pytest.importorskip("mlflow")

from app.ops.mlflow_archive import merge, move  # noqa: E402

DAY_MS = 86_400_000


def _batch(client, experiment_id, start_ms):
    parent = client.create_run(experiment_id, start_time=start_ms, run_name="batch")
    children = []
    for name in ("winner", "loser"):
        child = client.create_run(experiment_id, start_time=start_ms, run_name=name,
                                  tags={"mlflow.parentRunId": parent.info.run_id})
        client.log_metric(child.info.run_id, "h1_mae", 1.0)
        children.append(child.info.run_id)
    return parent.info.run_id, *children


def _run_ids(uri):
    mlflow.set_tracking_uri(uri)
    return set(mlflow.search_runs(search_all_experiments=True)["run_id"])


def test_old_losing_candidates_move_to_the_archive_and_nothing_is_lost(tmp_path):
    db = tmp_path / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    client = mlflow.MlflowClient()
    experiment_id = client.create_experiment("t")
    now = int(time.time() * 1000)
    old_parent, old_winner, old_loser = _batch(client, experiment_id, now - 10 * DAY_MS)
    older_parent, older_winner, older_loser = _batch(client, experiment_id, now - 20 * DAY_MS)
    new_parent, new_winner, new_loser = _batch(client, experiment_id, now - DAY_MS)
    client.create_registered_model("m")
    client.create_model_version("m", source="justick://hgb", run_id=old_winner)
    client.set_registered_model_alias("m", "champion", "1")
    everything = _run_ids(f"sqlite:///{db}")

    assert move(db, tmp_path / "a.db.gz", keep_days=7, now_ms=now) == 3
    assert move(db, tmp_path / "b.db.gz", keep_days=7, now_ms=now) == 0

    kept = _run_ids(f"sqlite:///{db}")
    moved = {old_loser, older_winner, older_loser}
    assert kept == everything - moved
    client = mlflow.MlflowClient()
    champion = client.get_model_version_by_alias("m", "champion")
    assert client.get_run(champion.run_id).data.metrics == {"h1_mae": 1.0}

    merge(tmp_path / "view.db", [tmp_path / "a.db.gz", tmp_path / "a.db.gz"])
    view = f"sqlite:///{tmp_path / 'view.db'}"
    assert _run_ids(view) == moved
    assert mlflow.MlflowClient().get_run(old_loser).data.metrics == {"h1_mae": 1.0}
