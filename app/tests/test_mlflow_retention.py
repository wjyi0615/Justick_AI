import time

import pytest

mlflow = pytest.importorskip("mlflow")

from app.ops.mlflow_retention import apply, prune_candidates  # noqa: E402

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


def test_old_losing_candidates_are_removed_and_champions_survive(tmp_path):
    db = tmp_path / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    client = mlflow.MlflowClient()
    experiment_id = client.create_experiment("t")
    now = int(time.time() * 1000)
    old_parent, old_winner, old_loser = _batch(client, experiment_id, now - 10 * DAY_MS)
    new_parent, new_winner, new_loser = _batch(client, experiment_id, now - DAY_MS)
    client.create_registered_model("m")
    client.create_model_version("m", source="justick://hgb", run_id=old_winner)
    client.set_registered_model_alias("m", "champion", "1")

    assert prune_candidates(db, keep_days=7, now_ms=now) == [old_loser]
    apply(db, [old_loser])

    remaining = {r.info.run_id for r in client.search_runs([experiment_id])}
    assert remaining == {old_parent, old_winner, new_parent, new_winner, new_loser}
    champion = client.get_model_version_by_alias("m", "champion")
    assert client.get_run(champion.run_id).data.metrics == {"h1_mae": 1.0}
