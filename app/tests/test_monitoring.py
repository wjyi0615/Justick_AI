import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.backend.api import create_app
from app.backend.batch import batch
from app.backend.monitoring import LOG_COLUMNS, backtest_rows, log_rows, merge_log, scores
from app.backend.store import publish
from rebuild.data import DATA_DIR

# 2026-12-10 is a Thursday: +1 and +14 days are Friday 12/11 and Thursday 12/24.
SERIES = pd.DataFrame({"date": pd.to_datetime(["2026-12-09", "2026-12-10"]), "avg_price": [140.0, 150.0],
                       "intake": [10.0, 12.0]})


def _candidate(tmp_path, key, prices, holdout):
    run_dir = tmp_path / key
    run_dir.mkdir()
    pd.DataFrame({"year": 2026, "month": 12, "day": [11, 24], "avg_price": prices, "rate": "HIGH",
                  "horizon_days": [1, 14]}).to_csv(run_dir / "forecast.csv", index=False)
    pd.DataFrame(holdout, columns=["origin_date", "target_date", "actual", "horizon_days", "prediction", "baseline",
                                   "fold", "trend"]).to_csv(run_dir / "holdout_predictions.csv", index=False)
    return {"run_id": key, "mlflow_run_id": f"ml-{key}", "run_dir": str(run_dir), "grade": "HIGH",
            "horizons": [1, 14], "evaluation": [], "report": []}


@pytest.fixture
def candidates(tmp_path):
    # Only the report window is a backtest; selection windows were used to choose the model.
    holdout = [("2026-08-01", "2026-08-02", 80, 1, 70, 75, "select-1", 1.0),
               ("2026-09-20", "2026-09-21", 110, 1, 104, 100, "report", 5.0),
               ("2026-09-20", "2026-10-04", 90, 14, 95, 100, "report", -3.0)]
    return {"hgb": _candidate(tmp_path, "hgb", [151, 160], holdout),
            "xgb": _candidate(tmp_path, "xgb", [153, 170], [(*row[:4], row[4] + 1, *row[5:]) for row in holdout])}


SELECTED = {"run_id": "r1-selected", "crop": "cabbage", "grade": "HIGH", "as_of": "2026-12-10",
            "horizon_models": {"1": "hgb", "14": "persistence"}}


def test_log_has_every_candidate_and_persistence_with_the_published_one_marked(candidates):
    rows = log_rows(SERIES, candidates, SELECTED)
    assert list(rows.columns) == LOG_COLUMNS
    by = rows.set_index(["horizon", "model_key"])
    assert by.loc[(1, "hgb"), "price"] == 151 and by.loc[(1, "hgb"), "published"] == 1
    assert by.loc[(1, "xgb"), "published"] == 0 and by.loc[(1, "persistence"), "published"] == 0
    assert by.loc[(14, "persistence"), "price"] == 150 and by.loc[(14, "persistence"), "published"] == 1
    assert by.loc[(14, "hgb"), "target_date"] == "2026-12-24"
    assert set(rows["as_of"]) == {"2026-12-10"} and set(rows["run_id"]) == {"r1-selected"}
    assert by.loc[(1, "xgb"), "mlflow_run_id"] == "ml-xgb" and by.loc[(1, "persistence"), "mlflow_run_id"] == ""


def test_rows_logged_before_the_mlflow_column_merge_with_an_empty_id(candidates):
    old = log_rows(SERIES, candidates, SELECTED).drop(columns="mlflow_run_id").assign(as_of="2026-12-09")
    log = merge_log(old, log_rows(SERIES, candidates, SELECTED))
    assert list(log.columns) == LOG_COLUMNS
    assert set(log[log["as_of"] == "2026-12-09"]["mlflow_run_id"]) == {""}


def test_a_rerun_on_the_same_day_replaces_that_day_only(candidates):
    first = log_rows(SERIES, candidates, SELECTED)
    earlier = first.assign(as_of="2026-12-09", run_id="r0-selected")
    rerun = first.assign(price=first["price"] + 1, run_id="r2-selected")
    log = merge_log(merge_log(None, earlier), first)
    log = merge_log(log, rerun)
    assert len(log) == 2 * len(first)
    assert set(log[log["as_of"] == "2026-12-10"]["run_id"]) == {"r2-selected"}
    assert set(log[log["as_of"] == "2026-12-09"]["run_id"]) == {"r0-selected"}


def test_backtest_is_the_report_window_of_the_published_model_per_horizon(candidates):
    rows = backtest_rows(candidates, SELECTED)
    assert set(rows["origin_date"]) == {"2026-09-20"}
    rows = rows.set_index("horizon")
    assert rows.loc[1, "prediction"] == 104 and rows.loc[1, "model_key"] == "hgb"
    # A persistence block's backtest is persistence itself.
    assert rows.loc[14, "prediction"] == rows.loc[14, "baseline"] == 100
    assert rows.loc[14, "model_key"] == "persistence"


def test_scores_compare_with_persistence_and_count_direction_only_when_the_price_moved():
    pairs = pd.DataFrame({"forecast": [110, 95, 100, 120], "actual": [120, 90, 100, 90], "base": [100] * 4,
                          "trend": [5, 3, 0, -2]})
    s = scores(pairs)
    assert s["n"] == 4
    assert s["mae"] == pytest.approx((10 + 5 + 0 + 30) / 4)
    assert s["persistence_mae"] == pytest.approx((20 + 10 + 0 + 10) / 4)
    assert s["ratio"] == pytest.approx(45 / 40)
    assert s["direction"] == pytest.approx(2 / 3)  # the unchanged day is not a direction call
    assert s["trend_direction"] == pytest.approx(2 / 3)  # up (right), up (wrong), down (right)
    assert scores(pairs.iloc[:0]) == {"n": 0, "mae": None, "persistence_mae": None, "ratio": None, "direction": None,
                                      "trend_direction": None}


def test_performance_scores_matured_forecasts_and_keeps_backtest_apart(tmp_path, candidates):
    days = pd.to_datetime(["2026-12-09", "2026-12-10", "2026-12-11"])
    series = pd.DataFrame({"date": days, "avg_price": [140.0, 150.0, 160.0], "intake": [10.0] * 3})
    meta = {**SELECTED, "as_of": "2026-12-11", "model": "test", "dataset_sha256": "x", "evaluation": [],
            "blocks": [[1], [14]]}
    forecast = pd.DataFrame({"year": [2026], "month": [12], "day": [12], "avg_price": [161], "horizon_days": [1]})
    log = log_rows(SERIES, candidates, SELECTED)
    path = tmp_path / "demo.db"
    publish(path, [(series, meta, forecast, backtest_rows(candidates, SELECTED))], log)
    with TestClient(create_app(path)) as client:
        report = client.get("/api/performance/cabbage/HIGH").json()
        assert client.get("/api/performance/onion/SPECIAL").status_code == 404
    blocks = {b["block"]: b for b in report["blocks"]}
    # 12/10's 1-day forecast (HGB 151) matured on 12/11 at 160; persistence said 150.
    # Three stored days are too few for a seven-observation trend.
    assert blocks["1"]["live"] == {"n": 1, "mae": 9, "persistence_mae": 10, "ratio": 0.9, "direction": 1.0,
                                   "trend_direction": None}
    assert blocks["1"]["shadow"]["xgb"]["mae"] == 7
    assert blocks["14"]["live"]["n"] == 0
    assert report["live"] == {"first_as_of": "2026-12-10", "matured": 1, "pending": 1, "next_target": "2026-12-24"}
    assert blocks["1"]["backtest"]["mae"] == 6 and blocks["1"]["backtest"]["model_key"] == "hgb"
    assert blocks["1"]["backtest"]["trend_direction"] == 1.0
    assert blocks["14"]["backtest"]["ratio"] == 1.0 and blocks["14"]["backtest"]["direction"] is None
    assert report["recent"] == [{"as_of": "2026-12-10", "target_date": "2026-12-11", "horizon": 1,
                                 "model_key": "hgb", "forecast": 151, "actual": 160, "base": 150}]
    assert report["backtest_series"]["1"] == {"target_date": ["2026-09-21"], "actual": [110], "forecast": [104]}


def test_batch_appends_to_the_forecast_log(tmp_path):
    log = tmp_path / "log" / "forecast_log.csv"
    batch(DATA_DIR, tmp_path / "state", ["cabbage"], ["HIGH"], forecast_log=log)
    first = pd.read_csv(log)
    assert set(first["model_key"]) == {"hist-gradient-boosting", "persistence"}
    assert first.groupby("horizon")["published"].sum().eq(1).all()
    batch(DATA_DIR, tmp_path / "state2", ["cabbage"], ["HIGH"], forecast_log=log)
    assert len(pd.read_csv(log)) == len(first)  # same as_of: replaced, not duplicated
    with TestClient(create_app(tmp_path / "state2" / "justick.db")) as client:
        report = client.get("/api/performance/cabbage/HIGH").json()
    assert {b["block"] for b in report["blocks"]} == {"1-7", "14", "28"}
    assert all(b["backtest"]["n"] > 0 for b in report["blocks"])
    assert report["live"]["pending"] > 0


def test_a_near_closure_day_is_not_a_result(tmp_path, candidates):
    days = pd.date_range("2026-12-01", "2026-12-12")
    # 12/11 traded a hundredth of the usual volume at a price nobody else paid.
    series = pd.DataFrame({"date": days, "avg_price": [150.0] * 10 + [900.0, 160.0], "intake": [10.0] * 10 + [0.1, 10.0]})
    meta = {**SELECTED, "as_of": "2026-12-12", "model": "test", "dataset_sha256": "x", "evaluation": [],
            "blocks": [[1], [14]]}
    forecast = pd.DataFrame({"year": [2026], "month": [12], "day": [13], "avg_price": [161], "horizon_days": [1]})
    path = tmp_path / "demo.db"
    publish(path, [(series, meta, forecast, backtest_rows(candidates, SELECTED))], log_rows(SERIES, candidates, SELECTED))
    with TestClient(create_app(path)) as client:
        report = client.get("/api/performance/cabbage/HIGH").json()
    assert report["live"]["matured"] == 0 and report["recent"] == []
