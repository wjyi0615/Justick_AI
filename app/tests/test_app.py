import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.backend.api import create_app
from app.backend.store import publish
from app.backend.batch import batch
from app.backend.monitoring import BACKTEST_COLUMNS
from rebuild.data import DATA_DIR

NO_BACKTEST = pd.DataFrame(columns=BACKTEST_COLUMNS)

def bundle(rid="run1", date="2025-06-10"):
    series = pd.DataFrame({"date":pd.to_datetime([date]),"avg_price":[1200],"intake":[30]})
    meta = {"run_id":rid,"crop":"cabbage","grade":"HIGH","as_of":date,"model":"test",
            "dataset_sha256":"test-hash","evaluation":[],"blocks":[[1]]}
    forecast = pd.DataFrame({"year":[2025],"month":[6],"day":[11],"avg_price":[1300],"horizon_days":[1]})
    return series, meta, forecast, NO_BACKTEST

def test_publication_and_api(tmp_path):
    path = tmp_path / "demo.db"
    publish(path,[bundle()])
    with TestClient(create_app(path)) as client:
        assert client.get("/api/health").json()["published_series"] == 1
        assert client.get("/api/catalog").json() == [{"key": "cabbage", "name": "배추", "group": "잎채소", "unit": "10kg",
            "grades": [{"grade": "HIGH", "as_of": "2025-06-10", "run_id": "run1"}]}]
        assert client.get("/api/series/cabbage/HIGH").json()[0]["price"] == 1200
        assert client.get("/api/series/cabbage/HIGH?period=weekly").json()[0]["intake"] == 30
        assert client.get("/api/series/cabbage/HIGH?period=monthly").json()[0]["price"] == 1200
        assert client.get("/api/forecast/cabbage/HIGH").json()["forecasts"][0]["price"] == 1300
        assert client.get("/api/forecast/onion/HIGH").status_code == 404
        assert client.get("/api/series/unknown/HIGH").status_code == 422
        assert client.get("/api/runs/cabbage/HIGH").json()[0]["run_id"] == "run1"
        with pytest.raises(ValueError):
            publish(path,[bundle("older","2025-06-09")])
        assert client.get("/api/forecast/cabbage/HIGH").json()["run_id"] == "run1"

def test_real_data_batch(tmp_path):
    batch(DATA_DIR,tmp_path,["cabbage"],["HIGH"])
    with TestClient(create_app(tmp_path/"justick.db")) as client:
        r=client.get("/api/forecast/cabbage/HIGH")
        assert r.status_code == 200
        assert {7, 14, 28} <= {f["horizon"] for f in r.json()["forecasts"]}
        assert r.json()["as_of"] == "2025-06-10"
        assert len(r.json()["evaluation"]) == 9
        assert len(r.json()["training_code_sha256"]) == 64
        assert r.json()["versions"]["python"]
        # Each horizon block is decided on its own. Where HGB does not beat persistence,
        # that block publishes persistence and reports persistence's own error.
        blocks = r.json()["selection"]["blocks"]
        assert set(blocks) == {"1-7", "14", "28"}
        for label, choice in blocks.items():
            beats = choice["candidates"]["hist-gradient-boosting"] < 1
            assert choice["decision"] == ("hist-gradient-boosting" if beats else "persistence")
            for h in choice["horizons"]:
                evaluation = next(e for e in r.json()["evaluation"] if e["horizon_days"] == h)
                assert (evaluation["model"] == evaluation["baseline"]) == (not beats)
        assert r.json()["model_key"] == "per-block"
        # Every horizon a model published carries an additive explanation of its forecast.
        explained = r.json()["explanations"]
        for f in r.json()["forecasts"]:
            if decision_of := next(c["decision"] for c in blocks.values() if f["horizon"] in c["horizons"]):
                if decision_of != "persistence":
                    e = explained[str(f["horizon"])]
                    assert e["base"] + sum(e["groups"].values()) == pytest.approx(f["price"], abs=1)
        decision = {str(h): choice["decision"] for choice in blocks.values() for h in choice["horizons"]}
        history = client.get("/api/series/cabbage/HIGH?period=daily&limit=1").json()
        for f in r.json()["forecasts"]:
            if decision[str(f["horizon"])] == "persistence":
                assert f["price"] == history[-1]["price"]
        assert len(client.get("/api/series/cabbage/HIGH").json()) == 90


def test_static_export_mirrors_api_responses(tmp_path):
    from app.backend.export_static import export, frontend_urls, static_path
    from rebuild.crops import trained_series
    db = tmp_path / "demo.db"
    publish(db, [bundle()])
    out = tmp_path / "site"
    # Only cabbage HIGH has a forecast and a performance record; every other series 404s on both.
    assert export(db, out) == len(frontend_urls()) - 2 * (len(trained_series()) - 1)
    assert static_path("/api/series/cabbage/HIGH?period=daily&limit=2") == "api/series/cabbage/HIGH/period-daily_limit-2.json"
    with TestClient(create_app(db)) as client:
        for url in ("/api/series/cabbage/HIGH?period=daily&limit=2", "/api/forecast/cabbage/HIGH", "/api/home/HIGH"):
            assert json.loads((out / static_path(url)).read_text(encoding="utf-8")) == client.get(url).json()
    assert not (out / static_path("/api/forecast/onion/HIGH")).exists()


def test_home_holds_every_published_card_with_only_what_it_shows(tmp_path):
    path = tmp_path / "demo.db"
    series, meta, _, _ = bundle(date="2025-06-30")
    series = pd.DataFrame({"date": pd.date_range("2025-05-01", "2025-06-30"), "avg_price": range(1000, 1061),
                           "intake": [100.0] * 60 + [10.0]})
    week = {"horizons": [1, 2, 3, 4, 5, 6, 7], "decision": "xgboost"}
    meta["selection"] = {"blocks": {"1-7": week, "14": {"horizons": [14], "decision": "persistence"}}}
    forecast = pd.DataFrame({"year": 2025, "month": 7, "day": [1, 7, 14], "avg_price": [1070, 1080, 1090],
                             "horizon_days": [1, 7, 14]})
    publish(path, [(series, meta, forecast, NO_BACKTEST)])
    with TestClient(create_app(path)) as client:
        [card] = client.get("/api/home/HIGH").json()
        daily = client.get("/api/series/cabbage/HIGH?period=daily&limit=30").json()
        usual = client.get("/api/usual/cabbage/HIGH").json()
        assert client.get("/api/home/SPECIAL").json() == []
    assert card == {"key": "cabbage", "date": [row["label"] for row in daily], "price": [row["price"] for row in daily],
                    "intake": 10.0, "usual_intake": 100.0,
                    "forecast": {"forecasts": [{"horizon": 7, "date": "2025-07-07", "price": 1080}],
                                 "selection": {"blocks": {"1-7": week}}},
                    "usual": {"now": usual["now"], "usual": usual["usual"]}}
    assert len(card["date"]) == 30


def test_batch_skips_a_series_too_sparse_to_evaluate(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    data = pd.read_csv(DATA_DIR / "cabbage_separated.csv")
    high = data["rate"].str.upper() == "HIGH"
    pd.concat([data[~high], data[high].head(20)]).to_csv(source / "cabbage_separated.csv", index=False)
    skipped = batch(source, tmp_path / "state", ["cabbage"], ["HIGH", "SPECIAL"])
    assert [line.split(":")[0] for line in skipped] == ["cabbage/HIGH"]
    with TestClient(create_app(tmp_path / "state" / "justick.db")) as client:
        assert client.get("/api/forecast/cabbage/SPECIAL").status_code == 200
        assert client.get("/api/forecast/cabbage/HIGH").status_code == 404

def test_daily_series_reports_usual_intake_from_earlier_days(tmp_path):
    path = tmp_path / "demo.db"
    series, meta, forecast, _ = bundle(date="2025-06-30")
    days = pd.date_range("2025-06-01", "2025-06-30")
    intakes = [100.0] * 29 + [10.0]
    series = pd.DataFrame({"date": days, "avg_price": [1200] * 30, "intake": intakes})
    publish(path, [(series, meta, forecast, NO_BACKTEST)])
    with TestClient(create_app(path)) as client:
        rows = client.get("/api/series/cabbage/HIGH?period=daily&limit=3").json()
        # The median of up to 20 earlier days; the day itself is excluded.
        assert [row["usual_intake"] for row in rows] == [100.0, 100.0, 100.0]
        assert rows[-1]["intake"] == 10.0
        first = client.get("/api/series/cabbage/HIGH?period=daily&limit=30").json()
        assert [row["usual_intake"] for row in first[:5]] == [None] * 5
        assert first[5]["usual_intake"] == 100.0
        assert "usual_intake" not in client.get("/api/series/cabbage/HIGH?period=weekly").json()[0]


def test_history_returns_every_day_in_columns(tmp_path):
    from app.backend.export_static import export, static_path
    path = tmp_path / "demo.db"
    series, meta, forecast, _ = bundle(date="2025-06-30")
    days = pd.date_range("2025-06-01", "2025-06-30")
    series = pd.DataFrame({"date": days, "avg_price": range(1000, 1030), "intake": [100.0] * 29 + [10.0]})
    publish(path, [(series, meta, forecast, NO_BACKTEST)])
    with TestClient(create_app(path)) as client:
        history = client.get("/api/history/cabbage/HIGH").json()
        assert history["date"][0] == "2025-06-01" and history["date"][-1] == "2025-06-30"
        assert len(history["price"]) == len(history["intake"]) == len(history["usual_intake"]) == 30
        assert history["price"][-1] == 1029 and history["intake"][-1] == 10.0
        # Same thin-day baseline as /api/series, for the same day.
        daily = client.get("/api/series/cabbage/HIGH?period=daily&limit=1").json()[0]
        assert history["usual_intake"][-1] == daily["usual_intake"] == 100.0
        assert client.get("/api/history/onion/SPECIAL").json() == {"date": [], "price": [], "intake": [], "usual_intake": []}
    out = tmp_path / "site"
    export(path, out)
    assert (out / static_path("/api/history/cabbage/HIGH")).exists()
