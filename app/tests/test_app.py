import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.backend.api import create_app
from app.backend.store import publish
from app.backend.batch import batch

ROOT = Path(__file__).resolve().parents[2]

def bundle(rid="run1", date="2025-06-10"):
    series = pd.DataFrame({"date":pd.to_datetime([date]),"avg_price":[1200],"intake":[30]})
    meta = {"run_id":rid,"crop":"cabbage","grade":"HIGH","as_of":date,"model":"test",
            "dataset_sha256":"test-hash","evaluation":[]}
    forecast = pd.DataFrame({"year":[2025],"month":[6],"day":[11],"avg_price":[1300],"horizon_days":[1]})
    return series, meta, forecast

def test_publication_and_api(tmp_path):
    path = tmp_path / "demo.db"
    publish(path,[bundle()])
    with TestClient(create_app(path)) as client:
        assert client.get("/api/health").json()["published_series"] == 1
        assert client.get("/api/catalog").json()[0]["run_id"] == "run1"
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
    batch(ROOT/"data/Data_250610",tmp_path,["cabbage"],["HIGH"])
    with TestClient(create_app(tmp_path/"justick.db")) as client:
        r=client.get("/api/forecast/cabbage/HIGH")
        assert r.status_code == 200
        assert [f["horizon"] for f in r.json()["forecasts"]] == [1,7,28]
        assert r.json()["as_of"] == "2025-06-10"
        assert len(r.json()["evaluation"]) == 3
        assert len(r.json()["training_code_sha256"]) == 64
        assert r.json()["versions"]["python"]
        assert r.json()["model_params"]["random_state"] == 42
        assert len(client.get("/api/series/cabbage/HIGH").json()) == 90
