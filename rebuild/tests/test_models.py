import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rebuild.justick import (FEATURES, MODEL_KEYS, load_model, model_factory,
                             model_parameters, save_model)
from rebuild.compare import compare


@pytest.mark.parametrize("key", MODEL_KEYS)
def test_model_contract_and_serialization(key, tmp_path):
    if key == "xgboost":
        pytest.importorskip("xgboost")
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(120, len(FEATURES))), columns=FEATURES)
    y = pd.Series(1000 + X["price"] * 30)
    model = model_factory(key).fit(X, y)
    before = model.predict(X.iloc[-8:])
    assert np.isfinite(before).all()
    assert len(before) == 8
    path = tmp_path / "model.joblib"
    save_model(model, path)
    np.testing.assert_allclose(load_model(path).predict(X.iloc[-8:]), before)
    json.dumps(model_parameters(model), allow_nan=False)


def test_comparison_on_historical_data(tmp_path):
    pytest.importorskip("xgboost")
    root = Path(__file__).resolve().parents[2]
    path = compare("cabbage", "HIGH", root / "data/Data_250610/cabbage_separated.csv",
                   tmp_path / "comparison")
    results = pd.read_csv(path / "comparison.csv")
    assert len(results) == 6
    assert set(results.model_key) == set(MODEL_KEYS)
    for _, group in results.groupby("horizon_days"):
        assert group.test_samples.nunique() == 1
        assert group.baseline_mae.nunique() == 1
        assert group.baseline_rmse.nunique() == 1
    meta = json.loads((path / "comparison.json").read_text())
    for item in meta["runs"]:
        run_meta = json.loads((path / item["metadata"]).read_text())
        assert run_meta["model_key"] == item["model_key"]
        assert run_meta["dataset_sha256"] == meta["dataset_sha256"]
        assert all(e["train_last_target"] <= run_meta["cutoff"] < e["test_first_origin"]
                   for e in run_meta["evaluation"])


def test_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        model_factory("unknown")
