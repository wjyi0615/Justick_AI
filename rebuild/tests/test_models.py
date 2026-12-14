import json

import numpy as np
import pandas as pd
import pytest

from rebuild.justick import (FEATURES, MODEL_KEYS, WINDOW_COLUMNS, load_model, model_columns, model_factory,
                             source_csv, model_parameters, save_model)
from rebuild.compare import compare


@pytest.mark.parametrize("key", MODEL_KEYS)
def test_model_contract_and_serialization(key, tmp_path):
    if key in ("xgboost", "lstm"):
        pytest.importorskip({"xgboost": "xgboost", "lstm": "torch"}[key])
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(120, len(FEATURES))), columns=FEATURES)
    # Positive price windows: sequence models scale by the origin price.
    walk = 1000 + np.cumsum(rng.normal(size=(120, len(WINDOW_COLUMNS))), axis=1)
    X = X.join(pd.DataFrame(walk, columns=WINDOW_COLUMNS))
    X["horizon"] = rng.integers(1, 8, size=len(X))
    y = pd.Series(1000 + X["price"] * 30 + (X["w0"] - 1000))
    X = X[model_columns(key)]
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
    keys = tuple(k for k in MODEL_KEYS if k != "lstm")  # LSTM training is covered by its own test
    path = compare("cabbage", "HIGH", source_csv("cabbage"), tmp_path / "comparison", model_keys=keys)
    results = pd.read_csv(path / "comparison.csv")
    assert len(results) == 9 * len(keys)
    assert set(results.model_key) == set(keys)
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


def test_dlinear_learns_a_linear_trend():
    from rebuild.justick import DLinear
    rng = np.random.default_rng(0)
    start = rng.uniform(900, 1100, size=300)
    slope = rng.uniform(-5, 5, size=300)
    steps = np.arange(len(WINDOW_COLUMNS))  # w0 newest, w27 oldest
    X = pd.DataFrame(start[:, None] + slope[:, None] * (len(steps) - 1 - steps), columns=WINDOW_COLUMNS)
    y = X["w0"] + slope * 7  # continue the trend 7 steps
    model = DLinear(alpha=1e-3).fit(X.iloc[:250], y.iloc[:250])
    np.testing.assert_allclose(model.predict(X.iloc[250:]), y.iloc[250:], rtol=0.01)


def test_lstm_is_reproducible_with_the_fixed_seed():
    pytest.importorskip("torch")
    from rebuild.justick import LSTMForecaster
    rng = np.random.default_rng(1)
    X = pd.DataFrame(1000 + np.cumsum(rng.normal(size=(80, len(WINDOW_COLUMNS))), axis=1), columns=WINDOW_COLUMNS)
    y = X["w0"] * 1.01
    a = LSTMForecaster(epochs=3).fit(X, y).predict(X.iloc[:5])
    b = LSTMForecaster(epochs=3).fit(X, y).predict(X.iloc[:5])
    np.testing.assert_allclose(a, b)


def test_sequence_models_fit_one_head_per_horizon():
    from rebuild.justick import DLinear
    rng = np.random.default_rng(3)
    X = pd.DataFrame(1000 + np.cumsum(rng.normal(size=(200, len(WINDOW_COLUMNS))), axis=1), columns=WINDOW_COLUMNS)
    X["horizon"] = np.repeat([1, 7], 100)
    y = X["w0"] * np.where(X["horizon"] == 1, 1.0, 1.1)
    model = DLinear(alpha=1e-6).fit(X, y)
    assert set(model.heads_) == {1, 7}
    np.testing.assert_allclose(model.predict(X), y, rtol=1e-3)


@pytest.mark.parametrize("key", ["hist-gradient-boosting", "xgboost", "dlinear"])
def test_explanations_add_up_to_the_prediction(key):
    if key == "xgboost":
        pytest.importorskip("xgboost")
    from rebuild.justick import explain
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(150, len(FEATURES))), columns=FEATURES)
    walk = 1000 + np.cumsum(rng.normal(size=(150, len(WINDOW_COLUMNS))), axis=1)
    X = X.join(pd.DataFrame(walk, columns=WINDOW_COLUMNS))
    X["horizon"] = rng.integers(1, 8, size=len(X))
    y = pd.Series(1000 + X["price"] * 30 + (X["w0"] - 1000) + X["horizon"] * 5)
    X = X[model_columns(key)]
    model = model_factory(key).fit(X, y)
    rows = X.iloc[-3:]
    explained = explain(model, rows)
    assert len(explained) == 3
    for row, prediction in zip(explained, model.predict(rows)):
        assert row["base"] + sum(row["groups"].values()) == pytest.approx(prediction, rel=1e-4)
        assert set(row["groups"]) <= {"level", "volatility", "intake", "season", "weekday", "horizon", "trend", "seasonal"}


def test_lstm_has_no_explanation():
    from rebuild.justick import LSTMForecaster, explain
    assert explain(LSTMForecaster(), pd.DataFrame()) is None
