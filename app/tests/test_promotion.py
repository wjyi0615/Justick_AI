import math

import pandas as pd
import pytest

from app.backend.promotion import PERSISTENCE, choose, combine, horizon_ratio, persistence_bundle, registered_name


def test_no_candidate_beating_persistence_publishes_persistence():
    assert choose({"hgb": 1.04, "xgb": 1.2}, champion="hgb") == (PERSISTENCE, "no candidate beat persistence")


def test_first_selection_takes_the_best_eligible_candidate():
    assert choose({"hgb": 0.95, "xgb": 0.9}, champion=None) == ("xgb", "first selection")


def test_champion_is_kept_unless_beaten_by_more_than_the_margin():
    assert choose({"hgb": 0.95, "xgb": 0.935}, champion="hgb") == ("hgb", "champion kept")
    assert choose({"hgb": 0.95, "xgb": 0.92}, champion="hgb") == ("xgb", "promoted")
    assert choose({"hgb": 0.95, "xgb": 0.92}, champion=PERSISTENCE) == ("xgb", "promoted")


def test_a_champion_that_stops_beating_persistence_is_replaced():
    assert choose({"hgb": 1.01, "xgb": 0.99}, champion="hgb") == ("xgb", "promoted")


def test_persistence_bundle_repeats_the_last_price_at_calendar_horizons():
    series = pd.DataFrame({"date": pd.to_datetime(["2026-12-09", "2026-12-10"]), "avg_price": [100.0, 120.4]})
    meta = {"run_id": "r1", "grade": "HIGH", "horizons": [1, 7],
            "evaluation": [{"horizon_days": 1, "model": {"mae": 5}, "baseline": {"mae": 4}}]}
    published, forecast = persistence_bundle(series, meta)
    assert published["run_id"] == "r1-persistence" and published["model_key"] == PERSISTENCE
    assert published["evaluation"][0]["model"] == {"mae": 4}
    assert forecast[["month", "day", "avg_price", "horizon_days"]].values.tolist() == [[12, 11, 120, 1], [12, 17, 120, 7]]


def _meta(run_id, maes, base=100):
    return {"run_id": run_id, "grade": "HIGH", "horizons": [1, 7], "model": run_id.upper(), "model_key": run_id,
            "model_params": {"depth": 3}, "mlflow_run_id": f"ml-{run_id}",
            "evaluation": [{"horizon_days": h, "model": {"mae": m}, "baseline": {"mae": base}} for h, m in zip((1, 7), maes)]}


def test_horizon_ratio_is_model_mae_over_persistence_for_that_horizon():
    assert horizon_ratio(_meta("hgb", [90, 120]), 7) == pytest.approx(1.2)
    assert math.isinf(horizon_ratio(_meta("hgb", [90, 120], base=0), 1))


def test_combine_publishes_each_horizon_from_its_own_choice():
    series = pd.DataFrame({"date": pd.to_datetime(["2026-12-10"]), "avg_price": [150.0]})
    metas = {"hgb": _meta("hgb", [90, 120]), "xgb": _meta("xgb", [95, 80])}
    forecasts = {"hgb": pd.DataFrame({"year": [2026, 2026], "month": [12, 12], "day": [11, 17], "avg_price": [151, 160], "horizon_days": [1, 7]}),
                 "xgb": pd.DataFrame({"year": [2026, 2026], "month": [12, 12], "day": [11, 17], "avg_price": [152, 170], "horizon_days": [1, 7]})}
    decisions = {1: ("hgb", "first selection", None), 7: (PERSISTENCE, "no candidate beat persistence", None)}
    meta, forecast = combine(series, metas, forecasts, decisions)
    assert forecast.set_index("horizon_days")["avg_price"].to_dict() == {1: 151, 7: 150}
    assert meta["horizon_models"] == {"1": "hgb", "7": PERSISTENCE}
    by_h = {e["horizon_days"]: e for e in meta["evaluation"]}
    assert by_h[1]["model"] == {"mae": 90} and by_h[7]["model"] == by_h[7]["baseline"]
    assert meta["selection"]["horizons"]["7"]["candidates"] == {"hgb": 1.2, "xgb": 0.8}
    assert meta["selection"]["horizons"]["1"]["mlflow_run_id"] == "ml-hgb"
    assert meta["run_id"] != metas["hgb"]["run_id"]


def test_registry_names_are_per_horizon():
    assert registered_name("cabbage", "SPECIAL", 7) == "justick-cabbage-special-h7"
