import math

import pandas as pd
import pytest

from app.backend.promotion import PERSISTENCE, choose, persistence_bundle, relative_mae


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


def test_relative_mae_averages_horizon_ratios():
    meta = {"evaluation": [{"model": {"mae": 90}, "baseline": {"mae": 100}},
                           {"model": {"mae": 120}, "baseline": {"mae": 100}},
                           {"model": {"mae": 5}, "baseline": {"mae": 0}}]}
    assert relative_mae({"evaluation": meta["evaluation"][:2]}) == pytest.approx(1.05)
    assert math.isinf(relative_mae(meta))


def test_persistence_bundle_repeats_the_last_price_at_calendar_horizons():
    series = pd.DataFrame({"date": pd.to_datetime(["2026-12-09", "2026-12-10"]), "avg_price": [100.0, 120.4]})
    meta = {"run_id": "r1", "grade": "HIGH", "horizons": [1, 7],
            "evaluation": [{"horizon_days": 1, "model": {"mae": 5}, "baseline": {"mae": 4}}]}
    published, forecast = persistence_bundle(series, meta)
    assert published["run_id"] == "r1-persistence" and published["model_key"] == PERSISTENCE
    assert published["evaluation"][0]["model"] == {"mae": 4}
    assert forecast[["month", "day", "avg_price", "horizon_days"]].values.tolist() == [[12, 11, 120, 1], [12, 17, 120, 7]]
