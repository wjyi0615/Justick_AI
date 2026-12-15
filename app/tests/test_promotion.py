import math

import pandas as pd
import pytest

from app.backend.promotion import PERSISTENCE, block_ratio, choose, combine, horizon_ratio, persistence_bundle, registered_name


OK = {"hgb": 0.9, "xgb": 0.9}


def test_no_candidate_beating_persistence_publishes_persistence():
    assert choose({"hgb": 1.04, "xgb": 1.2}, OK, champion="hgb") == (PERSISTENCE, "no candidate beat persistence")


def test_a_candidate_losing_to_persistence_in_the_recent_window_is_not_published():
    assert choose({"hgb": 0.9, "xgb": 0.95}, {"hgb": 1.1, "xgb": 0.98}, champion=None) == ("xgb", "first selection")
    assert choose({"hgb": 0.9, "xgb": 0.95}, {"hgb": 1.1, "xgb": 1.02}, champion="hgb") == (
        PERSISTENCE, "lost to persistence in the recent window")


def test_first_selection_takes_the_best_eligible_candidate():
    assert choose({"hgb": 0.95, "xgb": 0.9}, OK, champion=None) == ("xgb", "first selection")


def test_champion_is_kept_unless_beaten_by_more_than_the_margin():
    assert choose({"hgb": 0.95, "xgb": 0.935}, OK, champion="hgb") == ("hgb", "champion kept")
    assert choose({"hgb": 0.95, "xgb": 0.92}, OK, champion="hgb") == ("xgb", "promoted")
    assert choose({"hgb": 0.95, "xgb": 0.92}, OK, champion=PERSISTENCE) == ("xgb", "promoted")


def test_a_champion_that_stops_beating_persistence_is_replaced():
    assert choose({"hgb": 1.01, "xgb": 0.99}, OK, champion="hgb") == ("xgb", "promoted")


def test_persistence_bundle_repeats_the_last_price_at_calendar_horizons():
    series = pd.DataFrame({"date": pd.to_datetime(["2026-12-09", "2026-12-10"]), "avg_price": [100.0, 120.4]})
    meta = {"run_id": "r1", "grade": "HIGH", "horizons": [1, 7],
            "evaluation": [{"horizon_days": 1, "model": {"mae": 5}, "baseline": {"mae": 4}}], "report": []}
    published, forecast = persistence_bundle(series, meta)
    assert published["run_id"] == "r1-persistence" and published["model_key"] == PERSISTENCE
    assert published["evaluation"][0]["model"] == {"mae": 4}
    assert forecast[["month", "day", "avg_price", "horizon_days"]].values.tolist() == [[12, 11, 120, 1], [12, 17, 120, 7]]


def _meta(run_id, maes, base=100):
    horizons = [1, 2, 14]
    return {"run_id": run_id, "grade": "HIGH", "horizons": horizons, "blocks": [[1, 2], [14]],
            "model": run_id.upper(), "model_key": run_id, "model_params": {"depth": 3}, "mlflow_run_id": f"ml-{run_id}",
            "evaluation": [{"horizon_days": h, "model": {"mae": m}, "baseline": {"mae": base}} for h, m in zip(horizons, maes)],
            "report": [{"horizon_days": h, "model": {"mae": m}, "baseline": {"mae": base}} for h, m in zip(horizons, maes)]}


def test_horizon_and_block_ratios():
    meta = _meta("hgb", [90, 110, 120])
    meta["report"] = [{"horizon_days": h, "model": {"mae": m}, "baseline": {"mae": 100}} for h, m in [(1, 120), (2, 100), (14, 50)]]
    assert block_ratio(meta, [1, 2], "report") == pytest.approx(1.1)
    assert horizon_ratio(meta, 14) == pytest.approx(1.2)
    assert block_ratio(meta, [1, 2]) == pytest.approx(1.0)
    assert math.isinf(horizon_ratio(_meta("hgb", [90, 120, 1], base=0), 1))


def test_combine_publishes_each_block_from_its_own_choice():
    # 2026-12-10 is a Thursday; +1, +2 and +14 days are Fri, Sat and Thu.
    series = pd.DataFrame({"date": pd.to_datetime(["2026-12-10"]), "avg_price": [150.0]})
    metas = {"hgb": _meta("hgb", [90, 95, 120]), "xgb": _meta("xgb", [95, 99, 80])}
    metas["hgb"]["explanations"] = {"1": {"base": 140}, "2": {"base": 141}, "14": {"base": 142}}
    def rows(prices):
        return pd.DataFrame({"year": 2026, "month": 12, "day": [11, 12, 24], "avg_price": prices, "horizon_days": [1, 2, 14]})
    forecasts = {"hgb": rows([151, 152, 160]), "xgb": rows([153, 154, 170])}
    decisions = {"1-2": ("hgb", "first selection", None), "14": (PERSISTENCE, "no candidate beat persistence", None)}
    meta, forecast = combine(series, metas, forecasts, decisions)
    assert forecast.set_index("horizon_days")["avg_price"].to_dict() == {1: 151, 2: 152, 14: 150}
    assert meta["horizon_models"] == {"1": "hgb", "2": "hgb", "14": PERSISTENCE}
    by_h = {e["horizon_days"]: e for e in meta["evaluation"]}
    assert by_h[2]["model"] == {"mae": 95} and by_h[14]["model"] == by_h[14]["baseline"]
    blocks = meta["selection"]["blocks"]
    assert blocks["1-2"]["horizons"] == [1, 2] and blocks["1-2"]["mlflow_run_id"] == "ml-hgb"
    assert blocks["14"]["candidates"] == {"hgb": 1.2, "xgb": 0.8}
    assert meta["run_id"] != metas["hgb"]["run_id"]
    # Explanations follow the published model; a persistence block has none.
    assert meta["explanations"] == {"1": {"base": 140}, "2": {"base": 141}}


def test_persistence_skips_sunday_targets():
    series = pd.DataFrame({"date": pd.to_datetime(["2026-12-12"]), "avg_price": [100.0]})  # Saturday
    _, forecast = persistence_bundle(series, {**_meta("hgb", [1, 1, 1]), "horizons": [1, 2]})
    assert forecast["horizon_days"].tolist() == [2]


def test_registry_names_are_per_block():
    assert registered_name("cabbage", "SPECIAL", "1-7") == "justick-cabbage-special-h1-7"
