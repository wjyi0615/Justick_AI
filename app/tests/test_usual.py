from datetime import date

import pandas as pd
from fastapi.testclient import TestClient

from app.backend.api import create_app
from app.backend.store import publish
from app.backend.usual import usual_report
from app.ops.market_calendar import near_major_holiday
from app.tests.test_app import NO_BACKTEST, bundle


def steady(levels: dict[int, float], end: str) -> pd.Series:
    """One price per year on every day from the first year's start to `end`."""
    days = pd.date_range(f"{min(levels)}-01-01", end)
    return pd.Series([float(levels[day.year]) for day in days], index=days)


def test_usual_leaves_out_the_dearest_and_cheapest_of_the_last_five_years():
    levels = {2020: 9999, 2021: 100, 2022: 900, 2023: 200, 2024: 300, 2025: 400, 2026: 150}
    report = usual_report(steady(levels, "2026-06-30"))
    assert report["usual"] == 300                       # 200, 300, 400; 2020 is too old
    assert [row["price"] for row in report["season"]] == [9999, 100, 900, 200, 300, 400]   # but still drawn
    assert report["now"] == 150


def test_one_wild_day_does_not_move_todays_price():
    prices = steady(dict.fromkeys(range(2021, 2027), 100), "2026-06-30")
    prices.iloc[-1] = 900
    assert usual_report(prices)["now"] == 100


def test_no_usual_price_without_five_full_years_but_the_years_still_show():
    report = usual_report(steady({2023: 100, 2024: 200, 2025: 300, 2026: 400}, "2026-06-30"))
    assert report["usual"] is None
    assert report["season"] == [{"year": 2023, "price": 100}, {"year": 2024, "price": 200}, {"year": 2025, "price": 300}]


def test_a_year_that_hardly_traded_is_skipped_and_leaves_no_usual_price():
    prices = steady(dict.fromkeys(range(2021, 2027), 100), "2026-06-30")
    report = usual_report(prices.drop(prices["2023-06-20":"2023-07-10"].index))
    assert [row["year"] for row in report["season"]] == [2021, 2022, 2024, 2025]
    assert report["usual"] is None


def test_seollal_and_chuseok_are_flagged():
    assert near_major_holiday(date(2026, 2, 5)) and near_major_holiday(date(2026, 10, 5))
    assert not near_major_holiday(date(2026, 12, 25))


def test_api_leaves_near_closure_days_out(tmp_path):
    path = tmp_path / "demo.db"
    days = pd.date_range("2025-06-01", "2025-06-30")
    series = pd.DataFrame({"date": days, "avg_price": [1000] * 29 + [5000], "intake": [100.0] * 29 + [1.0]})
    _, meta, forecast, _ = bundle(date="2025-06-30")
    publish(path, [(series, meta, forecast, NO_BACKTEST)])
    with TestClient(create_app(path)) as client:
        report = client.get("/api/usual/cabbage/HIGH").json()
        assert report["as_of"] == "2025-06-29"
        assert report["now"] == 1000
        assert client.get("/api/usual/onion/SPECIAL").json()["as_of"] is None
