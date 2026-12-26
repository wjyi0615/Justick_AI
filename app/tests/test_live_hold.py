import pandas as pd
import pytest

from app.ops.live_hold import PROVISIONAL, compare, replay, scored_log, summary

DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-11-02", periods=12)]


def _rows(model, base, actual=100.0, published=1, key="hgb", days=DAYS):
    """One-day-ahead forecasts, each traded on the next listed day; the last one is still open."""
    targets = [*days[1:], "2026-12-31"]
    return pd.DataFrame({"as_of": days, "crop": "cabbage", "grade": "HIGH", "horizon": 1, "block": "1-7",
                         "target_date": targets, "model_key": key, "published": published, "price": model,
                         "base": base, "actual": [actual] * (len(days) - 1) + [None]}
                        ).assign(model_miss=lambda f: (f["price"] - f["actual"]).abs(),
                                 base_miss=lambda f: (f["base"] - f["actual"]).abs())


def test_a_block_is_held_once_enough_days_lost_to_the_last_price():
    table = replay(_rows(model=130.0, base=110.0)).set_index("as_of")
    assert table["live_days"].tolist() == list(range(12))
    assert table.loc[DAYS[5], "live_ratio"] == pytest.approx(3.0)
    assert table["would_hold"].tolist() == [0] * PROVISIONAL[0] + [1] * (12 - PROVISIONAL[0])


def test_a_model_closer_than_the_last_price_is_never_held():
    assert replay(_rows(model=105.0, base=110.0))["would_hold"].sum() == 0


def test_a_decision_uses_only_prices_known_on_that_day():
    rows = _rows(model=130.0, base=110.0)
    whole = replay(rows)
    known = ["as_of", "live_days", "live_ratio", "would_hold"]
    early = rows[rows["as_of"] <= DAYS[6]].copy()
    early.loc[early["target_date"] > DAYS[6], ["actual", "model_miss", "base_miss"]] = None
    pd.testing.assert_frame_equal(replay(early)[known], whole[known].head(7))


def test_an_unpublished_model_keeps_a_record_but_gets_no_line():
    held = pd.concat([_rows(130.0, 110.0, published=0), _rows(130.0, 110.0, published=1, days=DAYS[-1:])])
    held = held.drop_duplicates(["as_of", "model_key"], keep="last")
    table = replay(held)
    assert table["as_of"].tolist() == DAYS[-1:]
    assert table["live_days"].tolist() == [11]


def test_the_comparison_says_whether_holding_would_have_helped():
    worse = compare(replay(_rows(model=130.0, base=110.0))).set_index(["min_days", "max_ratio"]).loc[PROVISIONAL]
    assert worse["held"] == 7 and worse["scored"] == 6  # the last forecast is still open
    assert worse["model_error"] == pytest.approx(0.3) and worse["last_price_error"] == pytest.approx(0.1)
    assert "| 5 days | 110% | 7 | 6 | 30.0% | 10.0% | helps |" in summary(replay(_rows(130.0, 110.0)))


def test_near_closure_prices_are_not_results(tmp_path):
    days = pd.bdate_range("2026-01-05", periods=60)
    pd.DataFrame({"year": days.year, "month": days.month, "day": days.day, "rate": "HIGH", "avg_price": 100,
                  "intake": [50.0] * 59 + [0.01]}).to_csv(tmp_path / "cabbage_separated.csv", index=False)
    names = days.strftime("%Y-%m-%d")
    log = pd.DataFrame([{"as_of": names[57], "crop": "cabbage", "grade": "HIGH", "horizon": h, "target_date": target,
                         "model_key": key, "price": price, "published": int(key == "hgb")}
                        for h, target in ((1, names[58]), (2, names[59]))
                        for key, price in (("hgb", 110.0), ("persistence", 105.0))])
    rows = scored_log(log, tmp_path).set_index("horizon")
    assert rows.loc[1, "actual"] == 100 and rows.loc[1, "base_miss"] == 5
    assert pd.isna(rows.loc[2, "actual"])
