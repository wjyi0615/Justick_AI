import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rebuild.justick import (FEATURES, Windows, load_series, make_examples, make_features, near_closures, run, sha256,
                             split_examples)


def sample(n=240):
    date = pd.date_range("2024-01-01", periods=n)
    return pd.DataFrame({"date": date, "avg_price": 1000 + np.arange(n) + 30*np.sin(np.arange(n)/7),
                         "intake": 50 + np.arange(n)%10})


def csv_for(tmp_path, series):
    csv = tmp_path / "data.csv"
    s = series.copy()
    s["year"], s["month"], s["day"] = s.date.dt.year, s.date.dt.month, s.date.dt.day
    s["rate"] = "Special"
    s[["year", "month", "day", "avg_price", "intake", "rate"]].to_csv(csv, index=False)
    return csv


def test_features_do_not_use_future():
    s = sample()
    changed = s.copy()
    changed.loc[180:, "avg_price"] *= 100
    a, b = make_features(s), make_features(changed)
    cutoff = s.date.iloc[179]
    pd.testing.assert_frame_equal(a[a.date <= cutoff], b[b.date <= cutoff])


def test_calendar_horizon_and_purged_split():
    s = sample().drop(index=[100, 102]).reset_index(drop=True)
    e = make_examples(s, make_features(s), 7)
    assert ((e.target_date - e.origin_date).dt.days == 7).all()
    assert not e.target_date.isin(pd.to_datetime(["2024-04-10", "2024-04-12"])).any()
    cutoff, end = pd.Timestamp("2024-06-01"), pd.Timestamp("2024-07-01")
    train, test = split_examples(e, cutoff, end)
    assert train.target_date.max() <= cutoff < test.origin_date.min()
    assert test.origin_date.max() <= end
    assert set(FEATURES) <= set(e)


def test_normalize_grade_as_of_and_reject_duplicate(tmp_path):
    s = sample()
    path = csv_for(tmp_path, s)
    d = load_series(path, "SPECIAL", "2024-02-01")
    assert d.date.max() == pd.Timestamp("2024-02-01")
    path = csv_for(tmp_path, pd.concat([s, s.iloc[[0]]]))
    with pytest.raises(ValueError, match="unique dates"):
        load_series(path, "SPECIAL")


def test_end_to_end(tmp_path):
    path = csv_for(tmp_path, sample())
    result = run("cabbage", "SPECIAL", path, tmp_path / "runs", Windows(folds=2, fold_days=15, report_days=30))
    meta = json.loads((result / "metadata.json").read_text())
    assert meta["dataset_sha256"] == sha256(path)
    assert meta["training_code_sha256"] == sha256(Path(__file__).resolve().parents[1] / "justick.py")
    assert meta["versions"]["python"]
    assert [e["horizon_days"] for e in meta["evaluation"]] == [1, 2, 3, 4, 5, 6, 7, 14, 28]
    assert {e["block"] for e in meta["evaluation"]} == {"1-7", "14", "28"}
    for e in meta["evaluation"]:
        assert e["train_last_target"] <= meta["cutoff"] < e["test_first_origin"]
        assert e["model"]["mae"] >= 0
    forecast = pd.read_csv(result / "forecast.csv")
    # Sundays have no auction, so a horizon landing on one has no forecast.
    latest = pd.Timestamp(meta["as_of"])
    expected = [h for h in (1, 2, 3, 4, 5, 6, 7, 14, 28) if (latest + pd.Timedelta(days=h)).dayofweek != 6]
    assert forecast.horizon_days.tolist() == expected
    assert (forecast.rate == "SPECIAL").all()
    assert (forecast.avg_price >= 0).all()
    assert (result / "report.html").exists()
    for filename, digest in meta["artifacts_sha256"].items():
        assert sha256(result / filename) == digest


def test_blocks_parse_and_label():
    from rebuild.justick import block_label, parse_blocks
    assert parse_blocks("1-7,14,28") == ((1, 2, 3, 4, 5, 6, 7), (14,), (28,))
    assert [block_label(b) for b in parse_blocks("1-7,14,28")] == ["1-7", "14", "28"]


def test_windows_end_at_the_latest_day_and_do_not_overlap():
    folds = Windows(folds=3, fold_days=30, report_days=60).cutoffs(pd.Timestamp("2026-12-14"))
    assert [f[0] for f in folds] == ["select-1", "select-2", "select-3", "report"]
    assert folds[-1][1:] == (pd.Timestamp("2026-10-15"), pd.Timestamp("2026-12-14"))
    assert all(a[2] == b[1] for a, b in zip(folds, folds[1:]))  # each window starts where the last ended
    assert folds[0][1] == pd.Timestamp("2026-07-17")


def test_walk_forward_selects_on_earlier_windows_and_reports_on_the_last(tmp_path):
    path = csv_for(tmp_path, sample(400))
    windows = Windows(folds=3, fold_days=30, report_days=60)
    meta = json.loads((run("cabbage", "SPECIAL", path, tmp_path / "runs", windows) / "metadata.json").read_text())
    report_cutoff = pd.Timestamp(meta["report_cutoff"])
    holdout = pd.read_csv(tmp_path / "runs" / meta["run_id"] / "holdout_predictions.csv",
                          parse_dates=["origin_date", "target_date"])
    assert set(holdout.fold) == {"select-1", "select-2", "select-3", "report"}
    assert (holdout[holdout.fold != "report"].origin_date <= report_cutoff).all()
    assert (holdout[holdout.fold == "report"].origin_date > report_cutoff).all()
    for e in meta["evaluation"]:
        # Each window's model only saw targets known at that window's start.
        assert [f["fold"] for f in e["folds"]] == ["select-1", "select-2", "select-3"]
        assert all(f["train_last_target"] <= f["cutoff"] for f in e["folds"])
        assert e["test_samples"] == sum(f["test_samples"] for f in e["folds"])
        rows = holdout[(holdout.fold != "report") & (holdout.horizon_days == e["horizon_days"])]
        assert e["model"]["mae"] == pytest.approx((rows.prediction - rows.actual).abs().mean())
    for r in meta["report"]:
        rows = holdout[(holdout.fold == "report") & (holdout.horizon_days == r["horizon_days"])]
        assert r["test_samples"] == len(rows) >= 2 and r["train_last_target"] <= meta["report_cutoff"]
    # Trend baseline: the last seven observations' change, known at the origin.
    assert holdout.trend.notna().all()


def market_dir(tmp_path, totals):
    """Two crops whose intake adds up to `totals` per day."""
    days = pd.date_range("2026-01-01", periods=len(totals))
    for crop in ("cabbage", "radish"):
        pd.DataFrame({"year": days.year, "month": days.month, "day": days.day, "intake": np.array(totals) / 2,
                      "avg_price": 1000, "rate": "SPECIAL"}).to_csv(tmp_path / f"{crop}_separated.csv", index=False)
    return days


def test_near_closures_are_market_wide_and_judged_on_earlier_days_only(tmp_path):
    totals = [100.0] * 30
    totals[2] = 1.0     # too little history to judge
    totals[25] = 5.0    # under 10% of the usual: near closure
    totals[27] = 20.0   # thin, not a closure
    days = market_dir(tmp_path, totals)
    assert near_closures(tmp_path, ("cabbage", "radish")) == {days[25]}
    # A huge later day does not change the verdict on earlier ones.
    market_dir(tmp_path, totals + [10_000.0])
    assert days[25] in near_closures(tmp_path, ("cabbage", "radish"))


def test_run_leaves_out_excluded_days_as_origins_and_targets(tmp_path):
    s = sample(400)
    excluded = frozenset([s.date.iloc[300], s.date.iloc[370]])
    meta = json.loads((run("cabbage", "SPECIAL", csv_for(tmp_path, s), tmp_path / "runs",
                           Windows(folds=3, fold_days=30, report_days=60), excluded_days=excluded)
                       / "metadata.json").read_text())
    holdout = pd.read_csv(tmp_path / "runs" / meta["run_id"] / "holdout_predictions.csv",
                          parse_dates=["origin_date", "target_date"])
    assert not holdout.origin_date.isin(excluded).any() and not holdout.target_date.isin(excluded).any()
    assert meta["excluded_days"] == sorted(str(d.date()) for d in excluded)
