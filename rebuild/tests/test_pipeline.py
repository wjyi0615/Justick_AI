import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rebuild.justick import FEATURES, load_series, make_examples, make_features, run, sha256, split_examples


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
    cutoff = pd.Timestamp("2024-06-01")
    train, test = split_examples(e, cutoff)
    assert train.target_date.max() <= cutoff < test.origin_date.min()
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
    result = run("cabbage", "SPECIAL", path, tmp_path / "runs", 45)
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
