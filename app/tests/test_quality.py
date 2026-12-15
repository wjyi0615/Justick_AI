from datetime import date

import pandas as pd

from app.backend.quality import quality


def series(days, prices):
    return pd.DataFrame({"date": pd.to_datetime(days), "avg_price": prices, "intake": [10.0] * len(days)})


def test_stale_days_count_trading_days_after_the_latest_up_to_yesterday():
    # Latest Fri 12/11; run on Tue 12/15 -> Sat 12/12 and Mon 12/14 are due, Sunday is not.
    q = quality(series(["2026-12-10", "2026-12-11"], [100.0, 110.0]), date(2026, 12, 15))
    assert q["latest_date"] == "2026-12-11" and q["stale_days"] == 2
    assert quality(series(["2026-12-14"], [100.0]), date(2026, 12, 15))["stale_days"] == 0


def test_closures_are_not_overdue_or_missing():
    # Latest Wed 9/23; run Mon 9/28. Thu 9/24 (Chuseok eve) trades; 9/25-26 closed; 9/27 Sunday.
    q = quality(series(["2026-09-22", "2026-09-23"], [100.0, 100.0]), date(2026, 9, 28))
    assert q["stale_days"] == 1
    # Mon 7/28 to Sat 8/9 without the summer-closure Saturday 8/2: nothing missing,
    # and days before the series starts are not counted.
    days = [d for d in pd.date_range("2025-07-28", "2025-08-09") if d.weekday() != 6 and d != pd.Timestamp("2025-08-02")]
    assert quality(series(days, [1.0] * len(days)), date(2025, 8, 11))["missing_days_30"] == 0


def test_missing_days_and_largest_move_in_the_last_30_days():
    days = pd.bdate_range("2026-11-16", "2026-12-14", freq="C", weekmask="Mon Tue Wed Thu Fri Sat")
    kept = [d for d in days if d not in (pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02"))]
    prices = [100.0] * len(kept)
    prices[-1] = 130.0
    q = quality(series(kept, prices), date(2026, 12, 15))
    assert q["rows"] == len(kept) and q["missing_days_30"] == 2
    assert q["max_move_30"] == 0.3
