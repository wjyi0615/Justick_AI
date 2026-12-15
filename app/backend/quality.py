"""Data quality of one price series as trained on, for lineage and alerts.

Garak trades Monday to Saturday. Public holidays are not known here, so a holiday counts as
a missing or overdue day; alerts should allow for that.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

WINDOW_DAYS = 30


def _trading_days(start: date, end: date) -> list[date]:
    """Monday-to-Saturday days in [start, end]."""
    return [start + timedelta(days=i) for i in range((end - start).days + 1)
            if (start + timedelta(days=i)).weekday() != 6]


def quality(series: pd.DataFrame, today: date) -> dict:
    """`stale_days`: trading days after the latest stored day up to yesterday.
    `missing_days_30` and `max_move_30` (largest day-to-day price change as a share) cover
    the 30 days up to the latest stored day."""
    days = pd.to_datetime(series["date"]).dt.date
    latest = days.max()
    since = latest - timedelta(days=WINDOW_DAYS - 1)
    recent = series[days >= since]
    moves = recent["avg_price"].pct_change().abs().dropna()
    return {
        "first_date": str(days.min()), "latest_date": str(latest), "rows": int(len(series)),
        "stale_days": len(_trading_days(latest + timedelta(days=1), today - timedelta(days=1))),
        "missing_days_30": len(set(_trading_days(since, latest)) - set(days)),
        "max_move_30": round(float(moves.max()), 4) if len(moves) else 0.0,
    }
