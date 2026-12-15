"""Data quality of one price series as trained on, for lineage and alerts.
Expected days follow the Garak market calendar (`market_calendar`)."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from app.backend.market_calendar import trading_days

WINDOW_DAYS = 30


def quality(series: pd.DataFrame, today: date) -> dict:
    """`stale_days`: trading days after the latest stored day up to yesterday.
    `missing_days_30` and `max_move_30` (largest day-to-day price change as a share) cover
    the 30 days up to the latest stored day, from the series' first day at the earliest."""
    days = pd.to_datetime(series["date"]).dt.date
    latest = days.max()
    since = max(latest - timedelta(days=WINDOW_DAYS - 1), days.min())
    recent = series[days >= since]
    moves = recent["avg_price"].pct_change().abs().dropna()
    return {
        "first_date": str(days.min()), "latest_date": str(latest), "rows": int(len(series)),
        "stale_days": len(trading_days(latest + timedelta(days=1), today - timedelta(days=1))),
        "missing_days_30": len(set(trading_days(since, latest)) - set(days)),
        "max_move_30": round(float(moves.max()), 4) if len(moves) else 0.0,
    }
