"""How today's price compares with the usual price for the season.

The usual price is what Korean price statistics call 평년: the same time of year in each of
the last five years, without the dearest and the cheapest year. No model is involved.
"""
from __future__ import annotations

from datetime import date
from statistics import mean

import pandas as pd

from app.ops.market_calendar import near_major_holiday

YEARS = 5
HALF_WINDOW = pd.Timedelta(days=7)
MIN_DAYS = 5        # trading days a year's window needs; a normal one has about 13
RECENT_DAYS = 5     # today's price is the median of this many: one day can swing by half


def same_season(prices: pd.Series, as_of: pd.Timestamp) -> list[dict]:
    """Median price around `as_of`'s date in each past year that traded enough, oldest first."""
    years = []
    for back in range(as_of.year - prices.index[0].year, 0, -1):
        day = as_of - pd.DateOffset(years=back)
        window = prices[day - HALF_WINDOW:day + HALF_WINDOW]
        if len(window) >= MIN_DAYS:
            years.append({"year": day.year, "price": float(window.median())})
    return years


def usual_price(season: list[dict], year: int) -> float | None:
    """None unless every one of the last YEARS years is there."""
    recent = sorted(row["price"] for row in season if row["year"] >= year - YEARS)
    return mean(recent[1:-1]) if len(recent) == YEARS else None


def usual_report(prices: pd.Series) -> dict:
    """`prices`: trading days' prices indexed by date, near closures left out."""
    if prices.empty:
        return {"as_of": None, "now": None, "usual": None, "season": [], "holiday": False}
    as_of = prices.index[-1]
    season = same_season(prices, as_of)
    return {"as_of": as_of.strftime("%Y-%m-%d"), "now": float(prices.iloc[-RECENT_DAYS:].median()),
            "usual": usual_price(season, as_of.year), "season": season,
            # Seollal and Chuseok move by weeks between years, so the same date is not the same market.
            "holiday": near_major_holiday(date(as_of.year, as_of.month, as_of.day))}
