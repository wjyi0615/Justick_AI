"""Garak wholesale market trading days.

The market does not follow the public-holiday calendar: it trades on most public holidays
and on Seollal and Chuseok eve, but closes on Sundays, 1 and 2 January, Seollal and Chuseok
(with the day after and substitute holidays) and the first Saturday of August.

Measured against stored katSale days (2018-01-03 to 2026-12-14, a day closed when no crop
traded): these rules mark 61 of 71 closures and never mark a trading day as closed. The
misses are mostly extra days next to the Seollal and Chuseok breaks, which the market
announces each year; one missed day counts as one overdue day.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import holidays

CLOSED_HOLIDAYS = {"설날", "설날 다음날", "설날 대체 휴일", "추석", "추석 다음날", "추석 대체 휴일"}


@lru_cache(maxsize=None)
def _public_holidays(year: int) -> dict:
    return holidays.KR(years=year, language="ko")


def is_trading_day(day: date) -> bool:
    if day.weekday() == 6 or (day.month, day.day) in ((1, 1), (1, 2)):
        return False
    if day.month == 8 and day.weekday() == 5 and day.day <= 7:
        return False
    names = set((_public_holidays(day.year).get(day) or "").split("; "))
    return not names & CLOSED_HOLIDAYS


def near_major_holiday(day: date, within: int = 14) -> bool:
    """Whether Seollal or Chuseok falls within `within` days of `day`, before or after."""
    around = (day + timedelta(days=i) for i in range(-within, within + 1))
    return any({"설날", "추석"} & set((_public_holidays(d.year).get(d) or "").split("; ")) for d in around)


def trading_days(start: date, end: date) -> list[date]:
    """Trading days in [start, end]."""
    return [d for d in (start + timedelta(days=i) for i in range((end - start).days + 1)) if is_trading_day(d)]
