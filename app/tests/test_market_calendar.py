from datetime import date

import pytest

from app.backend.market_calendar import is_trading_day


@pytest.mark.parametrize("day, open_", [
    (date(2026, 12, 13), False),  # Sunday
    (date(2024, 1, 2), False),    # the day after New Year's Day
    (date(2024, 2, 9), True),     # Seollal eve: the market trades
    (date(2024, 2, 10), False),   # Seollal
    (date(2024, 2, 12), False),   # Seollal substitute holiday
    (date(2026, 9, 24), True),    # Chuseok eve
    (date(2026, 9, 25), False),   # Chuseok
    (date(2025, 8, 2), False),    # first Saturday of August: summer closure
    (date(2025, 8, 9), True),
    (date(2025, 10, 9), True),    # Hangul Day: an ordinary public holiday, the market trades
    (date(2026, 12, 25), True),   # Christmas: likewise
])
def test_garak_closures_differ_from_public_holidays(day, open_):
    assert is_trading_day(day) is open_
