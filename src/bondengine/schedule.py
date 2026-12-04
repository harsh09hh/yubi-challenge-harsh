"""Coupon schedule generation.

Dates are generated backward from maturity, each one computed from the
maturity date itself (not by stepping from the previous date), so month-end
clipping never drifts: 31-Aug minus 6M is 28-Feb, minus 12M is 31-Aug again.
Any leftover at the front becomes a short first coupon (front stub).
This matches QuantLib's DateGeneration.Backward.
"""

from __future__ import annotations

import calendar as _cal
from datetime import date


def _end_of_month(y: int, m: int) -> int:
    return _cal.monthrange(y, m)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    idx = d.year * 12 + (d.month - 1) + months
    y, m = divmod(idx, 12)
    m += 1
    last = _end_of_month(y, m)
    day = last if eom else min(d.day, last)
    return date(y, m, day)


def unadjusted_schedule(issue: date, maturity: date, frequency: int, end_of_month: bool) -> list[date]:
    """Return [issue, c1, c2, ..., maturity]; consecutive pairs are accrual periods."""
    step = 12 // frequency
    eom = end_of_month and maturity.day == _end_of_month(maturity.year, maturity.month)
    dates = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -k * step, eom)
        if d <= issue:
            break
        dates.append(d)
        k += 1
    dates.append(issue)
    dates.reverse()
    return dates
