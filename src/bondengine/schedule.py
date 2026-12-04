"""Coupon schedule generation.

Dates are generated backward from maturity, each one computed from the
maturity date itself (not by stepping from the previous date), so month-end
clipping never drifts: 31-Aug minus 6M is 28-Feb, minus 12M is 31-Aug again.
Any leftover at the front becomes a short first coupon (front stub).
This matches QuantLib's DateGeneration.Backward. Backward generation never
produces a back stub: only the first period can be irregular, and it is
always short (at most one full period).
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


def regular_dates(issue: date, maturity: date, frequency: int, end_of_month: bool) -> list[date]:
    """Regular coupon dates [q0, q1, ..., maturity] with q0 <= issue < q1.

    q0 is the regular date the schedule would have had on or before issue. If
    q0 < issue the first coupon is a short stub, and [q0, q1] is its notional
    (quasi-coupon) period, which ACT/ACT ICMA needs. q0 is computed from
    maturity like every other date, so it follows the bond's own pattern
    (31-Aug/28-Feb coupons give a notional 31-Aug, never 28-Aug).
    """
    step = 12 // frequency
    eom = end_of_month and maturity.day == _end_of_month(maturity.year, maturity.month)
    dates = [maturity]
    k = 1
    while dates[-1] > issue:
        dates.append(add_months(maturity, -k * step, eom))
        k += 1
    dates.reverse()
    return dates


def unadjusted_schedule(issue: date, maturity: date, frequency: int, end_of_month: bool) -> list[date]:
    """Return [issue, c1, c2, ..., maturity]; consecutive pairs are accrual periods."""
    return [issue] + regular_dates(issue, maturity, frequency, end_of_month)[1:]
