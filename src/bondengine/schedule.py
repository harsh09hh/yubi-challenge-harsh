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

import numpy as np


def _end_of_month(y: int, m: int) -> int:
    return _cal.monthrange(y, m)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    idx = d.year * 12 + (d.month - 1) + months
    y, m = divmod(idx, 12)
    m += 1
    last = _end_of_month(y, m)
    day = last if eom else min(d.day, last)
    return date(y, m, day)


def regular_dates_array(issue: date, maturity: date, frequency: int, end_of_month: bool) -> np.ndarray:
    """Regular coupon dates [q0, q1, ..., maturity] with q0 <= issue < q1, as datetime64[D].

    q0 is the regular date the schedule would have had on or before issue. If
    q0 < issue the first coupon is a short stub, and [q0, q1] is its notional
    (quasi-coupon) period, which ACT/ACT ICMA needs. q0 is computed from
    maturity like every other date, so it follows the bond's own pattern
    (31-Aug/28-Feb coupons give a notional 31-Aug, never 28-Aug).

    Vectorised: date k is maturity minus k*step months, clipped to the month's
    length (or moved to its last day under the end-of-month rule), the same
    rule as add_months; tests/test_schedule.py checks it against a loop of
    add_months calls. Building the array directly also avoids converting a
    list of datetime.date objects, which dominated compile time.
    """
    step = 12 // frequency
    eom = end_of_month and maturity.day == _end_of_month(maturity.year, maturity.month)
    mat_month = (maturity.year - 1970) * 12 + maturity.month - 1  # months since 1970-01
    issue_month = (issue.year - 1970) * 12 + issue.month - 1
    # Date k = (mat_month - issue_month) // step + 1 lies in a month before issue's,
    # so q0 is among dates 0..k.
    n = (mat_month - issue_month) // step + 2
    months = mat_month - step * np.arange(n)
    first_day = months.astype("datetime64[M]").astype("datetime64[D]")
    month_len = ((months + 1).astype("datetime64[M]").astype("datetime64[D]") - first_day).astype(np.int64)
    day = month_len if eom else np.minimum(maturity.day, month_len)
    dates = first_day + (day - 1).astype("timedelta64[D]")  # descending
    q0 = int(np.argmax(dates <= np.datetime64(issue, "D")))
    return dates[q0::-1].copy()


def regular_dates(issue: date, maturity: date, frequency: int, end_of_month: bool) -> list[date]:
    """regular_dates_array() as a list of datetime.date."""
    return regular_dates_array(issue, maturity, frequency, end_of_month).tolist()


def unadjusted_schedule(issue: date, maturity: date, frequency: int, end_of_month: bool) -> list[date]:
    """Return [issue, c1, c2, ..., maturity]; consecutive pairs are accrual periods."""
    return [issue] + regular_dates(issue, maturity, frequency, end_of_month)[1:]
