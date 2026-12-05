"""Compile step: term sheet -> immutable numpy arrays.

The core design choice of the engine. A bond's cash-flow schedule depends only
on its term sheet, never on market data. So we build it ONCE (dates, amounts,
and the year fractions between consecutive payments) and cache it. Repricing on
every market tick is then pure array arithmetic with no date logic left except
one year fraction per bond (settlement -> next payment).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .conventions import calendar as cal
from .conventions import daycount
from .schedule import regular_dates_array
from .termsheet import TermSheet


@dataclass(frozen=True, eq=False)
class CompiledBond:
    id: str
    day_count: str
    frequency: int
    face: float  # ORIGINAL face value; prices are quoted per 100 of it
    coupon_rate: float
    # accrual periods (unadjusted), one entry per coupon
    accrual_start: np.ndarray  # datetime64[D]
    accrual_end: np.ndarray  # datetime64[D]
    # face outstanding during each accrual period (coupons and accrued interest
    # run on it) and the principal repaid at its end; principal.sum() == face
    notional: np.ndarray  # float64
    principal: np.ndarray  # float64
    # Reference periods, contiguous, dated back from maturity: the regular
    # coupon periods (ACT/ACT ICMA), or the coupon years (ACT/ACT SEBI,
    # ref_frequency = 1). The first one may start before issue (notional
    # period of a front stub). Other day counts ignore them.
    ref_frequency: int
    ref_start: np.ndarray  # datetime64[D]
    ref_end: np.ndarray  # datetime64[D]
    # index of the reference period containing each accrual period
    acc_ref_index: np.ndarray  # int64
    # cash flows, merged by payment date, strictly increasing dates
    pay_dates: np.ndarray  # datetime64[D]
    amounts: np.ndarray  # float64
    # index of the reference period containing each payment date (a rolled
    # payment can leave its own accrual period); lets the batch engine skip a
    # per-bond search
    pay_ref_index: np.ndarray  # int64
    # cum_yf[k] = sum of year fractions pay_dates[0]->...->pay_dates[k]; cum_yf[0] = 0
    cum_yf: np.ndarray  # float64
    # index into pay_dates of the payment carrying each accrual period's coupon
    acc_pay_index: np.ndarray  # int64
    # Record date of each payment: the last settlement date that still receives
    # it (scheduled date - record_date_days). Empty when the bond has none.
    pay_record: np.ndarray  # datetime64[D]

    @property
    def maturity(self) -> np.datetime64:
        return self.pay_dates[-1]

    def year_fraction(self, start, end) -> np.ndarray:
        """Year fraction in this bond's day count, with its reference periods."""
        dc = daycount.get(self.day_count)
        return dc.year_fraction(start, end, self.ref_start, self.ref_end, self.ref_frequency)


def _freeze(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@lru_cache(maxsize=100_000)
def compile_bond(ts: TermSheet) -> CompiledBond:
    dc = daycount.get(ts.day_count)
    calendar = cal.load(ts.calendar)
    # All dates stay datetime64[D] arrays from here on; no per-date Python work
    # except one entry per amortisation instalment.
    regular = regular_dates_array(ts.issue_date, ts.maturity_date, ts.frequency, ts.end_of_month)
    starts = regular[:-1].copy()
    starts[0] = np.datetime64(ts.issue_date, "D")  # first accrual starts at issue
    ends = regular[1:]
    # Coupon years are every f-th regular date back from maturity, so each
    # accrual period lies inside one reference period either way.
    ref_f = dc.reference_frequency or ts.frequency
    ref = regular if ref_f == ts.frequency else regular_dates_array(
        ts.issue_date, ts.maturity_date, ref_f, ts.end_of_month)
    ref_start, ref_end = ref[:-1], ref[1:]
    refs = (ref_start, ref_end, ref_f)

    # Principal repaid at the end of each accrual period. Interim repayments
    # come from the term sheet; maturity repays whatever is still outstanding,
    # so the total is the face value by construction.
    n = len(starts)
    principal = np.zeros(n)
    if ts.amortization:
        for a in ts.amortization:  # dates were validated to be coupon dates
            principal[int(np.searchsorted(ends, np.datetime64(a.date, "D")))] = ts.face_value * a.principal_pct / 100.0
        notional = ts.face_value - np.concatenate([[0.0], np.cumsum(principal[:-1])])
    else:
        notional = np.full(n, ts.face_value)
    principal[-1] = notional[-1]
    period_yf = dc.year_fraction(starts, ends, *refs)
    coupons = notional * ts.coupon_rate * period_yf

    # Interim repayments are paid with their coupon (coupon roll); only the
    # maturity date uses the redemption roll (SEBI's rule names the maturity date).
    pay_arr = np.empty(n, dtype="datetime64[D]")
    pay_arr[:-1] = cal.adjust_array(ends[:-1], ts.coupon_roll, calendar)
    pay_arr[-1:] = cal.adjust_array(ends[-1:], ts.redemption_roll, calendar)
    amt = coupons + principal

    # Two flows can land on the same date after rolling; merge them.
    if n == 1 or np.all(pay_arr[1:] > pay_arr[:-1]):
        uniq, merged, inv = pay_arr, amt, np.arange(n)
    else:
        uniq, inv = np.unique(pay_arr, return_inverse=True)
        merged = np.bincount(inv, weights=amt, minlength=len(uniq))

    # Record dates run from the scheduled (unadjusted) dates, SEBI's "due date";
    # a payment merging two periods takes the earlier record date.
    if ts.record_date_days:
        record = ends - np.timedelta64(ts.record_date_days, "D")
        pay_record = np.full(len(uniq), np.datetime64("9999-12-31", "D"))
        np.minimum.at(pay_record, inv, record)
    else:
        pay_record = np.empty(0, dtype="datetime64[D]")

    steps = np.zeros(len(uniq))
    if len(uniq) > 1:
        if np.array_equal(uniq, ends):
            # Nothing rolled: payments k-1 -> k are exactly accrual period k.
            steps[1:] = period_yf[1:]
        else:
            steps[1:] = dc.year_fraction(uniq[:-1], uniq[1:], *refs)

    return CompiledBond(
        id=ts.id,
        day_count=ts.day_count,
        frequency=ts.frequency,
        face=ts.face_value,
        coupon_rate=ts.coupon_rate,
        accrual_start=_freeze(starts),
        accrual_end=_freeze(ends),
        notional=_freeze(notional),
        principal=_freeze(principal),
        ref_frequency=ref_f,
        ref_start=_freeze(ref_start),
        ref_end=_freeze(ref_end),
        acc_ref_index=_freeze(daycount.reference_period_index(starts, ref_start).astype(np.int64)),
        pay_dates=_freeze(uniq),
        amounts=_freeze(merged),
        pay_ref_index=_freeze(daycount.reference_period_index(uniq, ref_start).astype(np.int64)),
        cum_yf=_freeze(np.cumsum(steps)),
        acc_pay_index=_freeze(np.asarray(inv, dtype=np.int64)),
        pay_record=_freeze(pay_record),
    )
