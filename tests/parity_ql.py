"""Build the QuantLib equivalent of a TermSheet (unadjusted, no calendar)."""

from datetime import date

import QuantLib as ql

from bondengine.compile import compile_bond
from bondengine.termsheet import TermSheet

DAY_COUNTS = ["ACT/365F", "ACT/360", "30/360", "30E/360", "ACT/ACT ICMA"]


def _d(x: date) -> ql.Date:
    return ql.Date(x.day, x.month, x.year)


def ql_day_counter(name: str, schedule: ql.Schedule) -> ql.DayCounter:
    if name == "ACT/ACT ICMA":
        # Passing the schedule lets QuantLib find the notional period of a stub.
        return ql.ActualActual(ql.ActualActual.ISMA, schedule)
    return {
        "ACT/365F": ql.Actual365Fixed(),
        "ACT/360": ql.Actual360(),
        "30/360": ql.Thirty360(ql.Thirty360.BondBasis),
        "30E/360": ql.Thirty360(ql.Thirty360.European),
    }[name]


def ql_bond(ts: TermSheet) -> tuple[ql.FixedRateBond, ql.DayCounter]:
    sched = ql.Schedule(
        _d(ts.issue_date), _d(ts.maturity_date), ql.Period(12 // ts.frequency, ql.Months),
        ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, ts.end_of_month,
    )
    dc = ql_day_counter(ts.day_count, sched)
    bond = ql.FixedRateBond(0, 100.0, sched, [ts.coupon_rate], dc, ql.Unadjusted, 100.0, _d(ts.issue_date))
    return bond, dc


def ql_prices(ts: TermSheet, settle: date, y: float) -> tuple[float, float]:
    """Return (dirty price, accrued) per 100 face, as QuantLib computes them."""
    bond, dc = ql_bond(ts)
    s = _d(settle)
    freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[ts.frequency]
    clean = ql.BondFunctions.cleanPrice(bond, y, dc, ql.Compounded, freq, s)
    acc = ql.BondFunctions.accruedAmount(bond, s)
    return clean + acc, acc


def icma_known_difference(ts: TermSheet) -> str | None:
    """Why QuantLib 1.44 legitimately prices this bond differently, or None.

    Only ACT/ACT ICMA front stubs are affected; see the ActualActualICMA
    docstring for the two cases. tests/test_icma.py pins both with
    hand-computed values.
    """
    if ts.day_count != "ACT/ACT ICMA":
        return None
    b = compile_bond(ts)
    if b.ref_start[0] == b.accrual_start[0]:
        return None  # first period is regular: no notional date involved
    if len(b.accrual_start) == 1:
        return "single-period stub: QuantLib's quasi-coupon grid spans more than one period"
    first = ql.as_coupon(ql_bond(ts)[0].cashflows()[0])
    ql_ref = first.referencePeriodStart()
    if date(ql_ref.year(), ql_ref.month(), ql_ref.dayOfMonth()) != b.ref_start[0].item():
        return "stub notional date: QuantLib steps one tenor back from the first coupon date, off the bond's coupon day"
    return None
