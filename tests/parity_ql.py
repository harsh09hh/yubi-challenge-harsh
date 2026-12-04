"""Build the QuantLib equivalent of a TermSheet (unadjusted, no calendar)."""

from datetime import date

import QuantLib as ql

from bondengine.compile import compile_bond
from bondengine.conventions import daycount
from bondengine.termsheet import TermSheet

DAY_COUNTS = ["ACT/365F", "ACT/360", "30/360", "30E/360", "ACT/ACT ICMA", "ACT/ACT SEBI"]


def _d(x: date) -> ql.Date:
    return ql.Date(x.day, x.month, x.year)


def _schedule(ts: TermSheet, months: int) -> ql.Schedule:
    return ql.Schedule(
        _d(ts.issue_date), _d(ts.maturity_date), ql.Period(months, ql.Months),
        ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, ts.end_of_month,
    )


def _reference_schedule(ts: TermSheet) -> ql.Schedule:
    """Coupon schedule (ICMA) or the schedule of coupon years (SEBI)."""
    return _schedule(ts, 12 // (daycount.get(ts.day_count).reference_frequency or ts.frequency))


def ql_day_counter(ts: TermSheet) -> ql.DayCounter:
    if daycount.get(ts.day_count).needs_reference_periods:
        # ISMA with a schedule: year fraction = days / (periods per year * days
        # in the reference period). With the coupon schedule that is ICMA; with
        # an annual schedule it is SEBI's "days / days in the coupon year".
        return ql.ActualActual(ql.ActualActual.ISMA, _reference_schedule(ts))
    return {
        "ACT/365F": ql.Actual365Fixed(),
        "ACT/360": ql.Actual360(),
        "30/360": ql.Thirty360(ql.Thirty360.BondBasis),
        "30E/360": ql.Thirty360(ql.Thirty360.European),
    }[ts.day_count]


def ql_bond(ts: TermSheet) -> tuple[ql.FixedRateBond, ql.DayCounter]:
    dc = ql_day_counter(ts)
    sched = _schedule(ts, 12 // ts.frequency)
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


def known_difference(ts: TermSheet) -> str | None:
    """Why QuantLib 1.44 legitimately prices this bond differently, or None.

    Only reference-period day counts (ACT/ACT ICMA, ACT/ACT SEBI) with a
    front stub are affected; see the ActualActualICMA docstring for the two
    cases. tests/test_icma.py pins both with hand-computed values.
    """
    if not daycount.get(ts.day_count).needs_reference_periods:
        return None
    b = compile_bond(ts)
    if b.ref_start[0] == b.accrual_start[0]:
        return None  # first reference period is regular: no notional date involved
    if len(b.ref_start) == 1:
        return "single-period stub: QuantLib's quasi-coupon grid spans more than one period"
    # QuantLib's notional date, as its ISMA implementation derives it
    rs = _reference_schedule(ts)
    n = ql.NullCalendar().advance(rs.dates()[1], -rs.tenor(), ql.Unadjusted, rs.endOfMonth())
    if date(n.year(), n.month(), n.dayOfMonth()) != b.ref_start[0].item():
        return "stub notional date: QuantLib steps one tenor back from the first coupon date, off the bond's coupon day"
    return None
