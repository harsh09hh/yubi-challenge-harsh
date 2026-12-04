"""Build the QuantLib equivalent of a TermSheet (unadjusted, no calendar)."""

from datetime import date

import QuantLib as ql

from bondengine.termsheet import TermSheet

DC = {
    "ACT/365F": ql.Actual365Fixed(),
    "ACT/360": ql.Actual360(),
    "30/360": ql.Thirty360(ql.Thirty360.BondBasis),
    "30E/360": ql.Thirty360(ql.Thirty360.European),
}


def _d(x: date) -> ql.Date:
    return ql.Date(x.day, x.month, x.year)


def ql_prices(ts: TermSheet, settle: date, y: float) -> tuple[float, float]:
    """Return (dirty price, accrued) per 100 face, as QuantLib computes them."""
    dc = DC[ts.day_count]
    sched = ql.Schedule(
        _d(ts.issue_date), _d(ts.maturity_date), ql.Period(12 // ts.frequency, ql.Months),
        ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, ts.end_of_month,
    )
    bond = ql.FixedRateBond(0, 100.0, sched, [ts.coupon_rate], dc, ql.Unadjusted, 100.0, _d(ts.issue_date))
    s = _d(settle)
    freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[ts.frequency]
    clean = ql.BondFunctions.cleanPrice(bond, y, dc, ql.Compounded, freq, s)
    acc = ql.BondFunctions.accruedAmount(bond, s)
    return clean + acc, acc
