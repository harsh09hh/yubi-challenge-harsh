"""Build the QuantLib equivalent of a TermSheet (unadjusted, no calendar)."""

from datetime import date

import numpy as np
import QuantLib as ql

from bondengine.compile import compile_bond
from bondengine.conventions import daycount
from bondengine.pricing import next_payment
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


def _notionals(ts: TermSheet, sched: ql.Schedule) -> list[float]:
    """Notional outstanding in each coupon period, per 100 original face, read
    straight off the term sheet (independent of bondengine's compile step)."""
    repaid = {a.date: a.principal_pct for a in ts.amortization}
    outstanding, notionals = 100.0, []
    for d in list(sched.dates())[1:]:
        notionals.append(outstanding)
        outstanding -= repaid.get(date(d.year(), d.month(), d.dayOfMonth()), 0.0)
    return notionals


def _ex_coupon_period(ts: TermSheet) -> ql.Period:
    """QuantLib trades ex from its ex-coupon date (payment - period) inclusive; ours from the day
    after the record date (payment - record_date_days), so its period is one day shorter."""
    return ql.Period(ts.record_date_days - 1, ql.Days) if ts.record_date_days > 1 else ql.Period()


def ql_bond(ts: TermSheet) -> tuple[ql.Bond, ql.DayCounter]:
    dc = ql_day_counter(ts)
    sched = _schedule(ts, 12 // ts.frequency)
    ex, none = _ex_coupon_period(ts), ql.NullCalendar()
    if ts.amortization:
        # Redemptions are the notional steps, the last one paid at maturity.
        bond = ql.AmortizingFixedRateBond(
            0, _notionals(ts, sched), sched, [ts.coupon_rate], dc, ql.Unadjusted, _d(ts.issue_date),
            ex, none, ql.Unadjusted, False)
    else:
        bond = ql.FixedRateBond(0, 100.0, sched, [ts.coupon_rate], dc, ql.Unadjusted, 100.0, _d(ts.issue_date),
                                none, ex, none, ql.Unadjusted, False)
    return bond, dc


def ql_prices(ts: TermSheet, settle: date, y: float) -> tuple[float, float]:
    """Return (dirty price, accrued) per 100 of ORIGINAL face, from QuantLib.

    QuantLib quotes per 100 of the notional outstanding at settlement (after any
    repayment on that date); bondengine quotes per 100 of original face, so
    QuantLib's numbers are scaled by notional(settle) / 100. For a bullet bond
    the factor is exactly 1.
    """
    bond, dc = ql_bond(ts)
    s = _d(settle)
    freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[ts.frequency]
    clean = ql.BondFunctions.cleanPrice(bond, y, dc, ql.Compounded, freq, s)
    acc = ql.BondFunctions.accruedAmount(bond, s)
    scale = bond.notional(s) / 100.0
    return (clean + acc) * scale, acc * scale


def ql_zero_curve(settle: date, node_days: list[int], rates: list[float], until: date) -> ql.ZeroCurve:
    """bondengine curve with tenors_years = node_days / 365, rebuilt in QuantLib.

    Node dates are whole days after settlement, so QuantLib's Actual365Fixed
    node times are the same doubles as our tenors. QuantLib's ZeroCurve starts
    at its reference date and extrapolates flat forwards past its last node;
    bondengine's curve is flat in the zero rate outside its tenors. Pinning the
    first rate at settlement and the last rate one day past both the last node
    and `until` (the bond's last payment) makes the two curves the same function
    wherever the bond has a cash flow.
    """
    s = _d(settle)
    far = max(s + node_days[-1], _d(until)) + 1
    dates = [s] + [s + n for n in node_days] + [far]
    zeros = [rates[0]] + list(rates) + [rates[-1]]
    return ql.ZeroCurve(dates, zeros, ql.Actual365Fixed(), ql.NullCalendar(), ql.Linear(), ql.Continuous, ql.Annual)


def ql_curve_dirty_price(ts: TermSheet, settle: date, curve: ql.ZeroCurve) -> float:
    """Dirty price per 100 of ORIGINAL face from DiscountingBondEngine on the curve."""
    settings = ql.Settings.instance()
    saved = settings.evaluationDate
    settings.evaluationDate = _d(settle)  # the bond settles T+0 from it
    try:
        bond, _ = ql_bond(ts)
        bond.setPricingEngine(ql.DiscountingBondEngine(ql.YieldTermStructureHandle(curve)))
        return bond.dirtyPrice() * bond.notional(_d(settle)) / 100.0
    finally:
        settings.evaluationDate = saved


def ql_z_spread(ts: TermSheet, settle: date, curve: ql.ZeroCurve, dirty: float) -> float:
    """QuantLib's z-spread (continuous, added to the zero rate) for a dirty price per
    100 of ORIGINAL face."""
    bond, _ = ql_bond(ts)
    s = _d(settle)
    price = ql.BondPrice(dirty * 100.0 / bond.notional(s), ql.BondPrice.Dirty)
    return ql.BondFunctions.zSpread(bond, price, curve, ql.Actual365Fixed(), ql.Continuous, ql.Annual, s, 1e-14, 200)


PRINCIPAL_EX = ("record date covers principal: SEBI's record date applies to repayments of principal, "
                "QuantLib's ex-coupon period only to coupons")


def known_difference(ts: TermSheet, settle: date | None = None) -> str | None:
    """Why QuantLib 1.44 legitimately prices this bond differently, or None.

    Reference-period day counts (ACT/ACT ICMA, ACT/ACT SEBI) with a front stub,
    in two cases; see the ActualActualICMA docstring. tests/test_icma.py pins
    both with hand-computed values. And, given a settlement date, an amortising
    bond settled after the record date of a payment that repays principal: we
    keep that principal from the buyer too (tests/test_record_date.py).
    """
    if settle is not None and ts.record_date_days and ts.amortization:
        b = compile_bond(ts)
        i, ex = next_payment(b, np.datetime64(settle, "D"))
        if ex and b.principal[b.acc_pay_index == i].sum() > 0:
            return PRINCIPAL_EX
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
