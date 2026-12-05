"""Scalar reference pricer: one bond at a time, written for clarity.

This is the oracle the vectorised batch engine (book.py) is tested against.
All prices are quoted as a percentage of the ORIGINAL face value. For an
amortising bond that is the outstanding fraction times the price per 100
outstanding (QuantLib's basis): at yield = coupon on a coupon date with half the
principal repaid, the dirty price is 50, not 100.

Yield convention: compounded at the coupon frequency, discounting each cash
flow period by period from settlement, with year fractions in the bond's own
day count (same as QuantLib's BondFunctions with Compounded):

    DF_k = (1 + y/f) ** (-f * t_k),   t_k = t_1 + yf(p_1, p_2) + ... + yf(p_{k-1}, p_k)

where t_1 (settlement -> first payment) is defined in first_period_time().
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .compile import CompiledBond


def _day(d) -> np.datetime64:
    return np.datetime64(d, "D")


def check_settlement(bond: CompiledBond, settle) -> np.datetime64:
    s = _day(settle)
    if s < bond.accrual_start[0]:
        raise ValueError(f"{bond.id}: settlement {s} before issue {bond.accrual_start[0]}")
    if s >= bond.maturity:
        raise ValueError(f"{bond.id}: settlement {s} on/after final payment {bond.maturity}")
    # A Following roll can pay redemption after the scheduled maturity date.
    # Accrual has ended there and no coupon period is left, so the bond's life
    # ends at the earlier of the two dates.
    if s >= bond.accrual_end[-1]:
        raise ValueError(f"{bond.id}: settlement {s} on/after maturity date {bond.accrual_end[-1]}")
    if bond.pay_record.size and s > bond.pay_record[-1]:
        raise ValueError(f"{bond.id}: settlement {s} after the final record date {bond.pay_record[-1]}; "
                         "the last payment goes to the holder of record")
    return s


def next_payment(bond: CompiledBond, s: np.datetime64) -> tuple[int, bool]:
    """Index of the first payment after settlement, and whether it is ex: settled after
    its record date, so it goes to the holder of record, not to the buyer."""
    i = int(np.searchsorted(bond.pay_dates, s, side="right"))
    return i, bool(bond.pay_record.size) and bool(s > bond.pay_record[i])


def future_flows(bond: CompiledBond, settle) -> tuple[np.ndarray, np.ndarray]:
    """Cash flows the buyer receives (after settlement, and not ex) and their discounting times."""
    s = check_settlement(bond, settle)
    i, ex = next_payment(bond, s)
    t0 = first_period_time(bond, s, bond.pay_dates[i])
    t = t0 + (bond.cum_yf[i:] - bond.cum_yf[i])
    # An ex payment drops out, but the flows after it keep their times, still
    # measured through its date (QuantLib's stepwise discounting does the same).
    skip = int(ex)
    return bond.amounts[i + skip:], t[skip:]


def first_period_time(bond: CompiledBond, s: np.datetime64, next_pay: np.datetime64) -> float:
    """Time from settlement to the next payment, in years.

    Measured as (current period start -> next payment) minus (period start ->
    settlement), i.e. the full period less the accrued fraction. For ACT day
    counts this equals yf(settle, next_pay). For 30/360 variants it does NOT
    when a date falls on the 31st: yf(30-Jul, 31-Jul) is 0 under 30/360, yet
    one day of interest is still to accrue. Using "period - accrued" keeps
    discounting consistent with accrued interest; it is also what QuantLib does.
    Found by the QuantLib differential test (see SUBMISSION.md, AI audit log).
    Year fractions use the bond's reference periods (needed by ACT/ACT ICMA).
    """
    k = int(np.searchsorted(bond.accrual_end, s, side="right"))
    start = bond.accrual_start[k]
    return float(bond.year_fraction(start, next_pay) - bond.year_fraction(start, s))


def accrued_amount(bond: CompiledBond, settle) -> float:
    """Accrued interest in currency, on the notional outstanding. Zero on a coupon date.

    Negative when the bond trades ex-coupon: the seller receives the whole
    coupon of the current period, so the buyer is owed the interest from
    settlement to the coupon date (QuantLib's FixedRateCoupon.accruedAmount).
    """
    s = check_settlement(bond, settle)
    k = int(np.searchsorted(bond.accrual_end, s, side="right"))
    start = bond.accrual_start[k]
    if s <= start:
        return 0.0
    i, ex = next_payment(bond, s)
    if ex and bond.acc_pay_index[k] == i:
        return float(-bond.notional[k] * bond.coupon_rate * bond.year_fraction(s, bond.accrual_end[k]))
    return float(bond.notional[k] * bond.coupon_rate * bond.year_fraction(start, s))


def _pct(bond: CompiledBond, x: float) -> float:
    return x * 100.0 / bond.face


def check_yield(bond: CompiledBond, y: float) -> None:
    """(1 + y/f) is the per-period growth factor: it must be positive for the
    discount factors (1 + y/f) ** (-f t) to exist."""
    f = bond.frequency
    if not np.isfinite(y) or 1 + y / f <= 0:
        raise ValueError(f"{bond.id}: yield {y} invalid for frequency {f} (needs 1 + y/f > 0)")


def dirty_price(bond: CompiledBond, settle, y: float) -> float:
    check_yield(bond, y)
    f = bond.frequency
    cf, t = future_flows(bond, settle)
    return _pct(bond, float(np.sum(cf * (1 + y / f) ** (-f * t))))


def accrued(bond: CompiledBond, settle) -> float:
    return _pct(bond, accrued_amount(bond, settle))


def clean_price(bond: CompiledBond, settle, y: float) -> float:
    return dirty_price(bond, settle, y) - accrued(bond, settle)


@dataclass(frozen=True)
class Risk:
    dirty: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float  # price change (% of face) for a 1bp fall in yield


def risk(bond: CompiledBond, settle, y: float) -> Risk:
    """Analytic sensitivities: the 'price elasticity' of the bond w.r.t. yield."""
    check_yield(bond, y)
    f = bond.frequency
    cf, t = future_flows(bond, settle)
    base = 1 + y / f
    pv = cf * base ** (-f * t)
    p = pv.sum()
    dp = -np.sum(t * pv) / base  # dP/dy
    d2p = np.sum(t * (f * t + 1) / f * pv) / base**2  # d2P/dy2
    return Risk(
        dirty=_pct(bond, p),
        macaulay_duration=float(np.sum(t * pv) / p),
        modified_duration=float(-dp / p),
        convexity=float(d2p / p),
        dv01=_pct(bond, float(-dp * 1e-4)),
    )


__all__ = ["accrued", "accrued_amount", "check_yield", "clean_price", "dirty_price", "risk", "Risk", "future_flows",
           "next_payment"]
