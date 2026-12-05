"""Core financial invariants, checked on thousands of random bonds."""

from datetime import timedelta

import numpy as np
import pytest
from hypothesis import assume, given, settings

from bondengine import pricing, solver
from bondengine.compile import compile_bond
from conftest import bond_and_settle, yields


@given(bond_and_settle(), yields)
def test_clean_plus_accrued_equals_dirty(bs, y):
    ts, s = bs
    b = compile_bond(ts)
    assert pricing.clean_price(b, s, y) + pricing.accrued(b, s) == pytest.approx(
        pricing.dirty_price(b, s, y), abs=1e-12
    )


@given(bond_and_settle())
def test_accrued_zero_on_coupon_date_and_never_negative(bs):
    ts, s = bs
    b = compile_bond(ts)
    assert pricing.accrued(b, s) >= 0
    for d in b.accrual_start[1:]:
        assert pricing.accrued(b, d) == 0.0


@given(bond_and_settle(), yields, yields)
def test_price_strictly_decreasing_in_yield(bs, y1, y2):
    ts, s = bs
    assume(abs(y1 - y2) > 1e-6)
    b = compile_bond(ts)
    lo, hi = sorted([y1, y2])
    assert pricing.dirty_price(b, s, lo) > pricing.dirty_price(b, s, hi)


@given(bond_and_settle(), yields)
def test_convexity_positive_and_duration_bounded(bs, y):
    ts, s = bs
    b = compile_bond(ts)
    r = pricing.risk(b, s, y)
    assert r.convexity > 0
    # Macaulay duration is a PV-weighted average of the flow times, so it must
    # lie between the first and last flow time (measured in the bond's day count).
    _, t = pricing.future_flows(b, s)
    assert t[0] - 1e-12 <= r.macaulay_duration <= t[-1] + 1e-12


@settings(max_examples=300)
@given(bond_and_settle(), yields)
def test_price_yield_round_trip(bs, y):
    ts, s = bs
    b = compile_bond(ts)
    p = pricing.dirty_price(b, s, y)
    assert solver.yield_from_dirty(b, s, p) == pytest.approx(y, abs=1e-9)


@given(bond_and_settle())
def test_par_on_coupon_date_when_yield_equals_coupon(bs):
    ts, _ = bs
    b = compile_bond(ts)
    assume(len(b.accrual_start) >= 3 and ts.day_count in ("30/360", "30E/360"))
    # If every remaining period is exactly 1/f years long, a bond on a coupon
    # date priced at y = coupon must be worth exactly par.
    from bondengine.conventions import daycount

    k = len(b.accrual_start) - 2
    s = b.accrual_start[k]
    lengths = daycount.get(ts.day_count).year_fraction(b.accrual_start[k:], b.accrual_end[k:])
    assume(np.allclose(lengths, 1 / ts.frequency, atol=1e-15))
    assert pricing.dirty_price(b, s, ts.coupon_rate) == pytest.approx(100.0, abs=1e-9)


def test_dv01_matches_finite_difference():
    from bondengine.termsheet import TermSheet
    from datetime import date

    b = compile_bond(TermSheet(id="X", issue_date=date(2020, 1, 1), maturity_date=date(2035, 1, 1),
                               coupon_rate=0.07, frequency=2, day_count="30/360"))
    s, y, h = date(2026, 12, 7), 0.068, 1e-5
    fd = (pricing.dirty_price(b, s, y - h) - pricing.dirty_price(b, s, y + h)) / (2 * h) * 1e-4
    assert pricing.risk(b, s, y).dv01 == pytest.approx(fd, rel=1e-7)


def test_settlement_outside_life_rejected():
    from bondengine.termsheet import TermSheet
    from datetime import date

    b = compile_bond(TermSheet(id="X", issue_date=date(2020, 1, 1), maturity_date=date(2025, 1, 1),
                               coupon_rate=0.07))
    with pytest.raises(ValueError):
        pricing.dirty_price(b, date(2025, 1, 1), 0.07)
    with pytest.raises(ValueError):
        pricing.dirty_price(b, date(2019, 12, 31), 0.07)


def test_settlement_between_scheduled_maturity_and_rolled_redemption_rejected():
    """Maturity 29-Jan-2022 is a Saturday; Following pays redemption on Monday 31-Jan.
    Settling on the 29th or 30th used to index past the last accrual period."""
    from bondengine.book import BondBook
    from bondengine.termsheet import TermSheet
    from datetime import date

    b = compile_bond(TermSheet(id="X", issue_date=date(2020, 1, 29), maturity_date=date(2022, 1, 29),
                               coupon_rate=0.07, redemption_roll="Following"))
    assert b.pay_dates[-1] == np.datetime64("2022-01-31")
    book = BondBook([b])
    for d in (date(2022, 1, 29), date(2022, 1, 30)):
        with pytest.raises(ValueError, match="maturity date"):
            pricing.dirty_price(b, d, 0.07)
        assert np.isnan(book.dirty_prices(d, 0.07)[0]) and np.isnan(book.accrued(d)[0])
    last = date(2022, 1, 28)
    assert book.dirty_prices(last, 0.07)[0] == pytest.approx(pricing.dirty_price(b, last, 0.07), abs=1e-12)


def test_solver_rejects_impossible_price():
    from bondengine.termsheet import TermSheet
    from datetime import date

    b = compile_bond(TermSheet(id="X", issue_date=date(2020, 1, 1), maturity_date=date(2030, 1, 1),
                               coupon_rate=0.07))
    with pytest.raises(solver.YieldSolveError):
        solver.yield_from_dirty(b, date(2026, 1, 1), -5.0)
