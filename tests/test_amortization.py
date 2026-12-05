"""Amortising bonds: principal repaid in instalments on coupon dates before maturity.

Coupons and accrued interest run on the notional outstanding; prices are per 100 of the
ORIGINAL face. QuantLib quotes per 100 of the notional outstanding at settlement, so
tests/parity_ql.py rescales its numbers and test_quantlib_parity.py compares the two.
"""

from datetime import timedelta

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from bondengine import pricing, solver
from bondengine.book import BondBook
from bondengine.compile import compile_bond
from bondengine.conventions import daycount
from bondengine.termsheet import TermSheet
from conftest import amortizing_term_sheets, bond_and_settle, term_sheets, yields

D = np.datetime64

# 8% semi-annual 30/360, a quarter of the original face repaid every 15-Jan, the last
# quarter at maturity.
QUARTERS = {
    "id": "AM", "issue_date": "2024-01-15", "maturity_date": "2028-01-15", "coupon_rate": 0.08,
    "frequency": 2, "day_count": "30/360",
    "amortization": [{"date": f"{y}-01-15", "principal_pct": 25} for y in (2025, 2026, 2027)],
}


def sheet(**changes) -> TermSheet:
    return TermSheet.model_validate({**QUARTERS, **changes})


# --- worked example ----------------------------------------------------------------------------

def test_cash_flows_follow_the_outstanding_notional():
    b = compile_bond(sheet())
    assert b.notional.tolist() == [100, 100, 75, 75, 50, 50, 25, 25]
    assert b.principal.tolist() == [0, 25, 0, 25, 0, 25, 0, 25]
    # coupon = notional x 8% / 2; repayments ride with that date's coupon
    assert b.amounts == pytest.approx([4, 29, 3, 28, 2, 27, 1, 26], abs=1e-12)


def test_prices_are_per_100_of_original_face():
    b, s = compile_bond(sheet()), D("2025-04-15")
    assert pricing.accrued(b, s) == pytest.approx(75 * 0.08 * 90 / 360, abs=1e-12)  # 1.5
    # QuantLib 1.44 AmortizingFixedRateBond: dirty 101.98039027185567 per 100 outstanding,
    # with 75 outstanding -> 76.4852927038917... per 100 original face
    assert pricing.dirty_price(b, s, 0.08) == pytest.approx(101.98039027185567 * 0.75, abs=1e-10)
    # On a repayment date at yield = coupon: worth the 50 still outstanding (QuantLib: 100)
    assert pricing.dirty_price(b, D("2026-01-15"), 0.08) == pytest.approx(50.0, abs=1e-12)


def test_remainder_is_redeemed_at_maturity():
    b = compile_bond(sheet(amortization=[{"date": "2025-01-15", "principal_pct": 10},
                                         {"date": "2026-07-15", "principal_pct": 30}]))
    assert b.principal[-1] == pytest.approx(60.0)
    assert b.principal.sum() == pytest.approx(100.0)


def test_listing_the_final_redemption_changes_nothing():
    explicit = QUARTERS["amortization"] + [{"date": "2028-01-15", "principal_pct": 25}]
    assert np.array_equal(compile_bond(sheet(amortization=explicit)).amounts, compile_bond(sheet()).amounts)


def test_empty_amortization_is_a_bullet_bond():
    bullet = {k: v for k, v in QUARTERS.items() if k != "amortization"}
    a, b = compile_bond(sheet(amortization=[])), compile_bond(TermSheet.model_validate(bullet))
    assert np.array_equal(a.amounts, b.amounts) and np.array_equal(a.pay_dates, b.pay_dates)


def test_interim_repayment_on_a_holiday_is_paid_with_the_coupon():
    """15-Jan-2026 is an IN_NSE holiday. SEBI rolls the coupon to the next working day; its
    redemption rule names the maturity date, so the instalment goes with the coupon."""
    b = compile_bond(TermSheet.model_validate({
        "id": "SEBI-AM", "issue_date": "2025-01-15", "maturity_date": "2027-01-15", "coupon_rate": 0.09,
        "market_convention": "SEBI_CORPORATE",
        "amortization": [{"date": "2026-01-15", "principal_pct": 50}],
    }))
    assert b.pay_dates[1] == D("2026-01-16")
    assert b.amounts[1] == pytest.approx(100 * 0.09 * 184 / 365 + 50)  # coupon on 100, then repay
    assert b.amounts[2] == pytest.approx(50 * 0.09 * 181 / 365)  # next coupon on the 50 left


# --- validation --------------------------------------------------------------------------------

def _row(d, p):
    return {"date": d, "principal_pct": p}


@pytest.mark.parametrize("amortization, message", [
    ([_row("2025-02-15", 25)], "not a coupon date"),
    ([_row("2023-07-15", 25)], "not a coupon date"),  # before issue
    ([_row("2028-07-15", 25)], "not a coupon date"),  # after maturity
    ([_row("2026-01-15", 25), _row("2025-01-15", 25)], "strictly increasing"),
    ([_row("2025-01-15", 25), _row("2025-01-15", 25)], "strictly increasing"),
    ([_row("2025-01-15", 0)], "greater than 0"),
    ([_row("2025-01-15", -5)], "greater than 0"),
    ([_row("2025-01-15", 150)], "less than or equal to 100"),
    ([_row("2025-01-15", 60), _row("2026-01-15", 50)], "more than 100"),
    ([_row("2025-01-15", 50), _row("2026-01-15", 50)], "repays all principal on 2026-01-15"),
    ([{"date": "2025-01-15", "principal_pct": 25, "amount": 5}], "Extra inputs"),
])
def test_invalid_amortization_rejected(amortization, message):
    with pytest.raises(ValidationError, match=message):
        sheet(amortization=amortization)


def test_three_thirds_summing_to_100_by_float_rounding_accepted():
    third = 100 / 3
    b = compile_bond(sheet(amortization=[_row("2026-01-15", third), _row("2027-01-15", third),
                                         _row("2028-01-15", third)]))
    assert b.principal.tolist() == pytest.approx([0, 0, 0, third, 0, third, 0, third])


# --- properties --------------------------------------------------------------------------------

@given(amortizing_term_sheets())
def test_total_principal_repaid_equals_face(ts):
    b = compile_bond(ts)
    assert b.principal.sum() == pytest.approx(ts.face_value, rel=1e-12)
    assert np.all(b.notional > 0) and np.all(np.diff(b.notional) <= 0)
    assert b.notional[1:] == pytest.approx(b.notional[:-1] - b.principal[:-1], abs=1e-12)
    # independently of the principal array: with no coupon, the cash flows are the principal
    zero = compile_bond(TermSheet.model_validate({**ts.model_dump(), "coupon_rate": 0.0}))
    assert zero.amounts.sum() == pytest.approx(ts.face_value, rel=1e-12)


@given(amortizing_term_sheets(day_counts=["30/360", "30E/360", "ACT/ACT ICMA"]))
def test_worth_the_outstanding_notional_on_a_coupon_date_at_yield_equal_to_coupon(ts):
    """The par invariant of test_invariants.py, generalised: par is the notional outstanding."""
    b = compile_bond(ts)
    assume(len(b.accrual_start) >= 3)
    k = len(b.accrual_start) - 2
    lengths = daycount.get(ts.day_count).year_fraction(
        b.accrual_start[k:], b.accrual_end[k:], b.ref_start, b.ref_end, b.ref_frequency)
    assume(np.allclose(lengths, 1 / ts.frequency, atol=1e-15))
    dirty = pricing.dirty_price(b, b.accrual_start[k], ts.coupon_rate)
    assert dirty == pytest.approx(100.0 * b.notional[k] / ts.face_value, abs=1e-9)


@given(bond_and_settle(amortizing=True), yields)
def test_price_yield_round_trip(bs, y):
    ts, s = bs
    b = compile_bond(ts)
    assert solver.yield_from_dirty(b, s, pricing.dirty_price(b, s, y)) == pytest.approx(y, abs=1e-9)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.one_of(amortizing_term_sheets(), term_sheets()), min_size=1, max_size=30), st.data())
def test_batch_matches_scalar(sheets, data):
    bonds = [compile_bond(ts) for ts in sheets]
    book = BondBook(bonds)
    lo, hi = min(ts.issue_date for ts in sheets), max(ts.maturity_date for ts in sheets)
    settle = lo + timedelta(days=data.draw(st.integers(0, (hi - lo).days)))
    ys = np.array(data.draw(st.lists(yields, min_size=len(bonds), max_size=len(bonds))))
    dirty, acc = book.dirty_prices(settle, ys), book.accrued(settle)
    for i, b in enumerate(bonds):
        try:
            exp_d, exp_a = pricing.dirty_price(b, settle, ys[i]), pricing.accrued(b, settle)
        except ValueError:
            assert np.isnan(dirty[i]) and np.isnan(acc[i])
            continue
        assert abs(dirty[i] - exp_d) <= 1e-10 * max(1, exp_d)
        assert abs(acc[i] - exp_a) <= 1e-12
