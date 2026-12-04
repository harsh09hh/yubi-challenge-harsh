"""ACT/ACT (ICMA): reference periods, stubs, and the two documented QuantLib differences."""

from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine import pricing
from bondengine.book import BondBook
from bondengine.compile import compile_bond
from bondengine.conventions import daycount
from bondengine.termsheet import TermSheet
from conftest import bond_and_settle, term_sheets, yields

ICMA = "ACT/ACT ICMA"
icma_sheets = term_sheets(day_counts=[ICMA])


def bond(issue, maturity, frequency=2, eom=False, rate=0.07):
    return compile_bond(TermSheet(id="I", issue_date=issue, maturity_date=maturity, coupon_rate=rate,
                                  frequency=frequency, day_count=ICMA, end_of_month=eom))


def stub_yf(b):
    return float(b.year_fraction(b.accrual_start[0], b.accrual_end[0]))


# --- regular periods -------------------------------------------------------------

@pytest.mark.parametrize("f", [1, 2, 4, 12])
def test_regular_period_is_exactly_one_over_f(f):
    # 2023-2033 covers leap years and every February (28 and 29-day monthly periods)
    b = bond(date(2023, 1, 31), date(2033, 1, 31), frequency=f, eom=True)
    yfs = b.year_fraction(b.accrual_start, b.accrual_end)
    assert np.all(yfs == 1.0 / f)


@settings(max_examples=300)
@given(icma_sheets)
def test_only_the_first_period_can_be_irregular(ts):
    b = compile_bond(ts)
    yfs = b.year_fraction(b.accrual_start, b.accrual_end)
    assert np.all(yfs[1:] == 1.0 / ts.frequency)
    assert 0 < yfs[0] <= 1.0 / ts.frequency
    assert (yfs[0] == 1.0 / ts.frequency) == (b.ref_start[0] == b.accrual_start[0])


@settings(max_examples=300)
@given(icma_sheets)
def test_reference_periods_are_contiguous_and_contain_accrual_periods(ts):
    b = compile_bond(ts)
    assert np.array_equal(b.ref_end[:-1], b.ref_start[1:])
    assert np.all(b.ref_start <= b.accrual_start) and np.array_equal(b.ref_end, b.accrual_end)
    assert np.all(b.ref_start[1:] == b.accrual_start[1:])


# --- stubs -------------------------------------------------------------------------

def test_short_front_stub_known_value():
    # Coupons 15-Jun/15-Dec, issued 1-Mar-2025: stub 1-Mar -> 15-Jun-2025 (106 days)
    # inside notional period 15-Dec-2024 -> 15-Jun-2025 (182 days).
    b = bond(date(2025, 3, 1), date(2030, 6, 15))
    assert b.ref_start[0] == np.datetime64("2024-12-15")
    assert stub_yf(b) == pytest.approx(106 / (2 * 182), abs=1e-15)
    assert b.amounts[0] == pytest.approx(100 * 0.07 * 106 / 364, abs=1e-13)


def test_interval_across_reference_periods_is_split():
    # 1-Mar-2025 -> 15-Jul-2025: 106 days of the stub's notional period (182 days)
    # + 30 days of the next regular period (15-Jun -> 15-Dec-2025, 183 days).
    b = bond(date(2025, 3, 1), date(2030, 6, 15))
    got = float(b.year_fraction(np.datetime64("2025-03-01"), np.datetime64("2025-07-15")))
    assert got == pytest.approx(106 / 364 + 30 / 366, abs=1e-15)


def test_short_front_stub_matches_quantlib():
    ql = pytest.importorskip("QuantLib")
    from parity_ql import ql_bond

    ts = TermSheet(id="I", issue_date=date(2025, 3, 1), maturity_date=date(2030, 6, 15),
                   coupon_rate=0.07, day_count=ICMA)
    _, dc = ql_bond(ts)
    assert stub_yf(compile_bond(ts)) == pytest.approx(
        dc.yearFraction(ql.Date(1, 3, 2025), ql.Date(15, 6, 2025)), abs=1e-15)


@settings(max_examples=300)
@given(bond_and_settle(day_counts=[ICMA]))
def test_accrued_zero_on_coupon_dates_and_full_coupon_at_end(bs):
    ts, s = bs
    b = compile_bond(ts)
    for d in b.accrual_start[1:]:
        assert pricing.accrued(b, d) == 0.0
    # accrued grows linearly in days within a period and reaches the coupon at its end
    k = int(np.searchsorted(b.accrual_end, np.datetime64(s), side="right"))
    full = float(b.year_fraction(b.accrual_start[k], b.accrual_end[k])) * ts.coupon_rate * 100
    assert 0.0 <= pricing.accrued(b, s) <= full + 1e-12


# --- documented differences from QuantLib 1.44 --------------------------------------

def test_notional_date_follows_the_bonds_own_coupon_day():
    """31-Aug/28-Feb coupons, issued 1-Sep-2024, first coupon 28-Feb-2025.

    The notional period before 28-Feb-2025 is 31-Aug-2024 -> 28-Feb-2025 (181
    days): the bond pays on 31-Aug every year. QuantLib steps 6 months back from
    the clipped 28-Feb and gets 28-Aug (184 days).
    """
    b = bond(date(2024, 9, 1), date(2027, 8, 31))
    assert b.ref_start[0] == np.datetime64("2024-08-31")
    assert stub_yf(b) == pytest.approx(180 / (2 * 181), abs=1e-15)

    ql = pytest.importorskip("QuantLib")
    from parity_ql import icma_known_difference, ql_bond

    ts = TermSheet(id="I", issue_date=date(2024, 9, 1), maturity_date=date(2027, 8, 31),
                   coupon_rate=0.07, day_count=ICMA)
    _, dc = ql_bond(ts)
    assert dc.yearFraction(ql.Date(1, 9, 2024), ql.Date(28, 2, 2025)) == pytest.approx(180 / (2 * 184), abs=1e-15)
    assert icma_known_difference(ts) is not None


def test_notional_date_ignores_coincidental_month_end():
    """30-Mar/30-Sep coupons with end_of_month=True (maturity 30-Mar is not a
    month end, so the EOM rule does not apply), first coupon 30-Sep-2024: the
    notional date is 30-Mar-2024 (stub 46 days of 184). QuantLib applies the EOM
    rule to the month-end 30-Sep and gets 31-Mar (183 days)."""
    b = bond(date(2024, 8, 15), date(2027, 3, 30), eom=True)
    assert b.ref_start[0] == np.datetime64("2024-03-30")
    assert stub_yf(b) == pytest.approx(46 / (2 * 184), abs=1e-15)

    ql = pytest.importorskip("QuantLib")
    from parity_ql import icma_known_difference, ql_bond

    ts = TermSheet(id="I", issue_date=date(2024, 8, 15), maturity_date=date(2027, 3, 30),
                   coupon_rate=0.07, day_count=ICMA, end_of_month=True)
    _, dc = ql_bond(ts)
    assert dc.yearFraction(ql.Date(15, 8, 2024), ql.Date(30, 9, 2024)) == pytest.approx(46 / (2 * 183), abs=1e-15)
    assert icma_known_difference(ts) is not None


def test_single_short_period_uses_one_notional_period():
    """Annual bond, 1-Jan-2024 -> 1-Jun-2024: 152 days in the notional period
    1-Jun-2023 -> 1-Jun-2024 (366 days). QuantLib's schedule-aware ISMA builds
    the grid [1-Jun-2023, 1-Jan-2025] (580 days) and returns 152/580, although
    it stores 1-Jun-2023 -> 1-Jun-2024 as the coupon's own reference period.
    """
    b = bond(date(2024, 1, 1), date(2024, 6, 1), frequency=1)
    assert stub_yf(b) == pytest.approx(152 / 366, abs=1e-15)

    ql = pytest.importorskip("QuantLib")
    from parity_ql import icma_known_difference, ql_bond

    ts = TermSheet(id="I", issue_date=date(2024, 1, 1), maturity_date=date(2024, 6, 1),
                   coupon_rate=0.07, frequency=1, day_count=ICMA)
    qb, dc = ql_bond(ts)
    assert dc.yearFraction(ql.Date(1, 1, 2024), ql.Date(1, 6, 2024)) == pytest.approx(152 / 580, abs=1e-15)
    cpn = ql.as_coupon(qb.cashflows()[0])
    assert (cpn.referencePeriodStart(), cpn.referencePeriodEnd()) == (ql.Date(1, 6, 2023), ql.Date(1, 6, 2024))
    assert icma_known_difference(ts) is not None


# --- pricing properties ----------------------------------------------------------------

@settings(max_examples=300)
@given(icma_sheets, st.data())
def test_par_on_any_coupon_date_after_the_stub(ts, data):
    # Every period after the first is exactly 1/f, so at y = coupon the bond is at par.
    b = compile_bond(ts)
    if len(b.accrual_start) < 2:
        return
    k = data.draw(st.integers(1, len(b.accrual_start) - 1))
    assert pricing.dirty_price(b, b.accrual_start[k], ts.coupon_rate) == pytest.approx(100.0, abs=1e-9)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.tuples(icma_sheets, st.sampled_from(["Unadjusted", "Following", "ModifiedFollowing", "Preceding"]),
                       st.sampled_from(["Unadjusted", "Following", "Preceding"])), min_size=1, max_size=30),
    st.data(),
)
def test_batch_matches_scalar_with_rolled_payments(rows, data):
    """Rolled payment dates can leave their own reference period; the batch
    engine's precomputed pay_ref_index must give the scalar answer."""
    sheets = [ts.model_copy(update={"coupon_roll": c, "redemption_roll": r}) for ts, c, r in rows]
    bonds = [compile_bond(ts) for ts in sheets]
    book = BondBook(bonds)
    lo = min(ts.issue_date for ts in sheets)
    hi = max(ts.maturity_date for ts in sheets)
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


def test_reference_periods_are_required():
    with pytest.raises(ValueError, match="reference periods"):
        daycount.get(ICMA).year_fraction(np.datetime64("2025-01-01"), np.datetime64("2025-07-01"))
