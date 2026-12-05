"""Record dates and ex-coupon trading (term sheet `record_date_days`).

Whoever holds the bond on a payment's record date receives that payment. A buyer settling
after it does not: the payment drops out of the price, the flows after it keep their discount
times (measured through its date, as QuantLib's stepwise discounting does), and accrued interest
is minus the interest from settlement to the coupon date. QuantLib 1.44 models coupons the same
way (FixedRateBond exCouponPeriod; tests/test_quantlib_parity.py). SEBI's record date also covers
principal; QuantLib's does not, so those cases are compared here, not there.
"""

from datetime import date

import numpy as np
import pytest
from hypothesis import event, given, settings
from pydantic import ValidationError

from bondengine import curve as zc
from bondengine import pricing, solver
from bondengine.book import BondBook
from bondengine.cli import Market, price_records
from bondengine.compile import compile_bond
from bondengine.termsheet import TermSheet
from conftest import curves, record_date_bond_and_settle, spreads, yields

# 8% semi-annual ACT/365F, coupons 15-Jan / 15-Jul
BULLET = dict(id="R", issue_date=date(2024, 1, 15), maturity_date=date(2030, 1, 15), coupon_rate=0.08,
              frequency=2, day_count="ACT/365F")


def _sheet(**kw) -> TermSheet:
    return TermSheet(**{**BULLET, **kw})


def _without_record_date(ts: TermSheet) -> TermSheet:
    return TermSheet.model_validate({**ts.model_dump(), "record_date_days": 0})


# --- worked example -----------------------------------------------------------------------------

def test_record_date_boundaries():
    """record_date_days = 10: the 15-Jul-2026 coupon's record date is 5-Jul-2026."""
    b, plain = compile_bond(_sheet(record_date_days=10)), compile_bond(_sheet())
    on, after = date(2026, 7, 5), date(2026, 7, 6)
    # on the record date the buyer is still the holder of record: nothing changes
    assert pricing.dirty_price(b, on, 0.07) == pricing.dirty_price(plain, on, 0.07)
    assert pricing.accrued(b, on) == pricing.accrued(plain, on) == pytest.approx(8 * 171 / 365, abs=1e-14)
    # the day after, the coupon goes to the seller: the buyer is owed 9 days of interest back
    assert pricing.accrued(b, after) == pytest.approx(-8 * 9 / 365, abs=1e-14)
    missed = 8 * 181 / 365 * 1.035 ** (-2 * 9 / 365)  # the 15-Jul coupon (181 days), discounted 9 days at 7%
    assert pricing.dirty_price(b, after, 0.07) == pytest.approx(pricing.dirty_price(plain, after, 0.07) - missed,
                                                                rel=1e-14)
    # QuantLib 1.44, FixedRateBond with exCouponPeriod = 9 days (it counts its ex date as ex)
    assert pricing.dirty_price(b, after, 0.07) == pytest.approx(102.887011, abs=5e-7)
    assert pricing.clean_price(b, after, 0.07) > pricing.dirty_price(b, after, 0.07)  # negative accrued
    # on the coupon date it has been paid and a new period starts: accrued 0 either way
    assert pricing.accrued(b, date(2026, 7, 15)) == pricing.accrued(plain, date(2026, 7, 15)) == 0.0


def test_settling_after_the_final_record_date_is_rejected_on_every_path():
    """After the final record date the final coupon and redemption go to the holder of record:
    nothing is left to buy. Scalar raises, the batch says NaN, the command line writes an error
    record and prices the rest."""
    ts = _sheet(record_date_days=10)
    b = compile_bond(ts)
    last, too_late = date(2030, 1, 5), date(2030, 1, 6)
    assert pricing.dirty_price(b, last, 0.07) > 100  # still cum: final coupon + redemption
    with pytest.raises(ValueError, match="after the final record date 2030-01-05"):
        pricing.dirty_price(b, too_late, 0.07)
    book = BondBook([b])
    assert np.isnan(book.dirty_prices(too_late, 0.07)).all() and np.isnan(book.accrued(too_late)).all()
    assert not np.isnan(book.dirty_prices(last, 0.07)).any()

    other = TermSheet.model_validate({**BULLET, "id": "OK", "maturity_date": date(2031, 1, 15)})
    market = Market(settlement_date=too_late, quotes=[{"id": "R", "type": "yield", "value": 0.07},
                                                      {"id": "OK", "type": "yield", "value": 0.07}])
    records, _ = price_records({"R": ts, "OK": other}, {}, market)
    assert "after the final record date" in records[0]["error"] and "error" not in records[1]


def test_amortising_instalment_goes_to_the_holder_of_record():
    """SEBI's record date covers repayments of principal as well as interest: settled after the
    record date of an instalment, the buyer receives neither the coupon nor the principal."""
    ts = _sheet(record_date_days=15, amortization=[{"date": date(2026, 7, 15), "principal_pct": 40}])
    b, plain = compile_bond(ts), compile_bond(_without_record_date(ts))
    s = date(2026, 7, 1)  # record date 30-Jun
    missed = (8 * 181 / 365 + 40.0) * 1.035 ** (-2 * 14 / 365)  # coupon on 100 + the 40 instalment
    assert pricing.dirty_price(b, s, 0.07) == pytest.approx(pricing.dirty_price(plain, s, 0.07) - missed, rel=1e-14)
    assert pricing.accrued(b, s) == pytest.approx(-8 * 14 / 365, abs=1e-14)  # on the 100 outstanding until 15-Jul


# --- validation and presets ---------------------------------------------------------------------

@pytest.mark.parametrize("days, message", [
    (-1, "greater than or equal to 0"),
    (181, "shorter than the shortest coupon period \\(181 days\\)"),  # 15-Jan -> 15-Jul in a non-leap year
])
def test_invalid_record_dates_are_rejected(days, message):
    with pytest.raises(ValidationError, match=message):
        _sheet(record_date_days=days)


def test_longest_valid_record_date_and_monthly_limit():
    assert _sheet(record_date_days=180).record_date_days == 180
    with pytest.raises(ValidationError, match=r"\(28 days\)"):  # February
        _sheet(frequency=12, record_date_days=28)


def test_sebi_preset_fixes_the_record_date_fifteen_days_before():
    sebi = dict(id="S", issue_date=date(2025, 6, 25), maturity_date=date(2027, 6, 25), coupon_rate=0.081,
                market_convention="SEBI_CORPORATE")
    assert TermSheet(**sebi).record_date_days == 15
    assert TermSheet(**sebi, record_date_days=0).record_date_days == 0  # explicit value wins
    assert _sheet().record_date_days == 0  # no preset: no record date


# --- properties ---------------------------------------------------------------------------------

@settings(max_examples=400, deadline=None)
@given(record_date_bond_and_settle(), yields)
def test_ex_price_is_the_cum_price_less_the_payment_it_misses(bs, y):
    """Against the same bond without a record date: identical unless the next payment is ex,
    and then lower by exactly that payment's present value. Accrued drops by exactly the
    period's coupon when it is ex (day counts that add up; 30/360 variants don't, so for them
    accrued only has to lie between minus the coupon and 0)."""
    ts, s = bs
    b, plain = compile_bond(ts), compile_bond(_without_record_date(ts))
    i, ex = pricing.next_payment(b, np.datetime64(s, "D"))
    event("ex" if ex else "cum")
    dirty, dirty0 = pricing.dirty_price(b, s, y), pricing.dirty_price(plain, s, y)
    acc, acc0 = pricing.accrued(b, s), pricing.accrued(plain, s)
    if not ex:
        assert dirty == dirty0 and acc == acc0
        return
    cf, t = pricing.future_flows(plain, s)
    missed = cf[0] * (1 + y / ts.frequency) ** (-ts.frequency * t[0]) * 100 / ts.face_value
    assert dirty == pytest.approx(dirty0 - missed, rel=1e-12, abs=1e-13 * dirty0)

    k = int(np.searchsorted(b.accrual_end, np.datetime64(s, "D"), side="right"))
    if b.acc_pay_index[k] != i or s <= b.accrual_start[k].item():
        assert acc == acc0  # the ex payment isn't this period's coupon: accrual unaffected
        return
    coupon = plain.notional[k] * ts.coupon_rate * float(plain.year_fraction(b.accrual_start[k], b.accrual_end[k]))
    coupon *= 100 / ts.face_value
    assert -coupon - 1e-12 <= acc <= 0.0
    if not ts.day_count.startswith("30"):
        assert acc == pytest.approx(acc0 - coupon, abs=1e-12)


@settings(max_examples=300, deadline=None)
@given(record_date_bond_and_settle(), yields)
def test_batch_matches_scalar_with_record_dates(bs, y):
    """One book holding the bond with and without its record date: BondBook == pricing for
    dirty, accrued and every risk measure, at the scalar tolerances of test_book.py."""
    ts, s = bs
    bonds = [compile_bond(ts), compile_bond(_without_record_date(ts))]
    book = BondBook(bonds)
    r, acc = book.risk(s, y), book.accrued(s)
    np.testing.assert_array_equal(r.dirty, book.dirty_prices(s, y))
    for col, bond in enumerate(bonds):
        exp = pricing.risk(bond, s, y)
        assert abs(acc[col] - pricing.accrued(bond, s)) <= 1e-12
        for k in ("dirty", "macaulay_duration", "modified_duration", "convexity", "dv01"):
            assert getattr(r, k)[col] == pytest.approx(getattr(exp, k), rel=1e-12, abs=1e-15), k


@settings(max_examples=300, deadline=None)
@given(record_date_bond_and_settle(), yields)
def test_yield_round_trip_with_record_dates(bs, y):
    ts, s = bs
    b = compile_bond(ts)
    assert solver.yield_from_dirty(b, s, pricing.dirty_price(b, s, y)) == pytest.approx(y, abs=1e-9)


@settings(max_examples=200, deadline=None)
@given(record_date_bond_and_settle(), curves, spreads)
def test_curve_pricing_drops_the_ex_payment(bs, c, z):
    """Off a curve: the ex price is the cum price less the payment's curve PV; the z-spread
    round-trips; KRDs still add up to the effective duration (bound from test_curve.py)."""
    ts, s = bs
    b, plain = compile_bond(ts), compile_bond(_without_record_date(ts))
    _, ex = pricing.next_payment(b, np.datetime64(s, "D"))
    cf, t, r = zc.flows(plain, c, s)
    missed = cf[0] * np.exp(-(r[0] + z) * t[0]) * 100 / ts.face_value if ex else 0.0
    p, p0 = zc.dirty_price(b, c, s, z), zc.dirty_price(plain, c, s, z)
    assert p == pytest.approx(p0 - missed, rel=1e-12, abs=1e-13 * p0)
    assert solver.z_spread_from_dirty(b, c, s, p) == pytest.approx(z, abs=1e-9)
    assert zc.key_rate_durations(b, c, s, z).sum() == pytest.approx(zc.effective_duration(b, c, s, z), rel=1e-5)
