"""Differential testing: our engine vs QuantLib on random bonds.

QuantLib is an independent, industry-standard implementation, so agreement on
thousands of random bonds is strong evidence of correctness. scripts/parity.py
runs the same comparison at 50k bonds and records the max error.
"""

import numpy as np
import pytest
from hypothesis import assume, event, given, settings
from hypothesis import strategies as st

from bondengine import curve as zc
from bondengine import pricing, solver
from bondengine.compile import compile_bond
from conftest import bond_and_settle, curve_nodes, record_date_bond_and_settle, spreads, yields, zero_curve

ql = pytest.importorskip("QuantLib")
from parity_ql import known_difference, ql_curve_dirty_price, ql_prices, ql_z_spread, ql_zero_curve  # noqa: E402

pytestmark = pytest.mark.parity


@settings(max_examples=1500, deadline=None)
@given(bond_and_settle(), yields)
def test_matches_quantlib(bs, y):
    ts, s = bs
    # Two ACT/ACT ICMA/SEBI stub cases where QuantLib's convention differs
    # from ours on purpose; test_icma.py pins our values and QuantLib's for them.
    assume(known_difference(ts) is None)
    b = compile_bond(ts)
    q_dirty, q_acc = ql_prices(ts, s, y)
    assert pricing.accrued(b, s) == pytest.approx(q_acc, abs=1e-10)
    assert pricing.dirty_price(b, s, y) == pytest.approx(q_dirty, abs=1e-9)


@settings(max_examples=800, deadline=None)
@given(bond_and_settle(amortizing=True), yields)
def test_amortizing_bonds_match_quantlib(bs, y):
    """QuantLib AmortizingFixedRateBond, rescaled from per 100 outstanding to per 100 original face."""
    ts, s = bs
    assume(known_difference(ts) is None)
    b = compile_bond(ts)
    q_dirty, q_acc = ql_prices(ts, s, y)
    assert pricing.accrued(b, s) == pytest.approx(q_acc, abs=1e-10)
    assert pricing.dirty_price(b, s, y) == pytest.approx(q_dirty, abs=1e-9)


@settings(max_examples=800, deadline=None)
@given(bond_and_settle(day_counts=["ACT/ACT ICMA", "ACT/ACT SEBI"]), yields)
def test_reference_period_day_counts_match_quantlib(bs, y):
    """Extra ACT/ACT ICMA and SEBI cases (the mixed test above draws each 1 time in 6)."""
    ts, s = bs
    assume(known_difference(ts) is None)
    b = compile_bond(ts)
    q_dirty, q_acc = ql_prices(ts, s, y)
    assert pricing.accrued(b, s) == pytest.approx(q_acc, abs=1e-10)
    assert pricing.dirty_price(b, s, y) == pytest.approx(q_dirty, abs=1e-9)


@settings(max_examples=500, deadline=None)
@given(st.one_of(bond_and_settle(), bond_and_settle(amortizing=True)), curve_nodes(), spreads)
def test_curve_prices_and_z_spreads_match_quantlib(bs, nodes, z):
    """QuantLib ZeroCurve (linear in continuous zero rates, Actual365Fixed) priced with
    DiscountingBondEngine, and BondFunctions.zSpread for the spread."""
    ts, s = bs
    assume(known_difference(ts) is None)
    b = compile_bond(ts)
    c, q = zero_curve(*nodes), ql_zero_curve(s, *nodes, until=ts.maturity_date)
    assert zc.dirty_price(b, c, s) == pytest.approx(ql_curve_dirty_price(ts, s, q), abs=1e-9)
    target = zc.dirty_price(b, c, s, z)
    assert solver.z_spread_from_dirty(b, c, s, target) == pytest.approx(ql_z_spread(ts, s, q, target), abs=1e-9)


@settings(max_examples=800, deadline=None)
@given(record_date_bond_and_settle(), yields)
def test_record_dates_match_quantlib_ex_coupon(bs, y):
    """QuantLib bonds with an ex-coupon period one day shorter than our record date (it counts
    its ex date as ex). Settlement lands in an ex window half the time. Excluded: amortising
    bonds settled after the record date of a principal repayment (QuantLib keeps principal out
    of its ex-coupon rule; test_record_date.py checks those)."""
    ts, s = bs
    assume(known_difference(ts, s) is None)
    b = compile_bond(ts)
    event("ex" if pricing.next_payment(b, np.datetime64(s, "D"))[1] else "cum")
    q_dirty, q_acc = ql_prices(ts, s, y)
    assert pricing.accrued(b, s) == pytest.approx(q_acc, abs=1e-10)
    assert pricing.dirty_price(b, s, y) == pytest.approx(q_dirty, abs=1e-9)


@settings(max_examples=300, deadline=None)
@given(record_date_bond_and_settle(), curve_nodes(), spreads)
def test_record_dates_off_a_curve_match_quantlib(bs, nodes, z):
    """DiscountingBondEngine and BondFunctions.zSpread on the same ex-coupon bonds."""
    ts, s = bs
    assume(known_difference(ts, s) is None)
    b = compile_bond(ts)
    c, q = zero_curve(*nodes), ql_zero_curve(s, *nodes, until=ts.maturity_date)
    assert zc.dirty_price(b, c, s) == pytest.approx(ql_curve_dirty_price(ts, s, q), abs=1e-9)
    target = zc.dirty_price(b, c, s, z)
    assert solver.z_spread_from_dirty(b, c, s, target) == pytest.approx(ql_z_spread(ts, s, q, target), abs=1e-9)
