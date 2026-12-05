"""Differential testing: our engine vs QuantLib on random bonds.

QuantLib is an independent, industry-standard implementation, so agreement on
thousands of random bonds is strong evidence of correctness. scripts/parity.py
runs the same comparison at 50k bonds and records the max error.
"""

import pytest
from hypothesis import assume, given, settings

from bondengine import pricing
from bondengine.compile import compile_bond
from conftest import bond_and_settle, yields

ql = pytest.importorskip("QuantLib")
from parity_ql import known_difference, ql_prices  # noqa: E402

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
