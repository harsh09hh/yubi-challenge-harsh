"""Differential testing: our engine vs QuantLib on random bonds.

QuantLib is an independent, industry-standard implementation, so agreement on
thousands of random bonds is strong evidence of correctness. scripts/parity.py
runs the same comparison at 50k bonds and records the max error.
"""

import pytest
from hypothesis import given, settings

from bondengine import pricing
from bondengine.compile import compile_bond
from conftest import bond_and_settle, yields

ql = pytest.importorskip("QuantLib")
from parity_ql import ql_prices  # noqa: E402

pytestmark = pytest.mark.parity


@settings(max_examples=1500, deadline=None)
@given(bond_and_settle(), yields)
def test_matches_quantlib(bs, y):
    ts, s = bs
    b = compile_bond(ts)
    q_dirty, q_acc = ql_prices(ts, s, y)
    assert pricing.accrued(b, s) == pytest.approx(q_acc, abs=1e-10)
    assert pricing.dirty_price(b, s, y) == pytest.approx(q_dirty, abs=1e-9)
