"""The batch engine must agree with the scalar reference pricer."""

from datetime import timedelta

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine import pricing
from bondengine.book import BondBook
from bondengine.compile import compile_bond
from conftest import term_sheets, yields


@settings(max_examples=60, deadline=None)
@given(st.lists(term_sheets(), min_size=1, max_size=40), st.data())
def test_batch_matches_scalar(sheets, data):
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
        except ValueError:  # not tradable at this date -> batch reports NaN
            assert np.isnan(dirty[i]) and np.isnan(acc[i])
            continue
        assert abs(dirty[i] - exp_d) <= 1e-10 * max(1, exp_d)
        assert abs(acc[i] - exp_a) <= 1e-12
