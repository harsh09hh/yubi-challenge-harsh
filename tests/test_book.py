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


# --- settlement-date cache ----------------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(st.lists(term_sheets(), min_size=1, max_size=25), st.data())
def test_settlement_cache_matches_a_fresh_book(sheets, data):
    """Date A, then B, then A again: each must equal pricing that date on a new book."""
    bonds = [compile_bond(ts) for ts in sheets]
    lo = min(ts.issue_date for ts in sheets)
    span = (max(ts.maturity_date for ts in sheets) - lo).days
    a, b = (lo + timedelta(days=data.draw(st.integers(0, span))) for _ in range(2))
    ys = np.array(data.draw(st.lists(yields, min_size=len(bonds), max_size=len(bonds))))
    book = BondBook(bonds)
    for d in (a, b, a):
        fresh = BondBook(bonds)
        np.testing.assert_array_equal(book.dirty_prices(d, ys), fresh.dirty_prices(d, ys))
        np.testing.assert_array_equal(book.accrued(d), fresh.accrued(d))


def test_ticks_on_one_date_reuse_its_state_and_return_copies():
    from datetime import date

    from bondengine.termsheet import TermSheet

    book = BondBook([compile_bond(TermSheet(id=str(i), issue_date=date(2020, 1, 15), maturity_date=date(2030 + i, 1, 15),
                                            coupon_rate=0.07)) for i in range(3)])
    s = date(2026, 12, 7)
    state = book._settlement(s)
    book.dirty_prices(s, 0.065)
    book.clean_prices(s, [0.06, 0.07, 0.08])
    assert book._settlement(s) is state  # only yields changed: nothing rebuilt
    acc = book.accrued(s)
    acc[:] = -1.0  # callers get a copy; the cached state is read-only
    assert np.all(book.accrued(s) > 0)
    assert book._settlement(date(2026, 12, 8)) is not state
