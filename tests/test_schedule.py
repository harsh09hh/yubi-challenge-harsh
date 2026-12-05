from datetime import date, timedelta

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from bondengine.conventions import calendar as cal
from bondengine.schedule import add_months, regular_dates, unadjusted_schedule
from conftest import term_sheets


def test_regular_semiannual():
    s = unadjusted_schedule(date(2024, 1, 15), date(2026, 1, 15), 2, False)
    assert s == [date(2024, 1, 15), date(2024, 7, 15), date(2025, 1, 15), date(2025, 7, 15), date(2026, 1, 15)]


def test_front_stub():
    s = unadjusted_schedule(date(2025, 11, 3), date(2027, 6, 30), 4, False)
    assert s[0] == date(2025, 11, 3) and s[1] == date(2025, 12, 30)  # short first period
    assert s[-1] == date(2027, 6, 30)


def test_month_end_clipping_does_not_drift():
    # generated from maturity each time: Aug-31 -> Feb-28 -> Aug-31, never Aug-28
    s = unadjusted_schedule(date(2023, 1, 1), date(2025, 8, 31), 2, False)
    assert date(2024, 8, 31) in s and date(2025, 2, 28) in s


def test_end_of_month_rule():
    s = unadjusted_schedule(date(2023, 1, 1), date(2025, 4, 30), 2, True)
    assert date(2024, 10, 31) in s  # EOM: Oct-31, not Oct-30


def test_add_months_leap():
    assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)


@given(term_sheets())
def test_schedule_invariants(ts):
    s = unadjusted_schedule(ts.issue_date, ts.maturity_date, ts.frequency, ts.end_of_month)
    assert s[0] == ts.issue_date and s[-1] == ts.maturity_date
    assert all(a < b for a, b in zip(s, s[1:]))  # strictly increasing, no zero-length periods


# --- vectorised schedule and rolls (compile speed) checked against the plain versions -----------

def _regular_dates_loop(issue, maturity, frequency, end_of_month):
    """The original one-date-at-a-time algorithm, kept here as the reference."""
    step = 12 // frequency
    last = add_months(maturity, 0, True).day  # days in maturity's month
    eom = end_of_month and maturity.day == last
    dates, k = [maturity], 1
    while dates[-1] > issue:
        dates.append(add_months(maturity, -k * step, eom))
        k += 1
    return dates[::-1]


month_end_heavy = st.one_of(
    st.dates(date(1990, 1, 1), date(2060, 12, 31)),
    st.builds(lambda y, m: add_months(date(y, m, 1), 0, True), st.integers(1990, 2060), st.integers(1, 12)),
    st.builds(date, st.integers(1990, 2060), st.just(2), st.integers(27, 28)),
)


@given(month_end_heavy, st.integers(1, 40 * 366), st.sampled_from([1, 2, 4, 12]), st.booleans())
def test_vectorised_regular_dates_match_the_loop(maturity, days_back, frequency, eom):
    issue = maturity - timedelta(days=days_back)
    assert regular_dates(issue, maturity, frequency, eom) == _regular_dates_loop(issue, maturity, frequency, eom)


@given(st.lists(st.dates(date(2024, 12, 1), date(2027, 1, 31)), min_size=1, max_size=40),
       st.sampled_from(["Unadjusted", "Following", "ModifiedFollowing", "Preceding"]),
       st.sampled_from(["WEEKENDS_ONLY", "IN_NSE"]))
def test_vectorised_rolls_match_adjust(days, convention, name):
    """Dates span the IN_NSE holiday years so real holidays (and month ends) get rolled."""
    c = cal.load(name)
    got = cal.adjust_array(np.array(days, dtype="datetime64[D]"), convention, c).tolist()
    assert got == [cal.adjust(d, convention, c) for d in days]
