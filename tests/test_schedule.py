from datetime import date

from hypothesis import given

from bondengine.schedule import add_months, unadjusted_schedule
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
