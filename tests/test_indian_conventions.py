"""Indian market conventions: SEBI's Actual/Actual and holiday rules, RBI G-sec preset, NSE calendar.

The two SEBI tests reproduce the regulator's own worked examples:
  * Master Circular SEBI/HO/DDHS/PoD1/P/CIR/2023/119, Chapter III, Table 1
  * Circular CIR/IMD/DF-1/122/2016, paras 3(a) and 3(b)
"""

from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from bondengine import pricing
from bondengine.book import BondBook
from bondengine.compile import compile_bond
from bondengine.conventions import calendar as cal
from bondengine.termsheet import TermSheet
from conftest import term_sheets, yields

SEBI = "ACT/ACT SEBI"
D = np.datetime64


def days(a, b):
    return [int(x) for x in (np.asarray(b) - np.asarray(a)).astype(int)]


# --- SEBI worked examples -------------------------------------------------------------

def test_sebi_master_circular_table_1():
    """XYZ Limited: 10,00,000 face, 8.95% annual, 14-Dec-2020 -> 14-Dec-2025."""
    b = compile_bond(TermSheet(id="XYZ", issue_date=date(2020, 12, 14), maturity_date=date(2025, 12, 14),
                               coupon_rate=0.0895, frequency=1, face_value=1_000_000,
                               market_convention="SEBI_CORPORATE"))
    # "Number of days for denominator" column: 365, 365, 365, 366, 365
    assert days(b.ref_start, b.ref_end) == [365, 365, 365, 366, 365]
    # 14-Dec-2024 is a Saturday -> paid Monday 16-Dec; 14-Dec-2025 is a Sunday ->
    # redemption paid on the previous working day, Friday 12-Dec-2025.
    assert list(b.pay_dates) == [D("2021-12-14"), D("2022-12-14"), D("2023-12-14"), D("2024-12-16"), D("2025-12-12")]
    # Every coupon is 89,500, including the rolled 4th and the last one paid early.
    assert b.amounts == pytest.approx([89_500] * 4 + [89_500 + 1_000_000], abs=1e-8)
    # The schedule itself is not moved by the rolls.
    assert D("2024-12-14") in b.accrual_end and b.accrual_end[-1] == D("2025-12-14")
    # Half-way through the leap coupon year the denominator is 366: 183 / 366 days.
    assert pricing.accrued(b, date(2024, 6, 14)) == pytest.approx(8.95 * 183 / 366, abs=1e-12)


def test_sebi_2016_circular_examples():
    """3(b): semi-annual from 1-Jan-2016, both half-years of 2016 over 366.
    3(a): the 1-Jan-2017 coupon (a Sunday) is paid on 2-Jan-2017, its amount
    runs only to 1-Jan-2017, and later coupon dates keep the original schedule."""
    rate = 0.08
    b = compile_bond(TermSheet(id="C16", issue_date=date(2016, 1, 1), maturity_date=date(2019, 1, 1),
                               coupon_rate=rate, frequency=2, market_convention="SEBI_CORPORATE"))
    yfs = b.year_fraction(b.accrual_start, b.accrual_end)
    assert yfs == pytest.approx([182 / 366, 184 / 366, 181 / 365, 184 / 365, 181 / 365, 184 / 365], abs=1e-15)
    assert D("2017-01-02") in b.pay_dates and D("2017-01-01") not in b.pay_dates
    i = int(np.searchsorted(b.pay_dates, D("2017-01-02")))
    assert b.amounts[i] == pytest.approx(100 * rate * 184 / 366, abs=1e-12)
    assert list(b.accrual_end[1:4]) == [D("2017-01-01"), D("2017-07-01"), D("2018-01-01")]


def test_full_coupon_year_sums_to_one_for_every_frequency():
    for f in (1, 2, 4, 12):
        b = compile_bond(TermSheet(id="Y", issue_date=date(2023, 3, 10), maturity_date=date(2027, 3, 10),
                                   coupon_rate=0.07, frequency=f, day_count=SEBI))
        per_year = np.add.reduceat(b.year_fraction(b.accrual_start, b.accrual_end), np.arange(0, 4 * f, f))
        assert per_year == pytest.approx([1.0] * 4, abs=1e-14)


@settings(max_examples=200)
@given(term_sheets(day_counts=["ACT/ACT ICMA"]))
def test_sebi_equals_icma_for_annual_bonds(ts):
    ts = ts.model_copy(update={"frequency": 1})
    a, b = compile_bond(ts), compile_bond(ts.model_copy(update={"day_count": SEBI}))
    assert np.array_equal(a.amounts, b.amounts) and np.array_equal(a.cum_yf, b.cum_yf)


# --- holidays (IN_NSE) -------------------------------------------------------------------

def test_coupon_on_nse_holiday_rolls_forward_amount_unchanged():
    # 15-Jan-2026 (Thursday) was declared a holiday (NSE/DS/72239).
    b = compile_bond(TermSheet(id="H1", issue_date=date(2025, 1, 15), maturity_date=date(2028, 1, 15),
                               coupon_rate=0.09, frequency=2, market_convention="SEBI_CORPORATE"))
    i = int(np.searchsorted(b.pay_dates, D("2026-01-16")))
    assert b.pay_dates[i] == D("2026-01-16")
    assert b.amounts[i] == pytest.approx(100 * 0.09 * 184 / 365, abs=1e-12)  # 15-Jul-2025 -> 15-Jan-2026


def test_redemption_on_nse_holiday_rolls_back_with_full_last_coupon():
    # 2-Oct-2026 (Friday, Gandhi Jayanti): redemption paid Thursday 1-Oct-2026.
    sheet = dict(id="H2", issue_date=date(2021, 10, 2), maturity_date=date(2026, 10, 2),
                 coupon_rate=0.09, frequency=1, market_convention="SEBI_CORPORATE")
    b = compile_bond(TermSheet(**sheet))
    assert b.pay_dates[-1] == D("2026-10-01")
    assert b.accrual_end[-1] == D("2026-10-02")
    assert b.amounts[-1] == pytest.approx(100 + 9.0, abs=1e-12)
    # SEBI's record date is 15 days before the due date (2-Oct, not the rolled 1-Oct): 17-Sep is
    # the last settlement date that still receives the final coupon and redemption
    assert pricing.accrued(b, date(2026, 9, 17)) == pytest.approx(9.0 * 350 / 365, abs=1e-12)
    with pytest.raises(ValueError, match="after the final record date 2026-09-17"):
        pricing.accrued(b, date(2026, 9, 18))
    # without a record date: still tradable on the day before the (rolled) redemption, not on it
    b0 = compile_bond(TermSheet(**sheet, record_date_days=0))
    assert pricing.accrued(b0, date(2026, 9, 30)) == pytest.approx(9.0 * 363 / 365, abs=1e-12)
    with pytest.raises(ValueError):
        pricing.accrued(b0, date(2026, 10, 1))


def test_in_nse_calendar_matches_published_lists():
    c = cal.load("IN_NSE")
    by_year = {y: sorted(d for d in c.holidays if d.year == y) for y in (2025, 2026, 2027)}
    assert (len(by_year[2025]), len(by_year[2026]), len(by_year[2027])) == (18, 20, 0)
    assert all(d.weekday() < 5 for d in c.holidays)
    assert {date(2026, 1, 15), date(2026, 4, 1), date(2025, 4, 1)} <= c.holidays  # election day, bank closing
    assert cal.adjust(date(2026, 4, 1), "Following", c) == date(2026, 4, 2)
    assert cal.adjust(date(2026, 4, 3), "Preceding", c) == date(2026, 4, 2)  # Good Friday


# --- presets ---------------------------------------------------------------------------------

BASE = {"id": "P", "issue_date": "2024-01-10", "maturity_date": "2029-01-10", "coupon_rate": 0.08}


def test_sebi_preset_fills_defaults():
    ts = TermSheet.model_validate({**BASE, "market_convention": "SEBI_CORPORATE"})
    assert (ts.day_count, ts.calendar, ts.coupon_roll, ts.redemption_roll) == (SEBI, "IN_NSE", "Following", "Preceding")
    assert ts.record_date_days == 15


def test_rbi_preset_fills_defaults():
    ts = TermSheet.model_validate({**BASE, "market_convention": "RBI_GSEC", "frequency": 1})
    assert ts.day_count == "30/360" and ts.frequency == 1  # explicit frequency wins
    ts = TermSheet.model_validate({**BASE, "market_convention": "RBI_GSEC"})
    assert (ts.day_count, ts.frequency) == ("30/360", 2)


def test_explicit_fields_override_preset():
    ts = TermSheet.model_validate({**BASE, "market_convention": "SEBI_CORPORATE",
                                   "day_count": "ACT/365F", "redemption_roll": "Unadjusted"})
    assert (ts.day_count, ts.redemption_roll, ts.calendar) == ("ACT/365F", "Unadjusted", "IN_NSE")


def test_no_preset_keeps_plain_defaults():
    ts = TermSheet.model_validate(BASE)
    assert (ts.market_convention, ts.day_count, ts.calendar, ts.coupon_roll) == (None, "30/360", "WEEKENDS_ONLY", "Unadjusted")


def test_unknown_preset_rejected():
    with pytest.raises(ValidationError, match="market_convention"):
        TermSheet.model_validate({**BASE, "market_convention": "NYSE"})


# --- batch engine ------------------------------------------------------------------------------

@settings(max_examples=50, deadline=None)
@given(st.lists(term_sheets(day_counts=[SEBI]), min_size=1, max_size=30), st.data())
def test_sebi_preset_batch_matches_scalar(sheets, data):
    """IN_NSE holidays and SEBI rolls move payments off their coupon years."""
    sheets = [ts.model_copy(update={"calendar": "IN_NSE", "coupon_roll": "Following",
                                    "redemption_roll": "Preceding"}) for ts in sheets]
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
