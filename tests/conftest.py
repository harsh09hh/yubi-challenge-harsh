"""Shared Hypothesis strategies: random but always-valid bonds and settlement dates."""

import os
from datetime import date, timedelta

import numpy as np
from hypothesis import assume, settings
from hypothesis import strategies as st

# Locally Hypothesis explores new random cases every run (finds more bugs).
# In Docker/CI (HYPOTHESIS_PROFILE=ci) it is derandomized, so the evaluated
# commit always runs exactly the same test cases.
settings.register_profile("ci", derandomize=True, print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

from bondengine.compile import compile_bond
from bondengine.curve import ZeroCurve
from bondengine.schedule import regular_dates
from bondengine.termsheet import TermSheet

SIMPLE_DAY_COUNTS = ["ACT/365F", "ACT/360", "30/360", "30E/360"]
# These also depend on the bond's reference periods (coupon periods / coupon years).
DAY_COUNTS = SIMPLE_DAY_COUNTS + ["ACT/ACT ICMA", "ACT/ACT SEBI"]


@st.composite
def term_sheets(draw, day_counts=DAY_COUNTS):
    issue = draw(st.dates(date(1995, 1, 1), date(2035, 12, 31)))
    days = draw(st.integers(min_value=20, max_value=30 * 366))
    return TermSheet(
        id="H",
        issue_date=issue,
        maturity_date=issue + timedelta(days=days),
        coupon_rate=draw(st.floats(0.0, 0.18, allow_nan=False)),
        frequency=draw(st.sampled_from([1, 2, 4, 12])),
        day_count=draw(st.sampled_from(day_counts)),
        end_of_month=draw(st.booleans()),
    )


@st.composite
def amortizing_term_sheets(draw, day_counts=DAY_COUNTS):
    """A term sheet repaying principal on 1-12 coupon dates before maturity (in
    steps of 0.01% of face, always leaving something for maturity), sometimes
    also listing the final redemption explicitly."""
    ts = draw(term_sheets(day_counts))
    coupon_dates = regular_dates(ts.issue_date, ts.maturity_date, ts.frequency, ts.end_of_month)[1:]
    early = coupon_dates[:-1]
    assume(early)
    picks = sorted(draw(st.lists(st.integers(0, len(early) - 1), min_size=1,
                                 max_size=min(len(early), 12), unique=True)))
    # cumulative repaid, in 0.01% of face, strictly below 100%
    cuts = sorted(draw(st.lists(st.integers(1, 9999), min_size=len(picks), max_size=len(picks), unique=True)))
    pcts = [(b - a) / 100 for a, b in zip([0] + cuts, cuts)]
    amortization = [{"date": early[i], "principal_pct": p} for i, p in zip(picks, pcts)]
    if draw(st.booleans()):
        amortization.append({"date": coupon_dates[-1], "principal_pct": 100 - cuts[-1] / 100})
    return TermSheet.model_validate({**ts.model_dump(), "amortization": amortization})


@st.composite
def bond_and_settle(draw, day_counts=DAY_COUNTS, amortizing=False):
    ts = draw(amortizing_term_sheets(day_counts) if amortizing else term_sheets(day_counts))
    span = (ts.maturity_date - ts.issue_date).days
    settle = ts.issue_date + timedelta(days=draw(st.integers(0, span - 1)))
    return ts, settle


@st.composite
def record_date_term_sheets(draw, day_counts=DAY_COUNTS):
    """A bullet or amortising bond with a record date of 1-30 days, shorter than its shortest
    coupon period."""
    ts = draw(st.one_of(term_sheets(day_counts), amortizing_term_sheets(day_counts)))
    regular = regular_dates(ts.issue_date, ts.maturity_date, ts.frequency, ts.end_of_month)
    shortest = min((b - a).days for a, b in zip(regular, regular[1:]))
    assume(shortest >= 2)
    days = draw(st.integers(1, min(30, shortest - 1)))
    return TermSheet.model_validate({**ts.model_dump(), "record_date_days": days})


@st.composite
def record_date_bond_and_settle(draw, day_counts=DAY_COUNTS):
    """A record_date_term_sheets bond and a settlement date no later than its final record
    date: half the time inside the ex window of a payment (after its record date, before it
    is paid)."""
    ts = draw(record_date_term_sheets(day_counts))
    b = compile_bond(ts)
    issue, last, day = b.accrual_start[0], b.pay_record[-1], np.timedelta64(1, "D")
    assume(last >= issue)
    if draw(st.booleans()) and len(b.pay_dates) > 1:
        j = draw(st.integers(0, len(b.pay_dates) - 2))
        lo, hi = max(b.pay_record[j] + day, issue), b.pay_dates[j] - day
        assume(lo <= hi)
    else:
        lo, hi = issue, last
    settle = lo + draw(st.integers(0, int((hi - lo) // day))) * day
    return ts, settle.item()


yields = st.floats(min_value=-0.02, max_value=0.30, allow_nan=False)


@st.composite
def curve_nodes(draw):
    """Zero-curve nodes as (whole days after settlement, continuous rates): 1-10 nodes
    out to 40y, rates from -1% to 15%. Whole days keep QuantLib's node times identical."""
    days = sorted(draw(st.sets(st.integers(1, 40 * 365), min_size=1, max_size=10)))
    rates = draw(st.lists(st.floats(-0.01, 0.15), min_size=len(days), max_size=len(days)))
    return days, rates


def zero_curve(days: list[int], rates: list[float]) -> ZeroCurve:
    return ZeroCurve(tenors_years=[d / 365 for d in days], zero_rates=rates, compounding="continuous")


curves = curve_nodes().map(lambda nodes: zero_curve(*nodes))
spreads = st.floats(-0.03, 0.10)
