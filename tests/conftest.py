"""Shared Hypothesis strategies: random but always-valid bonds and settlement dates."""

import os
from datetime import date, timedelta

from hypothesis import settings
from hypothesis import strategies as st

# Locally Hypothesis explores new random cases every run (finds more bugs).
# In Docker/CI (HYPOTHESIS_PROFILE=ci) it is derandomized, so the evaluated
# commit always runs exactly the same test cases.
settings.register_profile("ci", derandomize=True, print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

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
def bond_and_settle(draw, day_counts=DAY_COUNTS):
    ts = draw(term_sheets(day_counts))
    span = (ts.maturity_date - ts.issue_date).days
    settle = ts.issue_date + timedelta(days=draw(st.integers(0, span - 1)))
    return ts, settle


yields = st.floats(min_value=-0.02, max_value=0.30, allow_nan=False)
