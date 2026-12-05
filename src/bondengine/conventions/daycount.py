"""Day-count conventions.

Every convention works on numpy ``datetime64[D]`` arrays so the batch engine can
compute year fractions for thousands of cash flows in one call. Scalars work too
(numpy broadcasts them).

Adding a convention = one class + @register + one test. That is deliberate: the
live defense may ask for a new convention on the spot.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

_REGISTRY: dict[str, "DayCount"] = {}


def register(cls: type["DayCount"]) -> type["DayCount"]:
    inst = cls()
    if inst.name in _REGISTRY:
        raise ValueError(f"duplicate day count {inst.name!r}")
    _REGISTRY[inst.name] = inst
    return cls


def get(name: str) -> "DayCount":
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown day count {name!r}; supported: {sorted(_REGISTRY)}"
        ) from None


def supported() -> list[str]:
    return sorted(_REGISTRY)


def _d(x) -> np.ndarray:
    return np.asarray(x, dtype="datetime64[D]")


def ymd(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split datetime64[D] into integer year, month (1-12), day (1-31)."""
    d = _d(d)
    y = d.astype("datetime64[Y]").astype(np.int64) + 1970
    m = d.astype("datetime64[M]").astype(np.int64) % 12 + 1
    day = (d - d.astype("datetime64[M]")).astype(np.int64) + 1
    return y, m, day


def actual_days(start, end) -> np.ndarray:
    return (_d(end) - _d(start)).astype(np.int64)


class DayCount:
    """Base class. ``year_fraction(start, end, ref_start, ref_end, frequency)``.

    The last three arguments describe the bond's reference periods and how
    many of them make a year; only conventions with
    ``needs_reference_periods = True`` use them, the others ignore them.
    Callers can therefore always pass them. The reference periods are the
    bond's regular coupon periods, or its coupon years when
    ``reference_frequency = 1``.
    """

    name: ClassVar[str]
    needs_reference_periods: ClassVar[bool] = False
    # frequency of the reference periods; None = the bond's coupon frequency
    reference_frequency: ClassVar[int | None] = None

    def year_fraction(self, start, end, ref_start=None, ref_end=None, frequency=None) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


@register
class Actual365Fixed(DayCount):
    name = "ACT/365F"

    def year_fraction(self, start, end, ref_start=None, ref_end=None, frequency=None):
        return actual_days(start, end) / 365.0


@register
class Actual360(DayCount):
    name = "ACT/360"

    def year_fraction(self, start, end, ref_start=None, ref_end=None, frequency=None):
        return actual_days(start, end) / 360.0


def _thirty360(y1, m1, d1, y2, m2, d2) -> np.ndarray:
    return (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360.0


@register
class Thirty360BondBasis(DayCount):
    """30/360 Bond Basis (ISDA 2006 4.16(f)); QuantLib Thirty360.BondBasis.

    D1 = min(D1, 30); if D2 == 31 and D1 == 30 then D2 = 30.
    """

    name = "30/360"

    def year_fraction(self, start, end, ref_start=None, ref_end=None, frequency=None):
        y1, m1, d1 = ymd(start)
        y2, m2, d2 = ymd(end)
        d1 = np.minimum(d1, 30)
        d2 = np.where((d2 == 31) & (d1 == 30), 30, d2)
        return _thirty360(y1, m1, d1, y2, m2, d2)


@register
class Thirty360European(DayCount):
    """30E/360 (Eurobond basis); QuantLib Thirty360.European."""

    name = "30E/360"

    def year_fraction(self, start, end, ref_start=None, ref_end=None, frequency=None):
        y1, m1, d1 = ymd(start)
        y2, m2, d2 = ymd(end)
        return _thirty360(y1, m1, np.minimum(d1, 30), y2, m2, np.minimum(d2, 30))


def reference_period_index(d, ref_start) -> np.ndarray:
    """Index i of the reference period containing d: ref_start[i] <= d < ref_start[i+1].

    Clipped to [0, len-1], so the final date (maturity) maps to the last
    period, and a date outside the periods maps to the nearest one.
    """
    rs = np.atleast_1d(_d(ref_start))
    # minimum/maximum rather than np.clip: same result, far less call overhead (compile path)
    return np.minimum(np.maximum(np.searchsorted(rs, _d(d), side="right") - 1, 0), len(rs) - 1)


@register
class ActualActualICMA(DayCount):
    """ACT/ACT (ICMA Rule 251); QuantLib ActualActual(ISMA, schedule).

    Time is counted in coupon periods, not calendar years. For an interval
    inside one reference period [R_i, R_i+1]:

        yf = days(start, end) / (frequency * days(R_i, R_i+1))

    so a regular coupon period is exactly 1/frequency, whatever its length in
    days. An interval spanning several reference periods is split at their
    boundaries and the pieces summed. The reference periods are the bond's
    regular coupon periods; for a front stub, the notional regular period
    that contains it (see schedule.regular_dates).

    Arguments: ref_start / ref_end are the bond's reference periods,
    contiguous and increasing (ref_end[i] == ref_start[i+1]), as 1-D arrays,
    or scalars for a single period. A date outside them is extrapolated at the
    rate of the nearest period (only reachable when a business-day roll moves
    the redemption past maturity).

    Two cases where QuantLib 1.44 gives a different number, on purpose:
      * Stub notional date. QuantLib steps one tenor back from the first
        coupon date, so a month-end-clipped first coupon drifts (31-Aug/28-Feb
        bond: QuantLib uses 28-Aug, we use 31-Aug, the bond's own coupon day),
        and with end_of_month a coincidental month-end first coupon jumps
        (30-Mar/30-Sep bond: QuantLib uses 31-Mar). We extend the regular
        schedule back from maturity, the same rule that generates the coupons.
      * Bond with a single (short) period: QuantLib's schedule-aware
        implementation builds the quasi-coupon grid [maturity - tenor,
        issue + tenor], which is longer than one period. We use
        [maturity - tenor, maturity], which is what QuantLib itself stores as
        that coupon's reference period.
    Both are pinned by tests in tests/test_icma.py.
    """

    name = "ACT/ACT ICMA"
    needs_reference_periods = True

    def year_fraction(self, start, end, ref_start=None, ref_end=None, frequency=None):
        if ref_start is None or ref_end is None or frequency is None:
            raise ValueError(f"{self.name} needs the bond's reference periods and their frequency")
        rs, re = np.atleast_1d(_d(ref_start)), np.atleast_1d(_d(ref_end))
        i1, i2 = reference_period_index(start, rs), reference_period_index(end, rs)
        return self.year_fraction_at(start, i1, end, i2, rs, re, frequency)

    @staticmethod
    def year_fraction_at(start, i1, end, i2, ref_start, ref_end, frequency):
        """year_fraction with the reference period index of each date already known.

        The batch engine uses this: it knows the indices from its own lookups,
        so it never searches per bond.
        """
        f1 = actual_days(ref_start[i1], start) / actual_days(ref_start[i1], ref_end[i1])
        f2 = actual_days(ref_start[i2], end) / actual_days(ref_start[i2], ref_end[i2])
        # Whole periods are added as integers, so a regular period is exactly 1/f.
        return ((i2 - i1) + (f2 - f1)) / frequency


@register
class ActualActualSEBI(ActualActualICMA):
    """Actual/Actual as SEBI mandates it for listed non-convertible securities.

    Sources (both read in full, not paraphrased from secondary material):
      * SEBI circular CIR/IMD/DF-1/122/2016, November 11, 2016, para 3(b):
        https://www.sebi.gov.in/legal/circulars/nov-2016/clarification-on-aspects-related-to-day-count-convention-for-debt-securities-issued-under-the-sebi-issue-and-listing-of-debt-securities-regulations-2008_33659.html
      * SEBI Master Circular SEBI/HO/DDHS/PoD1/P/CIR/2023/119 (August 10,
        2021, updated July 07, 2023), Chapter III paras 1-5 and Table 1:
        https://www.sebi.gov.in/sebi_data/attachdocs/jul-2023/1688812243903.pdf

    The rule: if 29 February falls in a year of the security's life, 366 days
    is the denominator "for the entire year, irrespective of whether the
    interest is payable annually, half yearly, quarterly or monthly". The 2016
    circular's example (semi-annual, issued 1-Jan-2016) uses 366 for both
    half-years of 2016, including 1-Jul-2016 -> 1-Jan-2017, which contains no
    29 February itself. So the denominator belongs to the coupon year, not to
    the coupon period:

        yf = days(start, end) / days(coupon year containing them)

    i.e. ACT/ACT with the coupon years as reference periods (dated back from
    maturity like the coupons; reference_frequency = 1). A full coupon year
    is exactly 1, whatever its frequency: Table 1's annual 8.95% bond pays
    89,500 per 10,00,000 every year, with 366 as the 2024 denominator.

    Design choice, documented: the denominator is the actual length of the
    coupon year. That is 366 exactly when the year contains 29 February,
    except for a year starting or ending on 29 February (bonds whose
    anniversary is end-February), where a literal "contains 29 Feb" test
    would make a full year pay 366/365 or 365/366 of the annual coupon.
    Checked against QuantLib ActualActual(ISMA, annual schedule).
    """

    name = "ACT/ACT SEBI"
    reference_frequency = 1
