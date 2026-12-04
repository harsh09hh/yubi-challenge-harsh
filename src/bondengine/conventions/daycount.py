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
    name: ClassVar[str]

    def year_fraction(self, start, end) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


@register
class Actual365Fixed(DayCount):
    name = "ACT/365F"

    def year_fraction(self, start, end):
        return actual_days(start, end) / 365.0


@register
class Actual360(DayCount):
    name = "ACT/360"

    def year_fraction(self, start, end):
        return actual_days(start, end) / 360.0


def _thirty360(y1, m1, d1, y2, m2, d2) -> np.ndarray:
    return (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360.0


@register
class Thirty360BondBasis(DayCount):
    """30/360 Bond Basis (ISDA 2006 4.16(f)); QuantLib Thirty360.BondBasis.

    D1 = min(D1, 30); if D2 == 31 and D1 == 30 then D2 = 30.
    """

    name = "30/360"

    def year_fraction(self, start, end):
        y1, m1, d1 = ymd(start)
        y2, m2, d2 = ymd(end)
        d1 = np.minimum(d1, 30)
        d2 = np.where((d2 == 31) & (d1 == 30), 30, d2)
        return _thirty360(y1, m1, d1, y2, m2, d2)


@register
class Thirty360European(DayCount):
    """30E/360 (Eurobond basis); QuantLib Thirty360.European."""

    name = "30E/360"

    def year_fraction(self, start, end):
        y1, m1, d1 = ymd(start)
        y2, m2, d2 = ymd(end)
        return _thirty360(y1, m1, np.minimum(d1, 30), y2, m2, np.minimum(d2, 30))


# TODO(harsh): ACT/ACT (ICMA) — needs the reference coupon period, so its
# signature is year_fraction(start, end, ref_start, ref_end, frequency).
# This is the convention SEBI uses for corporate bonds: implement it yourself
# tomorrow morning and add a QuantLib parity test (ql.ActualActual(ql.ActualActual.ISMA)).
