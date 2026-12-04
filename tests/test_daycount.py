from datetime import date

import numpy as np
import pytest

from bondengine.conventions import daycount
from bondengine.schedule import add_months

# Semi-annual reference periods 1999-2045. Only ACT/ACT ICMA reads them; every
# other convention ignores them, so the tests below can pass them to all.
_GRID = np.array([add_months(date(1999, 1, 15), 6 * k) for k in range(95)], dtype="datetime64[D]")
REFS = (_GRID[:-1], _GRID[1:], 2)


def yf(name, a, b):
    return float(daycount.get(name).year_fraction(np.datetime64(a), np.datetime64(b), *REFS))


@pytest.mark.parametrize(
    "name,a,b,expected",
    [
        ("ACT/365F", "2024-01-01", "2025-01-01", 366 / 365),  # leap year
        ("ACT/360", "2024-01-01", "2024-07-01", 182 / 360),
        ("30/360", "2024-01-31", "2024-03-31", 60 / 360),  # D1=31->30, so D2=31->30
        ("30/360", "2024-01-30", "2024-03-31", 60 / 360),
        ("30/360", "2024-01-15", "2024-03-31", 76 / 360),  # D1<30: D2 stays 31
        ("30/360", "2024-02-29", "2024-08-31", 182 / 360),  # Bond Basis has no Feb rule
        ("30E/360", "2024-01-15", "2024-03-31", 75 / 360),  # D2 always capped
        ("30E/360", "2024-02-28", "2024-08-31", 182 / 360),
    ],
)
def test_known_values(name, a, b, expected):
    assert yf(name, a, b) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("name", daycount.supported())
def test_zero_length_period(name):
    assert yf(name, "2026-05-31", "2026-05-31") == 0.0


@pytest.mark.parametrize("name", daycount.supported())
def test_vectorised_matches_scalar(name):
    rng = np.random.default_rng(0)
    a = np.datetime64("2000-01-01") + rng.integers(0, 10_000, 500).astype("timedelta64[D]")
    b = a + rng.integers(0, 4_000, 500).astype("timedelta64[D]")
    dc = daycount.get(name)
    vec = dc.year_fraction(a, b, *REFS)
    assert np.array_equal(vec, [dc.year_fraction(x, y, *REFS) for x, y in zip(a, b)])


def test_unknown_day_count_lists_supported():
    with pytest.raises(ValueError, match="supported"):
        daycount.get("ACT/366")
