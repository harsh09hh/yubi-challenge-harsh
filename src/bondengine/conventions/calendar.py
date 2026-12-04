"""Business-day calendars and date-roll conventions.

Calendars are only used when a term sheet is compiled (not on the pricing hot
path), so plain ``datetime.date`` code is fine here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

CALENDAR_DIR = Path(__file__).resolve().parents[3] / "data" / "calendars"

ROLL_CONVENTIONS = ("Unadjusted", "Following", "ModifiedFollowing", "Preceding")


@dataclass(frozen=True)
class Calendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays


def _step(cal: Calendar, d: date, direction: int) -> date:
    while not cal.is_business_day(d):
        d += timedelta(days=direction)
    return d


def adjust(d: date, convention: str, cal: Calendar) -> date:
    if convention == "Unadjusted":
        return d
    if convention == "Following":
        return _step(cal, d, +1)
    if convention == "Preceding":
        return _step(cal, d, -1)
    if convention == "ModifiedFollowing":
        f = _step(cal, d, +1)
        return f if f.month == d.month else _step(cal, d, -1)
    raise ValueError(f"unknown roll convention {convention!r}; supported: {ROLL_CONVENTIONS}")


@lru_cache(maxsize=None)
def load(name: str) -> Calendar:
    """WEEKENDS_ONLY is built in; anything else is data/calendars/<name>.json:
    either a JSON list of ISO dates, or an object whose "holidays" key holds
    that list (other keys record the source; see IN_NSE.json). Saturdays and
    Sundays are always non-business days. Years the file does not cover fall
    back to weekends only."""
    if name == "WEEKENDS_ONLY":
        return Calendar(name)
    path = CALENDAR_DIR / f"{name}.json"
    if not path.exists():
        raise ValueError(f"unknown calendar {name!r} (looked for {path})")
    raw = json.loads(path.read_text(encoding="utf-8"))
    dates = raw["holidays"] if isinstance(raw, dict) else raw
    days = frozenset(date.fromisoformat(s) for s in dates)
    return Calendar(name, days)
