"""Term sheet: the static, contractual description of a bond.

Validated strictly at the boundary (extra fields rejected, impossible dates
rejected) so nothing downstream has to defend against bad input.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .conventions import daycount
from .conventions.calendar import ROLL_CONVENTIONS

Roll = Literal["Unadjusted", "Following", "ModifiedFollowing", "Preceding"]
assert set(Roll.__args__) == set(ROLL_CONVENTIONS)

# Market convention presets. A preset only fills fields the term sheet leaves
# out; anything stated explicitly wins.
MARKET_CONVENTIONS: dict[str, dict[str, Any]] = {
    # SEBI Master Circular SEBI/HO/DDHS/PoD1/P/CIR/2023/119, Chapter III
    # (from CIR/IMD/DF-1/122/2016): Actual/Actual with the leap-year rule
    # (see daycount.ActualActualSEBI); coupon due on a holiday is paid the next
    # working day, amount unchanged; redemption due on a holiday is paid the
    # previous working day (its Table 1 still pays the full last coupon);
    # payments only on days the Mumbai money market works (IN_NSE holds NSE
    # debt-segment holidays, which match CCIL's money-market list).
    "SEBI_CORPORATE": {
        "day_count": "ACT/ACT SEBI",
        "calendar": "IN_NSE",
        "coupon_roll": "Following",
        "redemption_roll": "Preceding",
    },
    # RBI, "Government Securities Market in India - A Primer"
    # (https://www.rbi.org.in/commonman/english/scripts/FAQs.aspx?Id=711):
    # "In India day count convention for G-Secs is 30/360"; coupons half-yearly.
    "RBI_GSEC": {
        "day_count": "30/360",
        "frequency": 2,
    },
}


class TermSheet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    market_convention: Literal["SEBI_CORPORATE", "RBI_GSEC"] | None = None
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(ge=0.0, lt=1.0, description="annual rate, 0.0725 = 7.25%")
    frequency: Literal[1, 2, 4, 12] = 2
    face_value: float = Field(default=100.0, gt=0)
    day_count: str = "30/360"
    calendar: str = "WEEKENDS_ONLY"
    # Coupon and redemption roll separately: SEBI rules roll coupons forward
    # but redemption backward when the date is a holiday. Rolls move the
    # payment date only; coupon amounts always run to the scheduled dates.
    coupon_roll: Roll = "Unadjusted"
    redemption_roll: Roll = "Unadjusted"
    end_of_month: bool = False

    @model_validator(mode="before")
    @classmethod
    def _apply_market_convention(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("market_convention") in MARKET_CONVENTIONS:
            data = {**MARKET_CONVENTIONS[data["market_convention"]], **data}
        return data  # an unknown preset name is rejected by the Literal above

    @field_validator("day_count")
    @classmethod
    def _known_day_count(cls, v: str) -> str:
        daycount.get(v)  # raises with the list of supported conventions
        return v

    @model_validator(mode="after")
    def _dates(self) -> "TermSheet":
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        return self
