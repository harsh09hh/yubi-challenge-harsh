"""Term sheet: the static, contractual description of a bond.

Validated strictly at the boundary (extra fields rejected, impossible dates
rejected) so nothing downstream has to defend against bad input.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .conventions import daycount
from .conventions.calendar import ROLL_CONVENTIONS

Roll = Literal["Unadjusted", "Following", "ModifiedFollowing", "Preceding"]
assert set(Roll.__args__) == set(ROLL_CONVENTIONS)


class TermSheet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(ge=0.0, lt=1.0, description="annual rate, 0.0725 = 7.25%")
    frequency: Literal[1, 2, 4, 12] = 2
    face_value: float = Field(default=100.0, gt=0)
    day_count: str = "30/360"
    calendar: str = "WEEKENDS_ONLY"
    # Coupon and redemption roll separately: SEBI rules roll coupons forward
    # but redemption backward when the date is a holiday.
    coupon_roll: Roll = "Unadjusted"
    redemption_roll: Roll = "Unadjusted"
    end_of_month: bool = False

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
