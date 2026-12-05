"""Term sheet: the static, contractual description of a bond.

Validated strictly at the boundary (extra fields rejected, impossible dates
rejected) so nothing downstream has to defend against bad input.
"""

from __future__ import annotations

import datetime as _dt
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .conventions import daycount
from .conventions.calendar import ROLL_CONVENTIONS
from .schedule import regular_dates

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
    # Record date: SEBI (Issue and Listing of Non-Convertible Securities)
    # Regulations, 2021, reg. 23(7), inserted by the 2024 amendment
    # (SEBI/LAD-NRO/GN/2024/190): fixed "fifteen days prior to the due date of
    # payment" of interest or principal.
    "SEBI_CORPORATE": {
        "day_count": "ACT/ACT SEBI",
        "calendar": "IN_NSE",
        "coupon_roll": "Following",
        "redemption_roll": "Preceding",
        "record_date_days": 15,
    },
    # RBI, "Government Securities Market in India - A Primer"
    # (https://www.rbi.org.in/commonman/english/scripts/FAQs.aspx?Id=711):
    # "In India day count convention for G-Secs is 30/360"; coupons half-yearly.
    "RBI_GSEC": {
        "day_count": "30/360",
        "frequency": 2,
    },
}


class Amortization(BaseModel):
    """One scheduled principal repayment, as a percentage of the ORIGINAL face value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date: _dt.date
    principal_pct: float = Field(gt=0, le=100)


# principal_pct may sum to 100 up to this much float rounding (e.g. 3 x 33.333...).
PCT_TOLERANCE = 1e-9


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
    # Principal repaid before maturity. Dates must be coupon dates (unadjusted
    # schedule) in strictly increasing order; percentages are of the original
    # face and must be positive. Whatever they leave unpaid (100 - sum) is
    # redeemed at maturity, so a list summing to less than 100 is valid and the
    # remainder is paid at maturity; a sum above 100, or 100 reached before
    # maturity, is rejected. Coupons and accrued interest run on the notional
    # outstanding; prices stay per 100 of ORIGINAL face. A repayment due before
    # maturity is paid with that date's coupon (coupon_roll); redemption_roll
    # applies to the maturity date only.
    amortization: tuple[Amortization, ...] = ()
    # Record date, in calendar days before each scheduled payment date (coupon
    # or principal). Whoever holds the bond on the record date receives the
    # payment, so a buyer settling after it does not: the bond trades
    # ex-coupon, accrued interest turns negative (the seller keeps the whole
    # coupon and owes the buyer the interest from settlement to the coupon
    # date), and the payment drops out of the price. Settling after the final
    # record date is rejected: nothing is left to receive. 0 = no record date.
    record_date_days: int = Field(default=0, ge=0)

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
        if self.amortization:
            self._check_amortization()
        if self.record_date_days:
            regular = regular_dates(self.issue_date, self.maturity_date, self.frequency, self.end_of_month)
            shortest = min((b - a).days for a, b in zip(regular, regular[1:]))
            if self.record_date_days >= shortest:
                raise ValueError(
                    f"record_date_days {self.record_date_days} must be shorter than the shortest "
                    f"coupon period ({shortest} days)"
                )
        return self

    def _check_amortization(self) -> None:
        dates = [a.date for a in self.amortization]
        if any(b <= a for a, b in zip(dates, dates[1:])):
            raise ValueError("amortization dates must be strictly increasing")
        coupon_dates = set(regular_dates(self.issue_date, self.maturity_date, self.frequency, self.end_of_month)[1:])
        for d in dates:
            if d not in coupon_dates:
                raise ValueError(f"amortization date {d} is not a coupon date of this bond (unadjusted schedule)")
        total = sum(a.principal_pct for a in self.amortization)
        if total > 100 + PCT_TOLERANCE:
            raise ValueError(f"amortization principal_pct sums to {total:g}, more than 100")
        if total >= 100 - PCT_TOLERANCE and dates[-1] < self.maturity_date:
            raise ValueError(
                f"amortization repays all principal on {dates[-1]}, before maturity_date {self.maturity_date}"
            )
