"""Pricing off a zero curve: dirty price, z-spread inputs, key-rate durations.

Market data may carry a zero curve (market.json, "curve"):

    {"tenors_years": [0.5, 1, 2, ...], "zero_rates": [0.0555, 0.057, ...], "compounding": "continuous"}

Zero rates are continuously compounded decimals. Between tenors the zero rate
is linear in time; before the first tenor and after the last it stays flat.

A cash flow paid on date d is discounted with

    DF(d) = exp(-(z(t) + s) * t),   t = (d - settlement) / 365   (ACT/365F)

t is ACT/365F from settlement whatever the bond's own day count: the curve is
market data with its own time axis, shared by every bond priced off it. The
bond's day count still sets coupon amounts and accrued interest (compile step).
d is the actual payment date, after any holiday roll, since that is when the
cash arrives. s is the z-spread: one constant added to every continuously
compounded zero rate (solver.z_spread_from_dirty finds the s that reproduces a
market price).

Key-rate durations (Ho, 1992): for each key tenor T_k (0.5y ... 30y), bump the
zero curve by 1bp at T_k, falling linearly to 0 at the neighbouring key tenors
(the first key's bump stays 1bp below it, the last key's above it), reprice the
bond both ways, and take

    KRD_k = (P(-1bp) - P(+1bp)) / (2 * P * 1bp)

The nine bump shapes add up to exactly 1bp at every time t, so the key-rate
durations add up to the effective duration of a parallel 1bp shift, up to the
O(bp^2) error of central differences.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .compile import CompiledBond
from .pricing import check_settlement, next_payment

KEY_TENORS = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 30.0])
BUMP = 1e-4  # 1bp
DAYS_PER_YEAR = 365.0  # ACT/365F


class ZeroCurve(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenors_years: tuple[float, ...] = Field(min_length=1)
    zero_rates: tuple[float, ...] = Field(min_length=1)
    compounding: Literal["continuous"]

    @model_validator(mode="after")
    def _check(self) -> "ZeroCurve":
        t, r = np.array(self.tenors_years), np.array(self.zero_rates)
        if len(t) != len(r):
            raise ValueError(f"{len(t)} tenors_years but {len(r)} zero_rates")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
            raise ValueError("tenors and zero rates must be finite numbers")
        if t[0] < 0 or np.any(np.diff(t) <= 0):
            raise ValueError("tenors_years must be >= 0 and strictly increasing")
        if np.any(np.abs(r) > 1):
            raise ValueError("zero rates are decimals (0.065 = 6.5%); got one beyond +-100%")
        return self

    def zero_rate(self, t: np.ndarray) -> np.ndarray:
        """Linear in t between tenors, flat outside them (np.interp clamps)."""
        return np.interp(t, self.tenors_years, self.zero_rates)


def flows(bond: CompiledBond, curve: ZeroCurve, settle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cash flows the buyer receives (after settlement, and not ex), their curve times
    (years) and zero rates."""
    s = check_settlement(bond, settle)
    i, ex = next_payment(bond, s)
    i += int(ex)
    t = (bond.pay_dates[i:] - s).astype(np.int64) / DAYS_PER_YEAR
    return bond.amounts[i:], t, curve.zero_rate(t)


def _price(cf: np.ndarray, t: np.ndarray, z: np.ndarray, shift) -> np.ndarray:
    """Sum of cf * exp(-(z + shift) * t) over the last axis, in currency.
    shift is the z-spread plus any bump: a scalar, or one row per bumped curve."""
    return np.sum(cf * np.exp(-(z + shift) * t), axis=-1)


def dirty_price(bond: CompiledBond, curve: ZeroCurve, settle, spread: float = 0.0) -> float:
    """Dirty price per 100 of original face, discounting off the curve plus a z-spread."""
    cf, t, z = flows(bond, curve, settle)
    return float(_price(cf, t, z, spread)) * 100.0 / bond.face


def key_rate_weights(t: np.ndarray) -> np.ndarray:
    """w[k, j]: share of the 1bp bump at key tenor k felt at time t[j].

    Interpolating the k-th unit vector over the key tenors gives exactly the
    triangle (flat beyond the end keys), and the rows sum to 1 at every t.
    """
    return np.array([np.interp(t, KEY_TENORS, e) for e in np.eye(len(KEY_TENORS))])


def _bump_durations(cf, t, z, spread: float, shapes: np.ndarray) -> np.ndarray:
    """Duration for each bump shape (rows): reprice with the curve shifted by
    -1bp and +1bp times the shape, central difference."""
    base = _price(cf, t, z, spread)
    down = _price(cf, t, z, spread - BUMP * shapes)
    up = _price(cf, t, z, spread + BUMP * shapes)
    return (down - up) / (2.0 * BUMP * base)


def key_rate_durations(bond: CompiledBond, curve: ZeroCurve, settle, spread: float = 0.0) -> np.ndarray:
    """One duration per KEY_TENORS entry, in years."""
    cf, t, z = flows(bond, curve, settle)
    return _bump_durations(cf, t, z, spread, key_rate_weights(t))


def effective_duration(bond: CompiledBond, curve: ZeroCurve, settle, spread: float = 0.0) -> float:
    """Duration under a parallel 1bp shift of the whole curve, by the same bump-and-reprice."""
    cf, t, z = flows(bond, curve, settle)
    return float(_bump_durations(cf, t, z, spread, np.ones((1, len(t))))[0])


__all__ = [
    "BUMP", "KEY_TENORS", "ZeroCurve", "dirty_price", "effective_duration", "flows",
    "key_rate_durations", "key_rate_weights",
]
