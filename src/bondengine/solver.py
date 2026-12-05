"""Yield and z-spread from price.

Newton's method first (quadratic convergence, analytic derivative). Price is
strictly decreasing and convex in yield (and in z-spread), so Newton is usually
safe, but it can overshoot below -f (where (1 + y/f) <= 0) for deep-discount or
very short bonds. When that happens, or it fails to converge, fall back to
Brent on a bracket that is guaranteed to contain the root.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import brentq

from . import curve as zc
from .compile import CompiledBond
from .pricing import accrued, future_flows

TOL = 1e-12
MAX_NEWTON = 50
# exp() overflows past ~709. The spread bracket stops before the discount
# exponent -(z + s) * t, with |z| <= 1, can pass this (e^600 ~ 1e260 leaves room
# for any face value).
MAX_EXPONENT = 600.0


class YieldSolveError(ValueError):
    pass


class SpreadSolveError(ValueError):
    pass


def _newton(g: Callable[[float], float], dg: Callable[[float], float], x: float,
            valid: Callable[[float], bool]) -> float | None:
    """Newton from x; None if it leaves the valid domain or does not converge."""
    for _ in range(MAX_NEWTON):
        if not valid(x):
            return None
        step = g(x) / dg(x)
        x -= step
        if abs(step) < TOL:
            return x if valid(x) else None
    return None


def _brent(g: Callable[[float], float], lo: float, hi: float) -> float:
    return float(brentq(g, lo, hi, xtol=TOL, rtol=4 * np.finfo(float).eps, maxiter=500))


def yield_from_dirty(bond: CompiledBond, settle, target_dirty: float, guess: float | None = None) -> float:
    if not np.isfinite(target_dirty) or target_dirty <= 0:
        raise YieldSolveError(f"{bond.id}: dirty price must be positive, got {target_dirty}")
    f = bond.frequency
    cf, t = future_flows(bond, settle)
    scale = 100.0 / bond.face

    def g(y: float) -> float:
        return float(np.sum(cf * (1 + y / f) ** (-f * t))) * scale - target_dirty

    def dg(y: float) -> float:
        base = 1 + y / f
        return float(-np.sum(t * cf * base ** (-f * t)) / base) * scale

    y = _newton(g, dg, bond.coupon_rate if guess is None else guess,
                lambda y: bool(np.isfinite(y)) and 1 + y / f > 0)
    if y is not None:
        return y

    # Fallback: bracket. g is decreasing; g(lo) > 0 for any sane price at
    # y = -99% per period, so expand hi until g(hi) < 0.
    lo = -0.99 * f
    hi = 1.0
    while g(hi) > 0:
        hi *= 2
        if hi > 1e6:
            raise YieldSolveError(f"{bond.id}: no yield reproduces dirty price {target_dirty}")
    if g(lo) < 0:
        raise YieldSolveError(f"{bond.id}: price {target_dirty} exceeds the maximum attainable")
    return _brent(g, lo, hi)


def yield_from_clean(bond: CompiledBond, settle, clean: float) -> float:
    return yield_from_dirty(bond, settle, clean + accrued(bond, settle))


def z_spread_from_dirty(bond: CompiledBond, curve: zc.ZeroCurve, settle, target_dirty: float,
                        guess: float = 0.0) -> float:
    """The constant s added to every continuously compounded zero rate that makes the
    curve price (curve.dirty_price) equal target_dirty (per 100 of original face)."""
    if not np.isfinite(target_dirty) or target_dirty <= 0:
        raise SpreadSolveError(f"{bond.id}: dirty price must be positive, got {target_dirty}")
    cf, t, z = zc.flows(bond, curve, settle)
    scale = 100.0 / bond.face

    def g(s: float) -> float:
        return float(np.sum(cf * np.exp(-(z + s) * t))) * scale - target_dirty

    def dg(s: float) -> float:
        return -float(np.sum(t * cf * np.exp(-(z + s) * t))) * scale

    # A wild Newton step can overflow exp(); that iterate is then not finite
    # and the bracket below takes over, so the warning carries no information.
    with np.errstate(over="ignore", invalid="ignore"):
        s = _newton(g, dg, guess, lambda s: bool(np.isfinite(s)))
    if s is not None:
        return s

    # Fallback: bracket. g decreases from +inf (s -> -inf) to -target (s -> +inf).
    hi = 1.0
    while g(hi) > 0:
        hi *= 2
        if hi > 1e6:
            raise SpreadSolveError(f"{bond.id}: no z-spread reproduces dirty price {target_dirty}")
    lo = -1.0
    while g(lo) < 0:
        lo *= 2
        if (1.0 - lo) * t[-1] > MAX_EXPONENT:
            raise SpreadSolveError(f"{bond.id}: price {target_dirty} exceeds what any z-spread attains")
    return _brent(g, lo, hi)
