"""Yield from price.

Newton's method first (quadratic convergence, analytic derivative). Price is
strictly decreasing and convex in yield, so Newton is usually safe, but it can
overshoot below -f (where (1 + y/f) <= 0) for deep-discount or very short
bonds. When that happens, or it fails to converge, fall back to Brent on a
bracket that is guaranteed to contain the root.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .compile import CompiledBond
from .pricing import accrued, future_flows

TOL = 1e-12
MAX_NEWTON = 50


class YieldSolveError(ValueError):
    pass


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

    y = bond.coupon_rate if guess is None else guess
    for _ in range(MAX_NEWTON):
        if 1 + y / f <= 0 or not np.isfinite(y):
            break
        step = g(y) / dg(y)
        y -= step
        if abs(step) < TOL:
            if 1 + y / f > 0:
                return y
            break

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
    return float(brentq(g, lo, hi, xtol=TOL, rtol=4 * np.finfo(float).eps, maxiter=500))


def yield_from_clean(bond: CompiledBond, settle, clean: float) -> float:
    return yield_from_dirty(bond, settle, clean + accrued(bond, settle))
