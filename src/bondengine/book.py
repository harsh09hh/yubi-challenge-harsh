"""Vectorised batch engine: price a whole book of bonds in one pass.

All compiled bonds are flattened into contiguous arrays (cash flows of bond b
live in [offsets[b], offsets[b+1])). Work is split by what it depends on:

  Settlement date only (built on the first tick of a date, then cached):
    1. which bonds are tradable, and the flows each has left   (np.add.reduceat)
    2. time to next payment per bond, per day-count group
    3. the future flows of tradable bonds, compacted into one array, with
       their discount times t; accrued interest
  Every tick (only yields change within a day):
    4. one rate per bond, r = -f * log(1 + y/f)
    5. discount every future flow at once: amount * exp(r * t)
    6. sum flows back per bond                                 (np.add.reduceat)
       (risk() also sums t * PV and t * (f t + 1) / f * PV the same way, for
       duration, convexity and DV01: the scalar pricer's formulas, per segment)

exp(r * t) equals the scalar pricer's (1 + y/f) ** (-f * t) mathematically; it
takes the log of the same rounded base, so the two agree to ~1e-15 relative,
and costs one log per bond plus one exp per flow instead of a power per flow.
(log1p(y/f) would be closer to exact arithmetic but drift from the oracle by
up to f*t ulps.)

No Python loop runs per bond or per cash flow; the only loop is over day-count
groups (a handful), and only when the settlement date changes. ACT/ACT ICMA and
ACT/ACT SEBI also need each date's reference period: settlement's is the one
holding the current accrual period, the next payment's is precomputed at
compile time, so even those groups need no per-bond search. Results must match
pricing.py (the scalar oracle); tests/test_book.py enforces that.

Bonds that are not tradable at the settlement date (not yet issued, or fully
repaid) get NaN instead of raising, so one bad bond never blocks a batch.
The cache holds one settlement date; a book is immutable, so it never goes
stale. Concurrent use from threads is safe (worst case, a state is built twice).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .compile import CompiledBond
from .conventions import daycount


def _frozen(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class BookRisk:
    """Per-bond results of BondBook.risk, same meaning as pricing.Risk; NaN where the
    bond is not tradable or the yield is invalid (1 + y/f <= 0)."""

    dirty: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray


@dataclass(frozen=True)
class _Settlement:
    """Everything a tick needs that depends only on the settlement date."""

    date: np.datetime64
    bonds: np.ndarray  # indices of tradable bonds
    seg: np.ndarray  # where each tradable bond's flows start in amt / t (each has >= 1)
    owner: np.ndarray  # position in `bonds` of each flow in amt / t
    freq: np.ndarray  # coupon frequency per tradable bond
    face: np.ndarray  # original face per tradable bond
    amt: np.ndarray  # future cash flows of tradable bonds, bond by bond
    t: np.ndarray  # their discount times in years
    accrued: np.ndarray  # % of original face per bond, NaN if not tradable


class BondBook:
    def __init__(self, bonds: Sequence[CompiledBond]):
        if not bonds:
            raise ValueError("empty book")
        self.bonds = list(bonds)
        self.ids = [b.id for b in bonds]
        self.n = n = len(bonds)

        counts = np.array([len(b.pay_dates) for b in bonds])
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        self.pay = np.concatenate([b.pay_dates for b in bonds])
        self.amt = np.concatenate([b.amounts for b in bonds])
        self.cum = np.concatenate([b.cum_yf for b in bonds])

        acc_counts = np.array([len(b.accrual_start) for b in bonds])
        self.acc_offsets = np.concatenate([[0], np.cumsum(acc_counts)])
        self.acc_start = np.concatenate([b.accrual_start for b in bonds])
        self.acc_end = np.concatenate([b.accrual_end for b in bonds])
        # Reference periods (coupon periods or coupon years) have their own
        # layout; acc_ref / pay_ref are the global index of the reference
        # period holding each accrual period / payment date.
        ref_counts = np.array([len(b.ref_start) for b in bonds])
        ref_offsets = np.concatenate([[0], np.cumsum(ref_counts)])
        self.ref_start = np.concatenate([b.ref_start for b in bonds])
        self.ref_end = np.concatenate([b.ref_end for b in bonds])
        acc_owner = np.repeat(np.arange(n), acc_counts)
        self.acc_ref = ref_offsets[acc_owner] + np.concatenate([b.acc_ref_index for b in bonds])
        owner = np.repeat(np.arange(n), counts)  # bond of each flow (construction only)
        self.pay_ref = ref_offsets[owner] + np.concatenate([b.pay_ref_index for b in bonds])
        self.ref_freq = np.array([b.ref_frequency for b in bonds], dtype=float)

        # outstanding fraction of original face in each accrual period (1.0 for bullets)
        self.acc_factor = np.concatenate([b.notional / b.face for b in bonds])

        self.freq = np.array([b.frequency for b in bonds], dtype=float)
        self.face = np.array([b.face for b in bonds])
        self.rate = np.array([b.coupon_rate for b in bonds])
        self.issue = self.acc_start[self.acc_offsets[:-1]]
        # Last day of life is the earlier of the scheduled maturity date and the
        # final payment (a Following roll can pay after the scheduled date).
        self.maturity = np.minimum(self.pay[self.offsets[1:] - 1], self.acc_end[self.acc_offsets[1:] - 1])

        groups: dict[str, list[int]] = {}
        for i, b in enumerate(bonds):
            groups.setdefault(b.day_count, []).append(i)
        self.dc_groups = {k: (daycount.get(k), np.array(v)) for k, v in groups.items()}
        self._cached: _Settlement | None = None

    def _current_period(self, s: np.datetime64, ok: np.ndarray) -> np.ndarray:
        """Global index of the accrual period containing s, per bond."""
        done = np.add.reduceat((self.acc_end <= s).astype(np.int64), self.acc_offsets[:-1])
        return np.where(ok, self.acc_offsets[:-1] + done, self.acc_offsets[:-1])

    def _by_reference(self, idx, d1, i1, d2, i2) -> np.ndarray:
        """Reference-period year fraction d1 -> d2 for bonds idx (ACT/ACT ICMA / SEBI),
        with the global reference period index of each date already known."""
        return daycount.ActualActualICMA.year_fraction_at(
            d1, i1, d2, i2, self.ref_start, self.ref_end, self.ref_freq[idx]
        )

    def tradable(self, settle) -> np.ndarray:
        s = np.datetime64(settle, "D")
        return (s >= self.issue) & (s < self.maturity)

    def _settlement(self, settle) -> _Settlement:
        s = np.datetime64(settle, "D")
        cached = self._cached
        if cached is not None and cached.date == s:
            return cached
        state = self._build_settlement(s)
        self._cached = state
        return state

    def _build_settlement(self, s: np.datetime64) -> _Settlement:
        ok = self.tradable(s)
        paid = np.add.reduceat((self.pay <= s).astype(np.int64), self.offsets[:-1])
        first = self.offsets[:-1] + paid
        first_safe = np.where(ok, first, self.offsets[:-1])

        # time to next payment = (period start -> next pay) - (period start -> settle);
        # see pricing.first_period_time for why this is not simply yf(settle, next pay).
        # The second term is also the accrued year fraction.
        # yf(start, s), not -yf(s, start): 30/360 variants are not antisymmetric.
        k = self._current_period(s, ok)
        start = self.acc_start[k]
        next_pay = self.pay[first_safe]
        t0 = np.empty(self.n)
        acc_yf = np.empty(self.n)
        for dc, idx in self.dc_groups.values():
            if dc.needs_reference_periods:
                # s and the period start lie in the reference period holding
                # accrual period k; the next payment's was located at compile time.
                ki, ri = self.acc_ref[k[idx]], self.pay_ref[first_safe[idx]]
                acc_yf[idx] = self._by_reference(idx, start[idx], ki, s, ki)
                t0[idx] = self._by_reference(idx, start[idx], ki, next_pay[idx], ri) - acc_yf[idx]
            else:
                acc_yf[idx] = dc.year_fraction(start[idx], s)
                t0[idx] = dc.year_fraction(start[idx], next_pay[idx]) - acc_yf[idx]
        acc = np.where(s > start, self.rate * acc_yf * 100.0 * self.acc_factor[k], 0.0)  # % of original face

        # Compact: keep only the future flows of tradable bonds, bond by bond.
        bonds = np.flatnonzero(ok)
        fb = first[bonds]
        counts = self.offsets[bonds + 1] - fb
        seg = np.zeros(len(bonds), dtype=np.int64)
        np.cumsum(counts[:-1], out=seg[1:])
        rep = np.repeat(np.arange(len(bonds)), counts)  # position in `bonds` of each kept flow
        flow = np.arange(int(counts.sum())) + (fb - seg)[rep]  # global flow index
        t = t0[bonds][rep] + (self.cum[flow] - self.cum[fb][rep])
        return _Settlement(
            date=s, bonds=_frozen(bonds), seg=_frozen(seg), owner=_frozen(rep),
            freq=_frozen(self.freq[bonds]), face=_frozen(self.face[bonds]),
            amt=_frozen(self.amt[flow]), t=_frozen(t), accrued=_frozen(np.where(ok, acc, np.nan)),
        )

    def _discount(self, st: _Settlement, yields) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(1 + y/f) and whether it is > 0, per tradable bond; PV of every future flow."""
        y = np.broadcast_to(np.asarray(yields, dtype=float), (self.n,))
        base = 1 + y[st.bonds] / st.freq
        good = base > 0
        rate = -st.freq * np.log(np.where(good, base, 1.0))  # one log per bond
        # pv = amt * exp(rate * t), in place in one per-flow buffer
        pv = rate[st.owner]
        pv *= st.t
        np.exp(pv, out=pv)  # one exp per flow
        pv *= st.amt
        return base, good, pv

    def dirty_prices(self, settle, yields) -> np.ndarray:
        st = self._settlement(settle)
        out = np.full(self.n, np.nan)
        if len(st.bonds) == 0:
            return out
        _, good, pv = self._discount(st, yields)
        dirty = np.add.reduceat(pv, st.seg) * 100.0 / st.face
        out[st.bonds] = np.where(good, dirty, np.nan)
        return out

    def risk(self, settle, yields) -> BookRisk:
        """pricing.risk for every bond at once: the same analytic formulas, with each
        sum over a bond's flows done as a segmented sum."""
        st = self._settlement(settle)
        cols = {k: np.full(self.n, np.nan) for k in BookRisk.__dataclass_fields__}
        if len(st.bonds) == 0:
            return BookRisk(**cols)
        base, good, pv = self._discount(st, yields)
        f, t = st.freq[st.owner], st.t
        # A bond with an invalid yield (base <= 0) or a price that underflows to 0
        # divides by zero here; its entries are NaN either way, so no warning.
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.add.reduceat(pv, st.seg)
            tpv = np.add.reduceat(t * pv, st.seg)
            dp = -tpv / base  # dP/dy
            d2p = np.add.reduceat(t * (f * t + 1) / f * pv, st.seg) / base**2  # d2P/dy2
            for k, v in (("dirty", p * 100.0 / st.face), ("macaulay_duration", tpv / p),
                         ("modified_duration", -dp / p), ("convexity", d2p / p),
                         ("dv01", -dp * 1e-4 * 100.0 / st.face)):
                cols[k][st.bonds] = np.where(good, v, np.nan)
        return BookRisk(**cols)

    def accrued(self, settle) -> np.ndarray:
        return self._settlement(settle).accrued.copy()

    def clean_prices(self, settle, yields) -> np.ndarray:
        return self.dirty_prices(settle, yields) - self.accrued(settle)
