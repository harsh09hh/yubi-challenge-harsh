"""Vectorised batch engine: price a whole book of bonds in one pass.

All compiled bonds are flattened into contiguous arrays (cash flows of bond b
live in [offsets[b], offsets[b+1])). Pricing a market tick is then:

  1. count flows already paid per bond        (np.add.reduceat)
  2. time to next payment per bond, per day-count group
  3. discount every flow at once               (array power)
  4. sum flows back per bond                   (np.bincount)

No Python loop runs per bond or per cash flow; the only loop is over day-count
groups (a handful). ACT/ACT ICMA and ACT/ACT SEBI also need each date's
reference period: settlement's is the one holding the current accrual
period, the next payment's is precomputed at compile time, so even those
groups need no per-bond search. Results must match pricing.py (the scalar oracle) to 1e-12;
tests/test_book.py enforces that.

Bonds that are not tradable at the settlement date (not yet issued, or fully
repaid) get NaN instead of raising, so one bad bond never blocks a batch.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .compile import CompiledBond
from .conventions import daycount


class BondBook:
    def __init__(self, bonds: Sequence[CompiledBond]):
        if not bonds:
            raise ValueError("empty book")
        self.bonds = list(bonds)
        self.ids = [b.id for b in bonds]
        self.n = n = len(bonds)

        counts = np.array([len(b.pay_dates) for b in bonds])
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        self.owner = np.repeat(np.arange(n), counts)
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
        self.pay_ref = ref_offsets[self.owner] + np.concatenate([b.pay_ref_index for b in bonds])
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

    def dirty_prices(self, settle, yields) -> np.ndarray:
        s = np.datetime64(settle, "D")
        y = np.broadcast_to(np.asarray(yields, dtype=float), (self.n,))
        ok = self.tradable(s) & (1 + y / self.freq > 0)

        paid = np.add.reduceat((self.pay <= s).astype(np.int64), self.offsets[:-1])
        first = self.offsets[:-1] + paid
        first_safe = np.where(ok, first, self.offsets[:-1])

        # time to next payment = (period start -> next pay) - (period start -> settle);
        # see pricing.first_period_time for why this is not simply yf(settle, next pay).
        k = self._current_period(s, ok)
        start = self.acc_start[k]
        next_pay = self.pay[first_safe]
        t0 = np.empty(self.n)
        for dc, idx in self.dc_groups.values():
            if dc.needs_reference_periods:
                # s and the period start lie in the reference period holding
                # accrual period k; the next payment's was located at compile time.
                ki, ri = self.acc_ref[k[idx]], self.pay_ref[first_safe[idx]]
                t0[idx] = (self._by_reference(idx, start[idx], ki, next_pay[idx], ri)
                           - self._by_reference(idx, start[idx], ki, s, ki))
            else:
                t0[idx] = dc.year_fraction(start[idx], next_pay[idx]) - dc.year_fraction(start[idx], s)
        own = self.owner
        t = t0[own] + (self.cum - self.cum[first_safe][own])
        future = np.arange(len(self.pay)) >= first[own]
        f = self.freq[own]
        base = np.where(ok[own], 1 + y[own] / f, 1.0)
        pv = np.where(future, self.amt * base ** (-f * t), 0.0)

        dirty = np.bincount(own, weights=pv, minlength=self.n) * 100.0 / self.face
        return np.where(ok, dirty, np.nan)

    def accrued(self, settle) -> np.ndarray:
        s = np.datetime64(settle, "D")
        ok = self.tradable(s)
        k = self._current_period(s, ok)
        start = self.acc_start[k]
        # yf(start, s), not -yf(s, start): 30/360 variants are not antisymmetric.
        yf = np.empty(self.n)
        for dc, idx in self.dc_groups.values():
            if dc.needs_reference_periods:
                ki = self.acc_ref[k[idx]]
                yf[idx] = self._by_reference(idx, start[idx], ki, s, ki)
            else:
                yf[idx] = dc.year_fraction(start[idx], s)
        acc = np.where(s > start, self.rate * yf * 100.0 * self.acc_factor[k], 0.0)  # % of original face
        return np.where(ok, acc, np.nan)

    def clean_prices(self, settle, yields) -> np.ndarray:
        return self.dirty_prices(settle, yields) - self.accrued(settle)
