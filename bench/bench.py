"""Throughput / latency benchmark. Writes results/benchmarks.json.

    uv run python bench/bench.py --sizes 1000,10000,20000,100000 --ticks 20

The 100,000-bond book needs about 1.6 GB of RAM (compiled bonds plus the
flattened book), so the default Docker run stops at 20,000.

For each book size:
  * compile cost per term sheet (paid once per bond, then cached)
  * BondBook construction (flattening the compiled bonds, once per book)
  * cold tick: the first tick at a new settlement date, which also builds the
    date's cached state (tradable bonds, future flows, discount times, accrued)
  * warm tick: later ticks on the same date, where only yields change
For the headline size (default 20,000 bonds) it also measures the scalar
reference pricer and the largest |batch - scalar| difference on a sample.
"""

import argparse
import json
import os
import platform
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from bondengine import pricing
from bondengine.book import BondBook
from bondengine.compile import compile_bond
from bondengine.termsheet import TermSheet

ROOT = Path(__file__).resolve().parents[1]
SETTLE = date(2026, 12, 7)


def random_book(n: int, rng: np.random.Generator) -> list[TermSheet]:
    out = []
    for i in range(n):
        issue = SETTLE - timedelta(days=int(rng.integers(1, 15 * 365)))
        mat = SETTLE + timedelta(days=int(rng.integers(30, 30 * 365)))
        out.append(TermSheet(
            id=f"B{i}", issue_date=issue, maturity_date=mat,
            coupon_rate=round(float(rng.uniform(0.04, 0.12)), 4),
            frequency=int(rng.choice([1, 2, 4])),
            day_count=str(rng.choice(["30/360", "ACT/365F", "ACT/360", "30E/360"])),
        ))
    return out


def pct(a, q):
    return float(np.percentile(a, q))


def timed(f):
    t = time.perf_counter()
    out = f()
    return out, time.perf_counter() - t


def measure(n: int, ticks: int, rng: np.random.Generator, headline: bool, scalar_sample: int) -> dict:
    sheets = random_book(n, rng)
    compile_bond.cache_clear()  # time real compiles, not cache hits
    bonds, compile_s = timed(lambda: [compile_bond(ts) for ts in sheets])
    del sheets  # only the compiled bonds are needed from here on
    book, build_s = timed(lambda: BondBook(bonds))
    ys = rng.uniform(0.05, 0.10, n)

    # cold: first tick at a new settlement date (median over 5 dates)
    cold = [timed(lambda d=d: book.dirty_prices(SETTLE + timedelta(days=d), ys))[1] for d in (5, 4, 3, 2, 1)]
    book.dirty_prices(SETTLE, ys)  # first tick of the measured date
    warm = []
    for _ in range(ticks):
        y_tick = ys + rng.normal(0, 0.0005, n)
        warm.append(timed(lambda: book.dirty_prices(SETTLE, y_tick))[1])
    state = book._settlement(SETTLE)
    row = {
        "bonds": n, "cash_flows": int(len(book.pay)), "future_cash_flows": int(len(state.amt)),
        "compile_s": round(compile_s, 3), "compile_per_bond_us": round(1e6 * compile_s / n, 1),
        "book_build_s": round(build_s, 3),
        "cold_tick_ms": round(1e3 * float(np.median(cold)), 3),
        "warm_tick_ms": {"p50": round(1e3 * pct(warm, 50), 3), "p99": round(1e3 * pct(warm, 99), 3)},
        "warm_ns_per_future_flow": round(1e9 * pct(warm, 50) / len(state.amt), 2),
        "bonds_per_second": round(n / pct(warm, 50)),
    }
    if headline:
        sample = bonds[:scalar_sample]
        lat = [timed(lambda b=b, y=y: pricing.dirty_price(b, SETTLE, y))[1] for b, y in zip(sample, ys)]
        batch = book.dirty_prices(SETTLE, ys)
        row["scalar_lat"] = lat
        row["max_abs_diff"] = max(abs(batch[i] - pricing.dirty_price(b, SETTLE, ys[i])) for i, b in enumerate(sample))
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1000,10000,20000,100000",
                    help="comma-separated book sizes")
    ap.add_argument("--headline", type=int, default=20_000,
                    help="size reported at the top level (must be one of --sizes)")
    ap.add_argument("--ticks", type=int, default=30)
    ap.add_argument("--scalar-sample", type=int, default=2_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",")]
    headline = args.headline if args.headline in sizes else sizes[0]

    rows = [measure(n, args.ticks, np.random.default_rng([args.seed, n]), n == headline, args.scalar_sample)
            for n in sizes]
    h = next(r for r in rows if r["bonds"] == headline)
    lat, max_diff = h.pop("scalar_lat"), h.pop("max_abs_diff")
    scalar_per_bond = float(np.mean(lat))
    out = {
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.machine(), "cpus": os.cpu_count(), "platform": platform.platform(),
            "threads": "single process, single thread",
        },
        "workload": {"bonds": headline, "cash_flows": h["cash_flows"], "future_cash_flows": h["future_cash_flows"],
                     "ticks": args.ticks, "seed": args.seed, "settlement": SETTLE.isoformat()},
        "compile": {"total_s": h["compile_s"], "per_bond_us": h["compile_per_bond_us"]},
        "scalar_reference_per_bond_us": {"p50": round(1e6 * pct(lat, 50), 2), "p99": round(1e6 * pct(lat, 99), 2)},
        "batch_per_tick_ms": h["warm_tick_ms"],
        "batch_cold_tick_ms": h["cold_tick_ms"],
        "batch_bonds_per_second": h["bonds_per_second"],
        "speedup_vs_scalar": round(scalar_per_bond / (h["warm_tick_ms"]["p50"] / 1e3 / headline), 1),
        "max_abs_diff_batch_vs_scalar": float(max_diff),
        "scaling": rows,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "benchmarks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if max_diff < 1e-9 else 1


if __name__ == "__main__":
    sys.exit(main())
