"""Throughput / latency benchmark. Writes results/benchmarks.json.

    uv run python bench/bench.py --bonds 20000 --ticks 30

Measures:
  * compile cost per term sheet (paid once per bond, cached)
  * scalar reference pricer latency per bond (p50 / p99)
  * batch engine latency per market tick for the whole book, and bonds/second
  * max |batch - scalar| on a sample, to show the speed-up costs no accuracy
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bonds", type=int, default=20_000)
    ap.add_argument("--ticks", type=int, default=30)
    ap.add_argument("--scalar-sample", type=int, default=2_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    sheets = random_book(args.bonds, rng)
    t = time.perf_counter()
    bonds = [compile_bond(ts) for ts in sheets]
    compile_s = time.perf_counter() - t
    book = BondBook(bonds)
    flows = len(book.pay)

    # scalar reference
    lat = []
    sample = bonds[: args.scalar_sample]
    ys = rng.uniform(0.05, 0.10, len(bonds))
    for b, y in zip(sample, ys):
        t = time.perf_counter()
        pricing.dirty_price(b, SETTLE, y)
        lat.append(time.perf_counter() - t)

    # batch: each tick = new yields for every bond
    book.dirty_prices(SETTLE, ys)  # warm-up
    tick = []
    for _ in range(args.ticks):
        y_tick = ys + rng.normal(0, 0.0005, len(bonds))
        t = time.perf_counter()
        book.dirty_prices(SETTLE, y_tick)
        tick.append(time.perf_counter() - t)

    batch = book.dirty_prices(SETTLE, ys)
    max_diff = max(abs(batch[i] - pricing.dirty_price(b, SETTLE, ys[i])) for i, b in enumerate(sample))

    scalar_per_bond = float(np.mean(lat))
    batch_per_bond = float(np.median(tick)) / len(bonds)
    out = {
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.machine(), "cpus": os.cpu_count(), "platform": platform.platform(),
            "threads": "single process, single thread",
        },
        "workload": {"bonds": len(bonds), "cash_flows": int(flows), "ticks": args.ticks, "seed": args.seed,
                     "settlement": SETTLE.isoformat()},
        "compile": {"total_s": round(compile_s, 3), "per_bond_us": round(1e6 * compile_s / len(bonds), 1)},
        "scalar_reference_per_bond_us": {"p50": round(1e6 * pct(lat, 50), 2), "p99": round(1e6 * pct(lat, 99), 2)},
        "batch_per_tick_ms": {"p50": round(1e3 * pct(tick, 50), 3), "p99": round(1e3 * pct(tick, 99), 3)},
        "batch_bonds_per_second": round(len(bonds) / pct(tick, 50)),
        "speedup_vs_scalar": round(scalar_per_bond / batch_per_bond, 1),
        "max_abs_diff_batch_vs_scalar": float(max_diff),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "benchmarks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if max_diff < 1e-9 else 1


if __name__ == "__main__":
    sys.exit(main())
