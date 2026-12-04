"""Large-scale differential test vs QuantLib. Writes results/parity.json.

    uv run python scripts/parity.py --n 50000 --seed 7
"""

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from bondengine import pricing  # noqa: E402
from bondengine.compile import compile_bond  # noqa: E402
from bondengine.termsheet import TermSheet  # noqa: E402
from parity_ql import DAY_COUNTS, icma_known_difference, ql_prices  # noqa: E402


def random_case(rng: np.random.Generator):
    issue = date(1995, 1, 1) + timedelta(days=int(rng.integers(0, 40 * 365)))
    mat = issue + timedelta(days=int(rng.integers(20, 30 * 366)))
    ts = TermSheet(
        id="P", issue_date=issue, maturity_date=mat,
        coupon_rate=float(rng.uniform(0, 0.18)), frequency=int(rng.choice([1, 2, 4, 12])),
        day_count=str(rng.choice(DAY_COUNTS)), end_of_month=bool(rng.integers(0, 2)),
    )
    settle = issue + timedelta(days=int(rng.integers(0, (mat - issue).days)))
    return ts, settle, float(rng.uniform(-0.02, 0.30))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    errs_p, errs_a, worst = [], [], None
    by_dc: dict[str, dict] = {dc: {"cases": 0, "max_abs_dirty_price_error": 0.0} for dc in DAY_COUNTS}
    known: dict[str, int] = {}
    for _ in range(args.n):
        ts, s, y = random_case(rng)
        reason = icma_known_difference(ts)
        if reason:  # documented convention difference, pinned in tests/test_icma.py
            known[reason] = known.get(reason, 0) + 1
            continue
        b = compile_bond(ts)
        qd, qa = ql_prices(ts, s, y)
        ep, ea = abs(pricing.dirty_price(b, s, y) - qd), abs(pricing.accrued(b, s) - qa)
        errs_p.append(ep)
        errs_a.append(ea)
        g = by_dc[ts.day_count]
        g["cases"] += 1
        g["max_abs_dirty_price_error"] = max(g["max_abs_dirty_price_error"], ep)
        if worst is None or ep > worst[0]:
            worst = (ep, ts.model_dump(mode="json"), s.isoformat(), y)
    out = {
        "cases": args.n, "compared": len(errs_p), "seed": args.seed, "reference": "QuantLib 1.44 BondFunctions",
        "max_abs_dirty_price_error": max(errs_p), "max_abs_accrued_error": max(errs_a),
        "p99_abs_dirty_price_error": float(np.percentile(errs_p, 99)),
        "by_day_count": by_dc,
        "not_compared_known_convention_differences": {
            "cases": known,
            "see": "ActualActualICMA docstring (src/bondengine/conventions/daycount.py), tests/test_icma.py",
        },
        "worst_case": {"error": worst[0], "term_sheet": worst[1], "settle": worst[2], "yield": worst[3]},
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "parity.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "worst_case"}, indent=2))
    return 0 if out["max_abs_dirty_price_error"] < 1e-8 else 1


if __name__ == "__main__":
    sys.exit(main())
