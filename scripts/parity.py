"""Large-scale differential test vs QuantLib. Writes results/parity.json.

    uv run python scripts/parity.py --n 50000 --n-amortizing 10000 --seed 7

The amortising cases come from a separate random stream, so the bullet-bond cases
(and their numbers) do not depend on how many amortising cases are run.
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
from bondengine.schedule import regular_dates  # noqa: E402
from bondengine.termsheet import TermSheet  # noqa: E402
from parity_ql import DAY_COUNTS, known_difference, ql_prices  # noqa: E402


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


def random_amortization(rng: np.random.Generator, ts: TermSheet) -> TermSheet | None:
    """Repay principal on 1-12 random coupon dates before maturity, in steps of 0.01% of face,
    leaving something for maturity (same shape as conftest.amortizing_term_sheets)."""
    coupon_dates = regular_dates(ts.issue_date, ts.maturity_date, ts.frequency, ts.end_of_month)[1:]
    early = coupon_dates[:-1]
    if not early:
        return None
    k = int(rng.integers(1, min(len(early), 12) + 1))
    picks = np.sort(rng.choice(len(early), size=k, replace=False))
    cuts = np.sort(rng.choice(9999, size=k, replace=False) + 1)  # cumulative repaid, 0.01% units
    pcts = np.diff(cuts, prepend=0) / 100
    rows = [{"date": early[i], "principal_pct": float(p)} for i, p in zip(picks, pcts)]
    if rng.integers(0, 2):
        rows.append({"date": coupon_dates[-1], "principal_pct": 100 - float(cuts[-1]) / 100})
    return TermSheet.model_validate({**ts.model_dump(), "amortization": rows})


def compare(cases, by_dc: dict | None, known: dict) -> tuple[list, list, tuple | None]:
    errs_p, errs_a, worst = [], [], None
    for ts, s, y in cases:
        reason = known_difference(ts)
        if reason:  # documented convention difference, pinned in tests/test_icma.py
            known[reason] = known.get(reason, 0) + 1
            continue
        b = compile_bond(ts)
        qd, qa = ql_prices(ts, s, y)
        ep, ea = abs(pricing.dirty_price(b, s, y) - qd), abs(pricing.accrued(b, s) - qa)
        errs_p.append(ep)
        errs_a.append(ea)
        if by_dc is not None:
            g = by_dc[ts.day_count]
            g["cases"] += 1
            g["max_abs_dirty_price_error"] = max(g["max_abs_dirty_price_error"], ep)
        if worst is None or ep > worst[0]:
            worst = (ep, ts.model_dump(mode="json"), s.isoformat(), y)
    return errs_p, errs_a, worst


def amortizing_cases(rng: np.random.Generator, n: int):
    made = 0
    while made < n:
        ts, s, y = random_case(rng)
        am = random_amortization(rng, ts)
        if am is not None:
            made += 1
            yield am, s, y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--n-amortizing", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    by_dc: dict[str, dict] = {dc: {"cases": 0, "max_abs_dirty_price_error": 0.0} for dc in DAY_COUNTS}
    known: dict[str, int] = {}
    errs_p, errs_a, worst = compare((random_case(rng) for _ in range(args.n)), by_dc, known)

    am_known: dict[str, int] = {}
    am_p, am_a, am_worst = compare(
        amortizing_cases(np.random.default_rng([args.seed, 1]), args.n_amortizing), None, am_known)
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
        "amortizing": {
            "cases": args.n_amortizing, "compared": len(am_p),
            "reference": "QuantLib 1.44 AmortizingFixedRateBond; its prices per 100 outstanding "
                         "rescaled to per 100 original face (tests/parity_ql.py)",
            "max_abs_dirty_price_error": max(am_p, default=0.0),
            "max_abs_accrued_error": max(am_a, default=0.0),
            "not_compared_known_convention_differences": am_known,
            "worst_case": None if am_worst is None else {
                "error": am_worst[0], "term_sheet": am_worst[1], "settle": am_worst[2], "yield": am_worst[3]},
        },
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "parity.json").write_text(json.dumps(out, indent=2) + "\n")
    summary = {k: v for k, v in out.items() if k != "worst_case"}
    summary["amortizing"] = {k: v for k, v in out["amortizing"].items() if k != "worst_case"}
    print(json.dumps(summary, indent=2))
    worst_error = max(out["max_abs_dirty_price_error"], out["amortizing"]["max_abs_dirty_price_error"])
    return 0 if worst_error < 1e-8 else 1


if __name__ == "__main__":
    sys.exit(main())
