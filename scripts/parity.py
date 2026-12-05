"""Large-scale differential test vs QuantLib. Writes results/parity.json.

    uv run python scripts/parity.py --n 50000 --n-amortizing 10000 --n-curve 10000 --n-record 10000 --seed 7

The amortising, zero-curve and record-date cases come from separate random streams, so the
bullet-bond cases (and their numbers) do not depend on how many of those are run.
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

from bondengine import curve as zc  # noqa: E402
from bondengine import pricing, solver  # noqa: E402
from bondengine.compile import compile_bond  # noqa: E402
from bondengine.schedule import regular_dates  # noqa: E402
from bondengine.termsheet import TermSheet  # noqa: E402
from parity_ql import (  # noqa: E402
    DAY_COUNTS,
    known_difference,
    ql_curve_dirty_price,
    ql_prices,
    ql_z_spread,
    ql_zero_curve,
)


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
        reason = known_difference(ts, s)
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


def random_curve(rng: np.random.Generator) -> tuple[list[int], list[float], float]:
    """Zero curve (1-10 nodes on whole days out to 40y, rates -1%..15%, as
    conftest.curve_nodes) and a z-spread of -3%..10%."""
    k = int(rng.integers(1, 11))
    days = sorted(int(d) for d in rng.choice(40 * 365, size=k, replace=False) + 1)
    rates = [float(r) for r in rng.uniform(-0.01, 0.15, size=k)]
    return days, rates, float(rng.uniform(-0.03, 0.10))


def curve_cases(rng: np.random.Generator, n: int):
    """Random bond (amortising half the time) with a random_curve."""
    for _ in range(n):
        ts, s, _ = random_case(rng)
        if rng.integers(0, 2):
            ts = random_amortization(rng, ts) or ts
        yield ts, s, *random_curve(rng)


def record_date_cases(rng: np.random.Generator, n: int):
    """Random bond (amortising half the time) with a record date of 1-30 days, shorter than its
    shortest coupon period (as conftest.record_date_term_sheets). Settled half the time inside
    the ex window of a random payment, otherwise anywhere up to the final record date."""
    made, day = 0, np.timedelta64(1, "D")
    while made < n:
        ts, s, y = random_case(rng)
        if rng.integers(0, 2):
            ts = random_amortization(rng, ts) or ts
        regular = regular_dates(ts.issue_date, ts.maturity_date, ts.frequency, ts.end_of_month)
        shortest = min((b - a).days for a, b in zip(regular, regular[1:]))
        if shortest < 2:
            continue
        days = int(rng.integers(1, min(30, shortest - 1) + 1))
        ts = TermSheet.model_validate({**ts.model_dump(), "record_date_days": days})
        b = compile_bond(ts)
        lo, hi = b.accrual_start[0], b.pay_record[-1]
        if rng.integers(0, 2) and len(b.pay_dates) > 1:
            j = int(rng.integers(0, len(b.pay_dates) - 1))
            lo, hi = max(b.pay_record[j] + day, lo), b.pay_dates[j] - day
        if hi < lo:
            continue
        made += 1
        yield ts, (lo + int(rng.integers(0, (hi - lo) // day + 1)) * day).item(), y


def compare_curve(cases, known: dict) -> tuple[list, list, tuple | None]:
    errs_p, errs_z, worst = [], [], None
    for ts, s, days, rates, z in cases:
        reason = known_difference(ts, s)
        if reason:
            known[reason] = known.get(reason, 0) + 1
            continue
        b = compile_bond(ts)
        curve = zc.ZeroCurve(tenors_years=[d / 365 for d in days], zero_rates=rates, compounding="continuous")
        q = ql_zero_curve(s, days, rates, until=ts.maturity_date)
        ep = abs(zc.dirty_price(b, curve, s) - ql_curve_dirty_price(ts, s, q))
        target = zc.dirty_price(b, curve, s, z)
        ez = abs(solver.z_spread_from_dirty(b, curve, s, target) - ql_z_spread(ts, s, q, target))
        errs_p.append(ep)
        errs_z.append(ez)
        if worst is None or max(ep, ez) > worst[0]:
            worst = (max(ep, ez), ts.model_dump(mode="json"), s.isoformat(), {"days": days, "rates": rates}, z)
    return errs_p, errs_z, worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--n-amortizing", type=int, default=10_000)
    ap.add_argument("--n-curve", type=int, default=10_000)
    ap.add_argument("--n-record", type=int, default=10_000)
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
    cv_known: dict[str, int] = {}
    cv_p, cv_z, cv_worst = compare_curve(curve_cases(np.random.default_rng([args.seed, 2]), args.n_curve), cv_known)

    # Record dates: the same bonds priced from a yield, then off a random curve.
    rd_cases = list(record_date_cases(np.random.default_rng([args.seed, 3]), args.n_record))
    rd_known: dict[str, int] = {}
    rd_p, rd_a, rd_worst = compare(rd_cases, None, rd_known)
    curve_rng = np.random.default_rng([args.seed, 4])
    rd_cv_p, rd_cv_z, _ = compare_curve(((ts, s, *random_curve(curve_rng)) for ts, s, _ in rd_cases), {})
    rd_ex = sum(1 for ts, s, _ in rd_cases if known_difference(ts, s) is None
                and pricing.next_payment(compile_bond(ts), np.datetime64(s, "D"))[1])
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
        "curve": {
            "cases": args.n_curve, "compared": len(cv_p),
            "reference": "QuantLib 1.44 ZeroCurve (Linear, Continuous, Actual365Fixed) with "
                         "DiscountingBondEngine; BondFunctions.zSpread",
            "max_abs_dirty_price_error": max(cv_p, default=0.0),
            "max_abs_z_spread_error": max(cv_z, default=0.0),
            "not_compared_known_convention_differences": cv_known,
            "worst_case": None if cv_worst is None else {
                "error": cv_worst[0], "term_sheet": cv_worst[1], "settle": cv_worst[2],
                "curve_nodes": cv_worst[3], "z_spread": cv_worst[4]},
        },
        "record_date": {
            "cases": args.n_record, "compared": len(rd_p), "compared_settled_ex": rd_ex,
            "reference": "QuantLib 1.44 FixedRateBond / AmortizingFixedRateBond with exCouponPeriod = "
                         "record_date_days - 1 days (QuantLib counts its ex-coupon date as ex); the same "
                         "bonds off a random curve with DiscountingBondEngine and BondFunctions.zSpread",
            "max_abs_dirty_price_error": max(rd_p, default=0.0),
            "max_abs_accrued_error": max(rd_a, default=0.0),
            "curve_max_abs_dirty_price_error": max(rd_cv_p, default=0.0),
            "curve_max_abs_z_spread_error": max(rd_cv_z, default=0.0),
            "not_compared_known_convention_differences": rd_known,
            "worst_case": None if rd_worst is None else {
                "error": rd_worst[0], "term_sheet": rd_worst[1], "settle": rd_worst[2], "yield": rd_worst[3]},
        },
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "parity.json").write_text(json.dumps(out, indent=2) + "\n")
    summary = {k: v for k, v in out.items() if k != "worst_case"}
    for block in ("amortizing", "curve", "record_date"):
        summary[block] = {k: v for k, v in out[block].items() if k != "worst_case"}
    print(json.dumps(summary, indent=2))
    rd = out["record_date"]
    worst_error = max(out["max_abs_dirty_price_error"], out["amortizing"]["max_abs_dirty_price_error"],
                      out["curve"]["max_abs_dirty_price_error"], out["curve"]["max_abs_z_spread_error"],
                      rd["max_abs_dirty_price_error"], rd["max_abs_accrued_error"],
                      rd["curve_max_abs_dirty_price_error"], rd["curve_max_abs_z_spread_error"])
    return 0 if worst_error < 1e-8 else 1


if __name__ == "__main__":
    sys.exit(main())
