"""Command-line entry point.

    python -m bondengine run --bonds BONDS.json --market MARKET.json --out results/

BONDS.json  : list of term sheets (see termsheet.py / data/sample/bonds.json)
MARKET.json : {"settlement_date": "YYYY-MM-DD",
               "quotes": [{"id": ..., "type": "yield" | "clean_price" | "dirty_price", "value": ...}],
               "curve": {...}}   # optional zero curve, see curve.py

Writes OUT/prices.json (one record per quote) and prints a summary table.
A bad bond or quote produces an error record; it never aborts the batch.
With a curve, each record also carries the bond's z-spread over it and its
key-rate durations; an invalid curve stops the run before anything is priced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from . import curve as zc
from . import pricing, solver
from .compile import compile_bond
from .termsheet import TermSheet


def price_quote(ts: TermSheet, settle: date, qtype: str, value: float, curve: zc.ZeroCurve | None = None) -> dict:
    bond = compile_bond(ts)
    if qtype == "yield":
        y = value
    elif qtype == "clean_price":
        y = solver.yield_from_clean(bond, settle, value)
    elif qtype == "dirty_price":
        y = solver.yield_from_dirty(bond, settle, value)
    else:
        raise ValueError(f"unknown quote type {qtype!r}")
    r = pricing.risk(bond, settle, y)
    acc = pricing.accrued(bond, settle)
    rec = {
        "yield": y,
        "dirty_price": r.dirty,
        "accrued": acc,
        "clean_price": r.dirty - acc,
        "macaulay_duration": r.macaulay_duration,
        "modified_duration": r.modified_duration,
        "convexity": r.convexity,
        "dv01": r.dv01,
    }
    if curve is not None:
        z = solver.z_spread_from_dirty(bond, curve, settle, r.dirty)
        krd = zc.key_rate_durations(bond, curve, settle, z)
        rec["z_spread"] = z
        rec["key_rate_durations"] = [
            {"tenor_years": float(k), "duration": float(d)} for k, d in zip(zc.KEY_TENORS, krd)
        ]
    return rec


def run(bonds_path: Path, market_path: Path, out_dir: Path) -> int:
    t_start = time.perf_counter()
    raw_bonds = json.loads(bonds_path.read_text())
    market = json.loads(market_path.read_text())
    settle = date.fromisoformat(market["settlement_date"])
    curve = None
    if market.get("curve") is not None:
        try:
            curve = zc.ZeroCurve.model_validate(market["curve"])
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'curve'}: {err['msg']}" for err in e.errors())
            print(f"ERROR invalid curve in {market_path}: {msgs}", file=sys.stderr)
            return 2

    sheets: dict[str, TermSheet] = {}
    invalid: dict[str, str] = {}
    records: list[dict] = []
    for raw in raw_bonds:
        try:
            ts = TermSheet.model_validate(raw)
            sheets[ts.id] = ts
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'term sheet'}: {err['msg']}" for err in e.errors())
            invalid[str(raw.get("id"))] = f"invalid term sheet: {msgs}"

    for q in market["quotes"]:
        rec = {"id": q.get("id"), "settlement_date": settle.isoformat(), "quote": q}
        try:
            ts = sheets[q["id"]]
            rec.update(price_quote(ts, settle, q["type"], float(q["value"]), curve))
        except KeyError:
            rec["error"] = invalid.get(str(q.get("id")), "no term sheet with this id")
        except ValueError as e:
            rec["error"] = str(e)
        records.append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(records, indent=2, sort_keys=True)
    (out_dir / "prices.json").write_text(payload + "\n")

    ok = [r for r in records if "error" not in r]
    zhead = f"{'z-spr bp':>10}" if curve is not None else ""
    print(f"{'id':<22}{'clean':>12}{'dirty':>12}{'accrued':>10}{'yield %':>10}{'mod dur':>9}{'dv01':>9}{zhead}")
    for r in ok:
        zcol = f"{1e4 * r['z_spread']:>10.2f}" if curve is not None else ""
        print(
            f"{r['id']:<22}{r['clean_price']:>12.6f}{r['dirty_price']:>12.6f}{r['accrued']:>10.6f}"
            f"{100 * r['yield']:>10.4f}{r['modified_duration']:>9.4f}{r['dv01']:>9.5f}{zcol}"
        )
    for r in records:
        if "error" in r:
            print(f"ERROR {r['id']}: {r['error']}", file=sys.stderr)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    print(
        f"\npriced {len(ok)}/{len(records)} in {1000 * (time.perf_counter() - t_start):.1f} ms"
        f" | output sha256 {digest} | wrote {out_dir / 'prices.json'}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bondengine")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="price bonds from term sheets + market quotes")
    r.add_argument("--bonds", type=Path, default=Path("data/sample/bonds.json"))
    r.add_argument("--market", type=Path, default=Path("data/sample/market.json"))
    r.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    if args.cmd == "run":
        return run(args.bonds, args.market, args.out)
    return 2


if __name__ == "__main__":
    sys.exit(main())
