"""Command-line entry point.

    python -m bondengine run --bonds BONDS.json --market MARKET.json --out results/

BONDS.json  : list of term sheets (see termsheet.py / data/sample/bonds.json)
MARKET.json : {"settlement_date": "YYYY-MM-DD",
               "quotes": [{"id": ..., "type": "yield" | "clean_price" | "dirty_price", "value": ...}],
               "curve": {...}}   # optional zero curve, see curve.py

Writes OUT/prices.json (one record per quote) and prints a summary table.

    python -m bondengine report --results results/

writes RESULTS/report.html, a static page of the JSON results for a browser (report.py).

Yield quotes are priced together through the batch engine (BondBook): one
vectorised pass for the whole file. Price quotes need a yield solve per bond,
so they take the scalar path (pricing.py + solver.py), as does any yield quote
the batch cannot price cleanly, so its error message is the scalar path's.
Both paths use the same formulas and agree to ~1e-15; `--scalar` prices
everything one quote at a time, as a reference.

Errors are handled at two levels:
  * a whole file that is unusable (unreadable, not JSON, NaN/Infinity, the
    wrong shape, a bad settlement date or curve) stops the run with exit code
    2 before anything is priced or written;
  * a bad record only spoils itself: a quote that is malformed, names an
    unknown id, an invalid term sheet or an id defined more than once, or
    whose numbers come out non-finite, gets an error record, and the rest of
    the batch is priced. Entries in the bonds file that cannot be quoted at
    all (not an object, or no string id) are reported on stderr.
With a curve, each record also carries the bond's z-spread over it and its
key-rate durations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import curve as zc
from . import pricing, report, solver
from .book import BondBook
from .compile import compile_bond
from .termsheet import TermSheet


class InputError(Exception):
    """An input file as a whole is unusable; the run stops before pricing anything."""


class Market(BaseModel):
    """market.json. Unknown top-level fields are ignored; quotes are checked one at a time."""

    settlement_date: date
    quotes: list[Any]
    curve: zc.ZeroCurve | None = None


class Quote(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    type: Literal["yield", "clean_price", "dirty_price"]
    value: float = Field(allow_inf_nan=False)


def _messages(e: ValidationError, what: str) -> str:
    return "; ".join(f"{'.'.join(map(str, err['loc'])) or what}: {err['msg']}" for err in e.errors())


def _finite_number(text: str) -> float:
    x = float(text)
    if not math.isfinite(x):
        raise ValueError(f"number {text} is out of range")
    return x


def _no_constants(name: str):
    raise ValueError(f"{name} is not a JSON number")


def load_json(path: Path, what: str) -> Any:
    """Parse a strict-JSON file: no NaN / Infinity, and no number that overflows to inf.
    A UTF-8 byte-order mark (PowerShell 5.1's Out-File writes one) is accepted."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as e:
        raise InputError(f"cannot read {what} {path}: {e.strerror or e}") from None
    except UnicodeDecodeError:
        raise InputError(f"{what} {path} is not UTF-8 text") from None
    try:
        return json.loads(text, parse_float=_finite_number, parse_constant=_no_constants)
    except json.JSONDecodeError as e:
        raise InputError(f"{what} {path} is not valid JSON: {e.msg} (line {e.lineno}, column {e.colno})") from None
    except ValueError as e:
        raise InputError(f"{what} {path} is not valid JSON: {e}") from None


def load_market(path: Path) -> Market:
    try:
        return Market.model_validate(load_json(path, "market file"))
    except ValidationError as e:
        raise InputError(f"market file {path}: {_messages(e, 'market')}") from None


def load_term_sheets(path: Path) -> tuple[dict[str, TermSheet], dict[str, str], list[str]]:
    """Valid term sheets by id; why each other quotable id was rejected; and a warning for
    every entry no quote could ever name. An id given to more than one entry is rejected
    for all of them: which definition was meant is unknowable."""
    raw_bonds = load_json(path, "bonds file")
    if not isinstance(raw_bonds, list):
        raise InputError(f"bonds file {path} must hold a JSON list of term sheets")
    counts = Counter(r["id"] for r in raw_bonds if isinstance(r, dict) and isinstance(r.get("id"), str))
    sheets: dict[str, TermSheet] = {}
    rejected: dict[str, str] = {}
    warnings: list[str] = []
    for i, raw in enumerate(raw_bonds):
        bond_id = raw.get("id") if isinstance(raw, dict) else None
        if not isinstance(bond_id, str) or not bond_id:
            warnings.append(f"bonds file entry {i} is not an object with a non-empty string id; skipped")
        elif counts[bond_id] > 1:
            rejected[bond_id] = f"duplicate id: {counts[bond_id]} term sheets in the bonds file share it; none is used"
        else:
            try:
                sheets[bond_id] = TermSheet.model_validate(raw)
            except ValidationError as e:
                rejected[bond_id] = f"invalid term sheet: {_messages(e, 'term sheet')}"
    return sheets, rejected, warnings


def _record(ts: TermSheet, settle: date, y: float, dirty: float, acc: float, mac: float, mod: float,
            conv: float, dv01: float, curve: zc.ZeroCurve | None) -> dict:
    """One output record from the yield-based numbers, whichever path computed them.
    Every number is a plain Python float (the scalar path hands over numpy scalars)."""
    y, dirty, acc, mac, mod, conv, dv01 = map(float, (y, dirty, acc, mac, mod, conv, dv01))
    rec = {
        "yield": y,
        "dirty_price": dirty,
        "accrued": acc,
        "clean_price": dirty - acc,
        "macaulay_duration": mac,
        "modified_duration": mod,
        "convexity": conv,
        "dv01": dv01,
    }
    if curve is not None:
        bond = compile_bond(ts)
        z = solver.z_spread_from_dirty(bond, curve, settle, dirty)
        krd = zc.key_rate_durations(bond, curve, settle, z)
        rec["z_spread"] = float(z)
        rec["key_rate_durations"] = [
            {"tenor_years": float(k), "duration": float(d)} for k, d in zip(zc.KEY_TENORS, krd)
        ]
    # An absurd yield (say 1e6) underflows every discount factor to 0, and the
    # durations become 0/0. Report it instead of writing NaN into the output.
    numbers = [v for k, v in rec.items() if k != "key_rate_durations"]
    numbers += [k["duration"] for k in rec.get("key_rate_durations", [])]
    if not all(map(math.isfinite, numbers)):
        raise ValueError(f"{ts.id}: results are not finite at yield {y}; the quote is out of range for this bond")
    return rec


def price_quote(ts: TermSheet, settle: date, qtype: str, value: float, curve: zc.ZeroCurve | None = None) -> dict:
    """Scalar path: one quote, any type."""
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
    return _record(ts, settle, y, r.dirty, acc, r.macaulay_duration, r.modified_duration, r.convexity, r.dv01,
                   curve)


def price_yields_batch(items: list[tuple[TermSheet, float]], settle: date,
                       curve: zc.ZeroCurve | None = None) -> list[dict | None]:
    """Batch path: every (term sheet, yield) through one BondBook in a single vectorised pass.

    None marks a quote the batch could not price cleanly (not tradable at settlement,
    yield with 1 + y/f <= 0, a non-finite result, a failed z-spread). The caller prices
    those on the scalar path, which raises the reason, so error records do not depend
    on which path was taken.
    """
    book = BondBook([compile_bond(ts) for ts, _ in items])
    ys = np.array([y for _, y in items], dtype=float)
    r, acc = book.risk(settle, ys), book.accrued(settle)
    cols = np.column_stack([r.dirty, acc, r.macaulay_duration, r.modified_duration, r.convexity, r.dv01])
    ok = np.isfinite(cols).all(axis=1)
    out: list[dict | None] = []
    for i, (ts, y) in enumerate(items):
        if not ok[i]:
            out.append(None)
            continue
        try:
            out.append(_record(ts, settle, float(y), *map(float, cols[i]), curve))
        except ValueError:
            out.append(None)
    return out


def price_records(sheets: dict[str, TermSheet], rejected: dict[str, str], market: Market,
                  batch: bool = True) -> tuple[list[dict], int]:
    """One record per quote, in quote order; and how many were priced by the batch engine."""
    settle, curve = market.settlement_date, market.curve
    records: list[dict] = []
    todo: list[tuple[dict, TermSheet, Quote]] = []
    for q in market.quotes:
        rec = {"id": q.get("id") if isinstance(q, dict) else None, "settlement_date": settle.isoformat(), "quote": q}
        try:
            quote = Quote.model_validate(q)
        except ValidationError as e:
            rec["error"] = f"invalid quote: {_messages(e, 'quote')}"
        else:
            if quote.id in sheets:
                todo.append((rec, sheets[quote.id], quote))
            else:
                rec["error"] = rejected.get(quote.id, "no term sheet with this id")
        records.append(rec)

    fast = [item for item in todo if batch and item[2].type == "yield"]
    done: set[int] = set()
    if fast:
        for (rec, _, _), result in zip(fast, price_yields_batch([(ts, q.value) for _, ts, q in fast], settle, curve)):
            if result is not None:
                rec.update(result)
                done.add(id(rec))
    for rec, ts, quote in todo:
        if id(rec) not in done:
            try:
                rec.update(price_quote(ts, settle, quote.type, quote.value, curve))
            except ValueError as e:
                rec["error"] = str(e)
    return records, len(done)


def run(bonds_path: Path, market_path: Path, out_dir: Path, batch: bool = True) -> int:
    t_start = time.perf_counter()
    try:
        sheets, rejected, warnings = load_term_sheets(bonds_path)
        market = load_market(market_path)
    except InputError as e:
        print(f"ERROR {e}", file=sys.stderr)
        return 2
    curve = market.curve
    records, n_batch = price_records(sheets, rejected, market, batch)

    out_dir.mkdir(parents=True, exist_ok=True)
    # allow_nan=False: the output stays strict JSON (price_quote rejects non-finite
    # results). Written as bytes so it is LF on every OS and matches the printed hash.
    payload = json.dumps(records, indent=2, sort_keys=True, allow_nan=False)
    (out_dir / "prices.json").write_bytes((payload + "\n").encode())

    ok = [r for r in records if "error" not in r]
    zhead = f"{'z-spr bp':>10}" if curve is not None else ""
    print(f"{'id':<22}{'clean':>12}{'dirty':>12}{'accrued':>10}{'yield %':>10}{'mod dur':>9}{'dv01':>9}{zhead}")
    for r in ok:
        zcol = f"{1e4 * r['z_spread']:>10.2f}" if curve is not None else ""
        print(
            f"{r['id']:<22}{r['clean_price']:>12.6f}{r['dirty_price']:>12.6f}{r['accrued']:>10.6f}"
            f"{100 * r['yield']:>10.4f}{r['modified_duration']:>9.4f}{r['dv01']:>9.5f}{zcol}"
        )
    for w in warnings:
        print(f"WARNING {w}", file=sys.stderr)
    for r in records:
        if "error" in r:
            print(f"ERROR {r['id']}: {r['error']}", file=sys.stderr)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    print(
        f"\npriced {len(ok)}/{len(records)} in {1000 * (time.perf_counter() - t_start):.1f} ms"
        f" ({n_batch} yield quotes by the batch engine)"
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
    r.add_argument("--scalar", action="store_true",
                   help="price every quote one at a time (the reference path) instead of yield quotes in one batch")
    rp = sub.add_parser("report", help="write RESULTS/report.html from the JSON results, for a browser")
    rp.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    if args.cmd == "run":
        return run(args.bonds, args.market, args.out, batch=not args.scalar)
    if args.cmd == "report":
        try:
            path = report.write_report(args.results)
        except report.ReportError as e:
            print(f"ERROR {e}", file=sys.stderr)
            return 2
        print(f"wrote {path} (open it in a browser)")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
