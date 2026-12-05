"""Edge conditions, each named and checked on purpose rather than left to random draws.

Pricing: nine edge bonds x six day counts x yields of -1%, 7% and 25%, each through
every path (scalar pricer vs QuantLib, batch engine, risk, yield solver, zero curve),
plus the specific fact each case is about. Command line: malformed files, duplicate
ids, unknown ids and malformed quotes.
"""

import hashlib
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bondengine import cli, pricing, solver
from bondengine import curve as zc
from bondengine.book import BondBook
from bondengine.compile import compile_bond
from bondengine.conventions import daycount
from bondengine.termsheet import TermSheet
from conftest import DAY_COUNTS

D = np.datetime64
BASE = dict(issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15), coupon_rate=0.07)

# name -> (term sheet fields, settlement date)
EDGE_BONDS = {
    "settles on issue date": ({}, date(2020, 1, 15)),
    "settles day before maturity": ({}, date(2030, 1, 14)),
    "settles on a coupon date": ({}, date(2025, 7, 15)),
    "Feb-29 issue, EOM": (dict(issue_date=date(2024, 2, 29), maturity_date=date(2034, 2, 28), end_of_month=True),
                          date(2026, 12, 7)),
    "Feb-29 maturity": (dict(issue_date=date(2020, 2, 29), maturity_date=date(2032, 2, 29)), date(2026, 12, 7)),
    "Feb-29 maturity, EOM, settles Feb-29": (
        dict(issue_date=date(2020, 2, 29), maturity_date=date(2032, 2, 29), end_of_month=True), date(2028, 2, 29)),
    "one-day front stub": (dict(issue_date=date(2025, 1, 14), maturity_date=date(2030, 1, 15)), date(2025, 1, 14)),
    "50y monthly": (dict(frequency=12, issue_date=date(2026, 1, 31), maturity_date=date(2076, 1, 31),
                         end_of_month=True), date(2026, 12, 7)),
    "zero coupon": (dict(coupon_rate=0.0), date(2026, 12, 7)),
}
CURVE = zc.ZeroCurve(tenors_years=[0.5, 2, 10, 30], zero_rates=[0.05, 0.055, 0.065, 0.07], compounding="continuous")


def _edge(name: str, day_count: str) -> tuple[TermSheet, date]:
    fields, settle = EDGE_BONDS[name]
    return TermSheet(id=name, day_count=day_count, **{**BASE, **fields}), settle


@pytest.mark.parametrize("y", [-0.01, 0.07, 0.25])
@pytest.mark.parametrize("day_count", DAY_COUNTS)
@pytest.mark.parametrize("name", list(EDGE_BONDS))
def test_edge_bond_through_every_path(name, day_count, y):
    ts, s = _edge(name, day_count)
    b = compile_bond(ts)
    dirty, acc = pricing.dirty_price(b, s, y), pricing.accrued(b, s)

    book = BondBook([b])  # batch engine == scalar oracle
    assert book.dirty_prices(s, y)[0] == pytest.approx(dirty, rel=1e-12)
    assert book.accrued(s)[0] == pytest.approx(acc, abs=1e-12)

    r = pricing.risk(b, s, y)
    assert r.dirty == pytest.approx(dirty, rel=1e-12)
    assert r.convexity > 0 and r.modified_duration > 0 and r.dv01 > 0
    # yield back from both price quotes
    assert solver.yield_from_clean(b, s, dirty - acc) == pytest.approx(y, abs=1e-9)
    assert solver.yield_from_dirty(b, s, dirty) == pytest.approx(y, abs=1e-9)

    # zero curve: z-spread reproduces the price; key rates add up to the parallel duration
    z = solver.z_spread_from_dirty(b, CURVE, s, dirty)
    assert zc.dirty_price(b, CURVE, s, z) == pytest.approx(dirty, rel=1e-12)
    assert zc.key_rate_durations(b, CURVE, s, z).sum() == pytest.approx(zc.effective_duration(b, CURVE, s, z),
                                                                          rel=1e-5)


@pytest.mark.parametrize("y", [-0.01, 0.07, 0.25])
@pytest.mark.parametrize("day_count", DAY_COUNTS)
@pytest.mark.parametrize("name", list(EDGE_BONDS))
def test_edge_bond_matches_quantlib(name, day_count, y):
    pytest.importorskip("QuantLib")
    from parity_ql import known_difference, ql_prices

    ts, s = _edge(name, day_count)
    if known_difference(ts):
        pytest.skip(known_difference(ts))
    b = compile_bond(ts)
    q_dirty, q_acc = ql_prices(ts, s, y)
    assert pricing.accrued(b, s) == pytest.approx(q_acc, abs=1e-10)
    assert pricing.dirty_price(b, s, y) == pytest.approx(q_dirty, abs=1e-9)


# --- the specific fact behind each edge bond ------------------------------------------------------

@pytest.mark.parametrize("day_count", DAY_COUNTS)
def test_no_accrued_on_issue_date_or_coupon_date(day_count):
    for name in ("settles on issue date", "settles on a coupon date", "one-day front stub"):
        ts, s = _edge(name, day_count)
        b = compile_bond(ts)
        assert pricing.accrued(b, s) == 0.0
        # a coupon paid on the settlement date belongs to the seller: not in the price
        assert pricing.future_flows(b, s)[1][0] > 0
        assert b.pay_dates[np.searchsorted(b.pay_dates, D(s), side="right")] > D(s)


@pytest.mark.parametrize("day_count", DAY_COUNTS)
def test_day_before_maturity(day_count):
    ts, s = _edge("settles day before maturity", day_count)
    b = compile_bond(ts)
    last_start, maturity = D("2029-07-15"), D("2030-01-15")
    cf, t = pricing.future_flows(b, s)
    # one flow left: redemption plus the full last coupon, one day away in the bond's day count
    assert len(cf) == 1 and cf[0] == pytest.approx(100 + 7 * b.year_fraction(last_start, maturity), rel=1e-15)
    assert t[0] == pytest.approx(b.year_fraction(D(s), maturity), rel=1e-12)
    assert 1 / 370 < t[0] < 1 / 350
    # all but one day of the last coupon has accrued, and the price barely depends on yield
    assert pricing.accrued(b, s) == pytest.approx(7 * b.year_fraction(last_start, D(s)), rel=1e-15)
    assert pricing.risk(b, s, 0.07).modified_duration < 0.01


def test_feb_29_schedules():
    eom = compile_bond(_edge("Feb-29 issue, EOM", "30/360")[0])
    # end-of-month from a 28-Feb maturity: every coupon on a month end, 29-Feb in leap years
    assert {D("2026-08-31"), D("2027-02-28"), D("2028-02-29"), D("2033-08-31")} <= set(eom.accrual_end)
    plain = compile_bond(_edge("Feb-29 maturity", "30/360")[0])
    # no EOM: dated back from 29-Feb, the day clips to 28-Feb in common years, 29th elsewhere
    assert {D("2027-02-28"), D("2027-08-29"), D("2028-02-29")} <= set(plain.accrual_end)
    assert all(d.astype(object).day in (28, 29) for d in plain.accrual_end)


@pytest.mark.parametrize("day_count", DAY_COUNTS)
def test_one_day_stub(day_count):
    ts, _ = _edge("one-day front stub", day_count)
    b = compile_bond(ts)
    assert b.accrual_end[0] - b.accrual_start[0] == np.timedelta64(1, "D")
    expected = 100 * 0.07 * b.year_fraction(b.accrual_start[0], b.accrual_end[0])
    assert b.amounts[0] == pytest.approx(expected, rel=1e-15) and 0 < b.amounts[0] < 0.03
    # the day after issue the stub is paid and accrual restarts from zero
    assert pricing.accrued(b, date(2025, 1, 15)) == 0.0


def test_fifty_year_monthly_bond():
    ts, s = _edge("50y monthly", "ACT/ACT ICMA")
    b = compile_bond(ts)
    assert len(b.pay_dates) == 600 and b.pay_dates[-1] == D("2076-01-31")
    # EOM: every coupon falls on a month end (the next day starts a new month) ...
    ends = b.accrual_end
    assert np.all((ends + np.timedelta64(1, "D")).astype("datetime64[M]") != ends.astype("datetime64[M]"))
    # ... so every period is regular and every ICMA coupon is exactly 7/12
    assert np.allclose(b.amounts[:-1], 7 / 12, rtol=0, atol=1e-13)
    assert b.amounts[-1] == pytest.approx(100 + 7 / 12, rel=1e-15)


@pytest.mark.parametrize("day_count", DAY_COUNTS)
def test_zero_coupon_bond(day_count):
    ts, s = _edge("zero coupon", day_count)
    b = compile_bond(ts)
    assert np.all(b.amounts[:-1] == 0) and b.amounts[-1] == 100
    assert pricing.accrued(b, s) == 0.0 and BondBook([b]).accrued(s)[0] == 0.0
    y = 0.07
    dirty = pricing.dirty_price(b, s, y)
    assert pricing.clean_price(b, s, y) == dirty
    # one cash flow: Macaulay duration is exactly its time, convexity t (t + 1/f) / (1 + y/f)^2
    t = pricing.future_flows(b, s)[1][-1]
    r = pricing.risk(b, s, y)
    assert r.macaulay_duration == pytest.approx(t, rel=1e-12)
    assert r.convexity == pytest.approx(t * (t + 1 / ts.frequency) / (1 + y / ts.frequency) ** 2, rel=1e-12)
    assert dirty == pytest.approx(100 * (1 + y / ts.frequency) ** (-ts.frequency * t), rel=1e-12)


@pytest.mark.parametrize("clean", [40.0, 150.0])
@pytest.mark.parametrize("maturity", [date(2030, 1, 15), date(2056, 1, 15)])
def test_clean_price_far_from_par(clean, maturity):
    b = compile_bond(TermSheet(id="P", **{**BASE, "maturity_date": maturity}))
    s = date(2026, 12, 7)
    y = solver.yield_from_clean(b, s, clean)
    assert pricing.clean_price(b, s, y) == pytest.approx(clean, abs=1e-9)
    assert (y > 0.07) if clean < 100 else (y < 0.07)
    assert BondBook([b]).clean_prices(s, y)[0] == pytest.approx(clean, abs=1e-9)


def test_yield_at_or_below_minus_frequency_is_rejected():
    b = compile_bond(TermSheet(id="Y", **BASE))  # semi-annual: needs 1 + y/2 > 0
    s = date(2026, 12, 7)
    for y in (-2.0, -3.0, float("nan")):
        with pytest.raises(ValueError, match="invalid for frequency"):
            pricing.dirty_price(b, s, y)
        with pytest.raises(ValueError, match="invalid for frequency"):
            pricing.risk(b, s, y)
        assert np.isnan(BondBook([b]).dirty_prices(s, y)[0])


# --- command line: malformed input never crashes, a bad record never stops the batch ---------------

GOOD = {"id": "A", "issue_date": "2020-01-15", "maturity_date": "2030-01-15", "coupon_rate": 0.07}


def _run(tmp_path: Path, bonds, market) -> tuple[int, list | None]:
    """Write the inputs (bytes / str as given, None = no file, anything else as JSON),
    run, return (exit code, records)."""
    paths = []
    for name, content in (("bonds.json", bonds), ("market.json", market)):
        p = tmp_path / name
        if isinstance(content, bytes):
            p.write_bytes(content)
        elif isinstance(content, str):
            p.write_bytes(content.encode())
        elif content is not None:
            p.write_bytes(json.dumps(content).encode())
        paths.append(p)
    out = tmp_path / "out"
    code = cli.run(paths[0], paths[1], out)
    f = out / "prices.json"
    return code, (json.loads(f.read_text()) if f.exists() else None)


def _market(*quotes) -> dict:
    return {"settlement_date": "2026-12-07", "quotes": list(quotes)}


@pytest.mark.parametrize("bonds, market, message", [
    ('[{"id": "A", "issue_date": "2020-01-15",', _market(), "not valid JSON: Expecting"),
    ([GOOD], '{"settlement_date": "2026-12-07", "quotes": [{"id": "A", "type": "yield", "value": NaN}]}',
     "NaN is not a JSON number"),
    ([GOOD], '{"settlement_date": "2026-12-07", "quotes": [{"id": "A", "type": "yield", "value": 1e400}]}',
     "1e400 is out of range"),
    (GOOD, _market(), "must hold a JSON list"),
    ([GOOD], [], "Input should be a valid dictionary"),
    ([GOOD], {"quotes": []}, "settlement_date: Field required"),
    ([GOOD], {"settlement_date": "2026-13-07", "quotes": []}, "settlement_date: Input should be a valid date"),
    ([GOOD], {"settlement_date": "2026-12-07", "quotes": {"id": "A"}}, "quotes: Input should be a valid list"),
    ([GOOD], {"settlement_date": "2026-12-07"}, "quotes: Field required"),
    (None, _market(), "cannot read bonds file"),
    ([GOOD], None, "cannot read market file"),
    ("[]".encode("utf-16"), _market(), "is not UTF-8 text"),
])
def test_unusable_files_stop_the_run_cleanly(tmp_path, capsys, bonds, market, message):
    code, records = _run(tmp_path, bonds, market)
    assert code == 2 and records is None
    assert message in capsys.readouterr().err


def test_byte_order_mark_is_accepted(tmp_path):
    """PowerShell 5.1's Out-File writes UTF-8 with a BOM."""
    code, records = _run(tmp_path, "﻿" + json.dumps([GOOD]), _market({"id": "A", "type": "yield", "value": 0.07}))
    assert code == 0 and "error" not in records[0]


def test_bad_records_never_stop_the_batch(tmp_path, capsys):
    bonds = [
        GOOD,
        {**GOOD, "id": "DUP"}, {**GOOD, "id": "DUP", "coupon_rate": 0.08},  # same id twice
        {**GOOD, "id": "BAD", "maturity_date": "2019-01-15"},
        "not an object", {"issue_date": "2020-01-15"},  # can never be quoted
    ]
    quotes = [
        {"id": "A", "type": "yield", "value": 0.07},
        {"id": "DUP", "type": "yield", "value": 0.07},
        {"id": "BAD", "type": "yield", "value": 0.07},
        {"id": "NOPE", "type": "yield", "value": 0.07},
        {"id": "A", "value": 0.07},
        {"id": "A", "type": "spread", "value": 0.07},
        {"id": "A", "type": "clean_price", "value": "abc"},
        {"type": "yield", "value": 0.07},
        "oops",
        {"id": "A", "type": "yield", "value": -3.0},
        {"id": "A", "type": "clean_price", "value": 101.0, "source": "ignored"},
    ]
    code, records = _run(tmp_path, bonds, _market(*quotes))
    assert code == 0 and len(records) == len(quotes)
    errors = [r.get("error") for r in records]
    assert errors[0] is None and errors[-1] is None  # the good quotes are priced
    assert records[-1]["clean_price"] == pytest.approx(101.0, abs=1e-9)
    assert errors[1] == "duplicate id: 2 term sheets in the bonds file share it; none is used"
    assert errors[2].startswith("invalid term sheet:") and "maturity_date must be after issue_date" in errors[2]
    assert errors[3] == "no term sheet with this id"
    assert errors[4] == "invalid quote: type: Field required"
    assert errors[5].startswith("invalid quote: type: Input should be 'yield'")
    assert errors[6].startswith("invalid quote: value: Input should be a valid number")
    assert errors[7] == "invalid quote: id: Field required" and records[7]["id"] is None
    assert errors[8].startswith("invalid quote: quote: Input should be a valid dictionary")
    assert "invalid for frequency" in errors[9]
    err = capsys.readouterr().err
    assert err.count("WARNING bonds file entry") == 2


def test_zero_coupon_bond_through_the_command_line(tmp_path):
    zero = {**GOOD, "id": "Z", "coupon_rate": 0.0}
    market = _market({"id": "Z", "type": "yield", "value": 0.07}, {"id": "Z", "type": "clean_price", "value": 80.0},
                     {"id": "Z", "type": "dirty_price", "value": 80.0})
    market["curve"] = CURVE.model_dump()
    code, records = _run(tmp_path, [zero], market)
    assert code == 0 and all("error" not in r for r in records)
    assert all(r["accrued"] == 0.0 and r["clean_price"] == r["dirty_price"] for r in records)
    assert records[1]["yield"] == records[2]["yield"]  # clean and dirty quotes of 80 are the same quote
    assert all(math.isfinite(r["z_spread"]) for r in records)


def test_output_is_lf_strict_json_and_matches_the_printed_hash(tmp_path, capsys):
    code, _ = _run(tmp_path, [GOOD], _market({"id": "A", "type": "yield", "value": 0.07}))
    raw = (tmp_path / "out" / "prices.json").read_bytes()
    assert code == 0 and b"\r" not in raw and raw.endswith(b"}\n]\n")
    digest = hashlib.sha256(raw[:-1]).hexdigest()[:16]
    assert f"output sha256 {digest}" in capsys.readouterr().out


def test_every_day_count_is_covered():
    assert set(DAY_COUNTS) == set(daycount._REGISTRY)
