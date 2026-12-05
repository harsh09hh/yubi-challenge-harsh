"""The sample book in data/sample/ (used by `make run` and the Docker image) prices cleanly.

Every bond prices except the two deliberate error cases, and each bond added to show a market
convention still shows it, so an edit to the data cannot silently drop that coverage.
"""

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bondengine import cli, pricing
from bondengine import curve as zc
from bondengine.book import BondBook
from bondengine.compile import compile_bond
from bondengine.termsheet import TermSheet

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
EXPECTED_ERRORS = {"BAD-DATES", "UNKNOWN-ID"}
D = np.datetime64


def _sheets() -> dict[str, TermSheet]:
    raw = json.loads((SAMPLE / "bonds.json").read_text())
    return {r["id"]: TermSheet.model_validate(r) for r in raw if r["id"] not in EXPECTED_ERRORS}


@pytest.fixture(scope="module")
def records(tmp_path_factory) -> dict[str, dict]:
    out = tmp_path_factory.mktemp("results")
    assert cli.run(SAMPLE / "bonds.json", SAMPLE / "market.json", out) == 0
    return {r["id"]: r for r in json.loads((out / "prices.json").read_text())}


def test_only_the_deliberate_error_cases_fail(records):
    assert {k for k, r in records.items() if "error" in r} == EXPECTED_ERRORS
    for r in records.values():
        if "error" not in r:
            fields = ("yield", "dirty_price", "clean_price", "accrued", "modified_duration", "dv01")
            assert all(math.isfinite(r[f]) for f in fields), r["id"]


def test_quotes_are_reproduced(records):
    for r in records.values():
        q = r["quote"]
        if "error" in r:
            continue
        key = {"yield": "yield", "clean_price": "clean_price", "dirty_price": "dirty_price"}[q["type"]]
        assert r[key] == pytest.approx(q["value"], abs=1e-9), r["id"]


def test_curve_outputs_reprice_the_market(records):
    """The sample market has a zero curve: every priced bond carries a z-spread that
    reprices its dirty price off the curve, and one key-rate duration per key tenor."""
    market = json.loads((SAMPLE / "market.json").read_text())
    curve = zc.ZeroCurve.model_validate(market["curve"])
    settle = date.fromisoformat(market["settlement_date"])
    sheets = _sheets()
    for r in records.values():
        if "error" in r:
            continue
        b = compile_bond(sheets[r["id"]])
        assert zc.dirty_price(b, curve, settle, r["z_spread"]) == pytest.approx(r["dirty_price"], abs=1e-9)
        krd = r["key_rate_durations"]
        assert [k["tenor_years"] for k in krd] == zc.KEY_TENORS.tolist()
        assert sum(k["duration"] for k in krd) == pytest.approx(
            zc.effective_duration(b, curve, settle, r["z_spread"]), rel=1e-5)


def test_sample_covers_the_indian_and_icma_conventions():
    s = _sheets()
    assert {s[k].day_count for k in s} >= {"30/360", "ACT/ACT SEBI", "ACT/ACT ICMA"}

    gsec = s["GSEC-718-2033"]  # RBI preset gives 30/360 half-yearly
    assert (gsec.market_convention, gsec.day_count, gsec.frequency) == ("RBI_GSEC", "30/360", 2)

    ncd = compile_bond(s["NCD-SEBI-865-2030"])  # 19-Mar-2026 is an IN_NSE holiday, 19-Sep a Saturday
    assert ncd.pay_dates[0] == D("2026-03-20") and ncd.pay_dates[1] == D("2026-09-21")
    assert ncd.amounts[0] == pytest.approx(100_000 * 0.0865 * 181 / 365)
    assert ncd.amounts[4] + ncd.amounts[5] == pytest.approx(100_000 * 0.0865)  # leap coupon year

    xmas = compile_bond(s["NCD-SEBI-810-2026"])  # redemption due 25-Dec-2026, an IN_NSE holiday
    assert xmas.pay_dates[0] == D("2025-12-26")  # coupon: next working day
    assert xmas.pay_dates[-1] == D("2026-12-24")  # redemption: previous working day ...
    assert xmas.amounts[-1] == pytest.approx(100 + 8.10 * 183 / 365)  # ... with the full coupon

    amort = compile_bond(s["NCD-AMORT-2028"])  # 25% of face repaid every 28-Jun, rest at maturity
    assert amort.pay_dates[3] == D("2026-06-29")  # 28-Jun-2026 is a Sunday: paid with the coupon
    assert amort.amounts[3] == pytest.approx(75 * 0.09 * 182 / 365 + 25)
    # half the face is outstanding at settlement; accrued is per 100 of ORIGINAL face
    assert pricing.accrued(amort, date(2026, 12, 7)) == pytest.approx(50 * 0.09 * 162 / 365)

    # SEBI record date: 15 days before the 15-Dec-2026 coupon is 30-Nov, so settling on the
    # sample date (7-Dec) is ex-coupon: the seller keeps that coupon and the buyer's accrued is
    # minus the 8 days of interest left to 15-Dec
    ex = compile_bond(s["NCD-SEBI-EX-2028"])
    assert ex.pay_dates[1] == D("2026-12-15") and ex.pay_record[1] == D("2026-11-30")
    assert pricing.accrued(ex, date(2026, 11, 30)) == pytest.approx(8.40 * 168 / 365)  # record date: cum
    assert pricing.accrued(ex, date(2026, 12, 7)) == pytest.approx(-8.40 * 8 / 365)
    cum = compile_bond(s["NCD-SEBI-EX-2028"].model_copy(update={"record_date_days": 0}))
    y, coupon = 0.0815, 8.40 * 183 / 365
    assert pricing.dirty_price(ex, date(2026, 12, 7), y) == pytest.approx(
        pricing.dirty_price(cum, date(2026, 12, 7), y) - coupon * (1 + y / 2) ** (-2 * 8 / 365), abs=1e-12)

    stub = compile_bond(s["ICMA-STUB-2031"])  # short first period inside notional 17-Sep -> 17-Mar
    assert stub.amounts[0] == pytest.approx(3.7 * 135 / 181)
    assert pricing.accrued(stub, date(2026, 12, 7)) == pytest.approx(3.7 * 35 / 181)


def test_batch_matches_scalar_on_sample_book():
    market = json.loads((SAMPLE / "market.json").read_text())
    settle = date.fromisoformat(market["settlement_date"])
    sheets = _sheets()
    bonds = [compile_bond(ts) for ts in sheets.values()]
    ys = np.full(len(bonds), 0.07)
    book = BondBook(bonds)
    dirty, acc = book.dirty_prices(settle, ys), book.accrued(settle)
    for i, b in enumerate(bonds):
        assert dirty[i] == pytest.approx(pricing.dirty_price(b, settle, ys[i]), rel=1e-12)
        assert acc[i] == pytest.approx(pricing.accrued(b, settle), abs=1e-12)
