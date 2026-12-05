"""`bondengine run` prices yield quotes in one batch (BondBook) and everything else one quote at a
time (pricing.py + solver.py). The output must not depend on which path priced a record: same
records, same keys, same errors, word for word, and every number equal to rounding:

* yield-based numbers: 1e-12 relative (measured on the sample book: 2e-16, one or two ulps; the
  paths compute the same formulas, summing in a different order);
* z_spread: 1e-12 absolute. A price that differs by ~1e-16 relative moves the spread by about
  1e-16 / duration, up to ~4e-14 for a bond one day from maturity;
* key-rate durations: 1e-9 absolute. A 1bp central difference subtracts two nearly equal
  prices, so each carries about n * eps / 2bp of rounding noise (derived in test_curve.py), and
  the spread's last bits shift that noise.
"""

import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine import cli
from bondengine.cli import Market, price_records
from bondengine.termsheet import TermSheet
from conftest import amortizing_term_sheets, curves, record_date_term_sheets, term_sheets, yields

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


TOLERANCE = {"z_spread": dict(rel=0, abs=1e-12), "duration": dict(rel=0, abs=1e-9)}  # see module docstring


def assert_same_output(batch: list, scalar: list) -> None:
    """Exact equality for everything except floats, which may differ in the last bits."""
    def same(a, b, where, key):
        if isinstance(a, dict):
            assert isinstance(b, dict) and a.keys() == b.keys(), where
            for k in a:
                same(a[k], b[k], f"{where}.{k}", k)
        elif isinstance(a, list):
            assert isinstance(b, list) and len(a) == len(b), where
            for i, (x, y) in enumerate(zip(a, b)):
                same(x, y, f"{where}[{i}]", key)
        elif isinstance(a, float):
            tol = TOLERANCE.get(key, dict(rel=1e-12, abs=1e-14))
            assert type(b) is float and b == pytest.approx(a, **tol), where
        else:
            assert a == b, where

    same(batch, scalar, "records", None)


@st.composite
def books(draw):
    """A bonds file and a market: bullet and amortising bonds, some with a record date, a common
    settlement date (some bonds not yet issued, already matured, past their final record date or
    trading ex-coupon), mostly yield quotes with some price quotes, unknown ids and impossible
    yields mixed in, with or without a curve."""
    sheets = draw(st.lists(st.one_of(term_sheets(), amortizing_term_sheets(), record_date_term_sheets()),
                           min_size=1, max_size=30))
    sheets = [TermSheet.model_validate({**ts.model_dump(), "id": f"B{i}"}) for i, ts in enumerate(sheets)]
    lo = min(ts.issue_date for ts in sheets)
    span = (max(ts.maturity_date for ts in sheets) - lo).days
    settle = lo + timedelta(days=draw(st.integers(0, span)))
    quote = st.one_of(
        st.builds(lambda i, y: {"id": f"B{i}", "type": "yield", "value": y}, st.integers(0, len(sheets) - 1), yields),
        st.builds(lambda i, p: {"id": f"B{i}", "type": "clean_price", "value": p},
                  st.integers(0, len(sheets) - 1), st.floats(60, 140)),
        st.builds(lambda i, y: {"id": f"B{i}", "type": "yield", "value": y},
                  st.integers(0, len(sheets) - 1), st.sampled_from([-2.0, -12.0])),  # 1 + y/f <= 0 for some f
        st.just({"id": "NOPE", "type": "yield", "value": 0.07}),
    )
    quotes = draw(st.lists(quote, min_size=1, max_size=40))
    market = Market(settlement_date=settle, quotes=quotes, curve=draw(st.none() | curves))
    return {ts.id: ts for ts in sheets}, market


@settings(max_examples=150, deadline=None)
@given(books())
def test_batch_and_scalar_paths_give_the_same_records(book):
    sheets, market = book
    batch, n_batch = price_records(sheets, {}, market, batch=True)
    scalar, n_scalar = price_records(sheets, {}, market, batch=False)
    assert n_scalar == 0
    assert_same_output(batch, scalar)
    # every yield quote that priced came from the batch engine; nothing else did
    priced_yields = sum(1 for r in batch if "error" not in r and r["quote"]["type"] == "yield")
    assert n_batch == priced_yields


def test_all_yield_sample_book_goes_through_the_batch(tmp_path, capsys):
    """The sample bonds quoted by yield only (plus the two deliberate error cases), with the
    sample curve, through the command line both ways."""
    market = json.loads((SAMPLE / "market.json").read_text())
    market["quotes"] = [{"id": q["id"], "type": "yield", "value": 0.075} for q in market["quotes"]]
    path = tmp_path / "market.json"
    path.write_text(json.dumps(market))
    outputs = {}
    for name, flag in (("batch", []), ("scalar", ["--scalar"])):
        out = tmp_path / name
        assert cli.main(["run", "--bonds", str(SAMPLE / "bonds.json"), "--market", str(path), "--out", str(out)]
                        + flag) == 0
        outputs[name] = json.loads((out / "prices.json").read_text())
    text = capsys.readouterr().out
    assert "priced 10/12" in text and "(10 yield quotes by the batch engine)" in text
    assert "(0 yield quotes by the batch engine)" in text
    assert_same_output(outputs["batch"], outputs["scalar"])
    assert sum("error" in r for r in outputs["batch"]) == 2


def test_a_quote_the_batch_cannot_price_gets_the_scalar_error(tmp_path):
    """Matured, invalid yield and absurd yield: the batch hands each back to the scalar path,
    so the error text is the scalar pricer's, word for word."""
    sheets = {"M": TermSheet(id="M", issue_date=date(2015, 1, 15), maturity_date=date(2025, 1, 15), coupon_rate=0.07),
              "L": TermSheet(id="L", issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15), coupon_rate=0.07)}
    market = Market(settlement_date=date(2026, 12, 7), quotes=[
        {"id": "M", "type": "yield", "value": 0.07},
        {"id": "L", "type": "yield", "value": -2.0},
        {"id": "L", "type": "yield", "value": 0.07},
    ])
    batch, n = price_records(sheets, {}, market)
    assert n == 1 and "error" not in batch[2]
    assert "settlement 2026-12-07 on/after final payment" in batch[0]["error"]
    assert "invalid for frequency" in batch[1]["error"]
    assert_same_output(batch, price_records(sheets, {}, market, batch=False)[0])
