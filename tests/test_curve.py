"""Zero-curve pricing, z-spread and key-rate durations (src/bondengine/curve.py)."""

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from bondengine import cli, pricing, solver
from bondengine import curve as zc
from bondengine.compile import compile_bond
from bondengine.termsheet import TermSheet
from conftest import bond_and_settle, curves, spreads, yields

SETTLE = date(2026, 12, 7)


def _curve(tenors, rates) -> zc.ZeroCurve:
    return zc.ZeroCurve(tenors_years=tenors, zero_rates=rates, compounding="continuous")


def _zero_bond(days_to_maturity: int) -> tuple:
    """Zero-coupon bond paying 100 exactly days_to_maturity after SETTLE."""
    ts = TermSheet(id="Z", issue_date=SETTLE - timedelta(days=10), coupon_rate=0.0, frequency=1,
                   maturity_date=SETTLE + timedelta(days=days_to_maturity), day_count="ACT/365F")
    return compile_bond(ts), days_to_maturity / 365


# --- the curve itself ---------------------------------------------------------------------------

def test_zero_rate_is_linear_between_tenors_and_flat_outside():
    c = _curve([1.0, 3.0, 10.0], [0.05, 0.06, 0.08])
    t = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 6.5, 10.0, 40.0])
    assert c.zero_rate(t) == pytest.approx([0.05, 0.05, 0.05, 0.055, 0.06, 0.07, 0.08, 0.08], abs=1e-15)


@pytest.mark.parametrize("bad, message", [
    ({"tenors_years": [1, 2], "zero_rates": [0.05]}, "2 tenors_years but 1 zero_rates"),
    ({"tenors_years": [2, 1], "zero_rates": [0.05, 0.06]}, "strictly increasing"),
    ({"tenors_years": [1, 1], "zero_rates": [0.05, 0.06]}, "strictly increasing"),
    ({"tenors_years": [-1, 1], "zero_rates": [0.05, 0.06]}, "strictly increasing"),
    ({"tenors_years": [1, 2], "zero_rates": [0.05, float("nan")]}, "finite"),
    ({"tenors_years": [1, 2], "zero_rates": [6.5, 7.0]}, "decimals"),
    ({"tenors_years": [], "zero_rates": []}, "at least 1"),
    ({"tenors_years": [1], "zero_rates": [0.05], "compounding": "annual"}, "continuous"),
    ({"tenors_years": [1], "zero_rates": [0.05], "compounding": "continuous", "shift": 1}, "Extra inputs"),
])
def test_invalid_curves_are_rejected(bad, message):
    with pytest.raises(ValidationError, match=message):
        zc.ZeroCurve.model_validate({"compounding": "continuous", **bad})


# --- pricing ------------------------------------------------------------------------------------

def test_zero_coupon_bond_discounts_at_the_interpolated_rate():
    b, t = _zero_bond(4 * 365)  # 4y: halfway between the 3y and 5y nodes
    c = _curve([3.0, 5.0], [0.06, 0.07])
    assert zc.dirty_price(b, c, SETTLE) == pytest.approx(100 * math.exp(-0.065 * 4), rel=1e-15)
    assert zc.dirty_price(b, c, SETTLE, 0.01) == pytest.approx(100 * math.exp(-0.075 * 4), rel=1e-15)


@given(bond_and_settle(day_counts=["ACT/365F"]), yields)
def test_flat_curve_matches_the_yield_pricer(bs, y):
    """With an ACT/365F bond the yield pricer's discount times are also days/365, so a
    flat continuous curve at r = f*log(1 + y/f) must give the yield price. Ties the curve
    pricer to the one QuantLib checks on 50,000 bonds."""
    ts, s = bs
    b = compile_bond(ts)
    r = ts.frequency * math.log1p(y / ts.frequency)
    assert zc.dirty_price(b, _curve([1.0], [r]), s) == pytest.approx(pricing.dirty_price(b, s, y), rel=1e-12)


@given(bond_and_settle(), curves, spreads, spreads)
def test_price_strictly_decreasing_in_spread(bs, c, s1, s2):
    ts, s = bs
    b = compile_bond(ts)
    lo, hi = sorted([s1, s2])
    if hi - lo > 1e-6:
        assert zc.dirty_price(b, c, s, lo) > zc.dirty_price(b, c, s, hi)


# --- z-spread -----------------------------------------------------------------------------------

@given(st.one_of(bond_and_settle(), bond_and_settle(amortizing=True)), curves, spreads)
def test_z_spread_round_trip(bs, c, z):
    ts, s = bs
    b = compile_bond(ts)
    target = zc.dirty_price(b, c, s, z)
    assert solver.z_spread_from_dirty(b, c, s, target) == pytest.approx(z, abs=1e-9)


def test_z_spread_on_flat_curve_is_the_rate_gap():
    b, _ = _zero_bond(3 * 365)
    c = _curve([1.0, 10.0], [0.06, 0.06])
    target = 100 * math.exp(-0.0725 * 3)
    assert solver.z_spread_from_dirty(b, c, SETTLE, target) == pytest.approx(0.0125, abs=1e-13)


@pytest.mark.parametrize("target", [1e-6, 1.0, 400.0])
def test_z_spread_solves_extreme_prices(target):
    ts = TermSheet(id="L", issue_date=date(2024, 3, 15), maturity_date=date(2054, 3, 15), coupon_rate=0.07)
    b = compile_bond(ts)
    c = _curve([1.0, 30.0], [0.05, 0.07])
    z = solver.z_spread_from_dirty(b, c, SETTLE, target)
    assert zc.dirty_price(b, c, SETTLE, z) == pytest.approx(target, rel=1e-10)


@pytest.mark.parametrize("target", [0.0, -5.0, float("nan"), 1e300])
def test_impossible_prices_raise(target):
    """1e300 on a 30-day bond needs a spread whose discount factor overflows float64:
    the bracket must stop with an error, not loop or return inf."""
    b, _ = _zero_bond(30)
    with pytest.raises(solver.SpreadSolveError):
        solver.z_spread_from_dirty(b, _curve([1.0], [0.05]), SETTLE, target)


# --- key-rate durations -------------------------------------------------------------------------

def test_bump_shapes_are_triangles_that_add_up_to_one():
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 4.0, 20.0, 30.0, 45.0])
    w = zc.key_rate_weights(t)
    assert w.sum(axis=0) == pytest.approx(np.ones(len(t)), abs=1e-15)
    assert w[0, :3].tolist() == [1.0, 1.0, 1.0]  # flat below the first key
    assert w[:2, 3].tolist() == [0.5, 0.5]  # 0.75y: halfway between 0.5y and 1y
    assert w[3:5, 5].tolist() == [0.5, 0.5]  # 4y: halfway between 3y and 5y
    assert w[7:9, 6].tolist() == [pytest.approx(2 / 3), pytest.approx(1 / 3)]  # 20y: a third of the way 15y -> 30y
    assert w[-1, -2:].tolist() == [1.0, 1.0]  # flat above the last key


@pytest.mark.parametrize("years, keys", [(2, {2.0: 1.0}), (4, {3.0: 0.5, 5.0: 0.5}), (40, {30.0: 1.0})])
def test_zero_bond_key_rate_durations(years, keys):
    """A single flow at time t loads only the keys around t, each by sinh(w * bp * t) / bp
    (the exact central difference of exp(-w * bp * t)), and no other key moves at all."""
    b, t = _zero_bond(years * 365)
    krd = zc.key_rate_durations(b, _curve([1.0, 10.0], [0.05, 0.07]), SETTLE, 0.01)
    expected = [math.sinh(keys.get(k, 0.0) * zc.BUMP * t) / zc.BUMP for k in zc.KEY_TENORS]
    assert krd == pytest.approx(expected, rel=1e-9, abs=0.0)


@given(st.one_of(bond_and_settle(), bond_and_settle(amortizing=True)), curves, spreads)
def test_key_rate_durations_sum_to_effective_duration(bs, c, z):
    """The bump shapes add up to a parallel shift, so the KRDs add up to the effective
    duration. Central differences differ from it by at most bp^2 * t_max^2 / 8 relative
    (third-order term of sinh), under 1e-5 for any bond up to 89y."""
    ts, s = bs
    b = compile_bond(ts)
    krd = zc.key_rate_durations(b, c, s, z)
    assert krd.sum() == pytest.approx(zc.effective_duration(b, c, s, z), rel=1e-5)


@given(st.one_of(bond_and_settle(), bond_and_settle(amortizing=True)), curves, spreads)
def test_key_rate_durations_match_the_analytic_derivative(bs, c, z):
    """Bump-and-reprice vs the exact derivative -dP/dz_k / P = sum(w_k * t * PV) / P:
    relative error bp^2 * t^2 / 6 from the central difference, plus about n * eps / 2bp
    (< 1e-9 for n < 1000 flows) of rounding in P(-1bp) - P(+1bp).
    Also: every key is >= 0 (no flow is negative), and a key whose left neighbour is at or
    beyond the last cash flow is exactly 0."""
    ts, s = bs
    b = compile_bond(ts)
    cf, t, zr = zc.flows(b, c, s)
    pv = cf * np.exp(-(zr + z) * t)
    exact = (zc.key_rate_weights(t) * t * pv).sum(axis=1) / pv.sum()
    krd = zc.key_rate_durations(b, c, s, z)
    assert krd == pytest.approx(exact, rel=1e-5, abs=1e-9)
    assert np.all(krd >= 0)
    beyond = np.concatenate([[False], zc.KEY_TENORS[:-1] >= t[-1]])  # previous key at/after the last flow
    assert np.all(krd[beyond] == 0.0)


# --- command line -------------------------------------------------------------------------------

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def _run_with_market(tmp_path, market: dict) -> tuple[int, Path]:
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "market.json"
    path.write_text(json.dumps(market))
    out = tmp_path / "out"
    return cli.run(SAMPLE / "bonds.json", path, out), out / "prices.json"


def test_without_a_curve_records_are_unchanged(tmp_path):
    """The curve is optional: without it no record gains curve fields, and every other
    field is exactly what the run with the curve produced."""
    market = json.loads((SAMPLE / "market.json").read_text())
    code, with_curve = _run_with_market(tmp_path / "a", market)
    del market["curve"]
    code2, without = _run_with_market(tmp_path / "b", market)
    assert code == code2 == 0
    a, b = json.loads(with_curve.read_text()), json.loads(without.read_text())
    for ra, rb in zip(a, b):
        assert "z_spread" not in rb and "key_rate_durations" not in rb
        assert rb == {k: v for k, v in ra.items() if k not in ("z_spread", "key_rate_durations")}


def test_an_invalid_curve_stops_the_run(tmp_path, capsys):
    market = json.loads((SAMPLE / "market.json").read_text())
    market["curve"]["zero_rates"][3] = 5.95  # percent instead of decimal
    code, prices = _run_with_market(tmp_path, market)
    assert code == 2 and not prices.exists()
    assert "curve: Value error, zero rates are decimals" in capsys.readouterr().err
