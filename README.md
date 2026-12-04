# Bond Pricing Engine — Yubi Engineering Campus Challenge, Problem 1

Deterministic, high-throughput fixed-rate bond pricer: term sheets + market quotes in,
clean/dirty price, accrued interest, yield, duration, convexity and DV01 out.

## Run it (one command)

```bash
make run
```

Builds the Docker image, prices the sample book, runs the full invariant test suite and a
20,000-bond benchmark. Finishes in well under 3 minutes. Outputs land in `./results/`.

Without `make`: `docker build -t yubi-bond-engine . && docker run --rm -v "$PWD/results:/app/results" yubi-bond-engine`

## Price your own data

```bash
docker run --rm -v "$PWD/mydata:/data" -v "$PWD/results:/app/results" yubi-bond-engine \
    bondengine run --bonds /data/bonds.json --market /data/market.json --out results
```

**Input contract**

`bonds.json`: a list of term sheets
```json
{"id": "GSEC-718-2033", "issue_date": "2023-07-24", "maturity_date": "2033-07-24",
 "coupon_rate": 0.0718, "frequency": 2, "day_count": "30/360",
 "face_value": 100, "calendar": "WEEKENDS_ONLY",
 "coupon_roll": "Unadjusted", "redemption_roll": "Unadjusted", "end_of_month": false}
```
Only `id`, `issue_date`, `maturity_date`, `coupon_rate` are required. Day counts: `ACT/365F`,
`ACT/360`, `30/360` (Bond Basis), `30E/360`, `ACT/ACT ICMA` (ICMA Rule 251: a regular coupon
period is exactly 1/frequency; a front stub is measured against its notional regular period,
dated from maturity like the coupons). Rolls: `Unadjusted`, `Following`,
`ModifiedFollowing`, `Preceding`. Unknown fields are rejected.

`market.json`: one settlement date and a quote per bond
```json
{"settlement_date": "2026-12-07",
 "quotes": [{"id": "GSEC-718-2033", "type": "yield", "value": 0.0662},
            {"id": "NCD-AAA-905-2029", "type": "clean_price", "value": 101.25}]}
```
Quote types: `yield`, `clean_price`, `dirty_price` (prices as % of face).

**Output**: `results/prices.json`, one record per quote. An invalid bond or quote yields an
`error` record and never aborts the batch.

## Compliance with the challenge mandates

| Mandate | Where it is met |
|---|---|
| One-command execution < 3 min | `make run` (Dockerfile `CMD`) |
| Strict dependency pinning | `uv.lock` (hash-locked), exact versions in `pyproject.toml`, pinned `uv` image |
| Invariant verification | `tests/test_invariants.py`, `tests/test_book.py`, `tests/test_quantlib_parity.py` → `results/junit.xml` |
| No hardcoding / out-of-sample | Property-based tests on random bonds; `make parity` checks 50,000 random bonds vs QuantLib → `results/parity.json` (two documented ACT/ACT ICMA stub conventions where QuantLib differs are counted there and pinned in `tests/test_icma.py`) |
| Benchmarks | `make bench` → `results/benchmarks.json` |
| Frozen commit | CI on every push (`.github/workflows/ci.yml`); `make verify-strict` before freezing |

## Architecture

```
term sheet ──► compile (once, cached) ──► CompiledBond arrays ──► BondBook (flattened)
                 schedule, rolls,            pay dates, amounts,        │
                 coupon amounts              cumulative year fracs      ▼
market tick ─────────────────────────────────────────────► vectorised price / accrued
```

* `compile.py` — the core idea: a bond's cash flows depend only on its term sheet, so they
  are built once. Repricing a market tick is pure array arithmetic.
* `book.py` — batch engine: whole book priced with `reduceat` / `bincount`, no per-bond loop.
* `pricing.py` — scalar reference pricer; the oracle the batch engine is tested against.
* `solver.py` — yield from price: Newton, with a guaranteed Brent fallback.
* `conventions/` — day counts and calendars as a registry: a new convention is one class.

## Other commands

```bash
make test      # unit + property + QuantLib parity tests
make bench     # benchmark → results/benchmarks.json
make parity    # 50k random bonds vs QuantLib → results/parity.json
make verify    # repo structure + SUBMISSION.md template / word-count check
make local     # everything without Docker (needs uv)
```
