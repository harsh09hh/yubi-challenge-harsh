# Bond Pricing Engine — Yubi Engineering Campus Challenge, Problem 1

Deterministic, high-throughput fixed-rate bond pricer: term sheets + market quotes in,
clean/dirty price, accrued interest, yield, duration, convexity and DV01 out.

## Run it (one command)

```bash
make run
```

Builds the Docker image, prices the sample book, runs the full invariant test suite and a
benchmark on books of 1,000, 10,000 and 20,000 bonds. Finishes in well under 3 minutes.
Outputs land in `./results/`.

The sample book (`data/sample/`) has nine bonds covering all six day counts and both market
presets, including a SEBI NCD whose coupons roll off NSE holidays, one whose redemption falls on
a holiday, an amortising NCD repaying a quarter of its face each year, and an ACT/ACT ICMA
front stub. Two quotes are deliberately bad (an invalid term sheet,
an unknown id) to show that a bad record produces an error entry and never stops the batch.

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
dated from maturity like the coupons), `ACT/ACT SEBI` (see below). Rolls: `Unadjusted`,
`Following`, `ModifiedFollowing`, `Preceding`; they move the payment date only, never the
coupon amount. Calendars: `WEEKENDS_ONLY`, `IN_NSE`. Unknown fields are rejected.

Optional `market_convention` fills defaults for the fields a term sheet leaves out (fields
given explicitly always win):

| Preset | Fills |
|---|---|
| `SEBI_CORPORATE` | `day_count: ACT/ACT SEBI`, `calendar: IN_NSE`, `coupon_roll: Following`, `redemption_roll: Preceding` |
| `RBI_GSEC` | `day_count: 30/360`, `frequency: 2` |

**Amortising bonds**: optional `amortization`, the principal repaid before maturity:
```json
"amortization": [{"date": "2025-01-15", "principal_pct": 25}, {"date": "2026-01-15", "principal_pct": 25}]
```
* Each `date` must be one of the bond's coupon dates (unadjusted schedule), in strictly
  increasing order. Each `principal_pct` is a percentage of the **original** face and must be > 0.
* The percentages may sum to at most 100. **Whatever they leave unpaid is redeemed at
  maturity**, so the example above repays the last 50% at maturity. Listing the maturity date
  is allowed but not needed. Reaching 100% before maturity is rejected (that date would be the
  real maturity). A sum within 1e-9 of 100 counts as 100, so three entries of 100/3 work.
* Coupons and accrued interest run on the notional outstanding in each coupon period.
* **Prices, accrued interest and DV01 are per 100 of original face**, and so are price quotes
  in `market.json`. With half the principal repaid, on a coupon date at yield = coupon, the
  bond is worth 50. QuantLib's `AmortizingFixedRateBond` quotes per 100 of the notional
  outstanding at settlement (it would say 100): multiply our price by 100 / outstanding % to
  get its basis. `make parity` compares the two after exactly that conversion.
* A repayment due before maturity is paid with that date's coupon, so it follows
  `coupon_roll`. `redemption_roll` applies to the maturity date only, since SEBI's holiday
  rule for redemptions is written for the maturity date.

**Indian market conventions and their sources**

* SEBI circular [CIR/IMD/DF-1/122/2016](https://www.sebi.gov.in/legal/circulars/nov-2016/clarification-on-aspects-related-to-day-count-convention-for-debt-securities-issued-under-the-sebi-issue-and-listing-of-debt-securities-regulations-2008_33659.html)
  (Nov 11, 2016) and SEBI Master Circular [SEBI/HO/DDHS/PoD1/P/CIR/2023/119](https://www.sebi.gov.in/sebi_data/attachdocs/jul-2023/1688812243903.pdf),
  Chapter III:
  * Coupon due on a Sunday/holiday → paid the next working day; interest still runs only to
    the scheduled date, and later coupon dates keep the original schedule.
  * Redemption due on a Sunday/holiday → paid the previous working day. The circular's worked
    example (Table 1) still pays the full last coupon, so the amount is not cut.
  * Leap years: 366 days is the denominator "for the entire year" in which 29 February falls,
    whatever the coupon frequency. Implemented as `ACT/ACT SEBI`: days ÷ days in the coupon year
    (coupon years dated back from maturity). `tests/test_indian_conventions.py` reproduces both
    worked examples exactly, and QuantLib `ActualActual(ISMA, annual schedule)` checks it.
  * Payments only on days the Mumbai money market works.
* `IN_NSE` = NSE Debt Segment trading holidays: 2025 from [NSE/DS/65902](https://nsearchives.nseindia.com/content/circulars/DS65902.pdf),
  2026 from [NSE/DS/71968](https://nsearchives.nseindia.com/content/circulars/DS71968.pdf) plus
  15-Jan-2026 from [NSE/DS/72239](https://nsearchives.nseindia.com/content/circulars/DS72239.pdf).
  The 2026 list is identical to CCIL's [money-market holiday list](https://www.ccilindia.com/documents/d/ccil/holiday-list-2026).
  NSE had not published 2027 holidays when this was built, so 2027 has weekends only.
* RBI G-secs: "In India day count convention for G-Secs is 30/360", coupons half-yearly
  ([RBI, Government Securities Market in India – A Primer](https://www.rbi.org.in/commonman/english/scripts/FAQs.aspx?Id=711)).

`market.json`: one settlement date and a quote per bond
```json
{"settlement_date": "2026-12-07",
 "quotes": [{"id": "GSEC-718-2033", "type": "yield", "value": 0.0662},
            {"id": "NCD-AAA-905-2029", "type": "clean_price", "value": 101.25}]}
```
Quote types: `yield`, `clean_price`, `dirty_price` (prices as % of original face).

**Output**: `results/prices.json`, one record per quote. An invalid bond or quote yields an
`error` record and never aborts the batch.

## Compliance with the challenge mandates

| Mandate | Where it is met |
|---|---|
| One-command execution < 3 min | `make run` (Dockerfile `CMD`) |
| Strict dependency pinning | `uv.lock` (hash-locked), exact versions in `pyproject.toml`, pinned `uv` image |
| Invariant verification | `tests/test_invariants.py`, `tests/test_book.py`, `tests/test_quantlib_parity.py` → `results/junit.xml` |
| No hardcoding / out-of-sample | Property-based tests on random bonds; `make parity` checks 50,000 random bonds plus 10,000 random amortising bonds vs QuantLib → `results/parity.json` (two documented ACT/ACT ICMA/SEBI stub conventions where QuantLib differs are counted there and pinned in `tests/test_icma.py`) |
| Benchmarks | `make bench` → `results/benchmarks.json` (1k / 10k / 20k / 100k bonds: compile, cold and warm tick) |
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
* `book.py` — batch engine: whole book priced with `reduceat`, no per-bond loop. Everything
  that depends only on the settlement date (tradable bonds, future flows, discount times,
  accrued) is built on the first tick of a date and cached; later ticks only change yields, so
  a tick is one log per bond, one `exp` per future flow and a segmented sum.
* `pricing.py` — scalar reference pricer; the oracle the batch engine is tested against.
* `solver.py` — yield from price: Newton, with a guaranteed Brent fallback.
* `conventions/` — day counts and calendars as a registry: a new convention is one class.

## Other commands

```bash
make test      # unit + property + QuantLib parity tests
make bench     # benchmark at 1k/10k/20k/100k bonds → results/benchmarks.json (100k needs ~1.6 GB RAM)
make parity    # 50k random + 10k amortising bonds vs QuantLib → results/parity.json
make verify    # repo structure + SUBMISSION.md template / word-count check
make local     # everything without Docker (needs uv)
```
