# Bond Pricing Engine — Yubi Engineering Campus Challenge, Problem 1

Deterministic, high-throughput fixed-rate bond pricer: term sheets + market quotes in,
clean/dirty price, accrued interest, yield, duration, convexity and DV01 out; with a zero
curve, also each bond's z-spread over it and its key-rate durations.

## Run it (one command)

```bash
make run
```

Builds the Docker image, prices the sample book, runs the full invariant test suite and a
benchmark on books of 1,000, 10,000 and 20,000 bonds. Finishes in well under 3 minutes.
Outputs land in `./results/`.

To read the results, open `results/report.html` in a browser. It is one static file: every
priced quote with its risk numbers, the error records, key-rate durations, the comparison
against QuantLib and the benchmark, in tables you can sort by clicking a header. It needs no
server and loads nothing from the network. `bondengine report` (or `make report`) rebuilds it
from whatever JSON is in `results/`.

The sample book (`data/sample/`) has ten bonds covering all six day counts and both market
presets, including a SEBI NCD whose coupons roll off NSE holidays, one whose redemption falls on
a holiday, one trading ex-coupon on the settlement date (past its record date), an amortising
NCD repaying a quarter of its face each year, and an ACT/ACT ICMA front stub. Two quotes are deliberately bad (an invalid term sheet,
an unknown id) to show that a bad record produces an error entry and never stops the batch.
The sample market also carries a zero curve. Its rates are illustrative, not a published
curve; they exist to show the z-spread and key-rate duration output.

Without `make`: `docker build -t yubi-bond-engine . && docker run --rm -v "$PWD/results:/app/results" yubi-bond-engine`

## Price your own data

```bash
docker run --rm -v "$PWD/mydata:/data" -v "$PWD/results:/app/results" yubi-bond-engine \
    bondengine run --bonds /data/bonds.json --market /data/market.json --out results
```

Yield quotes are priced together by the batch engine in one vectorised pass; price quotes
need a yield solve per bond, so they are priced one at a time. `--scalar` prices everything
one at a time instead. The output is the same either way, to rounding (about 2e-16 relative
on the sample book; `tests/test_cli_paths.py`). On 20,000 random bonds quoted by yield, without
a curve, pricing takes 0.7 s instead of 2.4 s, and compiling the term sheets (2.8 s) is then the
larger cost. With a curve it takes 4.6 s instead of 6.7 s, since each bond's z-spread and
key-rate durations are still solved one bond at a time. These are medians of three runs, in
Docker on the 2-CPU Linux machine that produced `results/benchmarks.json`.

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
| `SEBI_CORPORATE` | `day_count: ACT/ACT SEBI`, `calendar: IN_NSE`, `coupon_roll: Following`, `redemption_roll: Preceding`, `record_date_days: 15` |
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

**Record dates (ex-coupon trading)**: optional `record_date_days`, default 0 (no record date).
```json
"record_date_days": 15
```
* Each payment's record date is its scheduled (unadjusted) date minus that many calendar
  days. The holder at the end of the record date receives the payment.
* Settling on or before the record date is cum: the buyer gets the payment. Settling after
  it is ex: the payment stays with the seller, the price leaves it out, and accrued interest
  is negative, minus the interest from settlement to the coupon date. Later payments are
  discounted exactly as before.
* The whole payment goes ex, principal included, since SEBI's rule covers "repayment of
  principal" too. Settling after the final record date is an error record: nothing is left
  to buy.
* It must be shorter than the shortest regular coupon period, so each period has a cum part.
* The record date is not moved for holidays. Offer documents commonly add that a record date
  on a trading holiday becomes the next trading day or a date the issuer notifies; that is
  issue-specific and not modelled.
* QuantLib's `exCouponPeriod` counts its ex date as ex, so `make parity` gives it
  `record_date_days - 1` days. QuantLib counts back from the paid date rather than the
  scheduled one; the two coincide on the unadjusted schedules `make parity` draws, so a
  holiday-rolled payment's record date is checked by our own tests only
  (`tests/test_indian_conventions.py`). Its ex-coupon rule covers coupons only, so an amortising bond
  settled after a principal repayment's record date is counted as a known difference there,
  and `tests/test_record_date.py` checks those cases against the cum price instead.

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
* SEBI (Issue and Listing of Non-Convertible Securities) Regulations, 2021, regulation 23(7),
  inserted by the [2024 amendment](https://www.sebi.gov.in/legal/regulations/jul-2024/securities-and-exchange-board-of-india-issue-and-listing-of-non-convertible-securities-amendment-regulations-2024_84775.html)
  (SEBI/LAD-NRO/GN/2024/190, 10-Jul-2024): the record date is fifteen days before the due
  date of interest or principal. Hence `record_date_days: 15` in `SEBI_CORPORATE`.
* `IN_NSE` = NSE Debt Segment trading holidays: 2025 from [NSE/DS/65902](https://nsearchives.nseindia.com/content/circulars/DS65902.pdf),
  2026 from [NSE/DS/71968](https://nsearchives.nseindia.com/content/circulars/DS71968.pdf) plus
  15-Jan-2026 from [NSE/DS/72239](https://nsearchives.nseindia.com/content/circulars/DS72239.pdf).
  The 2026 list is identical to CCIL's [money-market holiday list](https://www.ccilindia.com/documents/d/ccil/holiday-list-2026).
  NSE had not published 2027 holidays when this was built, so 2027 has weekends only.
* RBI G-secs: "In India day count convention for G-Secs is 30/360", coupons half-yearly
  ([RBI, Government Securities Market in India – A Primer](https://www.rbi.org.in/commonman/english/scripts/FAQs.aspx?Id=711)).
  The same primer describes a one-day shut period before each payment during which the
  security cannot be traded, so no G-sec trade settles ex-coupon. `RBI_GSEC` sets no record
  date, and settlement inside the shut period is not rejected.

`market.json`: one settlement date and a quote per bond
```json
{"settlement_date": "2026-12-07",
 "quotes": [{"id": "GSEC-718-2033", "type": "yield", "value": 0.0662},
            {"id": "NCD-AAA-905-2029", "type": "clean_price", "value": 101.25}]}
```
Quote types: `yield`, `clean_price`, `dirty_price` (prices as % of original face).

**Zero curve (optional)**: add a `curve` to `market.json`:
```json
"curve": {"tenors_years": [0.5, 1, 2, 5, 10, 30],
          "zero_rates": [0.056, 0.0575, 0.0595, 0.063, 0.0655, 0.068],
          "compounding": "continuous"}
```
* Zero rates are continuously compounded decimals (only `continuous` is accepted, so a
  curve quoted another way cannot be misread). Tenors are years from settlement, at least
  0 and strictly increasing. Between tenors the zero rate is linear in time; before the
  first tenor and after the last it stays flat.
* A cash flow paid on date d is discounted by `exp(-(z(t) + s) * t)` with
  `t = (d - settlement) / 365` (ACT/365F), whatever the bond's own day count. The curve is
  market data with its own time axis; the bond's day count still sets coupon amounts and
  accrued interest. d is the actual payment date, after any holiday roll.
* `z_spread` is the s, one constant added to every zero rate, that makes the curve
  reproduce the bond's market dirty price (Newton, then Brent, as for yields).
* `key_rate_durations`: at each key tenor (0.5, 1, 2, 3, 5, 7, 10, 15, 30y) bump the zero
  curve by 1bp, falling linearly to zero at the neighbouring keys (the 0.5y bump stays
  1bp below 0.5y and the 30y bump above 30y), reprice up and down at the bond's z-spread,
  and report `(P(-1bp) - P(+1bp)) / (2 * P * 1bp)`. The nine bumps add up to a parallel
  1bp shift, so the key-rate durations add up to the effective duration
  (`tests/test_curve.py` checks this, and the exact derivative, on random bonds).
* An invalid curve stops the run (exit code 2) before anything is priced, since every
  z-spread would depend on it.

**Output**: `results/prices.json`, one record per quote, strict JSON with LF line endings on
every OS (the hash printed after a run is of this file). With a curve, each priced record
also has `z_spread` (decimal) and `key_rate_durations` (a list of `{"tenor_years", "duration"}`,
durations in years).

**Report**: `bondengine report --results results` reads `prices.json` and, if present,
`benchmarks.json` and `parity.json`, and writes `report.html` beside them. It shows only what
is in those files, with no timestamp, so the same results give the same bytes, and it escapes
every string taken from the input. A missing or unreadable `prices.json` stops it with exit
code 2; a missing benchmark or parity file is noted on the page. `tests/test_report.py` checks
that every number on the page equals its record at the decimals shown.

**Bad input**
* A whole file that cannot be used stops the run with exit code 2 and a one-line message,
  before anything is priced or written. That covers a file that is missing, not UTF-8 or not
  valid JSON (`NaN`, `Infinity` and numbers that overflow, such as `1e400`, are not JSON
  numbers), a bonds file that is not a list, and a market file without a valid
  `settlement_date`, a `quotes` list or a valid `curve`. A UTF-8 byte-order mark is fine.
* A bad record only spoils itself: the quote gets an `error` record and the rest of the batch
  is priced. That covers an unknown id, an invalid term sheet, an **id defined more than once
  in the bonds file (all its definitions are rejected, since which one was meant is
  unknowable)**, a quote that is not an object or lacks a valid `id`, `type` or finite
  `value`, a yield at or below −frequency (where 1 + y/f ≤ 0), and a price no yield or
  z-spread can reach. Extra fields in a quote are ignored; extra fields in a term sheet are
  rejected.
* A bonds-file entry no quote can name (not an object, or no string `id`) is reported on stderr.

## Compliance with the challenge mandates

| Mandate | Where it is met |
|---|---|
| One-command execution < 3 min | `make run` (Dockerfile `CMD`) |
| Strict dependency pinning | `uv.lock` (hash-locked), exact versions in `pyproject.toml`, pinned `uv` image |
| Invariant verification | `tests/test_invariants.py`, `tests/test_book.py`, `tests/test_cli_paths.py`, `tests/test_curve.py`, `tests/test_edge_cases.py`, `tests/test_record_date.py`, `tests/test_quantlib_parity.py` → `results/junit.xml` |
| No hardcoding / out-of-sample | Property-based tests on random bonds; `make parity` checks 50,000 random bonds, 10,000 random amortising bonds, 10,000 bonds on random zero curves (price and z-spread) and 10,000 bonds with record dates, about half settled ex-coupon, vs QuantLib → `results/parity.json` (two documented ACT/ACT ICMA/SEBI stub conventions where QuantLib differs are counted there and pinned in `tests/test_icma.py`, and principal past its record date, above) |
| Benchmarks | `make bench` → `results/benchmarks.json` (1k / 10k / 20k / 100k bonds: compile, cold and warm tick) |
| Readable results | `results/report.html`, written by `make run` (`bondengine report`) |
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
* `book.py` — batch engine: whole book priced (and its duration, convexity and DV01
  computed) with `reduceat`, no per-bond loop. Everything
  that depends only on the settlement date (tradable bonds, future flows, discount times,
  accrued) is built on the first tick of a date and cached; later ticks only change yields, so
  a tick is one log per bond, one `exp` per future flow and a segmented sum.
* `cli.py` — input validation, then yield quotes through `book.py` in one batch and price
  quotes through `solver.py` + `pricing.py`.
* `report.py` — the static HTML page of the results (`results/report.html`).
* `pricing.py` — scalar reference pricer; the oracle the batch engine is tested against.
* `curve.py` — pricing off a zero curve, and key-rate durations by bump and reprice.
* `solver.py` — yield and z-spread from price: Newton, with a guaranteed Brent fallback.
* `conventions/` — day counts and calendars as a registry: a new convention is one class.

## Other commands

```bash
make test      # unit + property + QuantLib parity tests
make bench     # benchmark at 1k/10k/20k/100k bonds → results/benchmarks.json (100k needs ~1.6 GB RAM)
make parity    # 50k random + 10k amortising + 10k zero-curve + 10k record-date bonds vs QuantLib → results/parity.json
make report    # results/*.json → results/report.html (open it in a browser)
make verify    # repo structure + SUBMISSION.md template / word-count check
make local     # everything without Docker (needs uv)
```
