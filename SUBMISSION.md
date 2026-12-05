# Submission Header: Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** TODO

<!--
DRAFT by Claude (5-Dec-2026), assembled from results/*.json, README.md and AI_AUDIT_NOTES.md.
Harsh: rewrite every section in your own words; reviewers read this right before your
defense. Delete this comment and the DRAFT line below when done. Hard limit 800 words
(make verify counts them; HTML comments are not counted). Every number below is from
results/benchmarks.json, results/parity.json or the 5-Dec Docker run on the VPS.
-->

**DRAFT: Harsh to rewrite in his own words.**

## 1. Problem Definition

Price fixed-rate bonds from term sheets and market quotes (yield or price): clean and dirty
price, accrued interest, yield, duration, convexity, DV01. Deterministic means the same input
gives the same bytes on a machine (across CPUs, equal to a few ulps). High-throughput means
repricing a whole book per market tick. I read "price elasticity of demand" as the price's
sensitivity to yield: modified duration, convexity and DV01, plus key-rate durations and a
z-spread when a zero curve is given.

## 2. Solution Approach with Use Case

A desk loads its book once (`bonds.json`: dates, coupon, frequency, day count, calendar, or a
`SEBI_CORPORATE` / `RBI_GSEC` preset), then sends `market.json` per tick: settlement date,
quotes and optionally a curve. `make run` writes `results/prices.json`: one record per quote,
or an error record that never stops the batch. Trade-offs: cash flows depend only on the term
sheet, so they are compiled once and a tick is pure array arithmetic; float64 instead of
Decimal, since errors stay near 1e-11 per 100 face and numpy vectorises `exp`/`log`; Newton
for speed, Brent as a guaranteed fallback.

## 3. User Interface Design

A CLI over a documented JSON contract (README); amortisation schedules and record dates are
optional fields. The console prints a table and the output's SHA-256.

## 4. System Architecture & Technical Approach

Dirty = Σ CF_k · (1 + y/f)^(−f·t_k), where t_1 is the coupon period less the accrued fraction
(consistent with accrued interest, also under 30/360) and later t_k add whole periods.
`compile.py` builds read-only arrays per bond; `book.py` flattens the book and caches
everything that depends only on the settlement date, so a tick is one `log` per bond, one
`exp` per future flow and a `reduceat` sum. `pricing.py` is the scalar oracle the batch is
tested against. Day counts (six, including SEBI's Actual/Actual) and calendars are a registry.

## 5. Invariants, Concurrency & Edge Conditions

Property tests (Hypothesis, derandomised in CI) on random bonds: clean + accrued = dirty;
accrued 0 on coupon dates; price strictly decreasing in yield; convexity > 0; price→yield→price
round trip; par at y = coupon; batch = scalar to 1e-12. 522 tests in all. Concurrency:
single-threaded by design; compiled bonds are read-only, so a book can be shared across
processes without locks.

Edge cases, by name in `tests/test_edge_cases.py`, under all six day counts and through every
pricing path: settlement on issue, on a coupon date and the day before maturity; Feb-29
dates; a one-day stub; a 50-year monthly bond; zero coupon; clean prices of 40 and 150;
yields of −1% and 25%. Malformed or NaN JSON stops the run (exit 2, nothing written); unknown
or duplicate ids, invalid term sheets and impossible yields become error records while the
batch continues.

## 6. Empirical Benchmarks & Performance Metrics

Docker image on a 2-vCPU x86-64 Linux VPS, Python 3.12.16, numpy 2.5.5, one thread, seed 42.

| Bonds | Compile | Cold tick | Warm tick p50 / p99 |
|---|---|---|---|
| 1,000 | 0.10 s | 1.3 ms | 0.15 / 0.19 ms |
| 20,000 | 2.05 s | 26 ms | 2.67 / 3.03 ms |
| 100,000 | 12.1 s | 125 ms | 13.7 / 14.5 ms |

At 20,000 bonds: 7.5 million bonds per second, 422× the scalar pricer, max |batch − scalar|
5.7e-14. Against QuantLib 1.44 on 50,000 random bonds: max dirty-price error 8.7e-12
(p99 1.3e-12), accrued 1.4e-14. Amortising, zero-curve (z-spread 4.9e-13) and record-date
sets: all below 1e-11. Cold `make run`: 83 s.

## 7. Trade-Off Analysis & Scalability Limits

The warm tick is linear (about 3.8 ns per future cash flow), so 1M bonds would take about
140 ms. The limits are elsewhere: compiling is per-bond Python (~110 µs, about 2 minutes for
1M), the flattened flows need about 16 GB at 1M, and z-spreads and key-rate durations are
solved bond by bond. Remedies: shard the book across processes, cache compiled books, solve
z-spreads in a vectorised Newton. Not modelled: record dates moved by holidays and 2027 NSE
holidays (unpublished).

## 8. AI Assistance Audit Log

Tools: Claude Code. Every AI change was checked against QuantLib, property tests or a
primary source. Real incidents:

- The first version timed discounting as yf(settle, next coupon). The parity test failed: a
  zero-coupon 30/360 bond settling 30-Jul priced 40.9600 vs QuantLib 40.9346, because
  yf(30-Jul, 31-Jul) = 0 under 30/360. Fix: period minus accrued fraction.
- AI assumed batch and scalar agree to 1e-12 in every field. Hypothesis found key-rate
  durations 1.3e-12 apart: a 1bp finite difference amplifies rounding. Tolerances are now
  derived per field.
- An AI claim of bit-reproducible output held on one laptop only; the VPS printed another
  hash, since numpy picks SIMD kernels per CPU.
