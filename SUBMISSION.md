# Submission Header: Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Harsh Vardhan Singh
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE8155
**GitHub Repository Link:** https://github.com/harsh09hh/yubi-challenge-harsh
**Target Commit Hash:** 1e0642a36d9b1c8e93029304a369745caef0f354

## 1. Problem Definition

Given fixed-rate bonds and a quote for each (yield or price), return clean and dirty price,
accrued interest, yield, duration, convexity and DV01, plus z-spreads off a zero curve. I read
"deterministic" as same input, same bytes out on one machine (across CPUs, within a few ulps),
and "high-throughput" as repricing the whole book every tick. "Price elasticity of demand" I took as price sensitivity to yield: duration,
convexity and DV01.

## 2. Solution Approach with Use Case

For a desk holding Indian corporate bonds and G-secs:

1. Describe the bonds once in `bonds.json`, or lean on a `SEBI_CORPORATE` / `RBI_GSEC` preset.
2. Each tick, send `market.json`: settlement date, a yield or price per bond, optional curve.
3. `make run` compiles the term sheets once and prices every quote.
4. `results/prices.json` gets one record per quote, or an error record.

Trade-offs: compile once, since cash flows depend only on the term sheet. float64 over Decimal: about 1e-11 per 100 face against QuantLib, and numpy
vectorises `exp` and `log`. Newton for speed, Brent as a guaranteed fallback.

## 3. User Interface Design

A command-line tool; the JSON contract is in the README. It prints a table and the output's
SHA-256. `make run` also writes `results/report.html`, a static page (no server) of every
price, error, QuantLib comparison and benchmark, in sortable tables.

## 4. System Architecture & Technical Approach

Dirty price = Σ CF_k (1 + y/f)^(−f t_k), where t_1 is the coupon period minus the accrued
fraction (consistent with accrued interest under 30/360) and each later t_k adds a period.
`compile.py` turns a term sheet into read-only arrays. `book.py` concatenates the book and
caches what depends only on the settlement date, so a tick is one `log` per bond, one `exp`
per future flow and a `reduceat` sum: a fixed number of vector operations, no Python loop per
bond. `pricing.py` is the scalar pricer the batch is tested against; day counts and calendars
sit in a registry.

## 5. Invariants, Concurrency & Edge Conditions

Hypothesis property tests on random bonds: clean + accrued = dirty, zero accrued on coupon
dates, price strictly falling in yield, positive convexity, price→yield→price round trip, par
when yield equals coupon, batch equal to scalar within 1e-12. 534 tests in all. Single-threaded
on purpose; compiled bonds are read-only, so a book splits across processes without locks.

`tests/test_edge_cases.py` runs each edge case under all six day counts: settling on issue, on
a coupon date and the day before maturity; Feb-29 dates; a one-day stub; zero coupon; clean
prices of 40 and 150; yields of −1% and 25%. Malformed JSON stops the run; unknown ids and
invalid term sheets become error records.

## 6. Empirical Benchmarks & Performance Metrics

Docker on a 2-vCPU x86-64 Linux VPS, Python 3.12.16, numpy 2.5.5, one thread, seed 42. Book:
random bullet bonds maturing 30 days to 30 years after settlement, coupons 4–12%,
annual to quarterly, four day counts; yields 5–10%, moved about 5bp per tick.

A warm tick takes 2.67 ms p50 (3.03 ms p99) at 20,000 bonds and 13.7 ms (14.5 ms) at
100,000; the first tick on a new date takes 26 and 125 ms, compiling 2.05 and 12.1 s.
At 20,000 bonds that is 7.5 million bonds a second, 422 times the scalar pricer, at most 5.7e-14
apart. Against QuantLib 1.44 on 50,000 random bonds the worst dirty-price error was 8.7e-12;
amortising, zero-curve and record-date sets stay under 1e-11. A cold `make run` took 92 s.

## 7. Trade-Off Analysis & Scalability Limits

The main trade is memory for speed: flat flows and a cached state per settlement date keep
Python out of the tick, but 100,000 bonds need about 1.6 GB. The
tick scales linearly (3.8 ns per future flow, roughly 140 ms for a million bonds). At 10x the
limits are compiling (per-bond Python, two minutes for a million), memory (about 16 GB) and
z-spreads solved bond by bond. Remedies: shard the book across processes, cache compiled
books, vectorise the z-spread solve.

## 8. AI Assistance Audit Log

I used Claude Code (Anthropic's Claude models). It drafted most of the code, tests and this
write-up; everything was checked against QuantLib, property tests or the regulator's text.
It got these wrong:

- It timed discounting as yf(settle, next coupon). Parity failed on a zero-coupon 30/360 bond
  settling 30 July: 40.9600 against QuantLib's 40.9346, since yf(30-Jul, 31-Jul) is zero under
  30/360. Fix: period minus accrued fraction.
- It called the output bit-for-bit reproducible. My VPS printed a different hash from my
  laptop: numpy picks SIMD kernels per CPU.
