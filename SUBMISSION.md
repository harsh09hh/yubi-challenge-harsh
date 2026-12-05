# Submission Header: Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** TODO

<!--
Harsh: write every section in your own words; reviewers read this right
before your defense. Hard limit 800 words (make verify counts them;
HTML comments like this one are not counted). Fill numbers from results/*.json.
-->

## 1. Problem Definition

<!-- What a pricing engine must do; what "deterministic" and "high-throughput" mean here;
your reading of "price elasticity of demand" = sensitivity of price to yield
(duration, convexity, DV01) and why. -->

## 2. Solution Approach with Use Case

<!-- Step by step from the user's view: submit term sheets -> send quotes -> get prices/risk.
Decision trade-offs: compile-once vs compute-per-call; float64 vs Decimal; Newton+Brent. -->

## 3. User Interface Design

<!-- CLI + JSON contract (README). Mention the API if you add FastAPI. -->

## 4. System Architecture & Technical Approach

<!-- Formula: DF_k = (1+y/f)^(-f t_k). Compile/price split, flattened arrays,
reduceat/bincount, day-count registry, scalar oracle vs batch engine. -->

## 5. Invariants, Concurrency & Edge Conditions

<!-- clean + accrued = dirty; accrued = 0 on coupon dates; price strictly decreasing in yield;
convexity > 0; price->yield->price round trip; par at y = c; batch == scalar to 1e-12.
Edge cases: stubs, EOM, 31st under 30/360, zero coupon, negative yields, invalid input. -->

Edge cases tested by name in `tests/test_edge_cases.py`, each under all six day counts at
yields of −1%, 7% and 25%, through the scalar pricer, batch engine, solver, zero curve and
QuantLib: settlement on the issue date, the day before maturity and a coupon date; Feb-29
issue and maturity, with and without end-of-month; a one-day stub; a 50-year monthly bond;
zero coupon; clean prices of 40 and 150; yields at or below −frequency (rejected).
Input: malformed, non-UTF-8 or NaN JSON, a wrong shape or a bad settlement date stops the
run (exit 2, nothing written); duplicate ids, unknown ids, invalid term sheets and malformed
quotes become error records while the rest of the batch is priced.

## 6. Empirical Benchmarks & Performance Metrics

<!-- From results/benchmarks.json and results/parity.json. State machine, Python, numpy, seed. -->

## 7. Trade-Off Analysis & Scalability Limits

<!-- Bottleneck at 10x: compile step (~200 us/bond, Python) and memory of flattened flows.
Remediation: shard by bond across processes, cache compiled books, Numba for the kernel. -->

## 8. AI Assistance Audit Log

<!-- Tools used. Real incident (keep it, it happened):
The AI-written first version timed discounting from settlement as yf(settle, next coupon).
The 1,500-case Hypothesis parity test against QuantLib failed: a zero-coupon 30/360 bond settling
30-Jul priced at 40.9600 vs QuantLib 40.9346. Diagnosis: under 30/360, yf(30-Jul, 31-Jul) = 0
because day 31 is treated as 30, yet a day of interest remains. Fix: time to next coupon =
(period start -> coupon) - (period start -> settle), consistent with accrued interest.
After the fix: max error 1e-11 over 50,000 random bonds. -->
