IMAGE ?= yubi-bond-engine
RESULTS := $(CURDIR)/results

.PHONY: run test bench parity report verify verify-strict local docker-test clean

## run: build the container and run everything end-to-end (pricing + tests + benchmark)
run:
	docker build -t $(IMAGE) .
	mkdir -p $(RESULTS)
	docker run --rm -v $(RESULTS):/app/results $(IMAGE)

## local: same as run, without Docker (needs uv)
local:
	uv sync --frozen
	uv run bondengine run
	uv run pytest
	uv run python bench/bench.py --sizes 1000,10000,20000 --ticks 20
	uv run bondengine report

test:
	uv run pytest

## bench: 1k / 10k / 20k / 100k bonds (100k needs ~1.6 GB RAM) -> results/benchmarks.json
bench:
	uv run python bench/bench.py --sizes 1000,10000,20000,100000 --ticks 30

## parity: 50,000 random bonds + 10,000 amortising + 10,000 on zero curves + 10,000 with record dates vs QuantLib -> results/parity.json
parity:
	uv run python scripts/parity.py --n 50000 --n-amortizing 10000 --n-curve 10000 --n-record 10000

## report: results/*.json -> results/report.html (static page, open it in a browser)
report:
	uv run bondengine report

verify:
	uv run python scripts/verify_submission.py

## verify-strict: run this right before you freeze the commit
verify-strict:
	uv run python scripts/verify_submission.py --strict

clean:
	rm -rf results/*.json results/*.xml results/*.html .pytest_cache .hypothesis
