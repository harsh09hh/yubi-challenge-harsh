IMAGE ?= yubi-bond-engine
RESULTS := $(CURDIR)/results

.PHONY: run test bench parity verify verify-strict local docker-test clean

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
	uv run python bench/bench.py

test:
	uv run pytest

bench:
	uv run python bench/bench.py --bonds 20000 --ticks 30

## parity: 50,000 random bonds + 10,000 amortising bonds vs QuantLib -> results/parity.json
parity:
	uv run python scripts/parity.py --n 50000 --n-amortizing 10000

verify:
	uv run python scripts/verify_submission.py

## verify-strict: run this right before you freeze the commit
verify-strict:
	uv run python scripts/verify_submission.py --strict

clean:
	rm -rf results/*.json results/*.xml .pytest_cache .hypothesis
