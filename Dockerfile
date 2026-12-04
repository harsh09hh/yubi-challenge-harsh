# Reproducible image: interpreter, uv and every Python package are pinned.
# TODO(harsh): pin the base image by digest before submitting:
#   docker pull python:3.12-slim && docker inspect --format='{{index .RepoDigests 0}}' python:3.12-slim
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

COPY --from=ghcr.io/astral-sh/uv:0.11.32@sha256:df4cae8f3a96d175e2e5f992e597550000edbe78fdc2594d5cd8de1a217f504c /uv /usr/local/bin/uv

ENV UV_FROZEN=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1 \
    HYPOTHESIS_PROFILE=ci \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock ./
RUN uv sync --no-install-project

COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY bench ./bench
COPY data ./data
COPY README.md SUBMISSION.md ./
RUN uv sync

# Default: price the sample book, run the invariant suite, run a quick benchmark.
# Evaluators can price their own data:
#   docker run --rm -v "$PWD/mydata:/data" -v "$PWD/results:/app/results" bond-engine \
#       bondengine run --bonds /data/bonds.json --market /data/market.json --out results
CMD ["sh", "-c", "bondengine run && pytest -q && python bench/bench.py --bonds 20000 --ticks 20 > /dev/null && cat results/benchmarks.json"]
