"""Pre-submission checks: run `make verify` before every push.

Catches the mistakes an automated evaluator would fail you for: missing files,
SUBMISSION.md headings out of template order, over the 800-word limit,
placeholder text left in, README missing the one-command run.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["README.md", "SUBMISSION.md", "Dockerfile", "src", "tests", "uv.lock", "pyproject.toml"]
HEADINGS = [
    "1. Problem Definition",
    "2. Solution Approach",
    "3. User Interface Design",
    "4. System Architecture & Technical Approach",
    "5. Invariants, Concurrency & Edge Conditions",
    "6. Empirical Benchmarks & Performance Metrics",
    "7. Trade-Off Analysis & Scalability Limits",
    "8. AI Assistance Audit Log",
]
HEADER_FIELDS = ["Candidate Name:", "Institution & Roll Identifier:", "GitHub Repository Link:", "Target Commit Hash:"]
MAX_WORDS = 800


def main(strict: bool) -> int:
    problems: list[str] = []
    for f in REQUIRED:
        if not (ROOT / f).exists():
            problems.append(f"missing {f}")

    sub = (ROOT / "SUBMISSION.md").read_text() if (ROOT / "SUBMISSION.md").exists() else ""
    pos = -1
    for h in HEADINGS:
        i = sub.find(h)
        if i < 0:
            problems.append(f"SUBMISSION.md: heading missing: {h!r}")
        elif i < pos:
            problems.append(f"SUBMISSION.md: heading out of order: {h!r}")
        pos = max(pos, i)
    for field in HEADER_FIELDS:
        if field not in sub:
            problems.append(f"SUBMISSION.md: header field missing: {field!r}")
    # The higher of two counts: words with letters or digits, and whitespace-separated tokens
    # (what `wc -w` reports, which also counts table pipes, arrows and bullets).
    text = re.sub(r"<!--.*?-->", "", sub, flags=re.S)
    words = max(len(re.findall(r"[A-Za-z0-9][\w.%/+-]*", text)), len(text.split()))
    print(f"SUBMISSION.md: {words}/{MAX_WORDS} words")
    if words > MAX_WORDS:
        problems.append(f"SUBMISSION.md is {words} words (limit {MAX_WORDS})")
    if strict and re.search(r"TODO|DRAFT|\[(Full Name|URL|College Name)", sub):
        problems.append("SUBMISSION.md still contains TODO / DRAFT / template placeholders")

    readme = (ROOT / "README.md").read_text() if (ROOT / "README.md").exists() else ""
    if "make run" not in "\n".join(readme.splitlines()[:25]):
        problems.append("README.md: `make run` not in the first 25 lines")

    for p in problems:
        print("FAIL", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(strict="--strict" in sys.argv))
