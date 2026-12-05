"""A static HTML page of a run's results, for reading in a browser.

    bondengine report --results results/

reads RESULTS/prices.json (required) and, when present, RESULTS/benchmarks.json and
RESULTS/parity.json, and writes RESULTS/report.html: every priced quote, every error, the
key-rate durations, the comparison against QuantLib and the benchmark.

The page is one file with inline CSS and a few lines of optional JavaScript that sort a table
when its header is clicked. It loads nothing from the network and needs no server. It shows
only what is in the JSON files and carries no timestamp, so the same results give the same
bytes. Every string taken from the input (ids, quotes, error messages) is HTML-escaped.
"""

from __future__ import annotations

import hashlib
import json
import math
from html import escape
from pathlib import Path
from typing import Any


class ReportError(Exception):
    """prices.json is missing or is not a list of records; no report is written."""


# Output field, column header, decimals shown, scale applied before formatting.
PRICE_COLUMNS = (
    ("clean_price", "Clean", 6, 1.0),
    ("dirty_price", "Dirty", 6, 1.0),
    ("accrued", "Accrued", 6, 1.0),
    ("yield", "Yield %", 4, 100.0),
    ("macaulay_duration", "Macaulay dur.", 4, 1.0),
    ("modified_duration", "Modified dur.", 4, 1.0),
    ("convexity", "Convexity", 4, 1.0),
    ("dv01", "DV01", 6, 1.0),
    ("z_spread", "Z-spread bp", 2, 1e4),
)

GLOSSARY = (
    ("Dirty", "what the buyer pays at settlement, per 100 of face value"),
    ("Accrued", "interest since the last coupon that the buyer pays the seller; negative when the "
                "bond trades ex-coupon (past its record date), because the seller keeps the next coupon"),
    ("Clean", "dirty minus accrued: the price the market quotes"),
    ("Yield", "yield to maturity, compounded once per coupon period"),
    ("Macaulay dur.", "present-value-weighted average time to the cash flows, in years"),
    ("Modified dur.", "percentage change in dirty price for a 1-point (100bp) change in yield"),
    ("Convexity", "curvature of price against yield: the second derivative of price over price"),
    ("DV01", "change in dirty price for a 1bp fall in yield, per 100 of face"),
    ("Z-spread", "constant spread over the zero curve that reprices the bond to its dirty price"),
    ("Key-rate durations", "duration with respect to a 1bp move of the zero curve at one key tenor"),
)

PARITY_SETS = (
    ((), "Bullet bonds"),
    (("amortizing",), "Amortising bonds"),
    (("curve",), "Off a zero curve"),
    (("record_date",), "With record dates"),
)

STYLE = """
:root { --bg: #fff; --fg: #1d2330; --muted: #5d6677; --line: #e2e5ea; --stripe: #f6f7f9;
        --accent: #2d5fa8; --bad: #a3261b; --tag: #fdf0d5; --tag-fg: #7a5200; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #15181e; --fg: #e3e6ec; --muted: #9aa3b2; --line: #2b3039; --stripe: #1b1f26;
          --accent: #7ea8e6; --bad: #f08a7e; --tag: #3b3120; --tag-fg: #f0cf8c; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1240px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 40px 0 8px; padding-top: 8px; border-top: 1px solid var(--line); }
h3 { font-size: 15px; margin: 20px 0 6px; }
p, li, dd { color: var(--muted); }
code { font: 13px ui-monospace, SFMono-Regular, Consolas, monospace; }
nav a { color: var(--accent); margin-right: 16px; text-decoration: none; }
.summary { display: flex; flex-wrap: wrap; gap: 8px 28px; margin: 16px 0 0; padding: 0; list-style: none; }
.summary li { color: var(--fg); }
.summary b { font-variant-numeric: tabular-nums; }
.wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 14px; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { text-align: left; font-weight: 600; position: sticky; top: 0; background: var(--bg); }
td.n, th.n { text-align: right; }
tbody tr:nth-child(even) { background: var(--stripe); }
table.sortable th { cursor: pointer; user-select: none; }
table.sortable th[data-dir="asc"]::after { content: " \\25B2"; font-size: 10px; }
table.sortable th[data-dir="desc"]::after { content: " \\25BC"; font-size: 10px; }
td.err { color: var(--bad); white-space: normal; }
.tag { background: var(--tag); color: var(--tag-fg); border-radius: 4px; padding: 1px 6px;
       margin-left: 8px; font-size: 12px; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 16px; margin: 8px 0; }
dt { font-weight: 600; }
dd { margin: 0; }
footer { margin-top: 48px; color: var(--muted); font-size: 13px; }
"""

# Click a header to sort its table; click again to reverse. Numbers sort as numbers.
SCRIPT = """
document.querySelectorAll("table.sortable th").forEach(th => th.addEventListener("click", () => {
  const body = th.closest("table").tBodies[0], col = th.cellIndex;
  const dir = th.dataset.dir === "asc" ? "desc" : "asc";
  th.closest("tr").querySelectorAll("th").forEach(h => delete h.dataset.dir);
  th.dataset.dir = dir;
  const key = r => { const t = r.cells[col].textContent.replace(/,/g, "");
                     const n = parseFloat(t); return isNaN(n) ? t : n; };
  const rows = [...body.rows].sort((a, b) => {
    const x = key(a), y = key(b);
    const c = typeof x === typeof y ? (x < y ? -1 : x > y ? 1 : 0) : (typeof x === "number" ? -1 : 1);
    return dir === "asc" ? c : -c;
  });
  rows.forEach(r => body.appendChild(r));
}));
"""

DASH = "—"


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def fmt(x: Any, decimals: int, scale: float = 1.0, group: bool = False) -> str:
    """A fixed-point number, or a dash for anything that is not a finite number."""
    if not _is_number(x):
        return DASH
    return f"{x * scale:{',' if group else ''}.{decimals}f}"


def fmt_sci(x: Any) -> str:
    return f"{x:.2e}" if _is_number(x) else DASH


def _get(d: Any, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _table(headers: list[tuple[str, bool]], rows: list[list[tuple[str, bool]]], table_id: str,
           sortable: bool = True) -> str:
    """headers and cells are (escaped html, is numeric) pairs."""
    cls = ' class="sortable"' if sortable else ""
    head = "".join(f'<th{" class=n" if n else ""}>{h}</th>' for h, n in headers)
    body = "".join(
        "<tr>" + "".join(f'<td{" class=n" if n else ""}>{c}</td>' for c, n in row) + "</tr>" for row in rows
    )
    return (f'<div class="wrap"><table id="{table_id}"{cls}><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def _quote_text(q: Any) -> str:
    if isinstance(q, dict) and _is_number(q.get("value")) and q.get("type") in ("yield", "clean_price", "dirty_price"):
        if q["type"] == "yield":
            return f"yield {fmt(q['value'], 4, 100)}%"
        return f"{q['type'].replace('_', ' ')} {fmt(q['value'], 6)}"
    return json.dumps(q, sort_keys=True, ensure_ascii=False)


def _id_text(r: dict) -> str:
    return r["id"] if isinstance(r.get("id"), str) else json.dumps(r.get("id"))


def _prices_section(records: list[dict]) -> str:
    priced = [r for r in records if "error" not in r]
    has_curve = any("z_spread" in r for r in priced)
    cols = [c for c in PRICE_COLUMNS if has_curve or c[0] != "z_spread"]
    headers = [("Bond", False), ("Quote", False)] + [(escape(h), True) for _, h, _, _ in cols]
    rows = []
    for r in priced:
        ex = _is_number(r.get("accrued")) and r["accrued"] < 0
        tag = '<span class="tag">ex-coupon</span>' if ex else ""
        rows.append([(escape(_id_text(r)) + tag, False), (escape(_quote_text(r.get("quote"))), False)]
                    + [(fmt(r.get(k), d, s), True) for k, _, d, s in cols])
    out = ["<h2 id=\"prices\">Prices and risk</h2>"]
    if rows:
        out.append("<p>Prices are per 100 of face value. Click a column header to sort.</p>")
        out.append(_table(headers, rows, "prices-table"))
    else:
        out.append("<p>No quote was priced.</p>")

    errors = [r for r in records if "error" in r]
    if errors:
        out.append(f"<h3>Quotes that could not be priced ({len(errors)})</h3>")
        out.append("<p>Each bad quote gets an error record; the rest of the batch is still priced.</p>")
        rows = [[(escape(_id_text(r)), False), (escape(_quote_text(r.get("quote"))), False),
                 (f'<span class="err">{escape(str(r["error"]))}</span>', False)] for r in errors]
        out.append(_table([("Bond", False), ("Quote", False), ("Error", False)], rows, "errors-table"))
    return "".join(out)


def _krd_section(records: list[dict]) -> str:
    with_krd = [r for r in records if "error" not in r and isinstance(r.get("key_rate_durations"), list)]
    if not with_krd:
        return ""
    tenors = [k.get("tenor_years") for k in with_krd[0]["key_rate_durations"] if isinstance(k, dict)]
    headers = [("Bond", False)] + [(f"{fmt(t, 1)}y" if _is_number(t) else DASH, True) for t in tenors]
    rows = []
    for r in with_krd:
        by_tenor = {k.get("tenor_years"): k.get("duration") for k in r["key_rate_durations"] if isinstance(k, dict)}
        rows.append([(escape(_id_text(r)), False)] + [(fmt(by_tenor.get(t), 4), True) for t in tenors])
    return ("<h2 id=\"krd\">Key-rate durations</h2>"
            "<p>Each column bumps the zero curve by 1bp at one key tenor, fading linearly to zero at the "
            "neighbouring key tenors (flat beyond the first and last). A row sums to the bond's "
            "duration under a parallel shift of the curve.</p>"
            + _table(headers, rows, "krd-table"))


def _parity_section(parity: dict | None) -> str:
    out = ["<h2 id=\"parity\">Accuracy against QuantLib</h2>"]
    if not isinstance(parity, dict):
        out.append("<p><code>parity.json</code> was not found or could not be read; "
                   "<code>make parity</code> writes it.</p>")
        return "".join(out)
    out.append(f"<p>Random bonds priced by this engine and by {escape(str(parity.get('reference', 'QuantLib')))}; "
               "errors are absolute, per 100 of face value.</p>")
    rows, known = [], []
    for path, name in PARITY_SETS:
        s = _get(parity, *path) if path else parity
        if not isinstance(s, dict):
            continue
        rows.append([(escape(name), False), (fmt(s.get("cases"), 0, group=True), True),
                     (fmt(s.get("compared"), 0, group=True), True),
                     (fmt_sci(s.get("max_abs_dirty_price_error")), True),
                     (fmt_sci(s.get("max_abs_accrued_error")), True),
                     (fmt_sci(s.get("max_abs_z_spread_error", s.get("curve_max_abs_z_spread_error"))), True)])
        diffs = _get(s, "not_compared_known_convention_differences")
        diffs = diffs.get("cases", diffs) if isinstance(diffs, dict) else None
        if isinstance(diffs, dict):
            known += [(name, str(k), v) for k, v in diffs.items() if k != "see"]
    out.append(_table([("Set", False), ("Cases", True), ("Compared", True), ("Max dirty error", True),
                       ("Max accrued error", True), ("Max z-spread error", True)], rows, "parity-table"))

    by_dc = parity.get("by_day_count")
    if isinstance(by_dc, dict):
        out.append("<h3>Bullet bonds by day count</h3>")
        out.append(_table([("Day count", False), ("Cases", True), ("Max dirty error", True)],
                          [[(escape(str(dc)), False), (fmt(_get(v, "cases"), 0, group=True), True),
                            (fmt_sci(_get(v, "max_abs_dirty_price_error")), True)] for dc, v in by_dc.items()],
                          "parity-daycount-table"))
    if known:
        out.append("<h3>Cases left out of the comparison</h3>"
                   "<p>Documented conventions on which QuantLib and this engine differ by design "
                   "(see the README).</p><ul>")
        out += [f"<li>{escape(name)}: {escape(k)}: <b>{fmt(v, 0, group=True)}</b></li>" for name, k, v in known]
        out.append("</ul>")
    return "".join(out)


def _bench_section(bench: dict | None) -> str:
    out = ["<h2 id=\"bench\">Performance</h2>"]
    if not isinstance(bench, dict):
        out.append("<p><code>benchmarks.json</code> was not found or could not be read; "
                   "<code>make bench</code> writes it.</p>")
        return "".join(out)
    env = bench.get("environment") if isinstance(bench.get("environment"), dict) else {}
    work = bench.get("workload") if isinstance(bench.get("workload"), dict) else {}
    env_text = "; ".join(f"{k}: {v}" for k, v in env.items())
    out.append(f"<p>Measured on: {escape(env_text)}.</p>")
    n = work.get("bonds")
    out.append('<ul class="summary">')
    out += [
        f"<li>Warm tick at {fmt(n, 0, group=True)} bonds: <b>{fmt(_get(bench, 'batch_per_tick_ms', 'p50'), 3)} ms</b>"
        f" p50, {fmt(_get(bench, 'batch_per_tick_ms', 'p99'), 3)} ms p99</li>",
        f"<li>First tick on a new date: <b>{fmt(bench.get('batch_cold_tick_ms'), 1)} ms</b></li>",
        f"<li>Throughput: <b>{fmt(bench.get('batch_bonds_per_second'), 0, group=True)}</b> bonds/s</li>",
        f"<li>Speed-up over the scalar pricer: <b>{fmt(bench.get('speedup_vs_scalar'), 1)}x</b></li>",
        f"<li>Largest batch vs scalar difference: <b>{fmt_sci(bench.get('max_abs_diff_batch_vs_scalar'))}</b></li>",
    ]
    out.append("</ul>")
    scaling = bench.get("scaling")
    if isinstance(scaling, list):
        rows = [[(fmt(s.get("bonds"), 0, group=True), True), (fmt(s.get("future_cash_flows"), 0, group=True), True),
                 (fmt(s.get("compile_s"), 3), True), (fmt(s.get("book_build_s"), 3), True),
                 (fmt(s.get("cold_tick_ms"), 3), True), (fmt(_get(s, "warm_tick_ms", "p50"), 3), True),
                 (fmt(_get(s, "warm_tick_ms", "p99"), 3), True), (fmt(s.get("warm_ns_per_future_flow"), 2), True),
                 (fmt(s.get("bonds_per_second"), 0, group=True), True)]
                for s in scaling if isinstance(s, dict)]
        out.append("<h3>Scaling</h3>"
                   "<p>Compiling turns term sheets into cash-flow arrays once; a tick reprices the whole "
                   "book at new yields. Times in seconds (s) and milliseconds (ms).</p>")
        out.append(_table([("Bonds", True), ("Future cash flows", True), ("Compile s", True), ("Book build s", True),
                           ("Cold tick ms", True), ("Warm tick p50 ms", True), ("Warm tick p99 ms", True),
                           ("ns per future flow", True), ("Bonds/s", True)], rows, "scaling-table"))
    if work:
        out.append(f"<p>Workload: {escape('; '.join(f'{k}: {v}' for k, v in work.items()))}.</p>")
    return "".join(out)


def render(records: list[dict], benchmarks: dict | None = None, parity: dict | None = None,
           digest: str | None = None) -> str:
    """The report page for these output records. `digest` is the sha256 prefix the CLI printed."""
    priced = [r for r in records if "error" not in r]
    settles = sorted({str(r["settlement_date"]) for r in records if r.get("settlement_date") is not None})
    ex = sum(1 for r in priced if _is_number(r.get("accrued")) and r["accrued"] < 0)
    summary = [
        f"<li>Settlement: <b>{escape(', '.join(settles) or DASH)}</b></li>",
        f"<li>Quotes: <b>{len(records)}</b></li>",
        f"<li>Priced: <b>{len(priced)}</b></li>",
        f"<li>Errors: <b>{len(records) - len(priced)}</b></li>",
    ]
    if ex:
        summary.append(f"<li>Trading ex-coupon: <b>{ex}</b></li>")
    if digest:
        summary.append(f"<li>prices.json sha256: <code>{escape(digest)}</code></li>")
    glossary = "".join(f"<dt>{escape(t)}</dt><dd>{escape(d)}</dd>" for t, d in GLOSSARY)
    krd = _krd_section(records)
    nav = ('<nav><a href="#prices">Prices</a>' + ('<a href="#krd">Key-rate durations</a>' if krd else "")
           + '<a href="#parity">Accuracy</a><a href="#bench">Performance</a><a href="#glossary">Glossary</a></nav>')
    return "".join([
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Bond pricing report</title>",
        f"<style>{STYLE}</style></head><body><main>",
        "<h1>Bond pricing report</h1>",
        "<p>Results of <code>bondengine run</code>, read from <code>results/prices.json</code>.</p>",
        nav,
        f'<ul class="summary">{"".join(summary)}</ul>',
        _prices_section(records),
        krd,
        _parity_section(parity),
        _bench_section(benchmarks),
        f'<h2 id="glossary">Glossary</h2><dl>{glossary}</dl>',
        "<footer>Written by <code>bondengine report</code> from the JSON files in <code>results/</code>; "
        "it contains nothing that is not in them.</footer>",
        f"</main><script>{SCRIPT}</script></body></html>\n",
    ])


def _optional_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_report(results_dir: Path) -> Path:
    """Read the JSON results in `results_dir` and write report.html next to them."""
    prices_path = results_dir / "prices.json"
    try:
        text = prices_path.read_text(encoding="utf-8")
        records = json.loads(text)
    except OSError as e:
        raise ReportError(f"cannot read {prices_path}: {e.strerror or e}; run `bondengine run` first") from None
    except ValueError as e:
        raise ReportError(f"{prices_path} is not valid JSON: {e}") from None
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ReportError(f"{prices_path} must hold a JSON list of records")
    # the CLI hashes the payload it wrote, without the final newline
    digest = hashlib.sha256(text.removesuffix("\n").encode()).hexdigest()[:16]
    page = render(records, _optional_json(results_dir / "benchmarks.json"),
                  _optional_json(results_dir / "parity.json"), digest)
    out = results_dir / "report.html"
    out.write_bytes(page.encode())
    return out
