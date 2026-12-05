"""`bondengine report` writes results/report.html, a static page of the JSON results.

The page must show exactly what is in prices.json: every priced quote with each number equal to
the record's value at the decimals shown, every error record with its message, and the
key-rate durations. Strings from the input are escaped, so an id or error message cannot inject
markup. The HTML is well formed, and the same results always give the same bytes.
"""

import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine import cli, report
from bondengine.report import PRICE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
VOID = {"meta", "br", "img", "input", "link", "hr"}
EX_TAG = "ex-coupon"


class Page(HTMLParser):
    """Collects every table's header and body cells as text, and checks that tags nest."""

    def __init__(self, html: str):
        super().__init__(convert_charrefs=True)
        self.tables: dict[str, dict[str, list[list[str]]]] = {}
        self.stack: list[str] = []
        self.table = self.section = self.row = self.cell = None
        self.feed(html)
        self.close()
        assert not self.stack, f"unclosed tags: {self.stack}"

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append(tag)
        if tag == "table":
            self.table = self.tables.setdefault(dict(attrs).get("id"), {"head": [], "body": []})
        elif tag in ("thead", "tbody"):
            self.section = "head" if tag == "thead" else "body"
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1] == tag, f"</{tag}> closes {self.stack[-3:]}"
        self.stack.pop()
        if tag in ("td", "th"):
            self.row.append("".join(self.cell))
            self.cell = None
        elif tag == "tr":
            self.table[self.section].append(self.row)

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def rows(self, table_id: str) -> list[dict[str, str]]:
        t = self.tables[table_id]
        (head,) = t["head"]
        return [dict(zip(head, r, strict=True)) for r in t["body"]]


def assert_shows(cell: str, value: float, decimals: int, scale: float) -> None:
    """The cell is the value at `decimals` places: off by at most half the last digit shown."""
    x = value * scale
    assert abs(float(cell.replace(",", "")) - x) <= 0.5 * 10.0 ** -decimals + 4e-16 * abs(x), (cell, value)


def assert_page_matches(page: Page, records: list[dict]) -> None:
    priced = [r for r in records if "error" not in r]
    errors = [r for r in records if "error" in r]
    has_curve = any("z_spread" in r for r in priced)
    if priced:
        rows = page.rows("prices-table")
        assert len(rows) == len(priced)
        for r, row in zip(priced, rows):
            ex = r["accrued"] < 0
            assert row["Bond"] == r["id"] + (EX_TAG if ex else "")
            for key, header, decimals, scale in PRICE_COLUMNS:
                if key == "z_spread" and not has_curve:
                    assert header not in row
                elif key in r:
                    assert_shows(row[header], r[key], decimals, scale)
                else:
                    assert row[header] == report.DASH
    else:
        assert "prices-table" not in page.tables
    if errors:
        rows = page.rows("errors-table")
        assert [(row["Bond"], row["Error"]) for row in rows] == [(r["id"], r["error"]) for r in errors]
    else:
        assert "errors-table" not in page.tables


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    """The sample book priced, with the committed benchmark and parity results beside it."""
    out = tmp_path_factory.mktemp("results")
    assert cli.run(SAMPLE / "bonds.json", SAMPLE / "market.json", out) == 0
    for name in ("benchmarks.json", "parity.json"):
        shutil.copy(ROOT / "results" / name, out / name)
    assert cli.main(["report", "--results", str(out)]) == 0
    return out


def test_sample_report_shows_every_record(sample):
    records = json.loads((sample / "prices.json").read_text())
    page = Page((sample / "report.html").read_text(encoding="utf-8"))
    assert_page_matches(page, records)
    assert {r["id"] for r in records if "error" in r} == {"BAD-DATES", "UNKNOWN-ID"}
    ex = next(row for row in page.rows("prices-table") if row["Bond"].startswith("NCD-SEBI-EX-2028"))
    assert ex["Bond"].endswith(EX_TAG)  # the bond the sample settles ex-coupon


def test_sample_report_shows_key_rate_durations(sample):
    records = [r for r in json.loads((sample / "prices.json").read_text()) if "error" not in r]
    rows = Page((sample / "report.html").read_text(encoding="utf-8")).rows("krd-table")
    assert [row["Bond"] for row in rows] == [r["id"] for r in records]
    for r, row in zip(records, rows):
        for k in r["key_rate_durations"]:
            assert_shows(row[f"{k['tenor_years']:.1f}y"], k["duration"], 4, 1.0)


def test_sample_report_shows_parity_and_benchmarks(sample):
    parity = json.loads((sample / "parity.json").read_text())
    bench = json.loads((sample / "benchmarks.json").read_text())
    page = Page((sample / "report.html").read_text(encoding="utf-8"))
    sets = {row["Set"]: row for row in page.rows("parity-table")}
    assert sets["Bullet bonds"]["Max dirty error"] == f"{parity['max_abs_dirty_price_error']:.2e}"
    assert sets["Bullet bonds"]["Compared"] == f"{parity['compared']:,}"
    assert sets["Off a zero curve"]["Max z-spread error"] == f"{parity['curve']['max_abs_z_spread_error']:.2e}"
    assert sets["With record dates"]["Max dirty error"] == f"{parity['record_date']['max_abs_dirty_price_error']:.2e}"
    dcs = {row["Day count"]: row for row in page.rows("parity-daycount-table")}
    assert dcs.keys() == parity["by_day_count"].keys()
    scaling = page.rows("scaling-table")
    assert [row["Bonds"] for row in scaling] == [f"{s['bonds']:,}" for s in bench["scaling"]]
    for s, row in zip(bench["scaling"], scaling):
        assert_shows(row["Warm tick p50 ms"], s["warm_tick_ms"]["p50"], 3, 1.0)


def test_report_carries_the_hash_the_cli_printed(tmp_path, capsys):
    assert cli.run(SAMPLE / "bonds.json", SAMPLE / "market.json", tmp_path) == 0
    digest = re.search(r"output sha256 ([0-9a-f]{16})", capsys.readouterr().out).group(1)
    report.write_report(tmp_path)
    assert f"<code>{digest}</code>" in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_report_is_deterministic(sample, tmp_path):
    for name in ("prices.json", "benchmarks.json", "parity.json"):
        shutil.copy(sample / name, tmp_path / name)
    report.write_report(tmp_path)
    assert (tmp_path / "report.html").read_bytes() == (sample / "report.html").read_bytes()


def test_input_strings_are_escaped():
    evil = '<script>alert("x")</script>'
    records = [
        {"id": evil, "settlement_date": "2026-12-07", "quote": {"id": evil, "type": "bad"}, "error": evil},
        {"id": "A&B <i>", "settlement_date": "2026-12-07", "quote": {"id": "A&B <i>", "type": "yield", "value": 0.07},
         "yield": 0.07, "dirty_price": 101.0, "accrued": 1.0, "clean_price": 100.0},
    ]
    html = report.render(records)
    assert "<script>alert" not in html and "<i>" not in html
    page = Page(html)
    assert page.rows("errors-table")[0]["Bond"] == evil
    assert page.rows("errors-table")[0]["Error"] == evil
    assert page.rows("prices-table")[0]["Bond"] == "A&B <i>"


def test_missing_benchmarks_and_parity_are_reported_not_fatal(tmp_path):
    assert cli.run(SAMPLE / "bonds.json", SAMPLE / "market.json", tmp_path) == 0
    (tmp_path / "parity.json").write_text("{not json")
    html = report.write_report(tmp_path).read_text(encoding="utf-8")
    assert "<code>benchmarks.json</code> was not found or could not be read" in html
    assert "<code>parity.json</code> was not found or could not be read" in html
    Page(html)


@pytest.mark.parametrize("content", [None, "{not json", '{"a": 1}', "[1, 2]"])
def test_unusable_prices_file_stops_without_writing(tmp_path, capsys, content):
    if content is not None:
        (tmp_path / "prices.json").write_text(content)
    assert cli.main(["report", "--results", str(tmp_path)]) == 2
    assert "ERROR" in capsys.readouterr().err
    assert not (tmp_path / "report.html").exists()


finite = st.floats(-1e9, 1e9, allow_nan=False)
# A fixed alphabet holding everything HTML treats specially, plus non-ASCII and whitespace.
# Drawing from all of unicode makes Hypothesis build its character tables on first use (~2 s),
# which fails its too-slow health check in a fresh container.
ALPHABET = "aZ09 -_./:;<>&\"'=!?#%()[]{}\\\t\néß€中न\U0001f600 "
text = st.text(st.sampled_from(ALPHABET), max_size=12)
OPTIONAL = ["convexity", "dv01", "macaulay_duration"]


@st.composite
def output_record(draw, with_curve: bool):
    """A record shaped like one in prices.json: priced with any finite numbers (sometimes a field
    missing) or an error with any message; ids and messages are arbitrary text."""
    rid = draw(text.filter(bool))
    rec = {"id": rid, "settlement_date": "2026-12-07",
           "quote": {"id": rid, "type": draw(st.sampled_from(["yield", "clean_price"])), "value": draw(finite)}}
    if draw(st.booleans()):
        rec["error"] = draw(text)
        return rec
    for key, *_ in PRICE_COLUMNS:
        if key != "z_spread" or with_curve:
            rec[key] = draw(finite)
    missing = draw(st.sampled_from([None] + OPTIONAL))
    if missing:
        del rec[missing]
    return rec


output_records = st.booleans().flatmap(lambda c: st.lists(output_record(c), max_size=5))


@given(output_records)
def test_page_shows_any_records_exactly(records):
    assert_page_matches(Page(report.render(records)), records)
