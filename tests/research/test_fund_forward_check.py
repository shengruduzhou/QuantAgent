"""The check of 400 readings: the draw, what the readers get, and the one comparison."""
from __future__ import annotations

import hashlib
import io
import socket

import numpy as np
import pandas as pd
import pytest
import requests

from scripts import fund_forward_check as check

app = check.app
PERIODS = pd.to_datetime(["2025-06-30", "2025-09-30", "2025-12-31"])


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No test reaches the network, also when the guard it is about has been removed."""
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail(f"the test asked the network for {a[0]}"))


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """Tables of 300 names and three reports each; the first report became usable inside the registered sample."""
    u0, g = tmp_path / "u0", np.random.default_rng(0)
    tables = u0 / "fundamentals/fwd_20261225/tables"
    tables.mkdir(parents=True)
    names = [f"{600000 + i}.SH" for i in range(149)] + ["900901.SH"] + [f"{i:06d}.SZ" for i in range(1, 150)] + ["920001.BJ"]
    f = pd.DataFrame([(s, p) for s in names for p in PERIODS], columns=["symbol", "report_period"])
    f["announcementId"] = [str(10_000 + i) for i in range(len(f))]
    f["available_at"] = f["report_period"].map(dict(zip(PERIODS, pd.to_datetime(["2025-08-29", "2025-11-03", "2026-04-30"]))))
    f["report_type"] = f["report_period"].map(dict(zip(PERIODS, ["semiannual", "q3", "annual"])))
    f["document_url"] = [f"finalpage/{a}.PDF" for a in f["announcementId"]]
    f["document_sha256"] = [hashlib.sha256(a.encode()).hexdigest() for a in f["announcementId"]]
    for field in check.FIELDS:
        f[field] = g.integers(10**6, 10**9, len(f)).astype(float)
    f.loc[f.index % 50 == 0, "net_profit_parent"] = np.nan
    f.to_parquet(tables / "first_reported_values.parquet", index=False)
    monkeypatch.setattr(app, "U0", u0)
    monkeypatch.setattr(app, "BOOK", tmp_path / "book")
    monkeypatch.setattr(app, "uncommitted", lambda: "")
    monkeypatch.setattr(app, "finished_statements", lambda before: [tables.parent])
    monkeypatch.setattr(app, "damaged", lambda folder: [])
    return tables


def answer(sample: pd.DataFrame, wrong: int = 0, unread: int = 0) -> pd.DataFrame:
    rows = [{"row_id": r.row_id, "filing_value": f"{r.value:.0f}", "printed": f"{r.value:,.0f}", "unit": "元", "quote": f"总资产 {r.value:,.0f}", "note": "主表"}
            for r in sample.itertuples()]
    for row in rows[:wrong]:
        row.update(filing_value="7", printed="7", quote="总资产 7")
    for row in rows[wrong:wrong + unread]:
        row.update(filing_value="", printed="", unit="", quote="", note="读不清")
    return pd.DataFrame(rows, columns=check.gates.ANSWER_COLUMNS)


def drawn() -> tuple[dict, pd.DataFrame]:
    draw = check.the_draw()
    return draw, check.sample_of(draw)


def answered(monkeypatch, **mistakes) -> None:
    draw, sample = drawn()
    root = check.root_of(draw)
    (root / "a/001").mkdir(parents=True, exist_ok=True)
    (root / "a/001/answers.csv").write_text("raw")
    answer(sample, **mistakes).to_csv(root / "checked.csv", index=False)
    monkeypatch.setattr(check, "run_tool", lambda *a: None)
    check.main(["finish", "--readers", "a=x,b=y,c=z"])


def test_the_sample_is_the_smallest_hashes_of_the_right_readings(desk):
    check.main(["draw", "--date", "20261226"])
    draw, sample = drawn()
    table = pd.read_parquet(desk / "first_reported_values.parquet")
    allowed = table[(table["available_at"] > "2025-08-29") & ~table["symbol"].isin(["900901.SH", "920001.BJ"])]
    everything = [(hashlib.sha256(f"3|{r.announcementId}|{x}".encode()).hexdigest(), check.gates.row_id(r.announcementId, x))
                  for r in allowed.itertuples() for x in check.FIELDS if pd.notna(getattr(r, x))]
    assert draw["metrics"]["population"] == len(everything) and draw["metrics"]["seed"] == 3
    assert draw["metrics"]["row_ids"] == [i for _, i in sorted(everything)[:400]] == sample["row_id"].tolist()
    asked = pd.read_csv(check.root_of(draw) / "asked.csv", dtype=str)
    assert list(asked) == check.gates.LIST_COLUMNS and len(asked) == 400                    # no value, no vendor, nothing else
    assert "values" not in draw["metrics"] and not any(str(int(v)) in (check.root_of(draw) / "asked.csv").read_text() for v in sample["value"][:50])


def test_the_program_that_draws_is_committed_first(desk, monkeypatch):
    monkeypatch.setattr(app, "uncommitted", lambda: " M scripts/fund_forward_check.py")
    with pytest.raises(SystemExit):
        check.main(["draw", "--date", "20261226"])


@pytest.mark.parametrize(("wrong", "unread", "verdict"), [(0, 0, "PASS"), (2, 0, "PASS"), (1, 1, "PASS"), (3, 0, "FAIL"), (2, 1, "FAIL")])
def test_at_most_two_wrong_and_what_nobody_can_read_is_wrong(desk, monkeypatch, wrong, unread, verdict):
    check.main(["draw", "--date", "20261226"])
    answered(monkeypatch, wrong=wrong, unread=unread)
    check.main(["count"])
    told = app.entries("check.count")
    assert [e["verdict"] for e in told] == [verdict] and told[0]["metrics"]["wrong"] == wrong + unread
    with pytest.raises(SystemExit):                                              # once
        check.main(["count"])


def test_the_answers_are_in_the_ledger_before_they_are_compared(desk, monkeypatch):
    check.main(["draw", "--date", "20261226"])
    with pytest.raises(SystemExit):
        check.main(["count"])
    answered(monkeypatch)
    root = check.root_of(check.the_draw())
    (root / "a/001/answers.csv").write_text("changed")
    with pytest.raises(SystemExit):
        check.main(["count"])
    (root / "a/001/answers.csv").write_text("raw")
    (desk / "first_reported_values.parquet").write_bytes(b"another table")
    with pytest.raises(SystemExit):
        check.main(["count"])
    assert not app.entries("check.count")


def test_a_second_sample_only_after_a_failure_and_from_other_tables(desk, monkeypatch):
    check.main(["draw", "--date", "20261226"])
    path = desk / "first_reported_values.parquet"
    draw = ["draw", "--date", "20261227"]
    with pytest.raises(SystemExit):                                              # not counted yet
        check.main(draw)
    answered(monkeypatch, wrong=3)
    check.main(["count"])
    with pytest.raises(SystemExit):                                              # the same tables
        check.main(draw)
    pd.read_parquet(path).assign(total_assets=lambda f: f["total_assets"] + 1).to_parquet(path, index=False)
    check.main(draw)
    assert check.the_draw()["metrics"]["seed"] == 4
    answered(monkeypatch, wrong=3)
    check.main(["count"])
    pd.read_parquet(path).assign(total_assets=lambda f: f["total_assets"] + 1).to_parquet(path, index=False)
    with pytest.raises(SystemExit):                                              # there is no third
        check.main(["draw", "--date", "20261228"])


def test_a_filing_is_kept_only_with_the_content_we_read(desk, monkeypatch):
    check.main(["draw", "--date", "20261226"])
    draw, sample = drawn()
    other = sample["announcement_id"].iloc[0]
    asked = []

    def get(self, url, encoding):
        name = url.rsplit("/", 1)[1][:-4]
        asked.append(name)
        return SimpleOutcome("another" if name == other else name)

    monkeypatch.setattr(check.HttpClient, "get", get)
    monkeypatch.setattr(app, "network_free", lambda: None)
    with pytest.raises(SystemExit):
        check.main(["fetch", "--allow-network"])
    there = {p.stem for p in (check.root_of(draw) / "pdf").glob("*.pdf")}
    assert len(there) == sample["announcement_id"].nunique() - 1 and hashlib.sha256(other.encode()).hexdigest()[:12] not in there
    asked.clear()
    with pytest.raises(SystemExit):
        check.main(["fetch", "--allow-network"])
    assert asked == [other]                                                      # what is there is not asked for again
    with pytest.raises(SystemExit):
        check.main(["folders"])


def test_the_first_refusal_ends_the_fetching(desk, monkeypatch, capsys):
    """After a 555 it asked for every other filing too, five times each."""
    check.main(["draw", "--date", "20261226"])
    site, refuses = [], requests.Response()
    refuses.status_code, refuses.raw = 555, io.BytesIO(b"")
    monkeypatch.setattr(requests.Session, "request", lambda self, *a, **k: site.append(1) or refuses)
    monkeypatch.setattr("quantagent.data.ashare.http.time.sleep", lambda seconds: None)
    monkeypatch.setattr(app, "network_free", lambda: None)
    with pytest.raises(SystemExit):
        check.main(["fetch", "--allow-network"])
    assert len(site) == 1 and "HTTP 555" in capsys.readouterr().out


class SimpleOutcome:
    ok, status_code, error = True, 200, None

    def __init__(self, text: str) -> None:
        self.text = text


@pytest.mark.skipif(not check.READERS.exists(), reason="the archive of the FUND_C33 check is on the research machine only")
def test_eight_batches_each_cut_differently_with_every_filing_in_one(desk):
    check.main(["draw", "--date", "20261226"])
    draw, sample = drawn()
    root = check.root_of(draw)
    (root / "pdf").mkdir()
    for a in sample["announcement_id"].unique():
        (root / "pdf" / f"{hashlib.sha256(a.encode()).hexdigest()[:12]}.pdf").write_bytes(a.encode())
    check.main(["folders"])
    cuts = {}
    for who in "ab":
        batches = [pd.read_csv(d / "to_check.csv", dtype=str) for d in sorted((root / who).iterdir())]
        assert len(batches) == 8 and sorted(pd.concat(batches)["row_id"]) == sorted(sample["row_id"])
        assert pd.concat([b[["file"]].drop_duplicates() for b in batches])["file"].is_unique
        assert set(batches[0]) == {"row_id", "symbol", "report_period", "report_type", "field", "file"}
        for d in (root / who).iterdir():
            assert {p.name for p in d.iterdir()} == {"RULES.md", "to_check.csv", "pages.py", "tables.py", "check.py", "pdf"}
        cuts[who] = {frozenset(b["file"]) for b in batches}
    assert not cuts["a"] & cuts["b"]
