"""Which stocks the factor and dividend pages are asked for, and how a finished run is continued."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]


class Page:
    def __init__(self, symbol, kind):
        self.retry_class, self.error = kind, None
        self.frame = pd.DataFrame({"symbol": [symbol], "hfq_factor": [1.0], "retrieved_at": "2026-12-26T08:00:00+00:00"})
        self.rows = len(self.frame) if kind == "OK" else 0


@pytest.fixture
def pages(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import u0_extend_panel
    import u0_pit_intervals as module

    u0 = tmp_path / "u0"
    monkeypatch.setattr(module, "OUT", u0 / "pit")
    monkeypatch.setattr(module, "MASTER", u0 / "security_master.parquet")
    monkeypatch.setattr(u0_extend_panel, "U0", u0)
    monkeypatch.setattr(module, "load_repo_env", lambda: None)
    lists = u0 / "pit/_st_forward/instrument_snapshots"
    lists.mkdir(parents=True)
    pd.DataFrame({"symbol": ["600000.SH", "600001.SH"], "security_type": "A_share",
                  "delisting_date": [pd.NaT, pd.Timestamp("2009-12-29")]}).to_parquet(module.MASTER)
    pd.DataFrame({"symbol": ["600000.SH", "301688.SZ", "301698.SZ"], "instrument_type": "stock",
                  "listing_date": pd.to_datetime(["1999-11-10", "2026-08-07", "1970-01-01"])}).to_parquet(
        lists / "instruments_20261225T050118.parquet")
    asked, answers = [], {}

    class Source:
        def __init__(self, client):
            pass

        def adjust_factors(self, symbol):
            asked.append(symbol)
            return Page(symbol, answers.get(symbol, "OK"))

    monkeypatch.setattr(module, "SinaSource", Source)

    def run(folder, *extra):
        asked.clear()
        monkeypatch.setattr(sys, "argv", ["x", "factors", "--allow-network", "--out-dir", str(u0 / folder), *extra])
        code = module.main()
        return code, list(asked), json.loads((u0 / folder / "adjust_factors_manifest.json").read_text())

    return u0, answers, run


def test_a_stock_listed_since_the_master_was_made_is_asked_for(pages, capsys):
    _, _, run = pages
    code, asked, manifest = run("pit_2026-12-26")
    assert (code, asked, manifest["universe"]) == (0, ["301688.SZ", "600000.SH", "600001.SH"], 3)
    assert "not asked for: 301698.SZ" in capsys.readouterr().out                    # listed, no listing day yet


def test_the_list_of_stocks_is_found_before_a_credentials_file_names_another_folder(pages, tmp_path, monkeypatch):
    """The module with the dated lists fixes its folder when it is imported, which in a fresh process was after the credentials."""
    _, _, run = pages
    monkeypatch.setenv("QUANTAGENT_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(sys.modules["u0_pit_intervals"], "load_repo_env", lambda: os.environ.update(QUANTAGENT_DATA_ROOT=str(tmp_path / "elsewhere")))
    monkeypatch.delitem(sys.modules, "u0_extend_panel")                             # as in a fresh process
    assert run("pit_2026-12-26")[1] == ["301688.SZ", "600000.SH", "600001.SH"]


def test_a_finished_folder_is_continued_with_the_other_names_only(pages):
    u0, answers, run = pages
    old = u0 / "pit_2026-12-26"
    old.mkdir()
    pd.DataFrame({"symbol": ["600000.SH"], "hfq_factor": [7.0], "retrieved_at": "2026-12-25T23:00:00+00:00"}).to_parquet(
        old / "adjust_factors.parquet")
    (old / "adjust_factors_manifest.json").write_text(json.dumps({"failed": 0}))
    before = (old / "adjust_factors.parquet").read_bytes()
    answers.update({"600001.SH": "EMPTY", "301688.SZ": "TRANSIENT"})
    _, asked, manifest = run("pit_2026-12-26b", "--continues", str(old))
    assert asked == ["301688.SZ", "600001.SH"] and (manifest["empty"], manifest["failed"]) == (1, 1)
    assert manifest["continues"] == "pit_2026-12-26" and manifest["pages_taken_over"] == 1
    answers.clear()
    _, asked, manifest = run("pit_2026-12-26b", "--continues", str(old))
    assert asked == ["301688.SZ"] and (manifest["empty"], manifest["failed"]) == (1, 0)   # "none" was read; the failure is asked again
    table = pd.read_parquet(u0 / "pit_2026-12-26b/adjust_factors.parquet").set_index("symbol")
    assert table["retrieved_at"].to_dict() == {"600000.SH": "2026-12-25T23:00:00+00:00", "301688.SZ": "2026-12-26T08:00:00+00:00"}
    assert (old / "adjust_factors.parquet").read_bytes() == before


def test_an_unfinished_folder_is_not_continued(pages):
    u0, _, run = pages
    (u0 / "pit_2026-12-26").mkdir()
    (u0 / "pit_2026-12-26/adjust_factors_manifest.json").write_text(json.dumps({"failed": 3}))
    with pytest.raises(SystemExit, match="failed"):
        run("pit_2026-12-26b", "--continues", str(u0 / "pit_2026-12-26"))
