"""scripts/u0_pit_intervals.py factors and dividends: a refresh goes into a folder of its own."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/u0_pit_intervals.py"


@pytest.fixture
def pit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location("u0_pit_intervals_refresh", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Sina:
        def __init__(self, client) -> None:
            self.asked: list[str] = []

        def dividends(self, symbol: str) -> SimpleNamespace:
            frame = pd.DataFrame({"symbol": [symbol], "ex_date": [pd.Timestamp("2026-12-25")]})
            return SimpleNamespace(rows=1, frame=frame, retry_class="OK", error=None)

    monkeypatch.setattr(module, "OUT", tmp_path / "pit")
    monkeypatch.setattr(module, "SinaSource", Sina)
    monkeypatch.setattr(module, "_stock_names", lambda: ["000001.SZ", "600000.SH"])  # which stocks: test_factor_pages.py
    (tmp_path / "pit").mkdir()
    return module


def run(module, out_dir: Path | None) -> int:
    return module.cmd_dividends(argparse.Namespace(out_dir=out_dir and str(out_dir), limit=0, max_minutes=1.0))


def test_the_table_the_panels_were_built_from_is_never_refreshed_in_place(pit, tmp_path: Path, capsys) -> None:
    built_from = tmp_path / "pit/corporate_actions.parquet"
    built_from.write_bytes(b"certified")
    for folder in (None, tmp_path / "pit", tmp_path / "other/../pit"):
        assert run(pit, folder) == 2
        assert "--out-dir" in capsys.readouterr().out
    assert [path.name for path in (tmp_path / "pit").iterdir()] == ["corporate_actions.parquet"] and built_from.read_bytes() == b"certified"


def test_a_refresh_writes_table_ledger_and_manifest_into_the_named_folder(pit, tmp_path: Path) -> None:
    (tmp_path / "pit/corporate_actions.parquet").write_bytes(b"certified")
    new = tmp_path / "pit_2026-12-26"
    assert run(pit, new) == 0
    assert sorted(pd.read_parquet(new / "corporate_actions.parquet")["symbol"]) == ["000001.SZ", "600000.SH"]
    assert {path.name for path in new.iterdir()} == {"_corporate_actions", "corporate_actions.parquet", "corporate_actions_ledger.csv", "corporate_actions_manifest.json"}
    assert [path.name for path in (tmp_path / "pit").iterdir()] == ["corporate_actions.parquet"]


def test_a_run_that_read_nothing_for_want_of_time_did_not_succeed(pit, tmp_path: Path) -> None:
    ask = lambda minutes: pit.cmd_dividends(argparse.Namespace(out_dir=str(tmp_path / "pit_new"), limit=0, max_minutes=minutes))
    assert ask(-1.0) == pit.EXIT_PAGES_UNREAD
    assert ask(1.0) == 0 and ask(-1.0) == 0  # the second time there is nothing left to read


def test_a_broken_page_file_is_set_aside_and_read_again(pit, tmp_path: Path, capsys) -> None:
    new = tmp_path / "pit_new"
    assert run(pit, new) == 0
    broken = new / "_corporate_actions/sym_600000_SH.parquet"
    broken.write_bytes(b"cut off")
    assert run(pit, new) == 0 and "set aside" in capsys.readouterr().out
    assert sorted(pd.read_parquet(new / "corporate_actions.parquet")["symbol"]) == ["000001.SZ", "600000.SH"]
    assert broken.with_suffix(".broken").read_bytes() == b"cut off"
    broken.write_bytes(b"cut off")  # and lost for good when nobody answers: then it does not count as read either
    late = argparse.Namespace(out_dir=str(new), limit=0, max_minutes=-1.0)
    assert pit.cmd_dividends(late) == pit.EXIT_PAGES_UNREAD
    assert "600000.SH" not in (new / "corporate_actions_ledger.csv").read_text()


@pytest.mark.parametrize("words", [["factors", "--held"], ["dividends", "--held", "--out-dir", "elsewhere"],
                                   ["dividends", "--held", "--limit", "1"]])
def test_an_option_that_would_do_nothing_is_refused(pit, monkeypatch, words) -> None:
    monkeypatch.setattr(pit.sys, "argv", ["u0_pit_intervals.py", *words])  # refused before the question of the network
    with pytest.raises(SystemExit) as stopped:
        pit.main()
    assert stopped.value.code == 2


def test_the_notices_are_replaced_in_one_step(tmp_path: Path) -> None:
    """The paper account refuses every buy while it cannot read them, so no reader may see half a file."""
    spec = importlib.util.spec_from_file_location("u0_st_announcements_refresh", SCRIPT.parent / "u0_st_announcements.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "events.parquet"
    module._replace_parquet(pd.DataFrame({"a": [1]}), target)

    class Broken(pd.DataFrame):
        def to_parquet(self, path, **_):
            Path(path).write_bytes(b"half")
            raise OSError("disk full")

    with pytest.raises(OSError):
        module._replace_parquet(Broken({"a": [2]}), target)
    assert pd.read_parquet(target)["a"].tolist() == [1] and list(tmp_path.iterdir()) == [target]
