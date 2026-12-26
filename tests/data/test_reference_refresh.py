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
    monkeypatch.setattr(module, "_load_master", lambda: pd.DataFrame({"symbol": ["600000.SH", "000001.SZ"]}))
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
