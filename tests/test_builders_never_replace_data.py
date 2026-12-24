"""A builder run by hand refuses to write over the live panel or over a dataset that exists."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def live(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("QUANTAGENT_DATA_ROOT", str(tmp_path / "data"))
    panel = tmp_path / "data/v7/silver/market_panel/market_panel.parquet"
    panel.parent.mkdir(parents=True)
    panel.write_text("the live panel")
    return panel


def _cli(monkeypatch, *args) -> int:
    from quantagent.cli.__main__ import main

    monkeypatch.setattr("sys.argv", ["quantagent", *map(str, args)])
    return main()


DATES = ("--start-date", "2024-01-02", "--end-date", "2024-01-05", "--symbols", "600000.SH")


@pytest.mark.parametrize("command", [
    ("build-market-panel-v7", "--provider-uri", "no-such-bundle", "--raw-amount-field", "amount", "--volume-scale-to-shares", 1),
    ("build-akshare-market-panel-v7",)])
@pytest.mark.parametrize("path", ["default", "given"])
def test_the_panel_builders_leave_the_live_panel_alone(live, monkeypatch, capsys, command, path):
    target = () if path == "default" else ("--output-root", live.parents[2] / ".." / "v7")
    assert _cli(monkeypatch, *command, *DATES, *target) == 1
    assert "panel of the blinded forward test" in capsys.readouterr().err
    assert live.read_text() == "the live panel" and not (live.parents[2] / "manifests").exists()


def test_the_tickflow_download_leaves_the_live_panel_alone(live, monkeypatch):
    monkeypatch.setattr("sys.argv", ["fetch_tickflow_daily_klines.py", *DATES, "--output", str(live)])
    with pytest.raises(ValueError, match="panel of the blinded forward test"):
        runpy.run_path(str(ROOT / "scripts/fetch_tickflow_daily_klines.py"), run_name="__main__")
    assert live.read_text() == "the live panel"


@pytest.mark.parametrize("command", [
    ("build-training-dataset-v7", "--output"),
    ("stream-build-training-dataset-v7", "--cached-factors-path", "factors.parquet", "--output"),
    ("run-full-real-training-v7", "--output-dir", "run", "--training-dataset")])
def test_a_dataset_that_exists_is_never_replaced(tmp_path, monkeypatch, capsys, command):
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "training_dataset.parquet"
    dataset.write_text("what models were trained on")
    name, *options = command
    assert _cli(monkeypatch, name, "--market-panel", "market.parquet", "--labels", "labels.parquet", *options, dataset) != 0
    assert "exists already" in " ".join(capsys.readouterr().err.split())
    assert dataset.read_text() == "what models were trained on"
