"""Every path that ranks factors on certified labels takes the horizon from the label and keeps the losses.

The panel holds a stock that turns ST and is delisted in June 2025. Its last
labels end long before the first blinded period.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quantagent.backtest.quarantine import excluded_windows_record
from tests.blinded_panel import BLINDED_FROM, FALLEN, with_fallen
from tests.test_factor_selection_quarantine import _dataset


def _panel(spoil: bool = False, horizons=(1, 5, 20, 60), start: str = "2023-01-02") -> pd.DataFrame:
    frame = with_fallen(_dataset(spoil, start), horizons=horizons)
    # twice the names: prune_and_cost needs 50 in a cross-section
    more = frame[frame["symbol"] != FALLEN]
    more = more.assign(symbol=more["symbol"].str.replace("600", "601", n=1))
    return pd.concat([frame, more], ignore_index=True).assign(entry_feasible=True)


def _dropped(frame: pd.DataFrame, horizon: int) -> int:
    """Rows without a label that ends before the first blinded day."""
    label, end = frame[f"forward_return_{horizon}d"], frame[f"label_end_{horizon}d"]
    return int((label.isna() | (end >= BLINDED_FROM)).sum())


def _run(monkeypatch, module, *argv) -> int:
    monkeypatch.setattr("sys.argv", ["x", *map(str, argv)])
    return module.main()


def _judgment(tmp_path, monkeypatch, frame):
    from scripts import factor_full_judgment as script

    frame.to_parquet(tmp_path / "dataset.parquet")
    assert _run(monkeypatch, script, "--dataset", tmp_path / "dataset.parquet", "--output-dir", tmp_path / "out",
                "--start", "2024-01-01", "--missing-symbols-sample", 0) == 0
    return tmp_path / "out/summary.json", 5


def _diagnostics(tmp_path, monkeypatch, frame):
    from scripts import factor_diagnostics as script

    frame.to_parquet(tmp_path / "dataset.parquet")
    monkeypatch.setattr(script, "PANEL", tmp_path / "dataset.parquet")
    assert _run(monkeypatch, script, "--dataset", tmp_path / "dataset.parquet", "--out", tmp_path / "out",
                "--start", "2024-01-01", "--min-stocks", 20) == 0
    return tmp_path / "out/redundancy.json", 1


def _discovered(tmp_path, monkeypatch, frame):
    from tests.test_factor_selection_quarantine import _evaluate

    _evaluate(tmp_path, monkeypatch, frame)
    return tmp_path / "out/summary.json", 5


def _gold_folder(tmp_path, monkeypatch, script, frame):
    folder = tmp_path / "gold"
    folder.mkdir()
    frame.to_parquet(folder / "dataset.parquet")
    for family in ("alpha101", "gtja191"):
        factor = frame[["symbol", "trade_date"]].assign(**{f"{family}_a": frame["alpha001"], f"{family}_b": frame["amount"]})
        factor.to_parquet(folder / f"factors_{family}.parquet")
    monkeypatch.setattr(script, "GOLD", folder)


def _price_screen(tmp_path, monkeypatch, frame):
    from scripts import evaluate_full_universe_price_factors as script

    _gold_folder(tmp_path, monkeypatch, script, frame)
    assert _run(monkeypatch, script, "--family", "alpha101", "--output", tmp_path / "out.json") == 0
    return tmp_path / "out.json", 5


def _pruning(tmp_path, monkeypatch, frame):
    from scripts import prune_and_cost_price_factors as script

    _gold_folder(tmp_path, monkeypatch, script, frame)
    assert _run(monkeypatch, script, "--output", tmp_path / "out.json") == 0
    return tmp_path / "out.json", 5


SCRIPTS = [_judgment, _diagnostics, _discovered, _price_screen, _pruning]


@pytest.mark.parametrize("run", SCRIPTS)
def test_a_factor_script_drops_only_labels_that_end_in_a_blinded_period(run, tmp_path, monkeypatch):
    frame = _panel()
    report, horizon = run(tmp_path, monkeypatch, frame)
    expected = _dropped(frame, horizon)
    if run is _pruning:  # it leaves unlabelled rows out before it counts
        expected -= int(frame[f"forward_return_{horizon}d"].isna().sum())
    assert json.loads(report.read_text())["quarantine_rows_dropped"] == expected


@pytest.mark.parametrize("run", SCRIPTS)
def test_a_factor_script_refuses_labels_without_end_dates(run, tmp_path, monkeypatch, capsys):
    frame = _panel()
    with pytest.raises(SystemExit) as caught:
        run(tmp_path, monkeypatch, frame.drop(columns=[c for c in frame if c.startswith("label_end_")]).assign(label_end_5d=pd.NaT))
    assert caught.value.code == 4
    assert "labels carry no end date" in capsys.readouterr().err


# --- search-factor-fusion and audit-nonlinear-factors -------------------------


def _model_panel(spoil: bool) -> pd.DataFrame:
    frame = _panel(spoil, horizons=(5, 20), start="2024-01-02")
    keep = ["trade_date", "symbol", "alpha001", *(f"{kind}_{h}d" for h in (5, 20) for kind in ("forward_return", "label_end"))]
    return frame[keep].assign(second=np.random.default_rng(1).normal(size=len(frame)))


@pytest.fixture()
def ledger(tmp_path, monkeypatch):
    """The trial ledger of the commands, in the test's own folder."""
    monkeypatch.setenv("QUANTAGENT_HOME", str(tmp_path / "home"))


def _cli(monkeypatch, *args) -> int:
    from quantagent.cli.__main__ import main

    monkeypatch.setattr("sys.argv", ["quantagent", *map(str, args)])
    return main()


def _fusion(tmp_path, monkeypatch, frame, *extra):
    frame.to_parquet(tmp_path / "panel.parquet")
    out = tmp_path / "out"
    return out, _cli(
        monkeypatch, "search-factor-fusion", "--factor-panel-path", tmp_path / "panel.parquet",
        "--forward-returns-path", tmp_path / "panel.parquet", "--factor-names", "alpha001,second", "--output-dir", out,
        "--top-k", 5, "--n-folds", 3, "--min-train-days", 60, "--min-test-days", 20, "--no-include-genetic",
        "--random-controls", 1, "--single-factor-baselines", 1, *extra,
    )


def _audit(tmp_path, monkeypatch, frame, *extra):
    frame.to_parquet(tmp_path / "panel.parquet")
    out = tmp_path / "out"
    return out, _cli(
        monkeypatch, "audit-nonlinear-factors", "--panel-path", tmp_path / "panel.parquet",
        "--factor-names", "alpha001,second", "--output-dir", out, "--top-k", 5, "--n-folds", 4, "--holdout-folds", 1,
        "--valid-size-days", 20, "--min-train-days", 60, *extra,
    )


COMMANDS = [(_fusion, "--forward-column"), (_audit, "--label-column")]


@pytest.fixture()
def seen(monkeypatch):
    """The labels each command hands to its models, by (date, symbol)."""
    from quantagent.fusion import search
    from quantagent.research import model_comparison

    frames = []
    score, fit = search.evaluate_blend, model_comparison._fit_arm
    monkeypatch.setattr(model_comparison, "_lightgbm_available", lambda: False)

    def spy_score(**kwargs):
        frames.append(kwargs["forward_panel"].rename(columns={"forward_return": "label"}))
        return score(**kwargs)

    def spy_fit(arm, blocks, train, test, cfg):
        frames.extend(part.rename(columns={cfg.label_column: "label"}) for part in (train, test))
        return fit(arm, blocks, train, test, cfg)

    monkeypatch.setattr(search, "evaluate_blend", spy_score)
    monkeypatch.setattr(model_comparison, "_fit_arm", spy_fit)
    return lambda: pd.concat(frames).dropna(subset=["label"]).set_index(["trade_date", "symbol"])["label"].sort_index()


@pytest.mark.parametrize("command, option", COMMANDS)
def test_a_20_day_label_is_not_treated_as_a_5_day_one(command, option, tmp_path, monkeypatch, ledger, seen):
    """The horizon is left at its default, as the web form may do."""
    frame = _model_panel(False)
    assert command(tmp_path, monkeypatch, frame, option, "forward_return_20d")[1] == 0
    used = seen()
    ends = frame.set_index(["trade_date", "symbol"])["label_end_20d"]
    assert ends.loc[used.index].max() < BLINDED_FROM
    lost = frame[(frame["symbol"] == FALLEN) & frame["forward_return_20d"].notna()]
    assert (lost["trade_date"].max(), FALLEN) in used.index


@pytest.mark.parametrize("command, option", COMMANDS)
def test_a_stated_horizon_that_contradicts_the_label_is_refused(command, option, tmp_path, monkeypatch, ledger):
    out, code = command(tmp_path, monkeypatch, _model_panel(False), option, "forward_return_20d", "--horizon-days", 5)
    assert code == 2
    assert not out.exists()


@pytest.mark.parametrize("command, option", COMMANDS)
def test_a_label_without_a_number_needs_the_horizon(command, option, tmp_path, monkeypatch, ledger):
    frame = _model_panel(False)[["trade_date", "symbol", "alpha001", "second", "forward_return_5d", "label_end_5d"]]
    frame = frame.rename(columns={"forward_return_5d": "forward_return"})
    assert command(tmp_path, monkeypatch, frame, option, "forward_return")[1] == 2
    assert command(tmp_path, monkeypatch, frame, option, "forward_return", "--horizon-days", 5)[1] == 0


@pytest.mark.parametrize("command, option", COMMANDS)
def test_blinded_data_only_ends_as_blocked_with_a_verdict_file(command, option, tmp_path, monkeypatch, ledger):
    frame = _model_panel(False)
    out, code = command(tmp_path, monkeypatch, frame[frame["trade_date"] >= BLINDED_FROM], option, "forward_return_5d")
    assert code == 4
    verdict = json.loads((out / "research_verdict.json").read_text())
    assert verdict["verdict"] == "blocked"
    assert verdict["metrics"]["blindedPeriods"] == excluded_windows_record()


def test_the_comparison_refuses_a_horizon_that_contradicts_the_label():
    from quantagent.research.model_comparison import ComparisonConfig, run_model_comparison

    config = ComparisonConfig(label_column="forward_return_20d", horizon_days=5, min_train_days=60)
    with pytest.raises(ValueError, match="20-day label"):
        run_model_comparison(_model_panel(False), ["alpha001", "second"], config=config, prior_family_trials=0)


def test_a_fusion_search_uses_the_label_it_was_asked_for(tmp_path):
    """A missing label was once replaced by the first one found, with another horizon."""
    from typer.testing import CliRunner

    from quantagent.cli import app

    dates = pd.bdate_range("2023-01-02", periods=3)
    frame = pd.DataFrame({"trade_date": dates, "symbol": "600000.SH", "alpha_a": 1.0, "forward_return_20d": 0.01})
    frame.to_parquet(tmp_path / "panel.parquet", index=False)
    result = CliRunner().invoke(app, [
        "search-factor-fusion", "--factor-panel-path", str(tmp_path / "panel.parquet"),
        "--forward-returns-path", str(tmp_path / "panel.parquet"), "--output-dir", str(tmp_path / "out"),
        "--factor-names", "alpha_a", "--forward-column", "forward_return_5d"])
    assert result.exit_code == 2 and "forward_return_20d" in result.output
