"""Scripts that select or rank factors never read a label or a price inside a quarantined window."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quantagent.data import label_contract
from quantagent.factors import expr as E
from quantagent.backtest.quarantine import excluded_windows_record
from quantagent.factors.factor_synthesis import save_definitions
from scripts import evaluate_discovered_factors, factor_diagnostics, factor_full_judgment

HOLDOUT = pd.Timestamp("2025-09-01")
HORIZONS = (1, 5, 20, 60)


def _dataset(spoil_holdout: bool, start: str = "2024-01-02") -> pd.DataFrame:
    """40 names; ``alpha001`` predicts returns before the holdout.

    The spoiled version reverses that inside the holdout. It is a different
    history only from the holdout's first session onward.
    """
    dates = pd.bdate_range(start, "2025-12-31")
    rng = np.random.default_rng(3)
    signal = rng.normal(size=(len(dates), 40))
    drift = 0.01 * np.roll(signal, 1, axis=0) + rng.normal(scale=0.01, size=signal.shape)
    amount = np.full(signal.shape, 1e8) + rng.normal(scale=1e6, size=signal.shape)
    if spoil_holdout:
        inside = dates >= HOLDOUT
        drift[inside] = -0.05 * np.roll(signal, 1, axis=0)[inside]
        amount[inside] *= 1 + np.arange(40)
    close = pd.DataFrame(10 * np.exp(np.cumsum(drift, axis=0)), index=dates)
    frame = pd.DataFrame(
        {
            "trade_date": np.repeat(dates, 40),
            "symbol": np.tile([f"{600000 + i}.SH" for i in range(40)], len(dates)),
            "close": close.to_numpy().ravel(),
            "alpha001": signal.ravel(),
            "amount": amount.ravel(),
        }
    )
    for column in ("open", "high", "low"):
        frame[column] = frame["close"]
    frame["volume"] = 1e6
    frame["return_1d"] = close.pct_change(fill_method=None).to_numpy().ravel()
    frame[["is_st", "is_suspended", "is_limit_up"]] = False
    for h in HORIZONS:
        frame[f"forward_return_{h}d"] = (close.shift(-1 - h) / close.shift(-1) - 1).to_numpy().ravel()
        frame[f"label_end_{h}d"] = np.repeat(pd.Series(dates).shift(-1 - h).to_numpy(), 40)
    return frame


def _judge(tmp_path, monkeypatch, frame) -> pd.DataFrame:
    frame.to_parquet(tmp_path / "dataset.parquet")
    argv = ["x", "--dataset", str(tmp_path / "dataset.parquet"), "--output-dir", str(tmp_path / "out"),
            "--start", "2024-01-01", "--missing-symbols-sample", "0"]
    monkeypatch.setattr("sys.argv", argv)
    assert factor_full_judgment.main() == 0
    return pd.read_csv(tmp_path / "out" / "factor_judgment_table.csv")


def _evaluate(tmp_path, monkeypatch, frame) -> pd.DataFrame:
    frame.drop(columns=["alpha001"]).to_parquet(tmp_path / "panel.parquet")
    frame[["symbol", "trade_date", "forward_return_5d", "label_end_5d", "alpha001"]].to_parquet(tmp_path / "labels.parquet")
    monkeypatch.setattr(
        label_contract, "require_label_convention",
        lambda *a, **k: {"label_convention": "fixture", "label_convention_basis": "fixture"},
    )
    save_definitions(
        [E.FactorDefinition(name="reversal", expr=E.Column("close"), description="fixture")],
        tmp_path / "definitions.json",
    )
    (tmp_path / "synthesis_manifest.json").write_text(json.dumps({"excluded_windows": excluded_windows_record()}))
    argv = ["x", "--definitions", str(tmp_path / "definitions.json"), "--output-dir", str(tmp_path / "out"),
            "--market-panel", str(tmp_path / "panel.parquet"), "--labels", str(tmp_path / "labels.parquet"),
            "--reference-columns", "alpha001"]
    monkeypatch.setattr("sys.argv", argv)
    assert evaluate_discovered_factors.main() == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    table = pd.read_csv(tmp_path / "out" / "factor_eval_table.csv")
    return table.assign(reference_icir=summary["reference_oos_icir_median"])


def _diagnose(tmp_path, monkeypatch, frame) -> pd.DataFrame:
    frame.to_parquet(tmp_path / "dataset.parquet")
    monkeypatch.setattr(factor_diagnostics, "PANEL", tmp_path / "dataset.parquet")
    argv = ["x", "--dataset", str(tmp_path / "dataset.parquet"), "--out", str(tmp_path / "out"),
            "--start", "2024-01-01", "--min-stocks", "20", "--sample-every", "1"]
    monkeypatch.setattr("sys.argv", argv)
    assert factor_diagnostics.main() == 0
    window = json.loads((tmp_path / "out" / "redundancy.json").read_text())["window"]
    assert pd.Timestamp(window[1]) < HOLDOUT
    return pd.read_csv(tmp_path / "out" / "table.csv")


@pytest.mark.parametrize("run", [_judge, _evaluate, _diagnose])
def test_a_different_holdout_changes_nothing(run, tmp_path, monkeypatch):
    results = []
    for spoil in (False, True):
        folder = tmp_path / str(spoil)
        folder.mkdir()
        results.append(run(folder, monkeypatch, _dataset(spoil)))
    pd.testing.assert_frame_equal(*results)


def test_the_decay_table_keeps_the_last_return_before_a_delisting(tmp_path, monkeypatch):
    frame = _dataset(False)
    last = pd.Timestamp("2025-06-27")
    fallen = frame["symbol"] == "600000.SH"
    frame = frame[~(fallen & (frame["trade_date"] > last))]
    seen: dict[int, pd.Series] = {}
    record = lambda values, by_horizon, dates, mask: seen.update(by_horizon) or {h: 0.0 for h in by_horizon}
    monkeypatch.setattr(evaluate_discovered_factors, "_ic_decay_curve", record)
    _evaluate(tmp_path, monkeypatch, frame)

    rows = frame.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    before = rows.index[(rows["symbol"] == "600000.SH") & (rows["trade_date"] == last)][0]
    for h in (1, 5):
        kept = seen[h].reset_index(drop=True)
        assert kept[before - h] == pytest.approx(rows["close"][before] / rows["close"][before - h] - 1)
        assert pd.isna(kept[before])


def test_judgment_still_sees_the_signal_before_the_holdout(tmp_path, monkeypatch):
    row = _judge(tmp_path, monkeypatch, _dataset(False)).set_index("factor").loc["alpha001"]
    assert abs(row["ic_2024"]) > 0 and np.isnan(row["ic_2026"])


def test_an_all_quarantined_dataset_is_refused(tmp_path, monkeypatch, capsys):
    frame = _dataset(False)
    with pytest.raises(SystemExit):
        _judge(tmp_path, monkeypatch, frame[frame["trade_date"] >= HOLDOUT])
    assert "outside the quarantined windows" in capsys.readouterr().err


def test_the_judgment_computes_no_missing_alpha_from_the_v7_panel(tmp_path, monkeypatch):
    """That panel's prices are adjusted and its volume and amount are not, and no column of it says so."""
    frame = _dataset(False)
    frame.to_parquet(tmp_path / "dataset.parquet")
    monkeypatch.setattr(factor_full_judgment, "PANEL", tmp_path / "dataset.parquet")
    monkeypatch.setattr("sys.argv", ["x", "--dataset", str(tmp_path / "dataset.parquet"), "--output-dir", str(tmp_path / "out"),
                                     "--start", "2024-01-01"])
    assert factor_full_judgment.main() == 0
    table = pd.read_csv(tmp_path / "out" / "factor_judgment_table.csv").set_index("factor")
    missing = table[table["family"] == "alpha181_missing_from_dataset"]
    assert len(missing) == 180 and set(missing["verdict"]) == {"not_computable"}
    assert set(missing["error"]) == {factor_full_judgment.NOT_RECOMPUTED}
