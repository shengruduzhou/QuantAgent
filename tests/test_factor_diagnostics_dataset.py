"""The diagnostics script names the dataset problem instead of reading a file nobody makes."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts import factor_diagnostics


@pytest.mark.parametrize("case", ["not_given", "absent", "no_labels"])
def test_unusable_dataset_is_refused_before_any_work(case, tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "factors.parquet"
    argv = ["factor_diagnostics.py", "--out", str(tmp_path / "out")]
    if case != "not_given":
        argv += ["--dataset", str(dataset)]
    if case == "no_labels":
        pd.DataFrame(
            {"symbol": ["600519.SH"], "trade_date": ["2026-01-05"], "alpha001": [1.0], "forward_return_1d": [0.0]}
        ).to_parquet(dataset)
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as stop:
        factor_diagnostics.main()
    assert stop.value.code == 2
    message = capsys.readouterr().err
    assert "--dataset" in message
    if case == "no_labels":
        assert "forward_return_5d" in message and "forward_return_1d" not in message.split("labels", 1)[1]
    assert not (tmp_path / "out").exists()
