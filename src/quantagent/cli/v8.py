"""Strict A-share backtest command (JobRunner allowlist)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from quantagent.cli._utils import app, default_reports_root


@app.command("run-strict-a-share-backtest-v8")
def run_strict_a_share_backtest_v8(
    target_weights_path: Path = typer.Option(..., exists=True, dir_okay=False),
    market_panel_path: Path = typer.Option(..., exists=True, dir_okay=False),
    sector_map_path: Optional[Path] = typer.Option(None),
    factor_weights_path: Optional[Path] = typer.Option(None),
    output_dir: Path = typer.Option(default_reports_root() / "v8" / "backtest"),
    slippage_bps: float = typer.Option(8.0),
    initial_cash: float = typer.Option(1_000_000.0),
):
    """Run the strict A-share backtest and write the full v8 report bundle."""
    from quantagent.backtest.ashare_execution_simulator import AShareExecutionSimulationConfig
    from quantagent.backtest.strict_v8 import run_strict_backtest_v8

    target_weights = pd.read_parquet(target_weights_path)
    market_panel = pd.read_parquet(market_panel_path)
    sector_map = (
        pd.read_parquet(sector_map_path) if sector_map_path and sector_map_path.exists() and sector_map_path.suffix != ".csv"
        else (pd.read_csv(sector_map_path) if sector_map_path and sector_map_path.exists() else None)
    )
    factor_weights: dict[str, float] = {}
    if factor_weights_path and factor_weights_path.exists():
        factor_weights = json.loads(factor_weights_path.read_text(encoding="utf-8"))
    cfg = AShareExecutionSimulationConfig(
        initial_cash=initial_cash, slippage_bps=slippage_bps,
    )
    result = run_strict_backtest_v8(
        target_weights, market_panel,
        sector_map=sector_map, factor_weights=factor_weights, config=cfg,
    )
    paths = result.write(output_dir)
    typer.echo(f"strict backtest: total_return={result.metrics.total_return:.4f}; "
               f"wrote {len(paths)} artifacts to {output_dir}")
    return output_dir
