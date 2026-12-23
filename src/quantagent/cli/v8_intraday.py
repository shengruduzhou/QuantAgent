"""Legacy do-T overlay command: a legal T+1 overlay on an existing backtest NAV.

Reproduction only. Also called in-process by ``run-full-real-training-v7``
when the do-T stage is requested.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from quantagent.cli._utils import app


def _read_minute_panel(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise typer.BadParameter(f"unsupported minute panel format: {path}")


def _normalise_minute_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise common tickflow/qlib minute-panel column spellings."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    rename = {}
    if "timestamp" in out.columns and "datetime" not in out.columns:
        rename["timestamp"] = "datetime"
    if "date_time" in out.columns and "datetime" not in out.columns:
        rename["date_time"] = "datetime"
    if "vol" in out.columns and "volume" not in out.columns:
        rename["vol"] = "volume"
    if rename:
        out = out.rename(columns=rename)
    required = {"symbol", "datetime", "open", "high", "low", "close", "volume"}
    missing = sorted(required - set(out.columns))
    if missing:
        raise typer.BadParameter(f"minute panel missing required columns: {missing}")
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    out = out.dropna(subset=["symbol", "datetime"])
    if "trade_date" not in out.columns:
        out["trade_date"] = out["datetime"].dt.normalize()
    else:
        out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce").dt.normalize()
    out["symbol"] = out["symbol"].astype(str).str.strip()
    return out


@app.command("run-do-t-overlay-v8")
def run_do_t_overlay_v8(
    target_weights_path: Path = typer.Option(..., exists=True, dir_okay=False),
    market_panel_path: Path = typer.Option(
        Path("runtime/data/v7/silver/market_panel/market_panel.parquet"),
        exists=True,
        dir_okay=False,
    ),
    base_nav_path: Optional[Path] = typer.Option(None, exists=True, dir_okay=False),
    minute_panel_path: Optional[Path] = typer.Option(None, help="tickflow/1min parquet/csv"),
    provider_uri: Optional[Path] = typer.Option(None, help="qlib 1min provider root"),
    output_dir: Path = typer.Option(Path("runtime/reports/v8/do_t_overlay")),
    initial_cash: float = typer.Option(1_000_000.0),
    trade_fraction: float = typer.Option(0.30),
    min_edge_pct: float = typer.Option(0.025),
    min_minutes_between_legs: int = typer.Option(5),
    max_trades_per_day: int = typer.Option(50),
    symbol_batch_size: int = typer.Option(50),
):
    """Run a legal T+1 Do-T overlay on existing target weights.

    The overlay never emits live orders. It simulates same-day round trips only
    when yesterday-settled inventory exists, and it refuses adjusted execution
    prices.
    """
    from quantagent.data.providers.qlib_intraday_reader import build_intraday_panel
    from quantagent.portfolio.do_t_overlay import DoTOverlayConfig, simulate_do_t_overlay
    from quantagent.training.do_t_labels import build_do_t_training_labels

    if minute_panel_path is None and provider_uri is None:
        raise typer.BadParameter("provide --minute-panel-path or --provider-uri")
    if minute_panel_path is not None and provider_uri is not None:
        raise typer.BadParameter("choose only one input: --minute-panel-path or --provider-uri")

    output_dir.mkdir(parents=True, exist_ok=True)
    tw = pd.read_parquet(target_weights_path)
    tw.index = pd.to_datetime(tw.index, errors="coerce")
    tw = tw[tw.index.notna()].sort_index()
    tw = tw.loc[:, tw.abs().sum(axis=0) > 0]
    if tw.empty:
        raise typer.BadParameter("target weights are empty after dropping zero columns")

    market = pd.read_parquet(market_panel_path, columns=["trade_date", "symbol", "close"])
    market["trade_date"] = pd.to_datetime(market["trade_date"], errors="coerce")
    market["symbol"] = market["symbol"].astype(str)
    market = market[
        (market["trade_date"] >= tw.index.min() - pd.Timedelta(days=10))
        & (market["trade_date"] <= tw.index.max())
        & market["symbol"].isin(tw.columns)
    ]
    close = market.pivot_table(index="trade_date", columns="symbol", values="close", aggfunc="last")
    close = close.reindex(tw.index).ffill()

    nav = _read_or_make_base_nav(base_nav_path, tw.index, initial_cash)
    inventory = _target_weights_to_available_inventory(tw, close, nav, lot=100)
    inventory = inventory[inventory["available_shares"] >= 100].reset_index(drop=True)
    if inventory.empty:
        raise typer.BadParameter("no T+1 available inventory from target weights")
    inventory.to_parquet(output_dir / "available_inventory.parquet", index=False)
    symbols = sorted(inventory["symbol"].unique())
    start = str(inventory["trade_date"].min().date())
    end = str(inventory["trade_date"].max().date())
    cfg = DoTOverlayConfig(
        trade_fraction=trade_fraction,
        min_edge_pct=min_edge_pct,
        min_minutes_between_legs=min_minutes_between_legs,
        max_trades_per_day=max_trades_per_day,
    )

    trade_parts: list[pd.DataFrame] = []
    label_parts: list[pd.DataFrame] = []
    minute_rows = 0
    if minute_panel_path is not None:
        minute = _normalise_minute_panel(_read_minute_panel(minute_panel_path))
        minute = minute[
            (minute["trade_date"] >= pd.Timestamp(start))
            & (minute["trade_date"] <= pd.Timestamp(end))
            & minute["symbol"].isin(symbols)
        ]
        minute_rows = int(len(minute))
        trades = simulate_do_t_overlay(minute, inventory, config=cfg)
        labels = build_do_t_training_labels(minute, inventory, config=cfg)
        trade_parts.append(trades)
        label_parts.append(labels)
    else:
        for i in range(0, len(symbols), symbol_batch_size):
            batch_symbols = symbols[i:i + symbol_batch_size]
            # Execution must use raw traded prices. The qfq path remains available
            # only to research feature generation above.
            minute = build_intraday_panel(
                provider_uri,
                batch_symbols,
                start=start,
                end=end,
                adjust=False,
            )
            minute = _normalise_minute_panel(minute)
            if minute.empty:
                continue
            batch_inventory = inventory[inventory["symbol"].isin(batch_symbols)]
            minute_rows += int(len(minute))
            trades = simulate_do_t_overlay(minute, batch_inventory, config=cfg)
            labels = build_do_t_training_labels(minute, batch_inventory, config=cfg)
            if not trades.empty:
                trade_parts.append(trades)
            if not labels.empty:
                label_parts.append(labels)
            typer.echo(json.dumps({
                "batch": i // symbol_batch_size + 1,
                "symbols": len(batch_symbols),
                "minute_rows": int(len(minute)),
                "trades": int(len(trades)),
            }, ensure_ascii=False))

    trades_all = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()
    labels_all = pd.concat(label_parts, ignore_index=True) if label_parts else pd.DataFrame()
    trades_path = output_dir / "do_t_trades.parquet"
    labels_path = output_dir / "do_t_labels.parquet"
    trades_all.to_parquet(trades_path, index=False)
    labels_all.to_parquet(labels_path, index=False)

    overlay_nav, metrics = _combine_do_t_nav(nav, trades_all, initial_cash=initial_cash)
    overlay_nav.to_csv(output_dir / "combined_nav.csv", index=False)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    summary = {
        "output_dir": str(output_dir),
        "target_dates": int(len(tw)),
        "target_symbols": int(len(symbols)),
        "minute_rows": int(minute_rows),
        "do_t_trades": int(len(trades_all)),
        "do_t_labels": int(len(labels_all)),
        **metrics,
    }
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return output_dir


def _read_or_make_base_nav(
    base_nav_path: Optional[Path],
    dates: pd.DatetimeIndex,
    initial_cash: float,
) -> pd.Series:
    if base_nav_path is None:
        return pd.Series(float(initial_cash), index=dates, name="base_nav")
    nav = pd.read_csv(base_nav_path)
    if "trade_date" not in nav.columns or "nav" not in nav.columns:
        raise typer.BadParameter("base nav CSV must include trade_date,nav columns")
    nav["trade_date"] = pd.to_datetime(nav["trade_date"], errors="coerce")
    s = nav.dropna(subset=["trade_date"]).set_index("trade_date")["nav"].astype(float)
    return s.reindex(dates).ffill().fillna(float(initial_cash)).rename("base_nav")


def _target_weights_to_available_inventory(
    target_weights: pd.DataFrame,
    close: pd.DataFrame,
    nav: pd.Series,
    *,
    lot: int,
) -> pd.DataFrame:
    previous_weights = target_weights.shift(1).fillna(0.0)
    previous_close = close.shift(1).reindex(previous_weights.index).ffill()
    previous_nav = nav.shift(1).reindex(previous_weights.index).ffill().fillna(float(nav.iloc[0]))
    value = previous_weights.mul(previous_nav, axis=0)
    shares = (value / previous_close.replace(0.0, pd.NA)).replace(
        [float("inf"), float("-inf")], pd.NA
    )
    shares = (shares.fillna(0.0) // lot * lot).astype("int64")
    long = shares.stack().rename("available_shares").reset_index()
    long.columns = ["trade_date", "symbol", "available_shares"]
    return long


def _combine_do_t_nav(
    base_nav: pd.Series,
    trades: pd.DataFrame,
    *,
    initial_cash: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    out = pd.DataFrame({"trade_date": base_nav.index, "base_nav": base_nav.to_numpy(dtype=float)})
    if trades is None or trades.empty:
        out["do_t_net_pnl"] = 0.0
    else:
        t = trades.copy()
        t["trade_date"] = pd.to_datetime(t["trade_date"], errors="coerce")
        pnl = t.groupby("trade_date")["net_pnl"].sum()
        out["do_t_net_pnl"] = out["trade_date"].map(pnl).fillna(0.0)
    out["do_t_cum_pnl"] = out["do_t_net_pnl"].cumsum()
    out["combined_nav"] = out["base_nav"] + out["do_t_cum_pnl"]
    metrics = _nav_metrics(out["base_nav"], out["combined_nav"], initial_cash=initial_cash)
    metrics["do_t_total_net_pnl"] = float(out["do_t_net_pnl"].sum())
    metrics["do_t_return_on_initial_cash"] = float(
        out["do_t_net_pnl"].sum() / max(1.0, initial_cash)
    )
    return out, metrics


def _nav_metrics(
    base_nav: pd.Series,
    combined_nav: pd.Series,
    *,
    initial_cash: float,
) -> dict[str, float]:
    base = pd.Series(base_nav, dtype=float).reset_index(drop=True)
    combined = pd.Series(combined_nav, dtype=float).reset_index(drop=True)
    n = max(1, len(combined))
    base_total = float(base.iloc[-1] / initial_cash - 1.0) if len(base) else 0.0
    combined_total = float(combined.iloc[-1] / initial_cash - 1.0) if len(combined) else 0.0
    combined_ann = (
        float((1.0 + combined_total) ** (252.0 / n) - 1.0)
        if combined_total > -1.0
        else -1.0
    )
    peak = combined.cummax()
    dd = (combined / peak.replace(0.0, pd.NA) - 1.0).fillna(0.0)
    return {
        "base_total_return": base_total,
        "combined_total_return": combined_total,
        "combined_annualized_return": combined_ann,
        "combined_max_drawdown": float(-dd.min()),
        "overlay_total_return_delta": float(combined_total - base_total),
    }


__all__ = ["run_do_t_overlay_v8"]
