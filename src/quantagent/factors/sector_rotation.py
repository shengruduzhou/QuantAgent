from __future__ import annotations

import pandas as pd


def sector_relative_strength(frame: pd.DataFrame, sector_column: str = "sector", window: int = 20) -> pd.DataFrame:
    data = _prepare(frame, sector_column)
    market = data.groupby("trade_date", sort=False)["stock_return"].transform("mean")
    data["relative_return"] = data["stock_return"] - market
    data["relative_strength"] = data.groupby(sector_column, sort=False)["relative_return"].transform(
        lambda s: s.rolling(window, min_periods=window).mean()
    )
    return _sector_mean(data, sector_column, "relative_strength", "sector_relative_strength")


def _prepare(frame: pd.DataFrame, sector_column: str) -> pd.DataFrame:
    required = {"trade_date", "symbol", "open", "high", "low", "close", "volume", "amount", sector_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    data = frame.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"])
    data = data.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    data["stock_return"] = data.groupby("symbol", sort=False)["close"].pct_change()
    return data


def _sector_mean(data: pd.DataFrame, sector_column: str, source: str, target: str) -> pd.DataFrame:
    return data.groupby(["trade_date", sector_column], sort=False)[source].mean().rename(target).reset_index()
