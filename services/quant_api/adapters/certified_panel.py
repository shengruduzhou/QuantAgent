"""The certified training panel, as its own manifest describes it."""
from __future__ import annotations

from typing import Any

from quantagent.backtest.quarantine import load_windows
from services.quant_api.adapters.utils import read_json
from services.quant_api.config import CERTIFIED_DATASET, ApiSettings, project_relative

#: What each column measures. ``turnover_20d`` is traded value in CNY, not a rate.
FACTOR_LABELS = {
    "ret_1d": "1 日涨跌幅",
    "ret_5d": "5 日涨跌幅",
    "ret_20d": "20 日涨跌幅",
    "ret_60d": "60 日涨跌幅",
    "px_to_ma_5": "收盘价偏离 5 日均线",
    "px_to_ma_20": "收盘价偏离 20 日均线",
    "px_to_ma_60": "收盘价偏离 60 日均线",
    "vol_20d": "20 日波动率",
    "vol_60d": "60 日波动率",
    "turnover_20d": "20 日平均成交额",
    "volume_ratio_5_20": "5 日均量 ÷ 20 日均量",
    "amihud_20d": "20 日非流动性（Amihud）",
    "high_low_range_20d": "20 日高低价区间",
    "gap_open": "开盘跳空",
    "intraday_range": "当日振幅",
}


def read_certified_panel(settings: ApiSettings) -> dict[str, Any] | None:
    """Columns, horizons and dates of the certified panel, or None when it is not built."""
    root = settings.runtime_root / CERTIFIED_DATASET
    panel, labels, source = root / "dataset.parquet", root / "labels.parquet", root / "manifest.json"
    market = root / "adjusted_market_panel.parquet"
    manifest = read_json(source, None)
    if not panel.is_file() or not labels.is_file() or not isinstance(manifest, dict):
        return None
    factors, horizons, days = (manifest.get(key) for key in ("feature_columns", "horizons", "date_range"))
    if not factors or not horizons or not days:
        return None
    return {
        "panelPath": project_relative(settings, panel),
        "marketPanelPath": project_relative(settings, market) if market.is_file() else None,
        "labelsPath": project_relative(settings, labels),
        "sourcePath": project_relative(settings, source),
        "factors": [{"name": name, "label": FACTOR_LABELS.get(name, name)} for name in factors],
        "horizons": horizons,
        "start": days[0],
        "end": days[1],
        "quarantinedFrom": str(min(window.start for window in load_windows()[0]).date()),
        "rows": manifest.get("rows"),
        "symbols": manifest.get("symbols"),
    }


__all__ = ["FACTOR_LABELS", "read_certified_panel"]
