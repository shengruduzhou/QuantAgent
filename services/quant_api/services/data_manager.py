"""What a data file on the server covers, and the files waiting to be imported."""
from __future__ import annotations

from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any, Callable

import pandas as pd
import polars as pl

from quantagent.data.ashare.session_gaps import (
    GAP_KIND_TRAILING,
    GAP_UNEXPLAINED,
    classified_gaps,
    load_delisting_evidence,
    load_suspension_evidence,
)
from services.quant_api.adapters.trading_calendar import read_sessions
from services.quant_api.config import ApiSettings, input_path, project_relative
from services.quant_api.services.governance import BLIND_START
from services.quant_api.services.market_day import PANEL
from services.quant_api.services.paper_market import DELISTINGS

#: The check holds one key per row; 16 million rows need about 1.7 GB.
MAX_ROWS = 40_000_000
MAX_CSV_BYTES = 1_000_000_000
_SUFFIXES = (".parquet", ".csv")
_TEXT_DATES = ("%Y-%m-%d", "%Y%m%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d")
_LISTED_DAYS = 12
_TYPICAL_DAYS = 20
#: Where the dated halts are, the strongest source first (`scripts/fresh_blind_daily.py::SUSPENSION_DIRS`).
_HALTS = ("data/u0/pit/suspension_exchange", "data/u0/pit", "data/u0/pit/suspension_fresh")
#: What a stock has to look back on before the window, as in the healthcheck.
_LOOK_BACK = pd.Timedelta(days=60)


class DataManagerService:
    def __init__(self, settings: ApiSettings, name: Callable[[str], str | None] = lambda symbol: None) -> None:
        self.settings, self.name = settings, name

    def quarantine_files(self) -> list[dict[str, Any]]:
        """Files an operator put on the server, not yet part of any dataset."""
        root = self.settings.runtime_root / "import_quarantine"
        files = [path for path in sorted(root.rglob("*")) if path.is_file() and path.suffix.lower() in _SUFFIXES]
        return [{
            "path": project_relative(self.settings, path),
            "sizeBytes": path.stat().st_size,
            "modifiedAt": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
        } for path in files]

    def extent(self, value: str, *, date_column: str, symbol_column: str) -> dict[str, Any]:
        """Rows, stocks and period of a Parquet file: two of its columns, read once for each state of the file, so a page
        can show them unasked. Without a period where the file has no such column."""
        path = input_path(self.settings, value)
        if path.suffix.lower() != ".parquet" or not path.is_file():
            raise ValueError("runtime 里没有这个 Parquet 文件。")
        state = path.stat()
        return _extent(path, (state.st_mtime_ns, state.st_size), date_column, symbol_column)

    def coverage(self, value: str, *, date_column: str, symbol_column: str) -> dict[str, Any]:
        """Dates, stocks, duplicate keys and missing sessions of one file."""
        path = input_path(self.settings, value)
        if not path.is_file():
            raise ValueError("runtime 里没有这个文件。")
        scan = _scan(path)
        schema = scan.collect_schema()
        absent = [name for name in (date_column, symbol_column) if name not in schema]
        if absent:
            raise ValueError(f"文件里没有 {'、'.join(absent)} 列，查不了覆盖。")
        rows = scan.select(pl.len()).collect().item()
        if rows > MAX_ROWS:
            raise ValueError(f"文件有 {rows:,} 行，超过一次检查的上限 {MAX_ROWS:,} 行。")
        keys = scan.select(
            pl.col(symbol_column).cast(pl.String).str.strip_chars().alias("symbol"),
            _stamp(date_column, schema[date_column]).alias("stamp"),
        ).filter(pl.col("symbol").str.len_chars() > 0, pl.col("stamp").is_not_null())
        symbols, days = pl.collect_all([
            keys.group_by("symbol").agg(pl.len().alias("rows"), pl.col("stamp").n_unique().alias("unique"), pl.col("stamp").max().dt.date().alias("last")),
            keys.group_by(pl.col("stamp").dt.date().alias("day")).agg(pl.len().alias("rows")).sort("day"),
        ])
        if days.is_empty():
            raise ValueError(f"{date_column} 列读不出日期，或者 {symbol_column} 列是空的。")
        observed: list[date] = days["day"].to_list()
        per_day: list[int] = days["rows"].to_list()
        sessions, calendar_issue = read_sessions(self.settings.runtime_root)
        known = bool(sessions) and observed[-1] <= sessions[-1]
        missing = sorted({day for day in sessions if observed[0] <= day <= observed[-1]} - set(observed))
        closed = sorted(set(observed) - set(sessions))
        earlier = per_day[-1 - _TYPICAL_DAYS:-1]
        return {
            "path": project_relative(self.settings, path),
            "rows": rows,
            "unreadableRows": rows - int(symbols["rows"].sum()),
            "symbolCount": symbols.height,
            "lastDaySymbols": int((symbols["last"] == observed[-1]).sum()),
            "dateStart": observed[0].isoformat(),
            "dateEnd": observed[-1].isoformat(),
            "lastDayRows": per_day[-1],
            "typicalDayRows": round(median(earlier)) if earlier else None,
            "duplicateKeys": int((symbols["rows"] - symbols["unique"]).sum()),
            "missingSessions": _days(missing) if known else None,
            "closedDays": _days(closed) if known else None,
            "calendarIssue": None if known else calendar_issue or f"交易日历只到 {sessions[-1]}，不覆盖这份数据",
        }

    def unexplained_gaps(self) -> dict[str, Any]:
        """The stocks behind "240 missing days that nothing explains": which ones, how many sessions, from when to when.
        The healthcheck records only the numbers, so the names are worked out here, by its own rule: from the panel, the
        calendar, and the dated halts and delistings."""
        root, start = self.settings.runtime_root, pd.Timestamp(BLIND_START)
        sessions, issue = read_sessions(root)
        if issue:
            raise ValueError(issue)
        bars = pd.read_parquet(root / PANEL, columns=["symbol", "trade_date"], filters=[("trade_date", ">=", start - _LOOK_BACK)])
        halts, read_for = load_suspension_evidence(root / folder for folder in _HALTS)
        left = load_delisting_evidence([root / path for path in DELISTINGS]).set_index("symbol")["effective_start"]
        gaps = classified_gaps(bars, pd.DatetimeIndex(sessions), halts, read_for, left if len(left) else None, start)
        gaps = gaps[gaps["classification"] == GAP_UNEXPLAINED]
        stocks = [{
            "symbol": symbol, "name": self.name(symbol), "stopped": kind == GAP_KIND_TRAILING, "days": len(days),
            "first": days.min().date().isoformat(), "last": days.max().date().isoformat(),
        } for (kind, symbol), days in gaps.groupby(["gap_kind", "symbol"])["trade_date"]]
        return {"since": BLIND_START, "through": bars["trade_date"].max().date().isoformat(),
                "stocks": sorted(stocks, key=lambda row: (row["stopped"], row["symbol"])), "sourcePath": f"runtime/{PANEL.as_posix()}"}


@lru_cache(maxsize=64)
def _extent(path: Path, state: tuple[int, int], date_column: str, symbol_column: str) -> dict[str, Any]:
    scan = pl.scan_parquet(path)
    schema = scan.collect_schema()
    if symbol_column not in schema:
        raise ValueError(f"文件里没有 {symbol_column} 列，数不出有多少只股票。")
    held = {"rows": pl.len(), "symbolCount": pl.col(symbol_column).drop_nulls().n_unique()}
    if date_column in schema:
        held |= {"dateStart": pl.col(date_column).min(), "dateEnd": pl.col(date_column).max()}
    found = scan.select(**held).collect(engine="streaming")
    ends = [column for column in ("dateStart", "dateEnd") if column in found.columns]
    days = found.select(_stamp(column, schema[date_column]).dt.date() for column in ends).row(0, named=True) if ends else {}
    first, last = days.get("dateStart"), days.get("dateEnd")
    return {"rows": found["rows"].item(), "symbolCount": found["symbolCount"].item(),
            "dateStart": first and first.isoformat(), "dateEnd": last and last.isoformat()}


def _days(values: list[date]) -> dict[str, Any]:
    return {"count": len(values), "first": values[0].isoformat() if values else None, "latest": [day.isoformat() for day in reversed(values[-_LISTED_DAYS:])]}


def _scan(path: Path) -> pl.LazyFrame:
    if path.suffix.lower() == ".parquet":
        return pl.scan_parquet(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("只能检查 Parquet 和 CSV 文件。")
    if path.stat().st_size > MAX_CSV_BYTES:
        raise ValueError("CSV 超过 1 GB，请先转成 Parquet 再检查。")
    # Every column as text: a guessed type would turn code 000001 into 1.
    return pl.scan_csv(path, infer_schema=False)


def _stamp(column: str, dtype: pl.DataType) -> pl.Expr:
    value = pl.col(column)
    if isinstance(dtype, pl.Datetime) and dtype.time_zone:
        # Midnight in Shanghai is the previous day in UTC.
        value = value.dt.convert_time_zone("Asia/Shanghai").dt.replace_time_zone(None)
    if dtype.is_temporal():
        return value.cast(pl.Datetime("us"))
    text = value.cast(pl.String).str.strip_chars()
    return pl.coalesce(text.str.to_datetime(pattern, time_unit="us", strict=False) for pattern in _TEXT_DATES)
