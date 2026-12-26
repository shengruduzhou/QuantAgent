"""What the market did, from the local daily panel: no download, and nothing about any strategy."""

from __future__ import annotations

import hashlib
import io
import json
import threading
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from quantagent.data.ashare.session_gaps import DATED_ST_PROVENANCE

from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.adapters.utils import read_json
from services.quant_api.config import ApiSettings

PANEL = Path("data/v7/silver/market_panel/market_panel.parquet")
INDUSTRY = Path("data/u0/pit/industry_sw/industry_sw.parquet")
#: Every stock after the close, one folder for a session; the manifest holds the hash of each table.
SNAPSHOTS = Path("data/u0/eod_snapshots/published")
SESSIONS = 60
MOST_TRADED = 10
#: Sessions of one stock's chart; its yearly high and low need 250.
BARS = 320
#: Charts kept in memory, each about 0.1 MB.
CHARTS = 64
#: A flag that is missing for more names than this says nothing about the session.
KNOWN_SHARE = 0.95
_COLUMNS = ["symbol", "trade_date", "close", "amount", "is_limit_up", "is_limit_down"]
_PRICES = ["open", "high", "low", "close", "volume", "amount"]
_FLAGS = ["is_st", "is_st_provenance", "is_limit_up", "is_limit_down"]
_BOARDS = {"SH_Main": "沪市主板", "SZ_Main": "深市主板", "ChiNext": "创业板", "STAR": "科创板", "BSE": "北交所"}
#: A close this near to the limit price is at the limit: prices move in steps of 0.01.
_HALF_TICK = 0.005


class MarketDayService:
    def __init__(self, settings: ApiSettings, securities: SecurityDirectory) -> None:
        self.settings = settings
        self.securities = securities
        self._lock = threading.Lock()
        self._read: tuple[int, int] | None = None
        self._view: dict[str, Any] | None = None
        self._stocks: dict[str, list[dict[str, Any]]] = {}
        self._charts: dict[str, dict[str, Any] | None] = {}
        self._charts_of: tuple[int, int] | None = None
        self._sessions: dict[str, tuple[tuple[int, int], int]] = {}
        self._closings: dict[str, tuple[tuple[tuple[int, int], ...], dict[str, Any] | None]] = {}

    def view(self) -> dict[str, Any] | None:
        """None when there is no panel; computed once per version of the panel. The panel holds the stocks tracked
        here and not the whole market: that is ``wholeMarket``, null where the last session has no closing snapshot."""
        path = self.settings.runtime_root / PANEL
        with self._lock:
            try:
                seen = path.stat()
            except OSError:
                return None
            version = (seen.st_mtime_ns, seen.st_size)
            if version != self._read:
                self._view = self._compute(path)
                self._read = version
            view = self._view
        return view and {**view, "wholeMarket": self._whole_market(*(session["date"] for session in view["sessions"][-2:]))}

    def industry(self, name: str) -> list[dict[str, Any]] | None:
        """Every stock of one industry on the last session, the best day first."""
        self.view()
        return self._stocks.get(name)

    def stock(self, symbol: str) -> dict[str, Any] | None:
        """One stock as the panel stores it: prices are not adjusted, so an ex-date shows as a gap.
        ``flags`` is what the exchange said of the last bar; null where nothing dated says it.
        One reader at a time, and once per version of the panel: every view of a stock asks for this."""
        path = self.settings.runtime_root / PANEL
        with self._lock:
            try:
                seen = path.stat()
                version = (seen.st_mtime_ns, seen.st_size)
                if version != self._charts_of or len(self._charts) >= CHARTS:
                    self._charts, self._charts_of = {}, version
                if symbol not in self._charts:
                    self._charts[symbol] = self._chart(symbol, _last_bars(path, symbol))
            except OSError:
                return None
            chart = self._charts[symbol]
        return chart and {**chart, "name": self.securities.name(symbol)}

    @staticmethod
    def _chart(symbol: str, rows: pd.DataFrame) -> dict[str, Any] | None:
        if rows.empty:
            return None
        bars = [{"datetime": row.trade_date.date().isoformat(), "symbol": symbol,
                 **{name: _number(getattr(row, name)) for name in _PRICES}} for row in rows.itertuples()]
        last, before = bars[-1], bars[-2]["close"] if len(bars) > 1 else None
        said = rows.iloc[-1]
        up, down = said["is_limit_up"], said["is_limit_down"]
        return {
            "flags": {"st": bool(said["is_st"]) if said["is_st_provenance"] == DATED_ST_PROVENANCE else None,
                      "limit": None if pd.isna(up) or pd.isna(down) else "up" if up else "down" if down else "none"},
            "symbol": symbol, "asOf": last["datetime"], "adjustment": "none",
            "snapshot": {"lastPrice": last["close"], "prevClose": before,
                         "changePercent": None if before is None else (last["close"] / before - 1) * 100,
                         **{name: last[name] for name in _PRICES if name != "close"}},
            "valuation": {}, "bars": bars, "sourcePath": f"runtime/{PANEL.as_posix()}",
        }

    def sessions_since(self, first: str) -> int | None:
        """How many sessions the panel holds from that day on; None without a panel."""
        path = self.settings.runtime_root / PANEL
        try:
            seen = path.stat()
            version = (seen.st_mtime_ns, seen.st_size)
            known = self._sessions.get(first)
            if known is None or known[0] != version:
                dates = pq.read_table(path, columns=["trade_date"], filters=[("trade_date", ">=", pd.Timestamp(first))])
                known = self._sessions[first] = (version, len(dates["trade_date"].unique()))
            return known[1]
        except (OSError, ValueError):
            return None

    def _compute(self, path: Path) -> dict[str, Any] | None:
        self._stocks = {}
        groups = pq.ParquetFile(path)
        column = groups.schema_arrow.names.index("trade_date")
        parts = [groups.metadata.row_group(number).column(column).statistics for number in range(groups.num_row_groups)]
        if not parts or any(part is None or not part.has_min_max for part in parts):
            return None
        since = pd.Timestamp(max(part.max for part in parts)) - pd.Timedelta(days=2 * SESSIONS)
        rows = pq.read_table(path, columns=_COLUMNS, filters=[("trade_date", ">=", since)]).to_pandas()
        rows = rows[rows["close"] > 0].sort_values(["symbol", "trade_date"])
        rows["change"] = rows["close"] / rows.groupby("symbol")["close"].shift() - 1
        dates = sorted(rows["trade_date"].unique())[-SESSIONS:]
        if len(dates) < 2:
            return None
        rows = rows[rows["trade_date"] >= dates[0]]
        latest = rows[rows["trade_date"] == dates[-1]]
        return {
            "date": pd.Timestamp(dates[-1]).date().isoformat(),
            "tracked": {"stocks": len(latest), "without": self._left_out(set(latest["symbol"]))},
            "sessions": [self._session(date, day) for date, day in rows.groupby("trade_date", sort=True)],
            "industries": self._industries(latest),
            "mostTraded": [
                self._listed(row) for row in latest.dropna(subset=["amount"]).nlargest(MOST_TRADED, "amount").itertuples()],
            "sourcePath": f"runtime/{PANEL.as_posix()}",
        }

    def _left_out(self, tracked: set[str]) -> list[str]:
        """What the panel lacks, in words: whole boards, and on its own boards every stock listed after its newest one."""
        known = self.securities.listings()
        held = [row for symbol, row in known.items() if symbol in tracked]
        boards = {row["board"] for row in held}
        others = [row for symbol, row in known.items() if symbol not in tracked]
        newest = max((row["listed"] for row in held if row["listed"]), default=None)
        words = [name for board, name in _BOARDS.items() if held and board not in boards and any(row["board"] == board for row in others)]
        if newest and any(row["board"] in boards and row["listed"] and row["listed"] > newest for row in others):
            words.append(f"{newest} 以后上市的股票")
        return words

    def _whole_market(self, before: str, day: str) -> dict[str, Any] | None:
        """Every stock that traded that day. A day without a snapshot is no zero, and nothing is compared with it."""
        today, previous = self._closing(day), self._closing(before)
        return today and {**today, "valueTradedBefore": previous and previous["valueTraded"]}

    def _closing(self, day: str) -> dict[str, Any] | None:
        """One session of the closing snapshots, read once per version of its files."""
        folder = self.settings.runtime_root / SNAPSHOTS / day
        files = [folder / name for name in ("manifest.json", "daily_bars.parquet", "security_evidence.parquet")]
        try:
            version = tuple((seen.st_mtime_ns, seen.st_size) for seen in map(Path.stat, files))
            known = self._closings.get(day)
            if known is None or known[0] != version:
                known = self._closings[day] = (version, self._count(day, *files))
            return known[1]
        except OSError:
            return None

    def _count(self, day: str, manifest: Path, bars: Path, evidence: Path) -> dict[str, Any] | None:
        """None when a table is not the one its manifest recorded. The changes are against the previous close of the
        exchange, which already allows for dividends, and the limits are the prices the exchange set for that day."""
        priced = read_published(manifest, bars, ["symbol", "close", "prev_close", "amount"])
        limits = read_published(manifest, evidence, ["symbol", "limit_up", "limit_down"])
        if priced is None or limits is None:
            return None
        rows = priced.merge(limits, on="symbol", how="left")
        rows = rows[rows["close"] > 0].copy()
        rows["change"] = rows["close"] / rows["prev_close"].where(rows["prev_close"] > 0) - 1
        rows["is_limit_up"] = (rows["close"] > rows["limit_up"] - _HALF_TICK).where(rows["limit_up"].notna())
        rows["is_limit_down"] = (rows["close"] < rows["limit_down"] + _HALF_TICK).where(rows["limit_down"].notna())
        return {**self._session(day, rows), "sourcePath": f"runtime/{(SNAPSHOTS / day / bars.name).as_posix()}"}

    def _listed(self, row: Any) -> dict[str, Any]:
        return {"symbol": row.symbol, "name": self.securities.name(row.symbol), "close": float(row.close),
                "change": _number(row.change), "valueTraded": _number(row.amount)}

    @staticmethod
    def _session(date: Any, day: pd.DataFrame) -> dict[str, Any]:
        def flagged(column: str) -> int | None:
            known = day[column].notna()
            return int(day.loc[known, column].astype(bool).sum()) if known.mean() >= KNOWN_SHARE else None

        change = day["change"].dropna()
        value = day["amount"].sum(min_count=1)
        return {
            "date": pd.Timestamp(date).date().isoformat(), "stocks": len(day),
            "up": int((change > 0).sum()), "down": int((change < 0).sum()), "flat": int((change == 0).sum()),
            "limitUp": flagged("is_limit_up"), "limitDown": flagged("is_limit_down"),
            "median": _number(change.median()), "valueTraded": _number(value),
        }

    def _industries(self, latest: pd.DataFrame) -> dict[str, Any] | None:
        """Shenwan level-one industries as last classified; ``asOf`` is the day the classification ends."""
        path = self.settings.runtime_root / INDUSTRY
        try:
            known = pd.read_parquet(path, columns=["symbol", "industry", "system", "end_date"])
        except (OSError, ValueError, KeyError):
            return None
        known = known[(known["system"] == "SW2021") & known["end_date"].isna()].drop_duplicates("symbol", keep="last")
        joined = latest.merge(known[["symbol", "industry"]], on="symbol", how="left")
        self._stocks = {
            str(name).split(":", 1)[-1]: [self._listed(row) for row in group.sort_values("change", ascending=False).itertuples()]
            for name, group in joined.groupby("industry")}
        rows = [  # a page asks for an industry by its name and shows the label, which is translated
            {"name": str(name).split(":", 1)[-1], "label": str(name).split(":", 1)[-1], "stocks": len(group),
             "up": int((group["change"] > 0).sum()), "median": _number(group["change"].median()),
             "valueTraded": _number(group["amount"].sum(min_count=1))}
            for name, group in joined.groupby("industry")]
        return {"rows": sorted(rows, key=lambda row: -(row["median"] if row["median"] is not None else float("-inf"))),
                "unclassified": int(joined["industry"].isna().sum()),
                "asOf": (read_json(path.with_name("manifest.json")) or {}).get("end_date")}


def read_published(manifest: Path, table: Path, columns: list[str]) -> pd.DataFrame | None:
    """A table of a closing snapshot; None when it is not the one its manifest recorded."""
    try:
        content = table.read_bytes()
        if hashlib.sha256(content).hexdigest() != json.loads(manifest.read_text(encoding="utf-8"))["files"][table.name]["sha256"]:
            return None
        return pd.read_parquet(io.BytesIO(content), columns=columns)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _last_bars(path: Path, symbol: str) -> pd.DataFrame:
    """The last ``BARS`` priced rows of one stock. The panel is sorted by date, so it is read from its end, one row
    group at a time, and only until no older one can hold a later day: the whole of it takes 1.2 GB."""
    columns = ["trade_date", *_PRICES, *_FLAGS]
    with pq.ParquetFile(path) as panel:
        dates = panel.schema_arrow.names.index("trade_date")

        def newest(group: int) -> pd.Timestamp:
            said = panel.metadata.row_group(group).column(dates).statistics
            return pd.Timestamp(said.max) if said is not None and said.has_min_max else pd.Timestamp.max

        found = panel.schema_arrow.empty_table().select(columns).to_pandas()
        for group in sorted(range(panel.num_row_groups), key=newest, reverse=True):
            if len(found) == BARS and newest(group) < found["trade_date"].iloc[0]:
                break
            mine = pc.equal(panel.read_row_group(group, columns=["symbol"], use_threads=False)["symbol"], symbol)
            if pc.any(mine).as_py():
                rows = panel.read_row_group(group, columns=columns, use_threads=False).filter(mine).to_pandas()
                found = pd.concat([rows[rows["close"] > 0], found]).sort_values("trade_date", kind="stable").tail(BARS)
    return found


def _number(value: Any) -> float | None:
    return None if pd.isna(value) else round(float(value), 6)
