"""What the market did, from the local daily panel: no download, and nothing about any strategy."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from quantagent.data.ashare.session_gaps import DATED_ST_PROVENANCE

from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.config import ApiSettings

PANEL = Path("data/v7/silver/market_panel/market_panel.parquet")
INDUSTRY = Path("data/u0/pit/industry_sw/industry_sw.parquet")
SESSIONS = 60
MOST_TRADED = 10
#: Sessions of one stock's chart; its yearly high and low need 250.
BARS = 320
#: A flag that is missing for more names than this says nothing about the session.
KNOWN_SHARE = 0.95
_COLUMNS = ["symbol", "trade_date", "close", "amount", "is_limit_up", "is_limit_down"]
_PRICES = ["open", "high", "low", "close", "volume", "amount"]
_FLAGS = ["is_st", "is_st_provenance", "is_limit_up", "is_limit_down"]


class MarketDayService:
    def __init__(self, settings: ApiSettings, securities: SecurityDirectory) -> None:
        self.settings = settings
        self.securities = securities
        self._lock = threading.Lock()
        self._read: tuple[int, int] | None = None
        self._view: dict[str, Any] | None = None
        self._stocks: dict[str, list[dict[str, Any]]] = {}
        self._sessions: dict[str, tuple[tuple[int, int], int]] = {}

    def view(self) -> dict[str, Any] | None:
        """None when there is no panel; computed once per version of the panel."""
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
            return self._view

    def industry(self, name: str) -> list[dict[str, Any]] | None:
        """Every stock of one industry on the last session, the best day first."""
        self.view()
        return self._stocks.get(name)

    def stock(self, symbol: str) -> dict[str, Any] | None:
        """One stock as the panel stores it: prices are not adjusted, so an ex-date shows as a gap.
        ``flags`` is what the exchange said of the last bar; null where nothing dated says it."""
        try:
            rows = pq.read_table(self.settings.runtime_root / PANEL, columns=["trade_date", *_PRICES, *_FLAGS],
                                 filters=[("symbol", "==", symbol)]).to_pandas()
        except OSError:
            return None
        rows = rows[rows["close"] > 0].sort_values("trade_date").tail(BARS)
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
            "symbol": symbol, "name": self.securities.name(symbol), "asOf": last["datetime"], "adjustment": "none",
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
            "sessions": [self._session(date, day) for date, day in rows.groupby("trade_date", sort=True)],
            "industries": self._industries(latest),
            "mostTraded": [
                self._listed(row) for row in latest.dropna(subset=["amount"]).nlargest(MOST_TRADED, "amount").itertuples()],
            "sourcePath": f"runtime/{PANEL.as_posix()}",
        }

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
        """Shenwan level-one industries as last classified; the map is a fixed snapshot."""
        try:
            known = pd.read_parquet(self.settings.runtime_root / INDUSTRY, columns=["symbol", "industry", "system", "end_date"])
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
                "unclassified": int(joined["industry"].isna().sum())}


def _number(value: Any) -> float | None:
    return None if pd.isna(value) else round(float(value), 6)
