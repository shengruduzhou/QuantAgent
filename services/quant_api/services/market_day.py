"""What the whole market did, from the local daily panel: no download, and nothing about any strategy."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.config import ApiSettings

PANEL = Path("data/v7/silver/market_panel/market_panel.parquet")
INDUSTRY = Path("data/u0/pit/industry_sw/industry_sw.parquet")
SESSIONS = 60
MOST_TRADED = 10
#: A flag that is missing for more names than this says nothing about the session.
KNOWN_SHARE = 0.95
_COLUMNS = ["symbol", "trade_date", "close", "amount", "is_limit_up", "is_limit_down"]


class MarketDayService:
    def __init__(self, settings: ApiSettings, securities: SecurityDirectory) -> None:
        self.settings = settings
        self.securities = securities
        self._lock = threading.Lock()
        self._read: tuple[int, int] | None = None
        self._view: dict[str, Any] | None = None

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

    def _compute(self, path: Path) -> dict[str, Any] | None:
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
                {"symbol": row.symbol, "name": self.securities.name(row.symbol), "close": float(row.close),
                 "change": _number(row.change), "valueTraded": float(row.amount)}
                for row in latest.dropna(subset=["amount"]).nlargest(MOST_TRADED, "amount").itertuples()],
            "sourcePath": f"runtime/{PANEL.as_posix()}",
        }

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
        rows = [
            {"name": str(name).split(":", 1)[-1], "stocks": len(group), "up": int((group["change"] > 0).sum()),
             "median": _number(group["change"].median()), "valueTraded": _number(group["amount"].sum(min_count=1))}
            for name, group in joined.groupby("industry")]
        return {"rows": sorted(rows, key=lambda row: -(row["median"] if row["median"] is not None else float("-inf"))),
                "unclassified": int(joined["industry"].isna().sum())}


def _number(value: Any) -> float | None:
    return None if pd.isna(value) else round(float(value), 6)
