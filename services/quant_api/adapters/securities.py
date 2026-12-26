"""Codes and names of A-share securities, delisted ones included."""
from __future__ import annotations

import re
import threading
from typing import Any

from services.quant_api.adapters.utils import read_parquet_rows
from services.quant_api.config import ApiSettings

#: The exchange pads a short name with blanks: "五 粮 液".
_PADDING = re.compile(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])")


def tidy(name: str | None) -> str | None:
    """A name as it is shown."""
    return name and _PADDING.sub("", name)


class SecurityDirectory:
    def __init__(self, settings: ApiSettings) -> None:
        self._path = settings.runtime_root / "data" / "u0" / "security_master.parquet"
        self._lock = threading.Lock()
        self._loaded_at: int | None = None
        self._rows: dict[str, dict[str, Any]] = {}
        #: The delistings read after the master was built.
        self._gone = settings.runtime_root / "data" / "u0" / "pit" / "delisting_fresh" / "delisting_intervals.parquet"

    def _securities(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            modified = self._path.stat().st_mtime_ns if self._path.exists() else None
            if modified != self._loaded_at:
                rows = read_parquet_rows(self._path, columns=["symbol", "name", "status", "board", "listing_date", "delisting_date"]) if modified else []
                self._rows = {str(row["symbol"]): row for row in rows}
                self._loaded_at = modified
            return self._rows

    def name(self, symbol: str) -> str | None:
        return tidy((self._securities().get(symbol) or {}).get("name"))

    def delisted_since(self, symbol: str) -> str | None:
        """The day a stock left the exchange; None while nothing here says it has."""
        row = self._securities().get(symbol) or {}
        if row.get("status") == "delisted" and row.get("delisting_date"):
            return str(row["delisting_date"])[:10]
        later = read_parquet_rows(self._gone, columns=["symbol", "status", "effective_start"]) if self._gone.exists() else []
        return next((str(found["effective_start"])[:10] for found in later
                     if found["symbol"] == symbol and found["status"] == "delisted"), None)

    def listings(self) -> dict[str, dict[str, str | None]]:
        """Board and first day of trading of every security; null where the master does not say."""
        return {symbol: {"board": row.get("board"), "listed": (row.get("listing_date") or "")[:10] or None}
                for symbol, row in self._securities().items()}

    def search(self, needle: str, limit: int) -> list[dict[str, Any]]:
        """Match on code or name; vendor names are padded, so spaces are ignored."""
        wanted = "".join(needle.split()).lower()
        found = [
            row for symbol, row in self._securities().items()
            if wanted in symbol.lower() or wanted in "".join(str(row["name"]).split()).lower()
        ]
        return [{**row, "name": tidy(row["name"])} for row in sorted(found, key=lambda row: (row["status"] != "listed", row["symbol"]))[:limit]]
