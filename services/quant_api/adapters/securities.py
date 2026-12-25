"""Codes and names of A-share securities, delisted ones included."""
from __future__ import annotations

import threading
from typing import Any

from services.quant_api.adapters.utils import read_parquet_rows
from services.quant_api.config import ApiSettings


class SecurityDirectory:
    def __init__(self, settings: ApiSettings) -> None:
        self._path = settings.runtime_root / "data" / "u0" / "security_master.parquet"
        self._lock = threading.Lock()
        self._loaded_at: int | None = None
        self._rows: dict[str, dict[str, Any]] = {}

    def _securities(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            modified = self._path.stat().st_mtime_ns if self._path.exists() else None
            if modified != self._loaded_at:
                rows = read_parquet_rows(self._path, columns=["symbol", "name", "status", "board", "listing_date"]) if modified else []
                self._rows = {str(row["symbol"]): row for row in rows}
                self._loaded_at = modified
            return self._rows

    def name(self, symbol: str) -> str | None:
        return (self._securities().get(symbol) or {}).get("name")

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
        return sorted(found, key=lambda row: (row["status"] != "listed", row["symbol"]))[:limit]
