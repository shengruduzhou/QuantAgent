"""Codes and names of A-share securities, delisted ones included."""
from __future__ import annotations

import re
import threading
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any

from quantagent.data.ashare.symbols import SymbolError, identify

from services.quant_api.adapters.closing_snapshots import SNAPSHOTS, published_days, read_published
from services.quant_api.adapters.utils import read_parquet_rows
from services.quant_api.config import ApiSettings

#: The exchange pads a short name with blanks: "五 粮 液".
_PADDING = re.compile(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])")
#: On its ex-date a stock carries a mark, and the name loses its end: "XD贵州茅".
_EX_DATE = re.compile(r"X[DR]|DR")
#: That mark, or the one of a stock's first days on the market: "N长鹰", "C优邦科技".
_MARK = re.compile(r"^(?:X[DR]|DR|[NC](?=[\u3400-\u9fff]))")
#: Closing snapshots looked through for a name without that mark.
_LOOKED_BACK = 5


def tidy(name: str | None) -> str | None:
    """A name as it is shown."""
    return name and _PADDING.sub("", name)


def _letters(text: str) -> str:
    """What a search compares: full-width letters, blanks and capitals make no difference."""
    return "".join(unicodedata.normalize("NFKC", text).split()).lower()


def _changed(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


class SecurityDirectory:
    """The security master says what exists; the closing snapshots say how it is called now, and what was listed since."""

    def __init__(self, settings: ApiSettings) -> None:
        self._root = settings.runtime_root
        self._path = self._root / "data" / "u0" / "security_master.parquet"
        #: The delistings read after the master was built.
        self._gone = self._root / "data" / "u0" / "pit" / "delisting_fresh" / "delisting_intervals.parquet"
        self._lock = threading.Lock()
        self._version: tuple[Any, ...] | None = None
        self._days: list[str] = []
        self._rows: dict[str, dict[str, Any]] = {}
        self._mastered = False

    def _securities(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            folder = _changed(self._root / SNAPSHOTS)
            if self._version is None or folder != self._version[0]:
                self._days = published_days(self._root)[:_LOOKED_BACK]
            version = (folder, _changed(self._path), *(_changed(self._root / SNAPSHOTS / day / "manifest.json") for day in self._days))
            if version != self._version:
                self._rows, self._version = self._read(), version
            return self._rows

    def _read(self) -> dict[str, dict[str, Any]]:
        columns = ["symbol", "name", "status", "board", "listing_date", "delisting_date"]
        rows = {str(row["symbol"]): {**row, "name": tidy(row.get("name")), "former": None} for row in read_parquet_rows(self._path, columns=columns)}
        self._mastered = bool(rows)
        named: set[str] = set()
        marked: dict[str, str] = {}
        for day in self._days:
            table = read_published(self._root / SNAPSHOTS / day / "manifest.json", self._root / SNAPSHOTS / day / "security_evidence.parquet", ["symbol", "security_name"])
            for symbol, said in () if table is None else table.itertuples(index=False):
                name = "".join(unicodedata.normalize("NFKC", said).split()) if isinstance(said, str) else ""
                if not name or symbol in named:
                    continue
                if _EX_DATE.match(name):
                    marked.setdefault(symbol, name)
                else:
                    named.add(symbol)
                    self._call(rows, symbol, name)
        for symbol, name in marked.items():
            if symbol not in rows:                       # nothing better is known of it
                self._call(rows, symbol, name)
        return rows

    @staticmethod
    def _call(rows: dict[str, dict[str, Any]], symbol: str, name: str) -> None:
        row = rows.get(symbol)
        if row is None:
            try:
                board = identify(symbol).board
            except SymbolError:
                return
            rows[symbol] = {"symbol": symbol, "name": name, "former": None, "status": "listed", "board": board, "listing_date": None, "delisting_date": None}
        else:
            # A name of one day ("XD白云机", "N长鹰") is no earlier name.
            row["name"], row["former"] = name, None if _MARK.match(row["name"] or "") else row["name"]

    def complete(self) -> bool:
        """Whether the security master was read. Without it, a code that is missing here may still exist."""
        return bool(self._securities()) and self._mastered

    def name(self, symbol: str) -> str | None:
        return (self._securities().get(symbol) or {}).get("name")

    def delisted_since(self, symbol: str) -> str | None:
        """The day a stock left the exchange; None while nothing here says it has."""
        row = self._securities().get(symbol) or {}
        if row.get("status") == "delisted" and row.get("delisting_date"):
            return str(row["delisting_date"])[:10]
        return self._gone_since().get(symbol)

    def _gone_since(self) -> dict[str, str]:
        later = read_parquet_rows(self._gone, columns=["symbol", "status", "effective_start"]) if self._gone.exists() else []
        return {found["symbol"]: str(found["effective_start"])[:10] for found in reversed(later) if found["status"] == "delisted"}

    def listings(self) -> dict[str, dict[str, str | None]]:
        """Board and first day of trading of every security; null where the master does not say."""
        return {symbol: {"board": row.get("board"), "listed": (row.get("listing_date") or "")[:10] or None}
                for symbol, row in self._securities().items()}

    def search(self, needle: str, limit: int) -> list[dict[str, Any]]:
        """Match on code or name, the one before a change included. ``former`` is given only where nothing else matched."""
        wanted, gone, today = _letters(needle), self._gone_since(), date.today().isoformat()
        found = []
        for symbol, row in self._securities().items():
            now = wanted in symbol.lower() or wanted in _letters(row["name"] or "")
            if now or wanted in _letters(row["former"] or ""):
                left = gone.get(symbol)
                found.append({**row, "status": "delisted" if left and left <= today else row["status"], "former": None if now else row["former"]})
        return sorted(found, key=lambda row: (row["status"] != "listed", row["symbol"]))[:limit]
