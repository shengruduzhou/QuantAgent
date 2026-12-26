"""What the market did, from what this machine holds: no download, and nothing about any strategy.

The daily panel holds the stocks tracked here and gets a session at noon of the next weekday. The closing
snapshot holds the whole market and is there the same evening. A page shows the newer one and says which it is."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from quantagent.data.ashare.session_gaps import DATED_ST_PROVENANCE

from services.quant_api.adapters.securities import SecurityDirectory, tidy
from services.quant_api.adapters.trading_calendar import read_sessions
from services.quant_api.adapters.utils import read_json
from services.quant_api.config import ApiSettings
from services.quant_api.services.schedule import prices_on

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
#: The daily panel holds traded prices from here on; before it, a vendor's forward-adjusted ones.
_PANEL_RAW_SINCE = "2026-05-19"


@dataclass(frozen=True)
class _Day:
    """One session of one set of stocks."""

    figures: dict[str, Any]
    #: By symbol: the prices of the day, the change and the flags.
    rows: pd.DataFrame
    industries: dict[str, Any] | None
    #: The stocks of each industry, the best day first.
    stocks: dict[str, list[dict[str, Any]]]
    most_traded: list[dict[str, Any]]
    #: Every code of the source, with those that did not trade that day.
    codes: frozenset[str]
    source: str
    #: A closing snapshot of the whole market, not the panel.
    snapshot: bool


class MarketDayService:
    def __init__(self, settings: ApiSettings, securities: SecurityDirectory, histories: Any = None) -> None:
        self.settings = settings
        self.securities = securities
        #: `stock_history.StockHistories`: one stock's bars since listing, adjusted.
        self.histories = histories
        self._lock = threading.Lock()
        self._read: tuple[int, int] | None = None
        self._panel: tuple[_Day, list[dict[str, Any]]] | None = None
        self._charts: dict[str, dict[str, Any] | None] = {}
        self._charts_of: tuple[int, int] | None = None
        self._known: pd.Series | None = None
        self._classes_of: int | None = None
        self._sessions: dict[str, tuple[tuple[int, int], int]] = {}
        self._closings: dict[str, tuple[tuple[tuple[int, int], ...], _Day | None]] = {}

    def view(self) -> dict[str, Any] | None:
        """None when there is no panel. ``sessions`` counts the stocks tracked here. Everything else is of the newest
        session: of the whole market where it has a closing snapshot, else of the tracked stocks (``wholeMarket`` is null)."""
        tracked = self._tracked()
        if tracked is None:
            return None
        panel, sessions = tracked
        whole = self._closing_since(panel.figures["date"])
        newest = whole or panel
        return {
            "date": newest.figures["date"],
            "wholeMarket": whole and {**whole.figures, "valueTradedBefore": self._value_before(whole.figures["date"]), "sourcePath": whole.source},
            "tracked": {"date": panel.figures["date"], "sessionsBehind": self._behind(panel.figures["date"], newest.figures["date"]),
                        "pricesOn": prices_on(newest.figures["date"]),
                        "stocks": panel.figures["stocks"], "without": self._left_out(set(panel.rows.index))},
            "sessions": sessions,
            "industries": newest.industries,
            "mostTraded": newest.most_traded,
            "sourcePath": panel.source,
        }

    def industry(self, name: str) -> list[dict[str, Any]] | None:
        """Every stock of one industry on the newest session, the best day first."""
        newest = self._newest()
        return newest and newest.stocks.get(name)

    def _tracked(self) -> tuple[_Day, list[dict[str, Any]]] | None:
        """The last session of the panel and the count of each of its last sessions; read once per version of the panel."""
        path = self.settings.runtime_root / PANEL
        with self._lock:
            try:
                seen = path.stat()
            except OSError:
                return None
            if (version := (seen.st_mtime_ns, seen.st_size)) != self._read:
                self._panel, self._read = self._compute(path), version
            return self._panel

    def _behind(self, held: str, newest: str) -> int | None:
        """How many sessions the panel lacks of the newest one; None where the calendar does not cover both days."""
        days = [day.isoformat() for day in read_sessions(self.settings.runtime_root)[0]]
        return sum(held < day <= newest for day in days) if days and days[0] <= held and newest <= days[-1] else None

    def _newest(self) -> _Day | None:
        tracked = self._tracked()
        return self._closing_since(tracked[0].figures["date"] if tracked else "") or (tracked and tracked[0])

    def stock(self, symbol: str) -> dict[str, Any] | None:
        """One stock: its bars since listing, adjusted forward to the last of them (``stock_history``), and the prices of
        its newest session. ``flags`` is what the exchange said of that session; null where nothing dated says it.
        Where this machine has no such history, the bars of the daily panel as it stores them (``priceNotes`` says what
        they are), and a closing snapshot has the newest prices before the panel (``barsThrough`` is the last bar then)
        and after it too: its change is against the exchange's previous close, so it stays when the panel gets the day.
        One reader at a time, and once per version of the panel: every view of a stock asks for this."""
        damaged = None
        try:
            history = self.histories.of(symbol) if self.histories else None
        except (OSError, ValueError, KeyError, TypeError) as exc:       # a damaged table is said, not a failed page
            history, damaged = None, f"全市场历史日线读不出来（{type(exc).__name__}），图上没有用它"
        path = self.settings.runtime_root / PANEL
        with self._lock:
            try:
                seen = path.stat()
                version = (seen.st_mtime_ns, seen.st_size)
                if version != self._charts_of or len(self._charts) >= CHARTS:
                    self._charts, self._charts_of = {}, version
                if symbol not in self._charts:
                    self._charts[symbol] = self._chart(symbol, _last_bars(path, symbol))
                chart = self._charts[symbol]
            except OSError:
                chart = None
        if history is not None:
            chart = self._adjusted(chart, symbol, history)
        elif chart and chart["bars"] and chart["bars"][0]["datetime"] < _PANEL_RAW_SINCE:
            chart = {**chart, "priceNotes": ["本机没有这只股票的全市场历史日线，下面是日线面板：2026-05-19 之前是供应商的前复权价，不是当时的成交价"]}
        if damaged and chart:
            chart = {**chart, "priceNotes": [damaged, *chart.get("priceNotes", [])]}
        newest = self._newest()
        if newest and newest.snapshot and symbol in newest.rows.index and (chart is None or newest.figures["date"] >= chart["asOf"]):
            chart = self._after(chart, symbol, newest)
        if not chart:
            return chart
        trading = self._not_trading(symbol, chart["asOf"], newest and newest.figures["date"])
        return {**chart, "name": self.securities.name(symbol) or tidy(chart.get("name")), "trading": trading,
                # the industry's day is not this stock's where it did not trade
                "industry": None if trading else self._industry_of(symbol, newest),
                "industryAsOf": (newest and newest.industries or {}).get("asOf")}

    def _not_trading(self, symbol: str, last: str, market: str | None) -> dict[str, str | None] | None:
        """Null for a stock with a bar on the market's last day; else whether it is delisted, or since which session
        there is none."""
        if market is None:
            return None
        gone = self.securities.delisted_since(symbol)
        if gone and gone <= market:
            return {"state": "delisted", "lastDay": last, "since": gone, "marketDay": market}
        if last >= market:
            return None
        since = next((day.isoformat() for day in read_sessions(self.settings.runtime_root)[0] if day.isoformat() > last), None)
        return {"state": "halted", "lastDay": last, "since": since, "marketDay": market}

    def not_found(self, symbol: str) -> str | None:
        """Where a code was looked for in vain; None when the security list or the newest closing snapshot has it, or without a list."""
        listed, newest = self.securities.listings(), self._newest()
        if not listed or symbol in listed or (newest and symbol in newest.codes):
            return None
        return (f"证券主表和 {newest.figures['date']} 的收盘快照里都没有 {symbol}。请核对代码，或者用名称查找。" if newest and newest.snapshot
                else f"证券主表里没有 {symbol}。请核对代码，或者用名称查找。")

    def _industry_of(self, symbol: str, newest: _Day | None) -> dict[str, Any] | None:
        """What the industry of a stock did on the newest session, whether the stock traded that day or not."""
        known = self._classes()
        name = None if known is None else known.get(symbol)
        row = next((row for row in (newest and newest.industries or {}).get("rows", []) if row["name"] == name), None)
        return row and {**row, "date": newest.figures["date"]}

    @staticmethod
    def _adjusted(chart: dict[str, Any] | None, symbol: str, history: Any) -> dict[str, Any]:
        """The whole history as the bars. The newest prices are those traded, against the previous close as the exchange
        counts it; flags are kept only of the day they describe."""
        bars = [{"datetime": row.trade_date.date().isoformat(), "symbol": symbol,
                 **{name: _number(getattr(row, name)) for name in _PRICES}, "scale": round(float(row.adjust_factor), 8)}
                for row in history.bars.itertuples()]
        day, last, previous = bars[-1]["datetime"], history.raw.iloc[-1], history.previous
        newest: dict[str, Any] = {}
        if chart is None or chart["asOf"] <= day:  # else the panel has a later day than the history
            newest = {"asOf": day, "flags": chart["flags"] if chart and chart["asOf"] == day else {"st": None, "limit": None},
                      "snapshot": {"lastPrice": _number(last["close"]), "prevClose": None if previous is None else _number(previous),
                                   "changePercent": None if previous is None else (float(last["close"]) / previous - 1) * 100,
                                   **{name: _number(last[name]) for name in _PRICES if name != "close"}}}
        return {**(chart or {"symbol": symbol, "valuation": {}}), **newest, "bars": bars, "barsThrough": day,
                "adjustment": history.adjustment, "factorsThrough": history.factors_through,
                "priceNotes": list(history.notes), "exDates": list(history.ex_dates), "doubtfulDays": list(history.doubtful), "sourcePath": history.source}

    @staticmethod
    def _after(chart: dict[str, Any] | None, symbol: str, closing: _Day) -> dict[str, Any]:
        """A stock's newest session from the closing snapshot. Its bars stay those of the panel: the two sources are not mixed."""
        row = closing.rows.loc[symbol]
        up, down = row["is_limit_up"], row["is_limit_down"]
        return {
            **(chart or {"symbol": symbol, "adjustment": "none", "valuation": {}, "bars": [], "barsThrough": None, "sourcePath": closing.source}),
            "name": _plain(row["security_name"]), "asOf": closing.figures["date"],
            "flags": {"st": None if pd.isna(row["risk_warning"]) else bool(row["risk_warning"]),
                      "limit": None if pd.isna(up) or pd.isna(down) else "up" if up else "down" if down else "none"},
            "snapshot": {"lastPrice": _number(row["close"]), "prevClose": _number(row["prev_close"]),
                         "changePercent": None if pd.isna(row["change"]) else float(row["change"]) * 100,
                         **{name: _number(row[name]) for name in _PRICES if name != "close"}},
        }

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
            "symbol": symbol, "asOf": last["datetime"], "barsThrough": last["datetime"], "adjustment": "none",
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

    def _compute(self, path: Path) -> tuple[_Day, list[dict[str, Any]]] | None:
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
        return (self._day(dates[-1], rows[rows["trade_date"] == dates[-1]], PANEL, frozenset(rows["symbol"]), snapshot=False),
                [self._session(date, day) for date, day in rows.groupby("trade_date", sort=True)])

    def _day(self, day: Any, rows: pd.DataFrame, source: Path, codes: frozenset[str], *, snapshot: bool) -> _Day:
        industries, stocks = self._industries(rows)
        most = rows.dropna(subset=["amount"]).nlargest(MOST_TRADED, "amount")
        return _Day(self._session(day, rows), rows.set_index("symbol"), industries, stocks, [self._listed(row) for row in most.itertuples()],
                    codes, f"runtime/{source.as_posix()}", snapshot)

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

    def _closing_since(self, day: str) -> _Day | None:
        """The newest session with a closing snapshot, from that day on."""
        found = (each for each in published_days(self.settings.runtime_root) if each >= day)
        return next((closing for each in found if (closing := self._closing(each))), None)

    def _value_before(self, day: str) -> float | None:
        """The whole market's turnover of the session before; null without a snapshot of it: nothing else is compared with it."""
        before = [each for each in read_sessions(self.settings.runtime_root)[0] if each < date.fromisoformat(day)]
        closing = self._closing(before[-1].isoformat()) if before else None
        return closing and closing.figures["valueTraded"]

    def _closing(self, day: str) -> _Day | None:
        """One session of the closing snapshots, read once per version of its files."""
        folder = self.settings.runtime_root / SNAPSHOTS / day
        files = [folder / name for name in ("manifest.json", "daily_bars.parquet", "security_evidence.parquet")]
        try:
            version = tuple((seen.st_mtime_ns, seen.st_size) for seen in map(Path.stat, files))
        except OSError:
            return None
        known = self._closings.get(day)
        if known is None or known[0] != version:
            known = self._closings[day] = (version, self._count(day, *files))
        return known[1]

    def _count(self, day: str, manifest: Path, bars: Path, evidence: Path) -> _Day | None:
        """None when a table is not the one its manifest recorded. The changes are against the previous close of the
        exchange, which already allows for dividends, and the limits are the prices the exchange set for that day."""
        priced = read_published(manifest, bars, ["symbol", "prev_close", *_PRICES])
        limits = read_published(manifest, evidence, ["symbol", "limit_up", "limit_down", "risk_warning", "security_name"])
        if priced is None or limits is None:
            return None
        codes = frozenset(limits["symbol"]) | frozenset(priced["symbol"])
        rows = priced.merge(limits, on="symbol", how="left")
        rows = rows[rows["close"] > 0].copy()
        rows["change"] = rows["close"] / rows["prev_close"].where(rows["prev_close"] > 0) - 1
        rows["is_limit_up"] = (rows["close"] > rows["limit_up"] - _HALF_TICK).where(rows["limit_up"].notna())
        rows["is_limit_down"] = (rows["close"] < rows["limit_down"] + _HALF_TICK).where(rows["limit_down"].notna())
        return self._day(day, rows, SNAPSHOTS / day / bars.name, codes, snapshot=True)

    def _listed(self, row: Any) -> dict[str, Any]:
        return {"symbol": row.symbol, "name": self.securities.name(row.symbol) or _plain(getattr(row, "security_name", None)), "close": float(row.close),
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

    def _classes(self) -> pd.Series | None:
        """Shenwan level-one industry of each stock as last classified; None where nobody can say. Read once per version."""
        path = self.settings.runtime_root / INDUSTRY
        try:
            if (version := path.stat().st_mtime_ns) != self._classes_of:
                known = pd.read_parquet(path, columns=["symbol", "industry", "system", "end_date"])
                known = known[(known["system"] == "SW2021") & known["end_date"].isna()].drop_duplicates("symbol", keep="last")
                self._known, self._classes_of = known.set_index("symbol")["industry"].str.split(":").str[-1], version
            return self._known
        except (OSError, ValueError, KeyError):
            return None

    def _industries(self, latest: pd.DataFrame) -> tuple[dict[str, Any] | None, dict[str, list[dict[str, Any]]]]:
        """What each industry did, and its stocks; ``asOf`` is the day the classification ends."""
        known = self._classes()
        if known is None:
            return None, {}
        classed = latest["symbol"].map(known)
        groups = dict(iter(latest.groupby(classed)))
        rows = [  # a page asks for an industry by its name and shows the label, which is translated
            {"name": name, "label": name, "stocks": len(group),
             "up": int((group["change"] > 0).sum()), "median": _number(group["change"].median()),
             "valueTraded": _number(group["amount"].sum(min_count=1))}
            for name, group in groups.items()]
        return ({"rows": sorted(rows, key=lambda row: -(row["median"] if row["median"] is not None else float("-inf"))),
                 "unclassified": int(classed.isna().sum()),
                 "asOf": (read_json((self.settings.runtime_root / INDUSTRY).with_name("manifest.json")) or {}).get("end_date")},
                {name: [self._listed(row) for row in group.sort_values("change", ascending=False).itertuples()] for name, group in groups.items()})


def published_days(runtime_root: Path) -> list[str]:
    """The sessions with a folder of closing snapshots, the newest first. A copy put beside them ("2026-12-21.bak") is no session."""
    def is_day(name: str) -> bool:
        try:
            return date.fromisoformat(name).isoformat() == name
        except ValueError:
            return False

    try:
        return sorted(filter(is_day, (folder.name for folder in (runtime_root / SNAPSHOTS).iterdir())), reverse=True)
    except OSError:
        return []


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


def _plain(name: Any) -> str | None:
    """The exchange pads a short name with spaces and writes its letters full width."""
    return "".join(unicodedata.normalize("NFKC", name).split()) or None if isinstance(name, str) else None


def _number(value: Any) -> float | None:
    return None if pd.isna(value) else round(float(value), 6)
