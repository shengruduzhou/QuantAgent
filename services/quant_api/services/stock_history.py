"""One stock's daily prices for its page and for the owner's formulas: raw bars since listing, adjusted forward to the
last of them. Nothing is made up and nothing is computed about any strategy.

Bars: the newest assembled panel of `scripts/u0_extend_panel.py` (the certified panel to 2026-07-24, then the forward
bars, with its continuity proof, corrections and quarantine), then one published closing snapshot a session after it.
Adjustment: the newest complete factor table of `u0/pit*`, as the paper account takes it. A session the table was read
too early to know of is adjusted by the previous close the exchange published for it. Volume is counted in the shares of
the last bar, so that amount over volume is the adjusted average price; amount stays in yuan."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quantagent.data.ashare import notice_distributions
from quantagent.factors.chart_formula import one_scale

from services.quant_api.adapters.closing_snapshots import SNAPSHOTS, published_days, read_published
from services.quant_api.adapters.trading_calendar import read_sessions
from services.quant_api.services.paper_market import BEIJING, HALF_TICK, complete_tables

PANELS = Path("data/u0/panel/extended")
#: Its last sessions lie in the frozen FRESH window: a page shows its prices, and nothing here selects or scores anything.
PANEL_FILE = "forward_holdout_bars_raw.parquet"
ERRATA = Path("data/u0/second_source/factor_errata.csv")
PRICES = ["open", "high", "low", "close"]
COLUMNS = ["trade_date", *PRICES, "volume", "amount"]
#: A day whose amount over volume lies this far outside the day's prices has a wrong volume.
VWAP_ROOM = 0.1
#: Days set aside that a note names; the newest ones when there are more.
NAMED_DAYS = 3
KEPT = 64


@dataclass(frozen=True)
class History:
    """``raw`` as traded and ``bars`` adjusted, row for row; ``factors`` is what made the one from the other."""

    symbol: str
    raw: pd.DataFrame
    bars: pd.DataFrame
    factors: pd.DataFrame | None
    #: "forward", or "none" without any factor.
    adjustment: str
    factors_through: str | None
    notes: tuple[str, ...]
    #: The previous close of the last bar as the exchange counts it, after an ex-date too.
    previous: float | None
    source: str
    #: Days on which the price was restated or a distribution was announced, with the announced amounts where known.
    ex_dates: tuple[dict, ...] = ()
    #: Days drawn from a snapshot record that the capture itself marked as doubtful.
    doubtful: tuple[str, ...] = ()


class StockHistories:
    def __init__(self, runtime_root: Path) -> None:
        self.root = runtime_root
        self._lock = threading.Lock()
        self._known: OrderedDict[str, tuple[Any, History | None]] = OrderedDict()
        self._files: dict[Path, tuple[tuple[int, int], Any]] = {}

    def of(self, symbol: str) -> History | None:
        """None when this machine holds no panel that is the one its manifest describes, or no bar of this stock."""
        with self._lock:
            panel = self._panel()
            if panel is None:
                return None
            days = published_days(self.root)
            version = (panel[2], tuple((day, _seen(self.root / SNAPSHOTS / day / "manifest.json")) for day in days),
                       tuple((path, _seen(path)) for name in ("adjust_factors", "corporate_actions") for path, _ in complete_tables(self.root, name)))
            if symbol not in self._known or self._known[symbol][0] != version:
                self._known[symbol] = version, self._read(symbol, panel[0], panel[1], days)
            self._known.move_to_end(symbol)
            while len(self._known) > KEPT:
                self._known.popitem(last=False)
            return self._known[symbol][1]

    # -- the files ------------------------------------------------------------
    def _once(self, path: Path, read) -> Any:
        """What ``read`` makes of a file, once per version of it; None without the file."""
        if (seen := _seen(path)) is None:
            return None
        if path not in self._files or self._files[path][0] != seen:
            self._files[path] = seen, read(path)
        return self._files[path][1]

    def _panel(self) -> tuple[Path, dict, tuple] | None:
        """The newest assembled panel with its manifest, its file checked against it once."""
        for manifest in sorted((self.root / PANELS).glob("????-??-??/manifest.json"), reverse=True):
            path = manifest.with_name(PANEL_FILE)
            said = self._once(manifest, lambda p: json.loads(p.read_text(encoding="utf-8")))
            if said and self._once(path, _sha256) == said.get("files", {}).get(PANEL_FILE):
                return path, said, (path, _seen(path))
        return None

    def _closing(self, day: str) -> tuple[pd.DataFrame, pd.Series, frozenset[str], frozenset[str], frozenset[str]] | None:
        """One session's snapshot: the stocks that traded with prices that hold together, the exchange's previous close
        of every stock, the stocks its evidence marks as halted, those whose traded record contradicts itself, and those
        marked as doubtful."""
        folder = self.root / SNAPSHOTS / day

        def read(manifest: Path):
            bars = read_published(manifest, folder / "daily_bars.parquet", ["symbol", *COLUMNS[1:], "quality_status"])
            said = read_published(manifest, folder / "security_evidence.parquet", ["symbol", "prev_close", "trading_status"])
            if bars is None or said is None:
                return None
            traded = bars[(bars["close"] > 0) & (bars["volume"] > 0)].set_index("symbol")
            low, high = traded["low"] - HALF_TICK, traded["high"] + HALF_TICK
            holds = (traded["low"] > 0) & traded["open"].between(low, high) & traded["close"].between(low, high)
            return (traded[holds], said.set_index("symbol")["prev_close"].dropna(), frozenset(said.loc[said["trading_status"] == "HALTED", "symbol"]),
                    frozenset(traded.index[~holds]), frozenset(traded.index[holds & (traded["quality_status"] != "OK")]))

        return self._once(folder / "manifest.json", read)

    # -- one stock ------------------------------------------------------------
    def _read(self, symbol: str, path: Path, manifest: dict, days: list[str]) -> History | None:
        rows = pq.read_table(path, columns=COLUMNS, filters=[("symbol", "==", symbol)], use_threads=False).to_pandas()
        rows = rows[(rows["close"] > 0) & (rows["volume"] > 0)].sort_values("trade_date").reset_index(drop=True)
        rows, said, covered, doubtful, notes = self._extended(symbol, rows, manifest["extension_window"][1], days)
        if rows.empty:
            return None
        rows, corrected = _volume_by_value(rows)
        if corrected:
            notes.append(f"在 {corrected} 天里，发布的成交量大了 100 倍，已按成交额更正")
        notes += self._panel_notes(symbol, path.parent, manifest) + _volume_notes(rows)
        factors, read = self._factors(symbol, rows)
        raw = rows.assign(symbol=symbol)
        if factors is None:
            notes.append("没有这只股票的复权因子：价格不复权，除权日会出现缺口")
            bars = raw.assign(adjust_factor=1.0)
            through = None
        else:
            factors, more = self._since(symbol, rows, factors, read, said, covered)
            notes += more + self._doubts(symbol, rows, factors)
            bars = one_scale(raw, factors)
            through = (date.fromisoformat(read) - timedelta(days=1)).isoformat()
        last = bars["trade_date"].iloc[-1].date().isoformat()
        previous = said.get(last)
        if previous is None and len(bars) > 1:
            previous = float(bars["close"].iloc[-2])  # on the scale of the last bar: what an ex-date left of the close before
        return History(symbol, raw, bars.reset_index(drop=True), factors, "none" if factors is None else "forward", through,
                       tuple(notes), previous, f"runtime/{path.relative_to(self.root).as_posix()}", self._ex_dates(symbol, bars), doubtful)

    def _extended(self, symbol: str, rows: pd.DataFrame, end: str, days: list[str]) -> tuple[pd.DataFrame, dict[str, float], set[str], tuple[str, ...], list[str]]:
        """The panel's rows and after them a snapshot a session; where both have a day, they must agree to the cent.
        Also the exchange's previous close of every captured session, the sessions that are accounted for (its bar is
        here, or without one the evidence says it was halted), the days drawn from a doubtful record, and what is to be
        said."""
        added, said, differ, one_sided, unreadable, broken, doubtful, covered = [], {}, [], [], [], [], [], set()
        held = rows.set_index(rows["trade_date"].dt.strftime("%Y-%m-%d"))
        for day in reversed(days):  # the oldest first
            if (closing := self._closing(day)) is None:
                unreadable.append(day)
                continue
            bars, previous, halted, contradicts, marked = closing
            if symbol in previous.index:
                said[day] = float(previous[symbol])
            here = bars.loc[symbol] if symbol in bars.index else None
            if symbol in contradicts:
                broken.append(day)
            if day > end:
                if here is not None:
                    added.append({"trade_date": pd.Timestamp(day), **{name: float(here[name]) for name in COLUMNS[1:]}})
                    doubtful += [day] if symbol in marked else []
            elif symbol not in contradicts and (here is None) != (day not in held.index):
                one_sided.append(day)
            elif here is not None and any(abs(float(here[name]) - float(held.loc[day, name])) >= 0.005 for name in PRICES):
                differ.append(day)
            drawn = day in held.index or (day > end and here is not None)
            # a bar the capture refused is no halt: that day's own change would be taken for an ex-date
            if drawn or (symbol in halted and here is None and symbol not in contradicts):
                covered.add(day)
        notes = [f"{day} 的收盘快照与清单不符，没有用它" for day in unreadable]
        notes += [f"{day} 的收盘快照里这只股票的价格自相矛盾，没有用它" for day in broken]
        notes += [f"{day} 的收盘快照把这只股票的记录标为存疑，图上仍用了它" for day in doubtful]
        if differ:
            notes.append(f"日线面板与收盘快照在 {'、'.join(differ)} 的价格不一致，图上用的是面板")
        if one_sided:
            notes.append(f"{'、'.join(one_sided)} 只有日线面板或收盘快照中的一个有这只股票的成交")
        if missing := [d.isoformat() for d in read_sessions(self.root)[0] if end < d.isoformat() <= max(days, default=end) and d.isoformat() not in days]:
            notes.append(f"{'、'.join(missing)} 没有收盘快照，图里缺这些天")
        if added:
            rows = pd.concat([rows, pd.DataFrame(added)], ignore_index=True)
        return rows, said, covered, tuple(doubtful), notes

    def _panel_notes(self, symbol: str, folder: Path, manifest: dict) -> list[str]:
        notes = []
        if symbol in manifest.get("continuity", {}).get("withheld", []):
            notes.append("续接日线与认证面板对不上，认证面板之后的部分没有接上")
        if count := manifest.get("unexplained_sessions_by_name", {}).get(symbol):
            notes.append(f"有 {count} 个交易日缺记录，原因不明")
        quarantined = self._once(folder / "quarantine.parquet", _quarantined)
        if quarantined is not None and (days := quarantined.get(symbol)):
            named = "、".join(days[-NAMED_DAYS:])
            notes.append(f"有 {len(days)} 天的记录自相矛盾，没有采用（{named}）" if len(days) <= NAMED_DAYS else
                         f"有 {len(days)} 天的记录自相矛盾，没有采用（最近的是 {named}）")
        return notes

    def _factors(self, symbol: str, rows: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
        """The stock's factor steps and the day (Beijing) they were read; the newest table that has the stock."""
        for path, _ in reversed(complete_tables(self.root, "adjust_factors")):
            table = self._once(path, lambda p: pd.read_parquet(p, columns=["symbol", "effective_date", "hfq_factor", "retrieved_at"]))
            mine = table[table["symbol"] == symbol]
            if len(mine):
                read = pd.Timestamp(mine["retrieved_at"].max()).tz_convert(BEIJING).date().isoformat()
                return mine[["symbol", "effective_date", "hfq_factor"]].dropna().sort_values("effective_date"), read
        # A stock whose factor page is empty at the vendor: its dividends as read from its own notices, as the panels take them.
        records, searched = notice_distributions.load_notice_distributions()
        if symbol not in searched.index:
            return None, None
        pages = notice_distributions.factor_pages(records, searched[[symbol]], rows.assign(symbol=symbol)[["symbol", "trade_date", "close"]])
        read = notice_distributions.searched_until(searched[[symbol]]).iloc[0] + timedelta(days=1)
        return pages[["symbol", "effective_date", "hfq_factor"]], read.date().isoformat()

    def _since(self, symbol: str, rows: pd.DataFrame, factors: pd.DataFrame, read: str, said: dict[str, float],
               covered: set[str]) -> tuple[pd.DataFrame, list[str]]:
        """Steps of the sessions the table cannot know of, from the previous close the exchange published for them.
        Only where every session since the bar before is accounted for (a halt is): across one that is not (not captured,
        or a traded record set aside) the difference can be that day's own change, so no step is made and the days are
        named."""
        notes, unknown, apart, added = [], [], [], []
        sessions = read_sessions(self.root)[0]
        known = set(sessions)
        table = factors.sort_values("effective_date")

        def level(day: pd.Timestamp) -> float:
            found = table.loc[table["effective_date"] <= day, "hfq_factor"]
            return float(found.iloc[-1]) if len(found) else 1.0

        for at in rows.index[rows["trade_date"] >= pd.Timestamp(read)]:
            day = rows.at[at, "trade_date"]
            if (name := day.date().isoformat()) not in said or at == 0:
                unknown.append(name)
                continue
            previous, before = rows.at[at - 1, "trade_date"], float(rows.at[at - 1, "close"])
            if abs(said[name] - before) <= HALF_TICK:
                continue
            if table["effective_date"].between(previous, day, inclusive="right").any():
                continue                              # a table read on the ex-date holds this step already
            gone = [d.isoformat() for d in sessions if previous.date() < d < day.date() and d.isoformat() not in covered]
            if gone or day.date() not in known or previous.date() not in known:
                apart.append((previous.date().isoformat(), name, gone))
                continue
            added.append((day, before / said[name]))
            notes.append(f"{name} 除权：按交易所公布的昨收调整（复权因子读到这一天之前）")
        for first, then, gone in apart:
            notes.append(f"{first} 与 {then} 之间缺 {'、'.join(gone)}，不知道其间有没有除权，价格没有调整" if gone else
                         f"{first} 与 {then} 之间是否有除权，日历够不到，价格没有调整")
        if unknown:
            notes.append(f"复权因子读到 {read} 之前，之后的 {len(unknown)} 天没有交易所昨收可核对，不知道有没有除权")
        if added:
            days = sorted({*table["effective_date"], *(day for day, _ in added)})
            factors = pd.DataFrame({"symbol": symbol, "effective_date": days,
                                    "hfq_factor": [level(day) * math.prod(step for since, step in added if since <= day) for day in days]})
        return factors, notes

    def _ex_dates(self, symbol: str, bars: pd.DataFrame) -> tuple[dict, ...]:
        """The first bar on or after each announced distribution, with its amounts per share, and every other bar at
        which the adjustment factor steps (amounts unknown)."""
        days = bars["trade_date"].reset_index(drop=True)
        factor = bars["adjust_factor"].reset_index(drop=True)
        found = {int(at): None for at in np.flatnonzero((factor / factor.shift() - 1).abs().gt(1e-9))}
        for path, _ in complete_tables(self.root, "corporate_actions")[-1:]:  # the newest
            table = self._once(path, pd.read_parquet)
            mine = table[(table["symbol"] == symbol) & table["ex_date"].gt(days.iloc[0]) & table["ex_date"].le(days.iloc[-1])]
            amounts = mine[["cash_dividend_per_share", "stock_dividend_ratio", "rights_ratio"]].fillna(0.0)
            for ex, (cash, bonus, transfer) in zip(mine["ex_date"], amounts.itertuples(index=False)):
                if cash > 0 or bonus > 0 or transfer > 0:
                    at = int(days.searchsorted(ex))
                    before = found.get(at) or (0.0, 0.0, 0.0)
                    found[at] = (before[0] + float(cash), before[1] + float(bonus), before[2] + float(transfer))
        return tuple({"date": days.iloc[at].date().isoformat(), **dict(zip(("cash", "bonus", "transfer"), amount or (None, None, None)))}
                     for at, amount in sorted(found.items()))

    def _doubts(self, symbol: str, rows: pd.DataFrame, factors: pd.DataFrame) -> list[str]:
        """Announced distributions the factors have no step for, and ex-days whose step is known to be off."""
        first, last = rows["trade_date"].iloc[0], rows["trade_date"].iloc[-1]
        steps = factors.sort_values("effective_date")

        def level(day: pd.Timestamp) -> float:
            found = steps.loc[steps["effective_date"] <= day, "hfq_factor"]
            return float(found.iloc[-1]) if len(found) else 1.0

        def step_on(ex: pd.Timestamp) -> float:
            """The factor step between the last bar before an ex-date and the first bar on or after it."""
            return level(rows.loc[rows["trade_date"] >= ex, "trade_date"].iloc[0]) / level(rows.loc[rows["trade_date"] < ex, "trade_date"].iloc[-1])

        notes = []
        for path, _ in complete_tables(self.root, "corporate_actions")[-1:]:  # the newest
            table = self._once(path, pd.read_parquet)
            mine = table[(table["symbol"] == symbol) & table["ex_date"].gt(first) & table["ex_date"].le(last)]
            paid = mine[["cash_dividend_per_share", "stock_dividend_ratio", "rights_ratio"]].fillna(0.0).sum(axis=1) > 0
            if missing := [f"{ex:%Y-%m-%d}" for ex in sorted(mine.loc[paid, "ex_date"].unique()) if abs(step_on(pd.Timestamp(ex)) - 1.0) < 1e-9]:
                notes.append(f"{'、'.join(missing)} 公告过分红送转，复权因子里没有这一步：这些天的价格没有调整")
        errata = self._once(self.root / ERRATA, lambda p: pd.read_csv(p, parse_dates=["ex_date"]))
        if errata is not None:
            for row in errata[(errata["symbol"] == symbol) & errata["ex_date"].gt(first) & errata["ex_date"].le(last)].itertuples():
                if abs(step_on(row.ex_date) - row.step_ours) < 1e-6:  # a later table may have put it right
                    notes.append(f"{row.ex_date:%Y-%m-%d} 除权：复权因子与交易所的除权参考价相差 {row.step_ours / row.step_notice - 1:.2%}")
        return notes


def _quarantined(path: Path) -> dict[str, list[str]]:
    """The days of each stock that the panel set aside."""
    table = pd.read_parquet(path, columns=["symbol", "trade_date"]).sort_values("trade_date")
    return table.assign(day=pd.to_datetime(table["trade_date"]).dt.strftime("%Y-%m-%d")).groupby("symbol")["day"].agg(list).to_dict()


def _volume_by_value(rows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Volume published 100 times too large, put right for the page. The two explanations of a row are a hundred times
    apart, so the room is wide: value over volume / 100 is near the day's prices and value over volume is far under them.
    The stored tables stay as they are."""
    average = rows["amount"] / rows["volume"]
    wrong = (rows["amount"] > 0) & (average < 0.05 * rows["low"]) & (average * 100).between(0.8 * rows["low"], 1.25 * rows["high"])
    return (rows.assign(volume=rows["volume"].where(~wrong, rows["volume"] / 100)) if wrong.any() else rows), int(wrong.sum())


def _volume_notes(rows: pd.DataFrame) -> list[str]:
    """What the vendors have wrong or lack of the stock's turnover; kept as published, and said."""
    notes = []
    priced = rows["amount"] > 0
    average = rows["amount"] / rows["volume"]
    wrong = priced & ((average < rows["low"] * (1 - VWAP_ROOM)) | (average > rows["high"] * (1 + VWAP_ROOM)))
    if wrong.any():
        notes.append(f"有 {int(wrong.sum())} 天的成交量与成交额对不上（最近一天 {rows.loc[wrong, 'trade_date'].max():%Y-%m-%d}），用到成交量的数值在这些天前后不可靠")
    if (~priced).any():
        notes.append(f"有 {int((~priced).sum())} 天没有成交额（最近一天 {rows.loc[~priced, 'trade_date'].max():%Y-%m-%d}）")
    return notes


def _seen(path: Path) -> tuple[int, int] | None:
    try:
        seen = path.stat()
    except OSError:
        return None
    return seen.st_mtime_ns, seen.st_size


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()
