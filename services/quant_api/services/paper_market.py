"""What the paper account may know of the market, all of it read and nothing invented.

An order fills, a holding is valued and a session refuses by the raw bars of the local daily panel and nothing else.
The closing snapshots are not accepted as prices yet (ENG_EOD5). Here they say whether the exchange moved a stock's
previous close, that is, whether it went ex, and they give the estimate of an order its last close until the panel has it."""

from __future__ import annotations

from bisect import bisect_right
from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
from threading import RLock
from typing import Callable, Iterable, Mapping
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.parquet as pq
from quantagent.data.ashare.execution_panel import CA_BASIS_CORPORATE_ACTION, CA_BASIS_FACTOR_VALUE, CA_BASIS_NONE, credit_of_step
from quantagent.data.ashare.industry_sw import industry_codes
from quantagent.data.ashare.session_gaps import (
    DATED_ST_PROVENANCE,
    SessionGapError,
    load_delisting_evidence,
    load_delisting_periods,
)
from quantagent.market_rules.ashare import exchange_board_for_symbol
from quantagent.paper.broker import InvalidMarketSnapshot, MarketSnapshot

from services.quant_api.adapters.closing_snapshots import SNAPSHOTS, published_days, read_published
from services.quant_api.adapters.trading_calendar import read_sessions
from services.quant_api.services.market_day import INDUSTRY, PANEL, _last_bars
from services.quant_api.services.schedule import snapshot_due

BEIJING = ZoneInfo("Asia/Shanghai")
#: The opening call auction: from here on, the prices of a session begin to be known.
OPENS = time(9, 15)
#: The closing call auction sets the close at which an order fills.
CLOSING_AUCTION = time(14, 57)
CLOSE = "15:00:00"
#: Where the dividend pages of single stocks go (`scripts/u0_pit_intervals.py dividends --held`): not under a name
#: that a refresh of the whole market has.
HELD_DIVIDENDS = Path("data/u0/dividends_held")
#: A stock without a bar for this long is not offered for an order.
LISTED_DAYS = 60
#: Prices are whole cents, and a price an ex-date leaves can end in half a cent.
HALF_TICK = 0.005 + 1e-6
#: The exchanges' dated lists of delistings and the companies' notices of a delisting period: what the forward evaluation reads.
DELISTINGS = (Path("data/u0/pit/delisting_intervals.parquet"), Path("data/u0/pit/delisting_fresh/delisting_intervals.parquet"))
DELISTING_NOTICES = Path("data/u0/pit/_st_announcements/events.parquet")


class CalendarUnreadable(RuntimeError):
    """No calendar, or none that reaches the next session."""


def complete_tables(runtime_root: Path, name: str) -> list[tuple[Path, str]]:
    """The complete versions of one table of ``u0/pit*`` with the day they were made; ``pit`` first, for what it covers."""
    found = []
    for manifest in (runtime_root / "data/u0").glob(f"pit*/{name}_manifest.json"):
        try:
            said = json.loads(manifest.read_text(encoding="utf-8"))
            if said["failed"] == 0 and said["rows"] > 0:
                made = datetime.fromisoformat(said["generated"]).astimezone(BEIJING)
                found.append((manifest.parent.name != "pit", made, manifest.with_name(f"{name}.parquet")))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return [(path, made.date().isoformat()) for _, made, path in sorted(found)]


class PaperMarket:
    def __init__(self, runtime_root: Path, *, names: Callable[[str], str | None] = lambda symbol: None,
                 listings: Callable[[], Mapping[str, Mapping[str, str | None]]] = dict,
                 now: Callable[[], datetime] | None = None) -> None:
        self.root, self.name, self._listings = runtime_root, names, listings
        self._now = now or (lambda: datetime.now(BEIJING))
        self._lock = RLock()
        self._version: tuple[int, int] | None = None
        self._last: str | None = None
        self._stocks: frozenset[str] | None = None
        self._traded: frozenset[str] = frozenset()
        self._bars: dict[str, pd.DataFrame] = {}
        self._frames: dict[Path, tuple[int, pd.DataFrame]] = {}
        self._closings: dict[str, tuple[tuple[int, ...], pd.DataFrame | None]] = {}
        self._left: tuple[tuple[int, ...], dict[str, str], pd.DataFrame, str | None] | None = None

    # -- time ---------------------------------------------------------------
    def now(self) -> datetime:
        return self._now().astimezone(BEIJING)

    def sessions(self) -> list[str]:
        days, error = read_sessions(self.root)
        if error:
            raise CalendarUnreadable(error)
        return [day.isoformat() for day in days]

    def next_session(self) -> str:
        """The first session none of whose prices can be known yet."""
        now, sessions = self.now(), self.sessions()
        first = now.date() + timedelta(days=now.time() >= OPENS)
        at = bisect_right(sessions, (first - timedelta(days=1)).isoformat())
        if at == len(sessions):
            raise CalendarUnreadable("交易日历里没有下一个交易日")
        return sessions[at]

    def closing_auction_begun(self, session: str) -> bool:
        return self.now() >= datetime.combine(date.fromisoformat(session), CLOSING_AUCTION, BEIJING)

    def over(self, session: str) -> bool:
        return self.now() >= datetime.combine(date.fromisoformat(session), time.fromisoformat(CLOSE), BEIJING)

    # -- bars ---------------------------------------------------------------
    def _refresh(self) -> Path | None:
        """The panel, with everything read from an older version of it forgotten; None without one."""
        path = self.root / PANEL
        try:
            seen = path.stat()
        except OSError:
            return None
        if (version := (seen.st_mtime_ns, seen.st_size)) != self._version:
            with pq.ParquetFile(path) as panel:
                column = panel.schema_arrow.get_field_index("trade_date")
                said = [panel.metadata.row_group(group).column(column).statistics for group in range(panel.num_row_groups)]
            self._last = pd.Timestamp(max(part.max for part in said)).date().isoformat()
            self._version, self._bars, self._stocks = version, {}, None
        return path

    def last_session(self) -> str | None:
        """The last session the panel holds prices of."""
        with self._lock:
            return self._last if self._refresh() else None

    def stocks(self) -> frozenset[str]:
        """What an order can be entered for: the stocks the panel follows."""
        with self._lock:
            path = self._refresh()
            if path and self._stocks is None:
                since = pd.Timestamp(self._last) - pd.Timedelta(days=LISTED_DAYS)
                rows = pq.read_table(path, columns=["symbol", "trade_date", "close"], filters=[("trade_date", ">=", since)]).to_pandas()
                self._stocks = frozenset(rows["symbol"])
                self._traded = frozenset(rows.loc[(rows["trade_date"] == pd.Timestamp(self._last)) & (rows["close"] > 0), "symbol"])
            return self._stocks or frozenset()

    def on_offer(self, session: str) -> tuple[int, int]:
        """How many stocks an order can be entered for, and how many of them did not trade on the panel's last session."""
        gone = {symbol for symbol in self.stocks() & self._leavers()[0].keys() if self.delisted(symbol, session)}
        return len(self.stocks() - gone), len(self.stocks() - gone - self._traded)

    def why_not_followed(self, symbol: str) -> str | None:
        """The board, or the day of listing, that keeps a stock out of the panel; None where neither does."""
        if board := {"STAR": "科创板（688…）的股票", "BSE": "北交所（920…）的股票"}.get(exchange_board_for_symbol(symbol)):
            return board
        known = self._listings()
        newest = max((known[each]["listed"] or "" for each in self.stocks() & known.keys()), default="")
        return f"{newest} 以后上市的股票" if newest and (known.get(symbol, {}).get("listed") or "") > newest else None

    def bars(self, symbol: str) -> pd.DataFrame:
        with self._lock:
            path = self._refresh()
            if path is None:
                return pd.DataFrame(columns=["trade_date", "close"])
            if symbol not in self._bars:
                self._bars[symbol] = _last_bars(path, symbol)
            return self._bars[symbol]

    def close_before(self, symbol: str, session: str) -> tuple[float, str] | None:
        """The last close before a session and its day."""
        rows = self.bars(symbol)
        rows = rows[rows["trade_date"] < pd.Timestamp(session)]
        return None if rows.empty else (float(rows["close"].iloc[-1]), rows["trade_date"].iloc[-1].date().isoformat())

    def close_on(self, symbol: str, session: str) -> float | None:
        rows = self.bars(symbol)
        found = rows.loc[rows["trade_date"] == pd.Timestamp(session), "close"]
        return None if found.empty else float(found.iloc[0])

    def __call__(self, symbol: str, session: str) -> MarketSnapshot | None:
        """The bar of one session, with the panel's own limit flags as the evaluator reads them; None without a bar."""
        rows = self.bars(symbol)
        found = rows[rows["trade_date"] == pd.Timestamp(session)]
        before = self.close_before(symbol, session)
        if found.empty or before is None:
            return None
        row, (previous, day) = found.iloc[0], before
        if row["is_st_provenance"] != DATED_ST_PROVENANCE:
            raise InvalidMarketSnapshot(f"no dated evidence of the ST state of {symbol} on {session}")
        previous /= self._step(symbol, session, day, previous) or 1.0
        return self.snapshot(symbol, session, row, previous, **{
            flag: None if pd.isna(row[flag]) else bool(row[flag]) for flag in ("is_limit_up", "is_limit_down")})

    @staticmethod
    def snapshot(symbol: str, session: str, row: pd.Series, previous: float, **flags: bool | None) -> MarketSnapshot:
        return MarketSnapshot(
            symbol=symbol, trade_date=session, last_price=float(row["close"]), previous_close=previous,
            session_volume=float(row["volume"]), board=exchange_board_for_symbol(symbol), clock=CLOSE,
            is_st=bool(row["is_st"]), **flags)

    # -- estimates ----------------------------------------------------------
    def last_known(self, symbol: str, session: str) -> tuple[pd.Series, str, bool] | None:
        """What an order for that session is estimated by, and nothing else is: the stock's last bar, or its row in the
        closing snapshot of a later day before that session, which has the day from the same evening and not from the next
        noon on. With its day, and whether it is the snapshot's. Both count shares and yuan and are not adjusted."""
        rows = self.bars(symbol)
        if rows.empty:
            return None
        bar = rows.iloc[-1]
        held = bar["trade_date"].date().isoformat()
        for day in published_days(self.root):  # the newest first
            if day <= held:
                break
            closing = self._closing(day) if day < session else None
            if closing is not None and symbol in closing.index:
                row = closing.loc[symbol]
                return pd.Series({"close": row["close"], "volume": row["volume"],
                                  "is_st": bar["is_st"] if pd.isna(row["risk_warning"]) else row["risk_warning"]}), day, True
        return bar, held, False

    def _closing(self, day: str) -> pd.DataFrame | None:
        """The stocks that traded on a session by its closing snapshot, read once per version of its files; None when a
        table is not the one its manifest recorded."""
        manifest, bars, evidence = files = [self.root / SNAPSHOTS / day / name for name in ("manifest.json", "daily_bars.parquet", "security_evidence.parquet")]
        try:
            version = tuple(path.stat().st_mtime_ns for path in files)
        except OSError:
            return None
        with self._lock:
            if self._closings.get(day, (None,))[0] != version:
                rows, said = read_published(manifest, bars, ["symbol", "close", "volume"]), read_published(manifest, evidence, ["symbol", "risk_warning"])
                if rows is not None and said is not None:
                    rows = rows[(rows["close"] > 0) & (rows["volume"] > 0)].merge(said, on="symbol", how="left").set_index("symbol")
                self._closings[day] = version, None if said is None else rows
            return self._closings[day][1]

    def as_if(self, symbol: str, session: str) -> MarketSnapshot | None:
        """The last close before a session as if it were that session's: nobody knows whether it will be at a limit."""
        if (known := self.last_known(symbol, session)) is None:
            return None
        row = known[0]
        return self.snapshot(symbol, session, row, float(row["close"]), is_limit_up=False, is_limit_down=False)

    # -- ex-dates -----------------------------------------------------------
    def credit(self, symbol: str, session: str, *, before: str, previous_close: float) -> tuple[float, float, str] | None:
        """Cash and new shares one share held at the close of ``before`` gets on this session, and the basis: nothing
        when evidence says the stock did not go ex, None when nothing says anything. The rule is the certified panel's
        (`credit_of_step`). A stock that left the market has no ex-dates any more."""
        step = self._step(symbol, session, before, previous_close)
        if step is None or step < 1 - 1e-9:
            return (0.0, 0.0, CA_BASIS_NONE) if self._gone(symbol, session) else None
        if step <= 1 + 1e-9:
            return 0.0, 0.0, CA_BASIS_NONE
        record, read = self.announced(symbol, session)
        cash, shares, matched = credit_of_step(previous_close, step, *(record or (0.0, 0.0)), recorded=record is not None)
        if not matched and (read is None or read < datetime.fromisoformat(f"{before}T{CLOSE}+08:00")):
            return None  # new shares would be taken for cash: a step says how much it is worth, not what it was
        return float(cash), float(shares), CA_BASIS_CORPORATE_ACTION if matched else CA_BASIS_FACTOR_VALUE

    def unread(self, symbol: str, session: str, *, before: str, previous_close: float) -> bool:
        """Whether the stock went ex and only its dividend page, read too early, keeps `credit` from saying how."""
        return ((self._step(symbol, session, before, previous_close) or 0.0) > 1 + 1e-9
                and self.credit(symbol, session, before=before, previous_close=previous_close) is None)

    def _step(self, symbol: str, session: str, before: str, previous_close: float) -> float | None:
        """The close before over the ex-rights price it makes: 1 on a day without an ex-date; None without evidence."""
        return self._factor_step(symbol, session, before) or self._exchange_step(symbol, session, previous_close)

    def _tables(self, name: str) -> list[tuple[Path, str]]:
        return complete_tables(self.root, name)

    def _table(self, path: Path) -> pd.DataFrame:
        modified = path.stat().st_mtime_ns
        if self._frames.get(path, (None,))[0] != modified:
            self._frames[path] = (modified, pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path))
        return self._frames[path][1]

    def _factor_step(self, symbol: str, session: str, before: str) -> float | None:
        """How far the adjustment factor moved; None where every table was read too early to know of that session."""
        with self._lock:
            for path, made in self._tables("adjust_factors"):
                if made <= session:
                    continue
                rows = self._table(path)
                rows = rows[rows["symbol"] == symbol].sort_values("effective_date")
                # A resumed fetch keeps older rows: what counts is when this stock was read.
                if rows.empty or pd.Timestamp(rows["retrieved_at"].max()).tz_convert(BEIJING).date().isoformat() <= session:
                    continue
                in_force = [rows.loc[rows["effective_date"] <= pd.Timestamp(day), "hfq_factor"] for day in (before, session)]
                old, new = (float(part.iloc[-1]) if len(part) else 1.0 for part in in_force)
                return new / old
        return None

    def _exchange_step(self, symbol: str, session: str, previous_close: float) -> float | None:
        """The same from the previous close the exchange published for that session."""
        rows = self._captured(session)
        said = [] if rows is None else rows.loc[rows["symbol"] == symbol, "prev_close"].dropna().tolist()
        if not said or not said[0] > 0:
            return None
        return 1.0 if abs(said[0] - previous_close) <= HALF_TICK else previous_close / said[0]

    # -- leaving the market -------------------------------------------------
    def _leavers(self) -> tuple[dict[str, str], pd.DataFrame, str | None]:
        """Symbol to the day it was delisted, the delisting periods the companies gave notice of, and why nobody knows them."""
        with self._lock:
            paths = [self.root / path for path in (*DELISTINGS, DELISTING_NOTICES)]
            seen = tuple(path.stat().st_mtime_ns if path.exists() else 0 for path in paths)
            if self._left is None or self._left[0] != seen:
                dates = load_delisting_evidence(paths[:-1]).set_index("symbol")["effective_start"].sort_values()
                try:
                    periods, error = load_delisting_periods(paths[-1], dates), None
                except (FileNotFoundError, ValueError, KeyError, SessionGapError) as exc:  # the page says so
                    periods, error = pd.DataFrame(columns=["symbol", "available_at", "effective_end"]), str(exc)
                self._left = seen, {symbol: day.date().isoformat() for symbol, day in dates.items()}, periods, error
            return self._left[1:]

    def delisted(self, symbol: str, session: str) -> str | None:
        """The dated delisting that has ended the trading of a stock by this session."""
        day = self._leavers()[0].get(symbol)
        traded = self.close_before(symbol, session)
        return day if day and day <= session and self.close_on(symbol, session) is None and (traded is None or traded[1] < day) else None

    def written_off(self, symbol: str, session: str) -> str | None:
        """The same day where the evaluation writes the holding off: from the first session after it, and only after a
        delisting period. Who merges, or falls below one yuan, has none, and nothing here says what its holders got
        (`fresh_blind_daily.with_delisting_rows`, `session_gaps.delisting_execution_rows`)."""
        day = self.delisted(symbol, session)
        return day if day and day < session and self.had_period(symbol, day) else None

    def had_period(self, symbol: str, day: str) -> bool:
        """Whether that delisting ended a delisting period the company gave notice of."""
        periods = self._leavers()[1]
        return bool((periods["symbol"].eq(symbol) & periods["effective_end"].eq(pd.Timestamp(day))).any())

    def notices(self) -> str | None:
        """Why nobody knows which stocks are in a delisting period; None when the companies' notices were read."""
        return self._leavers()[2]

    def not_to_buy(self, symbol: str, session: str) -> str | None:
        """Why nobody buys: the company has given notice of a delisting period that is not over by this session, and what
        is held at its end is written off; or nobody can say which companies have. The forward evaluation does the same."""
        if self.notices():
            return "notices_unreadable"
        periods, day = self._leavers()[1], pd.Timestamp(session)
        leaving = periods["symbol"].eq(symbol) & (periods["available_at"] <= day) & ~(periods["effective_end"] <= day)
        return "leaving" if leaving.any() else None

    def _gone(self, symbol: str, session: str) -> bool:
        """No bar on this session, and the exchange's list says why, or its published capture does not know the stock."""
        if self.close_on(symbol, session) is not None:
            return False
        rows = self._captured(session)
        return self.delisted(symbol, session) is not None or (rows is not None and not rows["symbol"].eq(symbol).any())

    def evidence(self, sessions: list[str]) -> tuple[str | None, str | None]:
        """The last session with a closing snapshot, and the first that still can and has to get one: it is taken on its day."""
        last = next((day for day in published_days(self.root) if self._captured(day) is not None), None)
        return last, snapshot_due(sessions, last, self.now().date().isoformat())

    def captured(self, session: str) -> bool:
        return self._captured(session) is not None

    def _captured(self, session: str) -> pd.DataFrame | None:
        folder = self.root / SNAPSHOTS / session
        return read_published(folder / "manifest.json", folder / "security_evidence.parquet", ["symbol", "prev_close"])

    def announced(self, symbol: str, session: str) -> tuple[tuple[float, float] | None, datetime | None]:
        """Cash and new shares per share announced for that ex-date (``rights_ratio`` is the 转增 column: free shares),
        as the dividend page of this stock had it when it was last read, and when that was; read at the same moment, the
        folder named later counts."""
        record, read = None, None
        with self._lock:
            for manifest in sorted((self.root / "data/u0").glob("*/corporate_actions_manifest.json")):
                try:
                    pages = self._table(manifest.with_name("corporate_actions_ledger.csv"))
                    times = pd.to_datetime(pages.loc[pages["symbol"].eq(symbol) & pages["retry_class"].isin(["OK", "EMPTY"]), "recorded_at"])
                    said = json.loads(manifest.read_text(encoding="utf-8"))
                    times = times[times <= pd.Timestamp(said["generated"])]  # a run that goes on has not written its table
                    if times.empty or (read is not None and times.max() < read):
                        continue
                    rows = self._table(manifest.with_name("corporate_actions.parquet")) if said["rows"] else pages[:0].assign(ex_date=None)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                read, record = times.max().to_pydatetime(), None
                rows = rows[(rows["symbol"] == symbol) & (rows["ex_date"] == pd.Timestamp(session))]
                if len(rows):
                    said = rows[["cash_dividend_per_share", "stock_dividend_ratio", "rights_ratio"]].fillna(0.0).sum()
                    record = float(said.iloc[0]), float(said.iloc[1] + said.iloc[2])
        return record, read

    # -- industries ---------------------------------------------------------
    def industries(self, symbols: Iterable[str], session: str) -> dict[str, str]:
        """The Shenwan level-one industry of each stock as dated for that session; a stock without one is left out."""
        path, wanted = self.root / INDUSTRY, pd.Index(sorted(set(symbols)))
        try:
            with self._lock:
                rows = self._table(path)
            codes, names = industry_codes(rows[rows["symbol"].isin(wanted)], pd.DatetimeIndex([session]), wanted)
        except (OSError, ValueError, KeyError):
            return {}
        return {symbol: names[code].split(":", 1)[-1] for symbol, code in zip(wanted, codes[0]) if code >= 0}

    def industry_table(self) -> dict[str, object] | None:
        """How many stocks the industry table knows and the day it ends; None without one."""
        path = self.root / INDUSTRY
        try:
            with self._lock:
                stocks = int(self._table(path)["symbol"].nunique())
            ends = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8")).get("end_date")
        except (OSError, ValueError, KeyError):
            return None
        return {"stocks": stocks, "asOf": ends, "sourcePath": f"runtime/{INDUSTRY.as_posix()}"}
