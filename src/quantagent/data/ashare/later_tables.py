"""What goes on with a registered table after its last day: the rows of a later source, and those of one evening.

Everything here works on frames and asks nobody. ``scripts/hybrid_later_tables.py`` reads the sources, asks the vendors and
writes the files. A row that the builder of the registered table would not write is not written here either: it is counted.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd
import pyarrow as pa

from quantagent.data.ashare.execution_panel import CA_BASIS_FACTOR_VALUE, GAP_NO_TRADE, GAP_TRADED
from quantagent.data.ashare.http import RETRY_OK
from quantagent.data.ashare.industry_sw import attach_availability
from quantagent.data.ashare.session_gaps import GAP_DELISTED, GAP_SUSPENDED
from quantagent.data.ashare.symbols import identify

KEYS = ["symbol", "trade_date"]
#: steps that no page of the vendor has; the name stands as the source of the row
EXCHANGE, ERRATA, NOTICES = "exchange previous close", "factor_errata.csv", "company notices"
#: 22:00 in Beijing: what was published later does not count for the list of an evening
MARKET_OPENS = pd.Timestamp("1990-12-19")               # the same bound as in the evening's program: what the register says before it is no listing day
LATEST = pd.Timedelta(hours=22)
PROVIDER = "tencent_eod_snapshot"
#: 15:30 in Beijing: from then on the closing prices are final
CLOSED = pd.Timedelta(hours=15, minutes=30)
#: rule (5) of the supplement to ALPHA_C37, section 12: how far back the rows that were stored must still be there, and how many may be gone when two readings of one evening agree;
#: fourth supplement, point (1): and how many of one table together, whichever evening lost them
LOOK_BACK, MAY_BE_GONE, GONE_TOGETHER = pd.Timedelta(days=70), 3, 10
#: rule (7): from which difference on a previous close has moved, how near the terms must come to it, and after how many sessions a page that still shows nothing is an answer
MOVED, NEAR, SESSIONS_TO_ANSWER = 0.005, 0.05, 5
#: third supplement, point (3): an earlier step whose size differs by more is another one; point (2): how a step says that the vendor has it on another day than the exchange
OTHER_SIZE, DATED = 0.001, "VENDOR_DATE "
#: second supplement, point (1): rows of A shares by exchange on the day of the study that had fewest; below it a day counts as not published until it is read again on the fifth session after
LOWEST = {"block_trades": {"SH": 0, "SZ": 3}, "unusual": {"SH": 7, "SZ": 17}, "institutions": {"SH": 0, "SZ": 2}}
#: of so many sessions an event table says which it lacks; a zero that the study has is believed from this hour of the next day on
LACKING_OF, BELIEVED = 60, pd.Timedelta("1 days 07:30:00")
#: shares of the closing capture and of the table that differ by less are the same number, rounded
SHARES_ROUNDED = 0.5


# -- what a source gave ------------------------------------------------------------------------------------

def nothing_lost() -> pd.DataFrame:
    """Rows of one table that were stored once and that its source did not show when it was last read: ``name`` (the stock and the row's own day), ``day``, ``since``: the evening that lost it."""
    return pd.DataFrame({"name": pd.Series(dtype=object), "day": pd.Series(dtype="datetime64[ns]"), "since": pd.Series(dtype="datetime64[ns]")})


@dataclass(frozen=True)
class Reading:
    """What a source answered. ``why``: what makes the fetch incomplete, empty for a complete one. ``gone``: rows that were stored before and that the source has lost tonight, by name; ``lost``: all of its table that
    are gone, whichever evening lost them."""
    frame: pd.DataFrame
    why: str = ""
    gone: tuple[str, ...] = ()
    lost: pd.DataFrame = field(default_factory=nothing_lost)
    twice: tuple[str, ...] = ()                                                   # rows that the source shows twice, every number the same; they count once
    whole: bool = True                                                            # False: some of what was asked for was not read at all


def _names(rows: pd.DataFrame) -> list[str]:
    return [" ".join(str(x.date()) if isinstance(x, pd.Timestamp) else str(x) for x in row) for row in rows.itertuples(index=False)]


def no_longer_there(stored: pd.DataFrame, now: pd.DataFrame, keys: Sequence[str], when: str, day: pd.Timestamp, ahead: bool = False) -> dict[str, pd.Timestamp]:
    """The rows of the last 70 days that were stored before and are not in ``now``: their own day by name.

    ``ahead``, for distributions, which may still change before their ex-day: a row that was only ever read before its own day is none when the source now has another one of the stock, on a day that lay ahead then too.
    """
    keys, at = list(keys), pd.to_datetime(stored[when])
    due = stored[(at > day - LOOK_BACK) & (at <= day)]
    left = due[~pd.MultiIndex.from_frame(due[keys]).isin(pd.MultiIndex.from_frame(now[keys]))] if len(due) and len(now) else due
    if ahead and len(left) and len(now):
        read = pd.to_datetime(left["retrieved_at"], utc=True, format="ISO8601").dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize().groupby([left[c] for c in keys]).transform("max")
        new = now[~pd.MultiIndex.from_frame(now[keys]).isin(pd.MultiIndex.from_frame(stored[keys]))].groupby(keys[0])[when].max()
        left = left[~((read < left[when]) & (left[keys[0]].map(new) > read))]
    return dict(sorted(zip(_names(left[keys]), pd.to_datetime(left[when]))))


def too_many(lost: pd.DataFrame) -> str:
    """Supplement, point (5), and fourth supplement, point (1): at most three rows lost in one evening's reading, and at most ten of the last 70 days together. A row that came back stands no longer in ``lost``."""
    out = [f"{n} rows of the last 70 days are gone since {d.date()}" for d, n in lost.groupby("since").size().items() if n > MAY_BE_GONE]
    return "; ".join([*out, *([f"{len(lost)} rows of the last 70 days are gone together"] if len(lost) > GONE_TOGETHER else [])])


def read_twice(first: pd.DataFrame, again: Callable[[list[str]], pd.DataFrame], stored: pd.DataFrame, keys: Sequence[str], when: str, day: pd.Timestamp, lost: pd.DataFrame | None = None, unasked: pd.DataFrame | None = None,
               recorded: Collection[str] = (), ahead: bool = False) -> Reading:
    """A reading held against what was stored before, by stock, kind and day, never by the number of a notice.

    Rows that are missing for the first time are asked for once more (``again``: the whole answer, given the missing names). When both readings lack the same, they are gone: the source counts as it is now, as long as they are not
    ``too_many``, and they are named. ``lost``: what earlier evenings lost of the stocks that are read now, ``unasked``: of the others; ``recorded``: rows of which both reviews have written down that the source corrected itself.
    """
    lost, unasked = (nothing_lost() if x is None else x[(x["day"] > day - LOOK_BACK) & ~x["name"].isin(recorded)] for x in (lost, unasked))
    since = dict(zip(lost["name"], lost["since"]))

    def gone(now: pd.DataFrame) -> dict[str, pd.Timestamp]:
        there = set(_names(now.loc[now[keys[0]].isin({name.split(" ")[0] for name in since}), list(keys)])) if since and len(now) else set()
        return {n: d for n, d in zip(lost["name"], lost["day"]) if n not in there} | {n: d for n, d in no_longer_there(stored, now, keys, when, day, ahead).items() if n not in recorded}

    now, left, why = first, gone(first), ""
    if new := sorted(set(left) - set(since)):
        now = again(new)
        left = gone(now)
        if (other := sorted(set(left) - set(since))) and other != new:
            why = f"two readings lack other rows, {len(new)} and {len(other)}"
    whole = pd.concat([unasked, pd.DataFrame({"name": list(left), "day": list(left.values()), "since": [since.get(n, day) for n in left]}).astype(nothing_lost().dtypes.to_dict())], ignore_index=True)
    return Reading(now, "; ".join(x for x in (why, too_many(whole)) if x), tuple(sorted(set(left) - set(since))), whole)


# -- rows after an end ------------------------------------------------------------------------------------

def moments(x: pd.Series) -> pd.Series:
    return x if pd.api.types.is_datetime64_any_dtype(x) else pd.to_datetime(x, format="ISO8601")


def conform(frame: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    """The frame with the columns, their order and types of the registered file; refuses a column too many or too few, and a value that the type cannot hold."""
    if set(frame.columns) != set(schema.names):
        raise ValueError(f"other columns than the registered file: {sorted(set(frame.columns) ^ set(schema.names))}")
    return pa.table([pa.array(frame[f.name], from_pandas=True).cast(f.type) for f in schema], schema=schema.remove_metadata())


def after(frame: pd.DataFrame, when: str, end: pd.Timestamp, to: pd.Timestamp) -> pd.DataFrame:
    """The rows that came after the evening of ``end`` and were there on the evening of ``to``. A table that goes by days has no hours."""
    at = moments(frame[when])
    return frame[(at > end + LATEST) & (at <= to + LATEST)].reset_index(drop=True)


def without(rows: pd.DataFrame, there: pd.DataFrame, keys: Sequence[str]) -> tuple[pd.DataFrame, int]:
    """(the rows whose names ``there`` has not, how many it had). What was written once is not written again."""
    keys = list(keys)
    had = pd.MultiIndex.from_frame(rows[keys]).isin(pd.MultiIndex.from_frame(there[keys]))
    return rows[~had].reset_index(drop=True), int(had.sum())


# -- events: a day that its source has not published ----------------------------------------------------------

def days_read(dates: pd.Series, read: pd.DatetimeIndex, since: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Series:
    """Whether each date lies in one of the sessions ``read`` and not before ``since``, the first day that was asked for. A notice of a weekend belongs to the session after it."""
    at = sessions.searchsorted(pd.DatetimeIndex(dates.dt.normalize()))
    return pd.Series(pd.DatetimeIndex(sessions[np.minimum(at, len(sessions) - 1)]).isin(read) & dates.ge(since).to_numpy(), index=dates.index)


def renewed(stored: pd.DataFrame, now: pd.DataFrame, keys: Sequence[str], apart: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows to write, names of the stored rows that they replace or that the source no longer has), for the sessions that both hold: the source counts as it is now.

    A row that is the same in every column but ``apart`` stays as it was first read. The rest goes by its content, because a vendor numbers the same block trades anew on another day.
    """
    a, b = (pd.util.hash_pandas_object(f[[c for c in now if c not in apart]], index=False) for f in (stored, now))
    return now[~b.isin(a)].reset_index(drop=True), stored.loc[~a.isin(b), list(keys)].reset_index(drop=True)


def lacking(before: Sequence[pd.Timestamp], answered: pd.Timestamp, published: Mapping[pd.Timestamp, bool], last: pd.Timestamp, sessions: pd.DatetimeIndex, end: pd.Timestamp) -> list[pd.Timestamp]:
    """The sessions up to ``last`` of which an event table holds nothing or not all: those of the evening before that are still not there, and those since ``answered`` that were not published or not read."""
    window = sessions[(sessions <= last)][-LACKING_OF:]
    return [d for d in window[window > end] if not published.get(d, d <= answered and d not in set(before))]


def not_published(name: str, rows: pd.Series, read: pd.Timestamp, sessions: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Of stored answers, which say nothing of it themselves, the sessions that had too few rows when they were read. ``rows``: how many by (session, exchange); ``sessions``: those that were asked for."""
    out = []
    for n, day in enumerate(sessions):
        counts = {place: int(rows.get((day, place), 0)) for place in ("SH", "SZ")}
        few = any(counts[place] < least or (least == 0 == counts[place] and read < day + BELIEVED) for place, least in LOWEST[name].items())
        if few and len(sessions) - 1 - n < SESSIONS_TO_ANSWER:
            out.append(day)
    return out


def compare(ours: pd.DataFrame, theirs: pd.DataFrame, keys: Sequence[str], apart: Sequence[str] = ()) -> dict:
    """Row by row: how many of ``theirs`` are the same, different or missing in ``ours``, and how many it has besides. ``apart``: columns that say where a row comes from.

    Numbers are equal within 1e-9 of their size. Rows with one name are paired in their order.
    """
    keys, columns = list(keys), [c for c in theirs.columns if c not in keys]
    a, b = (f.assign(_n=f.groupby(keys, dropna=False).cumcount()) for f in (ours[[*keys, *columns]], theirs[[*keys, *columns]]))
    both = a.merge(b, on=[*keys, "_n"], how="outer", suffixes=("", "_theirs"), indicator="_side")
    pair = both[both["_side"].eq("both")]
    other = {c: _differs(pair[c], pair[f"{c}_theirs"]) for c in columns}
    counted = [c for c in columns if c not in apart]
    wrong = np.logical_or.reduce([other[c] for c in counted]) if counted else np.zeros(len(pair), dtype=bool)
    return {"ours": len(ours), "registered": len(theirs), "equal": int((~wrong).sum()), "different": int(wrong.sum()),
            "missing": int(both["_side"].eq("right_only").sum()), "additional": int(both["_side"].eq("left_only").sum()),
            "by column": {c: int(x.sum()) for c, x in other.items() if x.any()},
            "names": {what: sorted(rows[keys[0]].astype(str).unique())[:12] for what, rows in (
                ("different", pair[wrong]), ("missing", both[both["_side"].eq("right_only")]), ("additional", both[both["_side"].eq("left_only")])) if len(rows)}}


def _differs(x: pd.Series, y: pd.Series) -> np.ndarray:
    if any(isinstance(v, (list, np.ndarray)) for v in pd.concat([x, y]).dropna().head(50)):            # a cell that is a list itself
        return (x.map(str) != y.map(str)).to_numpy()
    gone = x.isna().to_numpy() & y.isna().to_numpy()
    if pd.api.types.is_bool_dtype(x) or not pd.api.types.is_numeric_dtype(x):
        return ~((x == y).fillna(False).to_numpy(dtype=bool) | gone)
    return ~(np.isclose(x.to_numpy(dtype=float), y.to_numpy(dtype=float), rtol=1e-9, atol=1e-12) | gone)


def industry_after(whole: pd.DataFrame, end: pd.Timestamp, to: pd.Timestamp) -> pd.DataFrame:
    """Later memberships. One that ended after ``to`` was still in force then. An older one that was closed by them is not written: the reader closes it on the day before its successor."""
    rows = after(whole, "available_at", end, to)
    return rows.assign(end_date=rows["end_date"].where(rows["end_date"] <= to))


def codes_in(history: pd.DataFrame, day: pd.Timestamp) -> tuple[set[str], set[str]]:
    """Of Shenwan's raw list, by six-digit code: (the stocks that it names, those of them with a row that the study's rule on time lets us use on ``day``). What the row calls the industry does not matter."""
    rows = attach_availability(history.assign(symbol=history["code"]))
    return set(rows["code"]), set(rows.loc[rows["usable_from"] <= day, "code"])


def not_taken(history: pd.DataFrame, table: pd.DataFrame, known: Collection[str], stocks: str, day: pd.Timestamp) -> dict[str, list[str]]:
    """Why a stock of the raw list, whose code fits ``stocks``, has no industry that holds on ``day`` in the table made from it; the first reason counts. ``known``: the codes that the list was matched with."""
    named, usable = codes_in(history, day)
    out = {"not in the lists of stocks that the table is matched with": [], "no row that may be used yet": [], "an industry code that the code tables do not know": []}
    holds = (table["start_date"] <= day) & (table["end_date"].isna() | (table["end_date"] >= day))
    for code in sorted(c for c in named - set(table.loc[holds, "symbol"].str[:6]) if re.fullmatch(stocks, c)):
        out[list(out)[0 if code not in known else 1 if code not in usable else 2]].append(code)
    return out


def closed_otherwise(registered: pd.DataFrame, whole: pd.DataFrame, end: pd.Timestamp) -> list[str]:
    """Stocks whose open membership the later source ends on another day than the one before its successor, which the reader would get wrong."""
    old = registered[registered["available_at"] <= end + LATEST]
    still_open = old[old["end_date"].isna()]
    later = whole[whole["available_at"] > end + LATEST].groupby("symbol")["start_date"].min()
    now = still_open.merge(whole[["symbol", "start_date", "end_date"]], on=["symbol", "start_date"], how="left", suffixes=("", "_now"))
    due = now["symbol"].map(later) - pd.Timedelta(days=1)
    return sorted(now.loc[now["end_date_now"].notna() & now["end_date_now"].ne(due) | now["end_date_now"].isna() & due.notna(), "symbol"])


# -- the register of stocks -------------------------------------------------------------------------------

def new_stock(symbol: str, listed: pd.Timestamp, schema_columns: Sequence[str], *, name: str | None, origin: str, source: str, read: str) -> dict:
    """A row of the security master for a stock that came after it, written as its builder does: known from the day of its listing."""
    who = identify(symbol)
    row = dict.fromkeys(schema_columns)
    return row | {"symbol": who.symbol, "code": who.code, "exchange": who.exchange, "board": who.board, "security_type": who.security_type, "name": name, "status": "listed",
                  "listing_date": listed, "delisting_date": pd.NaT, "current_st": str(name or "").upper().replace(" ", "").startswith(("ST", "*ST")), "bse_legacy_code": False,
                  "origin": origin, "source": source, "available_at": listed, "source_timestamp": read, "master_build": "hybrid_later_tables"}


def known_stocks(master: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """The master without what was not known on ``day``: a stock that left later was listed. The last row of a stock counts."""
    master = master.drop_duplicates("symbol", keep="last").reset_index(drop=True)
    later = master["delisting_date"] > day
    return master.assign(delisting_date=master["delisting_date"].mask(later), status=master["status"].mask(later, "listed"))


#: where the listing day of a row of the master comes from, when no list had one
FIRST_BAR = "first_bar"


def without_a_day(master: pd.DataFrame) -> pd.Series:
    """Rows of stocks that had not been listed when the register was made: no listing day, or a placeholder from before the market opened. Two stocks that have left had been traded before that day in truth."""
    return ~(master["listing_date"] >= MARKET_OPENS) & master["delisting_date"].isna()


def master_after(registered: pd.DataFrame, listed: pd.DataFrame, delisted: pd.Series, end: pd.Timestamp, to: pd.Timestamp, first_bar: pd.Series) -> tuple[pd.DataFrame, dict]:
    """(rows of the stocks listed after ``end`` and of the older ones that were delisted since, what could not be dated).

    ``listed``: symbol, name, listing_date, source, read_at of the newest list. ``delisted``: day by stock, from the exchanges' registers.
    ``first_bar``: first session with a bar by stock; it dates a listing only where no list does. A code without either, which is an old number of
    a company or a stock to come, is no stock. A registered stock ``without_a_day`` is treated like one that is not registered at all, and by its registered name where no list has it.
    A day that was taken from the first bar on an evening before gives way to that of the list as soon as it has one. Only one from before ``end``, which the rows that go on cannot hold, is named and not taken.
    """
    master = known_stocks(registered, to)
    days = pd.to_datetime(delisted).groupby(level=0).max()
    days = days[days <= to]
    master["delisting_date"] = master["symbol"].map(days).fillna(master["delisting_date"])
    changed = master["delisting_date"].notna()
    master.loc[changed, "status"] = "delisted"
    bare = registered[without_a_day(registered)]
    dated = set(registered["symbol"]) - set(bare["symbol"])
    unlisted = bare[~bare["symbol"].isin(listed["symbol"])]
    listed = pd.concat([listed, unlisted[["symbol", "name", "source"]].assign(listing_date=pd.NaT, read_at=unlisted["available_at"].astype(str))], ignore_index=True) if len(unlisted) else listed
    new, guessed, old, others, changed_days = [], [], [], [], []
    for one in listed[~listed["symbol"].isin(dated)].itertuples():
        bar, day = first_bar.get(one.symbol, pd.NaT), one.listing_date
        if pd.isna(bar) or bar > to:                                                                             # no bar yet: nothing to hold
            continue
        if pd.isna(day):
            day = bar
            guessed.append(one.symbol)
        elif day != bar:
            others.append({"symbol": one.symbol, "listed": str(day.date()), "first bar": str(bar.date())})
        if day <= end:
            old.append(one.symbol)
            continue
        new.append(new_stock(one.symbol, day, registered.columns, name=one.name, origin=FIRST_BAR if pd.isna(one.listing_date) else "tickflow_live", source=one.source, read=one.read_at) | (
            {"delisting_date": days[one.symbol], "status": "delisted"} if one.symbol in days.index else {}))
    for one in listed[listed["symbol"].isin(registered.loc[registered["origin"].eq(FIRST_BAR), "symbol"]) & (listed["listing_date"] <= to)].itertuples():
        at, day = master["symbol"].eq(one.symbol), one.listing_date
        if day != (had := master.loc[at, "listing_date"].iloc[0]):
            changed_days.append({"symbol": one.symbol, "first bar": str(had.date()), "the list": str(day.date()), "taken": bool(day > end)})
        if day > end:
            master.loc[at, ["listing_date", "available_at", "origin", "source", "source_timestamp"]] = [day, day, "tickflow_live", one.source, one.read_at]
    rows = [master[((master["listing_date"] > end) & (master["listing_date"] <= to) | (master["delisting_date"] > end)) & ~master["symbol"].isin([x["symbol"] for x in new])]]
    if new:
        rows.append(pd.DataFrame(new, columns=registered.columns).astype({c: registered[c].dtype for c in registered.columns if c not in ("bse_legacy_code", "current_st")}))
    out = pd.concat([r for r in rows if len(r)], ignore_index=True) if any(map(len, rows)) else registered.iloc[:0]
    unknown = sorted(set(first_bar.index[first_bar <= to]) - dated - set(out["symbol"]))
    return out, {"listed on the day of their first bar": sorted(guessed), "listed before the end and not in the registered file": sorted(old), "bars without a stock": unknown, "the first bar on another session than the listing day of the list": sorted(others, key=lambda x: x["symbol"]),
                 "a listing day from the first bar for which the list now has another": sorted(changed_days, key=lambda x: x["symbol"])}


# -- an evening -------------------------------------------------------------------------------------------

#: the small table of the ex-days that are not simply the vendor's, as the evening's program reads it
EX_COLUMNS = ["symbol", "ex_date", "treated", "close_before", "reference_price", "step_exchange", "step_terms", "cash_per_share", "new_shares_per_share", "reason", "first_seen", "retrieved_at"]

#: how such a day was treated
STAND_IN, STAND_IN_KEPT, UNRESOLVED, KNOWN = "stand-in", "stand-in after the fifth session", "unresolved", "known since"
STANDS = (STAND_IN, STAND_IN_KEPT)
#: two kinds of this program's own, which the evening's program need not hear of: nothing is adjusted, and the vendor is asked again because a step may still come
NO_CHANGE, UNMOVED = "no change after the fifth session", "the price did not move"
OWN = (NO_CHANGE, UNMOVED)


#: the one list of what is open, a row for each reason, and asked again on the next evening where ``asked_next`` says so: no step for an ex-day; a step of another size than the exchange's; a step without its terms; the shares
AGAIN_COLUMNS = ["symbol", "ex_date", "why", "close_before", "reference_price", "vendor", "exchange", "first_seen"]
NO_STEP, SIZE, NO_TERMS, OTHER_SHARES = "the vendor had no step for an ex-day", "the vendor's step is not the exchange's", "a step without its terms", "another number of shares"
#: fourth supplement, point (4): from which relative difference of the two steps on a stock is unresolved, until they are nearer or the errata settle it; and how near to the exchange's a later number of the vendor must come
#: to be used at once. Any other later number is a change of an earlier step, third supplement, point (3)
SIZE_UNRESOLVED_FROM, SIZE_MENDED = 0.05, 0.005
#: for so many sessions after an ex-day the vendor is asked for a step of nearly the exchange's size, or for its terms. Of 232 steps of two days in June 2025 its
#: pages of December 2026 still had 27 otherwise than the exchange, and of 608 ex-days of 2024 to July 2026 that it had without terms none had them in December: after that both are only named. A day without
#: any step is asked for until it is settled
SESSIONS_ASKED = 5


def nothing_open() -> pd.DataFrame:
    kinds = {"ex_date": "datetime64[ns]", "first_seen": "datetime64[ns]", **dict.fromkeys(AGAIN_COLUMNS[3:7], float)}
    return pd.DataFrame({c: pd.Series(dtype=kinds.get(c, object)) for c in AGAIN_COLUMNS})


def unknown_states(panel: pd.DataFrame, stocks: str) -> pd.DataFrame:
    """By session, how many of the ``stocks`` (a pattern) are listed and of how many it is not known whether they carry a risk warning, why they have no bar, or where their price limits lay although they traded; together each once."""
    rows = panel[panel["symbol"].str.fullmatch(stocks) & ~panel["delisting_writeoff"].astype(bool)]
    traded = rows["gap_classification"].eq(GAP_TRADED)
    what = pd.DataFrame({"risk warning": rows["st_status"].eq("UNKNOWN"), "no bar and no halt on record": ~traded & (rows["suspension_status"].eq("UNKNOWN") | ~rows["gap_classification"].isin([GAP_NO_TRADE, GAP_SUSPENDED, GAP_DELISTED])),
                         "price limits": traded & (rows["limit_up_status"].eq("UNKNOWN") | rows["limit_down_status"].eq("UNKNOWN"))})
    return what.assign(together=what.any(axis=1), stocks=True).groupby(rows["trade_date"]).sum()


def _table(rows: Sequence[Mapping], empty: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(empty)).astype(empty.dtypes.to_dict()) if len(rows) else empty


def off_by(one: pd.Series | float, other: pd.Series | float) -> pd.Series | float:
    """How far a ratio is from 1, for every comparison with a limit, rounded as the evening's program rounds it: 1.134 to 1.08 is 5% and comes out a little less in binary. On which side the limit itself lies, each rule says."""
    return round(abs(one / other - 1), 9)


def too_far(vendor: pd.Series | float, exchange: pd.Series | float) -> pd.Series | bool:
    """Whether the vendor's step is so far from the exchange's that the stock is unresolved."""
    return off_by(vendor, exchange) >= SIZE_UNRESOLVED_FROM


def asked_again(ex_days: pd.DataFrame, steps: pd.DataFrame, shares: Sequence[str], gone: Sequence[str], day: pd.Timestamp) -> pd.DataFrame:
    """The list after the evening of ``day``. ``steps``: what ``steps_of_tonight`` leaves open of steps that are there; ``shares``: the stocks whose number still differs; ``gone``: delisted ones, which nobody asks for."""
    sizes = set(map(tuple, steps.loc[steps["why"].eq(SIZE), ["symbol", "ex_date"]].itertuples(index=False)))
    waiting = ex_days[ex_days["treated"].ne(KNOWN) & np.array([name not in sizes for name in zip(ex_days["symbol"], ex_days["ex_date"])], dtype=bool)]
    rows = [{**{c: row[c] for c in ("symbol", "ex_date", "close_before", "reference_price", "first_seen")}, "why": NO_STEP, "exchange": row["step_exchange"]} for row in waiting.to_dict("records")]
    rows += [*steps.to_dict("records"), *({"symbol": s, "why": OTHER_SHARES, "first_seen": day} for s in shares)]
    return _table([row for row in rows if row["symbol"] not in set(gone)], nothing_open()).sort_values(["why", "ex_date", "symbol"], kind="mergesort").reset_index(drop=True)


def asked_next(again: pd.DataFrame, day: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Series:
    """Which rows of the list after the evening of ``day`` are asked on the next one. The others are only named."""
    passed = sessions.searchsorted(day, "right") - sessions.searchsorted(again["ex_date"].fillna(day), "right")
    return ~again["why"].isin([SIZE, NO_TERMS]) | (passed < SESSIONS_ASKED) | again["why"].eq(SIZE) & too_far(again["vendor"], again["exchange"])


def no_ex_days() -> pd.DataFrame:
    kinds = {"ex_date": "datetime64[ns]", "first_seen": "datetime64[ns]", **dict.fromkeys(EX_COLUMNS[3:9], float)}
    return pd.DataFrame({c: pd.Series(dtype=kinds.get(c, object)) for c in EX_COLUMNS})


@dataclass(frozen=True)
class Before:
    """What was there on the evening before. ``rows``: the panel rows of the session before; ``master``: every stock known by then, its delisting only where it was over;
    ``factors``: steps on the level of the panel; ``ex_days``: the ex-days that are or were not simply the vendor's;
    ``published``: the previous close that the exchange gave for the stocks without a trade in that session; ``again``: what is asked again tonight (``asked_again``); ``lost``: ``nothing_lost`` with the name of the table."""
    session: pd.Timestamp
    rows: pd.DataFrame
    master: pd.DataFrame
    factors: pd.DataFrame
    dividends: pd.DataFrame
    ex_days: pd.DataFrame
    published: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    again: pd.DataFrame = field(default_factory=nothing_open)
    lost: pd.DataFrame = field(default_factory=lambda: nothing_lost().assign(table=pd.Series(dtype=object)))


def night_bars(bars: pd.DataFrame, evidence: pd.DataFrame, day: pd.Timestamp, until: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bars, evidence) of the capture, of A shares only; refuses one of another day, one that was not made between 15:30 and ``until``, and a stock with a bar that the evidence does not call traded.

    A stock that was halted during the session has its bar. One that traded and whose volume the capture could not prove has none there: it counts as missing from the capture."""
    a_share = {s: identify(s).security_type == "A_share" for s in {*bars["symbol"], *evidence["symbol"]}}
    bars, evidence = (f[f["symbol"].map(a_share)].reset_index(drop=True) for f in (bars, evidence))
    for what, frame in (("bars", bars), ("evidence", evidence)):
        if not len(frame) or frame["trade_date"].ne(day).any() or frame["symbol"].duplicated().any():
            raise ValueError(f"the {what} of the capture are not one row per stock of {day.date()}")
        if not moments(frame["available_at"]).between(day + CLOSED, until).all():
            raise ValueError(f"the capture of {day.date()} was not made between 15:30 and {until}: it does not count for the list of that evening")
    traded = evidence["trading_status"].isin(["TRADED", "TRADED_THEN_HALTED"])
    if other := sorted(set(bars["symbol"]) - set(evidence.loc[traded, "symbol"])):
        raise ValueError(f"in the bars, and the evidence does not call them traded: {other[:5]}")
    return bars, evidence[~traded | evidence["symbol"].isin(bars["symbol"])].reset_index(drop=True)


def last_prices(closes: pd.DataFrame, before: Before) -> pd.Series:
    """The price that tonight's previous close stands against: the close of the last session with trades (``closes``: symbol, trade_date, close).

    For a stock without a trade since an earlier session it is the previous close that the exchange gave on the evening before, which already has what was paid during the halt: the same ex-day is not met a
    second time. Where no evening has kept that, the price that the panel carried over the halt.
    """
    traded = closes.set_index("symbol")
    halted = traded.index[traded["trade_date"] < before.session]
    carried = before.rows.set_index("symbol")["close"].reindex(halted).astype(float)
    return traded["close"].astype(float).where(~traded.index.isin(halted), before.published.reindex(traded.index).fillna(carried.reindex(traded.index)).fillna(traded["close"]))


def published_during_a_halt(before: pd.Series, evidence: pd.DataFrame, bars: pd.DataFrame) -> pd.Series:
    """What ``last_prices`` needs tomorrow: the previous close of every stock that did not trade tonight; of one that the capture does not know, what was known before."""
    tonight = evidence.set_index("symbol")["prev_close"].astype(float).dropna()
    known = pd.concat([tonight, before[~before.index.isin(tonight.index)]]) if len(before) else tonight
    return known[~known.index.isin(bars["symbol"])].sort_index()


def references(closes: pd.Series, evidence: pd.DataFrame, others: Sequence[str] = ()) -> pd.DataFrame:
    """One row for every stock of the evening: close, the price of ``last_prices`` (none on a first day), prev_close as the exchange gives it tonight, moved: they differ by half a fen or more.
    ``others``: stocks that the capture lacks, for which the exchange gives no previous close."""
    pair = pd.concat([evidence[["symbol", "prev_close"]], pd.DataFrame({"symbol": list(others), "prev_close": np.nan}).astype({"symbol": object})], ignore_index=True)
    pair = pair.assign(prev_close=pair["prev_close"].astype(float), close=pair["symbol"].map(closes).astype(float))
    return pair.assign(moved=(pair["close"] - pair["prev_close"]).abs() >= MOVED - 1e-9)


def to_ask(pair: pd.DataFrame, records: pd.DataFrame, again: pd.DataFrame, previous: pd.Timestamp, day: pd.Timestamp, sessions: pd.DatetimeIndex) -> dict[str, list[str]]:
    """The stocks whose pages are read tonight, by the reason. ``records``: distributions that were announced before: a small one may not move the previous close by a fen.
    The vendor may enter a step late, or mend it: what ``again`` says of a page is read again, as long as ``asked_next`` gives it."""
    again = again[asked_next(again, previous, sessions)]
    announced = records.loc[records["ex_date"].gt(previous) & records["ex_date"].le(day), "symbol"]
    why = {"the previous close moved": pair.loc[pair["moved"], "symbol"], "first session": pair.loc[pair["close"].isna(), "symbol"], "no previous close": pair.loc[pair["close"].notna() & pair["prev_close"].isna(), "symbol"],
           "announced for today": announced, **{reason: again.loc[again["why"].eq(reason), "symbol"] for reason in (NO_STEP, SIZE, NO_TERMS)}}
    return {reason: sorted(set(names) & set(pair["symbol"])) for reason, names in why.items()}


def terms_of(records: pd.DataFrame) -> pd.DataFrame:
    """Cash and new shares per share by stock and ex-day; the parts of one distribution are added up, as the panel does it."""
    rows = records.assign(cash=records["cash_dividend_per_share"].fillna(0.0), new=records["stock_dividend_ratio"].fillna(0.0) + records["rights_ratio"].fillna(0.0))
    return rows.groupby(["symbol", "ex_date"])[["cash", "new"]].sum()


def other_rows(was: pd.DataFrame, now: pd.DataFrame, days: pd.DataFrame, keys: Sequence[str], numbers: Sequence[str]) -> pd.DataFrame:
    """Of ``days`` those whose set of rows is another one now; ``there``: whether any is left."""
    a, b = ({name: sorted(map(tuple, one[list(numbers)].fillna(0.0).to_numpy(float).tolist())) for name, one in f.merge(days, on=list(keys)).groupby(list(keys))} for f in (was, now))
    other = [name for name in days[list(keys)].itertuples(index=False, name=None) if a.get(name) != b.get(name)]
    return pd.DataFrame({**{c: pd.Series([name[n] for name in other], dtype=days[c].dtype) for n, c in enumerate(keys)}, "there": pd.Series([name in b for name in other], dtype=bool)})


def other_terms(panel: pd.DataFrame, records: pd.DataFrame) -> list[str]:
    """The ex-days on which the vendor has terms and its own step is another one: the panel credits the step."""
    rows = panel.loc[panel["ca_basis"].eq(CA_BASIS_FACTOR_VALUE), KEYS].sort_values(KEYS[::-1])
    terms = terms_of(records)
    terms = terms[terms.gt(0).any(axis=1)]
    return [f"{s} {d.date()}" for s, d in rows[pd.MultiIndex.from_frame(rows).isin(terms.index)].itertuples(index=False)]


def stand_in(close: float, published: float, terms: tuple[float, float] | None, incomplete: str = "") -> tuple[float, float, str]:
    """Rule (7), for a stock whose previous close moved while the vendor shows no step: (step of the exchange, step of the terms, why there is no stand-in; empty: there is one).

    The step is the last close over the previous close that the exchange published. It counts only when the dividend table of the evening is complete, has the ex-day, and its terms give nearly the same step:
    new shares of a restructuring go to the creditors, the exchange lowers the price, and a holder gets nothing.
    """
    step = close / published if published > 0 else float("nan")
    by_terms = close * (1 + terms[1]) / (close - terms[0]) if terms is not None and close > terms[0] else float("nan")
    if not published > 0:
        return step, by_terms, "the exchange gave no previous close"
    if incomplete:
        return step, by_terms, f"the dividend table of the evening is not complete: {incomplete}"
    if terms is None or terms == (0.0, 0.0):
        return step, by_terms, "the dividend table of the evening has no distribution of this day"
    if not off_by(by_terms, step) < NEAR:
        return step, by_terms, f"the terms give another step, {abs(by_terms / step - 1):.1%} away" if np.isfinite(by_terms) else "the terms give no step"
    return step, by_terms, ""


@dataclass(frozen=True)
class Steps:
    """What an evening knows of the adjustment. ``factors``: the steps of the stocks that were asked for, from ``since`` of the stock on or else of tonight alone; ``known``: the day up to which the distributions
    of each stock are known; ``since``: the stocks whose stored rows from that day on are wrong now; ``open``: the steps that are there and have another size than the exchange's, or no terms."""
    factors: pd.DataFrame
    known: pd.Series
    ex_days: pd.DataFrame
    since: dict[str, pd.Timestamp]
    said: dict
    open: pd.DataFrame = field(default_factory=nothing_open)


def steps_in(rows: pd.DataFrame) -> pd.Series:
    """What each factor of one stock is of the one before it, by day. The first row is a level, unless no vendor has it: then it is a step on level 1."""
    rows = rows.sort_values("effective_date", kind="mergesort")
    level = rows["hfq_factor"].to_numpy(float)
    first = level[:1] if len(level) and rows["source"].iloc[0] not in (ERRATA, NOTICES, EXCHANGE) else [1.0][:len(level)]
    return pd.Series(level / np.r_[first, level[:-1]], index=pd.DatetimeIndex(rows["effective_date"]))


def _real(ratio: pd.Series) -> pd.Series:
    return ratio[(ratio - 1).abs() > 1e-9]


def _no_level(page: pd.DataFrame, own: pd.DataFrame, join: pd.Timestamp) -> str:
    """Why nothing of a page can be put on our level, as in ``forward_execution.continue_factors``."""
    if not page["hfq_factor"].gt(0).all():
        return "the page has a factor that is no positive number"
    return "the page has no level at the join" if len(page) and not own["source"].isin([ERRATA, NOTICES]).all() and not (page["effective_date"] <= join).any() else ""


def _dated(page: pd.DataFrame, days: Mapping[pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
    """The page with some of its steps on the exchange's ex-day instead of the vendor's. The row keeps the day that the vendor gives: a later reading of the page is still the same then."""
    if not days:
        return page
    status = [f"{DATED}{d.date()}" if d in days else old for d, old in zip(page["effective_date"], page["quality_status"] if "quality_status" in page else [None] * len(page))]
    told = {"available_at": [str(days[d].date()) if d in days else old for d, old in zip(page["effective_date"], page["available_at"])]} if "available_at" in page else {}
    return page.assign(effective_date=page["effective_date"].replace(dict(days)), quality_status=status, **told).sort_values("effective_date", kind="mergesort")


def _agrees(step: float, close: float, published: float) -> bool:
    """Whether the exchange can have had this step on the day: a previous close that did not move belongs to a step of less than a fen. Without both prices nobody can tell."""
    return pd.isna(close) or pd.isna(published) or abs(close - published) >= MOVED - 1e-9 or close * abs(1 - 1 / step) < 2 * MOVED


def other_size(step: float, close: float, published: float) -> bool:
    """Whether the exchange published another previous close than this step gives, by more than its rounding to a fen can make. Without both prices nobody can tell."""
    return bool(pd.notna(close) and pd.notna(published) and abs(close / step - published) > MOVED + 1e-6)


def open_steps(s: str, steps: pd.DataFrame, days: Mapping[pd.Timestamp, Mapping], terms: pd.DataFrame, settled: Sequence[pd.Timestamp]) -> list[dict]:
    """What is still open of steps of the vendor that are there. ``steps``: the stock's factor rows; ``days``: the days to look at, each with the last close, the previous close that the exchange gave, and when it
    was first seen; ``terms``: of ``terms_of``. The errata settle a day. ``asked_next`` says how long it is asked for; it stays named until then.
    """
    have, vendors, out = _real(steps_in(steps)), set(steps.loc[~steps["source"].isin([EXCHANGE, ERRATA, NOTICES]), "effective_date"]), []
    for e, seen in sorted(days.items()):
        if e not in have.index or e not in vendors or e in settled:
            continue
        close, published = float(seen["close_before"]), float(seen["reference_price"])
        row = {"symbol": s, "ex_date": e, "close_before": close, "reference_price": published, "vendor": float(have[e]), "exchange": close / published if published > 0 else np.nan, "first_seen": seen["first_seen"]}
        if other_size(have[e], close, published):
            out.append(row | {"why": SIZE})
        if not ((s, e) in terms.index and terms.loc[(s, e)].gt(0).any()):
            out.append(row | {"why": NO_TERMS})
    return out


def _changed(theirs: pd.Series, have: pd.Series, own: pd.DataFrame, more: Sequence[pd.Timestamp], settled: Sequence[pd.Timestamp], beside: Sequence[pd.Timestamp], disputed: Mapping[pd.Timestamp, float] = MappingProxyType({})) -> list[str]:
    """Third supplement, point (3): the earlier steps of the page that are not those that were stored from it. ``more``: steps that it shows besides; ``settled``: ex-days in the errata, ``beside``: the sessions next to them;
    ``disputed``: days whose size was not the exchange's, with the exchange's: that the vendor mends it is what we wait for."""
    vendors = _real(have[have.index.isin(own.loc[~own["source"].isin([EXCHANGE, ERRATA, NOTICES]), "effective_date"])])
    out = [f"{d.date()} is new" for d in more if d not in settled and d not in beside]
    out += [f"{d.date()} is gone" for d in vendors.index if d not in _real(theirs).index and d not in settled and d not in beside]
    there = have[have.index.isin(own.loc[~own["source"].isin([EXCHANGE, ERRATA, NOTICES]), "effective_date"]) & have.index.isin(_real(theirs).index)]
    return out + [f"{d.date()} has another size" for d, x in there.items() if off_by(theirs[d], x) > OTHER_SIZE and d not in settled and not (d in disputed and off_by(theirs[d], disputed[d]) < SIZE_MENDED)]


def steps_of_tonight(before: Before, pages: pd.DataFrame, unread: Mapping[str, str], given: pd.DataFrame, pair: pd.DataFrame, asked: Sequence[str], records: pd.DataFrame, incomplete: str,
                     day: pd.Timestamp, sessions: pd.DatetimeIndex, captured: str, read: str, settled: pd.DataFrame | None = None) -> Steps:
    """Rule (7): the steps of the pages on the level of the panel, and what is done with the ex-days for which the vendor has none.

    ``unread``: why the page of a stock was not read; ``given``: the steps that no vendor has, with the origin of their rows: all of the errata, and those of tonight from a company's own notices;
    ``records``: the dividend table of the evening with every ex-day of these stocks, ``incomplete``: why it is not complete; ``captured``, ``read``: when the exchange's prices and the pages were read;
    ``settled``: the stocks and ex-days of the whole errata, also those of the study.
    """
    price, terms = pair.set_index("symbol"), terms_of(records)
    made, rows, since, notes = [], [], {}, {"page not joined": {}, "the vendor has the step on another day": {}, "the vendor has another step on a neighbouring day": {}, "vendor and exchange": [], "far": {}}
    disputed = {s: dict(zip(one["ex_date"], one["exchange"])) for s, one in before.again[before.again["why"].eq(SIZE)].groupby("symbol")}
    looked_at = [before.again[before.again["why"].isin([SIZE, NO_TERMS])], before.ex_days[before.ex_days["treated"].ne(KNOWN)]]
    looked_at = pd.concat([x[["symbol", "ex_date", "close_before", "reference_price", "first_seen"]] for x in looked_at if len(x)] or [nothing_open()]).drop_duplicates(["symbol", "ex_date"])
    days, left = {s: one.set_index("ex_date").to_dict("index") for s, one in looked_at.groupby("symbol")}, []
    tomorrow = [*sessions[sessions > day][:1], day][0]
    parts = {name: dict(tuple(frame.groupby("symbol"))) for name, frame in (("own", before.factors[before.factors["effective_date"] <= before.session]), ("page", pages[pages["effective_date"] <= tomorrow] if len(pages) else pages),
                                                                            ("given", given[given["effective_date"] <= day]), ("ex", before.ex_days[before.ex_days["treated"].ne(KNOWN)])) if len(frame)}
    none = before.factors.iloc[:0]
    in_table, in_errata = ({} if frame is None or not len(frame) else frame.groupby("symbol")["ex_date"].agg(set).to_dict() for frame in (records, settled))
    for s in asked:
        own, page, mine, ex = (parts.get(name, {}).get(s, empty) for name, empty in (("own", none), ("page", none), ("given", given.iloc[:0]), ("ex", before.ex_days.iloc[:0])))
        new, ex, first = _one_stock(s, own, page, unread.get(s, ""), mine, ex, price.loc[s], terms.loc[(s, day)] if (s, day) in terms.index else None, incomplete, before.session, day, sessions, captured, read, notes, in_table.get(s, ()), in_errata.get(s, ()), disputed.get(s, {}))
        made += new
        if first is not None:
            since[s] = first
        now = pd.DataFrame([*own[own["effective_date"] < (first if first is not None else day)].to_dict("records"), *new], columns=list(none))
        tonights = {"close_before": price.at[s, "close"], "reference_price": price.at[s, "prev_close"], "first_seen": day}
        still = open_steps(s, now, {day: tonights} | days.get(s, {}), terms, in_errata.get(s, ()))
        for one in (x for x in still if x["why"] == SIZE and too_far(x["vendor"], x["exchange"])):
            had = next((row for row in ex if row["ex_date"] == one["ex_date"]), {c: one.get(c) for c in EX_COLUMNS} | {"step_exchange": one["exchange"], "retrieved_at": read})
            ex = [row for row in ex if row["ex_date"] != one["ex_date"]] + [had | {"treated": UNRESOLVED, "reason": "; ".join([_apart(one["vendor"], one["exchange"]), *([notes["page not joined"][s]] if s in notes["page not joined"] else [])])}]
        still += [{c: row[c] for c in ("symbol", "ex_date", "close_before", "reference_price", "first_seen")} | {"vendor": notes["far"][s, row["ex_date"]], "exchange": row["step_exchange"], "why": SIZE} for row in ex if (s, row["ex_date"]) in notes["far"]]
        left += still
        rows += ex
    settled = before.ex_days[~before.ex_days["symbol"].isin(asked) | before.ex_days["treated"].eq(KNOWN)]
    table = pd.concat([x for x in (settled, pd.DataFrame(rows, columns=EX_COLUMNS)) if len(x)] or [no_ex_days()], ignore_index=True)
    table = table.drop_duplicates(["symbol", "ex_date"], keep="last").astype(no_ex_days().dtypes.to_dict()).sort_values(["ex_date", "symbol"], kind="mergesort").reset_index(drop=True)
    left += before.again[before.again["why"].isin([SIZE, NO_TERMS]) & ~before.again["symbol"].isin(asked)].to_dict("records")
    known = pd.Series(day, index=pd.Index(pair["symbol"]), dtype="datetime64[ns]")
    for s, first in table[table["treated"].eq(UNRESOLVED)].groupby("symbol")["ex_date"].min().items():
        known[known.index == s] = sessions[sessions < first][-1]
    notes.pop("far")
    apart = np.array(notes.pop("vendor and exchange"))
    notes["steps against the exchange's price"] = {"compared": len(apart), "largest relative difference": float(apart.max()) if len(apart) else None, "over one in a thousand": int((apart > 1e-3).sum())}
    return Steps(pd.DataFrame(made, columns=list(none)).astype(none.dtypes.to_dict()) if made else none, known, table, since, notes, _table(left, nothing_open()))


def _apart(vendor: float, exchange: float) -> str:
    return f"the vendor's step is {abs(vendor / exchange - 1):.2%} away from the exchange's"


def _one_stock(s: str, own: pd.DataFrame, page: pd.DataFrame, unread: str, given: pd.DataFrame, ex: pd.DataFrame, here: pd.Series, terms: pd.Series | None, incomplete: str, previous: pd.Timestamp, day: pd.Timestamp,
               sessions: pd.DatetimeIndex, captured: str, read: str, notes: dict, in_table: Sequence[pd.Timestamp] = (), settled: Sequence[pd.Timestamp] = (), disputed: Mapping[pd.Timestamp, float] = MappingProxyType({})) -> tuple[list[dict], list[dict], pd.Timestamp | None]:
    """(the rows of the factor table that are new or others now, the stock's ex-days that are not settled, the day of the first stored step that is wrong now).

    The page is joined to our steps before the first ex-day that is still open, so that the vendor's step takes the place of a stand-in and everything behind it comes out on the right level.
    ``page``: up to the session after ``day``; ``in_table``: the stock's ex-days in the dividend table; ``settled``: those in the errata;
    ``disputed``: earlier days on which the vendor's step was not the exchange's, with the exchange's: a step that is near it now counts.
    """
    own, page = own.sort_values("effective_date", kind="mergesort"), page.sort_values("effective_date", kind="mergesort")
    have, standing = steps_in(own), set(own.loc[own["source"].eq(EXCHANGE), "effective_date"])

    def beside(d: pd.Timestamp) -> list[pd.Timestamp]:
        return [*sessions[sessions < d][-1:], *sessions[sessions > d][:1]]

    # what happened tonight, by the exchange's price and the dividend table
    told = terms is not None                                                      # the vendor knows some ex-days of Beijing before it knows their terms: they are there with nothing
    cash, new = (float(terms["cash"]), float(terms["new"])) if told else (np.nan, np.nan)
    step, by_terms, no = stand_in(float(here["close"]), float(here["prev_close"]), (cash, new) if told else None, incomplete)
    unmoved = not here["moved"] and pd.notna(here["prev_close"])

    # third supplement, point (2): a step that the page shows on a day on which the exchange had none
    if "quality_status" in own:                                                   # steps that are on the exchange's day already
        was = {pd.Timestamp(x.removeprefix(DATED)): d for d, x in zip(own["effective_date"], own["quality_status"]) if str(x).startswith(DATED)}
        page = _dated(page, {d: e for d, e in was.items() if d in set(page["effective_date"]) and e not in set(page["effective_date"])})
    shown, rows_open = _real(steps_in(page)), {row["ex_date"]: row for row in ex.to_dict("records")}
    far = {e: float(shown[e]) for e in standing if e in shown.index and e not in settled and too_far(shown[e], have[e])}          # the stand-in stays where the vendor's step is too far from it
    marks = [e for e, row in rows_open.items() if pd.isna(row["cash_per_share"]) and pd.isna(row["step_exchange"]) and row["treated"] == UNRESOLVED]          # no ex-day, but the evening from which on the page was not clear
    loose = [d for d, x in shown.items() if d <= day and d not in have.index and d not in settled
             and not (_agrees(x, rows_open[d]["close_before"], rows_open[d]["reference_price"]) and d not in marks if d in rows_open else d == day and _agrees(x, here["close"], here["prev_close"]))]
    waiting = {e: float(have[e]) if e in standing else None for e in rows_open if e not in marks}
    if here["moved"] or (told and pd.notna(here["close"])):
        waiting[day] = None if no or unmoved else step
    dated, other = {}, {}
    for e, size in sorted(waiting.items()):
        if (e in shown.index and e not in loose) or e in settled or unread:
            continue
        near = [d for d in beside(e) if d in loose or (d > day and d in shown.index)]
        fit = [d for d in near if size is not None and off_by(shown[d], size) < NEAR and d not in in_table and not incomplete]
        if len(fit) == 1:
            dated[fit[0]] = e
            loose = [d for d in loose if d != fit[0]]
        elif seen := [d for d in near if d <= day]:
            other[e] = f"the vendor shows a step of {' and '.join(str(d.date()) for d in seen)}, {'which is not the same' if size is not None else 'and there is no stand-in to compare it with'}"
    page = _dated(page, dated)
    page = page[page["effective_date"] <= day]
    theirs, apart = steps_in(page), {d for e in other for d in beside(e)}
    notes["the vendor has the step on another day"] |= {f"{s} {e.date()}": str(d.date()) for d, e in dated.items()}
    notes["the vendor has another step on a neighbouring day"] |= {f"{s} {e.date()}": x for e, x in other.items()}
    beside_settled = {x for d in settled for x in beside(d)}
    unclear = [d for d in loose if d not in apart and d not in beside_settled and d in (day, *marks)]
    changed = [] if unread else _changed(theirs, have, own, [d for d in loose if d not in apart and d not in unclear], settled, beside_settled, disputed)

    fixed = given[given["source"].eq(ERRATA)]
    over = fixed["over"].eq(True) if "over" in fixed else pd.Series(False, index=fixed.index)
    added = fixed.loc[~fixed["effective_date"].isin(own.loc[own["source"].eq(ERRATA), "effective_date"]), "effective_date"]
    wanting = [d for d in [*ex["ex_date"], *added, *disputed] if d <= previous]
    join = sessions[sessions < min(wanting)][-1] if wanting else previous
    why = unread or _no_level(page, own, join) or (f"the page is not what was stored: {', '.join(changed)}" if changed else "")
    fixed = fixed[over | ~fixed["effective_date"].isin(own.loc[~own["source"].isin([EXCHANGE, ERRATA]), "effective_date"]) & (bool(why) | ~fixed["effective_date"].isin(_real(theirs).index))]
    given = pd.concat([given[given["source"].eq(NOTICES)], fixed]) if page.empty else fixed
    theirs = theirs[(theirs.index > join) & ~theirs.index.isin(loose) & ~theirs.index.isin(list(far))]
    shown = _real(theirs)
    stands = {d: float(have[d]) for d in standing if d > join and d not in shown.index}
    origin = {row["effective_date"]: row for frame in (own, page.iloc[:0] if why else page, own[own["effective_date"].isin(stands)], given) for row in frame.to_dict("records")}
    if why:                                                                       # what is stored stays
        notes["page not joined"][s] = why
        chain = have[have.index > join].to_dict()
    else:
        chain = theirs.to_dict() | {d: x for d, x in have.items() if d > join and origin[d]["source"] in (ERRATA, NOTICES) and d not in shown.index} | stands
    chain |= {d: x for d, x, source in zip(given["effective_date"], given["step"], given["source"]) if not why or source == ERRATA}
    chain = {d: x for d, x in chain.items() if d > join}

    rows, mine = [], set(fixed["effective_date"])
    for row in ex.to_dict("records"):
        e, waited = row["ex_date"], int(((sessions > row["ex_date"]) & (sessions <= day)).sum())
        if not unread:
            row["retrieved_at"] = read
        if e in far:
            row |= {"treated": UNRESOLVED, "reason": f"{_apart(far[e], have[e])}, and the stand-in stays"}
        elif e in mine or (not why and e in shown.index):
            row |= {"treated": KNOWN, "reason": f"{ERRATA if e in mine else 'the vendor'} has the step since {day.date()}, before that: {row['treated']}"}
        elif e in marks:
            if not why and not unclear:
                row |= {"treated": KNOWN, "reason": f"the page is what was stored, or the errata say why not, since {day.date()}"}
        elif not why and e in other:
            row |= {"treated": UNRESOLVED, "reason": other[e]}
        elif not why:
            if row["treated"] == UNRESOLVED and (e in standing or pd.notna(row["cash_per_share"]) and abs(row["close_before"] - row["reference_price"]) < MOVED - 1e-9):          # nothing stands against it any more
                row |= {"treated": STAND_IN if e in standing else UNMOVED, "reason": "the vendor shows no step yet"}
            if waited >= SESSIONS_TO_ANSWER:
                row["treated"] = {STAND_IN: STAND_IN_KEPT, UNRESOLVED: NO_CHANGE}.get(row["treated"], row["treated"])
        rows.append(row)

    shows = day in chain and abs(chain[day] - 1) > 1e-9
    tonight = {"symbol": s, "ex_date": day, "close_before": float(here["close"]), "reference_price": float(here["prev_close"]), "step_exchange": step, "step_terms": by_terms, "cash_per_share": cash, "new_shares_per_share": new,
               "first_seen": day, "retrieved_at": read}
    if shows and here["moved"]:
        notes["vendor and exchange"].append(abs(here["close"] / here["prev_close"] / chain[day] - 1))
    if shows and day in dated.values():
        rows.append(tonight | {"treated": KNOWN, "reason": f"the vendor has the step on {next(d for d, e in dated.items() if e == day).date()}"})
    if not shows and (here["moved"] or (told and pd.notna(here["close"]))):
        no = f"announced, and the previous close moved by less than {MOVED} yuan" if unmoved else why or no
        rows.append(tonight | {"treated": UNRESOLVED if day in other else UNMOVED if unmoved else UNRESOLVED if no else STAND_IN, "reason": other.get(day) or no or "the vendor shows no step yet"})
        if not no:
            chain[day] = step
            origin[day] = {"symbol": s, "effective_date": day, "adjustment_method": "hfq", "source": EXCHANGE, "source_endpoint": PROVIDER, "retrieved_at": captured, "available_at": str(day.date()), "quality_status": "STAND_IN"}
    if (changed or unclear) and not any(row["treated"] == UNRESOLVED for row in rows):
        reason = why or f"the vendor shows a step of {', '.join(str(d.date()) for d in unclear)}, and the exchange's previous close did not move"
        rows = [row for row in rows if row["ex_date"] != day] + [next((row for row in rows if row["ex_date"] == day), tonight | {"step_exchange": np.nan, "step_terms": np.nan}) | {"treated": UNRESOLVED, "reason": reason}]

    notes["far"] |= {(s, e): x for e, x in far.items()}
    at_join = own.loc[own["effective_date"] <= join, "hfq_factor"]
    level, made = float(at_join.iloc[-1]) if len(at_join) else 1.0, []
    for d in sorted(chain):
        level *= chain[d]
        made.append({k: v for k, v in origin[d].items() if k != "step"} | {"hfq_factor": level})
    old = own[own["effective_date"] > join].set_index("effective_date")["hfq_factor"]
    now = pd.Series({row["effective_date"]: row["hfq_factor"] for row in made if row["effective_date"] <= previous}, dtype=float)
    days = pd.DatetimeIndex(old.index).union(pd.DatetimeIndex(now.index))
    wrong = days[~np.isclose(old.reindex(days).to_numpy(float), now.reindex(days).to_numpy(float), rtol=1e-9, atol=0)]
    replaced = [d for d, source in zip(own["effective_date"], own["source"]) if d in chain and source != origin[d]["source"] and {source, origin[d]["source"]} & {EXCHANGE, ERRATA}]          # another origin, also where the step is the same
    first = min([*wrong, *replaced], default=None)
    return [row for row in made if row["effective_date"] >= (first if first is not None else day)], rows, first


def states_of_tonight(evidence: pd.DataFrame, day: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Halts, risk warnings and delisting periods of one day, as spells of one day. What the capture does not say (an empty risk warning, a stock without a row) stays unknown."""
    tomorrow = day + pd.Timedelta(days=1)
    halted = evidence[evidence["trading_status"].eq("HALTED")]
    said = evidence[evidence["risk_warning"].notna()]
    leaving = evidence[evidence["delisting_period"].eq(True)]
    return {"halts": pd.DataFrame({"symbol": halted["symbol"], "effective_start": day, "effective_end": day, "suspension_reason": "", "evidence": PROVIDER}).reset_index(drop=True),
            "st": pd.DataFrame({"symbol": said["symbol"], "effective_start": day, "effective_end": tomorrow, "state": np.where(said["risk_warning"].astype(bool), "TRUE", "FALSE"), "source": PROVIDER}).reset_index(drop=True),
            "delisting_periods": pd.DataFrame({"symbol": leaving["symbol"], "effective_start": day, "effective_end": tomorrow, "state": "TRUE", "source": PROVIDER}).reset_index(drop=True)}


def leaving_days(stocks: pd.DataFrame, before: pd.DataFrame, previous: pd.Timestamp, day: pd.Timestamp) -> tuple[pd.DataFrame, list[str]]:
    """(the stocks that can have a row tonight, those whose delisting was learned late).

    A stock is written off on the first session after its delisting. One whose delisting lies further back and which the session before still carried is written off tonight.
    """
    gone = stocks["delisting_date"]
    held = stocks["symbol"].isin(before.loc[~before["delisting_writeoff"], "symbol"])
    late = held & (gone < previous)
    dates = gone.mask(late, previous)
    keep = (dates.isna() | (dates >= previous)) & (stocks["listing_date"] <= day)
    written_off = stocks["symbol"].isin(before.loc[before["delisting_writeoff"], "symbol"])
    return stocks.assign(delisting_date=dates)[keep & ~written_off].reset_index(drop=True), sorted(stocks.loc[late, "symbol"])


def shares_on(table: pd.DataFrame, day: pd.Timestamp, column: str) -> pd.Series:
    """``share_capital.shares_asof`` for one evening: of the records public by then the one with the latest effective day."""
    known = table[table["quality_status"].eq(RETRY_OK) & (table[column] > 0) & (table["available_at"] <= day + LATEST)]
    return known.sort_values(["effective_date", "available_at", "notice_date"], kind="mergesort").groupby("symbol")[column].last().astype(float)


def share_differences(table: pd.DataFrame, evidence: pd.DataFrame, day: pd.Timestamp) -> dict[str, list[float]]:
    """The stocks to ask for, each with [total of the capture, listed of the capture, total of the table, listed of the table]. Nothing is remembered: the source often has a change days late, so it is asked
    on every evening while the numbers differ."""
    names = pd.Index(evidence["symbol"])
    frame = pd.DataFrame({"total": evidence["total_shares"].to_numpy(float), "listed": evidence["float_shares"].to_numpy(float),
                          **{f"{c} here": shares_on(table, day, column).reindex(names).to_numpy() for c, column in (("total", "total_shares"), ("listed", "listed_a_shares"))}}, index=names)
    other = np.zeros(len(frame), dtype=bool)
    for c in ("total", "listed"):
        other |= (frame[c].notna() & ~((frame[c] - frame[f"{c} here"]).abs() <= SHARES_ROUNDED)).to_numpy()
    return {str(s): [None if pd.isna(x) else float(x) for x in row] for s, row in sorted(zip(frame.index[other], frame[other].to_numpy()), key=lambda one: one[0])}


__all__ = ["AGAIN_COLUMNS", "Before", "ERRATA", "EXCHANGE", "EX_COLUMNS", "FIRST_BAR", "KEYS", "KNOWN", "LATEST", "MARKET_OPENS", "NOTICES", "NO_CHANGE", "NO_STEP", "NO_TERMS", "OTHER_SHARES", "OWN", "PROVIDER", "Reading", "SIZE", "STAND_IN", "STAND_IN_KEPT", "STANDS", "Steps", "UNMOVED", "UNRESOLVED", "after", "asked_again", "asked_next", "closed_otherwise", "codes_in", "compare", "conform", "days_read", "industry_after", "known_stocks", "lacking", "last_prices", "leaving_days", "master_after", "moments", "new_stock",
           "night_bars", "no_ex_days", "no_longer_there", "not_published", "nothing_lost", "nothing_open", "off_by", "open_steps", "other_rows", "other_terms", "published_during_a_halt", "read_twice", "references", "renewed", "share_differences", "shares_on", "stand_in", "states_of_tonight", "steps_of_tonight", "to_ask", "too_far", "too_many", "unknown_states", "without", "without_a_day"]
