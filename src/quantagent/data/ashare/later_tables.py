"""What goes on with a registered table after its last day: the rows of a later source, and those of one evening.

Everything here works on frames and asks nobody. ``scripts/hybrid_later_tables.py`` reads the sources, asks the vendors and
writes the files. A row that the builder of the registered table would not write is not written here either: it is counted.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa

from quantagent.data.ashare import forward_execution as forward
from quantagent.data.ashare.http import RETRY_OK
from quantagent.data.ashare.symbols import identify
from quantagent.market_rules.ashare import half_up_cents

KEYS = ["symbol", "trade_date"]
#: steps and dividends that no page of the vendor has; the name stands as the source of the row
ERRATA = "factor_errata.csv"
#: 22:00 in Beijing: what was published later does not count for the list of an evening
LATEST = pd.Timedelta(hours=22)
PROVIDER = "tencent_eod_snapshot"
#: 15:30 in Beijing: from then on the closing prices are final
CLOSED = pd.Timedelta(hours=15, minutes=30)
#: rule (5) of the supplement to ALPHA_C37, section 12: how far back the rows that were stored must still be there, and how many may be gone when two readings of one evening agree
LOOK_BACK, MAY_BE_GONE = pd.Timedelta(days=70), 3
#: shares of the closing capture and of the table that differ by less are the same number, rounded
SHARES_ROUNDED = 0.5


# -- what a source gave ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Reading:
    """What a source answered. ``why``: what makes the fetch incomplete, empty for a complete one. ``gone``: rows that were stored before and that the source no longer has, by name."""
    frame: pd.DataFrame
    why: str = ""
    gone: tuple[str, ...] = ()


def no_longer_there(stored: pd.DataFrame, now: pd.DataFrame, keys: Sequence[str], when: str, day: pd.Timestamp) -> list[str]:
    """The names of the rows of the last 70 days that were stored before and are not in ``now``."""
    at = pd.to_datetime(stored[when])
    due = stored.loc[(at > day - LOOK_BACK) & (at <= day), list(keys)].drop_duplicates()
    left = due[~pd.MultiIndex.from_frame(due).isin(pd.MultiIndex.from_frame(now[list(keys)]))] if len(due) and len(now) else due
    return sorted(" ".join(str(x.date()) if isinstance(x, pd.Timestamp) else str(x) for x in row) for row in left.itertuples(index=False))


def read_twice(first: pd.DataFrame, again: Callable[[list[str]], pd.DataFrame], stored: pd.DataFrame, keys: Sequence[str], when: str, day: pd.Timestamp) -> Reading:
    """A reading held against what was stored before, by stock, kind and day, never by the number of a notice.

    Rows that are missing are asked for once more (``again``: the whole answer, given the missing names). Up to three that both readings lack are gone: the source counts as it is now, and they are named.
    """
    gone = no_longer_there(stored, first, keys, when, day)
    if not gone:
        return Reading(first)
    second = again(gone)
    still = no_longer_there(stored, second, keys, when, day)
    if not still:
        return Reading(second)
    if still != gone:
        return Reading(second, f"two readings lack other rows, {len(gone)} and {len(still)}", tuple(still))
    return Reading(second, f"{len(still)} rows of the last 70 days are gone" if len(still) > MAY_BE_GONE else "", tuple(still))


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


def master_after(registered: pd.DataFrame, listed: pd.DataFrame, delisted: pd.Series, end: pd.Timestamp, to: pd.Timestamp, first_bar: pd.Series) -> tuple[pd.DataFrame, dict]:
    """(rows of the stocks listed after ``end`` and of the older ones that were delisted since, what could not be dated).

    ``listed``: symbol, name, listing_date, source, read_at of the newest list. ``delisted``: day by stock, from the exchanges' registers.
    ``first_bar``: first session with a bar by stock; it dates a listing only where no list does. A code without either, which is an old number of
    a company or a stock to come, is no stock.
    """
    master = known_stocks(registered, to)
    days = pd.to_datetime(delisted).groupby(level=0).max()
    days = days[days <= to]
    master["delisting_date"] = master["symbol"].map(days).fillna(master["delisting_date"])
    changed = master["delisting_date"].notna()
    master.loc[changed, "status"] = "delisted"
    rows = [master[(master["listing_date"] > end) & (master["listing_date"] <= to) | (master["delisting_date"] > end)]]
    new, guessed, old = [], [], []
    for one in listed[~listed["symbol"].isin(registered["symbol"])].itertuples():
        bar, day = first_bar.get(one.symbol, pd.NaT), one.listing_date
        if pd.isna(bar) or bar > to:                                                                             # no bar yet: nothing to hold
            continue
        if pd.isna(day):
            day = bar
            guessed.append(one.symbol)
        if day <= end:
            old.append(one.symbol)
            continue
        new.append(new_stock(one.symbol, day, registered.columns, name=one.name, origin="tickflow_live", source=one.source, read=one.read_at) | (
            {"delisting_date": days[one.symbol], "status": "delisted"} if one.symbol in days.index else {}))
    if new:
        rows.append(pd.DataFrame(new, columns=registered.columns).astype({c: registered[c].dtype for c in registered.columns if c not in ("bse_legacy_code", "current_st")}))
    out = pd.concat([r for r in rows if len(r)], ignore_index=True) if any(map(len, rows)) else registered.iloc[:0]
    unknown = sorted(set(first_bar.index[first_bar <= to]) - set(registered["symbol"]) - set(out["symbol"]))
    return out, {"listed on the day of their first bar": sorted(guessed), "listed before the end and not in the registered file": sorted(old), "bars without a stock": unknown}


# -- an evening -------------------------------------------------------------------------------------------

#: the small table of the ex-days that are not simply the vendor's, as the evening's program reads it
EX_COLUMNS = ["symbol", "ex_date", "treated", "close_before", "reference_price", "step_exchange", "step_terms", "cash_per_share", "new_shares_per_share", "reason", "first_seen", "retrieved_at"]


def no_ex_days() -> pd.DataFrame:
    kinds = {"ex_date": "datetime64[ns]", "first_seen": "datetime64[ns]", **dict.fromkeys(EX_COLUMNS[3:9], float)}
    return pd.DataFrame({c: pd.Series(dtype=kinds.get(c, object)) for c in EX_COLUMNS})


@dataclass(frozen=True)
class Before:
    """What was there on the evening before. ``rows``: the panel rows of the session before; ``master``: every stock known by then, its delisting only where it was over;
    ``factors``: steps on the level of the panel; ``open``: stocks of which an earlier ex-day is still unknown, with that day."""
    session: pd.Timestamp
    rows: pd.DataFrame
    master: pd.DataFrame
    factors: pd.DataFrame
    dividends: pd.DataFrame
    open: Mapping[str, str]


def night_bars(bars: pd.DataFrame, evidence: pd.DataFrame, day: pd.Timestamp, until: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bars, evidence) of the capture, of A shares only; refuses one of another day, one that was not made between 15:30 and ``until``, and a stock with a bar that the evidence does not call traded."""
    a_share = {s: identify(s).security_type == "A_share" for s in {*bars["symbol"], *evidence["symbol"]}}
    bars, evidence = (f[f["symbol"].map(a_share)].reset_index(drop=True) for f in (bars, evidence))
    for what, frame in (("bars", bars), ("evidence", evidence)):
        if not len(frame) or frame["trade_date"].ne(day).any() or frame["symbol"].duplicated().any():
            raise ValueError(f"the {what} of the capture are not one row per stock of {day.date()}")
        if not moments(frame["available_at"]).between(day + CLOSED, until).all():
            raise ValueError(f"the capture of {day.date()} was not made between 15:30 and {until}: it does not count for the list of that evening")
    if other := sorted(set(evidence.loc[evidence["trading_status"].eq("TRADED"), "symbol"]) ^ set(bars["symbol"])):
        raise ValueError(f"traded in the evidence and not in the bars, or the other way round: {other[:5]}")
    return bars, evidence


def references(before: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    """One row for every stock of the evidence: close of the session before (none on a first day), prev_close as the exchange gives it tonight, moved: the two are not the same price."""
    old = before.loc[~before["delisting_writeoff"], ["symbol", "close"]]
    pair = evidence[["symbol", "prev_close"]].merge(old, on="symbol", how="left")
    return pair.assign(moved=pair["close"].notna() & (half_up_cents(pair["close"].to_numpy(float)) != half_up_cents(pair["prev_close"].to_numpy(float))))


def to_ask(pair: pd.DataFrame, records: pd.DataFrame, still_open: Mapping[str, str], previous: pd.Timestamp, day: pd.Timestamp) -> dict[str, list[str]]:
    """The stocks whose pages are read tonight, by the reason. ``records``: distributions that were announced before: a small one may not move the previous close by a fen."""
    announced = records.loc[records["ex_date"].gt(previous) & records["ex_date"].le(day), "symbol"]
    return {"the previous close moved": sorted(pair.loc[pair["moved"], "symbol"]), "first session": sorted(pair.loc[pair["close"].isna(), "symbol"]), "announced for today": sorted(set(announced)), "open since an earlier day": sorted(still_open)}


def steps_of_tonight(before: Before, pages: pd.DataFrame, pair: pd.DataFrame, asked: Sequence[str], day: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series, dict]:
    """(steps of the pages since the session before, on the level of the panel; the day up to which each stock's distributions are known; the stocks that stay open).

    A page that was read and has no step although the exchange moved the previous close says nothing: the stock is known up to the session before. A step of an earlier day
    that comes only now is not written over the rows of that day: the stock stays open until the evenings since are made again.
    """
    mine = before.factors[before.factors["symbol"].isin(asked) & (before.factors["effective_date"] <= before.session)]
    chain, moved, doubtful = forward.continue_factors(mine, pages[pages["effective_date"] <= day], before.session)
    late = chain[(chain["effective_date"] > before.session) & chain["symbol"].isin(pages["symbol"])]
    level = mine.sort_values("effective_date", kind="mergesort").groupby("symbol")["hfq_factor"].last()
    steps = late[~np.isclose(late["hfq_factor"], late["symbol"].map(level).astype(float).fillna(1.0), rtol=1e-9, atol=0)]
    needs = set(pair.loc[pair["moved"], "symbol"])
    open_now = {s: "the vendor's page has no step" for s in sorted(needs - set(steps["symbol"]))}
    open_now |= {s: str(why) for s, why in doubtful.items() if s in needs or s in before.open}
    open_now |= {s: f"open since {since}" for s, since in before.open.items()}
    known = pd.Series(day, index=pd.Index(pair["symbol"]), dtype="datetime64[ns]")
    known[known.index.isin(list(open_now))] = before.session
    price = pair.set_index("symbol")
    ratio = (price["close"] / price["prev_close"]).reindex(steps["symbol"]).to_numpy(float)
    step = (steps["hfq_factor"] / steps["symbol"].map(level).astype(float).fillna(1.0)).to_numpy(float)
    apart = np.abs(ratio / step - 1)[np.isfinite(ratio) & steps["effective_date"].eq(day).to_numpy()]
    return late.reset_index(drop=True), known, {"open": open_now, "steps against the exchange's price": {"compared": len(apart), "largest relative difference": float(apart.max()) if len(apart) else None,
                                                                                                          "over one in a thousand": int((apart > 1e-3).sum())}, "level of the vendor moved": {str(s): float(v) for s, v in moved.items()},
                                                 "page not joined": {str(s): str(why) for s, why in doubtful.items() if s not in open_now}}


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


def share_questions(table: pd.DataFrame, evidence: pd.DataFrame, day: pd.Timestamp, answered: Mapping[str, Sequence[float]]) -> tuple[list[str], dict[str, list[float]]]:
    """(stocks to ask for, every difference as [total of the capture, listed of the capture, total of the table, listed of the table]).

    ``answered``: differences of the evening before that the source did not remove; while the capture says the same, it is not asked again.
    """
    names = pd.Index(evidence["symbol"])
    frame = pd.DataFrame({"total": evidence["total_shares"].to_numpy(float), "listed": evidence["float_shares"].to_numpy(float),
                          **{f"{c} here": shares_on(table, day, column).reindex(names).to_numpy() for c, column in (("total", "total_shares"), ("listed", "listed_a_shares"))}}, index=names)
    other = np.zeros(len(frame), dtype=bool)
    for c in ("total", "listed"):
        other |= (frame[c].notna() & ~((frame[c] - frame[f"{c} here"]).abs() <= SHARES_ROUNDED)).to_numpy()
    found = {str(s): [None if pd.isna(x) else float(x) for x in row] for s, row in zip(frame.index[other], frame[other].to_numpy())}
    return sorted(s for s, row in found.items() if list(answered.get(s, [None, None]))[:2] != row[:2]), found


__all__ = ["Before", "ERRATA", "EX_COLUMNS", "KEYS", "LATEST", "PROVIDER", "Reading", "after", "closed_otherwise", "compare", "conform", "industry_after", "known_stocks", "leaving_days", "master_after", "moments", "new_stock",
           "night_bars", "no_ex_days", "no_longer_there", "read_twice", "references", "share_questions", "shares_on", "states_of_tonight", "steps_of_tonight", "to_ask", "without"]
