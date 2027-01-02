"""Dated capital-flow and trading-event tables, delisted stocks included.

=============  ==============================================================  =========================
table          one row                                                         public (Beijing time)
=============  ==============================================================  =========================
margin         one stock's margin loans and short sales of one session         next session, 09:00
block_trades   one block trade: price, size, buying and selling seat           same day, 21:00
unusual        one stock on the exchanges' daily list of unusual trading       same day, 21:00
institutions   what institutional seats bought and sold of a listed stock      same day, 21:00
holders        one purchase or sale by a large holder                          day of its notice, 21:00
=============  ==============================================================  =========================

The hours are later than the exchanges publish. Source: the Eastmoney datacenter. It also serves what the
price did on the days after an event; ``columns`` names all that is ever requested, so those figures cannot
enter the store. Other tables of the same source are left out on purpose: shareholder counts, pledges and
executives' trades lack the stocks that were delisted since, northbound holdings lack all but the last quarter.
"""

from __future__ import annotations

import collections
import io
import itertools
import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quantagent.data.ashare.datacenter import ENDPOINT, DatacenterError, fetch_rows
from quantagent.data.ashare.http import RETRY_OK, HttpClient
from quantagent.data.ashare.symbols import SymbolError, canonical_symbol


@dataclass(frozen=True)
class Table:
    report: str
    date: str                          # vendor column that dates a row
    key: tuple[str, ...]               # vendor columns that identify a row of one answer
    columns: dict[str, str]            # vendor column -> stored column; the numbers are CNY and shares
    where: str = ""                    # restriction to A shares
    by_session: bool = False           # one session at a time instead of one month, and none may be empty
    scale: dict[str, float] = field(default_factory=dict)
    least: dict[str, int] = field(default_factory=dict)      # fewest rows of A shares on any day of the study, by exchange: fewer mean "not published"
    same: tuple[str, ...] = ()         # vendor columns by which a row is known again when it is read another day; default: ``key``
    gaps: tuple[str, ...] = ()         # sessions of which the vendor holds nothing; any other empty session is a failure


#: shares of borrowed stock returned: the vendor derives them, and they differ from Shanghai's own figure
_DROPPED = "short_repaid_shares_of_the_vendor"

TABLES: dict[str, Table] = {
    "margin": Table(
        "RPTA_WEB_RZRQ_GGMX", "DATE", ("SCODE",),
        {"SCODE": "symbol", "DATE": "trade_date", "RZYE": "loan_balance", "RZMRE": "loan_purchases",
         "RZCHE": "loan_repayments", "RQYE": "short_balance", "RQYL": "short_balance_shares",
         "RQMCL": "short_sales_shares", "RQCHL": _DROPPED},
        by_session=True,
        gaps=("2012-12-31", "2013-12-31", "2014-06-30", "2014-12-31", "2015-06-30", "2015-12-31", "2016-06-30", "2017-06-30",
              "2019-12-31", "2020-06-30", "2020-12-31", "2021-06-30")),        # asked twice on 2026-12-24
    "block_trades": Table(
        "RPT_DATA_BLOCKTRADE", "TRADE_DATE", ("TRADE_DATE", "SECURITY_CODE", "DAILY_RANK"),
        {"SECURITY_CODE": "symbol", "TRADE_DATE": "trade_date", "DAILY_RANK": "rank_of_day", "DEAL_PRICE": "price",
         "DEAL_VOLUME": "volume", "DEAL_AMT": "amount", "CLOSE_PRICE": "close", "BUYER_NAME": "buyer",
         "SELLER_NAME": "seller"},
        where='(SECURITY_TYPE_WEB="1")', least={"SH": 0, "SZ": 3},
        same=("SECURITY_CODE", "TRADE_DATE", "DEAL_PRICE", "DEAL_VOLUME", "DEAL_AMT", "BUYER_NAME", "SELLER_NAME")),      # DAILY_RANK is given anew
    "unusual": Table(
        "RPT_DAILYBILLBOARD_DETAILSNEW", "TRADE_DATE", ("TRADE_DATE", "SECURITY_CODE", "CHANGE_TYPE"),
        {"SECURITY_CODE": "symbol", "TRADE_DATE": "trade_date", "CHANGE_TYPE": "reason_code", "EXPLANATION": "reason",
         "BILLBOARD_BUY_AMT": "seats_bought", "BILLBOARD_SELL_AMT": "seats_sold", "ACCUM_AMOUNT": "amount"},
        where='(SECURITY_TYPE_CODE="058001001")', least={"SH": 7, "SZ": 17}),
    "institutions": Table(
        "RPT_ORGANIZATION_TRADE_DETAILS", "TRADE_DATE", ("TRADE_DATE", "SECURITY_CODE", "EXPLANATION"),
        {"SECURITY_CODE": "symbol", "TRADE_DATE": "trade_date", "EXPLANATION": "reason", "BUY_TIMES": "seats_buying",
         "SELL_TIMES": "seats_selling", "BUY_AMT": "bought", "SELL_AMT": "sold", "ACCUM_AMOUNT": "amount"}, least={"SH": 0, "SZ": 2}),
    "holders": Table(
        "RPT_SHARE_HOLDER_INCREASE", "NOTICE_DATE",
        ("NOTICE_DATE", "SECURITY_CODE", "HOLDER_NAME", "START_DATE", "END_DATE", "CHANGE_NUM"),
        {"SECURITY_CODE": "symbol", "NOTICE_DATE": "notice_date", "START_DATE": "first_trade", "END_DATE": "last_trade",
         "HOLDER_NAME": "holder", "DIRECTION": "direction", "CHANGE_NUM": "shares", "CHANGE_FREE_RATIO": "percent_of_float",
         "HOLD_RATIO": "percent_held_after", "MARKET": "way", "EITIME": "vendor_entry"},
        scale={"CHANGE_NUM": 1e4}, same=("SECURITY_CODE", "DIRECTION", "NOTICE_DATE")),      # company, kind and date
}
_TEXT = {"symbol", "reason_code", "reason", "buyer", "seller", "holder", "direction", "way"}
_DATES = {"trade_date", "notice_date", "first_trade", "last_trade", "vendor_entry"}
#: Shanghai's own file of a session and its columns, the only ones that are read
SHANGHAI_FILE = "https://www.sse.com.cn/market/dealingdata/overview/margin/a/rzrqjygk{day}.xls"
SHANGHAI_COLUMNS = {"标的证券代码": "symbol", "本日融资余额(元)": "loan_balance", "本日融资买入额(元)": "loan_purchases",
                    "本日融资偿还额(元)": "loan_repayments", "本日融券余量": "short_balance_shares", "本日融券卖出量": "short_sales_shares"}


def windows(table: Table, sessions: pd.DatetimeIndex, start: str, end: str) -> list[tuple[str, str]]:
    """What to ask for, one answer each. Of the sessions every fifth comes first: a part of them spans all years."""
    if table.by_session:
        days = [day for day in (f"{d.date()}" for d in sessions[(sessions >= start) & (sessions <= end)]) if day not in table.gaps]
        return [(day, day) for first in range(5) for day in days[first::5]]
    months = pd.period_range(start, end, freq="M")
    return [(max(f"{m.start_time.date()}", start), min(f"{m.end_time.date()}", end)) for m in months]


def fetch(client: HttpClient, table: Table, start: str, end: str, *, empty_ok: bool | None = None) -> list[dict[str, Any]]:
    """All rows dated ``start`` to ``end`` as the vendor serves them. A session of a table that has rows on every one may be
    empty only where ``empty_ok`` says so: on the evening of a day whose figures come the next morning."""
    dated = f"({table.date}='{start}')" if table.by_session else f"({table.date}>='{start}')({table.date}<='{end}')"
    rows = fetch_rows(client, table.report, table.columns, table.where + dated, table.key,
                      empty_ok=not table.by_session if empty_ok is None else empty_ok)
    if other := days_outside(table, rows, start, end):
        raise DatacenterError(f"{table.report} {start} to {end}: rows of other days, e.g. {other[0]}")
    return rows


def days_outside(table: Table, rows: list[dict[str, Any]], start: str, end: str) -> list[str]:
    """Days of ``rows`` that were not asked for."""
    return sorted({str(row[table.date])[:10] for row in rows if not start <= str(row[table.date])[:10] <= end})


def final_from(table: Table, end: str, sessions: pd.DatetimeIndex) -> pd.Timestamp:
    """When all rows dated up to ``end`` were public: the next day, of margin the next session at 09:00, in Beijing."""
    day = pd.Timestamp(end)
    at = sessions[sessions.searchsorted(day, side="right")] + pd.Timedelta(hours=9) if table.by_session else day + pd.Timedelta(days=1)
    return at.tz_localize("Asia/Shanghai")


def normalise(table: Table, rows: list[dict[str, Any]], sessions: pd.DatetimeIndex, retrieved_at: str) -> pd.DataFrame:
    """Vendor rows with our names and units, dated by when they were public."""
    frame = pd.DataFrame(rows, columns=list(table.columns))
    for name, factor in table.scale.items():
        frame[name] = pd.to_numeric(frame[name], errors="coerce") * factor
    frame = frame.rename(columns=table.columns).drop(columns=_DROPPED, errors="ignore")
    for name in frame:
        if name in _DATES:
            frame[name] = pd.to_datetime(frame[name].astype("string").str[:19], format="ISO8601", errors="coerce")
        elif name not in _TEXT:
            frame[name] = pd.to_numeric(frame[name], errors="coerce").astype(float)
    frame["symbol"] = frame["symbol"].map(_symbol)
    day = frame[table.columns[table.date]].dt.normalize()
    if table.by_session:
        after = sessions.searchsorted(day, side="right")
        following = pd.Series(sessions.append(pd.DatetimeIndex([pd.NaT]))[np.minimum(after, len(sessions))], index=frame.index)
        frame["available_at"] = following + pd.Timedelta(hours=9)
    else:
        frame["available_at"] = day + pd.Timedelta(hours=21)
    frame["source"] = "eastmoney"
    frame["source_endpoint"] = f"{ENDPOINT}#{table.report}"
    frame["retrieved_at"] = retrieved_at
    frame["quality_status"] = np.where(frame["symbol"].notna() & frame["available_at"].notna() & _consistent(frame),
                                       RETRY_OK, "UNUSABLE")
    return frame


def shanghai_rows(content: bytes) -> pd.DataFrame:
    """Shanghai's own margin rows of one session, with our names and units."""
    try:
        sheet = pd.read_excel(io.BytesIO(content), sheet_name="明细信息", dtype=str, engine="xlrd")
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001 - xlrd raises its own and struct/unicode errors
        raise DatacenterError(f"not a margin file of the Shanghai exchange: {type(exc).__name__}: {exc}") from exc
    if not set(SHANGHAI_COLUMNS) <= set(sheet) or sheet.empty:
        raise DatacenterError(f"the Shanghai file has the columns {list(sheet)} and {len(sheet)} rows")
    rows = sheet[list(SHANGHAI_COLUMNS)].rename(columns=SHANGHAI_COLUMNS)
    numbers = rows.columns.drop("symbol")
    return rows.assign(symbol=rows["symbol"].str.zfill(6) + ".SH", **{name: pd.to_numeric(rows[name]) for name in numbers})


def fill_gap(margin: pd.DataFrame, day: pd.Timestamp, shanghai: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Rows of a session the vendor lacks; both exchanges published them the next morning like any other day's.

    Shanghai: its own file. Shenzhen: the balance that the next session's purchases and repayments started from, for
    stocks listed for margin trading on both neighbouring sessions; everything else of that day stays missing.
    """
    here = sessions.get_loc(day)
    before, after = (margin[margin["trade_date"].eq(sessions[here + step]) & margin["symbol"].str.endswith(".SZ")] for step in (-1, 1))
    after = after[after["symbol"].isin(before["symbol"]) & after["quality_status"].eq(RETRY_OK)]
    own = shanghai.assign(source="sse.com.cn", source_endpoint=SHANGHAI_FILE.format(day=f"{day:%Y%m%d}"))
    derived = pd.DataFrame({"symbol": after["symbol"], "loan_balance": after["loan_balance"] - after["loan_purchases"] + after["loan_repayments"],
                            "retrieved_at": after["retrieved_at"], "source": "derived",
                            "source_endpoint": after["source_endpoint"] + " next session: balance - purchases + repayments"})
    rows = pd.concat([own, derived], ignore_index=True)
    return rows.assign(trade_date=day, available_at=sessions[here + 1] + pd.Timedelta(hours=9), quality_status=RETRY_OK).reindex(columns=margin.columns)


#: The rules by which a day counts as published and a reading as whole: ALPHA_C37 section 12, supplements 1 (point 5) and 2 (1 to 3)
WHOLE = 0.98                                     # margin: rows of a session, of those of the session before, by exchange
EVENING_FROM = pd.Timedelta(hours=22)            # a reading counts for the evening of a day from this hour on, in Beijing
APART = pd.Timedelta(minutes=30)                 # between two readings that stand for each other
NEXT_MORNING = pd.Timedelta(days=1, hours=7, minutes=30)      # from then on "no row in Shanghai" can be believed
BEFORE_OPEN = pd.Timedelta(hours=9, minutes=15)  # of the next session: until then a reading belongs to the evening
SETTLED_AFTER = 5                                # sessions after which an unusually small day is what the source says it is
LOOK_BACK = pd.Timedelta(days=70)
MAY_BE_GONE, GONE_TOGETHER = 3, 10               # rows of a table that were stored once and that the source no longer shows: on one evening, and of all days of LOOK_BACK
#: tables of the corrections file whose rows scripts/hybrid_later_tables.py looks for
OTHER_TABLES = ("adjust_factors", "dividends", "shares", "industry")
JUDGED = 60                                      # sessions that an evening says something about
TWICE = ("block_trades", "unusual", "institutions")
PLACES = ("SH", "SZ")
UNMEASURED = "no earlier session is stored or judged, by which it could be measured"
_A_SHARE = re.compile(r"(60|68)\d{4}\.SH|(00|30)\d{4}\.SZ")


def china(day: pd.Timestamp, after: pd.Timedelta = pd.Timedelta(0)) -> pd.Timestamp:
    return (pd.Timestamp(day) + after).tz_localize("Asia/Shanghai")


def rows_by_day(table: Table, rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Rows of each day by exchange: of the event tables those of A shares, of margin all."""
    seen = collections.defaultdict(lambda: dict.fromkeys(PLACES, 0))
    for row in rows:
        symbol = _symbol(row[next(iter(table.columns))]) or "?"
        if symbol[-2:] in PLACES and (table.by_session or _A_SHARE.fullmatch(symbol)):
            seen[str(row[table.date])[:10]][symbol[-2:]] += 1
    return dict(seen)


def evening_over(session: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp:
    """When the evening of a session ends: a reading that begins then or later does not belong to it."""
    return china(sessions[sessions.get_loc(session) + 1], BEFORE_OPEN)


def add_reading(runs: list[dict[str, Any]], rows: dict[str, int], began: pd.Timestamp, ended: pd.Timestamp, over: pd.Timestamp) -> None:
    """Writes one reading of a day down. Readings one after the other with the same rows are one entry with the first and the last of them;
    one from after the evening of that day, which ended at ``over``, does not go into an entry of the evening: it does not confirm it."""
    if runs and runs[-1]["rows"] == rows and (pd.Timestamp(runs[-1]["last began"]) < over) == (began < over):
        runs[-1] |= {"last began": began.isoformat(), "last ended": ended.isoformat(), "readings": runs[-1]["readings"] + 1}
    else:
        runs.append({"rows": dict(rows), "first began": began.isoformat(), "first ended": ended.isoformat(),
                     "last began": began.isoformat(), "last ended": ended.isoformat(), "readings": 1})


def apart(run: dict[str, Any]) -> bool:
    """Whether the day had the same rows in two readings that lie half an hour apart."""
    return pd.Timestamp(run["last began"]) >= pd.Timestamp(run["first ended"]) + APART


def both_exchanges(rows: dict[str, int]) -> bool:
    return all(rows[place] for place in PLACES)


def settled_from(session: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """From when on a reading settles an unusually small day: the fifth session after it. None: the calendar does not reach so far."""
    fifth = sessions.get_loc(session) + SETTLED_AFTER
    return china(sessions[fifth]) if fifth < len(sessions) else None


def _same(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The newest reading of a day and those before it that had the same rows, without another between them."""
    return list(itertools.takewhile(lambda run: run["rows"] == runs[-1]["rows"], reversed(runs)))


def fall_is_real(runs: list[dict[str, Any]], session: pd.Timestamp, sessions: pd.DatetimeIndex) -> bool:
    """Whether a session of margin with fewer rows than the rule asks counts all the same (supplement 4, point 5): read again on the fifth
    session after it, or later, it still has the same number on both exchanges. Never when one of them has no row."""
    known = settled_from(session, sessions)
    return (both_exchanges(runs[-1]["rows"]) and known is not None and pd.Timestamp(runs[-1]["last began"]) >= known
            and sum(run["readings"] for run in _same(runs)) > 1)


def _too_few(runs: list[dict[str, Any]], before: dict[str, int], session: pd.Timestamp, sessions: pd.DatetimeIndex) -> list[str]:
    rows = runs[-1]["rows"]
    few = [place for place in PLACES if not before[place] or rows[place] < WHOLE * before[place]]
    return [] if few and both_exchanges(before) and fall_is_real(runs, session, sessions) else few


def _measure(runs: dict[str, list[dict[str, Any]]], stood: dict[str, dict[str, int]], until: str, sessions: pd.DatetimeIndex) -> tuple[str, dict[str, int]] | None:
    """The newest session of margin before ``until`` that may measure the next one, and its rows: it is stored, or was itself measured."""
    newest = None
    for day in sorted(day for day in {*runs, *stood} if day < until):
        if runs.get(day) and newest and not _too_few(runs[day], newest[1], pd.Timestamp(day), sessions):
            newest = day, runs[day][-1]["rows"]
        elif day in stood and both_exchanges(stood[day]):
            newest = day, stood[day]
    return newest


def lacks(name: str, readings: dict[str, dict[str, list[dict[str, Any]]]], session: pd.Timestamp, day: pd.Timestamp, sessions: pd.DatetimeIndex,
          newest_entry: pd.Timestamp | None = None, stood: dict[str, dict[str, int]] | None = None) -> dict[str, str]:
    """Why the source has not published ``session`` of a table, by exchange; empty when it has. Judged on the evening of ``day``.

    ``readings``: of every table, by day, its entries of ``add_reading`` in the order of time. ``newest_entry``: the newest time at
    which the vendor entered a row of ``holders``, notices dated later than ``day`` included. ``stood``: rows by exchange of the sessions
    of margin that are stored or were judged before; without one of them no session of margin can be judged."""
    table = TABLES[name]
    runs = readings.get(name, {}).get(f"{session.date()}", [])
    if not runs:
        return dict.fromkeys(PLACES, "not read")
    last = runs[-1]
    over = evening_over(session, sessions)
    if session == day and not table.by_session and pd.Timestamp(last["last began"]) >= over:
        return dict.fromkeys(PLACES, f"last read after its evening, which ended at {over:%Y-%m-%d %H:%M}")
    if name == "holders":
        known = newest_entry is not None and newest_entry >= session
        return {} if known else dict.fromkeys(PLACES, f"the newest entry of the table is of {newest_entry}")
    if table.by_session:
        if last["rows"] == (stood or {}).get(f"{session.date()}") and both_exchanges(last["rows"]):
            return {}
        before = _measure(readings[name], stood or {}, f"{session.date()}", sessions)
        if before is None:
            return dict.fromkeys(PLACES, UNMEASURED)
        known = settled_from(session, sessions) if both_exchanges(last["rows"]) else None
        return {place: f"{place} has {last['rows'][place]} rows, {before[0]} {before[1][place]}" + (f" (believed when a reading from {known.date()} on still has the same)" if known else "")
                for place in _too_few(runs, before[1], session, sessions)}
    same = _same(runs)
    its_evening = session == day or pd.Timestamp(runs[0]["first began"]) < over
    if its_evening and not any(map(apart, same)):          # of an earlier day that nobody read on its evening the number of rows is enough
        return dict.fromkeys(PLACES, f"no two readings {APART.seconds // 60} minutes apart have the same rows")
    known = settled_from(session, sessions)      # a small number counts when a reading from then on still says it
    old = known is not None and pd.Timestamp(last["last began"]) >= known and (len(same) == len(runs) or sum(run["readings"] for run in same) > 1)
    out = {place: f"{place} has {last['rows'][place]} rows, no day of the study has fewer than {least}"
           for place, least in table.least.items() if last["rows"][place] < least and not old}
    if not last["rows"]["SH"] and not table.least["SH"]:      # on some days nothing happens there
        if pd.Timestamp(last["last began"]) < china(session, NEXT_MORNING):
            out["SH"] = f"SH has no rows: believed from a reading of {session + NEXT_MORNING:%Y-%m-%d %H:%M} on"
        elif "SZ" in out:
            out["SH"] = "SH has no rows, and SZ is not published"
        elif name == "institutions" and (why := lacks("unusual", readings, session, day, sessions).get("SH")):
            out["SH"] = f"SH has no rows, and its unusual list is not published: {why}"
    return out


def matched(table: Table, before: list[dict[str, Any]], now: list[dict[str, Any]]) -> tuple[list[dict], list[tuple[dict, dict]], int]:
    """(rows of ``before`` that ``now`` lacks, rows that are there with other content, how many came). A row with the same content is
    the same row, whatever number the vendor gives it; the rest are known again by ``table.same``."""
    known, content = table.same or table.key, [name for name in table.columns if name != "DAILY_RANK"]

    def by(rows: list[dict[str, Any]], names: Any) -> dict[tuple, list[dict[str, Any]]]:
        out = collections.defaultdict(list)
        for row in rows:
            out[tuple(row[name] for name in names)].append(row)
        return out
    there, other = by(now, content), []
    for row in before:
        same = there.get(tuple(row[name] for name in content))
        same.pop() if same else other.append(row)
    left, gone, changed = by([row for rows in there.values() for row in rows], known), [], []
    for row in other:
        same = left.get(tuple(row[name] for name in known))
        changed.append((row, same.pop(0))) if same else gone.append(row)
    return gone, changed, sum(map(len, left.values()))


def named(table: Table, row: dict[str, Any]) -> str:
    """One line that names a row: stock, day and what else it is known by."""
    first = next(iter(table.columns))
    rest = [str(row[name]) for name in table.same or table.key if name not in (first, table.date)]
    return " ".join([_symbol(row[first]) or str(row[first]), str(row[table.date])[:10], *rest])


def key_of(table: Table, row: dict[str, Any]) -> dict[str, str]:
    """The key columns of a row by the names of the built table, as the corrections file names a row; of a day only the date."""
    names = {name: table.columns[name] for name in dict.fromkeys((next(iter(table.columns)), table.date, *table.key))}
    return {ours: (_symbol(row[name]) or str(row[name])) if ours == "symbol" else str(row[name])[:10] if ours in _DATES else str(row[name]) for name, ours in names.items()}


def still_gone(table: Table, before: list[dict[str, Any]], gone: list[dict[str, Any]], now: list[dict[str, Any]], read: str) -> list[dict[str, Any]]:
    """The rows that the answer ``now`` lacks: of the answer ``before`` it, and of those that were ``gone`` then. ``read``: when it was
    asked for. A row that is there again is no longer among them."""
    known = {id(one["content"]): one for one in gone}
    return [known.get(id(row)) or {"row": named(table, row), "key": key_of(table, row), "content": row, "since": read}
            for row in matched(table, [*before, *(one["content"] for one in gone)], now)[0]]


def recorded_gone(said: Any, day: pd.Timestamp) -> dict[str, collections.Counter]:
    """By table the rows of the corrections file that no longer count as gone on the evening of ``day``, each by its key. An entry of
    another form, of whatever table, is an error; so is one without two different reviews, or that counts from the day on which it was recorded."""
    def words(x: Any) -> bool:
        return isinstance(x, str) and bool(x.strip())

    def a_day(x: Any) -> bool:
        return isinstance(x, str) and bool(re.fullmatch(r"\d{4}-\d\d-\d\d", x)) and not pd.isna(pd.to_datetime(x, errors="coerce"))
    if not isinstance(said, dict) or set(said) != {"note", "rows gone"} or not isinstance(said["rows gone"], list):
        raise ValueError("another form than a note and the rows gone")
    out = {name: collections.Counter() for name in TABLES}
    for one in said["rows gone"]:
        fits = (isinstance(one, dict) and set(one) == {"table", "key", "reason", "reviews", "recorded", "from"} and one["table"] in (*TABLES, *OTHER_TABLES) and words(one["reason"])
                and a_day(one["recorded"]) and a_day(one["from"]) and one["from"] > one["recorded"]
                and isinstance(one["reviews"], list) and all(map(words, one["reviews"])) and len({" ".join(x.split()).casefold() for x in one["reviews"]}) >= 2
                and isinstance(one["key"], dict) and bool(one["key"]) and all(map(words, one["key"].values())))
        if fits and one["table"] in TABLES:
            table, key = TABLES[one["table"]], one["key"]
            fits = (set(key) == {table.columns[name] for name in (next(iter(table.columns)), table.date, *table.key)} and bool(re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", key["symbol"]))
                    and a_day(key[table.columns[table.date]]))
            if fits and pd.Timestamp(one["from"]) <= day:
                out[one["table"]][tuple(sorted(key.items()))] += 1
        if not fits:
            raise ValueError(f"an entry of another form: {json.dumps(one, ensure_ascii=False)[:300]}")
    return out


def not_recorded(gone: list[dict[str, Any]], recorded: collections.Counter) -> list[dict[str, Any]]:
    """Those of ``gone`` that count: one entry of the corrections file takes one row out."""
    left, out = collections.Counter(recorded), []
    for one in gone:
        key = tuple(sorted(one["key"].items()))
        if left[key]:
            left[key] -= 1
        else:
            out.append(one)
    return out


def difference(table: Table, pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """(stored answer, answer of today) for the same questions: how many rows came, went or changed, and in which columns."""
    out, columns, examples = collections.Counter(), collections.Counter(), []
    for old, new in pairs:
        before, after = ({tuple(row[name] for name in table.key): row for row in answer["rows"]} for answer in (old, new))
        gone, come = [key for key in before if key not in after], [key for key in after if key not in before]
        changed = {key: [name for name in table.columns if before[key][name] != after[key][name]] for key in before if key in after}
        changed = {key: names for key, names in changed.items() if names}
        out.update({"rows then": len(before), "rows now": len(after), "added": len(come), "removed": len(gone), "changed": len(changed)})
        columns.update(name for names in changed.values() for name in names)
        examples += [{"added": after[key]} for key in come] + [{"removed": before[key]} for key in gone]
        examples += [{"changed": list(map(str, key)), **{name: [before[key][name], after[key][name]] for name in names}} for key, names in changed.items()]
    return {"answers": len(pairs), **{name: out[name] for name in ("rows then", "rows now", "added", "removed", "changed")},
            "changed by column": dict(columns.most_common()), "examples": examples[:200]}


def _symbol(code: Any) -> str | None:
    try:
        return canonical_symbol(code)
    except SymbolError:
        return None


def _consistent(frame: pd.DataFrame) -> pd.Series:
    """Whether the numbers of a row can be right by themselves."""
    if "price" in frame:                                             # a block trade: the units have to fit
        value = frame["price"] * frame["volume"]
        return frame["amount"].gt(0) & (value - frame["amount"]).abs().le(0.01 * frame["amount"])
    numbers = [name for name in ("loan_balance", "seats_bought", "seats_sold", "bought", "sold", "shares") if name in frame]
    good = frame[numbers].notna().all(axis=1) & frame[numbers].ge(0).all(axis=1)
    return good & frame["direction"].isin(["增持", "减持"]) if "direction" in frame else good


__all__ = ["APART", "EVENING_FROM", "GONE_TOGETHER", "JUDGED", "LOOK_BACK", "MAY_BE_GONE", "NEXT_MORNING", "PLACES", "SHANGHAI_FILE", "TABLES", "TWICE", "UNMEASURED", "WHOLE",
           "Table", "add_reading", "apart", "both_exchanges", "china", "days_outside", "difference", "evening_over", "fall_is_real", "fetch", "fill_gap", "final_from", "key_of", "lacks", "matched", "named",
           "normalise", "not_recorded", "recorded_gone", "rows_by_day", "shanghai_rows", "still_gone", "windows"]
