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
    least: dict[str, int] = field(default_factory=lambda: {"SH": 1, "SZ": 1})     # rows of A shares that a whole session has at least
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
        where='(SECURITY_TYPE_WEB="1")', least={"SH": 2, "SZ": 2}),                # lowest sessions 2020-01 to 2025-08: 3 and 3
    "unusual": Table(
        "RPT_DAILYBILLBOARD_DETAILSNEW", "TRADE_DATE", ("TRADE_DATE", "SECURITY_CODE", "CHANGE_TYPE"),
        {"SECURITY_CODE": "symbol", "TRADE_DATE": "trade_date", "CHANGE_TYPE": "reason_code", "EXPLANATION": "reason",
         "BILLBOARD_BUY_AMT": "seats_bought", "BILLBOARD_SELL_AMT": "seats_sold", "ACCUM_AMOUNT": "amount"},
        where='(SECURITY_TYPE_CODE="058001001")', least={"SH": 8, "SZ": 16}),      # lowest sessions 2020-01 to 2025-08: 9 and 17
    "institutions": Table(
        "RPT_ORGANIZATION_TRADE_DETAILS", "TRADE_DATE", ("TRADE_DATE", "SECURITY_CODE", "EXPLANATION"),
        {"SECURITY_CODE": "symbol", "TRADE_DATE": "trade_date", "EXPLANATION": "reason", "BUY_TIMES": "seats_buying",
         "SELL_TIMES": "seats_selling", "BUY_AMT": "bought", "SELL_AMT": "sold", "ACCUM_AMOUNT": "amount"}),
    "holders": Table(
        "RPT_SHARE_HOLDER_INCREASE", "NOTICE_DATE",
        ("NOTICE_DATE", "SECURITY_CODE", "HOLDER_NAME", "START_DATE", "END_DATE", "CHANGE_NUM"),
        {"SECURITY_CODE": "symbol", "NOTICE_DATE": "notice_date", "START_DATE": "first_trade", "END_DATE": "last_trade",
         "HOLDER_NAME": "holder", "DIRECTION": "direction", "CHANGE_NUM": "shares", "CHANGE_FREE_RATIO": "percent_of_float",
         "HOLD_RATIO": "percent_held_after", "MARKET": "way", "EITIME": "vendor_entry"},
        scale={"CHANGE_NUM": 1e4}),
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


#: margin: an exchange with fewer rows than this share of the session before has not finished publishing. In the 1,373 sessions
#: 2020-01 to 2025-08 the lowest share was 0.991 (Shenzhen) and 0.994 (Shanghai)
WHOLE = 0.98
#: notices of large holders: share of a year's rows that the vendor entered after 21:00 of the notice day, from its own entry
#: times in the answers of 2026-12-24; 2025 to August 0.090. Most rows of 2012 to 2019 were entered afterwards and say nothing
ENTERED_LATE = {2020: 0.052, 2021: 0.081, 2022: 0.142, 2023: 0.144, 2024: 0.079}
_A_SHARE = re.compile(r"(60|68)\d{4}\.SH|(00|30)\d{4}\.SZ")


def published(table: Table, rows: list[dict[str, Any]], asked: pd.DatetimeIndex, now: pd.Timestamp) -> dict[str, Any]:
    """Whether the source holds every session an evening needs: all of ``asked``, of margin all but the last, whose figures
    come the next morning, and the first, which is only what the second is measured by.

    Only then does the absence of a stock mean that it had no event. ``now`` is when the rows were read. Of event tables it
    must be 21:00 in Beijing or later, the hour from which history counts a day's rows as known. Notices of large holders
    have no number that a whole day must reach: they are read and stay provisional, with the share that came later.
    """
    provisional = table.report == "RPT_SHARE_HOLDER_INCREASE"
    needed = asked[1:-1] if table.by_session else asked
    first, seen = next(iter(table.columns)), collections.Counter()
    for row in rows:
        symbol = _symbol(row[first]) or "?"
        if table.by_session or _A_SHARE.fullmatch(symbol):
            seen[str(row[table.date])[:10], symbol[-2:]] += 1
    days = {f"{day.date()}": {place: seen[f"{day.date()}", place] for place in ("SH", "SZ")} for day in asked}
    lacking = {}
    for day in needed:
        counts, before = days[f"{day.date()}"], days[f"{asked[asked.get_loc(day) - 1].date()}"] if table.by_session else None
        if provisional:
            continue
        few = [f"{place} has {counts[place]} rows" for place in ("SH", "SZ") if counts[place] < table.least[place]
               or (before is not None and (not before[place] or counts[place] < WHOLE * before[place]))]
        if few:
            lacking[f"{day.date()}"] = " and ".join(few) + (f", the session before {before}" if before else f", at least {table.least} are wanted")
    known_from = (asked[-1] + pd.Timedelta(hours=21)).tz_localize("Asia/Shanghai")
    if not table.by_session and now < known_from:
        lacking[f"{asked[-1].date()}"] = f"read before {known_from:%Y-%m-%d %H:%M} in Beijing: rows may still come"
    said = {"published": not lacking, "sessions needed": [f"{day.date()}" for day in needed], "lacking": lacking, "rows of A shares" if not table.by_session else "rows": days}
    if provisional:
        said |= {"provisional": True, "share entered after 21:00 of the notice day": ENTERED_LATE}
    return said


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


__all__ = ["ENTERED_LATE", "SHANGHAI_FILE", "TABLES", "WHOLE", "Table", "days_outside", "difference", "fetch", "fill_gap",
           "final_from", "normalise", "published", "shanghai_rows", "windows"]
