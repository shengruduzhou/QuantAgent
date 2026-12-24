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

import io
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
        where='(SECURITY_TYPE_WEB="1")'),
    "unusual": Table(
        "RPT_DAILYBILLBOARD_DETAILSNEW", "TRADE_DATE", ("TRADE_DATE", "SECURITY_CODE", "CHANGE_TYPE"),
        {"SECURITY_CODE": "symbol", "TRADE_DATE": "trade_date", "CHANGE_TYPE": "reason_code", "EXPLANATION": "reason",
         "BILLBOARD_BUY_AMT": "seats_bought", "BILLBOARD_SELL_AMT": "seats_sold", "ACCUM_AMOUNT": "amount"},
        where='(SECURITY_TYPE_CODE="058001001")'),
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
PROVENANCE = ("available_at", "source", "source_endpoint", "retrieved_at", "quality_status")


def windows(table: Table, sessions: pd.DatetimeIndex, start: str, end: str) -> list[tuple[str, str]]:
    """What to ask for, one answer each. Of the sessions every fifth comes first: a part of them spans all years."""
    if table.by_session:
        days = [day for day in (f"{d.date()}" for d in sessions[(sessions >= start) & (sessions <= end)]) if day not in table.gaps]
        return [(day, day) for first in range(5) for day in days[first::5]]
    months = pd.period_range(start, end, freq="M")
    return [(max(f"{m.start_time.date()}", start), min(f"{m.end_time.date()}", end)) for m in months]


def fetch(client: HttpClient, table: Table, start: str, end: str) -> list[dict[str, Any]]:
    """All rows dated ``start`` to ``end`` as the vendor serves them."""
    dated = f"({table.date}='{start}')" if table.by_session else f"({table.date}>='{start}')({table.date}<='{end}')"
    return fetch_rows(client, table.report, table.columns, table.where + dated, table.key, empty_ok=not table.by_session)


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


__all__ = ["PROVENANCE", "SHANGHAI_FILE", "TABLES", "Table", "fetch", "fill_gap", "normalise", "shanghai_rows", "windows"]
