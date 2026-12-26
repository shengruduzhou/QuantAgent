"""What a holder got when a stock left the exchange: ``configs/delisting_outcomes.json``.

The certified panels write a delisted position off at zero. That is right for a stock the exchange removed and wrong
for one that was absorbed for shares or taken out for cash. This table only records the difference, each case with the
sentence of the notice that says it; it changes no panel and no evaluator. A cash exit was paid only to holders who
declared inside the window of the offer; zero for the rest is a lower bound, not a price.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

SCHEMA = "delisting_outcomes/1"
TABLE = Path(__file__).resolve().parents[4] / "configs/delisting_outcomes.json"

ABSORBED = "absorbed"                 #: every share became ``ratio`` shares of ``acquirer``
CASH_EXIT = "cash_exit"               #: a holder who declared inside the window got ``price``, nobody else did
CONVERTED = "converted_to_h"          #: a B share became one H share of the same company
WORTHLESS = "worthless_rule"          #: removed by the exchange, or by own decision without an offer
UNKNOWN = "unknown"                   #: nobody has read what happened; ``note`` says why
KINDS = (ABSORBED, CASH_EXIT, CONVERTED, WORTHLESS, UNKNOWN)
DATES = ("last_trading_day", "delisting_day", "new_shares_trade_from", "offer_from", "offer_to")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def load_delisting_outcomes(path: str | Path = TABLE) -> pd.DataFrame:
    """One row per delisted stock, dates as timestamps; refuses a table that contradicts itself."""
    said = json.loads(Path(path).read_text(encoding="utf-8"))
    if said.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not {SCHEMA}")
    rows = pd.DataFrame(said["outcomes"])
    for column in (*DATES, "acquirer", "ratio", "price", "currency", "note", "sources"):
        if column not in rows:
            rows[column] = None
    for column in DATES:
        rows[column] = pd.to_datetime(rows[column])
    kinds = rows["kind"].value_counts().to_dict()
    problems = {
        "kind": ~rows["kind"].isin(KINDS),
        "listed twice": rows["symbol"].duplicated(keep=False),
        "no delisting day": rows["delisting_day"].isna(),
        "traded after its delisting": rows["last_trading_day"] > rows["delisting_day"],
        "exchanged before its last trading day": rows["new_shares_trade_from"] <= rows["last_trading_day"],
        "offer ends before it begins": rows["offer_to"] < rows["offer_from"],
        "no ratio or acquirer": rows["kind"].isin([ABSORBED, CONVERTED])
        & ~(pd.to_numeric(rows["ratio"]).gt(0) & rows["acquirer"].notna()),
        "no price": rows["kind"].eq(CASH_EXIT) & ~(pd.to_numeric(rows["price"]).gt(0) & rows["currency"].notna()),
        "no document": rows["kind"].isin([ABSORBED, CASH_EXIT, CONVERTED]) & ~rows["sources"].map(documented),
        "a ratio or a price on the wrong kind": (rows["ratio"].notna() & ~rows["kind"].isin([ABSORBED, CONVERTED]))
        | (rows["price"].notna() & rows["kind"].ne(CASH_EXIT)),
        "before the register begins": rows["delisting_day"] < pd.Timestamp(said["register"]["from"]),
        "no reason": rows["kind"].eq(UNKNOWN) & rows["note"].fillna("").eq(""),
    }
    bad = {what: rows.loc[found, "symbol"].tolist() for what, found in problems.items() if found.any()}
    if said["counts"] != kinds or sum(said["counts"].values()) != said["register"]["delistings"]:
        bad["counts"] = [said["counts"], kinds, said["register"]["delistings"]]
    if bad:
        raise ValueError(f"{path}: {bad}")
    return rows.sort_values(["delisting_day", "symbol"]).reset_index(drop=True)


def documented(sources: object) -> bool:
    """Every source names its title, date, URL, the sha256 of the file and the sentence it was read from."""
    return isinstance(sources, list) and bool(sources) and all(
        s.get("title") and s.get("date") and s.get("url") and s.get("quote") and _SHA256.fullmatch(s.get("sha256", "")) for s in sources)


def against_register(outcomes: pd.DataFrame, delisted: pd.Series) -> dict[str, list[str]]:
    """Where the table and the dated register (symbol -> delisting day) differ: names only one of them has, other days."""
    ours = outcomes.set_index("symbol")["delisting_day"]
    both = ours.index.intersection(delisted.index)
    return {"never_delisted": sorted(ours.index.difference(delisted.index)), "not_in_the_table": sorted(delisted.index.difference(ours.index)),
            "other_day": sorted(both[(ours[both] != delisted[both]).to_numpy()])}


def exit_values(outcomes: pd.DataFrame, written_off: pd.DataFrame, closes: pd.DataFrame) -> dict[str, dict]:
    """For each written-off stock (``symbol, trade_date`` of its write-off) what one share turned into, in CNY.

    An absorbed share is worth ``ratio`` times the acquirer's last close known on the write-off day (``closes``:
    ``symbol, trade_date, close``); it stays without a value while a newly listed acquirer has not traded. A cash exit is
    worth the price of the offer, and has no value in CNY when that is in another currency. A stock that is not in the
    table is ``unknown``.
    """
    known = outcomes.set_index("symbol")
    found = {}
    for symbol, day in zip(written_off["symbol"], written_off["trade_date"]):
        if symbol not in known.index:
            found[symbol] = {"kind": UNKNOWN, "written_off": str(day.date()), "value_per_share": None}
            continue
        row, value, extra = known.loc[symbol], None, {}
        if row["kind"] == WORTHLESS:
            value = 0.0
        elif row["kind"] == CASH_EXIT:
            extra = {"price": float(row["price"]), "currency": row["currency"]}
            value = float(row["price"]) if row["currency"] == "CNY" else None
        elif row["kind"] == ABSORBED:
            price = closes[closes["symbol"].eq(row["acquirer"]) & (closes["trade_date"] <= day)].sort_values("trade_date")
            extra = {"acquirer": row["acquirer"], "ratio": float(row["ratio"])}
            if len(price):
                value = float(row["ratio"]) * float(price["close"].iloc[-1])
                extra["acquirer_close"] = [str(price["trade_date"].iloc[-1].date()), float(price["close"].iloc[-1])]
        found[symbol] = {"kind": row["kind"], "written_off": str(day.date()), "value_per_share": value, **extra}
    return found


__all__ = ["ABSORBED", "CASH_EXIT", "CONVERTED", "KINDS", "TABLE", "UNKNOWN", "WORTHLESS", "against_register", "documented", "exit_values", "load_delisting_outcomes"]
