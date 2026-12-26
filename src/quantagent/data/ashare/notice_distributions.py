"""Dividends read by hand from a company's own notices: ``configs/notice_distributions.json``.

Used only for a stock whose factor page at the vendor is empty (689009.SH, a depositary receipt): without it such
a stock would lose its price on each ex-dividend day and the holder would be credited with nothing. The factor step
follows from the notice, from the amount the exchange takes off the previous close.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quantagent.data.ashare.delisting_outcomes import documented

SCHEMA = "notice_distributions/1"
TABLE = Path(__file__).resolve().parents[4] / "configs/notice_distributions.json"
FIELDS = {"ex_date", "cash_dividend_per_share", "reference_cash_per_share", "source"}   #: cash only: bonus shares are not foreseen


def load_notice_distributions(path: str | Path = TABLE) -> tuple[pd.DataFrame, pd.Series]:
    """(one row per distribution, when the notices of each stock were last searched); refuses a doubtful table."""
    said = json.loads(Path(path).read_text(encoding="utf-8"))
    if said.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not {SCHEMA}")
    searched = pd.Series({s: v["searched_at"] for s, v in said["stocks"].items()}, dtype=object)
    rows = pd.DataFrame([{"symbol": s, **r} for s, v in said["stocks"].items() for r in v["distributions"]])
    if unknown := set(rows.columns) - {"symbol"} - FIELDS:
        raise ValueError(f"{path}: nothing reads {sorted(unknown)}")
    rows["ex_date"] = pd.to_datetime(rows["ex_date"])
    cash, reference = rows["cash_dividend_per_share"], rows["reference_cash_per_share"]
    problems = {
        "listed twice": rows.duplicated(["symbol", "ex_date"], keep=False),
        "no ex-day": rows["ex_date"].isna(),
        "no amount before tax": ~cash.gt(0),
        # Shares the company holds itself get nothing: the exchange takes off a little less than a holder is paid.
        "reference amount": ~(reference.gt(0.9 * cash) & reference.le(cash)),
        "no document": ~rows["source"].map(lambda s: documented([s])),
        "announced after the ex-day": pd.to_datetime(rows["source"].map(lambda s: s.get("date"))) >= rows["ex_date"],
        "searched before it was announced": pd.to_datetime(rows["symbol"].map(searched), utc=True)
        < pd.to_datetime(rows["source"].map(lambda s: s.get("date")), utc=True),
    }
    bad = {what: rows.loc[found, "symbol"].tolist() for what, found in problems.items() if found.any()}
    if bad:
        raise ValueError(f"{path}: {bad}")
    return rows, searched


def factor_pages(rows: pd.DataFrame, searched: pd.Series, closes: pd.DataFrame) -> pd.DataFrame:
    """The factor page the vendor does not have, for the days ``closes`` (``symbol, trade_date, close``) reaches back to.

    ``symbol, effective_date, hfq_factor, retrieved_at``: level 1 at the first close, then for each distribution
    previous close / (previous close - reference amount). Two ex-days since the same close are refused: read them by hand.
    """
    pages = []
    for symbol, read in searched.items():
        own = closes[closes["symbol"].eq(symbol)].sort_values("trade_date")
        if own.empty:
            continue
        level, since = 1.0, None
        page = [(symbol, own["trade_date"].iloc[0], level)]
        for row in rows[rows["symbol"].eq(symbol) & rows["ex_date"].gt(own["trade_date"].iloc[0])].sort_values("ex_date").itertuples():
            last = own[own["trade_date"] < row.ex_date].iloc[-1]
            if last["trade_date"] == since:
                raise ValueError(f"{symbol}: two ex-days since the close of {since:%Y-%m-%d}")
            since, before = last["trade_date"], float(last["close"])
            level *= before / (before - row.reference_cash_per_share)
            page.append((symbol, row.ex_date, level))
        pages.append(pd.DataFrame(page, columns=["symbol", "effective_date", "hfq_factor"]).assign(retrieved_at=read))
    empty = pd.DataFrame({"symbol": pd.Series(dtype=object), "effective_date": pd.Series(dtype="datetime64[ns]"),
                          "hfq_factor": pd.Series(dtype=float), "retrieved_at": pd.Series(dtype=object)})
    return pd.concat(pages, ignore_index=True) if pages else empty


def searched_until(searched: pd.Series) -> pd.Series:
    """Day (China) of each stock's last search. A distribution is announced before its ex-day, so that day itself is known."""
    return pd.to_datetime(searched, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()


__all__ = ["TABLE", "factor_pages", "load_notice_distributions", "searched_until"]
