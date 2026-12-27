"""ALPHA_C37, the hybrid model: its inputs as ranks on stocks x sessions (sections 3 and 4 of the pre-registration).

Groups, by the letters of the design: 甲 company reports, 乙 published price items, 丙 minute bars, 丁 flows, holders and notices,
戊 the factors of the first round, 己 states of the market. 甲 and 乙 come as finished tables and their columns from the catalogue; 丙, 丁
and 己 are computed here; 戊 stays where the first round has it. No label and no return after a signal day is read in this file.

``build`` writes one file for each year, columns x stocks x sessions. A cell holds the centred place in 1/32,000, which keeps any
two places among up to 16,000 stocks apart, or ``MISSING``; ``Inputs`` reads them with 0 for a missing cell.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from quantagent.data.ashare.minute_bars import STATISTICS
from quantagent.data.ashare.slow_characteristics import quarter_number
from quantagent.factors.company_fields import last_due
from quantagent.factors.fields import STATES, UNITS
from quantagent.factors.formula import PRICE
from quantagent.factors.formula_engine import _sliding_sum
from quantagent.research.alpha_second import SMALLEST
from quantagent.research.alpha_steps import TRAINING_FROM, Store

COMPANY, PUBLISHED, INTRADAY, FLOWS, OWN, MARKET, FLAGS = "甲", "乙", "丙", "丁", "戊", "己", "标志"
AGE = "days_since_report"                        # no item: how old the figures of 甲 are. It stays where 甲 is left out
SCALE, MISSING = 32_000, -32_768
MEASURED = 0.75                                  # least share of the days of a window that must be measured
COVERED = 0.60                                   # least share of the stock-days of any year
STATE_DAYS, STATE_HISTORY = 20, 750
YEAR, HALF_YEAR = 250, 125                       # sessions a notice counts
CHANGE, LONGEST = 20, 60                         # sessions of a change; longest window of 丁
ALL, QUARTER, QUARTER_AND_SIZE, EXCHANGE, NONE = ("the universe", "the same newest quarter", "the same newest quarter and tenth of market value",
                                                  "less the mean of the exchange", "as it is")

Grids = Mapping[str, np.ndarray]
Values = tuple["Column", np.ndarray, "np.ndarray | None"]       # what, stocks x sessions, and the group it is compared in


@dataclass(frozen=True)
class Column:
    name: str
    group: str
    among: str = ALL                             # with whom a stock is compared
    flagged: bool = False                        # whether a missing value has a flag beside it
    listed: str = ""                             # the field that says who can have a value at all; coverage counts these stocks
    since: int = 0                               # first year in which there can be one; coverage counts from there


@dataclass(frozen=True)
class Window:
    """Sum of ``top`` over the sum of ``bottom`` on the measured sessions of a window; without a ``bottom`` the mean of ``top``."""
    column: Column
    zh: str
    formula: str
    days: int
    top: Callable[[Grids], np.ndarray]
    bottom: Callable[[Grids], np.ndarray] | None = None
    missing: str = f"days without a measured value are left out, of both sums; fewer than {MEASURED:.0%} of the window left: missing"


# -- 丙 and 丁 -------------------------------------------------------------------------------------------

def _minute(name: str) -> Callable[[Grids], np.ndarray]:
    if UNITS[name] == PRICE:                     # an adjusted price is no level to compare between stocks
        return lambda f: np.where(f["volume"] > 0, f[name] / f["close"] - 1, np.nan)
    return lambda f: f[name]


def _windows() -> dict[str, Window]:
    out: list[Window] = []
    for name, what in STATISTICS.items():
        text = f"{name} / close - 1" if UNITS[name] == PRICE else name
        out += [Window(Column(f"{name}_{w}", INTRADAY), f"分钟线 {what}：近 {w} 日平均", f"mean({text}, {w})", w, _minute(name)) for w in (5, 20)]
    on = "on_margin_list"
    for name, zh, text, top, listed in (
            ("loans_net", "融资净买入", "loan_purchases - loan_repayments", lambda f: f["loan_purchases"] - f["loan_repayments"], on),
            ("shorts_sold", "融券卖出", "short_sales * close", lambda f: f["short_sales"] * f["close"], on),
            ("blocks", "大宗成交额", "block_amount", lambda f: f["block_amount"], ""),
            ("blocks_institutions_net", "大宗中机构净买入", "block_institutions_bought - block_institutions_sold", lambda f: f["block_institutions_bought"] - f["block_institutions_sold"], ""),
            ("unusual_net", "龙虎榜净买入", "unusual_bought - unusual_sold", lambda f: f["unusual_bought"] - f["unusual_sold"], ""),
            ("institutions_net", "机构席位净买入", "institutions_bought - institutions_sold", lambda f: f["institutions_bought"] - f["institutions_sold"], "")):
        out += [Window(Column(f"{name}_{w}", FLOWS, flagged=True, listed=listed), f"{zh}：近 {w} 日之和 ÷ 同期成交额", f"sum({text}, {w}) / sum(amount, {w})", w, top, lambda f: f["amount"])
                for w in (20, 60)]
    out += [Window(Column(f"holders_trades_{w}", FLOWS, flagged=True), f"大股东增减持：近 {w} 日之和 ÷ 同期成交（股数之比）", f"sum(holders_change, {w}) / sum(turnover, {w})", w,
                   lambda f: f["holders_change"], lambda f: f["turnover"]) for w in (20, 60)]
    out += [Window(Column(f"unusual_days_{w}", FLOWS, flagged=True), f"上榜天数：占近 {w} 日的比例", f"mean(unusual_day, {w})", w, lambda f: f["unusual_day"]) for w in (20, 60)]
    out.append(Window(Column("block_discount_60", FLOWS, flagged=True), "大宗折价：近 60 日，按额加权", "sum(block_discount, 60) / sum(block_amount + block_discount, 60)", 60,
                      lambda f: f["block_discount"], lambda f: f["block_amount"] + f["block_discount"], Window.missing + "; also without a block trade in the window"))
    return {w.column.name: w for w in out}


WINDOWS = _windows()
#: of the day itself, and against the day ``CHANGE`` sessions before
DAILY = {"loans": ("融资余额 ÷ 市值", "loan_balance / market_cap", lambda f: f["loan_balance"] / f["market_cap"]),
         "shorts": ("融券余额 ÷ 市值", "short_balance * close / market_cap", lambda f: f["short_balance"] * f["close"] / f["market_cap"])}
#: 丁 from section 2 of ALPHA_C36, and the evening news (POLICY_C33): which of them take part says the registration
HOLDERS = {name: Column(name, FLOWS, among, True) for name, among in (("holders_number_change", QUARTER), ("value_per_holder", QUARTER_AND_SIZE), ("report_earlier", QUARTER))}
NOTICES = {name: Column(name, FLOWS, EXCHANGE) for name in ("reduction_running", "company_buying", "inquiry", "investigation")}
NEWS = {"industry_attention": Column("industry_attention", FLOWS, since=2018)}       # its texts begin in February 2016 and it looks back 364 days
GATED = {**HOLDERS, **NOTICES, **NEWS}
GATED_TEXTS = {
    "holders_number_change": ("股东户数的变化", "ln(ratio_to_previous)", "no newest report, overdue, over 200 days between it and the latest earlier report that was public by then, either number copied from an earlier report, listed less than 365 days, or no number"),
    "value_per_holder": ("户均持股市值", "ln(market_cap / holders)", "no newest report, overdue, or no number"),
    "report_earlier": ("报告比去年早几天", "(ann_date - report_period) of the same report last year less that of this one, in days", "no newest report, overdue, or no such report last year that was public by then"),
    "reduction_running": ("减持计划进行中", f"1 with a reduction_plan in the last {HALF_YEAR} sessions and, after its day, no reduction_done whose stage is ended or result; else 0", "never"),
    "company_buying": ("公司或大股东买入", f"1 with a buyback_plan or holding_increase in the last {HALF_YEAR} sessions whose own stage is not ended; else 0", "never"),
    "inquiry": ("交易所问询", f"1 with an exchange_inquiry in the last {YEAR} sessions; else 0", "never"),
    "investigation": ("立案或处罚", f"1 with an investigation_penalty in the last {YEAR} sessions; else 0", "never"),
    "industry_attention": ("新闻联播对该行业的关注意外", "sqrt(share of the last 28 days) - sqrt(share of the 336 days before), of the stock's Shenwan level-1 industry (POLICY_C33 section 3)", "before 2018, industry unknown or without a word; 0 and no flag"),
}
STATE_COLUMNS = tuple(f"{name}_tercile" for name in sorted(STATES))


def columns(switches: Mapping[str, bool]) -> dict[str, Column]:
    """丙 and 丁 in their order. ``switches`` names every item that waits for its own data gate, and whether it has passed."""
    if set(switches) != set(GATED) or not all(type(on) is bool for on in switches.values()):
        raise ValueError(f"the switches are not true or false for {sorted(GATED)}")
    daily = [Column(f"{name}{end}", FLOWS, flagged=True, listed="on_margin_list") for name in DAILY for end in ("", f"_change_{CHANGE}")]
    return {c.name: c for c in (*(w.column for w in WINDOWS.values()), *daily, Column("on_margin_list", FLOWS, flagged=True), *(c for name, c in GATED.items() if switches[name]))}


def definitions() -> pd.DataFrame:
    """What each column of 丙, 丁 and 己 is, in the names of ``factors/fields.py``: the table of the registration, whose source is the code above."""
    rows = [(w.column.group, w.column.name, w.zh, w.formula, w.missing, w.column.among) for w in WINDOWS.values()]
    for name, (zh, text, _) in DAILY.items():
        rows += [(FLOWS, name, zh, text, "either part is missing", ALL),
                 (FLOWS, f"{name}_change_{CHANGE}", f"{zh}：较 {CHANGE} 日前的变化", f"{text}, less the same {CHANGE} sessions before", "it is missing on either day", ALL)]
    rows.append((FLOWS, "on_margin_list", "是否两融标的", "on_margin_list", "the exchange published no list that day", ALL))
    rows += [(FLOWS, name, zh, text, why, GATED[name].among) for name, (zh, text, why) in GATED_TEXTS.items()]
    rows += [(MARKET, f"{name}_tercile", f"市场状态 {name}：近 {STATE_DAYS} 日平均在过去 {STATE_HISTORY} 日的三分位",
              f"x = mean({name}, {STATE_DAYS}); p = (rank of today's x among its last {STATE_HISTORY} values, today included, ties averaged, - 0.5) / {STATE_HISTORY}; -1 if p < 1/3, 1 if p > 2/3, else 0",
              "never; too short a history is an error", NONE) for name in sorted(STATES)]
    rows += [("前馈网络", "normalised_layers", "批标准化的三个隐层", "no constant before the batch normalisation, which subtracts it again in fitting and in scoring; each has its scale and shift, and the output layer its constant",
              "a missing input is 0, the middle, and has its flag beside it", NONE),
             ("GRU", "bars", "近 60 个交易日的收、开、高、低、均价与成交量", "adjusted; prices over the adjusted close of the signal day, volume over the volume of the signal day; less the median, over 1.4826 median absolute deviations of the training window, cut at 3",
              "a halted day has the last price and volume 0; before the listing, or without a bar that nobody explains: 0 after the scaling, the middle", NONE)]
    return pd.DataFrame(rows, columns=["group", "column", "name_zh", "formula", "missing_when", "compared_with"])


def _total(x: np.ndarray, days: int) -> np.ndarray:
    """Sums over the last ``days`` sessions, missing at the start. Nothing is subtracted, so what has left the window or comes later leaves no trace."""
    empty = np.full((len(x), min(days - 1, x.shape[1])), np.nan)
    return empty if x.shape[1] < days else np.concatenate([empty, _sliding_sum(torch.as_tensor(x), days, 0, 1).numpy()], axis=1)


def over_window(window: Window, fields: Grids) -> np.ndarray:
    """The column on every session of ``fields``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        top = np.asarray(window.top(fields), dtype=np.float64)
        bottom = np.ones_like(top) if window.bottom is None else np.asarray(window.bottom(fields), dtype=np.float64)
        known = np.isfinite(top) & np.isfinite(bottom)
        above, below, count = (_total(np.where(known, x, 0.0), window.days) for x in (top, bottom, np.ones_like(top)))
        return np.where((count >= MEASURED * window.days) & (below > 0), above / below, np.nan)


def balances(fields: Grids) -> dict[str, np.ndarray]:
    out = {}
    for name, (_, _, value) in DAILY.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.asarray(value(fields), dtype=np.float64)
        before = np.concatenate([np.full((len(x), CHANGE), np.nan), x[:, :-CHANGE]], axis=1)[:, :x.shape[1]]
        out |= {name: x, f"{name}_change_{CHANGE}": x - before}
    return out


# -- 己 --------------------------------------------------------------------------------------------------

def terciles(state: np.ndarray) -> np.ndarray:
    """In which third of its last 750 values the 20-session mean of a state lies: -1, 0, 1; missing without that history."""
    means, out = _total(np.asarray(state, dtype=np.float64)[None], STATE_DAYS)[0] / STATE_DAYS, np.full(len(state), np.nan)
    for t in range(STATE_DAYS + STATE_HISTORY - 2, len(state)):
        past = means[t - STATE_HISTORY + 1:t + 1]
        if np.isfinite(past).all():
            place = ((past < past[-1]).sum() + (past == past[-1]).sum() / 2) / STATE_HISTORY
            out[t] = -1.0 if place < 1 / 3 else 1.0 if place > 2 / 3 else 0.0
    return out


# -- the items of ALPHA_C36 ------------------------------------------------------------------------------

def newest(rows: pd.DataFrame, symbols: pd.Index, sessions: pd.DatetimeIndex) -> np.ndarray:
    """Which row (by position) holds the newest report known on each session: stocks x sessions, -1 before the first.

    ``rows``: one for each ``symbol`` and ``report_period``, used from ``available_at`` on. A report that arrives after a newer one changes nothing.
    """
    order = rows.reset_index(drop=True).sort_values(["symbol", "available_at", "report_period"], kind="stable")
    before = order.groupby("symbol")["report_period"].cummax().groupby(order["symbol"]).shift()
    order = order[before.isna() | (order["report_period"] > before)]
    row, column = symbols.get_indexer(order["symbol"]), sessions.searchsorted(order["available_at"].to_numpy())
    inside, out = (row >= 0) & (column < len(sessions)), np.full((len(symbols), len(sessions)), -1, dtype=np.int64)
    np.maximum.at(out, (row[inside], column[inside]), np.arange(len(order))[inside])                # within a stock the later row is the newer report
    out = np.maximum.accumulate(out, axis=1)
    return np.where(out >= 0, np.append(order.index.to_numpy(), -1)[out], -1)


def _at(values: pd.Series, row: np.ndarray) -> np.ndarray:
    return np.append(values.to_numpy(dtype=float), np.nan)[row]                                     # row -1: the missing value at the end


def quarters(rows: pd.DataFrame, symbols: pd.Index, sessions: pd.DatetimeIndex) -> np.ndarray:
    """Number of the quarter of the newest report known on each session."""
    return _at(quarter_number(rows["report_period"]), newest(rows, symbols, sessions))


def before_it(counted: pd.DataFrame) -> pd.DataFrame:
    """Of each report the latest one of an earlier period that was public no later than it: the one that the table's ``ratio_to_previous`` compares with. ``counted``: the reports with a number, in order."""
    by, back = counted.groupby("symbol")[["report_period", "available_at", "same_number_quarters_ago"]], 1
    out = by.shift()
    while (late := out["available_at"] > counted["available_at"]).any():
        back += 1
        out.loc[late] = by.shift(back).loc[late]
    return out


def holder_items(reports: pd.DataFrame, market_cap: np.ndarray, listed: pd.Series, symbols: pd.Index, sessions: pd.DatetimeIndex) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Items 1, 2 and 6 of ALPHA_C36 from the numbers of shareholders, and the quarter of the newest report of each session."""
    r = reports.sort_values(["symbol", "report_period"], kind="stable").reset_index(drop=True)
    if r.duplicated(["symbol", "report_period"]).any():
        raise ValueError("two reports of one stock and period")
    r["holders"] = r["holders"].astype("Float64").where(r["quality_status"].eq("OK")).astype(float)
    counted = r[r["holders"] > 0]
    then = before_it(counted)
    near = (counted["report_period"] - then["report_period"]).dt.days <= 200
    copied = counted["same_number_quarters_ago"].notna() | then["same_number_quarters_ago"].notna()
    ratio = counted["ratio_to_previous"].astype(float)
    r["change"] = np.log(ratio.where((ratio > 0) & near & ~copied)).reindex(r.index)
    lag, number = (r["ann_date"] - r["report_period"]).dt.days, quarter_number(r["report_period"])
    last_year = pd.DataFrame({"lag": lag.to_numpy(float), "available_at": r["available_at"].to_numpy()}, index=pd.MultiIndex.from_arrays([r["symbol"], number + 4]))
    last_year = last_year.reindex(pd.MultiIndex.from_arrays([r["symbol"], number])).reset_index(drop=True)
    r["earlier"] = last_year["lag"].where(last_year["available_at"] <= r["available_at"]) - lag

    row = newest(r, symbols, sessions)
    quarter = _at(number, row)
    late = quarter < last_due(pd.Series(sessions)).to_numpy()
    age = (sessions.to_numpy() - listed.reindex(symbols).to_numpy(dtype="datetime64[ns]")[:, None]) / np.timedelta64(1, "D")
    with np.errstate(divide="ignore", invalid="ignore"):
        values = {"holders_number_change": np.where(age >= 365, _at(r["change"], row), np.nan), "value_per_holder": np.log(market_cap / _at(r["holders"], row)), "report_earlier": _at(r["earlier"], row)}
    return {name: np.where(late | ~np.isfinite(x), np.nan, x) for name, x in values.items()}, quarter


def notice_items(notices: pd.DataFrame, symbols: pd.Index, sessions: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Items 7 to 10 of ALPHA_C36: 1 or 0. A notice counts from the first session after the calendar day of its ``available_at``.

    ``notices``: ``symbol``, ``available_at``, ``kind``, ``classes`` joined by ``||``, ``stage``. ``sessions`` must reach back a year before the first that is used.
    """
    own = notices[notices["kind"].eq("notice")]
    published = pd.to_datetime(own["available_at"]).dt.normalize()
    row, column = symbols.get_indexer(own["symbol"]), sessions.searchsorted(published.to_numpy(), side="right")
    inside = (row >= 0) & (column < len(sessions))
    row, column, day = row[inside], column[inside], published.to_numpy().astype("datetime64[D]").astype(np.int64)[inside]
    stage, classes = own["stage"].fillna("").to_numpy()[inside], [set(text.split("||")) for text in own["classes"].fillna("").to_numpy()[inside]]

    def last(chosen: np.ndarray, value: np.ndarray) -> np.ndarray:
        """The value of the last such notice that counts on a session, a very early one before the first."""
        out = np.full((len(symbols), len(sessions)), -10 ** 6, dtype=np.int64)
        np.maximum.at(out, (row[chosen], column[chosen]), value[chosen])
        return np.maximum.accumulate(out, axis=1)

    def of(*names: str) -> np.ndarray:
        return np.array([not found.isdisjoint(names) for found in classes], dtype=bool)

    def recent(chosen: np.ndarray, back: int) -> np.ndarray:
        return np.arange(len(sessions)) - last(chosen, column) < back

    plan, done = of("reduction_plan"), of("reduction_done") & np.isin(stage, ("ended", "result"))
    return {"reduction_running": (recent(plan, HALF_YEAR) & (last(done, day) <= last(plan, day))).astype(np.float64),
            "company_buying": recent(of("buyback_plan", "holding_increase") & (stage != "ended"), HALF_YEAR).astype(np.float64),
            "inquiry": recent(of("exchange_inquiry"), YEAR).astype(np.float64), "investigation": recent(of("investigation_penalty"), YEAR).astype(np.float64)}


def attention(news: pd.DataFrame, industry: np.ndarray, sessions: pd.DatetimeIndex) -> np.ndarray:
    """The surprise of the stock's industry from 2018 on. ``news``: ``trade_date``, ``industry`` (the code of ``Fields``) and ``u28``."""
    news = news[news["trade_date"] >= pd.Timestamp(NEWS["industry_attention"].since, 1, 1)]
    wide, out = news.pivot(index="trade_date", columns="industry", values="u28").reindex(sessions), np.full(industry.shape, np.nan)
    for code in wide.columns:
        out = np.where(industry == code, wide[code].to_numpy(dtype=float), out)
    return out


# -- places (section 4) ----------------------------------------------------------------------------------

def tenths(market_cap: np.ndarray, universe: np.ndarray) -> np.ndarray:
    """Tenth of the market value within the whole universe of the day, 0 to 9; -1 outside or without a value."""
    out = np.full(universe.shape, -1, dtype=np.int64)
    row, column = np.nonzero(universe)
    cap = pd.Series(market_cap[row, column]).groupby(column)
    n, place = cap.transform("count").to_numpy(), cap.rank().to_numpy()
    out[row, column] = np.where(np.isfinite(place), (np.nan_to_num(place, nan=0.5) - 0.5) * 10 // np.maximum(n, 1), -1)
    return out


def places(values: np.ndarray, universe: np.ndarray, group: np.ndarray | None = None, smallest: int = SMALLEST) -> np.ndarray:
    """(rank - 0.5) / n - 0.5 within the universe of the session, ties at their average; what is missing stays missing.

    With a ``group`` (stocks x sessions; missing or below 0 belongs to none, and then the value counts as missing) only within it; among fewer than ``smallest`` stocks everybody is in the middle.
    """
    row, column = np.nonzero(universe)
    own, key = pd.Series(np.asarray(values)[row, column].astype(np.float64)), column.astype(np.int64)
    own = own.where(np.isfinite(own))
    if group is not None:
        inner = np.nan_to_num(np.asarray(group, dtype=np.float64)[row, column], nan=-1.0).astype(np.int64)
        own, key = own.where(inner >= 0), key * (int(inner.max(initial=0)) + 1) + np.maximum(inner, 0)
    grouped = own.groupby(key)
    size = grouped.transform("count").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        place = (grouped.rank().to_numpy() - 0.5) / size - 0.5
    if group is not None:
        place = np.where((size < smallest) & own.notna().to_numpy(), 0.0, place)
    out = np.full(universe.shape, np.nan)
    out[row, column] = place
    return out


def less_exchange(values: np.ndarray, universe: np.ndarray, exchange: np.ndarray) -> np.ndarray:
    """An event less the mean of the stocks of the same exchange on that day."""
    out = np.full(universe.shape, np.nan)
    for name in np.unique(exchange):
        own = universe & (exchange == name)[:, None]
        out = np.where(own, values - np.where(own, values, 0.0).sum(0) / np.maximum(own.sum(0), 1), out)
    return out


def packed(x: np.ndarray) -> np.ndarray:
    if np.nanmax(np.abs(x), initial=0.0) > 1:
        raise ValueError("a place lies outside -1 to 1")
    return np.where(np.isfinite(x), np.rint(np.nan_to_num(x) * SCALE), MISSING).astype(np.int16)


def unpacked(x: np.ndarray) -> np.ndarray:
    return np.where(x == MISSING, 0, x).astype(np.float32) / np.float32(SCALE)


# -- the finished tables of 甲 and 乙 ---------------------------------------------------------------------

def catalogue(path: Path) -> dict[str, list[str]]:
    """The columns of 甲 and 乙 that the item-by-item table brings in. Behind those of 甲 stands the age of the reports, which is no item."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if bad := set(table["verdict"]) - {"in", "same", "out"}:
        raise ValueError(f"no such verdict: {sorted(bad)}")
    here, out = set(columns(dict.fromkeys(GATED, True))), {COMPANY: [], PUBLISHED: []}
    for group, names in table.loc[table["verdict"].eq("in"), ["group", "columns"]].itertuples(index=False):
        if group == FLOWS and names and set(names.split()) <= here:
            continue                             # computed in this file
        if group not in out or not names.split():
            raise ValueError(f"an item of the catalogue has no group or a column nobody computes: {group} {names}")
        out[group] += [name for name in names.split() if name not in out[group]]
    out[COMPANY] = [*(name for name in out[COMPANY] if name != AGE), AGE]
    if twice := (set(out[COMPANY]) & set(out[PUBLISHED])) | (here & {*out[COMPANY], *out[PUBLISHED]}):
        raise ValueError(f"columns of two groups: {sorted(twice)}")
    return out


def column_of(path: Path, row: str) -> str:
    """The one column behind an item of the table, named by its list and number: "HQZ B.2.2.1"."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    found = table.loc[(table["list"] + " " + table["no"]).eq(row) & table["verdict"].eq("in"), "columns"].str.split().sum() or []
    if len(found) != 1:
        raise ValueError(f"{row} is not one column of the catalogue: {found}")
    return found[0]


@dataclass(frozen=True)
class Tables:
    """甲 and 乙 on the grid of a study, and the quarter of the newest report behind 甲."""
    values: Mapping[str, Mapping[str, np.ndarray]]
    quarter: np.ndarray


class _Placed(Mapping):
    """Arrays read from disk one by one, on the grid of the study."""

    def __init__(self, stored: Mapping[str, np.ndarray], row: np.ndarray, column: np.ndarray, names: Iterable[str]):
        self.stored, self.row, self.column, self.names = stored, row, column, tuple(names)

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self.names:
            raise KeyError(name)
        return np.asarray(self.stored[name])[np.ix_(self.row, self.column)]

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)


def read_tables(data: Path, named: Mapping[str, tuple[Path, str]], wanted: Mapping[str, Sequence[str]], symbols: pd.Index, sessions: pd.DatetimeIndex) -> Tables:
    """The one place where the two tables are read. ``named``: the file of 甲 and the manifest of 乙, each with the sha256 that the registration gives; the manifest names every file of 乙
    by its own. The loaders refuse any other; a table with other columns than the catalogue's is refused here."""
    from quantagent.factors import company_items, published_items

    for group, module in ((COMPANY, company_items), (PUBLISHED, published_items)):
        lost, more = (sorted(a - b) for a, b in ((set(wanted[group]), set(module.ITEMS)), (set(module.ITEMS), set(wanted[group]))))
        if lost or more:
            raise ValueError(f"the table of {group} is not that of the catalogue: it lacks {lost} and has {more} besides")
    (events_file, digest), (manifest, whole) = named[COMPANY], named[PUBLISHED]
    if events_file.name != "company_events.parquet":
        raise ValueError(f"the table of {COMPANY} is company_events.parquet, not {events_file.name}")
    own = {name: np.asarray(x, dtype=np.float32)                               # as 乙 is stored and as control 3 reads both
           for name, x in company_items.load(data, symbols, sessions, wanted[COMPANY], str(events_file.parent.relative_to(data)), digest).items()}
    events = pd.read_parquet(events_file, columns=["symbol", "available_at", "report_period"]).dropna()
    events = events[events["available_at"] <= sessions[-1]]                # with cut sessions nothing later is looked at
    first = events.sort_values("available_at", kind="stable").drop_duplicates(["symbol", "report_period"])
    items = published_items.load(manifest.parent, whole, manifest.name)
    row, column = items.symbols.get_indexer(symbols), items.sessions.get_indexer(sessions)
    if (row < 0).any() or (column < 0).any():
        raise ValueError(f"the table of {PUBLISHED} lacks stocks or sessions of the study")
    return Tables({COMPANY: own, PUBLISHED: _Placed(items.values, row, column, wanted[PUBLISHED])}, quarters(first, symbols, sessions))


# -- writing and reading ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Sources:
    """What 丁 needs beside the fields of the first round's store. A table may be left out while its items are switched off."""
    listed: pd.Series                            # listing date by symbol
    holders: pd.DataFrame | None = None
    notices: pd.DataFrame | None = None
    news: pd.DataFrame | None = None


class _Fields(dict):
    """The store's fields on some sessions, read when first asked for."""

    def __init__(self, store: Store, first: int, last: int):
        super().__init__()
        self.store, self.span = store, slice(first, last + 1)

    def __missing__(self, name: str) -> np.ndarray:
        self[name] = np.array(self.store[name][:, self.span], dtype=np.float64)
        return self[name]


def own_values(store: Store, sources: Sources, switches: Mapping[str, bool], first: int, last: int) -> Iterator[Values]:
    """丙 and 丁 on the sessions ``first`` to ``last``, one after the other. Nothing after ``last`` is read."""
    wanted, start = columns(switches), max(0, first - LONGEST - CHANGE)
    keep, held = first - start, _Fields(store, start, last)
    for name, window in WINDOWS.items():
        yield window.column, over_window(window, held)[:, keep:], None
        if window.column.group == INTRADAY and window.days == 20:                  # its field is not needed again
            held.pop(name.removesuffix("_20"), None)
    for name, x in {**balances(held), "on_margin_list": held["on_margin_list"]}.items():
        yield wanted[name], x[:, keep:], None
    symbols, days, span = store.symbols, store.sessions[first:last + 1], slice(first, last + 1)
    if on := [name for name in GATED if switches[name] and getattr(sources, "holders" if name in HOLDERS else "notices" if name in NOTICES else "news") is None]:
        raise ValueError(f"no table for {on}")
    if any(switches[name] for name in HOLDERS):
        cap, universe = np.array(store["market_cap"][:, span], dtype=np.float64), np.asarray(store["universe"][:, span])
        values, quarter = holder_items(sources.holders, cap, sources.listed, symbols, days)
        size = tenths(cap, universe)
        both = np.where(np.isfinite(quarter) & (size >= 0), quarter * 10 + size, np.nan)
        yield from ((HOLDERS[name], x, both if HOLDERS[name].among == QUARTER_AND_SIZE else quarter) for name, x in values.items() if switches[name])
    if any(switches[name] for name in NOTICES):
        found = notice_items(sources.notices, symbols, store.sessions[:last + 1])
        yield from ((NOTICES[name], x[:, first:], None) for name, x in found.items() if switches[name])
    for name, column in NEWS.items():
        if switches[name]:
            yield column, attention(sources.news, np.asarray(store["industry"][:, span]), days), None


def every_value(store: Store, tables: Tables, sources: Sources, switches: Mapping[str, bool], first: int, last: int) -> Iterator[Values]:
    """甲 to 丁. The arrays of ``tables`` end with session ``last`` and start with session ``first`` or earlier."""
    for group, values in tables.values.items():
        for name in values:
            quarterly = group == COMPANY and name != AGE
            yield (Column(name, group, QUARTER if quarterly else ALL, group == COMPANY), values[name][:, first - last - 1:],
                   tables.quarter[:, first - last - 1:] if quarterly else None)
    yield from own_values(store, sources, switches, first, last)


def placed(column: Column, values: np.ndarray, group: np.ndarray | None, universe: np.ndarray, exchange: np.ndarray) -> np.ndarray:
    return packed(less_exchange(values, universe, exchange) if column.among == EXCHANGE else places(values, universe, group))


def build(folder: Path, store: Store, tables: Tables, sources: Sources, switches: Mapping[str, bool], dropped: Sequence[str]) -> dict:
    """Writes the ranks of 甲 to 丁, their flags and the states from the first training day on. What is in, what is left out and why is returned and kept as ``columns.json``.

    Of 甲 and 乙 the items in ``dropped`` are left out, by name: their own coverage gates decide. What is counted here checks that: another set stops the run. Of 丙 and 丁 the count decides."""
    first, last = int(store.sessions.searchsorted(TRAINING_FROM)), len(store.sessions) - 1
    days, universe, exchange = store.sessions[first:], np.asarray(store["universe"][:, first:]), store.symbols.str[-2:].to_numpy()
    years, own = days.year.to_numpy(), columns(switches)
    can = {name: universe & (np.asarray(store[name][:, first:]) == 1) if name else universe for name in {c.listed for c in own.values()} | {""}}
    folder.mkdir(parents=True, exist_ok=True)
    most = 2 * (sum(map(len, tables.values.values())) + len(own))                  # every column and a flag for each; what is not used takes no space
    files = {y: np.lib.format.open_memmap(folder / f"hybrid_{y}.npy", "w+", np.int16, (most, len(store.symbols), int((years == y).sum()))) for y in np.unique(years).tolist()}
    kept: list[dict] = []
    left_out: dict[str, dict] = {}
    against: dict[str, float | None] = {}
    missing: dict[str, tuple[np.ndarray, list[str]]] = {}

    def put(name: str, group: str, x: np.ndarray, **more: object) -> None:
        for year, file in files.items():
            file[len(kept)] = x[:, years == year]
        kept.append({"name": name, "group": group, **more})

    for column, values, group in every_value(store, tables, sources, switches, first, last):
        x, could = placed(column, values, group, universe, exchange), can[column.listed]
        covered = {year: round(float(((x != MISSING) & could)[:, years == year].sum() / max(could[:, years == year].sum(), 1)), 5) for year in files if year >= column.since}
        few, ruled = not covered or min(covered.values()) < COVERED, column.group in (COMPANY, PUBLISHED)
        if ruled and few != (column.name in dropped):
            against[column.name] = min(covered.values(), default=None)
        if column.name in dropped if ruled else few:
            left_out[column.name] = {"group": column.group, "coverage": covered}
            continue
        put(column.name, column.group, x, compared_with=column.among, coverage=covered)
        if column.flagged:
            lost = np.packbits((x == MISSING) & universe)
            missing.setdefault(hashlib.sha256(lost).hexdigest(), (lost, []))[1].append(column.name)
    if against or (strange := set(dropped) - set(left_out)):
        raise ValueError(f"the items left out are not those of the gates of {COMPANY} and {PUBLISHED}: they leave out {sorted(dropped)}, and the least coverage of a year counted here is another for {against or sorted(strange)}")
    for lost, names in missing.values():         # one flag for all that are missing in the same cells, whatever their group
        if lost.any():
            put(f"missing_{names[0]}", FLAGS, packed(places(np.unpackbits(lost, count=universe.size).reshape(universe.shape), universe)), of=names)
    for file in files.values():
        file.flush()
    states = np.stack([terciles(store[name][0]) for name in sorted(STATES)])[:, first:]
    if not np.isfinite(states).all():
        raise ValueError("a state of the market has too little history")
    np.save(folder / "states.npy", states.astype(np.float32))
    said = {"first session": str(days[0].date()), "sessions": len(days), "columns": kept, "states": list(STATE_COLUMNS), "left out": left_out}
    (folder / "columns.json").write_text(json.dumps(said, indent=1, ensure_ascii=False))
    return said


class Inputs:
    """What ``build`` has written, read by day. Days are positions in the sessions of the study's store."""

    def __init__(self, folder: Path, store: Store):
        self.folder, self.store = folder, store
        self.said = json.loads((folder / "columns.json").read_text())
        self.place = {c["name"]: n for n, c in enumerate(self.said["columns"])}
        self.group = {c["name"]: c["group"] for c in self.said["columns"]}
        if len(self.place) < len(self.said["columns"]):
            raise ValueError("two columns have one name")
        self.first = int(store.sessions.get_loc(pd.Timestamp(self.said["first session"])))

    def without(self, *groups: str) -> list[str]:
        """The columns that a model without these groups still has. The flags and the age of the reports always stay."""
        if unknown := set(groups) - {COMPANY, PUBLISHED, INTRADAY, FLOWS}:
            raise ValueError(f"no such group here: {unknown}")
        return [name for name in self.place if self.group[name] not in groups or name == AGE]

    @cached_property
    def _start(self) -> dict[int, int]:
        years = self.store.sessions.year.to_numpy()
        return {int(y): max(self.first, int((years == y).argmax())) for y in np.unique(years[self.first:])}

    def raw(self, days: np.ndarray, name: str) -> np.ndarray:
        """One column as it is stored, stocks x ``days``."""
        years, out = self.store.sessions[days].year.to_numpy(), []
        for year in np.unique(years):
            at = np.asarray(days)[years == year] - self._start[int(year)]
            if (at < 0).any():
                raise ValueError("a day before the first session of the inputs")
            out.append(np.asarray(np.load(self.folder / f"hybrid_{year}.npy", mmap_mode="r")[self.place[name]])[:, at])
        return np.concatenate(out, axis=1)

    def read(self, days: np.ndarray, names: Sequence[str]) -> np.ndarray:
        """Columns x stocks x ``days`` (rising), float32, 0 where missing."""
        out = np.empty((len(names), len(self.store.symbols), len(days)), dtype=np.float32)
        for n, name in enumerate(names):         # one at a time: a year of all of them together does not fit
            out[n] = unpacked(self.raw(days, name))
        return out

    def states(self, days: np.ndarray, universe: np.ndarray) -> np.ndarray:
        """States x stocks x ``days``: the same number for every stock of the universe, 0 for the others."""
        x = np.load(self.folder / "states.npy")[:, np.asarray(days) - self.first]
        return np.where(universe, x[:, None, :], np.float32(0)).astype(np.float32)


def as_known_on(day: int, inputs: Inputs, store: Store, tables: Tables, sources: Sources, switches: Mapping[str, bool]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Control 3: every column and state of ``inputs`` on session ``day`` once more, as ``read`` and ``states`` would give them, and the names of those that differ.

    ``store``, ``tables`` and ``sources`` are cut by the caller: what became known after that session is in none of them.
    """
    if len(store.sessions) != day + 1:
        raise ValueError("the data of the control do not end on its day")
    universe, exchange = np.asarray(store["universe"][:, day:]), store.symbols.str[-2:].to_numpy()
    now = {column.name: placed(column, values, group, universe, exchange) for column, values, group in every_value(store, tables, sources, switches, day, day)}
    for column in inputs.said["columns"]:
        if column["group"] == FLAGS:
            lost = (now[column["of"][0]] == MISSING) & universe
            if any((((now[name] == MISSING) & universe) != lost).any() for name in column["of"]):
                raise ValueError(f"the columns of {column['name']} are no longer missing together")
            now[column["name"]] = packed(places(lost, universe))
    again = np.stack([unpacked(now[name]) for name in inputs.place])
    states = np.where(universe, np.stack([terciles(store[name][0])[-1:] for name in sorted(STATES)])[:, None, :], 0).astype(np.float32)
    differ = [name for name in inputs.place if not np.array_equal(now[name], inputs.raw(np.array([day]), name))]
    return again, states, differ + [name for name, a, b in zip(STATE_COLUMNS, states, inputs.states(np.array([day]), universe)) if not np.array_equal(a, b)]


__all__ = ["AGE", "COMPANY", "Column", "FLAGS", "FLOWS", "GATED", "INTRADAY", "Inputs", "MARKET", "MISSING", "OWN", "PUBLISHED", "STATE_COLUMNS", "Sources", "Tables", "WINDOWS", "as_known_on",
           "attention", "build", "catalogue", "columns", "definitions", "holder_items", "less_exchange", "newest", "notice_items", "over_window", "packed", "places", "quarters", "read_tables",
           "tenths", "terciles", "unpacked"]
