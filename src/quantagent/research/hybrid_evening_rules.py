"""May the hybrid score this evening? Rule 3 of ALPHA_C37 section 12 as code: the model is asked only about a state of the data that it has seen.

``may_be_scored`` is a pure function of what is known of the evening (``Seen``) and of the figures of the study's own days (configs/hybrid_evening_reference.json, made by ``scripts/hybrid_evening.py reference``).
Every limit stands in section 12; none is chosen here. Nothing here knows a score, a label or a return.
"""
from __future__ import annotations

import datetime
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: the limits of section 12 (3), which are to be read beside its text and changed only with it
COVERED, QUANTILE = 0.60, 0.01                   # a column below both this coverage and the 1 % quantile of its own on the study's days
FEW, MANY = 0.01, 0.10                           # shares of the universe: up to the first as usual; up to the second with a mark; beyond it no score
MINUTE_SESSIONS, MINUTES_MAY_LACK = 5, 1
LIST_BACK = 5                                    # sessions back to which the last published list of margin stocks is looked up when that of the day is not there
REPORTS, COUNTS = "reports", "holder_counts"


@dataclass(frozen=True)
class Seen:
    """What is known of an evening before it is scored. ``behind``: the sources that had not answered up to where they had to, with the last day for which they had."""
    day: pd.Timestamp
    universe: int                                # stocks that would be scored
    absent: int                                  # stocks of the universe of the session before that have no daily bar on the day
    coverage: Mapping[str, float]                # of every column of the model but flags and states, among the stocks that can have a value
    minutes: Sequence[bool]                      # of the last five sessions, the day last: whether there are minute bars
    torn: Mapping[str, int] = field(default_factory=dict)                     # of each flag that stands for several columns, the stocks that lack some of them only
    behind: Mapping[str, pd.Timestamp] = field(default_factory=dict)
    unread: Mapping[str, int] = field(default_factory=dict)                   # of the reports or the shareholder counts, the stocks with one that the official list of disclosures has and we have not read


@dataclass(frozen=True)
class Reason:
    zh: str
    en: str


@dataclass(frozen=True)
class Answer:
    """``against``: why there is no score; without any there is one. ``marks``: what must stand on the list. ``told``: what was missing and changes nothing."""
    against: tuple[Reason, ...]
    marks: tuple[Reason, ...]
    told: tuple[Reason, ...]

    @property
    def score(self) -> bool:
        return not self.against

    def as_dict(self) -> dict:
        return {"score": self.score, **{name: [vars(x) for x in getattr(self, name)] for name in ("against", "marks", "told")}}


NAMED = {"reports": ("财报", "company reports"), "readings": ("财报里的数字", "figures of the reports"), "rests": ("财报里补读的数字", "figures of the reports that were read later"), "holder_counts": ("股东户数", "numbers of shareholders"),
         "margin": ("融资融券", "margin trading"), "block_trades": ("大宗交易", "block trades"), "unusual": ("龙虎榜", "the exchange's list of unusual trading"), "institutions": ("龙虎榜机构席位", "trades of institutions on that list"),
         "holders": ("股东增减持", "trades of large shareholders"), "intraday": ("分钟线", "minute bars")}


def _share(x: float) -> str:
    return f"{100 * x:.2f}%"


def may_be_scored(seen: Seen, reference: Mapping) -> Answer:
    """``reference``: what ``reference`` has made, ``{"coverage": {column: 1 % quantile}, "already on the newer one": {"reports" | "holder_counts": {"01-31": share}}}``."""
    if seen.universe <= 0 or len(seen.minutes) != MINUTE_SESSIONS:
        raise ValueError("an evening without stocks, or without its last five sessions")
    if unknown := sorted(set(seen.coverage) - set(reference["coverage"])):
        raise ValueError(f"nobody has measured the usual coverage of {unknown}")
    against, marks, told = [], [], []

    if seen.absent:
        share = seen.absent / seen.universe
        (against if share > FEW else told).append(Reason(f"有 {seen.absent} 只股票当天应有日线而没有，相当于可打分股票的 {_share(share)}（上限 1%）。",
                                                         f"{seen.absent} stocks should have a daily bar today and have none, {_share(share)} of the stocks that can be scored (limit 1%)."))

    lost = sum(not there for there in seen.minutes)
    if not seen.minutes[-1]:
        against.append(Reason("当天没有分钟线，而近 5 日各列都要用到它。", "There are no minute bars of today, and every column over five days needs them."))
    elif lost > MINUTES_MAY_LACK:
        against.append(Reason(f"最近 5 个交易日里有 {lost} 天没有分钟线，最多只能缺 1 天。", f"{lost} of the last 5 sessions have no minute bars; only 1 may be missing."))
    elif lost:
        marks.append(Reason("分钟线不全：最近 5 个交易日里缺 1 天。", "Minute bars incomplete: 1 of the last 5 sessions is missing."))

    few = {name: x for name, x in seen.coverage.items() if x < COVERED and x < reference["coverage"][name]}
    if few:
        some = sorted(few, key=few.get)[:3]
        figures = [f"{name} {_share(few[name])} / {_share(reference['coverage'][name])}" for name in some]
        against.append(Reason(f"有 {len(few)} 列数据，今天有数的股票太少：不到 60%，也低于研究期间几乎所有日子。最少的是（今天 / 研究期间的低位）：{'；'.join(figures)}。",
                              f"{len(few)} columns have a value for too few stocks today: below 60%, and below nearly every day of the study. The lowest (today / low end of the study): {'; '.join(figures)}."))

    for name in (REPORTS, COUNTS):
        zh, en = NAMED[name]
        if name in seen.unread:
            share, how = seen.unread[name] / seen.universe, ("按官方披露名单数出", "counted from the official list of disclosures")
        elif name in seen.behind:
            usual = reference["already on the newer one"][name].get(f"{seen.day:%m-%d}")
            if usual is None:
                against.append(Reason(f"{zh}只取到 {seen.behind[name].date()}，没有官方披露名单，这个日期也没有往年的占比可用，无法知道缺多少。",
                                      f"The {en} were fetched up to {seen.behind[name].date()} only; there is no official list of disclosures and no figure of earlier years for this date, so nobody knows how many are missing."))
                continue
            share, how = usual, ("没有官方名单，取 2019–2025 年同一天的最大占比", "no official list: the largest share on the same date in 2019 to 2025")
        else:
            continue
        if share > MANY:
            against.append(Reason(f"可能有 {_share(share)} 的股票已经公布了新的{zh}，而我们没有读到（上限 10%；{how[0]}）。", f"Up to {_share(share)} of the stocks may have published newer {en} that we have not read (limit 10%; {how[1]})."))
        elif share > FEW:
            marks.append(Reason(f"{zh}不全：可能有 {_share(share)} 的股票已经公布新的一期而我们没有读到（{how[0]}）。", f"{en[0].upper()}{en[1:]} incomplete: up to {_share(share)} of the stocks may have published newer ones that we have not read ({how[1]})."))
        else:
            told.append(Reason(f"{zh}：没有读到的最多占 {_share(share)}，在 1% 以内（{how[0]}）。", f"{en[0].upper()}{en[1:]}: at most {_share(share)} of the stocks are unread, within 1% ({how[1]})."))

    for flag, n in seen.torn.items():
        if n:
            share = n / seen.universe
            (against if share > FEW else told).append(Reason(f"共用标志“{flag}”的几列，在 {n} 只股票（{_share(share)}）上只缺了一部分；这些股票的这几列全部按缺失处理（上限 1%）。",
                                                             f"Of the columns that share the flag {flag}, {n} stocks ({_share(share)}) lack only some; for these stocks all of them count as missing (limit 1%)."))

    for name, last in seen.behind.items():
        if name not in (REPORTS, COUNTS):
            zh, en = NAMED[name]
            told.append(Reason(f"{zh}只取到 {last.date()}；之后记为缺失，不当作“没有发生”。", f"{en[0].upper()}{en[1:]}: fetched up to {last.date()} only; what came later counts as missing, not as nothing."))
    return Answer(tuple(against), tuple(marks), tuple(told))


# -- what is seen, on an evening and on the days of the study in the same way --------------------------------

def last_list(on: np.ndarray) -> np.ndarray:
    """Who is a margin stock, stocks x sessions: where an exchange has published no list, by the last one of the sessions before (``LIST_BACK``)."""
    frame = pd.DataFrame(np.asarray(on).T).ffill(limit=LIST_BACK)
    return frame.to_numpy().T == 1


def coverage(there: np.ndarray, could: np.ndarray) -> np.ndarray:
    """Share of the stocks that can have a value which have one, by session. Where nobody can, nothing is covered."""
    return (there & could).sum(0) / np.maximum(could.sum(0), 1)


def on_the_newer_one(newest: pd.DataFrame, universe: pd.DataFrame, years: Sequence[int]) -> dict[str, float]:
    """For each day from 1 January to 30 April the largest share, over ``years``, of the universe whose newest report is already one of the year's end or later.
    ``newest``: symbol, report_period, available_at; ``universe``: sessions x symbols. A day that a year lacks has the state of the day before."""
    out: dict[str, float] = {}
    first = {year: newest[newest["report_period"] >= pd.Timestamp(year - 1, 12, 31)].groupby("symbol")["available_at"].min() for year in years}
    for n in range(121):                         # of a leap year
        date = datetime.date(2020, 1, 1) + datetime.timedelta(days=n)
        shares = []
        for year in years:
            day = pd.Timestamp(year, date.month, 28 if (date.month, date.day) == (2, 29) and year % 4 else date.day)
            sessions = universe.index[universe.index <= day]
            if not len(sessions):
                continue
            who = universe.columns[universe.loc[sessions[-1]]]
            shares.append(float((first[year].reindex(who) <= day + pd.Timedelta(hours=22)).mean()))
        out[f"{date:%m-%d}"] = round(max(shares), 6)
    return out


def unread(announced: pd.DataFrame, read: pd.DataFrame, universe: Collection[str]) -> int:
    """Of how many stocks the official list has a newer report than we have read. Both tables: symbol, report_period."""
    theirs, ours = (x.groupby("symbol")["report_period"].max().reindex(sorted(universe)) for x in (announced, read))
    return int((theirs.notna() & ~(ours >= theirs)).sum())


__all__ = ["Answer", "COVERED", "FEW", "LIST_BACK", "MANY", "MINUTE_SESSIONS", "QUANTILE", "Reason", "Seen", "coverage", "last_list", "may_be_scored", "on_the_newer_one", "unread"]
