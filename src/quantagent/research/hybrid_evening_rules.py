"""May the hybrid score this evening? Rule 3 of ALPHA_C37 section 12 as code: the model is asked only about a state of the data that it has seen.

``may_be_scored`` is a pure function of what is known of the evening (``Seen``) and of the lowest coverage of each column on the study's own days (configs/hybrid_evening_reference.json, made by
``scripts/hybrid_evening.py reference``).
Every limit stands in section 12; none is chosen here. Nothing here knows a score, a label or a return.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: the limits of section 12, rule (3) and its three supplements, which are to be read beside that text and changed only with it
COVERED = 0.60                                   # a column below both this coverage and the lowest of its own on the study's days
FEW, MANY = 0.01, 0.10                           # shares of the universe: up to the first as usual; up to the second with a mark; beyond it no score
MINUTE_SESSIONS, MINUTES_MAY_LACK, MINUTES_OF = 5, 1, 0.98               # a session counts only with minute bars of so many of the stocks that traded, in Shanghai and in Shenzhen
LIST_BACK = 5                                    # sessions back to which the last published list of margin stocks is looked up when that of the day is not there
WHOLE_MARK, WHOLE_STOP = pd.Timedelta(days=35), pd.Timedelta(days=70)          # since the last whole reading of share capital and industries: older than the first with a mark, older than the second no score
EVENT_DAYS, MORNING = 1, pd.Timedelta(days=1, hours=7, minutes=30)                 # table-days that the event tables may lack among them; and if it is the evening's own, only when a reading from the next morning on still lacked it
REPORTS, COUNTS = "reports", "holder_counts"
SIZES_MAY_DIFFER: float | None = None                     # how far the vendor's and the exchange's size of a step may lie apart, as a share of the exchange's; None: there is no limit, and it is only told
FIRST_NAMES = 5                                           # so many are named of what is only told and may be long
OF_THE_REPORTS = ("reports", "readings", "rests")         # the figures of the company reports lie in three tables, and the oldest of them counts
DECISION = pd.Timedelta(hours=22)


UNRESOLVED = "unresolved"
#: what the table of ex-days says of a stock, in both languages
EX_DAYS = {"stand-in": ("用交易所公布的昨收代替", "the exchange's previous close stands in"), "stand-in after the fifth session": ("代替已满 5 个交易日", "with a stand-in and five sessions old"),
           UNRESOLVED: ("两方还没有查明，不得买入，已持有的保留", "not settled, not to be bought and kept if held")}


@dataclass(frozen=True)
class Seen:
    """What is known of an evening before it is scored. ``behind``: the sources that do not answer for it, with the last day for which they do; ``read_whole``: when share capital and
    industries were last read whole; ``ex_days``: the stocks with an ex-day that is not simply the vendor's, by what was done with them; ``missing_days``: of the
    event tables each session of the last sixty that its source had not published; ``last_read``: when each source was last read."""
    day: pd.Timestamp
    universe: int                                # stocks that would be scored
    absent: Sequence[str]                        # stocks that are listed, not delisted and have no daily bar on the day, whatever they had before; one that is halted has a row
    coverage: Mapping[str, float]                # of every column of the model but flags and states, among the stocks that can have a value
    minutes: Sequence[bool]                      # of the last five sessions, the day last: whether there are minute bars
    torn: Mapping[str, Sequence[str]] = field(default_factory=dict)           # of each flag that stands for several columns, the stocks that lack some of them only
    behind: Mapping[str, pd.Timestamp] = field(default_factory=dict)
    unread: Mapping[str, int] = field(default_factory=dict)                   # of the reports or the shareholder counts, the stocks with one that the official list of disclosures has and we have not read
    may_lack: Mapping[str, float] = field(default_factory=dict)               # without that list: the share by ``published_between`` from the last day that the source answers for
    read_whole: Mapping[str, pd.Timestamp] = field(default_factory=dict)
    ex_days: Mapping[str, Sequence[str]] = field(default_factory=dict)
    missing_days: Sequence[tuple[str, pd.Timestamp]] = ()
    absent_before: Sequence[str] = ()            # the same on the four sessions before, each with the day
    still_different: Sequence[str] = ()          # stocks whose number of shares in the monthly table is not that of the closing list
    size_disputed: Sequence[Sequence] = ()       # stock, ex-day, the vendor's size of the step, the exchange's
    last_read: Mapping[str, pd.Timestamp] = field(default_factory=dict)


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
         "holders": ("股东增减持", "trades of large shareholders"), "intraday": ("分钟线", "minute bars"), "shares": ("股本表", "table of share capital"), "industry": ("行业表", "table of industries")}


WHOLE = {"margin": ("融资融券的最近 70 天，", "last 70 days of margin trading")}


def _share(x: float) -> str:
    return f"{100 * x:.2f}%"


def _first(x: Sequence[str], between: str, more: str) -> str:
    return between.join(x[:FIRST_NAMES]) + (f" {more}" if len(x) > FIRST_NAMES else "")


def may_be_scored(seen: Seen, lowest: Mapping[str, float]) -> Answer:
    """``lowest``: of every column its coverage on the worst of the study's own days."""
    if seen.universe <= 0 or len(seen.minutes) != MINUTE_SESSIONS:
        raise ValueError("an evening without stocks, or without its last five sessions")
    if unknown := sorted(set(seen.coverage) - set(lowest)):
        raise ValueError(f"nobody has measured the usual coverage of {unknown}")
    against, marks, told = [], [], []

    if n := len(seen.absent):
        share = n / seen.universe
        (against if share > FEW else told).append(Reason(f"有 {n} 只股票当天应有日线而没有，相当于可打分股票的 {_share(share)}（上限 1%），当晚不打分：{'、'.join(seen.absent)}。",
                                                         f"{n} stocks should have a daily bar today and have none, {_share(share)} of the stocks that can be scored (limit 1%); they get no score: {', '.join(seen.absent)}."))

    if before := seen.absent_before:
        told.append(Reason(f"此前 4 个交易日里应有日线而没有的：{len(before)} 处：{'、'.join(before)}。", f"On the 4 sessions before, {len(before)} daily bars that should be there are not: {', '.join(before)}."))

    lost = sum(not there for there in seen.minutes)
    if not seen.minutes[-1]:
        against.append(Reason("当天没有分钟线，而近 5 日各列都要用到它。", "There are no minute bars of today, and every column over five days needs them."))
    elif lost > MINUTES_MAY_LACK:
        against.append(Reason(f"最近 5 个交易日里有 {lost} 天没有分钟线，最多只能缺 1 天。", f"{lost} of the last 5 sessions have no minute bars; only 1 may be missing."))
    elif lost:
        marks.append(Reason("分钟线不全：此前 4 个交易日里缺 1 天，当天的有。", "Minute bars incomplete: 1 of the 4 sessions before today is missing; today's are there."))

    few = {name: x for name, x in seen.coverage.items() if x < COVERED and x < lowest[name]}
    if few:
        some = sorted(few, key=few.get)[:3]
        figures = [f"{name} {_share(few[name])} / {_share(lowest[name])}" for name in some]
        against.append(Reason(f"有 {len(few)} 列数据，今天有数的股票太少：不到 60%，也低于研究期间最低的一天。最少的是（今天 / 研究期间最低）：{'；'.join(figures)}。",
                              f"{len(few)} columns have a value for too few stocks today: below 60%, and below the lowest day of the study. The fewest (today / lowest of the study): {'; '.join(figures)}."))

    for name in (REPORTS, COUNTS):
        zh, en = NAMED[name]
        if name in seen.unread:
            share, how = seen.unread[name] / seen.universe, ("按官方披露名单数出", "counted from the official list of disclosures")
        elif name in seen.behind and a_year(seen.behind[name], seen.day):
            against.append(Reason(f"{zh}只取全到 {seen.behind[name].date()}，已满一年。", f"{en[0].upper()}{en[1:]} were read completely up to {seen.behind[name].date()} only, a year or more ago."))
            continue
        elif name in seen.behind:
            last = seen.behind[name].date()
            share, how = seen.may_lack[name], (f"只取全到 {last}，没有官方名单，取 2019–2025 年同一段日子里公布过定期报告的股票占比，最大的一年",
                                               f"read completely up to {last} only and no official list: the share of stocks that published a periodic report on the same stretch of the calendar, the largest of 2019 to 2025")
        else:
            continue
        if share > MANY:
            against.append(Reason(f"可能有 {_share(share)} 的股票已经公布了新的{zh}，而我们没有读到（上限 10%；{how[0]}）。", f"Up to {_share(share)} of the stocks may have published newer {en} that we have not read (limit 10%; {how[1]})."))
        elif share > FEW:
            marks.append(Reason(f"{zh}不全：可能有 {_share(share)} 的股票已经公布新的一期而我们没有读到（{how[0]}）。", f"{en[0].upper()}{en[1:]} incomplete: up to {_share(share)} of the stocks may have published newer ones that we have not read ({how[1]})."))
        else:
            told.append(Reason(f"{zh}：没有读到的最多占 {_share(share)}，在 1% 以内（{how[0]}）。", f"{en[0].upper()}{en[1:]}: at most {_share(share)} of the stocks are unread, within 1% ({how[1]})."))

    for flag, who in seen.torn.items():
        if who:
            share = len(who) / seen.universe
            (against if share > FEW else told).append(Reason(f"共用标志“{flag}”的几列，在 {len(who)} 只股票（{_share(share)}，上限 1%）上只缺了一部分；这些股票的这几列全部按缺失处理：{'、'.join(who)}。",
                                                             f"Of the columns that share the flag {flag}, {len(who)} stocks ({_share(share)}, limit 1%) lack only some; for these stocks all of them count as missing: {', '.join(who)}."))

    if len(torn := [flag for flag, who in seen.torn.items() if who]) > 1:       # whether the 1% is meant for each flag or for all of them is asked: until there is an answer both are
        who = sorted({x for some in seen.torn.values() for x in some})
        if (share := len(who) / seen.universe) > FEW:
            against.append(Reason(f"共用标志的几列只缺一部分的股票，{len(torn)} 个标志合起来 {len(who)} 只，{_share(share)}（上限 1%）：{'、'.join(torn)}。",
                                  f"Stocks that lack only some of the columns that share a flag: {len(who)} for {len(torn)} flags together, {_share(share)} (limit 1%): {', '.join(torn)}."))

    for how, who in seen.ex_days.items():
        zh, en = EX_DAYS[how]
        share = len({x.split(" ")[0] for x in who}) / seen.universe              # a stock counts once, however many ex-days it has
        (against if how == UNRESOLVED and share > FEW else told).append(Reason(f"除权日的复权变动，{zh}：{len(who)} 处（股票占 {_share(share)}{'，上限 1%' if how == UNRESOLVED else ''}）：{'、'.join(who)}。",
                                                                              f"Steps of ex-days, {en}: {len(who)} ex-days ({_share(share)} of the stocks{', limit 1%' if how == UNRESOLVED else ''}): {', '.join(who)}."))

    if who := seen.still_different:
        told.append(Reason(f"股本数与当晚收盘清单仍不一致的股票 {len(who)} 只，照用股本表：{_first(who, '、', '等')}。", f"For {len(who)} stocks the number of shares is still not that of the evening's closing list; the table of share capital is used: {_first(who, ', ', 'and others')}."))

    if rows := seen.size_disputed:
        far = [x for x in rows if SIZES_MAY_DIFFER is not None and abs(x[2] / x[3] - 1) > SIZES_MAY_DIFFER]
        for some, where in ((far, against), ([x for x in rows if x not in far], told)):
            if some:
                each = [f"{s} ({d}: {a:g} / {b:g})" for s, d, a, b in some]
                zh, en = (f"，相差超过上限 {_share(SIZES_MAY_DIFFER)}", f", further apart than {_share(SIZES_MAY_DIFFER)}") if where is against else ("，照用供应商的", "; the vendor's is used")
                where.append(Reason(f"除权日的复权变动，供应商与交易所的大小不一致（供应商 / 交易所）{len(some)} 处{zh}：{_first(each, '、', '等')}。", f"Steps of ex-days whose size is not the same with the vendor and the exchange (vendor / exchange): {len(some)}{en}: {_first(each, ', ', 'and others')}."))

    if seen.missing_days:
        zh, en = ("、".join(f"{NAMED[name][0]}缺 {d.date()}" for name, d in seen.missing_days), ", ".join(f"{NAMED[name][1]} of {d.date()}" for name, d in seen.missing_days))
        early = [name for name, d in seen.missing_days if d == seen.day and seen.last_read[name] < seen.day + MORNING]
        if len(seen.missing_days) > EVENT_DAYS:
            against.append(Reason(f"四张事件表在最近 60 个交易日里合起来缺 {len(seen.missing_days)} 个表日，最多只能缺 1 个：{zh}。", f"The four event tables lack {len(seen.missing_days)} table-days among the last 60 sessions, and may lack 1: {en}."))
        elif early:
            against.append(Reason(f"{zh}，就是当天；次日 07:30 以后再读仍没有公布，才可以打分。", f"Missing: {en}, the day itself. It may be scored only when a reading after 07:30 of the next morning still lacks it."))
        else:
            marks.append(Reason(f"{zh}，来源没有公布，记为缺失。", f"Missing, since the source had not published it: {en}."))

    for name, last in seen.read_whole.items():
        zh, en = WHOLE.get(name, NAMED[name])
        for limit, where in ((WHOLE_STOP, against), (WHOLE_MARK, marks)):
            if seen.day - last > limit:
                where.append(Reason(f"{zh}上次整张重读是 {last.date()}，已超过 {limit.days} 天。", f"The {en}: last read whole on {last.date()}, more than {limit.days} days ago."))
                break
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


def a_year(last: pd.Timestamp, day: pd.Timestamp) -> bool:
    return day >= last + pd.DateOffset(years=1)


def published_between(first: pd.DataFrame, universe: pd.DataFrame, answered: pd.Timestamp, day: pd.Timestamp, years: Sequence[int], last: pd.Timestamp) -> float:
    """Rule (2) of the supplement: the share of the scored universe of which a report of any period was first public after the day ``answered`` and by ``day``, on the same stretch of the calendar; the worst of
    ``years``, as far as that stretch ends by ``last``. ``first``: symbol, available_at of the first publication of each report; ``universe``: sessions x symbols."""
    def on(x: pd.Timestamp, year: int) -> pd.Timestamp:
        return x + pd.DateOffset(years=year - day.year) + DECISION                                     # 29 February is the 28th in a year without one

    if answered >= day:
        return 0.0
    shares = []
    for year in years:
        begins, ends = on(answered, year), on(day, year)
        sessions = universe.index[universe.index <= ends]
        if ends.normalize() > last or not len(sessions):
            continue
        who = universe.columns[universe.loc[sessions[-1]]]
        shares.append(float(who.isin(first.loc[(first["available_at"] > begins) & (first["available_at"] <= ends), "symbol"]).mean()))
    if not shares:
        raise ValueError("no year of the study has this stretch of the calendar")
    return max(shares)


def unread(announced: pd.DataFrame, read: pd.DataFrame, universe: Collection[str]) -> int:
    """Of how many stocks the official list has a newer report than we have read. Both tables: symbol, report_period."""
    theirs, ours = (x.groupby("symbol")["report_period"].max().reindex(sorted(universe)) for x in (announced, read))
    return int((theirs.notna() & ~(ours >= theirs)).sum())


__all__ = ["Answer", "COVERED", "FEW", "LIST_BACK", "MANY", "MINUTE_SESSIONS", "Reason", "Seen", "coverage", "last_list", "may_be_scored", "a_year", "published_between", "unread"]
