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

#: the limits of section 12, rule (3) and its four supplements, which are to be read beside that text and changed only with it
COVERED = 0.60                                   # a column below both this coverage and the lowest of its own on the study's days
FEW, MANY = 0.01, 0.10                           # shares of the universe: up to the first as usual; up to the second with a mark; beyond it no score
MINUTE_SESSIONS, MINUTES_MAY_LACK, MINUTES_OF = 5, 1, 0.98               # a session counts only with minute bars of so many of the stocks that traded, in Shanghai and in Shenzhen
LIST_BACK = 5                                    # sessions back to which the last published list of margin stocks is looked up when that of the day is not there, for the share of them that is covered and for nothing else
WHOLE_MARK, WHOLE_STOP = pd.Timedelta(days=35), pd.Timedelta(days=70)          # since the last whole reading of share capital and industries: older than the first with a mark, older than the second no score
EVENT_DAYS, MORNING = 1, pd.Timedelta(days=1, hours=7, minutes=30)                 # table-days that the event tables may lack among them; and if it is the evening's own, only when a reading from the next morning on still lacked it
REPORTS, COUNTS = "reports", "holder_counts"
SHARES_OFF, SHARES_MAY_DIFFER = 0.05, 0.05                # a stock is named when a number of shares differs by more than the first from that of the closing list; of the scored stocks more than the second like that: no score (fourth supplement, (3))
NOUGHT = 5e-6                                             # fifth supplement, (2): a smaller number of two of the formulas is 0
FIRST_NAMES = 5                                           # so many are named of what is only told and may be long
UNKNOWN_BEFORE = 0.03                                     # of the stocks listed on a session between the study and the evening: those without a bar or with an unknown state (fourth supplement, (2)); on the evening itself it is ``FEW``
OF_THE_REPORTS = ("reports", "readings", "rests")         # the figures of the company reports lie in three tables, and the oldest of them counts
DECISION = pd.Timedelta(hours=22)


#: fourth supplement, (7): the scored stocks of the evening against those of so many sessions before, both by the study's rules from the tables of this evening; more than the share of the earlier ones gone, or new: no score
EARLIER, CHANGED = 5, 0.03


UNRESOLVED = "unresolved"
#: what is not known of a stock on a session
NOT_KNOWN = {"bar": ("缺日线或成交额、又没有停牌记录", "without a daily bar or its turnover and without a record of a halt"), "risk warning": ("不知道是否风险警示", "with an unknown risk warning"),
             "price limit": ("不知道是否涨跌停", "with an unknown price-limit state"),
             "industry": ("来源有行业而我们的表没有", "whose industry the source has and our table lacks"), "shares": ("来源有股本或没有答复、而我们的表没有", "whose number of shares the source has, or did not answer about, and our table lacks")}
PLACES = {"SH": ("沪市", "Shanghai"), "SZ": ("深市", "Shenzhen")}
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
    coverage: Mapping[str, float]                # of every column of the model but flags and states, among the stocks that can have a value
    minutes: Sequence[bool]                      # of the last five sessions, the day last: whether there are minute bars
    kinds: Mapping[str, str] = field(default_factory=dict)                    # of each of these columns its kind, by the names of ``KINDS``
    taken_for_0: Sequence[tuple[str, float]] = ()                             # stock and value: smaller than ``NOUGHT`` in a formula on the edge and no rounding (fifth supplement, (2))
    torn: Mapping[str, Sequence[str]] = field(default_factory=dict)           # of each flag that stands for several columns, the stocks that lack some of them only
    behind: Mapping[str, pd.Timestamp] = field(default_factory=dict)
    unread: Mapping[str, int] = field(default_factory=dict)                   # of the reports or the shareholder counts, the stocks with one that the official list of disclosures has and we have not read
    may_lack: Mapping[str, float] = field(default_factory=dict)               # without that list: the share by ``published_between`` from the last day that the source answers for
    read_whole: Mapping[str, pd.Timestamp] = field(default_factory=dict)
    ex_days: Mapping[str, Sequence[str]] = field(default_factory=dict)
    missing_days: Sequence[tuple[str, pd.Timestamp]] = ()
    states: Mapping[str, object] = field(default_factory=dict)                # of whom a bar or a state is not known, on the day and on every session since the study, as ``Raw.states`` has them
    still_different: Sequence[Mapping] = ()      # stocks of which a number of shares in the monthly table is not that of the closing list: symbol, total and listed, each the table's and the list's, and whether it is scored
    size_disputed: Sequence[Sequence] = ()       # stock, ex-day, the vendor's size of the step, the exchange's
    last_read: Mapping[str, pd.Timestamp] = field(default_factory=dict)
    no_industry: Sequence[str] = ()              # stocks that are scored and have no industry, or not both numbers of shares, the total and the listed A shares: the source has none either (fifth supplement, (8))
    no_shares: Sequence[str] = ()
    earlier: int | None = None                   # stocks that would have been scored ``EARLIER`` sessions before; of them those that are not now, and who is new
    left: Sequence[str] = ()
    new: Sequence[str] = ()
    no_margin_list: Sequence[str] = ()           # the exchanges of whose list of margin stocks the evening has nothing: that of the session before, which is the newest one that is out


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


#: the columns as an owner knows them
KINDS = {"company": ("公司财报的数据", "company reports"), "published": ("公开研究里的指标", "indicators from published research"), "minutes": ("当天分钟线的统计", "statistics of the day's minutes"),
         "flows": ("资金流与股东", "money flows and shareholders"), "formulas": ("研究找到的公式", "formulas found by the study")}


def part_of(x, whole):
    """A quotient as it is held against a limit, rounded to nine digits: what is exactly the limit in decimals is neither beyond it nor below it in binary. ``x`` and ``whole``: numbers, or tables of them."""
    return np.round(x / whole, 9)


def off(x, usual):
    """How far a number is from another one, as a share of that and rounded in the same way."""
    return np.round(abs(x / usual - 1), 9)


def _share(x: float) -> str:
    return f"{100 * x:.2f}%"


def _n(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _kinds(names: Collection[str], kinds: Mapping[str, str]) -> tuple[str, str]:
    """How many columns of which kind."""
    each = [(KINDS[kind], n) for kind in KINDS if (n := sum(kinds[name] == kind for name in names))]
    return "、".join(f"{zh} {n} 列" for (zh, _), n in each), ", ".join(f"{en} ({n})" for (_, en), n in each)


def _spans(days: Sequence[pd.Timestamp]) -> tuple[str, str]:
    """Days in a row, but for weekends, as one stretch."""
    spans: list[list[pd.Timestamp]] = []
    for d in sorted(days):
        if spans and np.busday_count(spans[-1][-1].date(), d.date()) == 1:
            spans[-1].append(d)
        else:
            spans.append([d])
    return tuple(between.join(f"{one[0].date()}" + (f"{to}{one[-1]:{'%m-%d' if one[-1].year == one[0].year else '%Y-%m-%d'}}" if len(one) > 1 else "") for one in spans) for between, to in (("、", " 至 "), (", ", " to ")))


def _with_names(over: bool, against: list[Reason], told: list[Reason], what: tuple[str, str], names: tuple[str, str] | None) -> None:
    """A reason against the evening says how many, and who it is stands among what is told; where nothing is against it, both are one remark."""
    if over:
        against.append(Reason(*what))
        told.extend([Reason(*names)] if names else [])
    else:
        told.append(Reason(what[0] + names[0], f"{what[1]} {names[1]}") if names else Reason(*what))


def _first(x: Sequence[str], between: str, more: str) -> str:
    return between.join(x[:FIRST_NAMES]) + (f" {more}" if len(x) > FIRST_NAMES else "")


def _not_known(seen: Seen, against: list[Reason], told: list[Reason]) -> None:
    """Who lacks a bar or a state, or an industry or a number of shares that the source has: on the evening 1% of the stocks that can be scored, together with those that are scored without an industry or a number of shares, each
    once (fifth supplement, (8)); on each session between the study and it 3% of those listed (fourth supplement, (2)). Up to that every stock is named; beyond it the first of them."""
    today = {what: who for what, who in seen.states.get("of the day", {}).items() if who}
    bare, gone = len(set(seen.no_industry) | set(seen.no_shares)), sum(map(len, today.values()))              # the names of the first stand in sentences of their own
    if n := bare + gone:
        share = part_of(n, seen.universe)
        over = share > FEW
        names = (sep.join(f"{NOT_KNOWN[what][i]}{count.format(len(who))}{_first(who, between, more) if over else between.join(who)}" for what, who in today.items())
                 for i, (sep, count, between, more) in enumerate((("；", "的 {} 只：", "、", "等"), ("; ", " ({}): ", ", ", "and others"))))
        zh = "；".join([*([f"来源也没有行业或股本的 {bare} 只照研究的规则打分"] if bare else []), *([f"{'其余 ' if bare else ''}{gone} 只不进当晚的打分宇宙"] if gone else [])])
        en = "; ".join([*([f"{_n(bare, 'is', 'are')} scored by the study's rule, since the source has no industry or number of shares either"] if bare else []), *([f"{_n(gone, 'is', 'are')} left out this evening"] if gone else [])])
        _with_names(over, against, told, (f"有 {n} 只股票当天缺日线、状态、行业或股本，相当于可打分股票的 {_share(share)}（上限 1%）。{zh}。",
                                          f"{_n(n, 'stock lacks', 'stocks lack')} a daily bar, a state, an industry or a number of shares today, {_share(share)} of the stocks that can be scored (limit 1%). {en}."),
                    tuple(f"{what}{x}{end}" for what, x, end in zip(("当晚不打分的是：", "Left out this evening: "), names, "。.")) if gone else None)
    each = {d: (n, of) for d, (n, of) in seen.states.get("by session", {}).items()}
    if far := {d: x for d, (n, of) in each.items() if (x := part_of(n, of)) > UNKNOWN_BEFORE}:
        worst = max(far, key=far.get)
        against.append(Reason(f"信号日以前有 {len(far)} 个交易日，缺日线或状态的股票超过当天在市沪深 A 股的 3%，最多的是 {worst}，{each[worst][0]} 只，占 {_share(far[worst])}；补齐以前不打分。",
                              f"On {_n(len(far), 'session', 'sessions')} before today more than 3% of the Shanghai and Shenzhen A shares lack a daily bar or a state, most of all on {worst}: {each[worst][0]}, {_share(far[worst])}. No score until they are filled."))
    elif rows := seen.states.get("before", ()):
        by: dict[str, dict[str, list[str]]] = {}
        for symbol, what, first, last in rows:
            by.setdefault(what, {}).setdefault(symbol, []).append(first if first == last else f"{first}–{last}")
        worst = max(each, key=lambda d: each[d][0] / each[d][1])
        zh, en = (sep.join(f"{NOT_KNOWN[what][i]}{'的：' if i == 0 else ': '}" + between.join(f"{symbol} ({' '.join(days)})" for symbol, days in who.items()) for what, who in by.items()) for i, (sep, between) in enumerate((("；", "、"), ("; ", ", "))))
        n, most = len({x[0] for x in rows}), _share(each[worst][0] / each[worst][1])
        told += [Reason(f"信号日以前的各交易日里，缺日线或状态的股票共 {n} 只，最多的一天 {worst} 占当天在市沪深 A 股的 {most}（上限 3%），那些日子照研究的规则算。",
                        f"On the sessions before today {_n(n, 'stock lacks', 'stocks lack')} a daily bar or a state, at most {most} of the Shanghai and Shenzhen A shares of a session ({worst}; limit 3%); those sessions are computed by the study's rules."),
                 Reason(f"这 {n} 只是（括号里是缺的日子）：{zh}。", f"{'This stock is' if n == 1 else f'These {n} stocks are'} (the days in brackets): {en}.")]
    if few := seen.states.get("few warned", ()):
        zh, en = (between.join(f"{PLACES[name][i]} {d}{'（' if i == 0 else ' ('}{n}{'）' if i == 0 else ')'}" for name, d, n in few) for i, between in enumerate(("、", ", ")))
        told.append(Reason(f"标为风险警示的股票不到 10 只的交易所与日子，当天的风险警示都算作不知道：{zh}。", f"Where fewer than 10 stocks of an exchange are marked as under risk warning, none of its risk warnings of that day counts as known: {en}."))
    for who, zh, en in ((seen.states.get("without a listing day", ()), "当天有成交而没有上市日期的股票 {n} 只，不知道上市满不满 60 个交易日，照研究的规则不进打分宇宙", "Traded today and without a listing day, so that nobody knows whether listed for 60 sessions; by the study's rule not scored: {n}"),
                        (seen.no_industry, "没有行业的股票 {n} 只，照研究的规则打分，自成一组", "Without an industry, scored by the study's rule as a group of their own: {n}"),
                        (seen.no_shares, "没有股本（总股本或已上市 A 股）的股票 {n} 只，照研究的规则打分，没有市值的不属于任何市值三分位", "Without a number of shares, the total or the listed A shares; scored by the study's rule, and without a market value in no third by size: {n}")):
        if who:
            told.append(Reason(f"{zh.format(n=len(who))}：{'、'.join(who)}。", f"{en.format(n=len(who))} ({', '.join(who)})."))
    if filled := seen.states.get("filled", ()):
        stocks, first, last = len({x[0] for x in filled}), min(x[2] for x in filled), max(x[3] for x in filled)
        told.append(Reason(f"风险警示不知道的日子，前后已知的状态相同、缺口不超过 20 个交易日的，已照此填上：{stocks} 只股票，{first} 至 {last}。",
                           f"Risk warnings that were not known were filled where the known days on both sides agree and the gap is at most 20 sessions: {_n(stocks, 'stock', 'stocks')}, from {first} to {last}."))


def may_be_scored(seen: Seen, lowest: Mapping[str, float]) -> Answer:
    """``lowest``: of every column its coverage on the worst of the study's own days."""
    if seen.universe <= 0 or len(seen.minutes) != MINUTE_SESSIONS:
        raise ValueError("an evening without stocks, or without its last five sessions")
    if unknown := sorted(set(seen.coverage) - set(lowest)):
        raise ValueError(f"nobody has measured the usual coverage of {unknown}")
    against, marks, told = [], [], []

    _not_known(seen, against, told)

    lost = sum(not there for there in seen.minutes)
    if not seen.minutes[-1]:
        against.append(Reason("当天没有分钟线，而近 5 日各列都要用到它。", "There are no minute bars of today, and every column over five days needs them."))
    elif lost > MINUTES_MAY_LACK:
        against.append(Reason(f"最近 5 个交易日里有 {lost} 天没有分钟线，最多只能缺 1 天。", f"{lost} of the last 5 sessions have no minute bars; only 1 may be missing."))
    elif lost:
        marks.append(Reason("分钟线不全：此前 4 个交易日里缺 1 天，当天的有。", "Minute bars incomplete: 1 of the 4 sessions before today is missing; today's are there."))

    below = {name: x for name, x in seen.coverage.items() if part_of(x, 1) < part_of(lowest[name], 1)}
    few = {name: x for name, x in below.items() if part_of(x, 1) < COVERED}
    thin = {name: x for name, x in below.items() if name not in few}                                   # fourth supplement, (7): scored as usual, and every list says which
    for some, where, zh, en, these_zh, these_en in (
            (few, against, "{n} 列数据今天有数的股票不到 60%，也低于研究期间最低的一天", "{n} for too few stocks today: below 60%, and below the lowest day of the study", "今天不到 60%", "below 60%"),
            (thin, marks, "{n} 列数据今天的覆盖低于研究期间最低的一天，但不低于 60%，照常打分", "{n} for fewer stocks today than on the lowest day of the study, but for at least 60%; scored as usual", "今天不低于 60%", "at 60% or above")):
        if some:
            n, order, kinds = len(some), sorted(some, key=some.get), _kinds(some, seen.kinds)
            least, figures = order[0], [f"{name} {_share(some[name])} / {_share(lowest[name])}" for name in order]
            where.append(Reason(f"有 {zh.format(n=n)}：{kinds[0]}。最少的一列今天 {_share(some[least])}，它在研究期间最低 {_share(lowest[least])}。",
                                f"{en.format(n=_n(n, 'column has a value', 'columns have a value'))}. By kind: {kinds[1]}. The lowest: {_share(some[least])} today, {_share(lowest[least])} on its lowest day of the study."))
            told.append(Reason(f"{these_zh} 的这 {n} 列是（今天 / 研究期间最低）：{'；'.join(figures)}。", f"{'This column' if n == 1 else f'These {n} columns'} {these_en} {'is' if n == 1 else 'are'} (today / lowest of the study): {'; '.join(figures)}."))
    if seen.taken_for_0:
        each = [[f"{symbol}{a}{value:.2g}{b}" for symbol, value in seen.taken_for_0] for a, b in (("（", "）"), (" (", ")"))]
        n, zero = len(seen.taken_for_0), f"{NOUGHT:f}".rstrip("0")
        marks.append(Reason(f"研究找到的公式里有 {n} 个数小于 {zero}、却不是舍入误差，照规则当作 0：{_first(each[0], '、', '等')}。", f"{_n(n, 'number', 'numbers')} in the formulas found by the study below {zero} and no rounding, taken for 0 by the rule: {_first(each[1], ', ', 'and others')}."))
        if n > FIRST_NAMES:
            told.append(Reason(f"这 {n} 个数是：{'、'.join(each[0])}。", f"These {n} numbers are: {', '.join(each[1])}."))
    if seen.earlier is not None:
        before = max(seen.earlier, 1)
        gone, came = (_share(len(x) / before) for x in (seen.left, seen.new))
        over = part_of(max(len(seen.left), len(seen.new)), before) > CHANGED
        what = (f"与 {EARLIER} 个交易日以前的打分宇宙（{seen.earlier} 只，用今晚的表重算）相比，离开 {len(seen.left)} 只（{gone}），新进 {len(seen.new)} 只（{came}），上限各 3%。",
                f"Against the stocks that could be scored {EARLIER} sessions before ({seen.earlier}, computed again from this evening's tables) {_n(len(seen.left), 'has', 'have')} left ({gone}) and {_n(len(seen.new), 'is', 'are')} new ({came}), limit 3% each.")
        _with_names(over, against, told, what, (f"离开的：{_first(seen.left, '、', '等') or '无'}；新进的：{_first(seen.new, '、', '等') or '无'}。", f"Left: {_first(seen.left, ', ', 'and others') or 'none'}; new: {_first(seen.new, ', ', 'and others') or 'none'}.") if over else None)

    for name in (REPORTS, COUNTS):
        zh, en = NAMED[name]
        if name in seen.unread:
            share, how = part_of(seen.unread[name], seen.universe), ("按官方披露名单数出", "counted from the official list of disclosures")
        elif name in seen.behind and a_year(seen.behind[name], seen.day):
            against.append(Reason(f"{zh}只取全到 {seen.behind[name].date()}，已满一年。", f"{en[0].upper()}{en[1:]} were read completely up to {seen.behind[name].date()} only, a year or more ago."))
            continue
        elif name in seen.behind:
            last = seen.behind[name].date()
            share, how = part_of(seen.may_lack[name], 1), (f"只取全到 {last}，没有官方名单，取 2019–2025 年同一段日子里公布过定期报告的股票占比，最大的一年",
                                               f"read completely up to {last} only and no official list: the share of stocks that published a periodic report on the same stretch of the calendar, the largest of 2019 to 2025")
        else:
            continue
        if share > MANY:
            against.append(Reason(f"可能有 {_share(share)} 的股票已经公布了新的{zh}，而我们没有读到（上限 10%；{how[0]}）。", f"Up to {_share(share)} of the stocks may have published newer {en} that we have not read (limit 10%; {how[1]})."))
        elif share > FEW:
            marks.append(Reason(f"{zh}不全：可能有 {_share(share)} 的股票已经公布新的一期而我们没有读到（{how[0]}）。", f"{en[0].upper()}{en[1:]} incomplete: up to {_share(share)} of the stocks may have published newer ones that we have not read ({how[1]})."))
        else:
            told.append(Reason(f"{zh}：没有读到的最多占 {_share(share)}，在 1% 以内（{how[0]}）。", f"{en[0].upper()}{en[1:]}: at most {_share(share)} of the stocks are unread, within 1% ({how[1]})."))

    if torn := {flag: who for flag, who in seen.torn.items() if who}:           # fourth supplement, (2): the 1% is meant for all flags together, a stock once
        who = set().union(*torn.values())
        share = part_of(len(who), seen.universe)
        zh, en = ("；".join(f"“{flag}”{len(some)} 只：{'、'.join(some)}" for flag, some in torn.items()), "; ".join(f"{flag}, {len(some)}: {', '.join(some)}" for flag, some in torn.items()))
        _with_names(share > FEW, against, told, (f"共用一个标志的几列只缺一部分的股票，各标志合起来 {len(who)} 只，占 {_share(share)}（上限 1%）；这些股票的这几列全部按缺失处理。",
                                                 f"Stocks that lack only some of the columns that share a flag: {len(who)} for all flags together, {_share(share)} (limit 1%); for these stocks all of those columns count as missing."), (f"按标志：{zh}。", f"By flag: {en}."))

    for how, who in seen.ex_days.items():
        zh, en = EX_DAYS[how]
        share = part_of(len({x.split(" ")[0] for x in who}), seen.universe)              # a stock counts once, however many ex-days it has
        limit = ("，上限 1%", ", limit 1%") if how == UNRESOLVED else ("", "")
        _with_names(how == UNRESOLVED and share > FEW, against, told, (f"除权日的复权变动，{zh}：{len(who)} 处（股票占 {_share(share)}{limit[0]}）。", f"Steps of ex-days, {en}: {_n(len(who), 'ex-day', 'ex-days')} ({_share(share)} of the stocks{limit[1]})."),
                    (f"这 {len(who)} 处是：{'、'.join(who)}。", f"{'It is' if len(who) == 1 else 'They are'}: {', '.join(who)}."))

    if rows := seen.still_different:
        apart = {one["symbol"]: max(off(*one[name]) for name in ("total", "listed")) for one in rows}
        far = [symbol for symbol in apart if apart[symbol] > SHARES_OFF]
        scored = {one["symbol"] for one in rows if one["scored"]} & set(far)
        share = part_of(len(scored), seen.universe)
        if far:
            each = [f"{symbol} ({_share(apart[symbol])})" for symbol in far]
            _with_names(share > SHARES_MAY_DIFFER, against, told, (f"总股本或流通股本与当晚收盘清单相差超过 5% 的股票 {len(far)} 只，其中可打分的 {len(scored)} 只，占 {_share(share)}（上限 5%），照用股本表的数。",
                                                                   f"{_n(len(far), 'stock', 'stocks')} whose total or listed shares differ by more than 5% from the evening's closing list, {len(scored)} of them among the stocks that can be scored, {_share(share)} (limit 5%); the numbers of the table are used."),
                        (f"相差多少：{'、'.join(each)}。", f"How far apart: {', '.join(each)}."))
        if near := len(apart) - len(far):
            told.append(Reason(f"股本数与当晚收盘清单不同、但相差不超过 5% 的股票 {near} 只，照用股本表的数。", f"{_n(near, 'stock', 'stocks')} with a number of shares that differs from the evening's closing list by at most 5%; the numbers of the table are used."))

    if rows := seen.size_disputed:               # by less than 5%: one that is further off is among the ex-days that are not settled
        each = [f"{s} ({d}: {a:g} / {b:g})" for s, d, a, b in rows]
        told.append(Reason(f"除权日的复权变动，供应商与交易所的大小不一致（供应商 / 交易所）{len(rows)} 处，相差不到 5%，照用供应商的：{_first(each, '、', '等')}。", f"Steps of ex-days whose size is not the same with the vendor and the exchange (vendor / exchange): {len(rows)}, all less than 5% apart; the vendor's is used: {_first(each, ', ', 'and others')}."))

    if seen.missing_days:
        zh, en = ("、".join(f"{NAMED[name][0]}缺 {d.date()}" for name, d in seen.missing_days), ", ".join(f"{NAMED[name][1]} of {d.date()}" for name, d in seen.missing_days))
        by: dict[str, list[pd.Timestamp]] = {}
        for name, d in seen.missing_days:
            by.setdefault(name, []).append(d)
        early = [name for name, d in seen.missing_days if d == seen.day and seen.last_read[name] < seen.day + MORNING]
        if len(seen.missing_days) > EVENT_DAYS:
            spans = {name: _spans(days) for name, days in by.items()}
            against.append(Reason(f"四张事件表在最近 60 个交易日里合起来缺 {len(seen.missing_days)} 个表日，最多只能缺 1 个：{'、'.join(f'{NAMED[name][0]} {len(by[name])} 天（{zh}）' for name, (zh, _) in spans.items())}。",
                                  f"The four event tables lack {len(seen.missing_days)} table-days of the last 60 sessions, and may lack 1. By table: {'; '.join(f'{NAMED[name][1]}, {_n(len(by[name]), "day", "days")} ({en})' for name, (_, en) in spans.items())}."))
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
    if "margin" in seen.behind or seen.no_margin_list:                          # fourth supplement, (5): one exchange is enough
        zh, en = PLACES[seen.no_margin_list[0]] if len(seen.no_margin_list) == 1 else ("沪深两市", "Shanghai and Shenzhen")
        against.append(Reason(f"{zh}前一个交易日的两融名单不在或没有公布，两融算作没有取到。", f"The margin list of {en} for the session before is not there or was not published: margin trading counts as not fetched."))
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


__all__ = ["Answer", "COVERED", "FEW", "LIST_BACK", "MANY", "MINUTE_SESSIONS", "Reason", "Seen", "coverage", "last_list", "may_be_scored", "off", "part_of", "a_year", "published_between", "unread"]
