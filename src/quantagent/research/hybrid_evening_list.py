"""The list of one signal day, by rule 4 of ALPHA_C37 section 12: the registered programme with its limits, a folder that is written once, and a ledger to which lines are only added.

Nothing here knows a price after the evening: no return, value or hit rate of a listed stock is computed, and no two lists are compared.
"""
from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.manifest import hash_file
from scipy.optimize import Bounds, LinearConstraint, milp

from quantagent.portfolio.limited_selection import SECONDS, NoList, select
from quantagent.research import alpha_books as books
from quantagent.research.alpha_steps import EVERY
from quantagent.research.hybrid_evening_tables import Refused
from quantagent.research.trial_ledger import config_hash, TrialLedger

#: The first signal day of the study in phase 0, ``alpha_books.signal_days(store, 0)``; the phases 1 to 4 begin on 2019-01-02, -03, -04 and -07.
FIRST_SIGNAL_DAY = pd.Timestamp("2019-01-08")
BEGINS, OPENS, PLACE = pd.Timedelta(hours=22), pd.Timedelta(hours=9, minutes=15), "Asia/Shanghai"
FAMILY, TRIES, LEDGER, LIST = "hybrid_evening_lists", "hybrid_evening_tries", "ledger.jsonl", "list.parquet"
MADE, KEPT = "LIST", "NO LIST WITHIN THE LIMITS"
#: rule (1): the same inputs computed once more must give every bit again, and an evening for which they did not is void. Among the lists a second line of the evening, after the one above; among the tries
#: for one that was scored and has no line there yet. ``SAME``: among the tries, a second computation that gave every file of the list again. Without that line a list is none, for no reader: neither the next
#: evening nor the page goes by it (fourth supplement, (8)); ``Book.standing`` has the lists that count
VOID, SAME = "VOID", "THE SAME AGAIN"
REFUSED, ALLOWED, SCORED, LATE = "REFUSED", "MAY BE SCORED", "SCORED", "LATE ENTRIES"
RUNTIME, PLACE_OF_THE_BOOK = Path("/home/shanhefu/QuantAgent/runtime"), "paper/hybrid_evening"       # the one folder below the first in which a book may lie
SIZES = ("small", "middle", "large")


class NotYet(Refused):
    """Before 22:00 of the evening."""
    code = 4


class Over(Refused):
    """The evening is past: it gets no score and no list any more."""
    code = 5


class NoSignalDay(Refused):
    code = 6


#: in the metrics of a line: the sha256 of each entry of the rules, by its title
RULES = "rules, by their titles"
#: what a void evening means, for the owner; nothing promises that its cause will be found
COUNTS_AS = {"zh": "算作没有名单的一晚。下一份名单接在最近一份有效的名单之后。第一次算出的文件只为查原因而保留。",
             "en": "It counts as one without a list. The next list follows the last valid one. The files of the first computation are kept only to find the cause."}


class Void(Refused):
    """``pair``: what is told of it, in Chinese and English, as it stands in the ledger."""

    def __init__(self, zh: str, en: str):
        super().__init__(en)
        self.pair = {"zh": zh, "en": en}


class NoBook(Refused):
    """The folder is not the one in which the lists lie: nothing is written there, not even that it was refused."""


def list_days(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Every fifth session of the trading calendar, counted from the study's first signal day."""
    return sessions[int(sessions.get_loc(FIRST_SIGNAL_DAY))::EVERY]


def may_be_listed(day: pd.Timestamp, sessions: pd.DatetimeIndex, newest: pd.Timestamp | None, now: pd.Timestamp) -> None:
    """Refuses any evening but the present one, from 22:00 until 09:15 of the next session, in China. ``newest``: the last session in the tables that the inputs were made from; ``now``: with its time zone."""
    if day not in list_days(sessions):
        raise NoSignalDay(f"{day.date()} is no signal day; the last list stays")
    if newest != day:
        raise Over(f"{day.date()} is not the newest session of its own tables ({'not told' if newest is None else newest.date()}): no list is made for a past evening")
    here = now.tz_convert(PLACE).tz_localize(None)
    if (early := here < day + BEGINS) or is_over(day, sessions, now):
        raise (NotYet if early else Over)(f"it is {here:%Y-%m-%d %H:%M} in China, and the evening of {day.date()} lasts from 22:00 to 09:15 of the next session: nothing is scored before it, and no list is made for a past evening")


def second_until(day: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp:
    """Fourth supplement, (8): until when, in China, a second computation that the machine had cut short may still be made: 22:00 of the next signal day."""
    if not len(after := (days := list_days(sessions))[days > day]):
        raise Refused(f"the trading calendar has no signal day after {day.date()}: it must be read again first")
    return after[0] + BEGINS


def is_over(day: pd.Timestamp, sessions: pd.DatetimeIndex, now: pd.Timestamp) -> bool:
    if not len(after := sessions[sessions > day]):
        raise Refused(f"{day.date()} is the last session of the trading calendar: nobody knows when its evening ends, the calendar must be read again first")
    return now.tz_convert(PLACE).tz_localize(None) >= after[0] + OPENS


def still(day: pd.Timestamp, sessions: pd.DatetimeIndex, now: pd.Timestamp) -> None:
    """Asked once more in the moment in which a score or a list is written down."""
    if is_over(day, sessions, now):
        raise Over(f"it is {now.tz_convert(PLACE):%Y-%m-%d %H:%M} in China: the program was not ready before 09:15, and the evening of {day.date()} is over; nothing of it counts")


def thirds(there: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Of the benchmark's stocks, at the positions ``there``, in which third by market value each lies: 0 is the smallest, and NaN is a stock without a market value."""
    return pd.qcut(pd.Series(cap[there]).rank(method="first"), 3, labels=False).to_numpy()


def groups_of(day: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """symbol, industry and size_third of every stock, as the programme uses them that evening. A stock that is not among the benchmark's (at its upper limit, or without a measured turnover), or has no market value, is in none of the thirds."""
    there, size = np.flatnonzero(day["eligible"]), np.full(len(day["symbols"]), None, dtype=object)
    size[there] = [None if np.isnan(x) else SIZES[int(x)] for x in thirds(there, day["market_cap"])]
    return pd.DataFrame({"symbol": day["symbols"], "industry": day["industry_names"][day["industry"]], "size_third": size})


#: what stands beside a stock that stays without a score, in the words of the rule
STAYS = {"zh": "保留：除权变动还没有查明，不是按得分选的。", "en": "Kept: its ex-rights step is not settled yet; it was not chosen by its score."}


def third_of(there: np.ndarray, cap: np.ndarray, who: np.ndarray) -> np.ndarray:
    """In which third of the benchmark's stocks by market value some others would lie; NaN without a market value."""
    own, known = thirds(there, cap), cap[there]
    most = [known[own == n].max() for n in (0, 1)]
    return np.where(np.isfinite(cap[who]), (cap[who] > most[0]).astype(float) + (cap[who] > most[1]), np.nan)


def choose_beside(stay: np.ndarray, there: np.ndarray, score: np.ndarray, held: np.ndarray, industry: np.ndarray, cap: np.ndarray, beta: np.ndarray, names: int = books.NAMES) -> np.ndarray:
    """``choose`` when the stocks at the positions ``stay`` have their places already: the others are chosen by the same sum under the same limits, which are those of the whole list. The shares and the percentiles are of the
    benchmark's stocks, as always; those that stay are none of them, since nobody can buy them. Nothing is widened for them: where no list with all of them meets the limits there is none."""
    if not np.isfinite(beta[stay]).all():
        raise ValueError("a stock that stays has no beta")                                          # ``staying`` has left it out
    usable, own = np.isfinite(score[there]) & np.isfinite(beta[there]), beta[there]
    if usable.sum() < names - len(stay) or len(stay) > names:
        raise NoList(f"{int(usable.sum())} stocks with a score and a beta beside {len(stay)} that stay, {names} wanted")
    percentile = pd.Series(score[there]).where(usable).rank(pct=True).fillna(0.0).to_numpy()
    rows, low, high = [np.ones(len(there))], [names - len(stay)], [names - len(stay)]
    for codes, theirs, slack in ((industry[there], industry[stay], books.INDUSTRY_SLACK), (thirds(there, cap), third_of(there, cap, stay), books.SIZE_SLACK)):
        for code in np.unique(np.concatenate([codes, theirs])):
            member, taken = codes == code, (theirs == code).sum()
            rows.append(member.astype(float))
            low.append(np.ceil(names * (member.mean() - slack) - 1e-9) - taken)
            high.append(np.floor(names * (member.mean() + slack) + 1e-9) - taken)
    rows.append(np.where(usable, own, 0.0))
    low.append(names * books.BETA_RANGE[0] - beta[stay].sum())
    high.append(names * books.BETA_RANGE[1] - beta[stay].sum())
    if (np.array(high) < 0).any():
        raise NoList(f"the {len(stay)} stocks that stay are more than the limits allow for a list of {names}")
    found = milp(-(percentile + books.BONUS * held[there]), integrality=np.ones(len(there)), bounds=Bounds(0, usable.astype(float)), constraints=LinearConstraint(np.stack(rows), low, high), options={"time_limit": SECONDS, "mip_rel_gap": 0.0})
    if found.message.startswith(("The problem is infeasible.", "The problem is unbounded or infeasible.")):
        raise NoList(f"no list of {names} stocks within the limits with {len(stay)} that stay: {found.message}")
    if found.status != 0:
        raise RuntimeError(f"no answer about the lists of {names} stocks: {found.message}")
    return there[found.x > 0.5]


def choose(there: np.ndarray, score: np.ndarray, held: np.ndarray, industry: np.ndarray, cap: np.ndarray, beta: np.ndarray, names: int = books.NAMES) -> np.ndarray:
    """One step of ``alpha_books.lists`` for a day that stands alone: positions of the stocks to hold. ``there``: positions of the benchmark's stocks; the others: one value a stock."""
    return there[select(score[there], held[there], {"industry": (industry[there], books.INDUSTRY_SLACK), "size": (thirds(there, cap), books.SIZE_SLACK)}, beta[there],
                        names=names, bonus=books.BONUS, beta_range=books.BETA_RANGE, tilts={}, gap=0.0)]


def staying(day: Mapping[str, np.ndarray], held: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Of the last list the positions of those that cannot be scored only because their ex-day is not settled: who stays, and who of them has no beta this evening and leaves the list (fifth supplement, (8)): the limit on the
    beta of the list could not be asked with it, and the study chose no stock without one."""
    own, beta = day["may_stay"] & pd.Index(day["symbols"]).isin(held), np.isfinite(day["beta"])
    return np.flatnonzero(own & beta), np.flatnonzero(own & ~beta)


def the_list(day: Mapping[str, np.ndarray], scores: pd.DataFrame, held: Sequence[str], names: int = books.NAMES) -> pd.DataFrame:
    """The listed stocks, best score first, with their score, its place and the four ranks. ``scores``: of every stock of the universe, as ``hybrid_evening.score`` gives them; ``held``: the names of the last list.
    One of these that cannot be scored only because its ex-day is not settled stays and is ``kept``, without a score, behind the others (the entry on 不得买入，已持有的保留 in section 12), if it has a beta (``staying``)."""
    symbols = pd.Index(day["symbols"])
    score = scores.set_index("symbol")["score"].reindex(symbols).to_numpy()
    there, (stay, _), asked = np.flatnonzero(day["eligible"]), staying(day, held), (score, symbols.isin(held), day["industry"], day["market_cap"], day["beta"], names)
    chosen = symbols[choose_beside(stay, there, *asked) if len(stay) else choose(there, *asked)]
    out = scores[scores["symbol"].isin(chosen)][["symbol", "score", "place", *(c for c in scores if c.startswith("rank_"))]].reset_index(drop=True)
    groups = groups_of(day)
    if len(stay):                                # in the order of their symbols, which is that of ``day``
        out = pd.concat([out, pd.DataFrame({"symbol": symbols[stay]})], ignore_index=True)
        groups.loc[stay, "size_third"] = [None if np.isnan(x) else SIZES[int(x)] for x in third_of(there, day["market_cap"], stay)]
    return out.assign(on_the_last_list=out["symbol"].isin(held), kept=out["symbol"].isin(symbols[stay])).merge(groups, how="left", on="symbol")


# -- the folder and the ledger ---------------------------------------------------------------------------------

#: what the files of an evening are called where somebody is told of them
IN_WORDS = {"scores.parquet": ("分数", "the scores"), "contributions.parquet": ("分数构成", "the parts of the scores"), "list.parquet": ("名单", "the list"), "list.json": ("说明", "the record")}


class Book:
    """``lists/2027-01-07/`` for each evening and the ledger beside it. A line of the ledger holds the sha256 of every file of its evening, and the hash of the line before."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        if (where := self.folder.resolve()).is_relative_to(RUNTIME.resolve()) and where != RUNTIME.resolve() / PLACE_OF_THE_BOOK:
            raise NoBook(f"no list is written below {RUNTIME} but in {PLACE_OF_THE_BOOK}")
        self.ledger = TrialLedger(self.folder / LEDGER)

    def at(self, day: str) -> Path:
        return self.folder / "lists" / day

    def entries(self) -> list[dict]:
        """Every line, after the chain and the files of each have been held against it. An evening whose program was stopped between its line and its folder is finished here."""
        out = self.ledger.read(FAMILY)
        if nameless := sorted({p.name for p in (self.folder / "lists").glob("[!.]*")} - {one["window"]["signal"] for one in out}):
            raise Refused(f"{self.folder / 'lists'} holds {', '.join(nameless)}, and no line of the ledger names it: a line is gone, or somebody has written there")
        for one in out:
            day = one["window"]["signal"]
            folder, waiting = self.at(day), self._waiting(day)
            if not folder.exists() and waiting.is_dir():
                self._as_told(waiting, one)
                os.replace(waiting, folder)
            self._as_told(folder, one)
        for day in {one["window"]["signal"] for one in out}:
            lines = [one["verdict"] for one in out if one["window"]["signal"] == day]
            if lines[0] not in (MADE, KEPT) or lines[1:] not in ([], [VOID]):
                raise Refused(f"{day} has the lines {', '.join(lines)} in the ledger: an evening has one of its list, or that there is none, and behind it at most one that it is void")
        return out

    def _waiting(self, day: str) -> Path:
        return self.at(day).with_name(f".{day}.unfinished")

    def _as_told(self, folder: Path, entry: Mapping) -> None:
        if {p.name: hash_file(p) for p in sorted(folder.glob("*"))} != entry["metrics"]["sha256"]:
            raise Refused(f"{folder} is not what the ledger names")

    def last(self, before: pd.Timestamp) -> tuple[str | None, list[str]]:
        """The day and the names of the newest list before an evening; those of an evening without a list, or of a void one, are the ones before. Refused for an evening that is older than one in the ledger."""
        entries = self.entries()
        if late := [e["window"]["signal"] for e in entries if e["window"]["signal"] > str(before.date())]:
            raise Refused(f"the ledger has an evening of {late[-1]} already, and {before.date()} is not after it: what is written stays")
        made = [e["window"]["signal"] for e in self.standing() if e["window"]["signal"] < str(before.date())]
        return (made[-1], pd.read_parquet(self.at(made[-1]) / LIST)["symbol"].tolist()) if made else (None, [])

    def standing(self) -> list[dict]:
        """The lines of the lists that count: every one that was made, came out the same a second time, and is not void. One without its second computation is no list yet."""
        open_ = {e["window"]["signal"] for e in self.without_an_end()}
        entries = self.entries()
        void = {e["window"]["signal"] for e in entries if e["verdict"] == VOID}
        return [e for e in entries if e["verdict"] == MADE and e["window"]["signal"] not in void | open_]

    def without_an_end(self) -> list[dict]:
        """The lines, of a list or that there is none, that have neither come out the same a second time nor are void."""
        entries, same = self.entries(), {(e["window"]["signal"], e["metrics"]["sha256"].get(LIST)) for e in self.ledger.read(TRIES) if e["verdict"] == SAME}
        void = {e["window"]["signal"] for e in entries if e["verdict"] == VOID}
        return [e for e in entries if e["verdict"] != VOID and e["window"]["signal"] not in void and (e["window"]["signal"], e["metrics"]["sha256"].get(LIST)) not in same]

    def end_what_is_open(self, now: pd.Timestamp, sessions: pd.DatetimeIndex, git: str) -> list[str]:
        """From 22:00 of the next signal day on an evening whose second computation was not made is void: one line each, with the reason, whatever the program was asked for. Gives their days."""
        out, here = [], now.tz_convert(PLACE).tz_localize(None)
        for line in self.without_an_end():
            day = line["window"]["signal"]
            if (list_days(sessions) > pd.Timestamp(day)).any() and here >= second_until(pd.Timestamp(day), sessions):
                pair = {"zh": f"{day} 的第二遍到下一个信号日 22:00 还没有做成，这一晚作废，{COUNTS_AS['zh']}",
                        "en": f"The second computation of {day} had not been made by 22:00 of the next signal day. That evening is void. {COUNTS_AS['en']}"}
                self._void_line(day, "list", git, line, {"again": {}, "which differ": [], "why": pair, "inputs": line["metrics"]["inputs"], "model": line["metrics"]["model"], **self.rules_of(day)})
                out.append(day)
        return out

    def _void_line(self, day: str, what: str, git: str, line: Mapping, said: Mapping) -> None:
        self.ledger.record_trial(FAMILY, f"{FAMILY}:{day}:void", f"scripts/hybrid_evening.py {what}", git, config_hash(dict(said)), {"signal": day}, {"sha256": line["metrics"]["sha256"], **said}, VOID, trials=0)

    def of(self, day: pd.Timestamp) -> dict | None:
        """The newest line of an evening that has one: its ``verdict`` is ``VOID`` when the evening is void."""
        return next((e for e in reversed(self.entries()) if e["window"]["signal"] == str(day.date())), None)

    def not_void(self, day: pd.Timestamp) -> None:
        """Nothing takes it back: a void evening is not computed a third time."""
        if (line := self.of(day)) and line["verdict"] == VOID and not line["metrics"]["which differ"]:
            raise Void(**line["metrics"]["why"])
        if (line and line["verdict"] == VOID) or any(e["verdict"] == VOID for e in self.tries(day)):
            raise Void(f"{day.date()} 这一晚已经作废：同一份输入再算一遍，结果不同。不再重算，也没有名单。", f"The evening of {day.date()} is void: the same inputs, computed once more, had given another result. It is not computed again and has no list.")

    def void(self, day: pd.Timestamp, now: pd.Timestamp, what: str, git: str, was: Mapping[str, str], again: Mapping[str, str], about: Mapping) -> None:
        """The second computation gave other files: one line says so, the files of the first stay as they are, and the program ends. ``was`` and ``again``: sha256 by file of the two computations."""
        differ, line = sorted(name for name in {*was, *again} if was.get(name) != again.get(name)), self.of(day)
        zh, en = zip(*(IN_WORDS.get(name, (name, name)) for name in differ))
        pair = {"zh": f"同一份输入、同一个存下的模型再算一遍，结果不同（{'、'.join(zh)}）。{day.date()} 这一晚作废，{COUNTS_AS['zh']}",
                "en": f"The same inputs and the same kept model, computed once more, gave another result ({', '.join(en)}). The evening of {day.date()} is void. {COUNTS_AS['en']}"}
        said = {"again": dict(again), "which differ": differ, "why": pair, **about}
        if line:
            self._void_line(str(day.date()), what, git, line, said)
        else:
            self.tried(day, now, what, VOID, git, {"sha256": dict(was), **said})
        raise Void(**pair)

    def rules_go_on(self, rules: Mapping[str, str]) -> None:
        """What may change from one evening to the next, and what may not. ``rules``: the sha256 of each entry of the rules by its title, as the program has just read them.

        - A rule that any line names must still be there, and word for word: another text, or none, refuses the evening.
        - A new rule may come. That its title is one that the program knows is asked where the rules are read (``RULES`` of the script), so the program has been changed for it.
        - The model and the figures of rule 3 may be others than before: only as the committed configuration has them, and the model only if the registration of the lists names it too. Both are asked before this
          (``the_one``, ``registered``, ``committed``), and every line names both by their sha256. Within one evening they stay (``same_model``)."""
        was = {}                                                                 # by each title the newest line that names it: a line about an earlier evening carries the rules of that one
        for e in self._lines():
            was |= e["metrics"].get(RULES) or {}
        if was:
            if gone := [title for title in was if title not in rules]:
                raise Refused(f"these rules stand in this book and no longer in the registration: {', '.join(gone)}")
            if other := [title for title, digest in was.items() if rules[title] != digest]:
                raise Refused(f"the text of these rules is not that of the newest line of this book that names them: {', '.join(other)}. What was written stays; a change is a rule of its own")

    def _lines(self) -> list[dict]:
        return sorted([*self.entries(), *self.ledger.read(TRIES)], key=lambda e: e["sequence"])

    def rules_of(self, day: str) -> dict:
        """Under which rules the list of an evening was made, for the later lines about it."""
        was = next((e["metrics"][RULES] for e in self.entries() if e["window"]["signal"] == day and e["metrics"].get(RULES)), None)
        return {RULES: was} if was else {}

    def same_model(self, day: pd.Timestamp, model: str) -> None:
        """An evening that was scored is computed a second time with the model of the first."""
        for e in (*(one for one in self.tries(day) if one["verdict"] == SCORED), *(one for one in self.entries() if one["window"]["signal"] == str(day.date()))):
            if (theirs := e["metrics"].get("model")) and theirs != model:
                raise Refused(f"{day.date()} has been scored with another model ({theirs[:12]}, not {model[:12]}): the same evening is only computed again with the same one")

    def not_later_than(self, now: pd.Timestamp) -> None:
        """A clock that was set back would open an evening that is over."""
        if (lines := self.ledger.read(TRIES)) and pd.Timestamp(last := lines[-1]["window"]["China time"]) > now:
            raise Refused(f"it is {now.tz_convert(PLACE):%Y-%m-%d %H:%M} in China, and the newest line of the ledger was written at {last}: the clock is wrong")

    def tries(self, day: pd.Timestamp) -> list[dict]:
        return [e for e in self.ledger.read(TRIES) if e["window"]["signal"] == str(day.date())]

    def same_inputs(self, day: pd.Timestamp, inputs: str) -> dict[str, str] | None:
        """What was written for an evening that has been scored: sha256 by file. Once it has, no other inputs are taken. None when it has not."""
        if not (done := [e for e in self.tries(day) if e["verdict"] == SCORED]):
            return None
        if done[0]["metrics"]["inputs"] != inputs:
            raise Refused(f"{day.date()} has been scored with other inputs ({done[0]['metrics']['inputs'][:12]}, not {inputs[:12]}): the same evening is only computed again from the same ones")
        return done[0]["metrics"]["sha256"]

    def tried(self, day: pd.Timestamp, now: pd.Timestamp, what: str, verdict: str, git: str, about: Mapping) -> dict:
        """One line for every try, also for one that was refused: when, what came of it and why, and from which inputs."""
        here = now.tz_convert(PLACE).floor("s").isoformat()
        number = len(self.tries(day)) + 1
        return self.ledger.record_trial(TRIES, f"{TRIES}:{day.date()}:{number}", f"scripts/hybrid_evening.py {what}", git, config_hash(dict(about)), {"signal": str(day.date()), "China time": here}, dict(about), verdict, trials=0)

    def new(self, day: pd.Timestamp) -> Path:
        """An empty folder for the files of an evening. One that a stopped run left without a line in the ledger counts for nothing."""
        path = self._waiting(str(day.date()))
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)
        return path

    def add(self, day: pd.Timestamp, verdict: str, command: str, git: str, config: str, about: Mapping, before: Callable[[], None] = lambda: None) -> dict:
        """First the files on the disk, then the line, then the folder under its name. ``before``: what is asked once more in the moment before the line; if it refuses, nothing stays."""
        name = str(day.date())
        waiting = self._waiting(name)
        if self.at(name).exists():
            raise Refused(f"{self.at(name)} is there, and no line of the ledger names it")
        files = {p.name: hash_file(p) for p in sorted(waiting.glob("*"))}
        for path in (*waiting.iterdir(), waiting, waiting.parent):
            handle = os.open(path, os.O_RDONLY)
            try:
                os.fsync(handle)
            finally:
                os.close(handle)
        try:
            before()
        except Refused:
            shutil.rmtree(waiting)
            raise
        entry = self.ledger.record_trial(FAMILY, f"{FAMILY}:{name}", command, git, config, {"signal": name}, {"sha256": files, **about}, verdict, trials=0)
        os.replace(waiting, self.at(name))
        return entry


__all__ = ["ALLOWED", "Book", "FIRST_SIGNAL_DAY", "KEPT", "LATE", "LIST", "MADE", "NoBook", "NoList", "NoSignalDay", "NotYet", "Over", "REFUSED", "SAME", "SCORED", "VOID", "STAYS", "Void", "choose", "choose_beside", "groups_of", "is_over", "list_days", "may_be_listed", "second_until", "still", "the_list", "third_of"]
