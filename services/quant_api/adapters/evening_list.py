"""The hybrid model's evening lists, as the page may show them (ALPHA_C37, section 12, rule 4).

Read only, from ``<runtime>/paper/hybrid_evening`` and nowhere else below it: ``ledger.jsonl`` (a hash chain, one line an evening with the
sha256 of every file of it), ``lists/<day>/`` and ``status.json``. Nothing of any evening leaves the server unless the published result of
the registered test is there, readable, not withdrawn and one of the four verdicts of rule 4; an evening whose records or files do not hold
gives no row. Only the fields named here are sent: no price, return, value or hit rate, and no comparison of two lists beyond the mark
"on the last list". A symbolic link below ``lists/`` is never followed.
"""
from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd

from quantagent.data.manifest import hash_file
from quantagent.research.trial_ledger import TrialLedger, TrialLedgerCorruption

from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.adapters.trading_calendar import read_sessions
from services.quant_api.config import ApiSettings

FOLDER = Path("paper/hybrid_evening")
FAMILY = "hybrid_evening_lists"
#: The program's record of its tries, in the same ledger. An evening that became void before it had a line among the lists stands here alone.
TRIES = "hybrid_evening_tries"
MADE, KEPT = "LIST", "NO LIST WITHIN THE LIMITS"
#: A later line of an evening, behind the one of its list or the one that there is none: the second computation gave other bits, so the
#: evening is void ("不同即作废"). Its metrics hold ``why``, a sentence in two languages, beside the first files' sha256 and what differed.
VOID = "VOID"
#: A line among the tries: the second computation gave every file of the evening's list again. Until it is there, or the VOID, the list is
#: shown to nobody (fourth supplement, point 8), and from 22:00 (China) of the next signal day the evening counts as void.
SAME = "THE SAME AGAIN"
SECOND_BY = time(22, 0)
#: The published words for the four verdicts of rule 4 (reached, effective, and "cannot tell" or closed, which are told apart by "inconclusive").
SHOWN = ("PASS", "EFFECTIVE", "FAIL")
#: ``status.json`` is a few sentences, but a refusal may name thousands of stocks; anything longer is not it.
STATUS_BYTES = 4 * 1024 * 1024
#: The command renews ``at`` every four to five minutes while it works or waits; after this it is not at work any more.
HEARTBEAT = timedelta(minutes=15)
#: Lists are made on every fifth session counted from this one, the study's first signal day.
FIRST_SIGNAL_DAY, EVERY = date(2019, 1, 8), 5
CHINA = ZoneInfo("Asia/Shanghai")
#: The evening of a list day lasts until the next session is about to open.
OVER = time(9, 15)
LEARNERS = ("ridge", "trees", "small", "gru")
#: The words of ``status.json`` and the ids the page knows them by.
STATES = {"waiting": "waiting", "collecting": "collecting", "refused for now": "refused", "no list": "noList", "kept": "kept", "listed": "listed", "stopped": "stopped"}
SIZES = ("small", "middle", "large")
#: The groups of inputs as the contributions name them, and the ids the page words.
GROUPS = {"甲": "company", "乙": "published", "丙": "intraday", "丁": "flows", "戊": "own", "己": "market", "标志": "flags",
          "the price path of sixty days": "path", "the same for every stock": "same"}
#: The Shenwan level-1 industries of the classification of 2021. The list writes one with its system in front, and an empty text for none.
SYSTEM = "SW2021:"
INDUSTRIES = (
    "农林牧渔", "基础化工", "钢铁", "有色金属", "电子", "家用电器", "食品饮料", "纺织服饰", "轻工制造", "医药生物", "公用事业", "交通运输", "房地产", "商贸零售",
    "社会服务", "综合", "建筑材料", "建筑装饰", "电力设备", "国防军工", "计算机", "传媒", "通信", "银行", "非银金融", "汽车", "机械设备", "煤炭", "石油石化", "环保",
    "美容护理",
)
#: Nothing known of what the scheduled command is doing.
NO_STATUS = {"state": "missing", "day": None, "listDay": False, "step": None, "why": [], "nextTry": None, "nextListDay": None, "at": None}


class Unreadable(ValueError):
    """A file that is there and does not hold; ``kind`` is what the page says of it."""

    kind = "files"


class Broken(Unreadable):
    """The records of the evenings do not hold together."""

    kind = "ledger"


class Changed(Unreadable):
    """A file whose sha256 is not the one the ledger holds."""

    kind = "hash"


class NoResult(ValueError):
    """The registered test has no published result that a list may be shown under."""


def _day(value: Any) -> str:
    return date.fromisoformat(value).isoformat()


def _time(value: Any) -> str:
    found = datetime.fromisoformat(value)
    if found.tzinfo is None:
        raise Unreadable(f"a time without its zone: {value}")
    return found.isoformat()


def _pair(value: Any) -> dict[str, str]:
    if not (isinstance(value, dict) and isinstance(value.get("zh"), str) and isinstance(value.get("en"), str)):
        raise Unreadable(f"not a sentence in two languages: {value!r}")
    return {"zh": value["zh"], "en": value["en"]}


def _pairs(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise Unreadable(f"not a list of sentences: {value!r}")
    return [_pair(one) for one in value]


def _number(value: Any) -> float:
    if not math.isfinite(found := float(value)):
        raise Unreadable(f"no figure: {value!r}")
    return found


class EveningListAdapter:
    def __init__(self, settings: ApiSettings, securities: SecurityDirectory, published: Callable[[], dict[str, Any] | None]) -> None:
        self._root = settings.runtime_root
        self._folder = self._root / FOLDER
        self._securities = securities
        #: The published result of the registered test, from the adapter that the model's page reads.
        self._published = published

    def _may_show(self) -> bool:
        result = self._published()
        return bool(result) and result["state"] == "published" and result["standing"] != "withdrawn" and result["verdict"] in SHOWN

    # -- the ledger and the evenings -------------------------------------------------------------------------

    def _entries(self) -> list[dict[str, Any]]:
        """The evenings the ledger names, oldest first. Every folder of an evening has its line: the folders are looked at first, as the
        program writes the line before it gives a folder its name."""
        try:
            lists = self._folder / "lists"
            folders = {path.name for path in lists.iterdir() if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.name)} if lists.exists() else set()
            found: dict[str, dict[str, Any]] = {}
            ledger = TrialLedger(self._folder / "ledger.jsonl")
            for row in ledger.read(FAMILY):
                day, verdict = _day(row["window"]["signal"]), row["verdict"]
                if day in found and found[day]["void"]:
                    raise Broken(f"an entry after the evening of {day} was made void")
                if verdict == VOID:
                    if day not in found:
                        raise Broken(f"an evening made void of which nothing was recorded: {day}")
                    found[day]["void"] = _pair(row["metrics"]["why"])
                    continue
                if verdict not in (MADE, KEPT) or not isinstance(row["metrics"]["sha256"], dict):
                    raise Broken(f"an entry the page does not know: {verdict}")
                unfinished = not (lists / day).is_dir() and (lists / f".{day}.unfinished").is_dir()
                found[day] = {"day": day, "verdict": verdict, "sha256": row["metrics"]["sha256"], "unfinished": unfinished, "void": None, "confirmed": False}
            if without := folders - set(found):
                raise Broken(f"an evening without its line in the ledger: {sorted(without)[0]}")
            for row in ledger.read(TRIES):
                if row["verdict"] not in (SAME, VOID):
                    continue
                day = _day(row["window"]["signal"])
                if row["verdict"] == VOID:
                    entry = found.setdefault(day, {"day": day, "verdict": None, "sha256": {}, "unfinished": False, "void": None, "confirmed": False})
                    entry["void"] = entry["void"] or _pair(row["metrics"]["why"])
                elif day in found and row["metrics"]["sha256"] == {name: digest for name, digest in found[day]["sha256"].items() if name != "list.json"}:
                    found[day]["confirmed"] = True  # of these files, not of others that the evening may have had
        except Broken:
            raise
        except Exception as exc:  # whatever is wrong with the record, no evening is believed
            raise Broken(f"the ledger: {exc}") from exc
        return [found[day] for day in sorted(found)]

    def _evening(self, entry: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        """The folder of an evening whose files are, now, exactly those the ledger names, and what its list.json says."""
        lists = self._folder / "lists"
        folder = lists / entry["day"]
        try:
            if lists.is_symlink() or folder.is_symlink() or any(path.is_symlink() for path in folder.iterdir()):
                raise Unreadable(f"{folder.name} holds a link")
            held = {path.name: path for path in folder.iterdir()}
            if set(held) != set(entry["sha256"]):
                raise Unreadable(f"{folder.name} has not the files the ledger names")
            for name, path in sorted(held.items()):
                if hash_file(path) != entry["sha256"][name]:
                    raise Changed(f"{folder.name}/{name} is not the file the ledger names")
            said = json.loads(held["list.json"].read_text(encoding="utf-8"))
            if said["day"] != entry["day"] or said["verdict"] != entry["verdict"]:
                raise Unreadable("list.json is of another evening")
        except Unreadable:
            raise
        except Exception as exc:
            raise Unreadable(f"{folder.name}: {exc!r}") from exc
        return folder, said

    # -- one list --------------------------------------------------------------------------------------------

    def _rows(self, folder: Path, kept: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
        """``kept``: the stocks of the last list that stand on this one because their ex-rights step is not settled, each with why. They
        have no place, score or rank, and every other stock has all of them."""
        table = pd.read_parquet(folder / "list.parquet")
        if "kept" not in table or table["kept"].dtype != bool or set(table.loc[table["kept"], "symbol"].astype(str)) != set(kept):
            raise Unreadable("the kept stocks of the list are not those list.json names")
        rows = []
        for one in table.to_dict("records"):
            symbol, industry, size = str(one["symbol"]), one["industry"], one["size_third"]
            place = score = ranks = None
            if one["kept"]:
                if not (bool(one["on_the_last_list"]) and all(pd.isna(one[column]) for column in ("place", "score", *(f"rank_{learner}" for learner in LEARNERS)))):
                    raise Unreadable(f"a kept stock with a figure, or not of the last list: {symbol}")
            else:
                ranks = {learner: _number(one[f"rank_{learner}"]) for learner in LEARNERS}
                if any(not -0.5 <= rank <= 0.5 for rank in ranks.values()):
                    raise Unreadable("a rank outside -0.5 to 0.5")
                place, score = int(_number(one["place"])), _number(one["score"])
            name = industry.removeprefix(SYSTEM) if isinstance(industry, str) and industry.startswith(SYSTEM) else None
            if not (industry == "" or name in INDUSTRIES):
                raise Unreadable(f"an industry that is none of the classification: {industry!r}")
            rows.append({
                "symbol": symbol, "name": self._securities.name(symbol),
                "industry": name, "sizeThird": size if size in SIZES else None,
                "place": place, "score": score, "ranks": ranks,
                "isNew": not bool(one["on_the_last_list"]), "kept": kept.get(symbol),
            })
        if len({row["symbol"] for row in rows}) != len(rows):
            raise Unreadable("a stock twice")
        return rows

    def _list(self, entry: dict[str, Any]) -> dict[str, Any]:
        folder, said = self._evening(entry)
        try:
            before, rule = said["the list before"], said["rule 3"]
            rows = self._rows(folder, {str(one["symbol"]): _pair(one["why"]) for one in said["kept"]})
            if len(rows) != said["names"]:
                raise Unreadable(f"{len(rows)} rows, list.json says {said['names']}")
            scored = len(pd.read_parquet(folder / "scores.parquet", columns=["symbol"])) if (folder / "scores.parquet").is_file() else None
            return {
                "day": entry["day"], "before": None if before is None else _day(before), "lastTraining": _day(said["last session of its training"]),
                "said": _pairs(said["to be said"]), "marks": _pairs(rule["marks"]), "told": _pairs(rule["told"]),
                "scored": scored, "rows": rows,
            }
        except Unreadable:
            raise
        except Exception as exc:
            raise Unreadable(f"{folder.name}: {exc!r}") from exc

    # -- the calendar and the status -------------------------------------------------------------------------

    def _calendar(self) -> tuple[list[date], list[date]]:
        """Every session, and of them the ones on which a list is made; nothing where the calendar cannot be read."""
        sessions, _ = read_sessions(self._root)
        days = sessions[sessions.index(FIRST_SIGNAL_DAY)::EVERY] if FIRST_SIGNAL_DAY in sessions else []
        return sessions, days

    @staticmethod
    def _over(day: date, sessions: list[date], now: datetime) -> bool:
        """Whether the evening of a day has ended: 09:15 of the next session, in China; past the calendar's last session, with its day."""
        after = next((session for session in sessions if session > day), None)
        if after is None:
            return now.astimezone(CHINA).date() > day
        return now >= datetime.combine(after, OVER, CHINA)

    def _said(self) -> dict[str, Any]:
        """What the scheduled command last wrote of itself: missing, torn, or as it says."""
        path = self._folder / "status.json"
        if not path.exists() and not path.is_symlink():
            return dict(NO_STATUS)
        try:
            if path.is_symlink() or path.stat().st_size > STATUS_BYTES:
                raise Unreadable("not the note of the command")
            said = json.loads(path.read_text(encoding="utf-8"))
            return {
                "state": STATES[said["state"]], "day": _day(said["day"]), "listDay": False, "step": None if said["step"] is None else _pair(said["step"]),
                "why": _pairs(said["why"]), "nextTry": None if said["next try"] is None else _time(said["next try"]),
                "nextListDay": None if said["next list day"] is None else _day(said["next list day"]), "at": _time(said["at"]),
            }
        except Exception:
            return {**NO_STATUS, "state": "torn"}

    def _status(self, status: dict[str, Any], newest: str | None, sessions: list[date], days: list[date], now: datetime) -> dict[str, Any]:
        """Older than what has happened since, it is not believed."""
        if status["day"] is None:
            return status
        day = date.fromisoformat(status["day"])
        passed = any(listed > day and self._over(listed, sessions, now) for listed in days)
        unfinished = status["state"] in ("collecting", "refused") and self._over(day, sessions, now)
        if passed or unfinished or (newest is not None and newest > status["day"]):
            return {**NO_STATUS, "state": "stale", "day": status["day"], "at": status["at"]}
        halted = status["state"] in ("collecting", "refused") and now - datetime.fromisoformat(status["at"]) > HEARTBEAT
        return {**status, "state": "halted" if halted else status["state"], "listDay": day in days}

    # -- what the page asks for ------------------------------------------------------------------------------

    @staticmethod
    def _shows(entry: dict[str, Any]) -> bool:
        """Whether the stocks of an evening may leave the server: a list was made, computed a second time with the same files, and not void."""
        return entry["verdict"] == MADE and entry["confirmed"] and not entry["void"]

    @staticmethod
    def _expire(entries: list[dict[str, Any]], days: list[date], now: datetime) -> None:
        """An evening, with a list or with the word that there is none, whose second computation did not come by 22:00 of the next signal
        day counts as void, as the program makes it."""
        for entry in entries:
            after = next((one for one in days if one > date.fromisoformat(entry["day"])), None)
            entry["expired"] = bool(entry["verdict"] in (MADE, KEPT) and not entry["confirmed"] and not entry["void"]
                                    and after and now >= datetime.combine(after, SECOND_BY, CHINA))

    def _since(self, entries: list[dict[str, Any]], listed: list[str], said: dict[str, Any], status: dict[str, Any], recorded: set[str],
               sessions: list[date], days: list[date], now: datetime) -> list[dict[str, Any]]:
        """Every evening after the newest list that stands, the newest first, and what became of it: void, no list within the limits,
        ended without one (the command says why), or passed with nothing written of it. The one place that says what is newer than
        the newest list."""
        after = listed[0] if listed else ""
        found: dict[str, dict[str, Any]] = {}
        for entry in entries:
            if entry["day"] > after:
                what = "void" if entry["void"] or entry["expired"] else "once" if entry["verdict"] == MADE else "kept"
                found[entry["day"]] = {"what": what, "why": [entry["void"]] if entry["void"] else [], "hadList": entry["verdict"] == MADE}
        over = next((one.isoformat() for one in reversed(days) if self._over(one, sessions, now)), None)
        day, state = status["day"], status["state"]
        # the command says why no list was made; "stopped" says it too, once the evening is over
        if day and status["listDay"] and day > after and day not in recorded and (state == "noList" or state == "stopped" and over is not None and day <= over):
            found[day] = {"what": "none", "why": status["why"], "hadList": False}
        # the last list evening that is over and of which nothing was written: only evenings since the book, or the command, has been there
        begun = over is not None and (bool(recorded) and over > max(recorded) or said["day"] is not None and over >= said["day"])
        if begun and over > after and over not in recorded and over not in found:
            found[over] = {"what": "unrecorded", "why": [], "hadList": False}
        return [{"day": one, **found[one]} for one in sorted(found, reverse=True)]

    def view(self, day: str | None = None, now: datetime | None = None) -> dict[str, Any]:
        """The list of a day, or the newest one, with what became of the evenings since."""
        now = now or datetime.now(CHINA)
        answer: dict[str, Any] = {"state": "none", "broken": None, "wrong": None, "days": [], "newest": None, "list": None, "void": [], "voided": None, "since": [],
                                  "status": dict(NO_STATUS), "nextListDay": None, "calendar": "ok", "sourcePath": f"runtime/{FOLDER.as_posix()}"}
        if not self._may_show():
            return answer | {"state": "noResult"}
        # read before the ledger: the program writes the line of an evening before it says that it has listed it
        said = self._said()
        try:
            entries = self._entries()
            if said["state"] in ("listed", "kept") and said["day"] not in {entry["day"] for entry in entries}:
                raise Broken(f"the status says {said['state']} for {said['day']}, and the ledger does not hold that evening")
        except Broken as exc:
            return answer | {"state": "unreadable", "broken": exc.kind, "wrong": str(exc)}
        recorded = {entry["day"] for entry in entries}
        entries = [entry for entry in entries if not entry["unfinished"]]
        sessions, days = self._calendar()
        self._expire(entries, days, now)
        listed = {entry["day"]: entry for entry in entries if self._shows(entry)}
        void = {entry["day"]: entry["void"] for entry in entries if entry["void"] or entry["expired"]}
        answer["days"], answer["void"] = sorted(listed, reverse=True), sorted(void, reverse=True)
        # a list that is waiting for its second computation may be asked for: the answer is the one before it, as the notice says
        if day is not None and day not in {entry["day"] for entry in entries if entry["verdict"] == MADE or entry["void"] or entry["expired"]}:
            raise KeyError(day)
        newest = entries[-1] if entries else None
        if newest:
            verdict = "void" if newest["day"] in void else "kept" if newest["verdict"] == KEPT else "list" if newest["confirmed"] else "once"
            answer["newest"] = {"day": newest["day"], "verdict": verdict, "holds": True}
            if newest["verdict"] == KEPT:
                try:
                    self._evening(newest)
                except Unreadable as exc:
                    answer["newest"]["holds"], answer["wrong"] = False, str(exc)
        # of a void evening not one stock: what is shown in its place is the last list before it that is not void
        if day in void:
            answer["voided"] = {"day": day, "why": void[day], "hadList": any(entry["day"] == day and entry["verdict"] == MADE for entry in entries)}
            shown = next((one for one in answer["days"] if one < day), None)
        else:
            shown = day if day in listed else next((one for one in answer["days"] if day is None or one < day), None)
        if shown:
            try:
                answer |= {"state": "listed", "list": self._list(listed[shown])}
            except Unreadable as exc:
                answer |= {"state": "unreadable", "broken": exc.kind, "wrong": str(exc)}
        made = {entry["day"] for entry in entries}
        # the evening that is going on, if it has no line yet, and else the next one
        coming = next((one for one in days if one.isoformat() not in made and not self._over(one, sessions, now)), None)
        status = answer["status"] = self._status(said, newest and newest["day"], sessions, days, now)
        answer["since"] = self._since(entries, answer["days"], said, status, recorded, sessions, days, now)
        # nothing of a list that waits for its second computation, through the command's sentences either
        if any(one["what"] == "once" and one["day"] == status["day"] for one in answer["since"]):
            answer["status"] = {**status, "why": []}
        answer["nextListDay"] = coming and coming.isoformat()
        answer["calendar"] = "unreadable" if not days else "ends" if coming is None else "ok"
        return answer

    def contributions(self, day: str, symbol: str) -> list[dict[str, Any]] | dict[str, Any]:
        """What the groups of inputs gave each learner for one stock of the list of that day; of a kept stock, which has no score, why it
        is kept."""
        if not self._may_show():
            raise NoResult("no published result that a list may be shown under")
        entry = next((one for one in self._entries() if one["day"] == day and self._shows(one) and not one["unfinished"]), None)
        if entry is None:
            raise KeyError(day)
        row = next((row for row in self._list(entry)["rows"] if row["symbol"] == symbol), None)
        if row is None:
            raise KeyError(symbol)
        if row["kept"]:
            return {"kept": row["kept"]}
        try:
            table = pd.read_parquet(self._folder / "lists" / day / "contributions.parquet", filters=[("symbol", "==", symbol)])
            rows = [{"learner": str(one["learner"]), "groupId": GROUPS.get(str(one["group"]), str(one["group"])), "contribution": _number(one["contribution"])}
                    for one in table.to_dict("records")]
        except Exception as exc:
            raise Unreadable(f"contributions of {day}: {exc!r}") from exc
        if not rows or any(row["learner"] not in LEARNERS for row in rows):
            raise Unreadable(f"no contributions the page knows for {symbol}")
        return rows
