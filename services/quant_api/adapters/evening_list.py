"""The hybrid model's evening lists, as the page may show them (ALPHA_C37, section 12, rule 4).

Read only, from ``<runtime>/paper/hybrid_evening`` and nowhere else below it: ``ledger.jsonl`` (a hash chain, one line an evening with the
sha256 of every file of it), ``lists/<day>/`` and ``status.json``. An evening whose chain or files do not hold gives no row. Only the fields
named here leave the server: no price, return, value or hit rate, and no comparison of two lists beyond the mark "on the last list".
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from quantagent.data.manifest import hash_file
from quantagent.research.trial_ledger import TrialLedger, TrialLedgerCorruption

from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.adapters.trading_calendar import read_sessions
from services.quant_api.config import ApiSettings

FOLDER = Path("paper/hybrid_evening")
INDUSTRIES = Path("data/u0/pit/industry_sw/industry_sw.parquet")
FAMILY = "hybrid_evening_lists"
MADE, KEPT = "LIST", "NO LIST WITHIN THE LIMITS"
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


class Unreadable(ValueError):
    """A file that is there and does not hold."""


def _day(value: Any) -> str:
    return date.fromisoformat(value).isoformat()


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
    def __init__(self, settings: ApiSettings, securities: SecurityDirectory) -> None:
        self._root = settings.runtime_root
        self._folder = self._root / FOLDER
        self._securities = securities

    # -- the ledger and the evenings -------------------------------------------------------------------------

    def _entries(self) -> list[dict[str, Any]]:
        """The evenings the ledger names, oldest first. One whose folder is still under its unfinished name is not there yet."""
        try:
            rows = TrialLedger(self._folder / "ledger.jsonl").read(FAMILY)
            found = []
            for row in rows:
                day, verdict = _day(row["window"]["signal"]), row["verdict"]
                if verdict not in (MADE, KEPT) or not isinstance(row["metrics"]["sha256"], dict):
                    raise Unreadable(f"an entry the page does not know: {verdict}")
                if not (self._folder / "lists" / day).is_dir() and (self._folder / "lists" / f".{day}.unfinished").is_dir():
                    continue
                found.append({"day": day, "verdict": verdict, "sha256": row["metrics"]["sha256"]})
        except (TrialLedgerCorruption, OSError, KeyError, TypeError, ValueError) as exc:
            raise Unreadable(f"the ledger: {exc}") from exc
        return found

    def _evening(self, entry: dict[str, Any]) -> Path:
        """The folder of an evening whose files are, now, exactly those the ledger names."""
        folder = self._folder / "lists" / entry["day"]
        try:
            held = {path.name: hash_file(path) for path in folder.iterdir()}
        except OSError as exc:
            raise Unreadable(f"{folder.name}: {exc}") from exc
        if held != entry["sha256"]:
            raise Unreadable(f"{folder.name} is not what the ledger names")
        return folder

    # -- one list --------------------------------------------------------------------------------------------

    def _rows(self, folder: Path) -> list[dict[str, Any]]:
        table = pd.read_parquet(folder / "list.parquet")
        industries = self._industry_names()
        rows = []
        for one in table.to_dict("records"):
            ranks = {learner: _number(one[f"rank_{learner}"]) for learner in LEARNERS}
            if any(not -0.5 <= rank <= 0.5 for rank in ranks.values()):
                raise Unreadable("a rank outside -0.5 to 0.5")
            symbol, industry, size = str(one["symbol"]), one.get("industry"), one.get("size_third")
            rows.append({
                "symbol": symbol, "name": self._securities.name(symbol),
                "industry": industries(industry) if isinstance(industry, str) and industry else None,
                "sizeThird": size if size in SIZES else None,
                "place": int(_number(one["place"])), "score": _number(one["score"]), "ranks": ranks,
                "isNew": not bool(one["on_the_last_list"]),
            })
        if len({row["symbol"] for row in rows}) != len(rows):
            raise Unreadable("a stock twice")
        return rows

    def _industry_names(self):
        """The name of a Shenwan level-1 industry for what the list holds: a code of the classification, or a name with its system."""
        try:
            table = pd.read_parquet(self._root / INDUSTRIES, columns=["industry", "industry_code", "system"])
        except (OSError, ValueError, KeyError):
            table = pd.DataFrame(columns=["industry", "industry_code", "system"])
        names: dict[str, str] = {}
        # the system of 2021 is the one in force, and wins where both have a code
        for industry, code, system in table.drop_duplicates().sort_values("system").itertuples(index=False):
            name = str(industry).split(":", 1)[-1]
            names[str(code)] = names[str(code)[:2]] = name

        def of(value: str) -> str:
            if ":" in value:
                return value.split(":", 1)[1]
            return names.get(value) or (names.get(value[:2]) if value.isdigit() and len(value) == 6 else None) or value

        return of

    def _list(self, entry: dict[str, Any]) -> dict[str, Any]:
        folder = self._evening(entry)
        try:
            said = json.loads((folder / "list.json").read_text(encoding="utf-8"))
            if said["day"] != entry["day"] or said["verdict"] != entry["verdict"]:
                raise Unreadable("list.json is of another evening")
            before, rule = said["the list before"], said["rule 3"]
            rows = self._rows(folder)
            if len(rows) != said["names"]:
                raise Unreadable(f"{len(rows)} rows, list.json says {said['names']}")
            scored = len(pd.read_parquet(folder / "scores.parquet", columns=["symbol"])) if (folder / "scores.parquet").is_file() else None
            return {
                "day": entry["day"], "before": None if before is None else _day(before), "lastTraining": _day(said["last session of its training"]),
                "said": _pairs(said["to be said"]), "marks": _pairs(rule["marks"]), "told": _pairs(rule["told"]),
                "scored": scored, "rows": rows,
            }
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise Unreadable(f"{folder.name}: {exc}") from exc

    # -- the calendar and the status -------------------------------------------------------------------------

    def _calendar(self) -> tuple[list[date], list[date]]:
        """Every session, and of them the ones on which a list is made; nothing where the calendar cannot be read."""
        sessions, _ = read_sessions(self._root)
        days = sessions[sessions.index(FIRST_SIGNAL_DAY)::EVERY] if FIRST_SIGNAL_DAY in sessions else []
        return sessions, days

    @staticmethod
    def _over(day: date, sessions: list[date], now: datetime) -> bool:
        """Whether the evening of a day has ended: 09:15 of the next session, in China."""
        after = next((session for session in sessions if session > day), None)
        return after is not None and now >= datetime.combine(after, OVER, CHINA)

    def _status(self, newest: str | None, sessions: list[date], days: list[date], now: datetime) -> dict[str, Any]:
        """What the scheduled command last said of itself: missing, torn or older than what has happened since, each told apart."""
        empty = {"state": "missing", "day": None, "step": None, "why": [], "nextTry": None, "nextListDay": None, "at": None}
        path = self._folder / "status.json"
        if not path.is_file():
            return empty
        try:
            said = json.loads(path.read_text(encoding="utf-8"))
            at = datetime.fromisoformat(said["at"])
            if at.tzinfo is None:
                raise Unreadable("a time without its zone")
            status = {
                "state": STATES[said["state"]], "day": _day(said["day"]), "step": None if said["step"] is None else _pair(said["step"]),
                "why": _pairs(said["why"]), "nextTry": None if said["next try"] is None else datetime.fromisoformat(said["next try"]).isoformat(),
                "nextListDay": None if said["next list day"] is None else _day(said["next list day"]), "at": at.isoformat(),
            }
        except (OSError, KeyError, TypeError, ValueError):
            return {**empty, "state": "torn"}
        day = date.fromisoformat(status["day"])
        passed = any(listed > day and self._over(listed, sessions, now) for listed in days)
        unfinished = status["state"] in ("collecting", "refused") and self._over(day, sessions, now)
        if passed or unfinished or (newest is not None and newest > status["day"]):
            return {**empty, "state": "stale", "day": status["day"], "at": status["at"]}
        return status

    # -- what the page asks for ------------------------------------------------------------------------------

    def view(self, day: str | None = None, now: datetime | None = None) -> dict[str, Any]:
        """The list of a day, or the newest one, with what became of the evenings since."""
        now = now or datetime.now(CHINA)
        sessions, days = self._calendar()
        answer: dict[str, Any] = {"state": "none", "broken": None, "days": [], "newest": None, "list": None, "sourcePath": f"runtime/{FOLDER.as_posix()}"}
        try:
            entries = self._entries()
        except Unreadable:
            entries = []
            answer |= {"state": "unreadable", "broken": "ledger"}
        newest = entries[-1] if entries else None
        listed = {entry["day"]: entry for entry in entries if entry["verdict"] == MADE}
        answer["days"] = sorted(listed, reverse=True)
        if newest:
            answer["newest"] = {"day": newest["day"], "verdict": "list" if newest["verdict"] == MADE else "kept"}
        if day is not None and day not in listed:
            raise KeyError(day)
        if shown := day or (answer["days"][0] if listed else None):
            try:
                answer |= {"state": "listed", "list": self._list(listed[shown])}
            except Unreadable:
                answer |= {"state": "unreadable", "broken": "files", "list": None}
        today = now.astimezone(CHINA).date()
        made = {entry["day"] for entry in entries}
        coming = next((one for one in days if (one > today or (one == today and one.isoformat() not in made))), None)
        answer["status"] = self._status(newest and newest["day"], sessions, days, now)
        # the evening that is going on may have begun yesterday
        if answer["status"]["state"] in ("collecting", "refused"):
            coming = date.fromisoformat(answer["status"]["day"])
        answer["nextListDay"] = coming and coming.isoformat()
        return answer

    def contributions(self, day: str, symbol: str) -> list[dict[str, Any]]:
        """What the groups of inputs gave each learner for one stock of the list of that day."""
        entry = next((one for one in self._entries() if one["day"] == day and one["verdict"] == MADE), None)
        if entry is None:
            raise KeyError(day)
        listed = {row["symbol"] for row in self._list(entry)["rows"]}
        if symbol not in listed:
            raise KeyError(symbol)
        try:
            table = pd.read_parquet(self._folder / "lists" / day / "contributions.parquet", filters=[("symbol", "==", symbol)])
            rows = [{"learner": str(one["learner"]), "groupId": GROUPS.get(str(one["group"]), str(one["group"])), "contribution": _number(one["contribution"])} for one in table.to_dict("records")]
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise Unreadable(f"contributions of {day}: {exc}") from exc
        if not rows or any(row["learner"] not in LEARNERS for row in rows):
            raise Unreadable(f"no contributions the page knows for {symbol}")
        return rows
