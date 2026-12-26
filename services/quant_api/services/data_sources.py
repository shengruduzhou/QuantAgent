"""Where the research data come from, for which years, and what the checks of each table found.

configs/data_sources.json holds the words and says where to look. Every figure is read from the manifests and the check
files when the page asks, and a state is never better than what was measured: what cannot be read, was compared only in part
or was found on another version of a table is not "passed". Beside the trading calendar only small JSON files below
runtime/data are opened, never one of the tables.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
import shlex
from typing import Any
from zoneinfo import ZoneInfo

from quantagent.data.ashare.eod_reconcile import REGISTERS, judge, standing
from services.quant_api.adapters.trading_calendar import read_sessions
from services.quant_api.adapters.utils import read_json
from services.quant_api.config import ApiSettings
from services.quant_api.services.governance import BLIND_START
from services.quant_api.services.jobs import shell_prefix
from services.quant_api.services.schedule import DUE, KEPT_FROM, scheduled

SOURCES = Path("configs/data_sources.json")
CHINA = ZoneInfo("Asia/Shanghai")
LARGEST_JSON = 4 << 20
#: What changes in the name of a folder: a day, with a letter from its second version on, and the number of a version.
_CHANGING = {r"\{date\}": r"(\d{4}-?\d\d-?\d\d)([a-z]?)", r"\{n\}": r"(\d+)"}
#: What the check files write for a result. Any other word, and none, is not a measurement.
_VERDICTS = {"True": "passed", "PASS": "passed", "COMPLETE": "passed", "False": "failed", "FAIL": "failed", "INCOMPLETE": "failed"}
#: What some parts of a check may be while it is still partly passed. A year or a weekly copy that failed is left out and the others
#: are used; a day that failed stays in its series for ever, so one of them fails the check of all days (ENG_EOD4).
_ONLY_LIMITS = {"year": {"failed", "unmeasured"}, "time": {"failed", "unmeasured"}, "day": {"unmeasured"}}
#: From commit 8ff847f8 on a manifest says null where nobody counted the rows that were known too early. Until then its writer put 0.
COUNTED_SINCE = datetime.fromisoformat("2026-12-23T03:12:15+09:00")


@dataclass(frozen=True)
class _Checked:
    """A check file as it was read: what it holds, by day where every day has a folder of its own."""

    held: Any
    #: False where it does not say which version of a table it was made on.
    named: bool
    #: Where it was made on another version of a table, it says nothing about this one: that part is left out.
    other: bool


class DataSourcesService:
    def __init__(self, settings: ApiSettings, holding: Callable[[str], bool | None] = lambda session: None) -> None:
        self.settings = settings
        #: Whether the paper account holds stocks when a session opens; None where nobody can tell.
        self._holding = holding
        #: What each file held when it was read and its fingerprint, with the time and size it had then.
        self._known: dict[Path, tuple[tuple[int, int], Any, str]] = {}

    def view(self, now: datetime | None = None) -> dict[str, Any]:
        record, now = read_json(self.settings.project_root / SOURCES), (now or datetime.now(CHINA)).astimezone(CHINA)
        if not isinstance(record, dict):
            return {"sources": None, "returnsUntil": None, "blindFrom": BLIND_START, "sourcePath": SOURCES.as_posix()}
        until, sessions = record["returns_until"], [day.isoformat() for day in read_sessions(self.settings.runtime_root)[0]]
        return {
            "sources": [self._source(source, now, sessions) for source in record["sources"]],
            #: The last day whose returns research may use, as the research panel itself records it.
            "returnsUntil": _day(_at(self._json(self.settings.runtime_root / until["file"]), until["at"])),
            "blindFrom": BLIND_START,
            "sourcePath": SOURCES.as_posix(),
        }

    def _source(self, source: dict[str, Any], now: datetime, sessions: list[str]) -> dict[str, Any]:
        folders = self._folders(source)
        tables = [self._table(table, folders) for table in source["tables"]]
        files = list(dict.fromkeys(check.get("file", source.get("check_file")) for check in source["checks"]))
        read = {name: self._checked(name, source, folders) for name in files}
        rows, stocks = [row["rows"] for row in tables], [row["stocks"] for row in tables]
        #: Of the largest table: the same rows can stand in several.
        size = None if None in rows else max(rows)
        made = [(check, read[check.get("file", source.get("check_file"))]) for check in source["checks"]]
        parts = [_parts(check, file) for check, file in made]
        checks = [_check(check, file, its, size) for (check, file), its in zip(made, parts)]
        #: Why the table itself is not measured, whatever its checks say.
        problem = "missing" if not all(row["found"] for row in tables) else "unreadable" if not all(row["readable"] for row in tables) else None
        days = {day for row in tables for day in row.pop("days")}
        answer = {
            **{field: source.get(field) for field in ("id", "subject", "label", "version", "row", "holds", "supplier", "terms", "limits", "renewal")},
            "usedBy": source["used_by"],
            "tables": tables,
            "rows": size,
            "stocks": max((count for count in stocks if count is not None), default=None),
            "dateStart": min(days, default=None),
            "dateEnd": max(days, default=None),
            #: The sessions since its first day that it does not have and that nobody can save any more.
            "lost": _lost(source.get("by_hand", {}).get("due"), days, sessions, now.date().isoformat()),
            "result": "unmeasured" if problem else _result(checks, parts),
            "problem": problem or ("otherVersion" if any(file.other for file in read.values()) else None),
            #: The years or days that a check, passed in others, did not pass or could not be made in. One that failed or is missing
            #: in all of them has no year of its own: it counts among the checks.
            "by": next((check["by"] for check in checks if check["by"]), None),
            "apart": _apart([its for check, its in zip(checks, parts) if check["state"] != "passed" and _passed_elsewhere(check, its)]),
            "checks": checks,
            #: Every file that a result was read from: a check may name another one than the check file of the source.
            "checksPaths": [self._shown(self._path(folders[-1], name)) for name in files],
        }
        return {**answer, "byHand": self._by_hand(source, answer, folders, now, sessions)}

    def _by_hand(self, source: dict[str, Any], answer: dict[str, Any], folders: list[Path], now: datetime, sessions: list[str]) -> dict[str, Any] | None:
        """What somebody has to do to renew the source, and when; None where nobody has to, or a job does it."""
        if "by_hand" not in source or scheduled(source["by_hand"]["job"]):
            return None
        told, today = source["by_hand"], now.date().isoformat()
        written = max((datetime.fromisoformat(row["builtAt"]) for row in answer["tables"] if row["builtAt"]), default=None)
        done = written.astimezone(CHINA).date().isoformat() if written else _day(folders[-1].name)
        due, until = DUE[told["due"]](sessions, answer["dateEnd"] or done, today)
        # The command names the day that is due, however late it is run; without a calendar the reader has to fill it in.
        names = {"due": due or "<YYYY-MM-DD>", "unused": self._unused(source, today, due)}
        # What is only needed while the paper account holds stocks is left out where it is known to hold none.
        steps = [step for step in told["steps"] if step.get("while") != "holding" or self._holding(due or today) is not False]
        return {"often": told["often"], "note": told["note"], "done": done, "through": answer["dateEnd"], "next": due, "until": until,
                "canWait": told["due"] not in KEPT_FROM,
                "steps": [{"does": step.get("does"), "command": self._command([run.format(**names) for run in step["run"]])} for step in steps]}

    def _command(self, runs: list[str]) -> str:
        """One line for the shell that starts these programs one after the other, each if the one before it ended well."""
        prefix = shell_prefix(self.settings.project_root)
        python = prefix.rpartition(" && ")[2]
        return f"{prefix} " + f" && {python} ".join(runs)

    def _table(self, table: dict[str, Any], folders: list[Path]) -> dict[str, Any]:
        """One table as its manifests describe it: the newest one, and the rows and the period of all where there is one a day."""
        paths = [self._path(folder, table["table"]) for folder in folders]
        written = [folder for folder in folders if self._path(folder, table["manifest"]).exists()] or folders[-1:]
        manifests = [self._json(self._path(folder, table["manifest"])) for folder in written]
        facts = [_facts(manifest, paths[-1].name) for manifest in manifests]
        days = [name for manifest in manifests for name, _ in _each(manifest, [*table["days"], "*"])] if "days" in table else [fact[end] for fact in facts for end in ("dateStart", "dateEnd") if fact[end]]
        rows = [fact["rows"] for fact in facts]
        return {
            **{field: facts[-1][field] for field in ("stocks", "builtAt")},
            "label": table.get("label"),
            "tablePath": self._shown(paths[-1]),
            "manifestPath": self._shown(self._path(written[-1], table["manifest"])),
            "found": all(self._inside(path) and path.exists() for path in paths),
            "readable": all(isinstance(manifest, dict) for manifest in manifests),
            "rows": None if None in rows else sum(rows),
            "days": days,
            "dateStart": min(days, default=None),
            "dateEnd": max(days, default=None),
            #: How the SHA-256 of the file, or its first digits, can be compared; without it the manifest has the fingerprint of the content.
            "sha256": facts[-1]["sha256"],
            "contentHash": facts[-1]["contentHash"],
            "sha256Command": f"sha256sum {shlex.quote(str(paths[-1]))}" if facts[-1]["sha256"] else None,
        }

    def _checked(self, name: str, source: dict[str, Any], folders: list[Path]) -> _Checked:
        """A check file, and whether it was made on the tables that stand there now."""
        held: dict[str, Any] = {}
        named, other = True, False
        for folder in folders:
            path = self._path(folder, name)
            record = self._json(path)
            if path.suffix == ".jsonl":  # one file about all days
                record = _step(record, folder.name)
            if record is not None:
                made = [self._made_on(table, name, record, folder, source) for table in source["tables"]]
                if False in made:
                    record, other = None, True
                elif True not in made:
                    named = False
            held[folder.name] = record
        return _Checked(held if source.get("every_folder") else held[folders[-1].name], named, other)

    def _made_on(self, table: dict[str, Any], name: str, record: Any, folder: Path, source: dict[str, Any]) -> bool | None:
        """Whether a check file was made on this version of a table; None where it does not say on which."""
        manifest, rule = self._json(self._path(folder, table["manifest"])), table.get("checked", {})
        facts = _facts(manifest, Path(table["table"]).name)
        if name == table["manifest"]:  # it describes its own table
            return True if facts["sha256"] or facts["contentHash"] else None
        if not rule or rule.get("file", source.get("check_file")) != name:
            return None
        if "rows" in rule:
            return facts["rows"] is not None and facts["rows"] == _total(record, rule["rows"])
        if "manifest" in rule:  # the manifest names the check file
            said, right = _at(manifest, rule["manifest"]), self._read(self._path(folder, name))[1]
        else:
            said, right = _at(record, rule["at"]), facts["sha256"] or facts["contentHash"]
        if "files" in rule:  # one fingerprint over those of several files
            each = [_at(manifest, ["files", file, "sha256"]) for file in rule["files"]]
            right = None if None in each else hashlib.sha256("".join(each).encode()).hexdigest()
        return said is not None and said == right

    def _folders(self, source: dict[str, Any]) -> list[Path]:
        """The newest finished folder of the name a source gives, or every one of them, the oldest first; the first of all can
        have a name of its own."""
        folders = [*([self.settings.runtime_root / source["first"]] if "first" in source else []), *(folder for _, folder in self._named(source["folder"]))]
        if not source.get("every_folder"):
            folders = [folder for folder in folders if self._finished(folder, source)][-1:] or folders[-1:]
        return folders or [self.settings.runtime_root / source["folder"]]

    def _named(self, name: str) -> list[tuple[tuple[Any, ...], Path]]:
        """Every folder with this name, whatever changes in it, the oldest first and each with its age."""
        found: list[tuple[tuple[Any, ...], Path]] = [((), self.settings.runtime_root)]
        for part in Path(name).parts:
            if "{" not in part:
                found = [(age, folder / part) for age, folder in found]
                continue
            shape = re.escape(part)
            for mark, form in _CHANGING.items():
                shape = shape.replace(mark, form)
            found = [((*age, *(int(piece.replace("-", "")) if piece[:1].isdigit() else piece for piece in match.groups())), inner)
                     for age, folder in found if self._inside(folder) and folder.is_dir()
                     for inner in folder.iterdir() if (match := re.fullmatch(shape, inner.name))]
        return sorted(found)

    def _finished(self, folder: Path, source: dict[str, Any]) -> bool:
        """The manifest is written last: a folder without one is still being filled, and so is one whose manifest says that pages
        are missing ("whole")."""
        manifests = [(table, self._path(folder, table["manifest"])) for table in source["tables"]]
        return all(path.exists() and ("whole" not in table or _share(self._json(path), table["whole"], {}) == 1) for table, path in manifests)

    def _unused(self, source: dict[str, Any], today: str, due: str | None) -> str:
        """The folder the next run fills: today's, with the next letter after a finished one. One that is still being filled goes
        on if it is of today or of the run that is due: the pages in an older one are too old."""
        since, now = (int(day.replace("-", "")) for day in (min(today, due or today), today))
        unused = self.settings.runtime_root / source["folder"].replace("{date}", today)
        for (day, letter, *_), newest in self._named(source["folder"])[-1:]:
            if day >= since and not self._finished(newest, source):
                unused = newest
            elif day == now:
                unused = newest.with_name(newest.name.removesuffix(letter) + chr(ord(letter or "a") + 1))
        return self._shown(unused)

    def _path(self, folder: Path, name: str) -> Path:
        """A file of the source's folder, or one named from the top of the runtime folder."""
        return self.settings.runtime_root / name if name.startswith("data/") else folder / name

    def _shown(self, path: Path) -> str:
        return (Path("runtime") / path.relative_to(self.settings.runtime_root)).as_posix()

    def _inside(self, path: Path) -> bool:
        """Whether a path is in runtime/data, links followed. Nothing else is looked at, whatever the configuration says."""
        return path.resolve().is_relative_to((self.settings.runtime_root / "data").resolve())

    def _json(self, path: Path) -> Any:
        return self._read(path)[0]

    def _read(self, path: Path) -> tuple[Any, str | None]:
        """What a small JSON file holds and its SHA-256, read again after it changed; None where it cannot be read."""
        try:
            if not self._inside(path) or (now := path.stat()).st_size > LARGEST_JSON:
                return None, None
            version = (now.st_mtime_ns, now.st_size)
            if self._known.get(path, (None,))[0] != version:
                content = path.read_bytes()
                self._known[path] = (version, _closings(content.splitlines()) if path.suffix == ".jsonl" else _counted(json.loads(content)), hashlib.sha256(content).hexdigest())
            return self._known[path][1:]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None, None


def _counted(record: Any) -> Any:
    """A manifest without the number of rows that were known too early where that may be the 0 its writer put in for "nobody counted".
    Any other number was counted."""
    if isinstance(record, dict) and record.get("pit_violation_count") == 0 and not ((written := _moment(record.get("fetch_time"))) and datetime.fromisoformat(written) >= COUNTED_SINCE):
        return {**record, "pit_violation_count": None}
    return record


def _closings(lines: Iterable[bytes]) -> dict[str, Any]:
    """The comparisons of the closing snapshots, by day, counted and judged by their own rule: a day that failed stays failed,
    and a pass that is not full gives way to a later full one."""
    counted = {}
    for session, entry in standing([json.loads(line) for line in lines]).items():
        checks, not_full = judge(entry)
        # What the register of one exchange shows says nothing about the stocks of the other.
        halts = {at: judge({**entry, "register": {name: held for name, held in entry["register"].items() if name == at}})[0]["E4_halts"] for at in REGISTERS}
        counted[session.date().isoformat()] = {**entry, "checks": checks, "halts": halts, "not_full": not_full}
    return counted


def _step(value: Any, step: Any) -> Any:
    if isinstance(step, dict):  # the entry of a list that says this
        return next((row for row in value if isinstance(row, dict) and step.items() <= row.items()), None) if isinstance(value, list) else None
    if isinstance(value, dict):
        return value.get(step)
    return value[step] if isinstance(value, list) and isinstance(step, int) and step < len(value) else None


def _at(value: Any, place: Iterable[Any]) -> Any:
    for step in place:
        value = _step(value, step)
    return value


def _each(value: Any, place: Iterable[Any]) -> list[tuple[str, Any]]:
    """What stands at a place, with "*" for every name and a list for these: the names on the way and the value, None where there is none."""
    found: list[tuple[tuple[str, ...], Any]] = [((), value)]
    for step in place:
        if step == "*":
            found = [((*names, str(name)), inner) for names, here in found if isinstance(here, dict) for name, inner in here.items()]
        elif isinstance(step, list):
            found = [((*names, name), _step(here, name)) for names, here in found for name in step]
        else:  # beside the entries of a gate stands its verdict, which is no entry
            found = [(names, _step(here, step)) for names, here in found if here is None or isinstance(here, dict | list)]
    return [(" ".join(names), here) for names, here in found]


def _count(value: Any) -> int | None:
    return len(value) if isinstance(value, list) else value if type(value) is int else None


def _day(value: Any) -> str | None:
    return value[:10] if isinstance(value, str) and re.match(r"\d{4}-\d\d-\d\d", value) else None


def _word(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _moment(value: Any) -> str | None:
    """A time that says of which zone it is; any other could be hours away."""
    try:
        return value if isinstance(value, str) and datetime.fromisoformat(value).tzinfo else None
    except ValueError:
        return None


def _facts(manifest: Any, name: str) -> dict[str, Any]:
    """What a manifest says about the table of this name. They come from several programs: the first place that is filled counts."""
    hashes = _at(manifest, ["content_hashes"])
    places: dict[str, tuple[Callable[[Any], Any], list[list[Any]]]] = {
        "rows": (_count, [["row_count"], ["rows"], ["files", name, "rows"]]),
        "stocks": (_count, [["symbols"], ["symbols_with_data"], ["stocks"]]),  # an empty list: not a table of stocks
        "dateStart": (_day, [["extra", "first_row"], ["start_date"], ["date_range", 0], ["session"]]),
        "dateEnd": (_day, [["extra", "last_row"], ["end_date"], ["date_range", 1], ["session"]]),
        "builtAt": (_moment, [["fetch_time"], ["written_at"], ["generated"], ["generated_at"]]),
        "sha256": (_word, [["extra", "file_sha256"], *(["content_hashes", path] for path in hashes or () if Path(path).name == name),
                           ["files", name, "sha256"], ["files", name], ["sha256"], ["file_sha256_16"]]),
        "contentHash": (_word, [["content_hash"]]),
    }
    return {field: next((found for place in where if (found := read(_at(manifest, place))) is not None), None) for field, (read, where) in places.items()}


def _numbers(record: Any, place: Iterable[Any], check: dict[str, Any]) -> list[float] | None:
    """The numbers at a place, of a list its length. Without one of them there is none, but a check made part by part can lack a part."""
    values = [len(value) if isinstance(value, list) else value for _, value in _each(record, place) if value is not None or "by" not in check]
    return values if values and all(type(value) in (int, float) for value in values) else None


def _total(record: Any, places: list[list[Any]], check: dict[str, Any] | None = None) -> float | None:
    found = [_numbers(record, place, check or {}) for place in places]
    return None if None in found else sum(number for numbers in found for number in numbers)


def _share(record: Any, rule: dict[str, Any], check: dict[str, Any], rows: int | None = None) -> float | None:
    """What stands at the "values" of a rule, as a share of what stands at "of", which can be all rows of the table."""
    value = _total(record, rule["values"], check)
    whole = 1 if "of" not in rule else rows if rule["of"] == "table" else _total(record, rule["of"], check)
    return value / whole if value is not None and whole else None


def _state(value: Any, check: dict[str, Any]) -> str:
    if "passes" in check:  # a number, a list or a flag, and the one that is right
        return "unmeasured" if type(value) is not type(check["passes"]) else "passed" if value == check["passes"] else "failed"
    return _VERDICTS.get(str(value), "unmeasured") if isinstance(value, bool | str) else "unmeasured"


def _in_full(record: Any, needs: dict[str, Any]) -> set[str]:
    """The parts that were compared in full: something stands there that is not 0, as much as at "all", and no word of "without".
    That nothing differs says nothing where nothing was compared."""
    whole = dict(_each(record, needs["all"])) if "all" in needs else None
    return {name for name, value in _each(record, needs["at"])
            if value not in (None, 0) and (whole is None or value == whole[name]) and not (isinstance(value, list) and {*needs.get("without", ())} & {*value})}


def _apart(made: list[dict[str, str]]) -> list[dict[str, Any]]:
    """The years or days in which one of these checks failed, and those in which one could not be made in full, as unbroken runs."""
    every, found = sorted({name for parts in made for name in parts}), []
    for state in ("failed", "unmeasured"):
        names = {name for parts in made for name, its in parts.items() if its == state}
        runs = [list(run) for its, run in groupby(every, key=names.__contains__) if its]
        found.append({"state": state, "count": len(names), "of": len(every), "runs": [[run[0], run[-1]] for run in runs]})
    return [row for row in found if row["count"]]


def _parts(check: dict[str, Any], read: _Checked) -> dict[str, str]:
    """What a check found in every year, on every day or for every name of which its file has a result; without such parts it is one."""
    parts = {name: _state(value, check) for name, value in _each(read.held, check["at"])}
    if "rest" in check:  # the file lists the days it did not compare; where it does not, nobody knows of how many days this is
        rest = _at(read.held, check["rest"])
        parts = {**parts, **dict.fromkeys(rest, "unmeasured")} if isinstance(rest, list) else {}
    if "needs" in check:  # what was found wrong in a part of a day is wrong; what was found right there is not the whole day
        full = _in_full(read.held, check["needs"])
        parts = {name: "unmeasured" if state == "passed" and name not in full else state for name, state in parts.items()}
    return parts


def _check(check: dict[str, Any], read: _Checked, parts: dict[str, str], rows: int | None) -> dict[str, Any]:
    """What one check found. Made year by year, day by day or part by part ("by") it can pass in some and not in others; any
    other check passes as a whole or not at all. A comparison with another table reaches only the rows that both have ("compared")."""
    found = set(parts.values())
    only_limits = {"passed"} < found <= {"passed", *_ONLY_LIMITS.get(check.get("by"), ())}
    state = "limited" if only_limits else next((worst for worst in ("failed", "unmeasured") if worst in found), "passed" if found else "unmeasured")
    values = [_numbers(read.held, place, check) for place in check.get("values", [])]
    reached = _share(read.held, check["compared"], check, rows) if "compared" in check else 1
    in_part = reached is None or reached < 1
    take = {"min": min, "max": max}.get(check.get("take"), lambda numbers: numbers[0])
    return {
        "label": check["label"],
        "state": "limited" if state == "passed" and (in_part or not read.named) else state,
        "by": check.get("by"),
        "parts": len(parts),
        "apart": _apart([parts]) if "by" in check else [],
        "figure": check["figure"].format(*map(take, values), parts=len(parts)) if "figure" in check and None not in values and found - {"unmeasured"} else None,
        #: Not every row could be compared, or nobody knows of how many it was; and the share that was.
        "inPart": in_part,
        "reached": reached if in_part else None,
        "unnamed": not read.named,
        #: Why it was not made, where the list knows what is missing in a file that is there.
        "unmade": check.get("unmade") if state == "unmeasured" and read.held is not None else None,
        #: Why a failure limits the table without making it useless; None where it does, or goes further than that reason.
        "minor": _excuse(check, read.held) if state == "failed" else None,
    }


def _excuse(check: dict[str, Any], record: Any) -> str | None:
    if (minor := check.get("minor")) is None:
        return None
    value = _share(record, minor, check)
    return minor["why"] if value is not None and minor.get("least", value) <= value <= minor.get("most", value) else None


def _passed_elsewhere(check: dict[str, Any], parts: dict[str, str]) -> bool:
    """Whether a check that is made year by year or day by day passed in one of them."""
    return check["by"] is not None and "passed" in parts.values()


def _result(checks: list[dict[str, Any]], parts: list[dict[str, str]]) -> str:
    """One word for all checks of a source. A failure lets it pass for limited only if it is known to do little harm, or if the
    check passed on other days."""
    states = {check["state"] for check in checks}
    if any(check["state"] == "failed" and check["minor"] is None and not _passed_elsewhere(check, its) for check, its in zip(checks, parts)) or ("failed" in states and states <= {"failed", "unmeasured"}):
        return "failed"
    return "passed" if states == {"passed"} else "limited" if states & {"passed", "limited"} else "unmeasured"


def _lost(rule: str | None, days: set[str], sessions: list[str], today: str) -> list[str]:
    """The sessions since the first of these days that are missing among them and cannot be made up."""
    kept = KEPT_FROM[rule](sessions, today) if rule in KEPT_FROM else None
    return [day for day in sessions if min(days) < day < kept and day not in days] if days and kept else []
