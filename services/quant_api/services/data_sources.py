"""Where the research data come from, for which years, and what the checks of each table found.

configs/data_sources.json holds the words and says where to look. Every figure is read from the manifests and the check
files when the page asks: what cannot be read is null, a check whose place is not found is "unknown", and neither is ever
"passed". Only small JSON files below runtime/data are opened, never a table.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

from services.quant_api.adapters.utils import read_json
from services.quant_api.config import ApiSettings
from services.quant_api.services.governance import BLIND_START
from services.quant_api.services.jobs import shell_prefix

SOURCES = Path("configs/data_sources.json")
LARGEST_JSON = 4 << 20
#: What changes in the name of a folder: a day, with a letter from its second version on, and the number of a version.
_CHANGING = {r"\{date\}": r"(\d{4}-?\d\d-?\d\d)([a-z]?)", r"\{n\}": r"(\d+)"}
#: What the check files write for a result. Any other word is unknown.
_VERDICTS = {"True": "passed", "PASS": "passed", "COMPLETE": "passed", "False": "failed", "FAIL": "failed",
             "INCOMPLETE": "limited", "NOT_RUN": "unchecked", "NOT COMPARED": "unchecked"}


class DataSourcesService:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        #: What each file held when it was read, with the time and size it had then.
        self._known: dict[Path, tuple[tuple[int, int], Any]] = {}

    def view(self) -> dict[str, Any]:
        record = read_json(self.settings.project_root / SOURCES)
        if not isinstance(record, dict):
            return {"sources": None, "returnsUntil": None, "blindFrom": BLIND_START, "sourcePath": SOURCES.as_posix()}
        until = record["returns_until"]
        return {
            "sources": [self._source(source) for source in record["sources"]],
            #: The last day whose returns research may use, as the research panel itself records it.
            "returnsUntil": _day(_at(self._json(self.settings.runtime_root / until["file"]), until["at"])),
            "blindFrom": BLIND_START,
            "sourcePath": SOURCES.as_posix(),
        }

    def _source(self, source: dict[str, Any]) -> dict[str, Any]:
        folders = self._folders(source)
        read: Callable[[str], Any] = lambda name: self._json(self._path(folders[-1], name))
        verdicts = read(source["check_file"]) if "check_file" in source else None
        tables = [self._table(table, folders, verdicts) for table in source["tables"]]
        # A check file that names another version of a table says nothing about this one.
        other = any("checked" in table and (row["fingerprint"] is None or _at(verdicts, table["checked"]) != row["fingerprint"])
                    for table, row in zip(source["tables"], tables))
        checks = [_check(check, None if other and "file" not in check else read(check["file"]) if "file" in check else verdicts,
                         [folder.name for folder in folders if folder.is_dir()]) for check in source["checks"]]
        rows, stocks = [row["rows"] for row in tables if row["counted"]], [row["stocks"] for row in tables]
        days = [day for row in tables for day in (row["dateStart"], row["dateEnd"]) if day]
        prefix, today = shell_prefix(self.settings.project_root), datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        return {
            **{field: source.get(field) for field in ("id", "subject", "label", "row", "holds", "supplier", "terms", "limits", "renewal")},
            "usedBy": source["used_by"],
            "commands": [f"{prefix} {command.replace('{today}', today)}" for command in source.get("commands", [])],
            "tables": tables,
            "rows": None if None in rows else sum(rows),
            "stocks": max((count for count in stocks if count is not None), default=None),
            "dateStart": min(days, default=None),
            "dateEnd": max(days, default=None),
            "days": len(folders) if source.get("every_folder") else None,
            "result": "missing" if not all(row["found"] for row in tables) else _result(checks),
            "checks": checks,
            "otherVersion": other,
            #: Every file that a result was read from: a check may name another one than the check file of the source.
            "checksPaths": [self._shown(self._path(folders[-1], name)) for name in dict.fromkeys(check.get("file", source.get("check_file")) for check in source["checks"]) if name],
        }

    def _table(self, table: dict[str, Any], folders: list[Path], verdicts: Any) -> dict[str, Any]:
        """One table as its manifests describe it: the newest one, and the rows and the period of all where there is one a day."""
        path = self._path(folders[-1], table["table"])
        manifests = [self._path(folder, table["manifest"]) for folder in folders]
        facts = [_facts(self._json(manifest), path.name) for manifest in manifests]
        days = [name for name, _ in _each(verdicts, [*table["days"], "*"])] if "days" in table else [fact[end] for fact in facts for end in ("dateStart", "dateEnd") if fact[end]]
        rows = [fact["rows"] for fact in facts]
        return {
            **facts[-1],
            "label": table.get("label"),
            #: Not where all its rows stand in another table of the source too.
            "counted": not table.get("subset", False),
            "tablePath": self._shown(path),
            "manifestPath": self._shown(manifests[-1]),
            "found": self._inside(path) and path.exists(),
            "rows": None if None in rows else sum(rows),
            "dateStart": min(days, default=None),
            "dateEnd": max(days, default=None),
        }

    def _folders(self, source: dict[str, Any]) -> list[Path]:
        """The newest folder of the name a source gives, or every one of them, the oldest first."""
        found: list[tuple[tuple[Any, ...], Path]] = [((), self.settings.runtime_root)]
        for part in Path(source["folder"]).parts:
            if "{" not in part:
                found = [(age, folder / part) for age, folder in found]
                continue
            shape = re.escape(part)
            for mark, form in _CHANGING.items():
                shape = shape.replace(mark, form)
            found = [((*age, *(int(piece.replace("-", "")) if piece[:1].isdigit() else piece for piece in match.groups())), inner)
                     for age, folder in found if self._inside(folder) and folder.is_dir()
                     for inner in folder.iterdir() if (match := re.fullmatch(shape, inner.name))]
        folders = [folder for _, folder in sorted(found)]
        # The manifest is written last: a folder without one is still being filled.
        whole = [folder for folder in folders if all(self._path(folder, table["manifest"]).exists() for table in source["tables"])]
        folders = whole or folders[-1:] or [self.settings.runtime_root / source["folder"]]
        return folders if source.get("every_folder") else folders[-1:]

    def _path(self, folder: Path, name: str) -> Path:
        """A file of the source's folder, or one named from the top of the runtime folder."""
        return self.settings.runtime_root / name if name.startswith("data/") else folder / name

    def _shown(self, path: Path) -> str:
        return (Path("runtime") / path.relative_to(self.settings.runtime_root)).as_posix()

    def _inside(self, path: Path) -> bool:
        """Whether a path is in runtime/data, links followed. Nothing else is looked at, whatever the configuration says."""
        return path.resolve().is_relative_to((self.settings.runtime_root / "data").resolve())

    def _json(self, path: Path) -> Any:
        """What a small JSON file holds, parsed again after it changed; None where it cannot be read."""
        try:
            if not self._inside(path) or (now := path.stat()).st_size > LARGEST_JSON:
                return None
            version = (now.st_mtime_ns, now.st_size)
            if self._known.get(path, (None,))[0] != version:
                text = path.read_text(encoding="utf-8")
                # A ledger has one object a line: the newest line about a day counts.
                self._known[path] = (version, {row["session"]: row for row in map(json.loads, text.splitlines())} if path.suffix == ".jsonl" else json.loads(text))
            return self._known[path][1]
        except (OSError, ValueError, KeyError, TypeError):
            return None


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
    """What stands at a place, with "*" for every name: the names on the way and the value, None where there is none."""
    found: list[tuple[tuple[str, ...], Any]] = [((), value)]
    for step in place:
        if step == "*":
            found = [((*names, str(name)), inner) for names, here in found if isinstance(here, dict) for name, inner in here.items()]
        else:  # beside the entries of a gate stands its verdict, which is no entry
            found = [(names, _step(here, step)) for names, here in found if here is None or isinstance(here, dict | list)]
    return [(" ".join(names), here) for names, here in found]


def _count(value: Any) -> int | None:
    return len(value) if isinstance(value, list) else value if type(value) is int else None


def _day(value: Any) -> str | None:
    return value[:10] if isinstance(value, str) and re.match(r"\d{4}-\d\d-\d\d", value) else None


def _word(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _facts(manifest: Any, name: str) -> dict[str, Any]:
    """What a manifest says about the table of this name. They come from several programs: the first place that is filled counts."""
    hashes = _at(manifest, ["content_hashes"])
    places: dict[str, tuple[Callable[[Any], Any], list[list[Any]]]] = {
        "rows": (_count, [["row_count"], ["rows"], ["files", name, "rows"]]),
        "stocks": (_count, [["symbols"], ["symbols_with_data"], ["stocks"]]),  # an empty list: not a table of stocks
        "dateStart": (_day, [["extra", "first_row"], ["start_date"], ["date_range", 0], ["session"]]),
        "dateEnd": (_day, [["extra", "last_row"], ["end_date"], ["date_range", 1], ["session"]]),
        "builtAt": (_word, [["fetch_time"], ["written_at"], ["generated"], ["generated_at"]]),
        "fingerprint": (_word, [["extra", "file_sha256"], *(["content_hashes", path] for path in hashes or () if Path(path).name == name),
                                ["files", name, "sha256"], ["files", name], ["sha256"], ["file_sha256_16"], ["content_hash"]]),
    }
    return {field: next((found for place in where if (found := read(_at(manifest, place))) is not None), None) for field, (read, where) in places.items()}


def _state(value: Any, check: dict[str, Any]) -> str:
    if "passes" in check:  # a number or a flag, and the value that is right
        return "unknown" if type(value) is not type(check["passes"]) else "passed" if value == check["passes"] else "failed"
    return _VERDICTS.get(str(value), "unknown") if isinstance(value, bool | str) else "unknown"


def _together(states: Iterable[str]) -> str:
    """One word for several results. With something else beside what passed, it passed with limits."""
    found = set(states)
    if len(found) < 2:
        return next(iter(found), "unknown")
    return "limited" if found & {"passed", "limited"} else "failed" if "failed" in found else "unknown"


def _check(check: dict[str, Any], record: Any, folders: list[str]) -> dict[str, Any]:
    found = {name: _state(value, check) for name, value in _each(record, check["at"]) if value is not None or "where_given" not in check}
    if check.get("every_folder"):  # a day that nobody compared is not one that passed
        found = {folder: found.get(folder, "unchecked") for folder in folders}
    state = _together(found.values())
    return {
        "label": check["label"],
        "state": state,
        #: The years, days or names with another result than the rest.
        "except": [{"state": other, "of": sorted(name for name, its in found.items() if its == other)}
                   for other in ("failed", "limited", "unchecked", "unknown") if other in found.values()] if len(set(found.values())) > 1 else [],
        "figure": _figure(check, record),
        #: A failure that limits the table without making it useless.
        "minor": check.get("minor", False),
    }


def _figure(check: dict[str, Any], record: Any) -> str | None:
    values = [_fold([value for _, value in _each(record, place) if value is not None or "where_given" not in check], check.get("take")) for place in check.get("values", [])]
    return check["figure"].format(*values) if "figure" in check and None not in values else None


def _fold(values: list[Any], take: str | None) -> float | None:
    if take == "count":
        return sum(value is not None for value in values) or None
    numbers = [len(value) if isinstance(value, list) else value for value in values]
    if not numbers or not all(type(value) in (int, float) for value in numbers):
        return None
    return {"min": min, "max": max}[take](numbers) if take else numbers[0]


def _result(checks: list[dict[str, Any]]) -> str:
    states = ["limited" if check["minor"] and check["state"] == "failed" else check["state"] for check in checks]
    return "failed" if "failed" in states else _together(states) if states else "unchecked"
