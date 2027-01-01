"""What goes into the hybrid model ALPHA_C37, item by item, and how far the data tables are.

The items and their verdicts are read from the two tables of configs/, the state of a data table from the files
beside it: nothing here is typed in but the plain sentences of model_input_notes.json, which carry both languages.
No result of any study is read.
"""
from __future__ import annotations

import ast
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
import threading
from typing import Any

from services.quant_api.adapters.utils import read_json
from services.quant_api.config import ApiSettings, project_relative

NOTES = Path(__file__).resolve().parents[1] / "model_input_notes.json"
CATALOGUE = Path("configs/alpha_c37_catalogue.csv")
OWN_COLUMNS = Path("configs/alpha_c37_own_columns.csv")
#: The library of the first round is the feature list of E1, pinned by its hash in that registration.
LIBRARY = Path("scripts/e1_econ_test.py")
_LIBRARY_LISTS = ("BASE_FEATURES", "ALPHA_FEATURES", "GTJA_FEATURES")
#: The six groups as the tables name them, and as an answer names them: the same letters in both languages.
_LETTERS = {"甲": "A", "乙": "B", "丙": "C", "丁": "D", "戊": "E", "己": "F"}
#: The groups that configs/alpha_c37_own_columns.csv lists; its other rows describe two of the learners.
_OWN_GROUPS = ("C", "D", "F")
_PANEL = "data/gold/full_universe_r33"
#: The one check that names the three factor files of the library by their sha256: rebuilt values of a few days, compared.
_LIBRARY_PROOF = "data/u0/library_cut_days_v1/proof.json"
_LIBRARY_FILES = ("scoring_panel.parquet", "factors_alpha101.parquet", "factors_gtja191.parquet")
#: Which table a group's columns are read from. The items of group D that have checks of their own are named further below.
_TABLE_OF = {"A": "company", "B": "published", "C": "intraday", "D": "flows", "E": "library", "F": "panel"}
#: The states of a table whose checks have passed on the very files that are there.
_PASSED = ("checked", "noticesPass", "cutChecked")
#: What the two tables of configs/ must hold to be read at all. A file cut short or edited by hand gives no number.
_CATALOGUE_HEADER = ("list", "no", "name", "name_zh", "verdict", "columns", "group", "formula", "changed", "reason")
_OWN_HEADER = ("group", "column", "name_zh", "formula", "missing_when", "compared_with")
_LISTS = {"HQZ", "LWZ", "GHZ"}
#: Rows of the second table that describe what two of the learners read, not columns of the groups.
_LEARNER_ROWS = {"前馈网络", "GRU"}
#: Daily statistics of the minute bars and what each is, in the words of the code that computes them.
MINUTE_BARS = Path("src/quantagent/data/ashare/minute_bars.py")
#: The model's program and its registered settings: whether they are in this checkout.
PROGRAM, SETTINGS = Path("scripts/alpha_c37.py"), Path("configs/alpha_c37_calibration.json")
BLIND = Path("configs/quarantined_windows.json")
#: The fifteen plain measures as scripts/build_u0_full_universe_gold.py::build_features computes them;
#: tests/quant_ui/test_model_inputs.py runs that function and holds every line against it.
BASE_FORMULAS = {
    "ret_1d": "close(t) / close(t-1) - 1", "ret_5d": "close(t) / close(t-5) - 1",
    "ret_20d": "close(t) / close(t-20) - 1", "ret_60d": "close(t) / close(t-60) - 1",
    "px_to_ma_5": "close / mean(close, 5) - 1", "px_to_ma_20": "close / mean(close, 20) - 1", "px_to_ma_60": "close / mean(close, 60) - 1",
    "vol_20d": "std(close(t) / close(t-1) - 1, 20)", "vol_60d": "std(close(t) / close(t-1) - 1, 60)",
    "turnover_20d": "mean(amount, 20)",
    "volume_ratio_5_20": "mean(volume / adjust_factor, 5) / mean(volume / adjust_factor, 20)",
    "amihud_20d": "mean(abs(close(t) / close(t-1) - 1) / amount, 20)",
    "high_low_range_20d": "max(high, 20) / min(low, 20) - 1",
    "gap_open": "open(t) / close(t-1) - 1",
    "intraday_range": "(high - low) / close",
}
#: The column for the age of the newest report: a measure of the company table that is no item of the lists.
_AGE = "days_since_report"
#: The registration of the model says until when the items of the notices are waited for.
DESIGN = Path("docs/research/preregistrations/ALPHA_C37_preregistration.md")
_FLOWS = ("margin", "block_trades", "unusual", "institutions", "holders")
#: Which items of the third list take part and why, as the builders of the model's program record it.
TAKES_PART = Path("configs/alpha_c37_takes_part.json")
#: The items that only take part once their own checks have passed, by what they are read from.
_HOLDER_ITEMS = ("holders_number_change", "value_per_holder", "report_earlier")
_NOTICE_ITEMS = ("reduction_running", "company_buying", "inquiry", "investigation")
_NEWS_ITEMS = ("industry_attention",)


class ModelInputsAdapter:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings

    def view(self) -> tuple[dict[str, Any], list[dict[str, str]]]:
        """The items, the number of columns of every group (None where its file is missing) and the data tables."""
        issues: list[dict[str, str]] = []
        notes = read_json(NOTES, None)
        if not isinstance(notes, dict):
            notes = {}
            issues.append({"code": "input_table_unreadable", "path": NOTES.name, "message": "读不到这个文件"})
        catalogue = self._table(CATALOGUE, _CATALOGUE_HEADER, _catalogue_holds, issues)
        own = self._table(OWN_COLUMNS, _OWN_HEADER, _own_holds, issues)
        library = self._library()
        if library is None:
            issues.append(_issue("input_table_unreadable", LIBRARY, "读不到这个文件"))
        items = [_listed(row, notes) for row in catalogue or []]
        items += _own(own or [], notes)
        items += _library_items(library or {}, notes)
        _describe(items, notes, self._daily())
        # A group is counted only when every file that names columns of it was read.
        needs = {"A": [catalogue], "B": [catalogue], "C": [own], "D": [catalogue, own], "E": [library], "F": [own]}
        tables = {group: self._tables(group) for group in needs}
        state = self._now(items, tables)
        groups = {}
        for group, files in needs.items():
            unread = any(found is None for found in files)
            mine = [now for (of, _), now in state.items() if of == group]
            groups[group] = {"columns": None if unread else len(mine), "taking": None if unread else mine.count("in"), "tables": tables[group]}
        count = None
        if all(found is not None for files in needs.values() for found in files):
            every = list(state.values())
            count = {"designed": len(every), **{name: every.count(name) for name in ("in", "coverage", "waiting", "verifying", "out", "unknown")}}
        states = [table["state"] for group in groups.values() for table in group["tables"]]
        sampled = states.count("cutChecked")
        ready = sum(state in _PASSED for state in states) - sampled
        notices = next((table for table in (groups.get("D") or {}).get("tables", []) if table["id"] == "notices"), {})
        switches = [self._switches().get(name, (None, "", "")) for name in _NOTICE_ITEMS]
        out = sum(on is False and bool(evidence) for on, evidence, _ in switches)
        waiting = sum(on is not True for on, _, _ in switches) - out
        # A table that has not passed and that no item is still waiting for is not open any more.
        unused = int(out == len(_NOTICE_ITEMS) and bool(notices) and notices["state"] != "noticesPass")
        progress = {"noticeTable": notices.get("state") == "noticesPass", "noticeItems": waiting, "noticeOut": out, "unused": unused, "ready": ready, "sampled": sampled, "open": len(states) - ready - sampled - unused,
                    "program": (self.settings.project_root / PROGRAM).is_file(), "settings": (self.settings.project_root / SETTINGS).is_file()}
        return {"items": items, "groups": groups, "count": count, "progress": progress, "absent": notes.get("absent", []), "blindFrom": self._blind_from(),
                "sources": {"catalogue": CATALOGUE.as_posix(), "own": OWN_COLUMNS.as_posix(), "library": LIBRARY.as_posix()}}, issues

    # --------------------------------------------------------------- files

    def _table(self, path: Path, header: tuple[str, ...], holds, issues: list[dict[str, str]]) -> list[dict[str, str]] | None:
        """The rows, or None with the reason in ``issues``."""
        try:
            text = (self.settings.project_root / path).read_text(encoding="utf-8-sig")
            reader = csv.DictReader(io.StringIO(text), strict=True)
            rows = list(reader)
        except OSError:
            issues.append(_issue("input_table_unreadable", path, "读不到这个文件"))
            return None
        except (ValueError, csv.Error):
            rows, text, reader = [], "", None
        whole = (bool(rows) and text.endswith("\n") and tuple(reader.fieldnames or ()) == header
                 and all(None not in row and None not in row.values() for row in rows) and holds(rows))
        if not whole:
            issues.append(_issue("input_table_invalid", path, "这个文件的内容不合格式，整张不用"))
            return None
        return rows

    def _daily(self) -> dict[str, str]:
        """What each statistic of the minute bars is, from the source; empty when it cannot be read."""
        try:
            tree = ast.parse((self.settings.project_root / MINUTE_BARS).read_text(encoding="utf-8"))
            return next((ast.literal_eval(node.value) for node in tree.body
                         if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "STATISTICS"), {})
        except (OSError, ValueError, SyntaxError):
            return {}

    def _blind_from(self) -> str | None:
        """The first day that is kept back for the blinded test."""
        windows = _json(self.settings.project_root / BLIND).get("windows")
        starts = [window["start"] for window in windows if isinstance(window, dict) and isinstance(window.get("start"), str) and window["start"]] if isinstance(windows, list) else []
        return min(starts, default=None)

    def _deadline(self) -> str | None:
        """The day the registration waits until; the words that stand before it are kept with the other words."""
        pattern = _json(NOTES).get("deadline")
        try:
            found = re.search(str(pattern), (self.settings.project_root / DESIGN).read_text(encoding="utf-8")) if pattern else None
        except (OSError, ValueError, re.error):
            return None
        return found[1] if found else None

    def _library(self) -> dict[str, list[str]] | None:
        """The three lists of names, taken from the source without running the script."""
        try:
            tree = ast.parse((self.settings.project_root / LIBRARY).read_text(encoding="utf-8"))
            found: dict[str, list[str]] = {}
            for node in tree.body:
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in _LIBRARY_LISTS:
                    code = compile(ast.Expression(node.value), str(LIBRARY), "eval")
                    found[node.targets[0].id] = eval(code, {"__builtins__": {"range": range}})  # noqa: S307 - literals of our own source
        except Exception:  # noqa: BLE001 - whatever another form of the script raises, the library is not read
            return None
        named = all(isinstance(names, list) and all(isinstance(name, str) for name in names) for names in found.values())
        return found if named and len(found) == len(_LIBRARY_LISTS) else None

    # ------------------------------------------------------- what takes part

    def _switches(self) -> dict[str, tuple[bool | None, str, str]]:
        """What the study's list says of each gated item of our own: its switch, the file it rests on, and why it is off."""
        recorded = _json(self.settings.project_root / TAKES_PART).get("items")
        return {name: (one["on"] if isinstance(one.get("on"), bool) else None, *(one[key] if isinstance(one.get(key), str) else "" for key in ("evidence", "why")))
                for name, one in (recorded.items() if isinstance(recorded, dict) else []) if isinstance(one, dict)}

    def _now(self, items: list[dict[str, Any]], tables: dict[str, list[dict[str, Any]]]) -> dict[tuple[str, str], str]:
        """Marks every item of the design with where it stands today; the same per column, as (group, column)."""
        u0 = self.settings.runtime_root / "data/u0"
        switches = self._switches()
        holders = _holder_items(u0 / "alpha_c37/holder_items_gates.json", u0 / "fundamentals/holders_v5/holders.parquet")
        notices = next((table for table in tables["D"] if table["id"] == "notices"), {})
        by_id = {table["id"]: table for found in tables.values() for table in found}
        columns: dict[tuple[str, str], str] = {}
        for item in items:
            if item["verdict"] != "in":
                continue
            name = item["id"].removeprefix("own:")
            if name in (*_HOLDER_ITEMS, *_NOTICE_ITEMS, *_NEWS_ITEMS):
                on, evidence, why = switches.get(name, (None, "", ""))
                if on is False and evidence:  # out for this round, whatever the tables say
                    now = "out"
                    plain = _json(NOTES).get("why", {}).get(why, [why, ""])
                    item["whyZh"], item["whyEn"] = plain
                elif name in _HOLDER_ITEMS:
                    now = {True: "in" if on is True else "waiting", False: "out", None: "waiting"}[holders.get(name)]
                elif name in _NOTICE_ITEMS:
                    proven = bool(evidence) and (self.settings.runtime_root / "data" / evidence).is_file()
                    now = "in" if on is True and proven and notices.get("state") == "noticesPass" else "waiting"
                else:
                    now = {True: "in", False: "waiting"}.get(on, "unknown")
            else:
                table = by_id.get(_TABLE_OF.get(item["group"], ""), {})
                # A table without a check of its own says nothing either way; any other that has not passed is waited for.
                # The daily panel has nothing to wait for: it stands on its three conditions, or nothing can be said of it.
                other = "unknown" if table.get("id") == "panel" else "waiting"
                now = {"built": "unknown", "verifying": "verifying"}.get(table.get("state"), "in" if table.get("state") in _PASSED else other)
            dropped = by_id.get(_TABLE_OF.get(item["group"], ""), {}).get("dropped", []) if now == "in" else []
            item["gone"] = [column for column in item["columns"] if column in dropped]
            item["now"] = "coverage" if item["columns"] and len(item["gone"]) == len(item["columns"]) else now
            for column in item["columns"]:
                columns[item["group"], column] = "coverage" if column in item["gone"] else now
        for table in tables["D"]:
            if table["id"] == "holders":
                table["passedItems"] = sum(holders.get(name) is True for name in _HOLDER_ITEMS)
        return columns

    # --------------------------------------------------------- data tables

    def _tables(self, group: str) -> list[dict[str, Any]]:
        root = self.settings.runtime_root
        u0 = root / "data/u0"

        def table(name: str, folder: Path, state: str, manifests: tuple[str, ...] = (), **more: Any) -> dict[str, Any]:
            ends = [_end(folder / manifest) for manifest in manifests]
            through = min(ends) if ends and all(ends) and state != "absent" else None
            return {"id": name, "path": project_relative(self.settings, folder), "state": state, "through": through, "dropped": [], "leftOutYears": [],
                    "columns": None, "least": None, "failedChecks": [], "newer": "", "proofDays": None, "proofFactors": None, "passedItems": None, "sameBuild": False, "unmet": "", "aside": 0, "notice": None, **more}

        if group == "A":
            # Every build has its own folder r<N>; what lies beside them is superseded.
            chosen = _chosen(_numbered(u0 / "fundamentals/company_items_v1", "r"), _company)
            if chosen is None:
                return [table("company", u0 / "fundamentals/company_items_v1", "absent")]
            folder, state, more = chosen
            return [table("company", folder, state, ("company_events.manifest.json",), **more)]
        if group == "B":
            chosen = _chosen(_numbered(u0, "published_items_v"), _published)
            if chosen is None:
                begun = any(u0.glob(".published_items_v*.unfinished"))
                return [table("published", u0 / "published_items_v1", "building" if begun else "absent")]
            folder, state, more = chosen
            return [table("published", folder, state, (_published_manifest(folder),), **more)]
        if group == "C":
            folder = u0 / "minute_1m/v1"
            return [table("intraday", folder, _checked(folder, "intraday.parquet", "intraday_manifest.json", _passed_for("minute bars")), ("intraday_manifest.json",))]
        if group == "D":
            flows, holders, notices = u0 / "flows/v1", u0 / "fundamentals/holders_v5", u0 / "notice_index"
            states = [_checked(flows, f"{name}.parquet", f"{name}_manifest.json", _passed_for(name)) for name in _FLOWS]
            return [table("flows", flows, min(states, key=_WORST_FIRST.index), tuple(f"{name}_manifest.json" for name in _FLOWS)),
                    table("holders", holders, _checked(holders, "holders.parquet", "holders.manifest.json", _holder_checks), ("holders.manifest.json",)),
                    _notice_table(table, notices, self._deadline())]
        folder = root / _PANEL
        if group == "E":
            state, more = _library_state(folder, root / _LIBRARY_PROOF)
            return [table("library", folder, state, ("manifest.json",), **more)]
        state, unmet = _panel_state(folder)
        return [table("panel", folder, state, ("execution_panel_manifest.json",), sameBuild=state == "checked", unmet=unmet)]


# A group with several parts is as far as its least finished one.
_WORST_FIRST = ["absent", "noticesFail", "failed", "unreadable", "cannotRead", "otherVersion", "building", "blocked", "awaitingGates", "verifying", "unchecked", "built", "checked"]


def _json(path: Path) -> dict:
    """The object a file holds; an empty one where there is no file or it holds something else."""
    said = read_json(path, None)
    return said if isinstance(said, dict) else {}


def _numbered(folder: Path, prefix: str) -> list[Path]:
    """The folders ``<prefix><N>``, the largest N first. Trials and other names do not count."""
    found = [(int(path.name[len(prefix):]), path) for path in folder.glob(f"{prefix}*") if path.is_dir() and re.fullmatch("[0-9]+", path.name[len(prefix):])]
    return [path for _, path in sorted(found, reverse=True)]


def _chosen(folders: list[Path], judge) -> tuple[Path, str, dict[str, Any]] | None:
    """The newest build whose own checks passed, saying what became of a newer one that is not shown; while there is none,
    the newest build and how far it is."""
    first, skipped = None, []
    for folder in folders:
        state, more = judge(folder)
        if state in ("checked", "verifying", "cannotRead"):
            newer = "failed" if {"failed", "otherVersion", "unreadable"} & set(skipped) else "building" if skipped else ""
            return folder, state, {**more, "newer": newer}
        first = first or (folder, state, more)
        skipped.append(state)
    return first


#: Files above this size together are read by one worker in the background; until then their table is "verifying".
_AT_ONCE = 256 * 1024 * 1024
_HASHES: dict[tuple[Path, int, int, int], str] = {}
_LOCK = threading.Lock()
_SYNC = threading.Lock()
_QUEUE: list[tuple[Path, int, int, int]] = []
_READING: set[tuple[Path, int, int, int]] = set()
#: What the worker could not read: not tried again before the file changes (its content, or who may read it).
_FAILED: set[tuple[Path, int, int, int]] = set()
_WORKER: threading.Thread | None = None


def _digests(paths: list[Path]) -> list[str | None] | None:
    """sha256 of every file, None for one that cannot be read; None for the whole while large files are still being read.
    A large file that the worker could not read stays None until it changes; a small one is tried at every request."""
    global _WORKER
    keys: list[tuple[Path, int, int, int] | None] = []
    for path in paths:
        try:
            stat = path.stat()
            keys.append((path, stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns))
        except OSError:
            keys.append(None)
    missing = [key for key in keys if key is not None and key not in _HASHES and key not in _FAILED]
    if sum(key[2] for key in missing) <= _AT_ONCE:
        with _SYNC:  # one reader at a time: a request that waited finds the file read
            for key in missing:
                if key not in _HASHES:
                    _hash_one(key)
        return [_HASHES.get(key) if key else None for key in keys]
    with _LOCK:
        busy = {key[0] for key in _READING}
        new = [key for key in missing if key[0] not in busy]
        _READING.update(new)
        _QUEUE.extend(new)
        if _QUEUE and (_WORKER is None or not _WORKER.is_alive()):
            _WORKER = threading.Thread(target=_work, daemon=True)
            _WORKER.start()
    return None


def _work() -> None:
    global _WORKER
    while True:
        with _LOCK:
            if not _QUEUE:
                _WORKER = None
                return
            key = _QUEUE.pop(0)
        try:
            _hash_one(key)
        finally:
            if key not in _HASHES:
                _FAILED.add(key)
            with _LOCK:
                _READING.discard(key)


def _hash_one(key: tuple[Path, int, int, int]) -> None:
    try:
        with key[0].open("rb") as handle:
            _HASHES[key] = hashlib.file_digest(handle, "sha256").hexdigest()
    except Exception:  # noqa: BLE001 - nothing is kept, and the worker goes on
        pass


def _panel_state(folder: Path) -> tuple[str, str]:
    """The certificate of the panel names no file. It counts for the daily panel only when it is granted, of the same build
    as the panel's manifest (one source_commit), and that manifest names the very file that is there. With the state comes
    the condition that does not hold: certificate, manifest, build, hash or file."""
    state = _certified(folder, ("execution_panel.parquet",))
    if state != "checked":
        return state, "file" if state == "absent" else "certificate"
    certificate, manifest = _json(folder / "quality_certificate.json"), _json(folder / "execution_panel_manifest.json")
    commit, named = certificate.get("source_commit"), manifest.get("file_sha256_16")
    if not (isinstance(manifest.get("source_commit"), str) and isinstance(named, str)):
        return "built", "manifest"
    if not (isinstance(commit, str) and commit and commit == manifest.get("source_commit")):
        return "built", "build"
    found = _digests([folder / "execution_panel.parquet"])
    if found is None:
        return "verifying", ""
    if found[0] is None:
        return "cannotRead", "hash"
    return ("checked", "") if found[0][:16] == named else ("otherVersion", "hash")


def _library_state(folder: Path, proof: Path) -> tuple[str, dict[str, Any]]:
    """The certificate of the panel never names the factor files. Only the comparison of rebuilt days names them by their
    sha256, and it shows one thing: that the factors of those days do not look ahead."""
    state = _certified(folder, _LIBRARY_FILES)
    if state in ("absent", "failed"):
        return state, {}
    said = _json(proof)
    outputs, days, factors = said.get("outputs"), said.get("days"), said.get("columns")
    if not (isinstance(outputs, dict) and isinstance(days, list) and days and isinstance(factors, dict) and factors):
        return "built", {}
    if said.get("passed") is not True:
        return "failed", {}
    named = {Path(name).name: digest for name, digest in outputs.items()}
    found = _digests([folder / name for name in _LIBRARY_FILES])
    if found is None:
        return "verifying", {}
    if None in found:
        return "cannotRead", {}
    if found != [named.get(name) for name in _LIBRARY_FILES]:
        return "otherVersion", {}
    return "cutChecked", {"proofDays": len(days), "proofFactors": len(factors)}


def _holder_items(evidence: Path, table: Path) -> dict[str, bool]:
    """Which measures of the shareholder numbers passed their checks on the very table that is there."""
    said = _json(evidence)
    about, items = said.get("table"), said.get("items")
    if not isinstance(about, dict) or not isinstance(items, dict) or about.get("sha256") != _digest(table):
        return {}
    return {name: one["passed"] for name, one in items.items() if isinstance(one, dict) and isinstance(one.get("passed"), bool)}


def _hash(manifest: Any) -> str | None:
    hashes = manifest.get("content_hashes") if isinstance(manifest, dict) else None
    return next(iter(hashes.values()), None) if isinstance(hashes, dict) else None


def _is_the_file_of(table: Path, manifest: Path) -> bool:
    """Whether the table is, byte for byte, the one its manifest speaks of."""
    recorded = _hash(_json(manifest))
    return recorded is not None and recorded == _digest(table)


def _checked(folder: Path, table: str, manifest: str, judge) -> str:
    """absent, built (no checks file), otherVersion (table, manifest and checks do not belong together), or what ``judge`` reads in the checks."""
    if not (folder / table).is_file() or not (folder / manifest).is_file():
        return "absent"
    if not _is_the_file_of(folder / table, folder / manifest):
        return "otherVersion"
    if not (folder / "checks.json").is_file():
        return "built"
    checks = read_json(folder / "checks.json", None)
    if not isinstance(checks, dict):
        return "unreadable"
    try:
        return judge(checks, _json(folder / manifest))
    except (AttributeError, TypeError, KeyError):
        return "unreadable"


def _end(manifest: Path) -> str | None:
    """The last day a table holds, as its manifest says."""
    said = _json(manifest)
    days = said.get("date_range")
    day = said.get("end_date") or (days[-1] if isinstance(days, list) and days else None)
    return str(day)[:10] if day else None


def _digest(path: Path) -> str | None:
    """sha256 of a file, read in pieces and kept in memory until its size or time of change differs."""
    try:
        stat = path.stat()
        return _sha256(path, stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns)
    except OSError:
        return None


@lru_cache(maxsize=64)
def _sha256(path: Path, _changed: int, _size: int, _ctime: int) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _verdict(folder: Path, table: str) -> tuple[str, dict[str, Any]] | None:
    """What gates.json says about the very file ``table`` of ``folder``; None while it says nothing about it."""
    said = _json(folder / "gates.json")
    about = said.get("table")
    if not isinstance(about, dict) or Path(str(about.get("file") or "")).name != table or about.get("sha256") != _digest(folder / table):
        return None
    named = said.get("gates")
    gates = [gate for gate in (named.values() if isinstance(named, dict) else []) if isinstance(gate, dict)]
    lists = {key: sorted({str(one) for gate in gates if isinstance(gate.get(source), (list, dict)) for one in gate[source]})
             for key, source in (("dropped", "drop_out"), ("leftOutYears", "left_out"))}
    for gate in gates:
        if isinstance(gate.get("by_year"), dict) and isinstance(gate.get("drop_out"), (list, dict)):
            least = gate.get("least", gate.get("least_coverage_of_each_year"))
            lists["aside"] = int(_AGE in gate["by_year"] and _AGE not in gate["drop_out"])
            lists["columns"], lists["least"] = len(gate["by_year"]), least if isinstance(least, float) else None
    passed = said.get("passed") is True and bool(gates) and all(gate.get("passed") is True for gate in gates)
    return "checked" if passed else "failed", lists


def _a_check_failed(checks: dict) -> bool:
    return any(isinstance(check, dict) and check.get("passed") is False for check in checks.values())


def _company(folder: Path) -> tuple[str, dict[str, Any]]:
    """Done only when the builder's gates.json passed for the very table that is there; a failed check says so before that."""
    table = folder / "company_events.parquet"
    if not table.is_file() or not (folder / "company_events.manifest.json").is_file():
        return "absent", {}
    if not _is_the_file_of(table, folder / "company_events.manifest.json"):
        return "otherVersion", {}
    checks = _json(folder / "checks.json")
    of_this_file = checks.get("table_sha256") == _digest(table)
    if said := _verdict(folder, table.name):
        # Checks of another version beside passed gates: the files do not belong together.
        return ("otherVersion", {}) if said[0] == "checked" and checks and not of_this_file else said
    return ("failed" if of_this_file and _a_check_failed(checks) else "awaitingGates"), {}


def _published_manifest(folder: Path) -> str:
    """The checks write manifest.json once they have passed; before that the table has manifest.unchecked.json."""
    return "manifest.json" if (folder / "manifest.json").is_file() else "manifest.unchecked.json"


def _published(folder: Path) -> tuple[str, dict[str, Any]]:
    name = _published_manifest(folder)
    if not (folder / name).is_file():
        return ("building" if folder.exists() or folder.with_name(f".{folder.name}.unfinished").exists() else "absent"), {}
    manifest = _json(folder / name)
    extra = manifest.get("extra")
    files = extra.get("file_sha256") if isinstance(extra, dict) else None
    if not isinstance(files, dict) or not files:
        return "unreadable", {}
    # The arrays are some gigabytes: each must be there, and those of one shape have one size.
    sizes = {file: (folder / file).stat().st_size if (folder / file).is_file() else 0 for file in files}
    if not all(sizes.values()) or len({size for file, size in sizes.items() if file.endswith(".npy")}) > 1:
        return "otherVersion", {}
    checks = _json(folder / "checks.json")
    of_this_table = "table_sha256" not in checks or checks["table_sha256"] == extra["file_sha256"]
    said = _verdict(folder, name)
    if said:
        if said[0] != "checked":
            return said
        if name != "manifest.json" or manifest.get("quality_status") != "passed" or not of_this_table:
            return "otherVersion", {}
        found = _digests([folder / file for file in files])
        if found is None:
            return "verifying", said[1]
        if None in found:
            return "cannotRead", {}
        return said if found == list(files.values()) else ("otherVersion", {})
    return ("failed" if of_this_table and _a_check_failed(checks) else "awaitingGates"), {}


def _newest_gates(build: Path) -> Path | None:
    """The builder leaves gates.json as it was and writes gates_<commit>.json for every later run of the checks: the one
    with the latest ``gated_at`` counts, and gates.json while there is none. None while one of them cannot be read: it
    may be the newest."""
    found = [(_json(path).get("gated_at"), path.name, path) for path in build.glob("gates_*.json")]
    if not all(isinstance(at, str) for at, _, _ in found):
        return None
    later = found
    return max(later)[2] if later else build / "gates.json"


def _notice_said(build: Path) -> tuple[str, list[str], Path, dict[str, Any]] | None:
    """The verdict on one build, the checks that did not pass, and the one file of gates all figures are read from; None
    while nothing has been said about it. verdict.json is the builder's last word, on the run of gates that it names: one
    about an earlier run says nothing any more. Gates alone can refuse a table and never pass it."""
    gates = _newest_gates(build)
    if gates is None:
        return "unreadable", [], build / "gates.json", {}
    final = _json(build / "verdict.json")
    if final.get("gates_file", "gates.json") != gates.name:
        final = {}
    said = final or _json(gates)
    verdict = said.get("verdict")
    state = {"PASS": "noticesPass" if final else "awaitingGates", "BLOCKED": "blocked", "FAIL": "noticesFail"}.get(verdict if isinstance(verdict, str) else "")
    if state is None:
        return ("awaitingGates", [], gates, final) if final else None
    status = said.get("status")
    return state, sorted(name for name, one in (status.items() if isinstance(status, dict) else []) if one != "PASS"), gates, final


def _notice_figures(source: Path, sampled: bool, deadline: str | None) -> dict[str, Any]:
    """What the open checks are about, in figures: what the site stated and did not deliver, and whether the builder has
    said its last word (before it, the sample checks have not been made)."""
    gates = _json(source).get("gates")
    gates = gates if isinstance(gates, dict) else {}
    windows, months = (gates.get(name) if isinstance(gates.get(name), dict) else {} for name in ("1_windows", "2b_company_months"))
    short = windows.get("short_windows")
    short = {name: one["short_by"] for name, one in short.items() if isinstance(one, dict) and isinstance(one.get("short_by"), int)} if isinstance(short, dict) else {}
    stated, below = windows.get("stated"), months.get("below_documents_held")
    return {"stated": stated if isinstance(stated, int) else None, "notDelivered": sum(short.values()) if short else None, "shortWindows": len(short),
            "allApril": bool(short) and all(name.endswith("04") for name in short), "belowHeld": isinstance(below, int) and below > 0,
            "samplesPending": not sampled, "deadline": deadline}


def _notice_table(table, folder: Path, deadline: str | None) -> dict[str, Any]:
    """The builder writes notice_index/<tag>/. Folders trial_* are trials; the real ones are v<N>."""
    builds = _numbered(folder, "v")
    if not builds:
        return table("notices", folder, "building" if folder.is_dir() else "absent")
    build, said = next(((build, said) for build in builds if (said := _notice_said(build))),
                       (builds[0], ("awaitingGates", [], builds[0] / "gates.json", {})))
    state, failed, gates, final = said
    if state == "noticesPass":
        recorded = _json(build / "notices.manifest.json").get("content_sha256")
        whole = (build / "notices.parquet").is_file() and recorded == _digest(build / "notices.parquet")
        named = final.get("gates_sha256")
        state = state if whole and (named is None or named == _digest(gates)) else "otherVersion"
    return table("notices", build, state, failedChecks=failed, newer="" if build == builds[0] else "building",
                 notice=None if state in ("noticesPass", "unreadable") else _notice_figures(gates, bool(final), deadline))


def _certified(folder: Path, files: tuple[str, ...]) -> str:
    """The research panel has a certificate of its own; files that exist are not a certificate."""
    if not all((folder / name).is_file() for name in files):
        return "absent"
    certificate = _json(folder / "quality_certificate.json")
    if "granted" not in certificate:
        return "built"
    return "checked" if certificate["granted"] is True else "failed"


def _passed_for(table: str):
    def judge(checks: dict, manifest: Any) -> str:
        if not _same((checks.get("tables") or {}).get(table), manifest):
            return "otherVersion"
        return "checked" if checks.get("passed") is True else "failed"
    return judge


def _same(recorded: Any, manifest: Any) -> bool:
    return recorded is not None and recorded == _hash(manifest)


def _holder_checks(checks: dict, manifest: Any) -> str:
    if not _same(checks.get("table_sha256"), manifest):
        return "otherVersion"
    states = [gate.get("status") for gate in (checks.get("gates") or {}).values()]
    if "FAIL" in states:
        return "failed"
    return "checked" if states and all(state == "PASS" for state in states) else "unchecked"


# ------------------------------------------------------------------- items


def _issue(code: str, path: Path, message: str) -> dict[str, str]:
    return {"code": code, "path": path.as_posix(), "message": message}


def _catalogue_holds(rows: list[dict[str, str]]) -> bool:
    """Every list is there, every line has one of the three verdicts, a line that goes in names its group and columns, no line stands twice."""
    named = [(row["list"], row["no"]) for row in rows]
    return (len(set(named)) == len(named) and {origin for origin, _ in named} == _LISTS
            and all(row["verdict"] in ("in", "same", "out") and row["group"] in ("", *_LETTERS) for row in rows)
            and all(row["group"] in ("甲", "乙", "丁") and row["columns"].split() for row in rows if row["verdict"] == "in")
            and all(row["columns"].split() for row in rows if row["verdict"] == "same"))


def _own_holds(rows: list[dict[str, str]]) -> bool:
    """Columns of the three groups that are computed here, each once; the groups of the catalogue have no line in this file."""
    columns = [row["column"] for row in rows]
    groups = {row["group"] for row in rows} - _LEARNER_ROWS
    # The rows of the two learners end the file: a file cut at a line end lacks the last of them.
    return len(set(columns)) == len(columns) and all(columns) and _LEARNER_ROWS <= {row["group"] for row in rows} and groups == {name for name, letter in _LETTERS.items() if letter in _OWN_GROUPS}


def _describe(items: list[dict[str, Any]], notes: dict, daily: dict[str, str]) -> None:
    """Search words and names of the same kind for every item, the plain name of a column whose line in the catalogue
    names several quantities, and what the columns that are means of a daily value are a mean of."""
    topics = notes.get("topics", [])
    for item in items:
        ident = item["id"]
        item["words"] = " ".join(topic["words"] for topic in topics if ident in topic["items"])
        item["instead"] = notes.get("instead", {}).get(ident, [])
        item["related"] = sorted({other for topic in topics if ident in topic["items"] for other in topic["items"]} - {ident})
        if ident in notes.get("titles", {}):
            item["fileName"], item["fileNameEn"] = item["titleZh"], item["titleEn"]
            item["titleZh"], item["titleEn"] = notes["titles"][ident]
        if ident.startswith("own:"):
            key = ident.removeprefix("own:")
            if item["group"] == "C" and key in daily:
                price = f" / close - 1" if key == "twap" else ""
                item["daily"] = f"{key}{price}: {daily[key]}"
                item["formula"] = "; ".join(f"{column} = mean({key}{price}, {column.rsplit('_', 1)[1]})" for column in item["columns"])
            if key in BASE_FORMULAS and item["group"] == "E":
                item["formula"] = BASE_FORMULAS[key]

_NO_WORDS = ["", "", "", ""]


def _item(ident: str, origin: str, number: str, group: str, verdict: str, columns: list[str], title: tuple[str, str], text: tuple[str, str], **more: Any) -> dict[str, Any]:
    return {"id": ident, "list": origin, "number": number, "group": group, "verdict": verdict, "columns": columns,
            "titleZh": title[0], "titleEn": title[1], "textZh": text[0], "textEn": text[1],
            "formula": "", "change": "", "reason": "", "whyZh": "", "whyEn": "", "code": "", "instead": [], "now": None, "gone": [], "factors": [], "words": "", "related": [], "fileName": "", "fileNameEn": "", "daily": "", **more}


def _listed(row: dict[str, str], notes: dict) -> dict[str, Any]:
    """One line of the two public lists. A sentence written for this very line comes first."""
    verdict, columns, reason = row["verdict"], row["columns"].split(), row["reason"]
    ident = f"{row['list']}:{row['no']}"
    text = notes.get("rows", {}).get(ident)
    if text is None and verdict == "in":
        text = notes.get("items", {}).get(columns[0])
    elif text is None and verdict == "out":
        text = notes.get("reasons", {}).get(reason)
    # The second list's names begin with the programme's code; it is shown beside the source, not in the name.
    code, _, rest = row["name"].partition(" ")
    code, name = (code, rest) if row["list"] != "HQZ" and rest else ("", row["name"])
    return _item(ident, row["list"], row["no"], _LETTERS.get(row["group"], ""), verdict, columns if verdict == "in" else [],
                 (row["name_zh"] or name, name), tuple(text or ("", "")), formula=row["formula"], change=row["changed"], reason=reason, code=code)


def _own(rows: list[dict[str, str]], notes: dict) -> list[dict[str, Any]]:
    """Our own columns, the windows of one quantity in one line. The margin list flag is already a line of the first public list."""
    known = notes.get("own", {})
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        group, column = _LETTERS.get(row["group"], ""), row["column"]
        if group not in _OWN_GROUPS or column == "on_margin_list":
            continue
        key = column if column in known else re.sub(r"_(\d+|tercile)$", "", column)
        if key not in found:
            words = known.get(key, _NO_WORDS)
            title = (words[0] or row["name_zh"], words[1] or column)
            found[key] = _item(f"own:{key}", "own", "", group, "in", [], title, (words[2], words[3]))
        found[key]["columns"].append(column)
        found[key]["formula"] = "; ".join(filter(None, [found[key]["formula"], f"{column} = {row['formula']}"]))
    return list(found.values())


def _library_items(library: dict[str, list[str]], notes: dict) -> list[dict[str, Any]]:
    """The library of the first round: fifteen plain measures, and two published sets that the factor lab already explains."""
    if not library:
        return []
    items = []
    for column in library["BASE_FEATURES"]:
        words = notes.get("own", {}).get(column, _NO_WORDS)
        items.append(_item(f"own:{column}", "own", "", "E", "in", [column], (words[0] or column, words[1] or column), (words[2], words[3])))
    for name, label, key in (("Alpha101", "Alpha101", "ALPHA_FEATURES"), ("国泰君安 191", "GTJA191", "GTJA_FEATURES")):
        columns, words = library[key], notes.get("own", {}).get(label, _NO_WORDS)
        items.append(_item(f"own:{label}", "own", "", "E", "in", columns, (name, label), (words[2], words[3]), factors=columns))
    return items
