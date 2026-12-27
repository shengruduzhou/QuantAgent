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
import json
from pathlib import Path
import re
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
_FLOWS = ("margin", "block_trades", "unusual", "institutions", "holders")


class ModelInputsAdapter:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings

    def view(self) -> tuple[dict[str, Any], list[dict[str, str]]]:
        """The items, the number of columns of every group (None where its file is missing) and the data tables."""
        notes = read_json(NOTES, {})
        catalogue, own, library = self._table(CATALOGUE), self._table(OWN_COLUMNS), self._library()
        issues = [{"code": "input_table_unreadable", "path": path.as_posix(), "message": "读不到这个文件"}
                  for path, found in ((CATALOGUE, catalogue), (OWN_COLUMNS, own), (LIBRARY, library)) if found is None]
        items = [_listed(row, notes) for row in catalogue or []]
        items += _own(own or [], notes)
        items += _library_items(library or {}, notes)
        _describe(items, notes, self._daily())
        columns: dict[str, set[str]] = {}
        for item in items:
            if item["verdict"] == "in":
                columns.setdefault(item["group"], set()).update(item["columns"])
        # A group is counted only when every file that names columns of it was read.
        needs = {"A": [catalogue], "B": [catalogue], "C": [own], "D": [catalogue, own], "E": [library], "F": [own]}
        groups = {group: {"columns": None if any(found is None for found in files) else len(columns.get(group, ())), "tables": self._tables(group)}
                  for group, files in needs.items()}
        states = [table["state"] for group in groups.values() for table in group["tables"]]
        ready = sum(state in ("checked", "built") for state in states)
        progress = {"ready": ready, "open": len(states) - ready,
                    "program": (self.settings.project_root / PROGRAM).is_file(), "settings": (self.settings.project_root / SETTINGS).is_file()}
        return {"items": items, "groups": groups, "progress": progress, "absent": notes.get("absent", []), "blindFrom": self._blind_from(),
                "sources": {"catalogue": CATALOGUE.as_posix(), "own": OWN_COLUMNS.as_posix(), "library": LIBRARY.as_posix()}}, issues

    # --------------------------------------------------------------- files

    def _table(self, path: Path) -> list[dict[str, str]] | None:
        try:
            with (self.settings.project_root / path).open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle)) or None
        except (OSError, ValueError):
            return None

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
        windows = (read_json(self.settings.project_root / BLIND, None) or {}).get("windows") or []
        return min((window["start"] for window in windows if window.get("start")), default=None)

    def _library(self) -> dict[str, list[str]] | None:
        """The three lists of names, taken from the source without running the script."""
        try:
            tree = ast.parse((self.settings.project_root / LIBRARY).read_text(encoding="utf-8"))
            found: dict[str, list[str]] = {}
            for node in tree.body:
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in _LIBRARY_LISTS:
                    code = compile(ast.Expression(node.value), str(LIBRARY), "eval")
                    found[node.targets[0].id] = eval(code, {"__builtins__": {"range": range}})  # noqa: S307 - literals of our own source
        except (OSError, ValueError, SyntaxError, NameError, TypeError):
            return None
        return found if len(found) == len(_LIBRARY_LISTS) else None

    # --------------------------------------------------------- data tables

    def _tables(self, group: str) -> list[dict[str, Any]]:
        root = self.settings.runtime_root
        u0 = root / "data/u0"

        def table(name: str, folder: Path, state: str, manifests: tuple[str, ...] = (), **more: Any) -> dict[str, Any]:
            ends = [_end(folder / manifest) for manifest in manifests]
            through = min(ends) if ends and all(ends) and state != "absent" else None
            return {"id": name, "path": project_relative(self.settings, folder), "state": state, "through": through, "dropped": [], "leftOutYears": [], **more}

        if group == "A":
            folder = u0 / "fundamentals/company_items_v1"
            state, more = _gated(folder, "company_events.parquet", "company_events.manifest.json")
            return [table("company", folder, state, ("company_events.manifest.json",), **more)]
        if group == "B":
            folder = u0 / "published_items_v1"
            state, more = _gated(folder, "manifest.json", "manifest.json")
            if state == "absent" and (folder.exists() or folder.with_name(f".{folder.name}.unfinished").exists()):
                state = "building"
            return [table("published", folder, state, ("manifest.json",), **more)]
        if group == "C":
            folder = u0 / "minute_1m/v1"
            return [table("intraday", folder, _checked(folder, "intraday.parquet", "intraday_manifest.json", _passed_for("minute bars")), ("intraday_manifest.json",))]
        if group == "D":
            flows, holders, notices = u0 / "flows/v1", u0 / "fundamentals/holders_v5", u0 / "notice_index"
            states = [_checked(flows, f"{name}.parquet", f"{name}_manifest.json", _passed_for(name)) for name in _FLOWS]
            return [table("flows", flows, min(states, key=_WORST_FIRST.index), tuple(f"{name}_manifest.json" for name in _FLOWS)),
                    table("holders", holders, _checked(holders, "holders.parquet", "holders.manifest.json", _holder_checks), ("holders.manifest.json",)),
                    table("notices", notices, _notices(notices))]
        folder = root / _PANEL
        names = ("scoring_panel.parquet", "factors_alpha101.parquet", "factors_gtja191.parquet") if group == "E" else ("execution_panel.parquet",)
        manifest = "manifest.json" if group == "E" else "execution_panel_manifest.json"
        return [table("library" if group == "E" else "panel", folder, "built" if all((folder / name).is_file() for name in names) else "absent", (manifest,))]


# A group with several parts is as far as its least finished one.
_WORST_FIRST = ["absent", "failed", "building", "otherVersion", "awaitingGates", "unchecked", "built", "checked"]


def _hash(manifest: Any) -> str | None:
    hashes = manifest.get("content_hashes") if isinstance(manifest, dict) else None
    return next(iter(hashes.values()), None) if isinstance(hashes, dict) else None


def _checked(folder: Path, table: str, manifest: str, judge) -> str:
    """absent, built (no checks file), checked, failed, unchecked (a check not run) or otherVersion (checks of another file)."""
    if not (folder / table).is_file() or not (folder / manifest).is_file():
        return "absent"
    checks = read_json(folder / "checks.json", None)
    if not isinstance(checks, dict):
        return "built"
    return judge(checks, read_json(folder / manifest, None))


def _same(recorded: Any, manifest: Any) -> bool:
    return recorded is not None and recorded == _hash(manifest)


def _end(manifest: Path) -> str | None:
    """The last day a table holds, as its manifest says."""
    said = read_json(manifest, None)
    if not isinstance(said, dict):
        return None
    day = said.get("end_date") or (said.get("date_range") or [None, None])[-1]
    return str(day)[:10] if day else None


def _digest(path: Path) -> str | None:
    """sha256 of a file, read in pieces; kept until the file changes."""
    try:
        stat = path.stat()
        return _sha256(path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


@lru_cache(maxsize=16)
def _sha256(path: Path, _changed: int, _size: int) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _gated(folder: Path, table: str, manifest: str) -> tuple[str, dict[str, Any]]:
    """The tables of groups A and B are done when their gates.json passed for the very file that is there."""
    if not (folder / table).is_file() or not (folder / manifest).is_file():
        return "absent", {}
    said = read_json(folder / "gates.json", None)
    about = said.get("table") if isinstance(said, dict) else None
    if not isinstance(about, dict) or Path(str(about.get("file") or "")).name != table or about.get("sha256") != _digest(folder / table):
        return "awaitingGates", {}
    gates = [gate for gate in (said.get("gates") or {}).values() if isinstance(gate, dict)]
    dropped = sorted({name for gate in gates for name in gate.get("drop_out") or []})
    years = sorted({str(year) for gate in gates for year in gate.get("left_out") or []})
    passed = said.get("passed") is True and bool(gates) and all(gate.get("passed") is True for gate in gates)
    return "checked" if passed else "failed", {"dropped": dropped, "leftOutYears": years}


def _passed_for(table: str):
    def judge(checks: dict, manifest: Any) -> str:
        if not _same((checks.get("tables") or {}).get(table), manifest):
            return "otherVersion"
        return "checked" if checks.get("passed") is True else "failed"
    return judge


def _holder_checks(checks: dict, manifest: Any) -> str:
    if not _same(checks.get("table_sha256"), manifest):
        return "otherVersion"
    states = [gate.get("status") for gate in (checks.get("gates") or {}).values()]
    if "FAIL" in states:
        return "failed"
    return "checked" if states and all(state == "PASS" for state in states) else "unchecked"


def _notices(folder: Path) -> str:
    """The table of notices is in the folder itself; what its subfolders hold are trials."""
    if (folder / "notices.parquet").is_file():
        verdict = (read_json(folder / "gates.json", None) or {}).get("verdict")
        return {"PASS": "checked", "BLOCKED": "failed", None: "built"}.get(verdict, "failed")
    return "building" if folder.is_dir() else "absent"


# ------------------------------------------------------------------- items


def _describe(items: list[dict[str, Any]], notes: dict, daily: dict[str, str]) -> None:
    """Search words and names of the same kind for every item, the plain name of a column whose line in the catalogue
    names several quantities, and what the columns that are means of a daily value are a mean of."""
    topics = notes.get("topics", [])
    for item in items:
        ident = item["id"]
        item["words"] = " ".join(topic["words"] for topic in topics if ident in topic["items"])
        if ident in notes.get("titles", {}):
            item["fileName"] = item["titleZh"]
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
            "formula": "", "change": "", "reason": "", "sameAs": None, "sameKind": None, "factors": [], "words": "", "fileName": "", "daily": "", **more}


def _listed(row: dict[str, str], notes: dict) -> dict[str, Any]:
    """One line of the two public lists."""
    verdict, columns, reason = row["verdict"], row["columns"].split(), row["reason"]
    text = ("", "")
    if verdict == "in":
        text = tuple(notes.get("items", {}).get(columns[0] if columns else "", ("", "")))
    elif verdict == "out":
        text = tuple(notes.get("reasons", {}).get(reason, ("", "")))
    same_kind = None
    if verdict == "same":
        same_kind = "monotone" if reason.startswith("monotone") or "monotone" in reason else "close" if reason.startswith(("§3", "the same quantity")) else "equal"
    return _item(f"{row['list']}:{row['no']}", row["list"], row["no"], _LETTERS.get(row["group"], ""), verdict, columns if verdict == "in" else [],
                 (row["name_zh"] or row["name"], row["name"]), text, formula=row["formula"], change=row["changed"], reason=reason,
                 sameAs=columns[0] if verdict == "same" and columns else None, sameKind=same_kind)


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
