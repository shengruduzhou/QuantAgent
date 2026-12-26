"""What goes into the hybrid model ALPHA_C37, item by item, and how far the data tables are.

The items and their verdicts are read from the two tables of configs/, the state of a data table from the files
beside it: nothing here is typed in but the plain sentences of model_input_notes.json, which carry both languages.
No result of any study is read.
"""
from __future__ import annotations

import ast
import csv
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
        columns: dict[str, set[str]] = {}
        for item in items:
            if item["verdict"] == "in":
                columns.setdefault(item["group"], set()).update(item["columns"])
        # A group is counted only when every file that names columns of it was read.
        needs = {"A": [catalogue], "B": [catalogue], "C": [own], "D": [catalogue, own], "E": [library], "F": [own]}
        groups = {group: {"columns": None if any(found is None for found in files) else len(columns.get(group, ())), "tables": self._tables(group)}
                  for group, files in needs.items()}
        return {"items": items, "groups": groups,
                "sources": {"catalogue": CATALOGUE.as_posix(), "own": OWN_COLUMNS.as_posix(), "library": LIBRARY.as_posix()}}, issues

    # --------------------------------------------------------------- files

    def _table(self, path: Path) -> list[dict[str, str]] | None:
        try:
            with (self.settings.project_root / path).open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle)) or None
        except (OSError, ValueError):
            return None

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

    def _tables(self, group: str) -> list[dict[str, str]]:
        root = self.settings.runtime_root
        u0 = root / "data/u0"

        def table(name: str, folder: Path, state: str) -> dict[str, str]:
            return {"id": name, "path": project_relative(self.settings, folder), "state": state}

        if group == "A":
            folder = u0 / "fundamentals/company_items_v1"
            return [table("company", folder, _checked(folder, "company_events.parquet", "company_events.manifest.json", _company_checks))]
        if group == "B":
            folder = u0 / "published_items_v1"
            state = _checked(folder, "manifest.json", "manifest.json", _published_checks)
            if state == "absent" and (folder.exists() or folder.with_name(f".{folder.name}.unfinished").exists()):
                state = "building"
            return [table("published", folder, state)]
        if group == "C":
            folder = u0 / "minute_1m/v1"
            return [table("intraday", folder, _checked(folder, "intraday.parquet", "intraday_manifest.json", _passed_for("minute bars")))]
        if group == "D":
            flows, holders, notices = u0 / "flows/v1", u0 / "fundamentals/holders_v5", u0 / "notice_index"
            states = [_checked(flows, f"{name}.parquet", f"{name}_manifest.json", _passed_for(name)) for name in _FLOWS]
            return [table("flows", flows, min(states, key=_WORST_FIRST.index)),
                    table("holders", holders, _checked(holders, "holders.parquet", "holders.manifest.json", _holder_checks)),
                    table("notices", notices, _notices(notices))]
        if group == "E":
            folder = root / _PANEL
            files = ("scoring_panel.parquet", "factors_alpha101.parquet", "factors_gtja191.parquet")
            return [table("library", folder, "built" if all((folder / name).is_file() for name in files) else "absent")]
        folder = root / _PANEL
        return [table("panel", folder, "built" if (folder / "execution_panel.parquet").is_file() else "absent")]


# A group with several parts is as far as its least finished one.
_WORST_FIRST = ["absent", "failed", "building", "otherVersion", "unchecked", "built", "checked"]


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


def _company_checks(checks: dict, manifest: Any) -> str:
    if not _same(checks.get("table_sha256"), manifest):
        return "otherVersion"
    gates = [value["passed"] for value in checks.values() if isinstance(value, dict) and "passed" in value]
    return "built" if not gates else "checked" if all(gate is True for gate in gates) else "failed"


def _published_checks(checks: dict, manifest: Any) -> str:
    """The builder writes manifest.json only when its gates passed, and pins the checks file in it."""
    gates = [checks.get(name, {}).get("passed") for name in ("P0", "P1", "P2")]
    status = manifest.get("quality_status") if isinstance(manifest, dict) else None
    return "checked" if all(gate is True for gate in gates) and status == "passed" else "failed"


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

_NO_WORDS = ["", "", "", ""]


def _item(ident: str, origin: str, number: str, group: str, verdict: str, columns: list[str], title: tuple[str, str], text: tuple[str, str], **more: Any) -> dict[str, Any]:
    return {"id": ident, "list": origin, "number": number, "group": group, "verdict": verdict, "columns": columns,
            "titleZh": title[0], "titleEn": title[1], "textZh": text[0], "textEn": text[1],
            "formula": "", "change": "", "reason": "", "sameAs": None, "sameKind": None, "factors": [], **more}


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
