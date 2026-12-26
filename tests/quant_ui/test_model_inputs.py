"""The second view of the factor page: what goes into the hybrid model, and how far its tables are."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil

from services.quant_api.adapters.model_inputs import CATALOGUE, LIBRARY, NOTES, OWN_COLUMNS, ModelInputsAdapter
from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from tests.quant_ui.test_api import request

ROOT = Path(__file__).resolve().parents[2]


def _project(settings: ApiSettings, *names: Path) -> None:
    for name in names:
        (settings.project_root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, settings.project_root / name)


def _view(settings: ApiSettings) -> dict:
    return request(create_app(settings), "GET", "/api/factors/model-inputs").json()


def _states(data: dict) -> dict[str, str]:
    return {table["id"]: table["state"] for group in data["groups"].values() for table in group["tables"]}


def _table(settings: ApiSettings, folder: str, table: str, manifest: str, digest: str, checks: dict | None) -> None:
    path = settings.runtime_root / folder
    path.mkdir(parents=True, exist_ok=True)
    (path / table).write_bytes(b"x")
    (path / manifest).write_text(json.dumps({"content_hashes": {str(path / table): digest}, "quality_status": "passed"}))
    if checks is not None:
        (path / "checks.json").write_text(json.dumps(checks))


def test_the_counts_are_those_of_the_tables(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    answer = _view(empty_quant_ui_settings)
    data = answer["data"]
    with (ROOT / CATALOGUE).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    listed = [item for item in data["items"] if item["list"] != "own"]

    assert answer["status"] == "ready" and len(listed) == len(rows)
    went_in = {column for row in rows if row["verdict"] == "in" for column in row["columns"].split()}
    assert sum(data["groups"][group]["columns"] for group in ("A", "B")) + 1 == len(went_in), "and the margin list flag, which group D holds"
    # The flag stands in the list of our own columns too: it is one column.
    assert [item["columns"] for item in data["items"] if "on_margin_list" in item["columns"]] == [["on_margin_list"]]
    library = next(item for item in data["items"] if item["id"] == "own:Alpha101")
    assert library["factors"][0] == "alpha001" and data["groups"]["E"]["columns"] == 158


def test_every_item_of_the_real_tables_has_its_words(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    items = _view(empty_quant_ui_settings)["data"]["items"]
    silent = [item["id"] for item in items if item["verdict"] != "same" and not item["factors"] and not (item["textZh"] and item["textEn"])]
    assert silent == []
    assert [item["id"] for item in items if item["verdict"] == "same" and not (item["sameAs"] and item["sameKind"])] == []
    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    assert all(all(entry) for part in ("items", "own", "reasons") for entry in notes[part].values())


def test_a_missing_table_is_missing_and_not_zero(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, LIBRARY)
    answer = _view(empty_quant_ui_settings)

    assert answer["status"] == "partial" and [issue["source"] for issue in answer["issues"]] == [OWN_COLUMNS.as_posix()]
    columns = {group: entry["columns"] for group, entry in answer["data"]["groups"].items()}
    assert (columns["C"], columns["D"], columns["F"], columns["A"]) == (None, None, None, 59)
    assert set(_states(answer["data"]).values()) == {"absent"}


def test_a_table_is_checked_only_where_its_checks_say_so(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    company = "data/u0/fundamentals/company_items_v1"
    _table(settings, company, "company_events.parquet", "company_events.manifest.json", "a", {"table_sha256": "a", "C1": {"passed": True}, "C2": {"passed": True}})
    minute = "data/u0/minute_1m/v1"
    _table(settings, minute, "intraday.parquet", "intraday_manifest.json", "b", {"passed": True, "tables": {"minute bars": "other"}})
    holders = "data/u0/fundamentals/holders_v5"
    _table(settings, holders, "holders.parquet", "holders.manifest.json", "c", {"table_sha256": "c", "gates": {"G1": {"status": "PASS"}, "G5": {"status": "NOT_RUN"}}})
    (settings.runtime_root / "data/u0/.published_items_v1.unfinished").mkdir(parents=True)
    (settings.runtime_root / "data/u0/notice_index/raw").mkdir(parents=True)

    def states() -> dict[str, str]:
        return _states(ModelInputsAdapter(settings).view()[0])

    assert states() == {"company": "checked", "published": "building", "intraday": "otherVersion", "flows": "absent",
                        "holders": "unchecked", "notices": "building", "library": "absent", "panel": "absent"}
    _table(settings, company, "company_events.parquet", "company_events.manifest.json", "a", {"table_sha256": "a", "C1": {"passed": True}, "C2": {"passed": False}})
    (settings.runtime_root / minute / "checks.json").unlink()
    assert (states()["company"], states()["intraday"]) == ("failed", "built")
    published = "data/u0/published_items_v1"
    _table(settings, published, "items.npy", "manifest.json", "d", {"P0": {"passed": True}, "P1": {"passed": True}, "P2": {"passed": True}})
    assert states()["published"] == "checked"
