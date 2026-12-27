"""The second view of the factor page: what goes into the hybrid model, and how far its tables are."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd

from scripts.build_u0_full_universe_gold import FEATURE_COLUMNS, build_features

from services.quant_api.adapters.model_inputs import BASE_FORMULAS, BLIND, CATALOGUE, LIBRARY, MINUTE_BARS, NOTES, OWN_COLUMNS, PROGRAM, ModelInputsAdapter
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
    silent = [item["id"] for item in items if item["verdict"] != "same" and not (item["textZh"] and item["textEn"])]
    assert silent == []
    assert [item["id"] for item in items if item["verdict"] == "same" and not (item["sameAs"] and item["sameKind"])] == []
    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    assert all(all(entry) for part in ("items", "own", "reasons") for entry in notes[part].values())


def test_a_missing_table_is_missing_and_not_zero(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, LIBRARY)
    answer = _view(empty_quant_ui_settings)

    assert answer["status"] == "partial" and [issue["path"] for issue in answer["issues"]] == [OWN_COLUMNS.as_posix()]
    columns = {group: entry["columns"] for group, entry in answer["data"]["groups"].items()}
    assert (columns["C"], columns["D"], columns["F"], columns["A"]) == (None, None, None, 59)
    assert set(_states(answer["data"]).values()) == {"absent"}


def _gates(settings: ApiSettings, folder: str, table: str, passed: bool = True, sha: str | None = None, **more: dict) -> None:
    path = settings.runtime_root / folder
    digest = sha or hashlib.sha256((path / table).read_bytes()).hexdigest()
    gates = {"a gate": {"passed": passed}, **more}
    (path / "gates.json").write_text(json.dumps({"passed": passed, "table": {"file": f"u0/x/{table}", "sha256": digest}, "gates": gates}))


def test_a_table_is_checked_only_where_its_checks_say_so(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    company = "data/u0/fundamentals/company_items_v1"
    _table(settings, company, "company_events.parquet", "company_events.manifest.json", "a", {"table_sha256": "a", "C1": {"passed": True}})
    minute = "data/u0/minute_1m/v1"
    _table(settings, minute, "intraday.parquet", "intraday_manifest.json", "b", {"passed": True, "tables": {"minute bars": "other"}})
    holders = "data/u0/fundamentals/holders_v5"
    _table(settings, holders, "holders.parquet", "holders.manifest.json", "c", {"table_sha256": "c", "gates": {"G1": {"status": "PASS"}, "G5": {"status": "NOT_RUN"}}})
    (settings.runtime_root / "data/u0/.published_items_v1.unfinished").mkdir(parents=True)
    (settings.runtime_root / "data/u0/notice_index/raw").mkdir(parents=True)

    def tables() -> dict[str, dict]:
        data = ModelInputsAdapter(settings).view()[0]
        return {table["id"]: table for group in data["groups"].values() for table in group["tables"]}

    # The checks passed, but the last gates of a table of groups A and B are a file of their own.
    assert {name: table["state"] for name, table in tables().items()} == {
        "company": "awaitingGates", "published": "building", "intraday": "otherVersion", "flows": "absent",
        "holders": "unchecked", "notices": "building", "library": "absent", "panel": "absent"}
    _gates(settings, company, "company_events.parquet", sha="0" * 64)
    assert tables()["company"]["state"] == "awaitingGates", "gates of another version of the file say nothing"
    _gates(settings, company, "company_events.parquet", coverage={"passed": True, "drop_out": {"sue": [2013]}}, older={"passed": True, "left_out": ["2010"]})
    company_table = tables()["company"]
    assert (company_table["state"], company_table["dropped"], company_table["leftOutYears"]) == ("checked", ["sue"], ["2010"])
    _gates(settings, company, "company_events.parquet", passed=False)
    (settings.runtime_root / minute / "checks.json").unlink()
    assert (tables()["company"]["state"], tables()["intraday"]["state"]) == ("failed", "built")
    published = "data/u0/published_items_v1"
    _table(settings, published, "items.npy", "manifest.json", "d", None)
    assert tables()["published"]["state"] == "awaitingGates"
    _gates(settings, published, "manifest.json")
    assert tables()["published"]["state"] == "checked"


def test_progress_and_days_come_from_files(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    minute = settings.runtime_root / "data/u0/minute_1m/v1"
    minute.mkdir(parents=True)
    (minute / "intraday.parquet").write_bytes(b"x")
    (minute / "intraday_manifest.json").write_text(json.dumps({"end_date": "2025-08-29 00:00:00"}))
    data = ModelInputsAdapter(settings).view()[0]
    assert data["progress"] == {"ready": 1, "open": 7, "program": False, "settings": False} and data["blindFrom"] is None
    assert data["groups"]["C"]["tables"][0]["through"] == "2025-08-29"
    assert data["groups"]["A"]["tables"][0]["through"] is None, "a table that is not there holds no days"
    _project(settings, BLIND)
    (settings.project_root / PROGRAM).parent.mkdir(parents=True, exist_ok=True)
    (settings.project_root / PROGRAM).write_text("")
    data = ModelInputsAdapter(settings).view()[0]
    assert data["progress"]["program"] is True and data["progress"]["settings"] is False and data["blindFrom"] == "2025-09-01"


def test_a_search_word_finds_the_whole_family(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, OWN_COLUMNS, LIBRARY, MINUTE_BARS)
    data = _view(empty_quant_ui_settings)["data"]
    items = {item["id"]: item for item in data["items"]}
    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    unknown = {ident for topic in notes["topics"] for ident in topic["items"]} - set(items)
    assert not unknown and set(notes["titles"]) <= set(items)

    def found(word: str) -> set[str]:
        return {ident for ident, item in items.items() if word in item["words"]}

    assert {"HQZ:B.2.1.5", "GHZ:sue", "LWZ:73"} <= found("earnings surprise") == found("盈利意外")
    assert {"HQZ:B.2.2.8", "GHZ:ep"} <= found("市盈率") == found("PE")
    assert data["absent"][0]["words"].startswith("北向")
    assert items["HQZ:B.2.1.7"]["titleZh"] == "利润率（近四个季度）" and "周转率" in items["HQZ:B.2.1.7"]["fileName"]
    minute = items["own:twap"]
    assert minute["formula"].startswith("twap_5 = mean(twap / close - 1, 5)") and "average price of the day's minutes" in minute["daily"]
    assert all(item["daily"] and "mean(" in item["formula"] for item in items.values() if item["group"] == "C" and item["list"] == "own")


def test_the_formulas_of_the_fifteen_plain_measures_are_what_the_code_computes() -> None:
    rng = np.random.default_rng(7)
    days = 80
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, days)))
    panel = pd.DataFrame({"symbol": "000001.SZ", "trade_date": pd.bdate_range("2020-01-01", periods=days), "close": close,
                          "open": close * (1 + rng.normal(0, 0.01, days)), "high": close * 1.03, "low": close * 0.97,
                          "volume": rng.uniform(1e5, 1e6, days), "amount": rng.uniform(1e6, 1e7, days),
                          "adjust_factor": np.where(np.arange(days) < 40, 1.0, 1.25)})
    built = build_features(panel)
    names = {name: panel[name] for name in ("close", "open", "high", "low", "volume", "amount", "adjust_factor")}
    names |= {"lag": lambda x, k: x.shift(k), "abs": np.abs,
              "mean": lambda x, n: x.rolling(n).mean(), "std": lambda x, n: x.rolling(n).std(),
              "max": lambda x, n: x.rolling(n).max(), "min": lambda x, n: x.rolling(n).min()}
    assert set(BASE_FORMULAS) == set(FEATURE_COLUMNS)
    for name, formula in BASE_FORMULAS.items():
        source = re.sub(r"(close|open)\(t-(\d+)\)", r"lag(\1, \2)", formula).replace("(t)", "")
        np.testing.assert_allclose(eval(source, {"__builtins__": {}}, names), built[name], rtol=1e-12, err_msg=name)  # noqa: S307
