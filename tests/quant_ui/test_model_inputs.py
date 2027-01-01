"""The second view of the factor page: what goes into the hybrid model, and how far its tables are."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import threading
import time

import numpy as np
import pandas as pd
import pytest

from scripts.build_u0_full_universe_gold import FEATURE_COLUMNS, build_features

from services.quant_api.adapters import model_inputs
from services.quant_api.adapters.model_inputs import BASE_FORMULAS, CATALOGUE, LIBRARY, MINUTE_BARS, NOTES, OWN_COLUMNS, TAKES_PART, ModelInputsAdapter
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


COMPANY, MINUTE = "data/u0/fundamentals/company_items_v1", "data/u0/minute_1m/v1"
HOLDERS, FLOWS, PUBLISHED = "data/u0/fundamentals/holders_v5", "data/u0/flows/v1", "data/u0/published_items_v2"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _table(settings: ApiSettings, folder: str, table: str, manifest: str, checks: dict | None, data: bytes = b"x", **more: object) -> str:
    """A table with its manifest and checks, as the builders write them; its sha256."""
    path = settings.runtime_root / folder
    path.mkdir(parents=True, exist_ok=True)
    (path / table).write_bytes(data)
    (path / manifest).write_text(json.dumps({"content_hashes": {str(path / table): _sha(data)}, **more}))
    if checks is not None:
        (path / "checks.json").write_text(json.dumps(checks))
    return _sha(data)


def _company(settings: ApiSettings, build: str, checks: dict | None = None, data: bytes = b"company") -> str:
    return _table(settings, f"{COMPANY}/{build}", "company_events.parquet", "company_events.manifest.json", checks, data, end_date="2025-08-29 00:00:00")


def _gates(settings: ApiSettings, folder: str, table: str, passed: bool = True, sha: str | None = None, **more: dict) -> None:
    path = settings.runtime_root / folder
    gates = {"a gate": {"passed": passed}, **more}
    (path / "gates.json").write_text(json.dumps({"passed": passed, "table": {"file": f"u0/x/{table}", "sha256": sha or _sha((path / table).read_bytes())}, "gates": gates}))


def _tables(settings: ApiSettings) -> dict[str, dict]:
    data = ModelInputsAdapter(settings).view()[0]
    return {table["id"]: table for group in data["groups"].values() for table in group["tables"]}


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
    assert [item["id"] for item in items if not (item["textZh"] and item["textEn"])] == []
    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    assert all(all(entry) for part in ("items", "own", "reasons", "rows") for entry in notes[part].values())


def test_a_missing_table_is_missing_and_not_zero(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, LIBRARY)
    answer = _view(empty_quant_ui_settings)

    assert answer["status"] == "partial" and [issue["path"] for issue in answer["issues"]] == [OWN_COLUMNS.as_posix()]
    columns = {group: entry["columns"] for group, entry in answer["data"]["groups"].items()}
    assert (columns["C"], columns["D"], columns["F"], columns["A"]) == (None, None, None, 59)
    assert set(_states(answer["data"]).values()) == {"absent"}


def test_the_company_table_is_the_newest_build_and_done_only_by_its_own_gates(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    # What lies beside the folders r<N> is superseded, passed or not.
    _table(settings, COMPANY, "company_events.parquet", "company_events.manifest.json", {"C1": {"passed": True}})
    _gates(settings, COMPANY, "company_events.parquet")
    assert _tables(settings)["company"]["state"] == "absent"
    _company(settings, "r2")
    _gates(settings, f"{COMPANY}/r2", "company_events.parquet")
    sha = _company(settings, "r10", {"C1": {"passed": True}}, b"ten")
    assert _tables(settings)["company"]["path"].endswith("r2"), "a newer build without passed gates does not count yet"
    (settings.runtime_root / COMPANY / "r2/gates.json").unlink()
    company = _tables(settings)["company"]
    assert (company["state"], company["through"]) == ("awaitingGates", "2025-08-29") and company["path"].endswith("r10")

    _gates(settings, f"{COMPANY}/r10", "company_events.parquet", sha="0" * 64)
    assert _tables(settings)["company"]["state"] == "awaitingGates", "gates of another version of the file say nothing"
    _gates(settings, f"{COMPANY}/r10", "company_events.parquet", coverage={"passed": True, "drop_out": {"sue": [2013]}}, older={"passed": True, "left_out": ["2010"]})
    (settings.runtime_root / COMPANY / "r10/checks.json").write_text(json.dumps({"table_sha256": sha}))
    company = _tables(settings)["company"]
    assert (company["state"], company["dropped"], company["leftOutYears"]) == ("checked", ["sue"], ["2010"])
    (settings.runtime_root / COMPANY / "r10/checks.json").write_text(json.dumps({"table_sha256": "another"}))
    assert _tables(settings)["company"]["state"] == "otherVersion"
    _gates(settings, f"{COMPANY}/r10", "company_events.parquet", passed=False)
    assert _tables(settings)["company"]["state"] == "failed"
    (settings.runtime_root / COMPANY / "r10/gates.json").unlink()
    (settings.runtime_root / COMPANY / "r10/checks.json").write_text(json.dumps({"table_sha256": sha, "C2": {"passed": False}}))
    assert _tables(settings)["company"]["state"] == "failed", "a failed check says so before there are gates"
    (settings.runtime_root / COMPANY / "r10/company_events.parquet").write_bytes(b"")
    assert _tables(settings)["company"]["state"] == "otherVersion", "a table cut to nothing is no checked table"


def test_the_published_table_needs_its_passed_manifest_and_every_array(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    folder = settings.runtime_root / PUBLISHED
    folder.with_name(f".{folder.name}.unfinished").mkdir(parents=True)
    assert _tables(settings)["published"]["state"] == "building"
    folder.mkdir()
    for name in ("size.npy", "turn.npy"):
        (folder / name).write_bytes(b"array")
    manifest = {"quality_status": "unknown", "extra": {"file_sha256": {"size.npy": _sha(b"array"), "turn.npy": _sha(b"array")}}}
    (folder / "manifest.unchecked.json").write_text(json.dumps(manifest))
    assert _tables(settings)["published"]["state"] == "awaitingGates"
    (folder / "checks.json").write_text(json.dumps({"P1": {"passed": False}}))
    assert _tables(settings)["published"]["state"] == "failed", "a failed check has no manifest and is not 'being built'"
    (folder / "checks.json").write_text(json.dumps({"P1": {"passed": True}}))
    (folder / "manifest.json").write_text(json.dumps(manifest))
    _gates(settings, PUBLISHED, "manifest.json")
    assert _tables(settings)["published"]["state"] == "otherVersion", "the manifest's own status counts"
    (folder / "manifest.json").write_text(json.dumps(manifest | {"quality_status": "passed"}))
    _gates(settings, PUBLISHED, "manifest.json")
    assert _tables(settings)["published"]["state"] == "checked"
    (folder / "turn.npy").write_bytes(b"cut")
    assert _tables(settings)["published"]["state"] == "otherVersion"
    (folder / "turn.npy").unlink()
    assert _tables(settings)["published"]["state"] == "otherVersion"


def test_the_notices_say_the_builders_verdict_and_a_trial_is_no_table(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    root = settings.runtime_root / "data/u0/notice_index"

    def build(tag: str, verdict: str | None) -> None:
        folder = root / tag
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "notices.parquet").write_bytes(b"notices")
        (folder / "notices.manifest.json").write_text(json.dumps({"content_sha256": _sha(b"notices")}))
        (folder / "gates.json").write_text("{}")
        if verdict:
            (folder / "verdict.json").write_text(json.dumps({"verdict": verdict, "gates_sha256": _sha(b"{}")}))

    state = lambda: _tables(settings)["notices"]["state"]  # noqa: E731
    assert state() == "absent"
    build("trial_4", "PASS")
    assert state() == "building"
    build("v1", None)
    assert state() == "awaitingGates"
    for verdict, said in (("PASS", "noticesPass"), ("BLOCKED", "blocked"), ("FAIL", "noticesFail")):
        build("v1", verdict)
        assert state() == said
    build("v2", "PASS")
    assert state() == "noticesPass"
    (root / "v2/notices.parquet").write_bytes(b"")
    assert state() == "otherVersion"


def test_flows_are_as_far_as_their_worst_table_and_a_checks_file_of_another_shape_is_no_crash(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    names = ("margin", "block_trades", "unusual", "institutions", "holders")
    checks = {"passed": True, "tables": {}}
    for name in names:
        checks["tables"][name] = _table(settings, FLOWS, f"{name}.parquet", f"{name}_manifest.json", None, name.encode())
    path = settings.runtime_root / FLOWS / "checks.json"
    path.write_text(json.dumps(checks))
    assert _tables(settings)["flows"]["state"] == "checked"
    path.write_text(json.dumps(checks | {"passed": False}))
    assert _tables(settings)["flows"]["state"] == "failed"
    path.write_text(json.dumps(checks | {"tables": checks["tables"] | {"unusual": "other"}}))
    assert _tables(settings)["flows"]["state"] == "otherVersion"
    for wrong in ("[1]", "{", json.dumps({"tables": [1]})):
        path.write_text(wrong)
        assert _tables(settings)["flows"]["state"] == "unreadable"
    _table(settings, HOLDERS, "holders.parquet", "holders.manifest.json", {"table_sha256": _sha(b"x"), "gates": {"G1": {"status": "PASS"}, "G5": {"status": "NOT_RUN"}}})
    _table(settings, MINUTE, "intraday.parquet", "intraday_manifest.json", {"passed": True, "tables": {"minute bars": "other"}})
    tables = _tables(settings)
    assert (tables["holders"]["state"], tables["intraday"]["state"]) == ("unchecked", "otherVersion")


def test_a_certificate_alone_checks_neither_the_panel_nor_the_factor_files(empty_quant_ui_settings) -> None:
    data = empty_quant_ui_settings.runtime_root / "data"
    folder = data / "gold/full_universe_r33"
    folder.mkdir(parents=True)
    names = ("scoring_panel.parquet", "factors_alpha101.parquet", "factors_gtja191.parquet")
    for name in (*names, "execution_panel.parquet"):
        (folder / name).write_bytes(name.encode())
    states = lambda: tuple(_tables(empty_quant_ui_settings)[name]["state"] for name in ("library", "panel"))  # noqa: E731
    assert states() == ("built", "built")
    (folder / "quality_certificate.json").write_text(json.dumps({"granted": True}))
    assert states() == ("built", "built"), "the certificate names no factor file"
    proof = data / "u0/library_cut_days_v1/proof.json"
    proof.parent.mkdir(parents=True)
    said = {"passed": True, "days": ["2016-08-31"], "columns": {"alpha001": {}}, "outputs": {f"gold/full_universe_r33/{name}": _sha(name.encode()) for name in names}}
    proof.write_text(json.dumps(said))
    library = _tables(empty_quant_ui_settings)["library"]
    assert (library["state"], library["proofDays"], library["proofFactors"]) == ("cutChecked", 1, 1)
    (folder / "factors_gtja191.parquet").write_bytes(b"")
    assert states()[0] == "otherVersion"
    proof.write_text(json.dumps(said | {"passed": False}))
    assert states()[0] == "failed"
    (folder / "quality_certificate.json").write_text(json.dumps({"granted": False}))
    assert states() == ("failed", "failed")


def test_no_column_takes_part_while_its_table_has_not_passed(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    _project(settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    count = lambda: ModelInputsAdapter(settings).view()[0]["count"]  # noqa: E731
    assert count()["in"] == 0, "an empty runtime takes nothing in"
    _company(settings, "r1", {"table_sha256": _sha(b"company"), "C1": {"passed": False}})
    checks = {"passed": False, "tables": {"minute bars": _sha(b"m")}}
    _table(settings, MINUTE, "intraday.parquet", "intraday_manifest.json", checks, b"m")
    data = ModelInputsAdapter(settings).view()[0]
    assert data["count"]["in"] == 0 and data["groups"]["C"]["taking"] == 0 and data["groups"]["A"]["taking"] == 0
    (settings.runtime_root / MINUTE / "checks.json").write_text(json.dumps(checks | {"passed": True}))
    data = ModelInputsAdapter(settings).view()[0]
    assert data["count"]["in"] == data["groups"]["C"]["taking"] == data["groups"]["C"]["columns"] > 0
    assert sum(data["count"][key] for key in ("in", "coverage", "waiting", "out", "unknown")) == data["count"]["designed"]


def test_published_arrays_are_read_and_a_newer_failed_build_is_said(empty_quant_ui_settings, monkeypatch) -> None:
    settings = empty_quant_ui_settings
    folder = settings.runtime_root / PUBLISHED
    folder.mkdir(parents=True)
    (folder / "size.npy").write_bytes(b"array")
    (folder / "manifest.json").write_text(json.dumps({"quality_status": "passed", "extra": {"file_sha256": {"size.npy": _sha(b"array")}}}))
    _gates(settings, PUBLISHED, "manifest.json")
    assert _tables(settings)["published"]["state"] == "checked"
    (folder / "size.npy").write_bytes(b"arraz")
    assert _tables(settings)["published"]["state"] == "otherVersion", "the same size is not the same file"
    (folder / "size.npy").write_bytes(b"array")
    monkeypatch.setattr(model_inputs, "_AT_ONCE", 0)
    monkeypatch.setattr(model_inputs, "_HASHES", {})
    assert _tables(settings)["published"]["state"] == "verifying"
    for _ in range(100):
        if _tables(settings)["published"]["state"] == "checked":
            break
        time.sleep(0.05)
    assert _tables(settings)["published"]["state"] == "checked"
    monkeypatch.setattr(model_inputs, "_AT_ONCE", 1 << 28)

    newer = folder.with_name("published_items_v3")
    newer.mkdir()
    (newer / "manifest.unchecked.json").write_text(json.dumps({"extra": {"file_sha256": {"size.npy": "a"}}}))
    (newer / "size.npy").write_bytes(b"x")
    assert _tables(settings)["published"]["newer"] == "building"
    (newer / "checks.json").write_text(json.dumps({"P1": {"passed": False}}))
    shown = _tables(settings)["published"]
    assert (shown["newer"], shown["state"]) == ("failed", "checked") and shown["path"].endswith("v2")


def test_values_of_another_form_are_no_server_error(empty_quant_ui_settings, monkeypatch) -> None:
    settings = empty_quant_ui_settings
    _project(settings, CATALOGUE, OWN_COLUMNS, LIBRARY)

    def write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    write(settings.project_root / TAKES_PART, json.dumps({"items": {"inquiry": {"on": []}}}))
    write(settings.runtime_root / "data/u0/notice_index/v1/gates.json", json.dumps({"verdict": [], "status": []}))
    write(settings.project_root / "configs/quarantined_windows.json", json.dumps({"windows": [{"start": 5}, {"start": "2025-09-01"}]}))
    (settings.runtime_root / COMPANY / "r\u00b2").mkdir(parents=True)
    write(settings.project_root / LIBRARY, "BASE_FEATURES = [][0]\n")
    monkeypatch.setattr(model_inputs, "NOTES", settings.project_root / "no_notes.json")
    answer = _view(settings)
    assert answer["data"]["blindFrom"] == "2025-09-01"
    assert {issue["path"] for issue in answer["issues"]} == {"no_notes.json", LIBRARY.as_posix()}


def test_a_list_of_columns_cut_at_a_line_end_is_not_read(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    _project(settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    lines = (ROOT / OWN_COLUMNS).read_text(encoding="utf-8").splitlines(keepends=True)
    for kept in (len(lines) - 1, len(lines) - 2, 60):
        (settings.project_root / OWN_COLUMNS).write_text("".join(lines[:kept]), encoding="utf-8")
        assert [issue["path"] for issue in ModelInputsAdapter(settings).view()[1]] == [OWN_COLUMNS.as_posix()], kept


#: sha256 of all the plain sentences, both languages. A sentence turned round or with a "not" too few reads well and no
#: test can judge it: whoever changes one reads it against its formula and then writes the new value here.
SENTENCES = "5f070964cc86f2e997d7d3797ec83d8f16a9d33409141310c41427ac2c599f6a"


def test_a_plain_sentence_does_not_change_without_being_read_again() -> None:
    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    said = json.dumps({part: notes[part] for part in ("items", "own", "reasons", "rows", "instead", "absent", "why")}, ensure_ascii=False, sort_keys=True)
    assert _sha(said.encode()) == SENTENCES, _sha(said.encode())


def test_the_sentence_of_a_merged_line_names_the_line_that_holds_its_column(empty_quant_ui_settings) -> None:
    """Catches sentences put on the wrong line."""
    with (ROOT / CATALOGUE).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    held = {column: row for row in rows if row["verdict"] == "in" for column in row["columns"].split()}
    sentences = json.loads(NOTES.read_text(encoding="utf-8"))["rows"]
    checked = 0
    for row in rows:
        text = sentences.get(f"{row['list']}:{row['no']}")
        if row["verdict"] != "same" or not text:
            continue
        targets = {held[column]["no"] for column in row["columns"].split() if column in held}
        assert targets and any(number in text[0] for number in targets) and any(number in text[1] for number in targets), (row["list"], row["no"], targets, text)
        checked += 1
    assert checked > 30


def test_a_file_of_the_design_that_is_not_in_its_form_gives_no_number(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    _project(settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    good = {name: (ROOT / name).read_text(encoding="utf-8") for name in (CATALOGUE, OWN_COLUMNS)}
    header, first, rest = good[CATALOGUE].split("\n", 2)
    broken = {
        CATALOGUE: [header.replace("verdict", "decision") + "\n" + first + "\n" + rest, good[CATALOGUE][: len(good[CATALOGUE]) // 2], header + "\n" + first + "\n",
                    good[CATALOGUE].replace(",in,", ",IN,", 1), good[CATALOGUE] + first + "\n", good[CATALOGUE].replace(",甲,", ",庚,", 1)],
        OWN_COLUMNS: [good[OWN_COLUMNS].replace("\n丙,", "\n甲,", 1), good[OWN_COLUMNS].rsplit("\n丁,", 1)[0][:-20],
                      good[OWN_COLUMNS] + good[OWN_COLUMNS].split("\n")[1] + "\n"],
    }
    for path, versions in broken.items():
        for number, text in enumerate(versions):
            assert text != good[path], (path, number)
            (settings.project_root / path).write_text(text, encoding="utf-8")
            data, issues = ModelInputsAdapter(settings).view()
            assert [issue["path"] for issue in issues] == [path.as_posix()], (path, number)
            assert data["groups"]["A" if path == CATALOGUE else "C"]["columns"] is None, (path, number)
        (settings.project_root / path).write_text(good[path], encoding="utf-8")


def test_each_line_that_stands_in_another_has_a_sentence_of_its_own(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    items = {item["id"]: item for item in _view(empty_quant_ui_settings)["data"]["items"]}
    same = [item for item in items.values() if item["verdict"] == "same"]
    assert same and all(item["textZh"] and item["textEn"] for item in same)
    assert "错开一个月" in items["LWZ:27"]["textZh"] and "次序相同" not in items["LWZ:27"]["textZh"]
    assert "方向相反" in items["GHZ:IPO"]["textZh"] and "不为负" in items["LWZ:5"]["textZh"]
    assert "正好错开一个月" in items["LWZ:18"]["textZh"] and "长度差一个月" in items["LWZ:43"]["textZh"]
    assert "r_250_20" in items["LWZ:41"]["textZh"] and "别的窗口" in items["LWZ:36"]["textZh"]
    assert "单季版本在模型里" in items["GHZ:chato"]["textZh"]
    assert all("过去 750 个交易日里处于低、中、高哪一档" in item["textZh"] for key, item in items.items() if key.startswith("own:market_"))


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
    assert any(entry["words"].startswith("北向") for entry in data["absent"])
    assert items["GHZ:sin"]["titleZh"] == "酒类和博彩股哑变量" and items["GHZ:sin"]["fileName"] == "烟酒股哑变量"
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


def test_the_build_that_counts_is_the_newest_one_whose_checks_passed(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    _company(settings, "r7")
    _gates(settings, f"{COMPANY}/r7", "company_events.parquet",
           coverage={"passed": True, "least": 0.6, "by_year": {"sue": {}, "bp": {}}, "drop_out": {"sue": {"2016": 0.2}}})
    _company(settings, "r8", data=b"eight")
    company = _tables(settings)["company"]
    assert company["path"].endswith("r7") and (company["columns"], company["least"], company["dropped"]) == (2, 0.6, ["sue"])
    for version, passed in (("published_items_v1", True), ("published_items_v2", True), ("published_items_v3", None)):
        folder = settings.runtime_root / "data/u0" / version
        folder.mkdir(parents=True)
        (folder / "size.npy").write_bytes(b"array")
        name = "manifest.json" if passed else "manifest.unchecked.json"
        (folder / name).write_text(json.dumps({"quality_status": "passed", "extra": {"file_sha256": {"size.npy": _sha(b"array")}}}))
        if passed:
            _gates(settings, f"data/u0/{version}", name)
    assert _tables(settings)["published"]["path"].endswith("published_items_v2")


def test_before_the_last_word_the_gates_of_the_notices_can_refuse_and_never_pass(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    folder = settings.runtime_root / "data/u0/notice_index/v1"
    folder.mkdir(parents=True)

    def say(verdict: str) -> dict:
        (folder / "gates.json").write_text(json.dumps({"verdict": verdict, "status": {"1_windows": "PASS", "3_delisted": "FAIL", "2c_vendor": "NOT_RUN"}, "gates": {}}))
        return _tables(settings)["notices"]

    notices = say("BLOCKED")
    assert (notices["state"], notices["failedChecks"], notices["newer"]) == ("blocked", ["2c_vendor", "3_delisted"], "")
    assert say("PASS")["state"] == "awaitingGates"
    say("BLOCKED")
    (folder.with_name("v2")).mkdir()
    newer = _tables(settings)["notices"]
    assert (newer["state"], newer["newer"]) == ("blocked", "building") and newer["path"].endswith("v1")


def test_what_takes_part_today_is_read_from_the_files(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    _project(settings, CATALOGUE, OWN_COLUMNS, LIBRARY)

    def view() -> tuple[dict, dict]:
        data = ModelInputsAdapter(settings).view()[0]
        return data, {item["id"]: item for item in data["items"]}

    data, items = view()
    count = data["count"]
    assert count["designed"] == sum(data["groups"][group]["columns"] for group in data["groups"]) == sum(count[key] for key in ("in", "coverage", "waiting", "out", "unknown"))
    assert (count["in"], count["out"], count["unknown"], count["coverage"]) == (0, 0, 7, 0), "no table is there; the six of the daily panel are unknown"
    assert items["own:value_per_holder"]["now"] == "waiting" and items["own:industry_attention"]["now"] == "unknown"

    holders = settings.runtime_root / HOLDERS
    holders.mkdir(parents=True)
    (holders / "holders.parquet").write_bytes(b"holders")
    evidence = settings.runtime_root / "data/u0/alpha_c37/holder_items_gates.json"
    evidence.parent.mkdir(parents=True)
    said = {"items": {"holders_number_change": {"passed": True}, "value_per_holder": {"passed": False}}, "table": {"sha256": _sha(b"holders")}}
    evidence.write_text(json.dumps(said))
    takes = settings.project_root / TAKES_PART
    takes.write_text(json.dumps({"items": {"industry_attention": {"on": False, "evidence": "u0/x.json"}, "inquiry": {"on": True}, "holders_number_change": {"on": True}}}))
    data, items = view()
    assert [items[f"own:{name}"]["now"] for name in ("holders_number_change", "value_per_holder", "report_earlier")] == ["in", "out", "waiting"]
    assert items["own:industry_attention"]["now"] == "out" and items["own:inquiry"]["now"] == "waiting", "a switch is no passed check"
    evidence.write_text(json.dumps(said | {"table": {"sha256": "of another table"}}))
    assert view()[1]["own:holders_number_change"]["now"] == "waiting"

    _company(settings, "r1")
    _gates(settings, f"{COMPANY}/r1", "company_events.parquet", coverage={"passed": True, "by_year": {"sue": {}}, "drop_out": ["sue"]})
    data, items = view()
    assert items["HQZ:B.2.1.5"]["now"] == "coverage" and items["HQZ:B.2.1.5"]["gone"] == ["sue"]
    assert data["count"]["coverage"] == 1 and data["groups"]["A"]["taking"] == data["groups"]["A"]["columns"] - 1


def test_the_panel_is_checked_only_by_a_certificate_of_the_same_build_and_the_very_file(empty_quant_ui_settings) -> None:
    folder = empty_quant_ui_settings.runtime_root / "data/gold/full_universe_r33"
    folder.mkdir(parents=True)
    (folder / "execution_panel.parquet").write_bytes(b"days")
    certificate, manifest = {"granted": True, "source_commit": "abc"}, {"source_commit": "abc", "file_sha256_16": _sha(b"days")[:16]}

    def panel(certificate_: dict, manifest_: dict) -> dict:
        (folder / "quality_certificate.json").write_text(json.dumps(certificate_))
        (folder / "execution_panel_manifest.json").write_text(json.dumps(manifest_))
        return _tables(empty_quant_ui_settings)["panel"]

    good = panel(certificate, manifest)
    assert (good["state"], good["sameBuild"]) == ("checked", True)
    assert (panel(certificate | {"granted": False}, manifest)["state"], panel(certificate | {"granted": False}, manifest)["unmet"]) == ("failed", "certificate")
    assert panel(certificate, manifest | {"source_commit": "def"})["unmet"] == "build" and panel(certificate, manifest | {"file_sha256_16": "0" * 16})["unmet"] == "hash"
    assert panel(certificate, manifest | {"source_commit": "def"})["state"] == "built"
    assert panel({"granted": True}, {"file_sha256_16": manifest["file_sha256_16"]})["state"] == "built", "two missing builds are not the same build"
    assert panel(certificate, manifest | {"file_sha256_16": "0" * 16})["state"] == "otherVersion"
    assert panel(certificate, {"source_commit": "abc"})["sameBuild"] is False


def _wait(ready) -> None:
    for _ in range(200):
        if ready():
            return
        time.sleep(0.02)
    raise AssertionError("not within four seconds")


def test_large_files_are_read_by_one_worker_and_a_path_is_not_begun_twice(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(model_inputs, "_AT_ONCE", 0)
    monkeypatch.setattr(model_inputs, "_HASHES", {})
    begun, release, threads = [], threading.Event(), set()

    def slow(key) -> None:
        begun.append(key[0].name)
        threads.add(threading.get_ident())
        release.wait(4)
        model_inputs._HASHES[key] = "read"

    monkeypatch.setattr(model_inputs, "_hash_one", slow)
    first, second = tmp_path / "first", tmp_path / "second"
    for number in range(5):
        first.write_bytes(b"x" * (number + 1))  # rewritten while it is being read
        assert model_inputs._digests([first]) is None
        _wait(lambda: begun)
    second.write_bytes(b"y")
    assert model_inputs._digests([second]) is None
    assert begun == ["first"] and len([key for key in model_inputs._READING if key[0] == first]) == 1
    release.set()
    _wait(lambda: not model_inputs._READING)
    assert begun == ["first", "second"] and len(threads) == 1
    assert model_inputs._digests([first]) is None, "the rewritten file is read next"
    _wait(lambda: model_inputs._digests([first]) == ["read"])


@pytest.mark.parametrize("error", [OSError, MemoryError])
def test_a_small_file_that_could_not_be_read_is_tried_again(tmp_path, monkeypatch, error) -> None:
    monkeypatch.setattr(model_inputs, "_HASHES", {})
    path = tmp_path / "file"
    path.write_bytes(b"x")
    real = hashlib.file_digest

    def failing(*_: object) -> None:
        raise error()

    monkeypatch.setattr(model_inputs.hashlib, "file_digest", failing)
    assert model_inputs._digests([path]) == [None] and not model_inputs._HASHES
    monkeypatch.setattr(model_inputs.hashlib, "file_digest", real)
    assert model_inputs._digests([path]) == [_sha(b"x")]


def test_a_large_file_that_cannot_be_read_says_so_and_is_read_again_once_it_changes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(model_inputs, "_AT_ONCE", 0)
    monkeypatch.setattr(model_inputs, "_HASHES", {})
    monkeypatch.setattr(model_inputs, "_FAILED", set())
    path = tmp_path / "file"
    path.write_bytes(b"x")
    real, tried = hashlib.file_digest, []

    def failing(*_: object) -> None:
        tried.append(1)
        raise PermissionError()

    monkeypatch.setattr(model_inputs.hashlib, "file_digest", failing)
    assert model_inputs._digests([path]) is None
    _wait(lambda: model_inputs._digests([path]) == [None])
    assert model_inputs._digests([path]) == [None] and len(tried) == 1
    monkeypatch.setattr(model_inputs.hashlib, "file_digest", real)
    path.write_bytes(b"yz")
    _wait(lambda: model_inputs._digests([path]) == [_sha(b"yz")])


@pytest.mark.parametrize(("windows", "april"), [(("sh_202004", "sz_202504"), True), (("sh_202004", "sz_202507"), False), (("sz_202501",), False)])
def test_the_months_of_the_missing_notices_come_from_the_file(empty_quant_ui_settings, windows, april) -> None:
    folder = empty_quant_ui_settings.runtime_root / "data/u0/notice_index/v2"
    folder.mkdir(parents=True)
    gates = {"1_windows": {"stated": 100, "short_windows": {name: {"short_by": 1} for name in windows}}}
    (folder / "gates.json").write_text(json.dumps({"verdict": "BLOCKED", "gates": gates}))
    said = _tables(empty_quant_ui_settings)["notices"]["notice"]
    assert (said["allApril"], said["shortWindows"]) == (april, len(windows))


def test_the_daily_panel_is_unknown_when_a_condition_fails(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    folder = empty_quant_ui_settings.runtime_root / "data/gold/full_universe_r33"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "execution_panel.parquet").write_bytes(b"days")
    for granted, named, unmet in ((False, _sha(b"days")[:16], "certificate"), (True, "0" * 16, "hash")):
        (folder / "quality_certificate.json").write_text(json.dumps({"granted": granted, "source_commit": "abc"}))
        (folder / "execution_panel_manifest.json").write_text(json.dumps({"source_commit": "abc", "file_sha256_16": named}))
        data = _view(empty_quant_ui_settings)["data"]
        assert data["groups"]["F"]["tables"][0]["unmet"] == unmet
        assert {item["now"] for item in data["items"] if item["group"] == "F" and item["verdict"] == "in"} == {"unknown"}


def test_the_open_checks_of_the_notices_carry_their_figures(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    _project(settings, model_inputs.DESIGN)
    folder = settings.runtime_root / "data/u0/notice_index/v2"
    folder.mkdir(parents=True)
    gates = {"1_windows": {"stated": 100, "short_windows": {"sh_202004": {"short_by": 2}, "sz_202504": {"short_by": 5}}}, "2b_company_months": {"below_documents_held": 1}}
    (folder / "gates.json").write_text(json.dumps({"verdict": "BLOCKED", "status": {"2b_company_months": "FAIL"}, "gates": gates}))
    said = _tables(settings)["notices"]["notice"]
    assert said == {"stated": 100, "notDelivered": 7, "shortWindows": 2, "allApril": True, "belowHeld": True, "samplesPending": True, "deadline": "2027-01-31"}
    (folder / "gates.json").write_text(json.dumps({"verdict": "BLOCKED", "gates": {"1_windows": [], "2b_company_months": None}}))
    said = _tables(settings)["notices"]["notice"]
    assert (said["stated"], said["notDelivered"], said["belowHeld"]) == (None, None, False)


def test_names_and_words_by_which_the_second_list_is_read(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    data = _view(empty_quant_ui_settings)["data"]
    items = {item["id"]: item for item in data["items"]}
    assert (items["GHZ:chatoia"]["code"], items["GHZ:chatoia"]["titleEn"]) == ("chatoia", "Industry-adjusted change in asset turnover (annual)")
    assert (items["LWZ:29"]["code"], items["LWZ:29"]["titleEn"].split()[0]) == ("ear", "Earnings")
    assert all(not item["titleEn"].startswith(f"{item['code']} ") for item in items.values() if item["code"])
    profit, revenue = items["GHZ:sue"], items["LWZ:73"]
    assert profit["titleZh"] == "单季净利润同比增量 ÷ 市值" and profit["formula"].startswith("earnings_change_q_to_me = (NI_0 - NI_4) / ME")
    assert revenue["titleZh"] == "单季营收环比增量 ÷ 市值" and revenue["formula"].startswith("revenue_change_q_to_me = (REV_0 - REV_1) / ME")
    assert (profit["fileName"], revenue["fileName"]) == ("盈利意外/市值", "营收意外/市值")
    said = items["HQZ:B.2.1.5"]["instead"]
    assert profit["titleZh"] in said[0] and revenue["titleZh"] in said[0] and profit["titleEn"] in said[1] and revenue["titleEn"] in said[1]
    assert "盈利惊喜" in items["HQZ:B.2.1.5"]["words"]
    words = " ".join(entry["words"] for entry in data["absent"])
    assert all(word in words for word in ("业绩预告", "业绩快报", "快报", "前十大股东"))
    assert all("没有通过盲读核对" in entry["zh"] for entry in data["absent"] if "业绩预告" in entry["words"] or "前十大股东" in entry["words"])


def test_the_sampled_library_is_not_counted_among_the_passed_tables(empty_quant_ui_settings) -> None:
    data = empty_quant_ui_settings.runtime_root / "data"
    folder = data / "gold/full_universe_r33"
    folder.mkdir(parents=True)
    names = ("scoring_panel.parquet", "factors_alpha101.parquet", "factors_gtja191.parquet")
    for name in names:
        (folder / name).write_bytes(b"x")
    proof = data / "u0/library_cut_days_v1/proof.json"
    proof.parent.mkdir(parents=True)
    proof.write_text(json.dumps({"passed": True, "days": ["d"], "columns": {"a": {}}, "outputs": {name: _sha(b"x") for name in names}}))
    progress = _view(empty_quant_ui_settings)["data"]["progress"]
    assert (progress["ready"], progress["sampled"], progress["open"]) == (0, 1, 7)


def test_the_newest_run_of_the_notice_checks_is_read_alone(empty_quant_ui_settings) -> None:
    folder = empty_quant_ui_settings.runtime_root / "data/u0/notice_index/v2"
    folder.mkdir(parents=True)

    def gates(name: str, failed: str, stated: int, **more: str) -> None:
        (folder / name).write_text(json.dumps({"verdict": "BLOCKED", "status": {failed: "FAIL"}, "gates": {"1_windows": {"stated": stated}}, **more}))

    gates("gates.json", "3_delisted", 1)
    assert _tables(empty_quant_ui_settings)["notices"]["failedChecks"] == ["3_delisted"]
    (folder / "verdict.json").write_text(json.dumps({"verdict": "PASS", "status": {}}))
    gates("gates_zzz.json", "2b_company_months", 2, gated_at="2026-12-31T10:00:00")
    gates("gates_aaa.json", "8_code_names", 3, gated_at="2027-01-01T10:00:00")
    said = _tables(empty_quant_ui_settings)["notices"]
    assert (said["state"], said["failedChecks"], said["notice"]["stated"], said["notice"]["samplesPending"]) == ("blocked", ["8_code_names"], 3, True)
    (folder / "verdict.json").write_text(json.dumps({"verdict": "BLOCKED", "status": {"2c_vendor": "FAIL"}, "gates_file": "gates_aaa.json"}))
    said = _tables(empty_quant_ui_settings)["notices"]
    assert (said["failedChecks"], said["notice"]["stated"], said["notice"]["samplesPending"]) == (["2c_vendor"], 3, False)


def test_columns_whose_files_are_still_being_read_are_counted_apart(empty_quant_ui_settings, monkeypatch) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    monkeypatch.setattr(model_inputs, "_library_state", lambda *_: ("verifying", {}), raising=True)
    data = _view(empty_quant_ui_settings)["data"]
    assert data["count"]["verifying"] == data["groups"]["E"]["columns"] > 0
    assert {item["now"] for item in data["items"] if item["group"] == "E" and item["verdict"] == "in"} <= {"verifying"}


def test_the_list_of_the_largest_holders_is_found_in_english(empty_quant_ui_settings) -> None:
    _project(empty_quant_ui_settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    data = _view(empty_quant_ui_settings)["data"]
    item = next(item for item in data["items"] if item["id"] == "LWZ:90")
    assert "top ten" in item["words"] and any("top ten shareholders" in entry["words"] for entry in data["absent"])


def _switched(settings, **items: dict) -> None:
    (settings.project_root / model_inputs.TAKES_PART).parent.mkdir(parents=True, exist_ok=True)
    (settings.project_root / model_inputs.TAKES_PART).write_text(json.dumps({"items": items}))


def _passed_notices(settings, named: str | None = None) -> None:
    folder = settings.runtime_root / "data/u0/notice_index/v2"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "gates.json").write_text("{}")
    (folder / "verdict.json").write_text(json.dumps({"verdict": "PASS", "gates_sha256": named or _sha(b"{}")}))
    (folder / "notices.parquet").write_bytes(b"n")
    (folder / "notices.manifest.json").write_text(json.dumps({"content_sha256": _sha(b"n")}))


def _own(settings) -> tuple[dict, dict]:
    data = _view(settings)["data"]
    return data, {item["id"].removeprefix("own:"): item for item in data["items"] if item["list"] == "own"}


def test_a_notice_item_goes_in_only_switched_on_with_its_evidence_over_a_passed_table(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    _project(settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    _passed_notices(settings)
    (settings.runtime_root / "data/u0/proof_of_item.json").write_text("{}")
    for switch, evidence, said in ((True, "u0/proof_of_item.json", "in"), (False, None, "waiting"), (True, None, "waiting"),
                                   (True, "u0/none.json", "waiting"), (False, "u0/proof_of_item.json", "out")):
        _switched(settings, inquiry={"on": switch, "evidence": evidence, "why": "原因"})
        item = _own(settings)[1]["inquiry"]
        assert (item["now"], item["whyZh"]) == (said, "原因" if said == "out" else ""), (switch, evidence)


def test_the_four_notice_items_out_leave_nothing_waiting_and_carry_their_reason(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    _project(settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    notes = json.loads(model_inputs.NOTES.read_text(encoding="utf-8"))
    why = next(iter(notes["why"]))
    _switched(settings, **{name: {"on": False, "why": why, "evidence": "u0/notice_index/v2/vendor_check.json"} for name in model_inputs._NOTICE_ITEMS})
    data, items = _own(settings)
    assert {(items[name]["now"], items[name]["whyZh"], items[name]["whyEn"]) for name in model_inputs._NOTICE_ITEMS} == {("out", *notes["why"][why])}
    progress = data["progress"]
    assert (progress["noticeItems"], progress["noticeOut"]) == (0, 4)


def test_every_reason_of_an_item_that_is_out_has_plain_words_without_a_study_number() -> None:
    said = json.loads((ROOT / model_inputs.TAKES_PART).read_text(encoding="utf-8"))["items"]
    plain = json.loads(model_inputs.NOTES.read_text(encoding="utf-8"))["why"]
    for name, one in said.items():
        if one["on"] is False and one["evidence"]:
            assert one["why"] in plain, name
    assert not re.search(r"[A-Z]+_C\d+", json.dumps(list(plain.values()), ensure_ascii=False))


def test_the_switch_decides_for_a_holder_item_too(empty_quant_ui_settings) -> None:
    settings = empty_quant_ui_settings
    _project(settings, CATALOGUE, OWN_COLUMNS, LIBRARY)
    table = settings.runtime_root / "data/u0/fundamentals/holders_v5/holders.parquet"
    table.parent.mkdir(parents=True)
    table.write_bytes(b"h")
    evidence = settings.runtime_root / "data/u0/alpha_c37/holder_items_gates.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text(json.dumps({"table": {"sha256": _sha(b"h")}, "items": {"report_earlier": {"passed": True}}}))
    for one, said in (({"on": True}, "in"), ({"on": False, "evidence": None}, "waiting"), ({"on": False, "evidence": "u0/x.json"}, "out")):
        _switched(settings, report_earlier=one)
        assert _own(settings)[1]["report_earlier"]["now"] == said, one


def test_an_array_that_cannot_be_read_does_not_bring_back_the_older_build() -> None:
    states = {"v2": "cannotRead", "v1": "checked"}
    chosen = model_inputs._chosen([Path("v2"), Path("v1")], lambda folder: (states[folder.name], {}))
    assert chosen[:2] == (Path("v2"), "cannotRead")


def test_a_half_written_run_of_the_checks_makes_the_notices_unknown(empty_quant_ui_settings) -> None:
    _passed_notices(empty_quant_ui_settings)
    assert _tables(empty_quant_ui_settings)["notices"]["state"] == "noticesPass"
    (empty_quant_ui_settings.runtime_root / "data/u0/notice_index/v2/gates_abc.json").write_text('{"verdict": "BLO')
    assert _tables(empty_quant_ui_settings)["notices"]["state"] == "unreadable"


def test_a_verdict_about_other_gates_of_the_same_name_does_not_pass(empty_quant_ui_settings) -> None:
    _passed_notices(empty_quant_ui_settings, named="0" * 64)
    assert _tables(empty_quant_ui_settings)["notices"]["state"] == "otherVersion"


def test_the_panel_without_a_whole_manifest_says_so(empty_quant_ui_settings) -> None:
    folder = empty_quant_ui_settings.runtime_root / "data/gold/full_universe_r33"
    folder.mkdir(parents=True)
    (folder / "execution_panel.parquet").write_bytes(b"days")
    (folder / "quality_certificate.json").write_text(json.dumps({"granted": True, "source_commit": "abc"}))
    for manifest in (None, '{"source_commit": "ab', '{"source_commit": "abc"}'):
        if manifest is not None:
            (folder / "execution_panel_manifest.json").write_text(manifest)
        assert _tables(empty_quant_ui_settings)["panel"]["unmet"] == "manifest", manifest
