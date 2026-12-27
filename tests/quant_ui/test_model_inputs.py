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


COMPANY, MINUTE = "data/u0/fundamentals/company_items_v1", "data/u0/minute_1m/v1"
HOLDERS, FLOWS, PUBLISHED = "data/u0/fundamentals/holders_v5", "data/u0/flows/v1", "data/u0/published_items_v1"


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
    manifest = {"quality_status": "unknown", "extra": {"file_sha256": {"size.npy": "a", "turn.npy": "b"}}}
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


def test_the_panel_needs_its_certificate(empty_quant_ui_settings) -> None:
    folder = empty_quant_ui_settings.runtime_root / "data/gold/full_universe_r33"
    folder.mkdir(parents=True)
    for name in ("scoring_panel.parquet", "factors_alpha101.parquet", "factors_gtja191.parquet", "execution_panel.parquet"):
        (folder / name).write_bytes(b"x")
    states = lambda: {_tables(empty_quant_ui_settings)[name]["state"] for name in ("library", "panel")}  # noqa: E731
    assert states() == {"built"}
    (folder / "quality_certificate.json").write_text(json.dumps({"granted": True}))
    assert states() == {"checked"}
    (folder / "quality_certificate.json").write_text(json.dumps({"granted": False}))
    assert states() == {"failed"}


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
    assert data["absent"][0]["words"].startswith("北向")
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
