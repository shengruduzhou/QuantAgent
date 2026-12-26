"""The sources view: every figure comes from a manifest or a check file, and what cannot be read is never "passed"."""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
import re

import pytest

from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from services.quant_api.language import translate
from services.quant_api.services.data_sources import SOURCES, DataSourcesService
from tests.quant_ui.test_api import request
from tests.quant_ui.test_language import HAN, _strings

ROOT = Path(__file__).resolve().parents[2]
CONFIGURED = json.loads((ROOT / SOURCES).read_text(encoding="utf-8"))["sources"]
#: What a text may hold in digits: days, years and months, clock times, codes and names. Anything else is a figure that somebody typed.
NAMES = r"\d{4}-\d\d-\d\d|20\d\d|\d+ 月|\d{1,2}:\d\d|\d{6}\.(?:SH|SZ|BJ)|\br\d\d|(?:中证|上证|沪深)\d+|第 \d 节|zsm2245|1min|\{\d[^}]*\}"
MANIFEST = {"row_count": 1200, "symbols": ["600519.SH", "000001.SZ"], "start_date": "2012-01-04", "end_date": "2025-08-29 00:00:00",
            "fetch_time": "2026-12-25T18:50:57Z", "content_hashes": {"/elsewhere/table.parquet": "aaa"}, "pit_violation_count": 0}


@pytest.fixture
def shown(empty_quant_ui_settings):
    """What the page gets for one source whose files are given by their place under runtime/."""
    settings = empty_quant_ui_settings
    service = DataSourcesService(settings)
    clock = itertools.count(1_798_000_000_000_000_000, 1_000_000_000)  # the disk's own clock is too coarse for two writes in a row

    def view(files: dict[str, object], **source):
        for name, content in files.items():
            path = settings.runtime_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
            os.utime(path, ns=(written := next(clock), written))
        configured = {"id": "x", "label": "X", "folder": "data/x", "tables": [{"table": "table.parquet", "manifest": "manifest.json"}],
                      "check_file": "checks.json", "checks": [], "used_by": [], **source}
        (settings.project_root / "configs").mkdir(exist_ok=True)
        (settings.project_root / SOURCES).write_text(json.dumps({"returns_until": {"file": "data/x/manifest.json", "at": ["last"]}, "sources": [configured]}))
        return service.view()["sources"][0]
    return view


def test_the_figures_are_those_of_the_manifest_and_the_check_file(shown) -> None:
    source = shown({"data/x/table.parquet": "", "data/x/manifest.json": MANIFEST, "data/x/checks.json": {"passed": True, "share": {"2016": .991, "2017": .984}}},
                   checks=[{"label": "够全", "at": ["passed"], "figure": "最低的一年 {0:.1%}", "values": [["share", "*"]], "take": "min"},
                           {"label": "没有早于公布", "file": "manifest.json", "at": ["pit_violation_count"], "passes": 0}])
    assert {field: source[field] for field in ("rows", "stocks", "dateStart", "dateEnd", "result")} == {
        "rows": 1200, "stocks": 2, "dateStart": "2012-01-04", "dateEnd": "2025-08-29", "result": "passed"}
    assert [(check["state"], check["figure"]) for check in source["checks"]] == [("passed", "最低的一年 98.4%"), ("passed", None)]
    table = source["tables"][0]
    assert (table["builtAt"], table["fingerprint"], table["tablePath"], table["manifestPath"], source["checksPaths"]) == (
        "2026-12-25T18:50:57Z", "aaa", "runtime/data/x/table.parquet", "runtime/data/x/manifest.json", ["runtime/data/x/checks.json", "runtime/data/x/manifest.json"])
    changed = shown({"data/x/manifest.json": {**MANIFEST, "row_count": 13, "pit_violation_count": 2}},
                    checks=[{"label": "没有早于公布", "file": "manifest.json", "at": ["pit_violation_count"], "passes": 0}])
    assert (changed["rows"], changed["result"], changed["checksPaths"]) == (13, "failed", ["runtime/data/x/manifest.json"])  # a file that changed is read again


def test_what_cannot_be_read_is_unknown_and_never_passed(shown) -> None:
    checks = [{"label": "够全", "at": ["gates", "complete", "passed"], "figure": "{0:,} 行", "values": [["gates", "complete", "rows"]]}]
    gone = shown({}, checks=checks)
    assert gone["result"] == "missing" and gone["checks"][0] == {"label": "够全", "state": "unknown", "except": [], "figure": None, "minor": False}
    assert {gone[field] for field in ("rows", "stocks", "dateStart", "dateEnd")} == {None}
    here = {"data/x/table.parquet": "", "data/x/manifest.json": MANIFEST}
    for content in ("", '{"gates": {"comp', {}, {"gates": {"complete": {}}}, {"gates": {"complete": {"passed": "PERHAPS"}}}, {"gates": {"complete": {"passed": 1}}}, {"gates": []}):
        assert shown({**here, "data/x/checks.json": content}, checks=checks)["result"] == "unknown", content
    known = {"label": "行数", "file": "manifest.json", "at": ["pit_violation_count"], "passes": 0}
    assert shown({**here, "data/x/checks.json": {}}, checks=[*checks, known])["result"] == "limited"  # one passed, one unknown
    assert shown({}, checks=[{**known, "at": ["nowhere"]}])["checks"][0]["state"] == "unknown"  # not "nothing is wrong"
    assert shown({}, checks=[])["result"] == "unchecked"


@pytest.mark.parametrize(("verdicts", "state", "apart"), [
    ({"2016": "FAIL", "2017": "PASS", "2018": "PASS"}, "limited", [{"state": "failed", "of": ["2016"]}]),
    ({"2016": "FAIL", "2017": "NOT COMPARED", "2018": "PASS", "2019": None}, "limited",
     [{"state": "failed", "of": ["2016"]}, {"state": "unchecked", "of": ["2017"]}, {"state": "unknown", "of": ["2019"]}]),
    ({"2016": "PASS", "2017": "PASS"}, "passed", []), ({"2016": "FAIL", "2017": "FAIL"}, "failed", []), ({}, "unknown", []),
])
def test_a_check_of_every_year_names_the_years_that_did_not_pass(shown, verdicts, state, apart) -> None:
    source = shown({"data/x/table.parquet": "", "data/x/manifest.json": MANIFEST, "data/x/checks.json": {"years": {year: {"titles": word} for year, word in verdicts.items()}}},
                   checks=[{"label": "标题齐全", "at": ["years", "*", "titles"]}])
    assert (source["checks"][0]["state"], source["checks"][0]["except"], source["result"]) == (state, apart, state)


def test_a_failed_check_fails_the_source_unless_it_only_limits_it(shown) -> None:
    files = {"data/x/table.parquet": "", "data/x/manifest.json": MANIFEST, "data/x/checks.json": {"a": True, "b": "False"}}
    first, second = {"label": "甲", "at": ["a"]}, {"label": "乙", "at": ["b"]}
    assert shown(files, checks=[first, second])["result"] == "failed"
    limited = shown(files, checks=[first, {**second, "minor": True}])
    assert (limited["result"], limited["checks"][1]["state"]) == ("limited", "failed")  # the check itself still says that it failed


def test_a_check_of_another_version_says_nothing_about_this_table(shown) -> None:
    files = {"data/x/table.parquet": "", "data/x/manifest.json": MANIFEST}
    tables = [{"table": "table.parquet", "manifest": "manifest.json", "checked": ["tables", "table"]}]
    checks = [{"label": "够全", "at": ["passed"]}]
    same = shown({**files, "data/x/checks.json": {"passed": True, "tables": {"table": "aaa"}}}, tables=tables, checks=checks)
    assert (same["result"], same["otherVersion"]) == ("passed", False)
    for named in ({"table": "bbb"}, {}):
        other = shown({**files, "data/x/checks.json": {"passed": True, "tables": named}}, tables=tables, checks=checks)
        assert (other["result"], other["otherVersion"]) == ("unknown", True)


def test_the_newest_finished_folder_is_found(shown) -> None:
    folder = "data/panel/{date}/v{n}"
    files = {f"data/panel/{name}/{file}": content for name in ("2026-12-22/v9", "2026-12-22/v10", "2026-12-25/v1", "2026-12-25_draft/v3")
             for file, content in (("table.parquet", ""), ("manifest.json", {**MANIFEST, "row_count": len(name)}))}
    assert shown(files, folder=folder)["tables"][0]["tablePath"] == "runtime/data/panel/2026-12-25/v1/table.parquet"
    being_written = {"data/panel/2026-12-26/v1/table.parquet": "", "data/panel/2026-12-25/v2/table.parquet": ""}
    assert shown(being_written, folder=folder)["tables"][0]["tablePath"] == "runtime/data/panel/2026-12-25/v1/table.parquet"
    second = {f"data/panel/{name}/{file}": content for name in ("20261225/v2", "20261225b/v1") for file, content in (("table.parquet", ""), ("manifest.json", MANIFEST))}
    assert shown(second, folder=folder)["tables"][0]["tablePath"] == "runtime/data/panel/20261225b/v1/table.parquet"
    ten = shown({f"data/pages/v{number}/manifest.json": MANIFEST for number in (9, 10)}, folder="data/pages/v{n}")
    assert ten["tables"][0]["tablePath"] == "runtime/data/pages/v10/table.parquet"
    none = shown({}, folder="data/nowhere/{date}")
    assert (none["result"], none["tables"][0]["tablePath"]) == ("missing", "runtime/data/nowhere/{date}/table.parquet")


def test_one_folder_a_day_counts_together_and_a_day_nobody_compared_is_named(shown) -> None:
    days = ("2026-12-22", "2026-12-23", "2026-12-24")
    files = {f"data/closes/{day}/{file}": content for day in days for file, content in (
        ("bars.parquet", ""), ("manifest.json", {"session": day, "generated_at": f"{day}T15:31:06+00:00", "files": {"bars.parquet": {"rows": 5000, "sha256": day}}}))}
    ledger = [{"session": "2026-12-23", "passed": False}, {"session": "2026-12-24", "passed": True, "differ": 2}, {"session": "2026-12-23", "passed": True}]
    source = shown({**files, "data/ledger.jsonl": "".join(f"{json.dumps(line)}\n" for line in ledger)}, folder="data/closes/{date}", every_folder=True,
                   tables=[{"table": "bars.parquet", "manifest": "manifest.json"}], check_file="data/ledger.jsonl",
                   checks=[{"label": "都比对过", "at": ["*", "passed"], "every_folder": True}, {"label": "相同", "at": ["*", "passed"]},
                           {"label": "名单相同", "at": ["*", "differ"], "passes": 0, "where_given": True, "figure": "最多 {0:,} 只", "values": [["*", "differ"]], "take": "max"}])
    assert {field: source[field] for field in ("rows", "days", "dateStart", "dateEnd")} == {"rows": 15000, "days": 3, "dateStart": "2026-12-22", "dateEnd": "2026-12-24"}
    assert (source["tables"][0]["fingerprint"], source["tables"][0]["builtAt"]) == ("2026-12-24", "2026-12-24T15:31:06+00:00")
    assert [(check["state"], check["except"], check["figure"]) for check in source["checks"]] == [
        ("limited", [{"state": "unchecked", "of": ["2026-12-22"]}], None), ("passed", [], None), ("failed", [], "最多 2 只")]


def test_rows_that_stand_in_another_table_too_are_not_counted_twice(shown) -> None:
    files = {f"data/x/{name}.json": {**MANIFEST, "row_count": rows} for name, rows in (("panel", 1200), ("train", 900), ("events", 50))}
    tables = [{"label": name, "table": f"{name}.parquet", "manifest": f"{name}.json"} for name in ("panel", "train", "events")]
    tables[1]["subset"] = True
    source = shown({**files, **{f"data/x/{name}.parquet": "" for name in ("panel", "train", "events")}}, tables=tables)
    assert source["rows"] == 1250 and [(table["rows"], table["counted"]) for table in source["tables"]] == [(1200, True), (900, False), (50, True)]
    (missing := {**files["data/x/events.json"]}).pop("row_count")
    assert shown({"data/x/events.json": missing}, tables=tables)["rows"] is None  # a sum without one of its parts is not a sum


def test_nothing_outside_the_data_folder_is_read(shown, empty_quant_ui_settings) -> None:
    runtime = empty_quant_ui_settings.runtime_root
    secret = {"paper/fresh_blind/manifest.json": MANIFEST, "archives/x/manifest.json": MANIFEST}
    checks = [{"label": "够全", "at": ["pit_violation_count"], "passes": 0}]
    for folder in ("paper/fresh_blind", "archives/x", "data/../archives/x", "data/../paper/fresh_blind"):
        source = shown({**secret, f"{folder}/table.parquet": ""}, folder=folder, check_file="manifest.json", checks=checks)
        assert (source["result"], source["rows"], source["checks"][0]["state"]) == ("missing", None, "unknown"), folder
    (runtime / "data").mkdir(exist_ok=True)
    (runtime / "data/2026-12-26").symlink_to(runtime / "archives/x")
    for folder in ("data/2026-12-26", "data/{date}"):
        source = shown({}, folder=folder, check_file="manifest.json", checks=checks)
        assert (source["result"], source["rows"], source["checks"][0]["state"]) == ("missing", None, "unknown"), folder


def test_the_configuration_holds_words_and_no_figures() -> None:
    texts = [text for text in _strings(CONFIGURED)]
    assert len(texts) > 200 and [text for text in texts if re.search(r"\d", re.sub(NAMES, "", text))] == []
    for source in CONFIGURED:
        assert set(source) - {"terms", "check_file", "commands", "every_folder"} == {
            "id", "subject", "label", "row", "holds", "supplier", "limits", "used_by", "renewal", "folder", "tables", "checks"}, source["id"]
        assert 0 < len(source["limits"]) <= 5 and all(limit.endswith("。") and len(limit) < 60 for limit in source["limits"]), source["id"]
        assert all(("figure" in check) == ("values" in check) for check in source["checks"]), source["id"]
        assert len(source["tables"]) == 1 or all("label" in table for table in source["tables"]), source["id"]
        places = [source["folder"], source.get("check_file", "data/"), *(check["file"] for check in source["checks"] if "file" in check), *(name for table in source["tables"] for name in (table["table"], table["manifest"]))]
        assert places[0].startswith("data/") and all(".." not in place and place.startswith("data/") >= ("/" in place) for place in places), source["id"]
        for command in source.get("commands", []):
            assert (ROOT / command.split()[0]).is_file(), command
    subjects = [source["subject"] for source in CONFIGURED]
    assert subjects == sorted(subjects, key=subjects.index) and len({source["id"] for source in CONFIGURED}) == len(CONFIGURED)


def test_every_source_is_in_the_documents_and_every_question_in_the_register() -> None:
    documents, questions = (ROOT / "docs/DATA.md").read_text(encoding="utf-8"), json.loads((ROOT / "configs/register.json").read_text(encoding="utf-8"))["questions"]
    known = {question["id"] for question in questions}
    for source in CONFIGURED:
        assert set(source["used_by"]) <= known, source["id"]
        # A version the documents no longer name must not stay on the page.
        assert re.split(r"[/_]?\{", source["folder"])[0].split("/")[-1] in documents, source["folder"]


def test_every_word_has_an_english_version_with_the_same_days_and_codes() -> None:
    texts = [*(text for text in _strings(CONFIGURED) if "{" not in text), *(check["figure"].format(3, 7, 9) for source in CONFIGURED for check in source["checks"] if "figure" in check)]
    assert [text for text in texts if HAN.search(translate(text))] == []
    exact = r"\d{4}-\d\d-\d\d|\d{6}\.(?:SH|SZ)|\d{1,2}:\d\d"
    assert [text for text in texts if sorted(re.findall(exact, text)) != sorted(re.findall(exact, translate(text)))] == []


def test_the_whole_answer_is_english_on_request_and_claims_nothing_without_the_files(tmp_path) -> None:
    app = create_app(ApiSettings(project_root=ROOT, runtime_root=tmp_path, cache_root=tmp_path / "cache", jobs_root=tmp_path / "jobs"))
    answer = request(app, "GET", "/api/data/sources", headers={"Accept-Language": "en"}).json()["data"]
    assert _strings(answer) == [] and [source["id"] for source in answer["sources"]] == [source["id"] for source in CONFIGURED]
    assert {source["result"] for source in answer["sources"]} == {"missing"} and answer["returnsUntil"] is None
    assert {check["state"] for source in answer["sources"] for check in source["checks"]} == {"unknown"}
    commands = [command for source in answer["sources"] for command in source["commands"]]
    assert commands and all(command.startswith(f"cd {ROOT} && ") and "{" not in command for command in commands)


def test_a_configuration_that_cannot_be_read_is_not_an_empty_list(empty_quant_ui_settings) -> None:
    assert DataSourcesService(empty_quant_ui_settings).view()["sources"] is None


@pytest.mark.skipif(os.environ.get("QUANTAGENT_TEST_USE_REAL_RUNTIME") != "1", reason="reads the real manifests")
def test_every_configured_place_exists_in_the_real_files() -> None:
    settings = ApiSettings(project_root=ROOT, runtime_root=Path(os.environ.get("QUANTAGENT_HOME", ROOT / "runtime")))
    answer = DataSourcesService(settings).view()
    sources = {source["id"]: source for source in answer["sources"]}
    assert [name for name, source in sources.items() if source["result"] in {"missing", "unknown"} or source["otherVersion"]] == []
    for name, source in sources.items():
        for check, words in zip(source["checks"], next(row for row in CONFIGURED if row["id"] == name)["checks"]):
            assert check["state"] != "unknown", (name, check["label"])
            # Where nothing went wrong there is no worst day to name.
            nothing_wrong = check["state"] == "passed" and words.get("take") == "max"
            assert nothing_wrong or (check["figure"] is not None) == ("figure" in words), (name, check["label"])
    assert answer["returnsUntil"] < answer["blindFrom"]
    assert all(source["dateEnd"] <= answer["returnsUntil"] for source in sources.values() if source["renewal"] == "已经完成，不再改动" and source["dateEnd"] and source["id"] != "research-panel")
