"""The sources view: every figure comes from a manifest or a check file, and a state is never better than what was measured."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import re
import shutil

import polars as pl
import pytest

from quantagent.data.ashare.eod_reconcile import RULE_ID, judge
from quantagent.data.ashare.symbols import ALL_BOARDS
from services.quant_api.adapters.trading_calendar import TRADING_CALENDAR
from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from services.quant_api.language import translate
from services.quant_api.services import data_sources, schedule
from services.quant_api.services.chart_formulas import ChartFormulas
from services.quant_api.services.data_sources import CHINA, SOURCES, DataSourcesService
from tests.quant_ui.test_api import request
from tests.quant_ui.test_language import HAN, _strings

ROOT = Path(__file__).resolve().parents[2]
CONFIGURED = {source["id"]: source for source in json.loads((ROOT / SOURCES).read_text(encoding="utf-8"))["sources"]}
#: What a text may hold in digits: days, years and months, clock times, codes and names. Anything else is a figure that somebody typed.
NAMES = r"\d{4}-\d\d-\d\d|20\d\d|\d+ 月(?: \d+ 日)?|\d{1,2}:\d\d|\d{1,2} 点|\d{6}\.(?:SH|SZ|BJ)|\b000985\b|\br\d\d|(?:中证|上证|沪深)\d+|第 \d 节|zsm2245|1min|Apache-2\.0|\{(?:\d|parts)[^}]*\}"
MANIFEST = {"row_count": 1200, "symbols": ["600519.SH", "000001.SZ"], "start_date": "2012-01-04", "end_date": "2025-08-29 00:00:00",
            "fetch_time": "2026-12-25T18:50:57Z", "content_hashes": {"/elsewhere/table.parquet": "aaa"}, "pit_violation_count": 0}
#: A table with its manifest, and a check file that names the table it was made on.
TABLE = {"data/x/table.parquet": "", "data/x/manifest.json": MANIFEST}
NAMED = {"table_sha256": "aaa"}
CHECK = {"label": "够全", "at": ["passed"]}
YEARS = {"label": "标题齐全", "at": ["years", "*"], "by": "year"}


@pytest.fixture
def shown(empty_quant_ui_settings):
    """What the page gets for one source whose files are given by their place under runtime/; None takes a file away."""
    settings = empty_quant_ui_settings
    service = DataSourcesService(settings)
    clock = itertools.count(1_798_000_000_000_000_000, 1_000_000_000)  # the disk's own clock is too coarse for two writes in a row

    def view(files: dict[str, object], now: datetime | None = None, **source):
        for name, content in files.items():
            path = settings.runtime_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if content is None:
                path.unlink()
                continue
            path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
            os.utime(path, ns=(written := next(clock), written))
        configured = {"id": "x", "label": "X", "folder": "data/x", "tables": [{"table": "table.parquet", "manifest": "manifest.json", "checked": {"at": ["table_sha256"]}}],
                      "check_file": "checks.json", "checks": [], "used_by": [], **source}
        (settings.project_root / "configs").mkdir(exist_ok=True)
        (settings.project_root / SOURCES).write_text(json.dumps({"returns_until": {"file": "data/x/manifest.json", "at": ["last"]}, "sources": [configured]}))
        return service.view(now)["sources"][0]
    return view


@pytest.fixture
def calendar(empty_quant_ui_settings) -> list[str]:
    """The weekdays from December 2026 on, without New Year's Day."""
    days = [day for day in (date(2026, 12, 1) + timedelta(days=n) for n in range(120)) if day.weekday() < 5 and day != date(2027, 1, 1)]
    path = empty_quant_ui_settings.runtime_root / TRADING_CALENDAR
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"trade_date": days}).write_parquet(path)
    return [day.isoformat() for day in days]


def test_the_figures_are_those_of_the_manifest_and_the_check_file(shown) -> None:
    source = shown({**TABLE, "data/x/checks.json": {**NAMED, "passed": True, "share": {"2016": .991, "2017": .984}}},
                   checks=[{**CHECK, "figure": "最低的一年 {0:.1%}", "values": [["share", "*"]], "take": "min"},
                           {"label": "没有早于公布", "file": "manifest.json", "at": ["pit_violation_count"], "passes": 0}])
    assert {field: source[field] for field in ("rows", "stocks", "dateStart", "dateEnd", "result", "problem")} == {
        "rows": 1200, "stocks": 2, "dateStart": "2012-01-04", "dateEnd": "2025-08-29", "result": "passed", "problem": None}
    assert [(check["state"], check["figure"]) for check in source["checks"]] == [("passed", "最低的一年 98.4%"), ("passed", None)]
    table = source["tables"][0]
    assert (table["builtAt"], table["sha256"], table["tablePath"], table["manifestPath"], source["checksPaths"]) == (
        "2026-12-25T18:50:57Z", "aaa", "runtime/data/x/table.parquet", "runtime/data/x/manifest.json", ["runtime/data/x/checks.json", "runtime/data/x/manifest.json"])
    changed = shown({"data/x/manifest.json": {**MANIFEST, "row_count": 13, "pit_violation_count": 2}},
                    checks=[{"label": "没有早于公布", "file": "manifest.json", "at": ["pit_violation_count"], "passes": 0}])
    assert (changed["rows"], changed["result"], changed["checksPaths"]) == (13, "failed", ["runtime/data/x/manifest.json"])  # a file that changed is read again


@pytest.mark.parametrize(("word", "state"), [
    (True, "passed"), ("True", "passed"), ("PASS", "passed"), ("COMPLETE", "passed"),
    (False, "failed"), ("False", "failed"), ("FAIL", "failed"), ("INCOMPLETE", "failed"),
    *((word, "unmeasured") for word in ("NOT_RUN", "NOT COMPARED", "PERHAPS", "pass", "", None, 1, 0, 1.0, [], [True], {}, {"passed": True}))])
def test_only_a_known_word_is_a_result(shown, word, state) -> None:
    source = shown({**TABLE, "data/x/checks.json": {**NAMED, "passed": word}}, checks=[{**CHECK, "figure": "一共 {parts} 条"}])
    assert (source["checks"][0]["state"], source["result"]) == (state, state)
    assert (source["checks"][0]["figure"] is None) == (state == "unmeasured")  # a figure beside "not measured" would look like a measurement


EARLY = {"label": "没有早于公布", "file": "manifest.json", "at": ["pit_violation_count"], "passes": 0, "unmade": "从来没有数过"}


@pytest.mark.parametrize(("written", "count", "state"), [
    ("2026-12-22T11:08:34Z", 0, "unmeasured"), ("2026-12-22T18:12:14Z", 0, "unmeasured"), ("2026-12-22T18:12:15Z", 0, "passed"), ("2026-12-23T03:12:15+09:00", 0, "passed"),
    ("2026-12-25T18:50:57Z", None, "unmeasured"), (None, 0, "unmeasured"), ("2026-12-25T18:50:57", 0, "unmeasured"),
    ("2026-12-22T11:08:34Z", 3, "failed"), (None, 3, "failed"),
])
def test_a_zero_that_a_manifest_got_because_nobody_counted_is_no_measurement(shown, written, count, state) -> None:
    """Until commit 8ff847f8 the writer of the manifests put 0 where its caller had not counted; since then it says null.
    Two tables were green because of it. Any other number was counted, and a failure stays one."""
    source = shown({**TABLE, "data/x/manifest.json": {**MANIFEST, "fetch_time": written, "pit_violation_count": count}}, checks=[EARLY])
    assert (source["result"], source["checks"][0]["state"], source["checks"][0]["unmade"]) == (state, state, "从来没有数过" if state == "unmeasured" else None)
    assert shown({"data/x/manifest.json": "{"}, checks=[EARLY])["checks"][0]["unmade"] is None  # of a manifest that cannot be read nobody knows it


def test_the_writer_of_the_manifests_puts_no_zero_where_nobody_counted(tmp_path, shown) -> None:
    from quantagent.data.manifest import build_manifest_for_frame

    (table := tmp_path / "table.parquet").write_bytes(b"")
    for count, state in ((None, "unmeasured"), (0, "passed"), (2, "failed")):
        manifest = build_manifest_for_frame(dataset_name="x", vendor="x", frame=pl.DataFrame({"symbol": ["600519.SH"]}).to_pandas(), output_paths=[table], pit_violation_count=count)
        assert shown({**TABLE, "data/x/manifest.json": Path(manifest.write(tmp_path / f"{count}.json")).read_text(encoding="utf-8")}, checks=[EARLY])["checks"][0]["state"] == state


def test_that_nothing_differs_says_nothing_where_nothing_was_compared(shown) -> None:
    check = {"label": "重建后相同", "at": ["cuts", "*", "differences"], "passes": 0, "needs": {"at": ["cuts", "*", "rows"]}, "figure": "不同 {0:,} 处", "values": [["differences"]]}
    held = lambda *rows, wrong=0: {**NAMED, "differences": wrong, "cuts": {f"cut {n}": {"rows": count, "differences": wrong} for n, count in enumerate(rows)}}  # noqa: E731
    assert [shown({**TABLE, "data/x/checks.json": held(*rows, wrong=wrong)}, checks=[check])["result"] for rows, wrong in (((9, 5), 0), ((9, 0), 0), ((9, None), 0), ((), 0), ((9, 0), 1))] == [
        "passed", "unmeasured", "unmeasured", "unmeasured", "failed"]
    # Every check of the list that asks for "nothing" has to say how much was looked at. A count of early rows is asked of its manifest.
    for name, source in CONFIGURED.items():
        for told in source["checks"]:
            if told.get("passes") in (0, []) and told["passes"] is not False and told["at"] != ["pit_violation_count"]:
                assert {"needs", "compared"} & set(told), (name, told["label"])
            assert (told["at"] == ["pit_violation_count"]) == ("unmade" in told), (name, told["label"])


def test_nothing_measured_is_never_passed(shown) -> None:
    checks = [{"label": "够全", "at": ["gates", "complete", "passed"], "figure": "{0:,} 行", "values": [["gates", "complete", "rows"]]}]
    gone = shown({}, checks=checks)
    assert (gone["result"], gone["problem"]) == ("unmeasured", "missing")
    assert gone["checks"][0] == {"label": "够全", "state": "unmeasured", "by": None, "parts": 1, "apart": [], "figure": None, "inPart": False, "reached": None, "unnamed": False, "unmade": None, "minor": None}
    assert {gone[field] for field in ("rows", "stocks", "dateStart", "dateEnd")} == {None}
    for content in ("", '{"gates": {"comp', {}, {"gates": {"complete": {}}}, {"gates": []}, "[1, 2]", "null"):
        assert shown({**TABLE, "data/x/checks.json": content}, checks=checks)["result"] == "unmeasured", content
    assert shown({"data/x/checks.json": NAMED}, checks=[YEARS])["checks"][0]["state"] == "unmeasured"  # no year at all is not "every year"
    assert shown({}, checks=[])["result"] == "unmeasured"
    known = {"label": "行数", "file": "manifest.json", "at": ["pit_violation_count"], "passes": 0}
    assert shown({}, checks=[*checks, known])["result"] == "limited"  # one passed, one was not made
    assert shown({}, checks=[{**known, "at": ["nowhere"]}])["checks"][0]["state"] == "unmeasured"  # not "nothing is wrong"


@pytest.mark.parametrize(("verdicts", "state", "apart"), [
    ({"2016": "FAIL", "2017": "PASS", "2018": "PASS"}, "limited", [("failed", 1, [["2016", "2016"]])]),
    ({"2016": "FAIL", "2017": "NOT COMPARED", "2018": "NOT COMPARED", "2019": "PASS", "2020": None, "2021": "FAIL"}, "limited",
     [("failed", 2, [["2016", "2016"], ["2021", "2021"]]), ("unmeasured", 3, [["2017", "2018"], ["2020", "2020"]])]),
    ({"2016": "PASS", "2017": "PASS"}, "passed", []),
    ({"2016": "FAIL", "2017": "FAIL"}, "failed", [("failed", 2, [["2016", "2017"]])]),
    ({"2016": "FAIL", "2017": None}, "failed", [("failed", 1, [["2016", "2016"]]), ("unmeasured", 1, [["2017", "2017"]])]),
    ({"2016": "NOT COMPARED", "2017": None}, "unmeasured", [("unmeasured", 2, [["2016", "2017"]])]),
    ({}, "unmeasured", []),
])
def test_a_check_of_every_year_names_the_years_that_failed_and_those_nobody_compared(shown, verdicts, state, apart) -> None:
    source = shown({**TABLE, "data/x/checks.json": {**NAMED, "years": verdicts}}, checks=[YEARS])
    check = source["checks"][0]
    assert (check["state"], source["result"], check["parts"], [(row["state"], row["count"], row["runs"]) for row in check["apart"]]) == (state, state, len(verdicts), apart)
    # The same words of a check that is not made year by year are one verdict: one failure or one gap decides.
    whole = shown({}, checks=[{name: value for name, value in YEARS.items() if name != "by"}])["checks"][0]
    assert (whole["state"], whole["apart"]) == ("failed" if "FAIL" in verdicts.values() else "passed" if state == "passed" else "unmeasured", [])


def test_a_source_names_the_years_that_any_of_its_partly_passed_checks_missed(shown) -> None:
    titles, texts, never = ({**YEARS, "label": name, "at": [name, "*"]} for name in ("titles", "texts", "never"))
    held = {**NAMED, "titles": {"2016": "FAIL", "2017": "PASS", "2018": "PASS", "2019": "PASS"}, "texts": {"2016": "PASS", "2017": "NOT COMPARED", "2018": "NOT COMPARED", "2019": "FAIL"},
            "never": {"2016": None, "2017": None, "2018": None, "2019": None}}
    source = shown({**TABLE, "data/x/checks.json": held}, checks=[titles, texts, never])
    assert (source["by"], source["apart"]) == ("year", [{"state": "failed", "count": 2, "of": 4, "runs": [["2016", "2016"], ["2019", "2019"]]}, {"state": "unmeasured", "count": 2, "of": 4, "runs": [["2017", "2018"]]}])
    assert [check["state"] for check in source["checks"]] == ["limited", "limited", "unmeasured"]  # the one that was never made counts there
    assert (shown({}, checks=[never])["apart"], shown({}, checks=[CHECK])["by"]) == ([], None)


def test_days_that_the_file_says_were_not_compared_count(shown) -> None:
    check = {"label": "停牌相同", "at": ["days", "*", "differ"], "passes": 0, "by": "day", "rest": ["not_compared"], "figure": "每天至少 {0:,} 只", "values": [["days", "*", "compared"]], "take": "min"}
    days = {"2026-12-24": {"differ": 0, "compared": 5583}, "2026-12-25": {"differ": 0, "compared": 5584}, "2026-12-23": {}}
    held = {**NAMED, "days": days, "not_compared": ["2026-12-21", "2026-12-22"]}
    found = shown({**TABLE, "data/x/checks.json": held}, checks=[check])["checks"][0]
    assert (found["state"], found["parts"], found["apart"], found["figure"]) == ("limited", 5, [{"state": "unmeasured", "count": 3, "of": 5, "runs": [["2026-12-21", "2026-12-23"]]}], "每天至少 5,583 只")
    # Without the list nobody knows of how many days these are.
    held.pop("not_compared")
    assert shown({"data/x/checks.json": held}, checks=[check])["checks"][0]["state"] == "unmeasured"


def test_a_year_that_was_not_compared_in_full_is_not_passed(shown) -> None:
    check = {**YEARS, "at": ["years", "*", "verdict"], "needs": {"at": ["years", "*", "compared"], "all": ["years", "*", "sessions"]}}
    years = {"2014": {"verdict": "PASS", "compared": 54, "sessions": 245}, "2015": {"verdict": "FAIL", "compared": 0, "sessions": 244},
             "2016": {"verdict": "PASS", "compared": 244, "sessions": 244}, "2017": {"verdict": "PASS", "sessions": 244}, "2018": {"verdict": "PASS", "compared": 243}}
    found = shown({**TABLE, "data/x/checks.json": {**NAMED, "years": years}}, checks=[check])["checks"][0]
    assert (found["state"], [(row["state"], row["runs"]) for row in found["apart"]]) == (
        "limited", [("failed", [["2015", "2015"]]), ("unmeasured", [["2014", "2014"], ["2017", "2018"]])])


@pytest.mark.parametrize(("rule", "manifest", "said"), [
    ({"at": ["tables", "one"]}, {}, {"tables": {"one": "aaa"}}),
    ({"rows": [["written"], ["later", "written"]]}, {}, {"written": 1100, "later": {"written": 100}}),
    ({"at": ["both"], "files": ["table.parquet", "evidence.parquet"]}, {"files": {"table.parquet": {"sha256": "aaa"}, "evidence.parquet": {"sha256": "ccc"}}}, {"both": sha256(b"aaaccc").hexdigest()}),
])
def test_a_check_counts_only_for_the_version_of_the_table_that_it_names(shown, rule, manifest, said) -> None:
    here = {**{name: value for name, value in MANIFEST.items() if name != "content_hashes" or not manifest}, **manifest}
    tables = [{"table": "table.parquet", "manifest": "manifest.json", "checked": rule}]

    def result(told: dict, written: dict) -> tuple[str, str | None]:
        source = shown({"data/x/table.parquet": "", "data/x/checks.json": {"passed": True, **told}, "data/x/manifest.json": written}, tables=tables, checks=[CHECK])
        return source["result"], source["problem"]
    assert result(said, here) == ("passed", None)
    other = json.loads(json.dumps(said).replace("aaa", "bbb").replace("1100", "1101")) if "both" not in said else {"both": sha256(b"aaabbb").hexdigest()}
    without = {name: value for name, value in here.items() if name not in {"content_hashes", "row_count", "files"}}
    for told, written in ((other, here), ({}, here), (said, without), ({}, without)):  # another version, none named, none to compare with, neither
        assert result(told, written) == ("unmeasured", "otherVersion"), (told, written)


def test_a_manifest_may_name_the_check_file_instead(shown) -> None:
    tables = [{"table": "table.parquet", "manifest": "manifest.json", "checked": {"manifest": ["check_sha256"]}}]
    check = json.dumps({"passed": True})
    right = shown({**TABLE, "data/x/checks.json": check, "data/x/manifest.json": {**MANIFEST, "check_sha256": sha256(check.encode()).hexdigest()}}, tables=tables, checks=[CHECK])
    assert (right["result"], right["checks"][0]["unnamed"]) == ("passed", False)
    changed = shown({"data/x/checks.json": json.dumps({"passed": True, "note": "edited"})}, tables=tables, checks=[CHECK])
    unsaid = shown({"data/x/manifest.json": MANIFEST}, tables=tables, checks=[CHECK])
    assert [(source["result"], source["problem"]) for source in (changed, unsaid)] == [("unmeasured", "otherVersion")] * 2


@pytest.mark.parametrize(("rule", "held", "in_part"), [
    ({"values": [["compared"]]}, {"compared": .927}, True), ({"values": [["compared"]]}, {"compared": 1.0}, False), ({"values": [["compared"]]}, {}, True),
    ({"values": [["compared"]], "of": [["rows"]]}, {"compared": 999, "rows": 1000}, True), ({"values": [["compared"]], "of": [["rows"]]}, {"compared": 1000, "rows": 1000}, False),
    ({"values": [["compared"]], "of": [["compared"], ["only_there"]]}, {"compared": 1000, "only_there": 1}, True), ({"values": [["compared"]], "of": [["rows"]]}, {"compared": 1000}, True),
    ({"values": [["compared"]], "of": "table"}, {"compared": 1199}, True), ({"values": [["compared"]], "of": "table"}, {"compared": 1200}, False),
])
def test_a_comparison_that_did_not_reach_every_row_is_not_passed(shown, rule, held, in_part) -> None:
    """"The same as the second source" was shown as passed where the second source had only some of the rows."""
    source = shown({**TABLE, "data/x/checks.json": {**NAMED, "passed": True, **held}}, checks=[{**CHECK, "compared": rule}])
    found = source["checks"][0]
    assert (found["inPart"], found["state"], source["result"]) == (in_part, *["limited" if in_part else "passed"] * 2)
    parts = [held.get(name) for name in ("compared", "rows", "only_there")]
    assert found["reached"] == {(.927, None, None): .927, (999, 1000, None): .999, (1000, None, 1): 1000 / 1001, (1199, None, None): 1199 / 1200}.get(tuple(parts))  # None too where nobody knows it
    failed = shown({"data/x/checks.json": {**NAMED, "passed": False, **held}}, checks=[{**CHECK, "compared": rule}])
    assert failed["checks"][0]["state"] == "failed"


def test_a_check_that_names_no_table_says_so_and_only_limits(shown) -> None:
    tables = [{"table": "table.parquet", "manifest": "manifest.json"}]
    silent = shown({**TABLE, "data/x/checks.json": {"passed": True}}, tables=tables, checks=[CHECK])
    assert (silent["result"], silent["checks"][0]["state"], silent["checks"][0]["unnamed"], silent["problem"]) == ("limited", "limited", True, None)
    failed = shown({"data/x/checks.json": {"passed": False}}, tables=tables, checks=[CHECK])
    assert (failed["result"], failed["checks"][0]["state"]) == ("failed", "failed")  # a failure is not softened by that
    # A manifest speaks for its own table, if it holds a fingerprint of it.
    own = {"label": "行数", "file": "manifest.json", "at": ["pit_violation_count"], "passes": 0}
    assert shown({}, tables=tables, checks=[own])["result"] == "passed"
    bare = shown({"data/x/manifest.json": {name: value for name, value in MANIFEST.items() if name != "content_hashes"}}, tables=tables, checks=[own])
    assert (bare["result"], bare["checks"][0]["unnamed"], bare["tables"][0]["sha256"], bare["tables"][0]["sha256Command"]) == ("limited", True, None, None)


def test_one_missing_or_unreadable_table_of_several_leaves_the_source_unmeasured(shown) -> None:
    names = ("panel", "train", "events")
    files = {f"data/x/{name}.{end}": content for name in names for end, content in (("parquet", ""), ("json", {**MANIFEST, "row_count": len(name)}))}
    tables = [{"label": name, "table": f"{name}.parquet", "manifest": f"{name}.json", "checked": {"at": ["table_sha256"]}} for name in names]
    source = {"tables": tables, "checks": [CHECK]}
    for name in names:  # every manifest names the fingerprint that the check file has
        files[f"data/x/{name}.json"]["content_hashes"] = {f"/elsewhere/{name}.parquet": "aaa"}
    whole = shown({**files, "data/x/checks.json": {**NAMED, "passed": True}}, **source)
    assert (whole["result"], whole["rows"]) == ("passed", 6)  # of the largest: the same rows can stand in several
    for name in names:
        gone = shown({f"data/x/{name}.parquet": None}, **source)
        assert (gone["result"], gone["problem"]) == ("unmeasured", "missing"), name
        unreadable = shown({f"data/x/{name}.parquet": "", f"data/x/{name}.json": "{"}, **source)
        assert (unreadable["result"], unreadable["problem"], unreadable["rows"]) == ("unmeasured", "unreadable", None), name
        nowhere = shown({f"data/x/{name}.json": None}, **source)
        assert (nowhere["result"], nowhere["problem"]) == ("unmeasured", "unreadable"), name
        # One table whose version is not the one that was checked is enough as well.
        other = shown({f"data/x/{name}.json": {**files[f"data/x/{name}.json"], "content_hashes": {f"/elsewhere/{name}.parquet": "bbb"}}}, **source)
        assert (other["result"], other["problem"]) == ("unmeasured", "otherVersion"), name
        shown({f"data/x/{name}.json": files[f"data/x/{name}.json"]}, **source)


def test_a_failed_check_fails_the_source_unless_its_harm_is_known_and_small(shown) -> None:
    first, second = CHECK, {"label": "两家相同", "at": ["same", "passed"], "minor": {"why": "只拿来对照。", "values": [["same", "share"]], "least": .9}}
    held = {**NAMED, "passed": True, "same": {"passed": False, "share": .962}}
    limited = shown({**TABLE, "data/x/checks.json": held}, checks=[first, second])
    assert (limited["result"], limited["checks"][1]["state"], limited["checks"][1]["minor"]) == ("limited", "failed", "只拿来对照。")  # the check itself still says that it failed
    assert shown({}, checks=[first, {name: value for name, value in second.items() if name != "minor"}])["result"] == "failed"
    for share in (.899, 0, None, "0.962", True):  # further off than that reason goes, or not known
        source = shown({"data/x/checks.json": {**held, "same": {"passed": False, "share": share}}}, checks=[first, second])
        assert (source["result"], source["checks"][1]["minor"]) == ("failed", None), share
    of_all = {**second, "minor": {"why": "这些行不买入。", "values": [["missing", "*"]], "of": [["rows"]], "most": .02}}
    for rows, missing, result in ((1000, [12, 8], "limited"), (1000, [12, 9], "failed"), (0, [0, 0], "failed"), (None, [1, 1], "failed")):
        source = shown({"data/x/checks.json": {**held, "rows": rows, "missing": dict(zip("ab", missing))}}, checks=[first, of_all])
        assert source["result"] == result, (rows, missing)
    alone = shown({"data/x/checks.json": held}, checks=[second])
    assert alone["result"] == "failed"  # nothing at all passed


@pytest.mark.parametrize(("source", "place", "inside", "beyond"), [
    ("research-panel", ["mask_rows_by_exchange_before_label_drop", "mask_is_st"], {"BJ": {"UNKNOWN": 50}, "SH": {"UNKNOWN": 0, "FALSE": 950}}, {"BJ": {"UNKNOWN": 51}, "SH": {"UNKNOWN": 0, "FALSE": 949}}),
    ("second-source", ["limits", "equal_in_both", "value"], .9, .89),
])
def test_a_failure_that_the_list_calls_small_has_a_bound(shown, source, place, inside, beyond) -> None:
    configured = next(check for check in CONFIGURED[source]["checks"] if "minor" in check)
    for value, result in ((inside, "limited"), (beyond, "failed")):
        record = {**NAMED, "passed": True}
        for step in reversed(place):
            value = {step: value}
        check = {**configured, "file": "checks.json", "at": ["other"], "values": [], "figure": "一共 {parts} 条"}
        assert shown({**TABLE, "data/x/checks.json": {**record, **value, "other": False}}, checks=[CHECK, check])["result"] == result


ST35 = CONFIGURED["st-history"]


@pytest.mark.parametrize("broken", [None, "B2", "A3"])
def test_the_st_history_fails_as_soon_as_one_of_its_registered_limits_does(shown, broken) -> None:
    """B2 stands in no line of its own: only the line about all of them can show it."""
    names = {check["at"][1] for check in ST35["checks"]} - {"*"} | {"B2"}
    check = json.dumps({"limits": {name: {"pass": name != broken} for name in names}})
    files = {"check.json": check, "st_evidence_sse.parquet": "", "st_evidence_sse.manifest.json": {**MANIFEST, "check_sha256": sha256(check.encode()).hexdigest()}}
    source = shown({f"{ST35['folder']}/{name}": content for name, content in files.items()}, **ST35)
    assert source["result"] == ("failed" if broken else "passed")
    assert [row["label"] for row in source["checks"] if row["state"] == "failed"] == {None: [], "B2": ["事先登记的标准全部达到"], "A3": ["事先登记的标准全部达到", "抽查的结束日和公告原文相同"]}[broken]


CLOSINGS = CONFIGURED["closing-snapshots"]
LEDGER = CLOSINGS["check_file"]


def _entry(day: str, **other) -> dict:
    """One comparison as the ledger holds it: everything compared and nothing wrong, but for the `other` fields."""
    nothing = ("not_fetched", "missing_not_fetched", "missing_unsettled", "price_mismatch", "quantity_mismatch", "only_snapshot", "only_tickflow", "listed_unaccounted", "halted_with_bar",
               "prev_close_unconfirmed", "prev_close_unproven", "prev_close_off_limits", "limit_mismatch", "risk_mark_mismatch")
    return {"rule": RULE_ID, "session": day, "closing_list": True, "live": 5584, "snapshot_traded": 5575, "compared": 5575, "prev_close_compared": 5574, "limits_compared": 5581,
            "convention": dict.fromkeys(ALL_BOARDS, "including_after_hours"), "halted": ["000656.SZ", "600180.SH"], "register": {"SH": ["600180.SH"], "SZ": ["000656.SZ"]},
            "snapshot_sha256": sha256(f"bars of {day}evidence of {day}".encode()).hexdigest(), **dict.fromkeys(nothing, []), **other}


@pytest.fixture
def closings(shown, empty_quant_ui_settings):
    """The source of the closing snapshots with these days, and no others, and these lines in its ledger."""
    def view(days: tuple[str, ...], *ledger: dict | str) -> dict:
        root = "data/u0/eod_snapshots/published"
        shutil.rmtree(empty_quant_ui_settings.runtime_root / root, ignore_errors=True)
        files = {f"{root}/{day}/{file}": content for day in days for file, content in (("daily_bars.parquet", ""), ("manifest.json", {
            "session": day, "generated_at": f"{day}T15:31:06+00:00", "files": {f"{name}.parquet": {"rows": 5000, "sha256": f"{word} of {day}"} for name, word in (("daily_bars", "bars"), ("security_evidence", "evidence"))}}))}
        lines = [line if isinstance(line, str) else json.dumps(line) for line in ledger]
        return shown({**files, LEDGER: "".join(f"{line}\n" for line in lines)}, **CLOSINGS)
    return view


def _found(source: dict) -> dict[str, tuple[str, list]]:
    return {check["label"]: (check["state"], [(row["state"], row["runs"]) for row in check["apart"]]) for check in source["checks"]}


MONDAY, TUESDAY = "2026-12-21", "2026-12-22"


def test_the_closing_snapshots_of_all_days_count_together(closings) -> None:
    source = closings((MONDAY, TUESDAY), _entry(MONDAY), _entry(TUESDAY, compared=5570, snapshot_traded=5570))
    assert {field: source[field] for field in ("rows", "dateStart", "dateEnd", "result", "problem")} == {"rows": 10000, "dateStart": MONDAY, "dateEnd": TUESDAY, "result": "passed", "problem": None}
    assert (source["tables"][0]["sha256"], source["tables"][0]["builtAt"]) == (f"bars of {TUESDAY}", f"{TUESDAY}T15:31:06+00:00")
    assert source["checks"][0]["figure"] == "比过的日子里，每天至少比了 5,570 只股票"
    # A day that nobody compared is not a day that passed, nor is one whose files are no longer the ones that were compared.
    for ledger in ([_entry(MONDAY)], [_entry(MONDAY), _entry(TUESDAY, snapshot_sha256="0" * 64)], [_entry(MONDAY), {**_entry(TUESDAY), "rule": "ANOTHER"}]):
        source = closings((MONDAY, TUESDAY), *ledger)
        assert source["result"] == "limited" and set(map(str, _found(source).values())) == {str(("limited", [("unmeasured", [[TUESDAY, TUESDAY]])]))}
    unreadable = closings((MONDAY, TUESDAY), _entry(MONDAY), '{"rule": "ENG_EOD4", "session')
    assert (unreadable["result"], {check["state"] for check in unreadable["checks"]}) == ("unmeasured", {"unmeasured"})


def test_a_day_that_failed_stays_failed_and_a_full_pass_replaces_one_that_was_not_full(closings) -> None:
    half = {"register": {"SH": ["600180.SH"]}}
    prices, shenzhen = "开高低收四个价格相同到分", "停牌的股票和深交所的登记相同"
    source = closings((MONDAY, TUESDAY), _entry(MONDAY, price_mismatch=["600519.SH"]), _entry(TUESDAY, **half), _entry(MONDAY), _entry(TUESDAY))
    assert _found(source)[prices] == ("failed", [("failed", [[MONDAY, MONDAY]])]) and _found(source)[shenzhen] == ("passed", [])
    source = closings((MONDAY, TUESDAY), _entry(MONDAY), _entry(MONDAY, **half), _entry(TUESDAY), _entry(TUESDAY, price_mismatch=["600519.SH"]))
    assert _found(source)[prices] == ("failed", [("failed", [[TUESDAY, TUESDAY]])]) and _found(source)[shenzhen] == ("passed", [])
    # One wrong price on one of two days fails the check and names the day; the source, whose other checks passed, is partly passed.
    assert [check["state"] for check in source["checks"]] == ["failed", *["passed"] * 7] and source["result"] == "limited"
    assert (source["by"], source["apart"]) == ("day", [{"state": "failed", "count": 1, "of": 2, "runs": [[TUESDAY, TUESDAY]]}])
    # On both of them it has failed, and so has the source.
    assert closings((MONDAY, TUESDAY), *(_entry(day, price_mismatch=["600519.SH"]) for day in (MONDAY, TUESDAY)))["result"] == "failed"
    # A day that failed and one that nobody compared: nothing passed.
    assert closings((MONDAY, TUESDAY), _entry(MONDAY, price_mismatch=["600519.SH"]))["result"] == "failed"


@pytest.mark.parametrize(("by", "state"), [("year", "limited"), ("time", "limited"), ("day", "failed")])
def test_a_year_that_failed_is_left_out_but_a_day_that_failed_fails_the_check(shown, by, state) -> None:
    """What failed in 2016 is not used and the other years are. A day stays in its series for ever (ENG_EOD4)."""
    held = {**NAMED, "passed": True, "years": {"2016": "FAIL", "2017": "PASS", "2018": None}}
    source = shown({**TABLE, "data/x/checks.json": held}, checks=[CHECK, {**YEARS, "by": by}])
    assert (source["checks"][1]["state"], source["result"], [row["state"] for row in source["apart"]]) == (state, "limited", ["failed", "unmeasured"])
    held["years"].pop("2016")
    assert shown({"data/x/checks.json": held}, checks=[CHECK, {**YEARS, "by": by}])["checks"][1]["state"] == "limited"  # only a gap
    alone = shown({"data/x/checks.json": {**held, "years": {"2016": "FAIL", "2017": "PASS"}}}, checks=[{**YEARS, "by": by}])
    assert alone["result"] == state  # not one of its checks passed


def test_what_the_registers_of_the_exchanges_say_is_told_apart(closings) -> None:
    shanghai, shenzhen = "停牌的股票和上交所的登记相同", "停牌的股票和深交所的登记相同"
    found = _found(closings((MONDAY, TUESDAY), *(_entry(day, register={"SH": ["600180.SH"]}) for day in (MONDAY, TUESDAY))))
    assert (found[shanghai], found[shenzhen]) == (("passed", []), ("unmeasured", [("unmeasured", [[MONDAY, TUESDAY]])]))
    found = _found(closings((MONDAY,), _entry(MONDAY, register={"SH": [], "SZ": ["000656.SZ"]})))
    assert (found[shanghai][0], found[shenzhen][0]) == ("failed", "passed")
    found = _found(closings((MONDAY,), _entry(MONDAY, register={}, halted_with_bar=["600180.SH"])))
    assert (found[shanghai][0], found[shenzhen][0]) == ("failed", "failed")  # a halted stock that traded is wrong without any register


NOT_FULL = {
    "nothing compared": {"compared": 0, "snapshot_traded": 0}, "no closing list": {"closing_list": False}, "names not fetched": {"not_fetched": [f"60000{n}.SH" for n in range(6)]},
    "a name the capture lost was not fetched": {"missing_not_fetched": ["600849.SH"]}, "a name the capture lost may have traded": {"missing_unsettled": ["600849.SH"]},
    "a new listing unaccounted for": {"listed_unaccounted": ["688827.SH"]}, "a board without a comparison": {"convention": {}}, "a halt register not read": {"register": {}},
    "previous close unproven": {"prev_close_unproven": ["301639.SZ"]}, "too few limits compared": {"limits_compared": 100},
}


@pytest.mark.parametrize("reason", NOT_FULL)
def test_every_reason_why_a_day_was_not_compared_in_full_reaches_a_check(closings, reason) -> None:
    entry = _entry(MONDAY, **NOT_FULL[reason])
    checks, not_full = judge(entry)
    assert all(checks.values()) and reason in not_full
    source = closings((MONDAY,), entry)
    assert source["result"] in {"limited", "unmeasured"} and "unmeasured" in {check["state"] for check in source["checks"]}


def test_the_reasons_of_the_comparison_are_the_ones_the_list_knows() -> None:
    everything = _entry(MONDAY, **{name: value for change in NOT_FULL.values() for name, value in change.items()})
    assert set(judge(everything)[1]) == set(NOT_FULL)
    told = {reason for check in CLOSINGS["checks"] for reason in check["needs"].get("without", [])}
    assert told == set(NOT_FULL) - {"a halt register not read"}  # that one is asked of each register
    assert {check["at"][-1] for check in CLOSINGS["checks"]} == set(judge(everything)[0]) - {"E4_halts"} | {"SH", "SZ"}


def test_every_weekly_capture_counts_and_not_only_the_newest(shown) -> None:
    minutes = CONFIGURED["live-minutes"]
    week = lambda passed, *days: {"passed": passed, "covered": dict(zip(days, (.98, .97)))}  # noqa: E731
    root = "data/u0/minute_1m/live"
    files = {f"{root}/2026-12-19/checks.json": week(False, "2026-12-17", "2026-12-18"), f"{root}/2026-12-26/checks.json": week(True, "2026-12-24", "2026-12-25")}
    source = shown(files, **minutes)
    assert (source["result"], source["dateStart"], source["dateEnd"], _found(source)) == ("limited", "2026-12-17", "2026-12-25", {
        "每次存下的价格和成交都和收盘快照相符": ("limited", [("failed", [["2026-12-19", "2026-12-19"]])])})
    assert source["checks"][0]["figure"] == "最低的一天 97.0% 的股票相符"
    being_filled = shown({f"{root}/2026-12-19/checks.json": week(True, "2026-12-17"), f"{root}/2027-01-02/600519.csv.gz": ""}, **minutes)
    assert (being_filled["result"], being_filled["checks"][0]["apart"]) == ("limited", [{"state": "unmeasured", "count": 1, "of": 3, "runs": [["2027-01-02", "2027-01-02"]]}])
    assert shown({f"{root}/2026-12-19/checks.json": week(False, "2026-12-17"), f"{root}/2026-12-26/checks.json": week(False, "2026-12-24")}, **minutes)["result"] == "failed"


PANEL = CONFIGURED["continued-panel"]


def test_the_later_panel_is_only_as_good_as_the_days_that_were_compared(shown) -> None:
    def view(**other):
        days = {day: {f"{name}_{end}": number for name in ("previous_close", "limit_up", "limit_down", "halt", "st", "only_one_side") for end, number in (("compared", 5583), ("differ", 0))} for day in (MONDAY, TUESDAY)}
        for name in ("halt", "st", "only_one_side"):
            days[MONDAY] |= {f"{name}_differ": None, f"{name}_compared": None}  # that comparison was made on one of the two
        days[TUESDAY] |= {"only_one_side_differ": other.pop("extra", 0), "previous_close_differ": other.pop("before", 0), "limit_up_compared": other.pop("seen", 5573)}
        manifest = {**MANIFEST, "rows": 1000, "status": "COMPLETE", "missing": {"st_unknown": {"rows": 0}, "no_bar_and_no_halt": {"rows": 0}}, "against_published": days, "not_compared": ["2026-12-17", "2026-12-18"], **other}
        manifest.pop("row_count")
        root = "data/u0/panel/extended/2026-12-25/execution_v1"
        return shown({f"{root}/forward_holdout_execution.parquet": "", f"{root}/execution_panel_manifest.json": {**manifest, "content_hashes": {"/elsewhere/forward_holdout_execution.parquet": "aaa"}}}, **PANEL)
    source = view()
    assert source["result"] == "limited" and _found(source)["停牌和收盘快照相同"] == ("limited", [("unmeasured", [["2026-12-17", MONDAY]])])
    assert {check["state"] for check in source["checks"][1:]} == {"limited"}  # not one of them is plainly "passed"
    gaps = {"status": "INCOMPLETE", "missing": {"st_unknown": {"rows": 15}, "no_bar_and_no_halt": {"rows": 5}}}
    assert (view(**gaps)["result"], view(**gaps)["checks"][0]["minor"]) == ("limited", "缺了什么都逐行写在清单里，这些行不买入。")
    gaps["missing"]["st_unknown"]["rows"] = 16
    assert view(**gaps)["result"] == "failed"
    assert (view(extra=5)["result"], view(extra=6)["result"]) == ("limited", "failed")
    wrong, unseen = view(before=1), view(seen=0)
    assert (_found(wrong)["昨收和交易所公布的相同"], wrong["result"]) == (("failed", [("failed", [[TUESDAY, TUESDAY]]), ("unmeasured", [["2026-12-17", "2026-12-18"]])]), "limited")
    # That no limit differs on a day on which none was compared is not "the same".
    assert _found(unseen)["涨停价相同"] == ("limited", [("unmeasured", [["2026-12-17", "2026-12-18"], [TUESDAY, TUESDAY]])])


@pytest.mark.parametrize(("source", "now", "next_day", "until"), [
    ("closing-snapshots", "2026-12-26 12:00", "2026-12-28", None), ("closing-snapshots", "2026-12-28 23:59", "2026-12-28", None), ("closing-snapshots", "2026-12-29 00:01", "2026-12-29", None),
    ("live-minutes", "2026-12-26 12:00", "2027-01-02", "2027-01-05"), ("live-minutes", "2027-01-04 12:00", "2027-01-04", "2027-01-05"), ("live-minutes", "2027-01-06 12:00", "2027-01-06", "2027-01-07"),
    ("continued-panel", "2026-12-26 12:00", "2027-01-04", None), ("dividends-factors", "2026-12-26 12:00", "2027-01-05", None), ("dividends-factors", "2027-01-09 12:00", "2027-01-05", None),
])
def test_when_a_source_has_to_be_renewed_by_hand(shown, calendar, source, now, next_day, until) -> None:
    """Its last data are of Friday 25 December; the next one of a week is a Saturday, of a month the first session or the day after it."""
    configured = CONFIGURED[source]
    folder = configured["folder"].replace("{date}", "2026-12-25").replace("{n}", "1")
    manifest = {"session": "2026-12-25", "end_date": "2026-12-25", "generated_at": "2026-12-25T15:31:06+00:00", "covered": {"2026-12-25": .99}}
    if source == "dividends-factors":
        manifest.pop("end_date"), manifest.pop("session")
    files = {f"{folder}/{table['manifest']}": manifest for table in configured["tables"]}
    hand = shown(files, datetime.fromisoformat(now).replace(tzinfo=CHINA), **configured)["byHand"]
    assert (hand["done"], hand["next"], hand["until"], hand["canWait"]) == ("2026-12-25", next_day, until, source not in {"closing-snapshots", "live-minutes"})
    assert all(f"--through {next_day}" in step["command"] for step in hand["steps"] if "--through" in step["command"])


def test_minutes_that_are_already_gone_do_not_move_the_date() -> None:
    days = [(date(2026, 12, 1) + timedelta(days=n)).isoformat() for n in range(60)]
    days = [day for day in days if date.fromisoformat(day).weekday() < 5]
    # Not one bar of the week from 7 December was saved, and on the 21st the source no longer has them.
    assert schedule.minutes_due(days, "2026-12-04", "2026-12-21") == ("2026-12-21", "2026-12-22")
    assert schedule.minutes_due(days, None, "2026-12-21")[1] == "2026-12-22" and schedule.minutes_due(days, days[-1], "2026-12-21") == (None, None)
    assert schedule.month_due(days, "2026-12-25", "2026-12-26") == schedule.month_due(days, None, "2026-12-26") == "2027-01-01"
    assert schedule.month_due(days, days[-1], "2026-12-26") is None and schedule.snapshot_due(days, days[-1], "2026-12-26") is None
    # Without a table the first one is due now, not in the first year of the calendar.
    assert schedule.levels_due(days, None, "2026-12-26") == "2026-12-28" and schedule.levels_due(days, days[-1], "2026-12-26") is None


PAGES = {**{name: value for name, value in MANIFEST.items() if name != "row_count"}, "rows": 70_000, "universe": 5954, "symbols_with_data": 5810, "empty": 144, "failed": 0}


def test_a_new_run_of_the_dividends_gets_a_folder_of_its_own(shown, calendar) -> None:
    configured = CONFIGURED["dividends-factors"]
    whole = lambda name: {f"data/u0/pit_{name}/{table['manifest']}": PAGES for table in configured["tables"]}  # noqa: E731

    def folders(files: dict, day: str) -> list[str]:
        step, = shown(files, datetime.fromisoformat(f"{day} 21:00").replace(tzinfo=CHINA), **configured)["byHand"]["steps"]
        # One line for both tables: copied one by one around midnight, two commands would have made two folders.
        start, *programs = [part.split() for part in step["command"].split(" && ")]
        assert start[0] == "cd" and [words[1:4] for words in programs] == [["scripts/u0_pit_intervals.py", kind, "--allow-network"] for kind in ("factors", "dividends")]
        assert {words[0] for words in programs} == {programs[0][0]} and programs[0][0].endswith("python3")
        return [part.split()[0] for part in step["command"].split("--out-dir ")[1:]]
    assert folders({}, "2026-12-26") == ["runtime/data/u0/pit_2026-12-26"] * 2
    assert folders({**whole("2026-12-25_fund_forward"), **whole("2026-12-26")}, "2026-12-26") == ["runtime/data/u0/pit_2026-12-26b"] * 2
    assert folders(whole("2026-12-26b"), "2026-12-26") == ["runtime/data/u0/pit_2026-12-26c"] * 2
    assert folders({}, "2026-12-28") == ["runtime/data/u0/pit_2026-12-28"] * 2
    first = "adjust_factors_manifest.json"
    assert folders({f"data/u0/pit_2026-12-28/{first}": PAGES}, "2026-12-28") == ["runtime/data/u0/pit_2026-12-28"] * 2  # both tables of one run in one folder
    assert folders({}, "2027-01-05") == ["runtime/data/u0/pit_2027-01-05"] * 2  # what was given up in December is not continued
    assert folders({f"data/u0/pit_2027-01-05/{first}": PAGES}, "2027-01-06") == ["runtime/data/u0/pit_2027-01-05"] * 2  # but the run that is due is, on the day after too
    # A run that ran out of time writes its manifests too, with no failed page: it goes on in its folder until every page was read.
    stopped = {name: {**PAGES, "symbols_with_data": 4000} for name in whole("2027-01-05")}
    assert folders(stopped, "2027-01-06") == ["runtime/data/u0/pit_2027-01-05"] * 2
    assert folders(whole("2027-01-05"), "2027-01-05") == ["runtime/data/u0/pit_2027-01-05b"] * 2


def test_a_run_of_the_dividends_that_was_stopped_is_not_every_page(shown, calendar) -> None:
    configured = CONFIGURED["dividends-factors"]
    folder = lambda name, **other: {f"data/u0/pit_{name}/{file}": content for table in configured["tables"] for file, content in ((table["table"], ""), (table["manifest"], {**PAGES, **other}))}  # noqa: E731
    stopped = shown(folder("2026-12-26", symbols_with_data=4000), **configured)
    assert (stopped["checks"][0]["state"], stopped["checks"][0]["figure"], stopped["checks"][0]["reached"]) == ("limited", "5,954 只股票里，4,000 只有记录，144 只的页面是空的", 4144 / 5954)
    assert shown(folder("2026-12-26", symbols_with_data=5809, failed=1), **configured)["result"] == "failed"
    # The last run that read every page stays the source until the new one has.
    assert shown(folder("2026-12-24"), **configured)["tables"][0]["tablePath"] == "runtime/data/u0/pit_2026-12-24/adjust_factors.parquet"
    assert shown(folder("2026-12-26"), **configured)["tables"][0]["tablePath"] == "runtime/data/u0/pit_2026-12-26/adjust_factors.parquet"


@pytest.mark.parametrize(("now", "saved", "lost", "next_day"), [
    ("2026-12-28 23:59", (), [], "2026-12-28"), ("2026-12-29 00:01", (), ["2026-12-28"], "2026-12-29"), ("2026-12-31 09:00", (), ["2026-12-28", "2026-12-29", "2026-12-30"], "2026-12-31"),
    ("2026-12-29 21:00", ("2026-12-29",), ["2026-12-28"], "2026-12-30"), ("2026-12-29 21:00", ("2026-12-28", "2026-12-29"), [], "2026-12-30"),
])
def test_a_missed_closing_snapshot_is_named_for_good(shown, calendar, now, saved, lost, next_day) -> None:
    days = ("2026-12-24", "2026-12-25", *saved)
    files = {f"data/u0/eod_snapshots/published/{day}/{file}": content for day in days for file, content in (("daily_bars.parquet", ""), ("manifest.json", {"session": day, "generated_at": f"{day}T08:31:06+00:00"}))}
    source = shown(files, datetime.fromisoformat(now).replace(tzinfo=CHINA), **CLOSINGS)
    assert (source["lost"], source["byHand"]["next"], source["byHand"]["through"]) == (lost, next_day, days[-1])


def test_minutes_older_than_the_source_keeps_are_lost_and_what_can_be_made_up_is_not(shown, calendar) -> None:
    def lost(source: str, now: str, *days: str) -> list[str]:
        folder = CONFIGURED[source]["folder"].replace("{date}", days[-1]).replace("{n}", "1")
        manifest = {**PAGES, "covered": dict.fromkeys(days, .99), "start_date": days[0], "end_date": days[-1]}
        return shown({f"{folder}/{table['manifest']}": manifest for table in CONFIGURED[source]["tables"]}, datetime.fromisoformat(now).replace(tzinfo=CHINA), **CONFIGURED[source])["lost"]
    # On 5 January it still has 29 to 31 December, 4 and 5 January.
    assert lost("live-minutes", "2027-01-05 20:00", "2026-12-24", "2026-12-25") == ["2026-12-28"]
    assert lost("live-minutes", "2027-01-04 20:00", "2026-12-24", "2026-12-25") == []
    # the source drops the oldest session when the next one opens, not at midnight
    assert lost("live-minutes", "2027-01-05 09:29", "2026-12-24", "2026-12-25") == []
    assert lost("live-minutes", "2027-01-05 09:30", "2026-12-24", "2026-12-25") == ["2026-12-28"]
    for source in ("continued-panel", "dividends-factors"):
        assert lost(source, "2027-03-05 20:00", "2026-12-24", "2026-12-25") == []


LEVELS = CONFIGURED["index-levels"]


def _levels(name: str, last: str, *, table: bool = True, **wrong: list[str]) -> dict:
    """One folder of index levels up to a day, with the days that did not fit by index."""
    gates = {code: {"rows": 4124, "wrong": {"prices out of order": days} if (days := wrong.get(f"of_{code}")) else {}, "verdict": "FAIL" if days else "PASS"} for code in ("000001", "399001", "000985")}
    manifest = {**MANIFEST, "start_date": "2010-01-04", "end_date": last, "fetch_time": f"{last}T11:30:00Z", "content_hashes": {"/elsewhere/indexes.parquet": "aaa"}, "extra": {"gates": gates}}
    folder = f"data/u0/index_levels/{name}"
    return {f"{folder}/indexes.parquet": "", f"{folder}/raw/files.json": {}, **({f"{folder}/indexes.manifest.json": manifest} if table else {})}


def test_the_index_levels_shown_are_those_that_the_stock_page_reads(shown, empty_quant_ui_settings) -> None:
    reads = ChartFormulas(ROOT, empty_quant_ui_settings.runtime_root, None, None)
    files: dict = {}
    for more, used in ((_levels("v1", "2026-12-25"), "v1"), (_levels("2026-12-28", "2026-12-28", table=False), "v1"), (_levels("2026-12-28", "2026-12-28"), "2026-12-28"),
                       (_levels("2026-12-28b", "2026-12-28"), "2026-12-28b"), (_levels("2026-12-29", "2026-12-29", table=False), "2026-12-28b")):
        files |= more
        source = shown(files, **LEVELS)
        assert source["tables"][0]["tablePath"] == f"runtime/data/u0/index_levels/{used}/indexes.parquet"
        assert reads._index_table() == empty_quant_ui_settings.runtime_root / f"data/u0/index_levels/{used}/indexes.parquet"
    assert (source["problem"], source["dateStart"], source["dateEnd"], source["result"]) == (None, "2010-01-04", "2026-12-28", "passed")


def test_one_known_day_of_one_index_only_limits_the_table_and_any_other_fails_it(shown) -> None:
    known = shown(_levels("v1", "2026-12-25", of_000985=["2011-08-02"]), **LEVELS)
    assert known["result"] == "limited" and [check["state"] for check in known["checks"]] == ["passed", "passed", "failed"]
    assert (known["checks"][2]["minor"], known["checks"][2]["figure"]) == ("不合的那一天标为可疑，公式不读它。", "查了 4,124 天，1 天不合")
    for wrong in ({"of_000985": ["2011-08-02", "2026-12-24"]}, {"of_000001": ["2026-12-24"]}, {"of_399001": ["2026-12-24"], "of_000985": ["2011-08-02"]}):
        assert shown(_levels("v1", "2026-12-25", **wrong), **LEVELS)["result"] == "failed", wrong


@pytest.mark.parametrize(("now", "last", "next_day"), [
    ("2026-12-26 12:00", "2026-12-25", "2026-12-28"), ("2026-12-28 23:59", "2026-12-25", "2026-12-28"), ("2026-12-28 23:59", "2026-12-28", "2026-12-29"),
    ("2026-12-31 09:00", "2026-12-25", "2026-12-28"),  # late, and the day it was due stays named
])
def test_index_levels_that_were_missed_stay_due_and_are_never_lost(shown, calendar, now, last, next_day) -> None:
    source = shown(_levels("v1" if last == "2026-12-25" else last, last), datetime.fromisoformat(now).replace(tzinfo=CHINA), **LEVELS)
    assert (source["byHand"]["next"], source["byHand"]["until"], source["byHand"]["through"], source["lost"]) == (next_day, None, last, [])
    assert [step["command"].split("python3 ")[-1] for step in source["byHand"]["steps"]] == ["scripts/u0_index_levels.py --allow-network"] and source["byHand"]["canWait"]


@pytest.mark.parametrize("held", [True, False, None])
def test_the_dividend_pages_belong_to_the_evening_only_while_stocks_are_held(shown, calendar, empty_quant_ui_settings, held) -> None:
    shown({}, **CLOSINGS)  # writes the list
    asked: list[str] = []
    service = DataSourcesService(empty_quant_ui_settings, holding=lambda session: asked.append(session) or held)
    steps = service.view(datetime(2026, 12, 26, 12, tzinfo=CHINA))["sources"][0]["byHand"]["steps"]
    assert asked == ["2026-12-28"]  # of the session whose evening it is
    first, *second = [step["command"].split("python3 ")[-1] for step in steps]
    # Where nobody can tell, the step stays: its words say when it is needed.
    assert first == "scripts/u0_eod_snapshot.py capture --allow-network" and second == ([] if held is False else ["scripts/u0_pit_intervals.py dividends --held --allow-network"])
    assert held is False or steps[1]["does"].startswith("纸面账户持有股票时")


def test_what_a_job_does_by_itself_is_nobodys_work_and_without_a_calendar_no_day_is_named(shown, monkeypatch) -> None:
    configured = CONFIGURED["continued-panel"]
    hand = shown({}, **configured)["byHand"]
    assert (hand["next"], hand["until"], hand["done"]) == (None, None, None) and "--through <YYYY-MM-DD>" in hand["steps"][0]["command"]
    monkeypatch.setattr(schedule, "JOBS", (*schedule.JOBS, schedule.ScheduledJob(configured["by_hand"]["job"], "", "", schedule.time(6))))
    assert shown({}, **configured)["byHand"] is None and shown({}, **CLOSINGS)["byHand"] is not None


def test_the_command_for_the_fingerprint_can_be_run_as_it_is(shown, empty_quant_ui_settings) -> None:
    table = shown({"data/x y/table.parquet": "", "data/x y/manifest.json": MANIFEST}, folder="data/x y")["tables"][0]
    assert table["sha256Command"] == f"sha256sum '{empty_quant_ui_settings.runtime_root}/data/x y/table.parquet'"
    content = shown({"data/x y/manifest.json": {**MANIFEST, "content_hashes": {}, "content_hash": "ccc"}}, folder="data/x y")["tables"][0]
    assert (content["sha256"], content["contentHash"], content["sha256Command"]) == (None, "ccc", None)  # the file itself has another one


def test_a_time_without_its_zone_is_no_time(shown) -> None:
    def built(written: object) -> tuple[str | None, str]:
        source = shown({"data/2026-12-24/table.parquet": "", "data/2026-12-24/manifest.json": {**MANIFEST, "fetch_time": written}}, by_hand=CLOSINGS["by_hand"], folder="data/{date}")
        return source["tables"][0]["builtAt"], source["byHand"]["done"]

    assert built("2026-12-25T18:50:57Z") == ("2026-12-25T18:50:57Z", "2026-12-26")  # in Beijing it was past midnight
    for written in ("2026-12-25T18:50:57", "yesterday", 5):
        assert built(written) == (None, "2026-12-24")  # the day in the name of the folder is left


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
    assert (none["result"], none["problem"], none["tables"][0]["tablePath"]) == ("unmeasured", "missing", "runtime/data/nowhere/{date}/table.parquet")


def test_nothing_outside_the_data_folder_is_read(shown, empty_quant_ui_settings) -> None:
    runtime = empty_quant_ui_settings.runtime_root
    secret = {"paper/fresh_blind/manifest.json": MANIFEST, "archives/x/manifest.json": MANIFEST}
    checks = [{"label": "够全", "at": ["pit_violation_count"], "passes": 0}]
    for folder in ("paper/fresh_blind", "archives/x", "data/../archives/x", "data/../paper/fresh_blind"):
        source = shown({**secret, f"{folder}/table.parquet": ""}, folder=folder, check_file="manifest.json", checks=checks)
        assert (source["result"], source["rows"], source["checks"][0]["state"]) == ("unmeasured", None, "unmeasured"), folder
    (runtime / "data").mkdir(exist_ok=True)
    (runtime / "data/2026-12-26").symlink_to(runtime / "archives/x")
    for folder in ("data/2026-12-26", "data/{date}"):
        source = shown({}, folder=folder, check_file="manifest.json", checks=checks)
        assert (source["result"], source["rows"], source["checks"][0]["state"]) == ("unmeasured", None, "unmeasured"), folder


def test_the_configuration_holds_words_and_no_figures() -> None:
    texts = [text for text in _strings(CONFIGURED)]
    assert len(texts) > 200 and [text for text in texts if re.search(r"\d", re.sub(NAMES, "", text))] == []
    for name, source in CONFIGURED.items():
        assert set(source) - {"version", "terms", "check_file", "by_hand", "every_folder", "first"} == {
            "id", "subject", "label", "row", "holds", "supplier", "limits", "used_by", "renewal", "folder", "tables", "checks"}, name
        assert 0 < len(source["limits"]) <= 5 and all(limit.endswith("。") and len(limit) < 60 for limit in source["limits"]), name
        assert len(source["tables"]) == 1 or all("label" in table for table in source["tables"]), name
        places = [source["folder"], source.get("first", "data/"), source.get("check_file", "data/"), *(check["file"] for check in source["checks"] if "file" in check), *(place for table in source["tables"] for place in (table["table"], table["manifest"]))]
        assert places[0].startswith("data/") and all(".." not in place and place.startswith("data/") >= ("/" in place) for place in places), name
        for check in source["checks"]:
            assert set(check) <= {"label", "at", "file", "by", "passes", "rest", "needs", "figure", "values", "take", "minor", "compared", "unmade"}, (name, check["label"])
            assert check.get("by", "day") in {"year", "day", "time"} and ("by" in check or "rest" not in check), (name, check["label"])
            assert ("values" in check) == ("{0" in check.get("figure", "")) and ("take" in check) <= ("values" in check), (name, check["label"])
        assert len({check["by"] for check in source["checks"] if "by" in check}) < 2, name  # years and days do not go into one list
        for check in source["checks"]:
            if "minor" in check:  # a failure that is only a limit has a reason, and a bound beyond which it is more
                assert check["minor"]["why"].endswith("。") and len({"least", "most"} & set(check["minor"])) == 1, (name, check["label"])
        if (hand := source.get("by_hand")) is not None:
            assert hand["due"] in schedule.DUE and "{date}" in source["folder"] and hand["note"].endswith("。"), name
            assert all((ROOT / run.split()[0]).is_file() and step.get("while", "holding") == "holding" for step in hand["steps"] for run in step["run"]), name
    subjects = [source["subject"] for source in CONFIGURED.values()]
    assert subjects == sorted(subjects, key=subjects.index)


def test_every_source_is_in_the_documents_and_every_question_in_the_register() -> None:
    documents, questions = (ROOT / "docs/DATA.md").read_text(encoding="utf-8"), json.loads((ROOT / "configs/register.json").read_text(encoding="utf-8"))["questions"]
    known = {question["id"] for question in questions}
    for source in CONFIGURED.values():
        assert set(source["used_by"]) <= known, source["id"]
        # A version the documents no longer name must not stay on the page.
        assert re.split(r"[/_]?\{", source["folder"])[0].split("/")[-1] in documents, source["folder"]


def test_the_commands_are_those_of_the_manual() -> None:
    manual = (ROOT / "docs/OPERATIONS.md").read_text(encoding="utf-8")
    for source in CONFIGURED.values():
        for run in (run for step in source.get("by_hand", {}).get("steps", []) for run in step["run"]):
            command = run.replace("{due}", "<日>").replace("{unused}", "runtime/data/u0/pit_<今>")
            assert command in re.sub(r" +", " ", manual), command


def test_every_word_has_an_english_version_with_the_same_days_and_codes() -> None:
    texts = [*(text for text in _strings(CONFIGURED) if "{" not in text), *(check["figure"].format(3, 7, 9, parts=4) for source in CONFIGURED.values() for check in source["checks"] if "figure" in check)]
    assert [text for text in texts if HAN.search(translate(text))] == []
    def exact(text: str) -> list[str]:
        return sorted(re.findall(r"\d{4}-\d\d-\d\d|\d{6}\.(?:SH|SZ)|\d{1,2}:\d\d", re.sub(r"(\d{1,2}) 点(?!位)", lambda hour: f"{int(hour[1]):02d}:00", text)))
    assert [text for text in texts if exact(text) != exact(translate(text))] == []


def test_the_whole_answer_is_english_on_request_and_claims_nothing_without_the_files(tmp_path) -> None:
    app = create_app(ApiSettings(project_root=ROOT, runtime_root=tmp_path, cache_root=tmp_path / "cache", jobs_root=tmp_path / "jobs"))
    answer = request(app, "GET", "/api/data/sources", headers={"Accept-Language": "en"}).json()["data"]
    assert _strings(answer) == [] and [source["id"] for source in answer["sources"]] == list(CONFIGURED)
    assert {(source["result"], source["problem"]) for source in answer["sources"]} == {("unmeasured", "missing")} and answer["returnsUntil"] is None
    assert {check["state"] for source in answer["sources"] for check in source["checks"]} == {"unmeasured"}
    commands = [step["command"] for source in answer["sources"] if source["byHand"] for step in source["byHand"]["steps"]]
    assert len(commands) == 7 and all(command.startswith(f"cd {ROOT} && ") and "{" not in command for command in commands)


def test_a_configuration_that_cannot_be_read_is_not_an_empty_list(empty_quant_ui_settings) -> None:
    assert DataSourcesService(empty_quant_ui_settings).view()["sources"] is None


@pytest.mark.skipif(os.environ.get("QUANTAGENT_TEST_USE_REAL_RUNTIME") != "1", reason="reads the real manifests")
def test_every_configured_place_exists_in_the_real_files() -> None:
    settings = ApiSettings(project_root=ROOT, runtime_root=Path(os.environ.get("QUANTAGENT_HOME", ROOT / "runtime")))
    answer = DataSourcesService(settings).view()
    sources = {source["id"]: source for source in answer["sources"]}
    assert [name for name, source in sources.items() if source["problem"]] == []
    # Nothing is measured only where nobody ever counted, and the page says so.
    assert all(check["unmade"] for source in sources.values() if source["result"] == "unmeasured" for check in source["checks"])
    for name, source in sources.items():
        for check, words in zip(source["checks"], CONFIGURED[name]["checks"]):
            assert check["parts"], (name, check["label"])
            # Where nothing went wrong there is no worst day to name, and nothing was measured where nothing could be compared.
            silent = words.get("take") == "max" and "failed" not in {row["state"] for row in check["apart"]} or check["state"] == "unmeasured"
            assert silent or (check["figure"] is not None) == ("figure" in words), (name, check["label"])
        for file in {*source["checksPaths"], *(table["manifestPath"] for table in source["tables"])}:
            assert (settings.runtime_root.parent / file).is_file(), file
    assert answer["returnsUntil"] < answer["blindFrom"]
    assert all(source["dateEnd"] <= answer["returnsUntil"] for source in sources.values() if source["renewal"] == "已经完成，不再改动" and source["dateEnd"] and source["id"] != "research-panel")
