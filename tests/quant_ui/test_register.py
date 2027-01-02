"""configs/register.json: what waits for the owner and what research has registered."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from services.quant_api.config import ApiSettings
from services.quant_api.services.operations_health import _CHECKS
from services.quant_api.services.register import LEDGER, REGISTER, RegisterService

ROOT = Path(__file__).resolve().parents[2]
NO_BACKTESTS = SimpleNamespace(list=lambda: [])
STATUSES = {"preparing", "registered", "running", "passed", "effective", "failed", "inconclusive", "blocked"}


@pytest.fixture
def real(tmp_path: Path) -> dict:
    """The register as shipped, read the way the page reads it."""
    return RegisterService(ApiSettings(project_root=ROOT, runtime_root=tmp_path, cache_root=tmp_path / "cache",
                                       jobs_root=tmp_path / "jobs"), NO_BACKTESTS).view()


def test_every_registered_test_is_listed_so_that_none_can_be_left_out(real) -> None:
    listed = [row["registration"] for row in real["questions"] if row["registration"]]
    on_file = {str(path.relative_to(ROOT)) for path in (ROOT / "docs/research/preregistrations").glob("*.md")}
    drafts = [row["source"] for row in real["questions"] if row["registration"] is None and row["source"] in on_file]
    assert sorted(listed + drafts) == sorted(on_file)
    for draft in drafts:  # a file that is registered cannot stay among the questions in preparation
        assert re.search(r"^状态：\*\*草案，未登记", (ROOT / draft).read_text(encoding="utf-8"), re.MULTILINE), draft
    for row in real["questions"]:
        assert set(row) - {"excess", "comparison", "later", "source", "expected", "limits", "name", "title"} == {"id", "kind", "question", "status", "result", "registration", "backtestId"}
        assert (ROOT / (row["registration"] or row["source"])).is_file() and ("source" in row) == (row["registration"] is None), row["id"]
        assert row["status"] in STATUSES and row["kind"] in {"edge", "engineering"}, row["id"]
        assert (row["registration"] is None) == (row["status"] == "preparing"), row["id"]
        assert ("comparison" in row) == ("excess" in row), row["id"]  # an excess says what it was measured against
        if "expected" in row:  # a verdict that is there is no longer expected
            assert date.fromisoformat(row["expected"]) and row["status"] in {"registered", "running", "effective"}, row["id"]
        assert row.get("limits") != [] and not any(limit.endswith("。") for limit in row.get("limits", [])), row["id"]  # the first one also ends a sentence of the start page
        assert "excess" not in row or row.get("name"), row["id"]  # a figure says whose it is
        if "later" in row:  # an estimate stands only beside the excess it shrinks, and the weightiest limit says the same two numbers
            low, high = row["later"]["low"], row["later"]["high"]
            assert "excess" in row and set(row["later"]) == {"low", "high"} and low < high, row["id"]
            limit = row["limits"][0]
            english = json.loads((ROOT / "services/quant_api/english.json").read_text(encoding="utf-8"))[limit]
            for text, joined in ((limit, "到"), (english, "to")):  # whole numbers: "5 到 7.5" does not say "5 到 7"
                assert re.search(rf"(?<![\d.,\-−]){re.escape(str(low))} {joined} {re.escape(str(high))}(?!\d|[.,]\d)", text), (row["id"], text)
        if "excess" in row:  # the chart shows the numbers that the sentence states
            low, point, high = (row["excess"][name] for name in ("low", "point", "high"))
            said = row["result"].replace("−", "-")
            assert low < point < high and all(f"{number:.2f}" in said for number in (low, point, high)), row["id"]


def test_open_decisions_come_by_deadline_then_by_age_and_answers_newest_first(real) -> None:
    waiting, answered = real["decisions"]["open"], real["decisions"]["answered"]
    urgent, others = ([row for row in waiting if ("neededBy" in row) == due] for due in (True, False))
    assert waiting == [*sorted(urgent, key=lambda row: row["neededBy"]), *others] and all(row["neededBy"] >= row["asked"] for row in urgent)
    assert [row["asked"] for row in others] == sorted(row["asked"] for row in others)
    assert [row["answered"] for row in answered] == sorted((row["answered"] for row in answered), reverse=True)
    for row in (*waiting, *answered):
        assert row.get("settles", "panel_integrity") in _CHECKS, row["id"]  # a finding of the healthcheck, which then asks this question
        assert set(row) - {"files", "neededBy", "choices", "silence", "settles"} == {"id", "asked", "question", "why", "answered", "answer", "source"}
        assert bool(row["answered"]) == bool(row["answer"]) and (ROOT / row["source"]).is_file(), row["id"]
        assert row["answered"] is None or row["asked"] <= row["answered"], row["id"]
        # A question about files names them, and its source names the same ones.
        assert all(Path(file).stem.removeprefix("training_dataset_alpha181") in (ROOT / row["source"]).read_text(encoding="utf-8") for file in row.get("files", [])), row["id"]
    for row in waiting:  # the page says what each answer does, and what happens without one
        assert len(row["choices"]) >= 2 and row["silence"] and len({choice["answer"] for choice in row["choices"]}) == len(row["choices"]), row["id"]
        assert all(set(choice) - {"advised"} == {"answer", "effect"} and choice["effect"] for choice in row["choices"]), row["id"]
        assert [choice["answer"] for choice in row["choices"] if choice.get("advised")] == [row["choices"][0]["answer"]], row["id"]
    ids = [row["id"] for row in (*waiting, *answered)]
    assert len(ids) == len(set(ids))


def test_an_answer_names_what_it_costs(real) -> None:
    """The first wordings said "it takes until 2028", "the list makes itself" and "the data are complete from then on"."""
    waiting = {row["id"]: row for row in real["decisions"]["open"]}  # an answered question needs none of this
    effects = {(row["id"], choice["answer"]): choice["effect"] for row in waiting.values() for choice in row["choices"]}
    if sealed := effects.get(("blind-test-opening", "先不揭盲")):
        roadmap = (ROOT / "docs/ROADMAP.md").read_text(encoding="utf-8")
        chances = [chance for look in ("到第二次约为", "到最后一次通过的机会约为") for chance in re.search(rf"{look} (.+?)，", roadmap)[1].split(" / ")]
        assert len(chances) == 6 and all(text in sealed for text in (*chances, "草案", "扣除成本后"))
        assert "约 2029-07）各看一次" in roadmap and "最后一次查看约在 2029 年 7 月，在那之前每日流程和这些模型都不能改，13 项检验也要等到那时" in sealed
    if scheduled := effects.get(("evening-capture-schedule", "同意")):
        assert all(text in scheduled for text in ("不会自动做", "推送", "北京时间 09:15 之前", "2027-02-01", "Claude"))
    if corrected := effects.get(("second-source-repair", "同意")):
        assert "完整性检查" in corrected and "255 根日线没有这样的对照" in corrected
        assert "揭盲至少还缺分红数据和评估程序；揭盲之前还要再重算一遍全部分数，重新回放第四个候选策略" in corrected  # ROADMAP P0-4
        # The health check on the same page counts 240 holes and one stock that stopped; the two add up to what the question says.
        total, *parts = map(int, re.findall(r"(\d+) 根", waiting["second-source-repair"]["why"]))
        assert total == sum(parts) == 255 and len(parts) == 2


def test_the_goal_and_what_is_not_registered_yet_are_written_down(real) -> None:
    goal = real["goal"]
    assert goal["comparison"] in goal["text"]
    assert f"≥ {goal['excessPoints']} 个百分点，愿景 {goal['aspirationPoints']} 以上" in (ROOT / goal["source"]).read_text(encoding="utf-8")
    for row in real["questions"]:
        assert row["registration"] or row["id"] in (ROOT / row["source"]).read_text(encoding="utf-8"), row["id"]


def test_every_deviation_in_the_ledger_has_plain_words(real) -> None:
    """The ledger writes for auditors ("Cycle 32", "S1 至 S4", "审计 F6"); a new one needs a title in configs/register.json."""
    written = re.findall(r"^- \*\*(D-F\d+) ", (ROOT / LEDGER).read_text(encoding="utf-8"), re.MULTILINE)
    assert [row["id"] for row in real["deviations"]] == written and len(written) >= 9
    plain = json.loads((ROOT / REGISTER).read_text(encoding="utf-8"))["deviations"]
    assert [row["id"] for row in plain] == written
    from services.quant_api.services.governance import CONDITIONS
    assert {row["blocks"] for row in plain if "blocks" in row} <= {condition.id for condition in CONDITIONS}
    assert {row["decision"] for row in plain if "decision" in row} <= {row["id"] for row in (*real["decisions"]["open"], *real["decisions"]["answered"])}
    assert not [row for row in real["deviations"] if re.search(r"Cycle|HISTORY|\bS[1-4]\b|F\d|项目所有者", row["title"] + row["note"])]


def test_a_deviation_without_plain_words_is_still_shown(quant_ui_settings) -> None:
    path = quant_ui_settings.project_root / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("- **D-F10 新的偏离（刚刚登记）**：正文\n", encoding="utf-8")
    assert RegisterService(quant_ui_settings, NO_BACKTESTS).view()["deviations"] == [{"id": "D-F10", "title": "新的偏离", "note": "刚刚登记"}]


def test_what_cannot_be_read_is_unknown_and_not_empty(quant_ui_settings) -> None:
    unknown = {"goal": None, "decisions": None, "questions": None, "deviations": None}
    service = RegisterService(quant_ui_settings, NO_BACKTESTS)
    assert {key: service.view()[key] for key in unknown} == unknown
    for name, text in ((REGISTER, "{"), (LEDGER, "no deviation here")):
        path = quant_ui_settings.project_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert {key: service.view()[key] for key in unknown} == unknown
    (quant_ui_settings.project_root / REGISTER).write_text(json.dumps({"decisions": []}), encoding="utf-8")
    assert service.view()["decisions"] == {"open": [], "answered": []}


def test_a_question_leads_to_the_newest_backtest_that_answered_it(quant_ui_settings) -> None:
    path = quant_ui_settings.project_root / REGISTER
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"questions": [{"id": "E1"}, {"id": "E2"}]}), encoding="utf-8")
    judged = [{"id": "new", "preregistration": {"experiment": "E1"}}, {"id": "old", "preregistration": {"experiment": "E1"}},
              {"id": "other", "preregistration": None}]  # newest first, as the adapter lists them
    questions = RegisterService(quant_ui_settings, SimpleNamespace(list=lambda: judged)).view()["questions"]
    assert {row["id"]: row["backtestId"] for row in questions} == {"E1": "new", "E2": None}


def test_the_studies_a_page_names_have_their_names(real) -> None:
    names = {row["id"]: row["name"] for row in real["questions"] if "name" in row}
    assert {"E1_ECON_C32", "FUND_C33", "ALPHA_C33", "ALPHA_C34", "ALPHA_C35", "ALPHA_C37"} <= set(names) and len(set(names.values())) == len(names)


def test_the_short_name_goes_out_as_the_title_which_is_translated(quant_ui_settings: ApiSettings) -> None:
    path = quant_ui_settings.project_root / REGISTER
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"questions": [{"id": "A", "name": "混合模型"}, {"id": "B"}]}), encoding="utf-8")
    rows = RegisterService(quant_ui_settings, NO_BACKTESTS).view()["questions"]
    assert [row["title"] for row in rows] == ["混合模型", None]
