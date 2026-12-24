"""configs/register.json: what waits for the owner and what research has registered."""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from services.quant_api.config import ApiSettings
from services.quant_api.services.register import LEDGER, REGISTER, RegisterService

ROOT = Path(__file__).resolve().parents[2]
STATUSES = {"preparing", "registered", "running", "passed", "failed", "inconclusive", "blocked"}


@pytest.fixture
def real(tmp_path: Path) -> dict:
    """The register as shipped, read the way the page reads it."""
    return RegisterService(ApiSettings(project_root=ROOT, runtime_root=tmp_path, cache_root=tmp_path / "cache",
                                       jobs_root=tmp_path / "jobs")).view()


def test_every_registered_test_is_listed_so_that_none_can_be_left_out(real) -> None:
    listed = [row["registration"] for row in real["questions"] if row["registration"]]
    on_file = {str(path.relative_to(ROOT)) for path in (ROOT / "docs/research/preregistrations").glob("*.md")}
    assert sorted(listed) == sorted(on_file)
    for row in real["questions"]:
        assert set(row) - {"excess"} == {"id", "kind", "question", "status", "result", "registration"}
        assert row["status"] in STATUSES and row["kind"] in {"edge", "engineering"}, row["id"]
        assert (row["registration"] is None) == (row["status"] == "preparing"), row["id"]
        if "excess" in row:  # the chart shows the numbers that the sentence states
            low, point, high = (row["excess"][name] for name in ("low", "point", "high"))
            said = row["result"].replace("−", "-")
            assert low < point < high and all(f"{number:.2f}" in said for number in (low, point, high)), row["id"]


def test_open_decisions_come_oldest_first_and_answers_newest_first(real) -> None:
    waiting, answered = real["decisions"]["open"], real["decisions"]["answered"]
    assert [row["asked"] for row in waiting] == sorted(row["asked"] for row in waiting)
    assert [row["answered"] for row in answered] == sorted((row["answered"] for row in answered), reverse=True)
    for row in (*waiting, *answered):
        assert set(row) == {"id", "asked", "question", "why", "answered", "answer", "source"}
        assert bool(row["answered"]) == bool(row["answer"]) and (ROOT / row["source"]).is_file(), row["id"]
        assert row["answered"] is None or row["asked"] <= row["answered"], row["id"]
    ids = [row["id"] for row in (*waiting, *answered)]
    assert len(ids) == len(set(ids))


def test_every_deviation_in_the_ledger_is_read(real) -> None:
    written = re.findall(r"^- \*\*(D-F\d+) ", (ROOT / LEDGER).read_text(encoding="utf-8"), re.MULTILINE)
    assert [row["id"] for row in real["deviations"]] == written and len(written) >= 9
    third = real["deviations"][2]
    assert third["title"] == "S1 至 S4 恢复冻结时的整理期排除" and third["note"].startswith("项目所有者 2026-12-23")


def test_what_cannot_be_read_is_unknown_and_not_empty(quant_ui_settings) -> None:
    unknown = {"goal": None, "decisions": None, "questions": None, "deviations": None}
    service = RegisterService(quant_ui_settings)
    assert {key: service.view()[key] for key in unknown} == unknown
    for name, text in ((REGISTER, "{"), (LEDGER, "no deviation here")):
        path = quant_ui_settings.project_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert {key: service.view()[key] for key in unknown} == unknown
    (quant_ui_settings.project_root / REGISTER).write_text(json.dumps({"decisions": []}), encoding="utf-8")
    assert service.view()["decisions"] == {"open": [], "answered": []}
