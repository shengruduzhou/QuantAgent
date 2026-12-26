"""Figures whose last digits stand on the next line of the filing."""
from __future__ import annotations

import pytest

from quantagent.data.ashare import broken_figures
from quantagent.data.ashare.broken_figures import completed
from quantagent.data.ashare.filing_values import parse_main_table

REPORT = """五、主要会计数据和财务指标
单位：元
2022年 2021年 本年比上年增减 2020年
营业收入（元） 1,404,317,321.55 1,320,482,001.10 6.35% 1,220,482,001.10
归属于上市公司股东的净利润（元） 81,436,038.82 80,482,001.10 1.19% 70,482,001.10
经营活动产生的现金流量净额（元） 91,436,038.82 90,482,001.10 1.05% 80,482,001.10
2022年末 2021年末 本年末比上年末增减 2020年末
总资产（元） 2,701,436,038.82 2,600,482,001.10 3.88% 2,500,482,001.10
归属于上市公司股东的净资产（元） {equity} 6.67% 600,482,001.10
第十节 其他
"""


def _found(equity: str) -> tuple[float, dict]:
    text = REPORT.format(equity=equity)
    return parse_main_table(text, "annual")["equity_parent"]["blind"], completed(text, "annual")


@pytest.mark.parametrize("printed, kind", [
    ("701,436,038.\n82\n657,622,401.\n17\n", "after the dot"), ("701,436,038.\n82 657,622,401.17", "after the dot"),
    ("701,436,038.8\n2 \n657,622,401.17", "after the first decimal"), ("701,436,038\n.82 \n657,622,401\n.17 \n", "before the dot")])
def test_the_rest_of_a_figure_is_taken_from_the_next_line(printed, kind):
    now, found = _found(printed)
    assert now in (701436038.0, 701436038.8)                                              # what the reader of the filings gives
    assert found == {"equity_parent": {"printed": now, "value": 701436038.82, "how": kind}}


@pytest.mark.parametrize("printed", [
    "701,436,038. 657,622,401.17",                         # another figure of the same line comes first
    "701,436,038.\n\n657,622,401.\n17 "])                  # the rest is not there
def test_a_rest_that_is_not_certain_is_left_alone_and_named(printed):
    now, found = _found(printed)
    assert now == 701436038.0 and found == {"equity_parent": {"printed": now, "value": None, "how": "left: the rest is not on the next line"}}


@pytest.mark.parametrize("printed", ["701,436,038.82\n17\n657,622,401.17", "701,436,038.82 657,622,401.17", "701,436,038.8 657,622,401.17",
                                     "701,436,038.8\n6.67% 657,622,401.17", "701,436,038.8\n6% 657,622,401.17", "701,436,038\n.6 % 657,622,401.17", "701,436,038.8\n657,622,401.17"])
def test_a_whole_figure_stays_as_it_is(printed):
    now, found = _found(printed)
    assert now is not None and found == {}


@pytest.mark.parametrize("printed", ["701,436,038.\n12月31日 657,622,401.17", "701,436,038.\n10、其他 657,622,401.17", "701,436,038.\n10 、其他 657,622,401.17",
                                     "701,436,038.8\n3 注 657,622,401.17", "701,436,038.\n82\u3000元 657,622,401.17"])
def test_the_beginning_of_a_line_of_words_is_not_the_rest_of_a_figure(printed):
    now, found = _found(printed)
    assert now in (701436038.0, 701436038.8) and all(cell["value"] is None for cell in found.values())


def test_a_rest_before_a_line_of_words_is_taken():
    assert _found("701,436,038.\n82\n归属于 657,622,401.17")[1]["equity_parent"]["value"] == 701436038.82


@pytest.mark.parametrize("old, new, unit, taken", [
    (100.0, 100.82, 1.0, True), (-100.0, -100.82, 1.0, True), (100.0, -100.82, 1.0, False),                      # another sign
    (100.0, 101.0, 1.0, False), (100.0, 199.0, 1.0, False), (100.0, 100.0, 1.0, False), (100.82, 100.0, 1.0, False)])  # more than decimals, nothing, or less
def test_only_the_old_figure_with_more_decimals_is_taken(monkeypatch, old, new, unit, taken):
    read = iter([old, new, new, new])
    monkeypatch.setattr(broken_figures, "_read", lambda *a: {"equity_parent": {"blind": next(read), "unit": unit, "snippet": "x"}})
    assert ("equity_parent" in completed("701,436,038.\n82", "annual")) == taken


def test_digits_before_the_dot_are_never_changed():
    for printed in ("701,436\n,038.82 657,622,401.17", "701,436,\n038.82 657,622,401.17", "7\n01,436,038.82 657,622,401.17"):
        assert "equity_parent" not in _found(printed)[1]


def test_only_the_three_figures_of_the_items_are_read_again():
    text = REPORT.format(equity="701,436,038.82 657,622,401.17").replace("1,404,317,321.55", "1,404,317,321.\n55").replace("2,701,436,038.82", "2,701,436,038.\n82")
    assert set(completed(text, "annual")) == {"total_assets"}


def test_a_document_without_a_table_gives_nothing():
    assert completed("", "annual") == {} and completed("701,436,038.\n82", "annual") == {}
