"""The owner's chart formulas for one stock: which files, which inputs, what is drawn and what is said."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from quantagent.factors import chart_formula as cf

from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from services.quant_api.services import market_day
from services.quant_api.services.chart_formulas import INDEX_ROOT, INDEX_TABLE, ChartFormulas
from tests.quant_ui.test_stock_history import DAYS, SYMBOL, _factors, _panel, _rows, runtime  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
#: Closes on the adjusted scale: 10, 11, 11, 12.
PICTURE = """/* 试验主图 */
M:MA(C,2),COLORRED,LINETHICK2;
大盘:INDEXC;
换手:=VOL/CAPITAL;
STICKLINE(C>REF(C,1),0,C,2,0),COLORRED;
涨:=C>REF(C,1);
DRAWTEXT(涨,C*1.1,'买');
DRAWICON(涨,C*0.9,1);
放量:=V>=4;
DRAWICON(放量,C*0.9,2);
换手值:换手,NODRAW;
"""


@pytest.fixture
def client(runtime):  # noqa: F811
    project = runtime.parent
    (project / "metric").mkdir()
    (project / "metric/试验主图.txt").write_text(PICTURE, encoding="utf-8")
    (project / "metric/分时.txt").write_text("T:=FORMATTIME(TIME);\n", encoding="utf-8")
    (project / "metric/坏.txt").write_text("A:=C;\nB:FOO(A);\n", encoding="utf-8")
    (project / "outside.txt").write_text("X:C;\n", encoding="utf-8")
    _panel(runtime, _rows(DAYS))
    _factors(runtime)
    settings = ApiSettings(project_root=project, runtime_root=runtime, cache_root=runtime / "cache", jobs_root=runtime / "jobs")
    with TestClient(create_app(settings)) as api:
        yield api


def _index(runtime, rows):  # noqa: F811
    path = runtime / INDEX_TABLE
    path.parent.mkdir(parents=True)
    pd.DataFrame([{"index_code": code, "trade_date": pd.Timestamp(day), "high": level, "low": level, "close": level, "quality_status": status}
                  for code, day, level, status in rows]).to_parquet(path, index=False)


def _shares(runtime, day, rows, read="2026-12-26T00:00:00+00:00"):  # noqa: F811
    folder = runtime / f"data/u0/pit_{day}_fund_forward/shares"
    folder.mkdir(parents=True)
    pd.DataFrame([{"symbol": SYMBOL, "available_at": pd.Timestamp(known), "effective_date": pd.Timestamp(known), "notice_date": pd.Timestamp(known),
                   "listed_a_shares": shares, "quality_status": "OK"} for known, shares in rows]).to_parquet(folder / "share_capital.parquet", index=False)
    (folder / "manifest.json").write_text(json.dumps({"retrieved_at": read}))


def _get(client, path, **options):
    answer = client.get(f"/api/market/{path}", **options)
    assert answer.status_code == 200, answer.text
    return answer.json()["data"]


def test_the_files_of_the_folder_are_listed_with_why_one_is_not_computed(client):
    found = {row["name"]: row for row in _get(client, "formulas")}
    assert list(found) == sorted(found) == ["分时", "坏", "试验主图"]
    assert (found["试验主图"]["computable"], found["试验主图"]["onPrice"], found["试验主图"]["ownerTitle"]) == (True, True, "试验主图")
    assert found["试验主图"]["ownerOutputs"] == ["M", "大盘", "换手值"] and {"index_close", "float_shares", "volume"} <= set(found["试验主图"]["needs"])
    assert found["分时"]["reason"] == "这是分时公式（用到 FORMATTIME），需要当天的分钟行情，这里不计算"
    assert found["坏"]["reason"].startswith("第 2 行：")
    assert not found["坏"]["computable"] and "不认识的函数 FOO" in found["坏"]["reason"]


def test_only_a_file_of_the_folder_is_computed(client):
    for name in ("../outside", "outside", "试验主图.txt", "/etc/hostname"):
        assert client.get(f"/api/market/stocks/{SYMBOL}/formula", params={"name": name}).status_code == 404
    assert _get(client, f"stocks/{SYMBOL}/formula?name=坏")["computable"] is False
    assert _get(client, "stocks/000001.SZ/formula?name=试验主图") is None


def test_lines_marks_and_signals_are_the_formulas_own(client, runtime):  # noqa: F811
    _index(runtime, [("000001", day, 3000.0 + i, "OK") for i, (day, *_) in enumerate(DAYS)] + [("399001", DAYS[0][0], 9.0, "OK")])
    _shares(runtime, "2026-12-20", [("2026-12-01", 100.0)])
    _shares(runtime, "2026-12-25", [("2026-12-01", 4000.0), ("2026-12-24", 8000.0)])
    said = _get(client, f"stocks/{SYMBOL}/formula?name=试验主图")
    assert said["dates"] == [day for day, *_ in DAYS] and said["lastDay"] == DAYS[-1][0]
    lines = {line["name"]: line for line in said["lines"]}
    assert [name for name, line in lines.items() if line["drawn"]] == ["M", "大盘"] and not lines["换手值"]["drawn"] and set(lines) == {"M", "大盘", "换手值"}
    assert lines["M"]["values"] == [None, 10.5, 11.0, 11.5] and lines["M"]["color"] == "COLORRED" and lines["M"]["width"] == 2
    assert lines["大盘"]["values"] == [3000.0, 3001.0, 3002.0, 3003.0]                 # a Shanghai stock reads the Shanghai index
    assert said["sticks"] == [{"color": "COLORRED", "width": 2.0, "hollow": False, "at": [1, 3], "from": [0.0, 0.0], "to": [11.0, 12.0]}]
    # the icon that shares the text's condition is not a second mark; the other one is named by its condition
    assert [(m["index"], m["ownerWord"], m["kind"], m["above"]) for m in said["marks"]] == [
        (1, "买", "text", True), (3, "买", "text", True), (0, "放量", "icon", False), (1, "放量", "icon", False), (2, "放量", "icon", False), (3, "放量", "icon", False)]
    assert [m["icon"] for m in said["marks"]] == [1, 1, 2, 2, 2, 2]     # the text takes the number of the icon beside it
    assert said["signals"][:3] == [{"date": DAYS[3][0], "ownerWord": "买", "icon": 1, "close": 12.0},
                                   {"date": DAYS[3][0], "ownerWord": "放量", "icon": 2, "close": 12.0},
                                   {"date": DAYS[2][0], "ownerWord": "放量", "icon": 2, "close": 11.0}]
    # volume and float shares on the adjusted scale, the float by the day it was known: 2000 / (4000 x 2) before the ex-date
    assert said["outputs"] == [{"name": "M", "value": 11.5}, {"name": "大盘", "value": 3003.0}, {"name": "换手值", "value": 0.25}]
    assert said["unknown"] == [] and said["notes"][:2] == ["流通股本按当天已经公布的数（股本表读取于 2026-12-26）",
                                                           "大盘指数用的是上证指数（000001），点位从 2026-12-21 到 2026-12-24"]
    assert not {"return", "winRate", "hitRate"} & set(said)


def test_what_cannot_be_known_is_said_with_its_days(client, runtime):  # noqa: F811
    _index(runtime, [("000001", DAYS[0][0], 3000.0, "OK"), ("000001", DAYS[1][0], 3001.0, "OK"), ("000001", DAYS[2][0], 9999.0, "SUSPECT")])
    said = _get(client, f"stocks/{SYMBOL}/formula?name=试验主图")
    lines = {line["name"]: line["values"] for line in said["lines"]}
    assert lines["大盘"] == [3000.0, 3001.0, None, None]                              # the doubted level is not used
    gaps = {gap["name"]: gap for gap in said["unknown"]}
    assert gaps["大盘"] == {"name": "大盘", "inputs": ["指数点位"], "count": 2, "from": DAYS[2][0], "to": DAYS[3][0]}
    assert gaps["换手值"]["inputs"] == ["流通股本"] and gaps["换手值"]["count"] == 4
    assert "没有这只股票的流通股本：用到换手和筹码的数值是空的" in said["notes"]


def test_without_the_index_table_the_page_is_told(client):
    said = _get(client, f"stocks/{SYMBOL}/formula?name=试验主图")
    assert "本机没有上证指数的点位：用到大盘的数值是空的" in said["notes"]


def test_the_english_answer_keeps_the_owners_words(client):
    english = {"Accept-Language": "en"}
    found = {row["name"]: row for row in _get(client, "formulas", headers=english)}
    assert found["分时"]["reason"] == "This is an intraday formula (it uses FORMATTIME): it needs the day's minute prices and is not computed here"
    assert found["试验主图"]["ownerTitle"] == "试验主图"
    said = _get(client, f"stocks/{SYMBOL}/formula?name=试验主图", headers=english)
    assert said["marks"][0]["ownerWord"] == "买" and said["signals"][0]["ownerWord"] == "买" and said["name"] == "试验主图"
    assert [gap["inputs"] for gap in said["unknown"] if gap["name"] == "换手值"] == [["Float shares"]]
    assert not any("复权" in note for note in said["notes"])


def test_what_is_no_file_in_the_folder_is_skipped(client, runtime):  # noqa: F811
    (runtime.parent / "metric/文件夹.txt").mkdir()
    listed = {row["name"] for row in _get(client, "formulas")}
    assert "试验主图" in listed and "文件夹" not in listed
    assert _get(client, f"stocks/{SYMBOL}/formula?name=试验主图")["computable"]


def test_a_damaged_factor_table_is_said_and_breaks_no_page(client, runtime):  # noqa: F811
    for path in runtime.glob("data/u0/pit*/adjust_factors*.parquet"):
        path.write_bytes(b"not a table")
    assert list(runtime.glob("data/u0/pit*/adjust_factors*.parquet"))
    daily = runtime / market_day.PANEL                   # the daily panel, which the page falls back to
    daily.parent.mkdir(parents=True)
    _rows(DAYS).assign(is_st=False, is_st_provenance="x", is_limit_up=0.0, is_limit_down=0.0).to_parquet(daily, index=False)
    said = _get(client, f"stocks/{SYMBOL}/formula?name=试验主图")
    assert not said["computable"] and said["reason"].startswith("这次计算要读的数据表读不出来")
    stock = client.get(f"/api/market/stocks/{SYMBOL}/local")
    assert stock.status_code == 200
    assert stock.json()["data"]["priceNotes"][0].startswith("全市场历史日线读不出来")


def test_the_owners_comments_stand_with_what_we_say_of_the_numbers(client, runtime):  # noqa: F811
    folder = runtime.parent / "metric"
    (folder / "主力吸筹.txt").write_text("/* 主力吸筹副图 */\n/* 由价量推算 */\n回测买点:=C>0;\nX:C;\n/* 不在开头 */\n", encoding="utf-8")
    said = _get(client, f"stocks/{SYMBOL}/formula?name=主力吸筹", headers={"Accept-Language": "en"})
    assert said["ownerComments"] == ["主力吸筹副图", "由价量推算"]
    assert [sentence.isascii() or "0" in sentence for sentence in said["about"]] == [True, True]
    said = _get(client, f"stocks/{SYMBOL}/formula?name=主力吸筹")
    assert said["about"] == ["由日K线的价和量估算的 0–100 指数，不是真实的资金流", "名字里带“回测”的是公式自己的输出（它记着自己的持仓）：这里没有运行过任何回测"]
    assert _get(client, f"stocks/{SYMBOL}/formula?name=试验主图")["about"] == []


def test_every_word_of_the_owners_files_has_its_english_and_every_drawn_word_its_side():
    table = json.loads((ROOT / "apps/quant-ui/src/vnext/market/formulaGloss.json").read_text(encoding="utf-8"))["words"]
    files = [path for path in sorted((ROOT / "metric").glob("*.txt")) if not path.stem.startswith("分时")]
    assert len(files) == 5
    for path in files:
        formula = cf.parse(path.read_text(encoding="utf-8"))
        drawn = {word for statement in formula.statements if statement.expr.op == "call" and statement.expr.value in ("DRAWTEXT", "DRAWICON")
                 for word in _words(statement.expr) if not word.startswith(("K线:", "核心:"))}
        for word in {path.stem, *formula.outputs, *drawn}:
            assert table.get(word, {}).get("en", "").isascii() and table[word]["en"], (path.stem, word)
        for word in drawn:
            assert table[word].get("side") in ("buy", "sell", "state"), (path.stem, word)


def _words(call):
    """What a drawing can write: a text's words, or the names in an icon's condition."""
    if call.value == "DRAWTEXT":
        return [call.args[2].value]
    names, stack = [], [call.args[0]]
    while stack:
        node = stack.pop()
        stack.extend(node.args)
        if node.op == "name":
            names.append(node.value)
    return ["·".join(dict.fromkeys(reversed(names)))]


def test_the_newest_finished_index_table_is_read_a_later_build_of_a_day_included(tmp_path):
    for name in ("2026-12-24", "2026-12-25", "2026-12-25b", "2026-12-26.part"):
        folder = tmp_path / INDEX_ROOT / name
        folder.mkdir(parents=True)
        (folder / "indexes.manifest.json").write_text("{}")
    formulas = ChartFormulas(tmp_path, tmp_path, None, None)
    assert formulas._index_table().parent.name == "2026-12-25b"

