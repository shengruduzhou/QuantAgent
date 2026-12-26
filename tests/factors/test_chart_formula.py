"""The owner's chart formulas: each function against numbers worked out by hand, what is refused, and no look-ahead."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.factors import chart_formula as cf

FOLDER = Path(__file__).resolve().parents[2] / "metric"
DAILY = ("操盘线压力", "一叉定生死", "主力吸筹", "主力资金流入", "成交量复合炮")
NAN = np.nan


def _read(name: str) -> cf.Formula:
    return cf.parse((FOLDER / f"{name}.txt").read_text(encoding="utf-8"))


def _bars(close, **columns) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    frame = {"open": close, "high": close, "low": close, "close": close, "volume": np.full(len(close), 100.0),
             "amount": close * 100}
    frame.update({name: np.asarray(values, dtype=float) for name, values in columns.items()})
    return pd.DataFrame(frame)


def _of(expression: str, close, **columns) -> np.ndarray:
    return cf.parse(f"X:{expression};").evaluate(_bars(close, **columns)).values["X"]


def _same(values: np.ndarray, expected) -> None:
    np.testing.assert_allclose(values, np.asarray(expected, dtype=float), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("expression, expected", [
    ("MA(C,3)", [NAN, NAN, 7 / 3, 11 / 3, 14 / 3]),
    ("EMA(C,3)", [1, 1.5, 2.75, 3.875, 4.4375]),            # Y = (2X + 2Y')/4, from the first value
    ("SMA(C,3,1)", [1, 4 / 3, 20 / 9, 85 / 27, 305 / 81]),  # Y = (X + 2Y')/3
    ("REF(C,2)", [NAN, NAN, 1, 2, 4]),
    ("REF(C,0)", [1, 2, 4, 5, 5]),
    ("HHV(C,3)", [NAN, NAN, 4, 5, 5]),
    ("LLV(C,3)", [NAN, NAN, 1, 2, 4]),
    ("HHV(C,0)", [1, 2, 4, 5, 5]),
    ("LLV(C,0)", [1, 1, 1, 1, 1]),
    ("SUM(C,2)", [NAN, 3, 6, 9, 10]),
    ("SUM(C,0)", [1, 3, 7, 12, 17]),
    ("COUNT(C>3,3)", [NAN, NAN, 1, 2, 3]),
    ("COUNT(C>3,0)", [0, 0, 1, 2, 3]),
    ("STD(C,3)", [NAN, NAN, math.sqrt(7 / 3), math.sqrt(7 / 3), math.sqrt(1 / 3)]),   # the sample deviation
    ("SLOPE(C,3)", [NAN, NAN, 1.5, 1.5, 0.5]),
    ("BARSLAST(C=2)", [NAN, 0, 1, 2, 3]),
    ("BARSLAST(C>9)", [NAN] * 5),
    ("UPNDAY(C,2)", [NAN, NAN, 1, 1, 0]),
    ("CROSS(C,3)", [0, 0, 1, 0, 0]),                  # not above now: no cross, whatever was before
    ("CROSS(3,C)", [NAN, 0, 0, 0, 0]),
    ("MAX(C,3)", [3, 3, 4, 5, 5]),
    ("MIN(C,3)", [1, 2, 3, 3, 3]),
    ("ABS(C-3)", [2, 1, 1, 2, 2]),
    ("IF(C>3,C,0-1)", [-1, -1, 4, 5, 5]),
    ("NOT(C>3)", [1, 1, 0, 0, 0]),
    ("CEILING(C/4)", [1, 1, 1, 2, 2]),
    ("CEILING(0-C/4)", [0, 0, -1, -1, -1]),
    ("DRAWNULL", [NAN] * 5),
    ("C/(C-2)", [-1, NAN, 2, 5 / 3, 5 / 3]),                # a division by zero has no value
])
def test_each_function(expression, expected) -> None:
    _same(_of(expression, [1, 2, 4, 5, 5]), expected)


def test_cross_counts_a_touch_and_then_above() -> None:
    _same(_of("CROSS(C,3)", [2, 3, 4, 3, 4]), [0, 0, 1, 0, 1])


def test_no_value_and_unknown_conditions() -> None:
    later = [NAN, NAN, 1, 0, 1]
    for expression, expected in (
            ("INDEXC>0 AND C>1", [0, NAN, 1, 0, 1]), ("INDEXC>0 OR C>1", [NAN, 1, 1, 1, 1]),
            ("IF(INDEXC>0,1,2)", [NAN, NAN, 1, 2, 1]), ("NOT(INDEXC)", [NAN, NAN, 0, 1, 0]),
            ("INDEXC=0", [NAN, NAN, 0, 1, 0]), ("COUNT(INDEXC,2)", [NAN, NAN, NAN, 1, 1]),
            ("BARSLAST(INDEXC)", [NAN, NAN, 0, 1, 0]), ("EMA(INDEXC,3)", [NAN, NAN, 1, 0.5, 0.75]),
            ("MA(INDEXC,3)", [NAN, NAN, NAN, NAN, 2 / 3])):
        _same(_of(expression, [1, 2, 4, 5, 5], index_close=later), expected)
    # a gap in the input of a recursion: no value there, and it goes on afterwards
    _same(_of("SMA(INDEXC,2,1)", [1, 1, 1], index_close=[4, NAN, 8]), [4, NAN, 6])
    _same(_of("BARSLAST(INDEXC)", [1, 1, 1], index_close=[1, NAN, 0]), [0, NAN, NAN])
    # a column that is not there has no value anywhere
    assert np.isnan(_of("CAPITAL", [1, 2])).all() and np.isnan(_of("INDEXH", [1, 2])).all()


def test_volume_and_float_are_in_lots() -> None:
    bars = {"volume": [500, 700], "float_shares": [10_000, 10_000], "amount": [5000, 14000]}
    _same(_of("VOL", [10, 20], **bars), [5, 7])
    _same(_of("CAPITAL", [10, 20], **bars), [100, 100])
    _same(_of("AMOUNT/VOL/100", [10, 20], **bars), [10, 20])
    _same(_of("VOL/CAPITAL*100", [10, 20], **bars), [5, 7])


@pytest.mark.parametrize("expression, expected", [
    ("1+2*3", 7), ("(1+2)*3", 9), ("2-3-4", -5), ("8/4/2", 1), ("-2*3+1", -5), ("2*-3", -6), ("1+1=2 AND 3<>4", 1),
    ("1>0 OR 1>0 AND 1<0", 1), ("(1>0 OR 1>0) AND 1<0", 0), ("1<2=1", 1), ("3>=3 AND 3<=2", 0),
])
def test_precedence(expression, expected) -> None:
    assert _of(expression, [1])[0] == expected


def test_statements_names_and_drawings() -> None:
    formula = cf.parse(
        "/* 一个副图 */\n{ 另一种注释 }\nn:=2;\n均线:ma(close,N),COLOR00FF00,LINETHICK2;\n 20,POINTDOT,COLORFFFFFF;\n隐藏:均线+1,NODRAW;\n"
        "STICKLINE(C>2,0,C,4,0),COLORRED;\nDRAWICON(c>2,\n  LOW*0.9, 7);\nDRAWTEXT(ISLASTBAR,HIGH,'说明: a; b');\n买:CROSS(C,2)")
    assert formula.title == "一个副图" and formula.outputs == ("均线", "隐藏", "买") and formula.constants["N"] == 2
    result = formula.evaluate(_bars([1, 2, 4]))
    line, level, hidden, _ = result.lines
    assert (line.name, line.color, line.width, line.drawn) == ("均线", "COLOR00FF00", 2, True)
    _same(line.values, [NAN, 1.5, 3])
    assert level.name is None and level.styles == ("POINTDOT",) and list(level.values) == [20, 20, 20]
    assert not hidden.drawn
    stick, icon, caption = result.drawings
    assert stick.kind == "stick" and list(stick.at) == [False, False, True] and stick.price2[2] == 4
    assert (stick.width, stick.hollow, stick.color) == (4, 0, "COLORRED")
    assert icon.icon == 7 and list(icon.at) == [False, False, True] and icon.condition == ("c",)
    assert caption.caption and caption.text == "说明: a; b" and list(caption.at) == [False, False, True]
    assert list(result.values) == ["n", "均线", "隐藏", "买"]


def test_the_owners_files_are_read() -> None:
    for name in DAILY:
        formula = _read(name)
        assert formula.title.startswith(name[:3]) and formula.outputs, name
        assert formula.on_price == (name == "操盘线压力")
    assert {"index_close", "index_high", "index_low", "float_shares", "chips"} <= _read("操盘线压力").needs()
    assert "chips" not in _read("成交量复合炮").needs()
    assert _read("主力资金流入").needs("主力资金") == {"close", "high", "low"}
    assert {"index_close", "index_high", "index_low"} <= _read("主力资金流入").needs("大盘资金")
    for name in ("分时主图_AI多因子做T", "分时雷达_AI多因子做T"):
        with pytest.raises(cf.FormulaRefused, match="分时公式.*当天的分钟行情"):
            _read(name)


@pytest.mark.parametrize("name", sorted(cf._SEES_LATER))
def test_a_function_that_sees_later_bars_is_refused(name) -> None:
    with pytest.raises(cf.FormulaRefused, match=f"第 2 行.*{name}.*未来函数") as refused:
        cf.parse(f"A:=C;\nB:{name}(A,5);")
    assert refused.value.line == 2


@pytest.mark.parametrize("text, reason", [
    ("A:=C;\n\nB:MYSTERY(A,5);", "第 3 行：不认识的函数 MYSTERY"),
    ("B:C+未知;", "不认识的名称 未知"),
    ("B:REF(C,0-1);", "以后的数据"),
    ("B:REF(C,-3);", "以后的数据"),
    ("N:=-2;\nB:REF(C,N);", "以后的数据"),
    ("B:REF(C,BARSLAST(C>1));", "周期必须是常数"),
    ("B:MA(C,0);", "不小于 1 的整数"),
    ("B:MA(C,2.5);", "整数"),
    ("B:SMA(C,3,4);", "权重"),
    ("B:COST(101);", "0 到 100"),
    ("B:MA(C);", "要 2 个参数"),
    ("B:IF(ISLASTBAR,C,0);", "ISLASTBAR"),
    ("B:C;\nB:H;", "定义了两次"),
    ("CLOSE:=1;", "内置名称"),
    ("B:C,FANCY;", "不认识的画线写法"),
    ("B:C[1];", "不认识的符号"),
    ("B:C，COLORRED;", "不认识的符号"),
    ("B:C+;", "这里不应当出现"),
    ("B:MA(C,5;", r"应当是 \)"),
    ("B:C D:H;", "应当是 ;"),
    ("X:DRAWTEXT(C>1,C,'a');", "不能起名"),
    ("B:'text';", "文字只能写在 DRAWTEXT"),
    ("/* only a comment */", "没有公式"),
])
def test_what_is_not_understood_is_refused(text, reason) -> None:
    with pytest.raises(cf.FormulaRefused, match=reason):
        cf.parse(text)


def _market(days: int = 420, seed: int = 7) -> pd.DataFrame:
    """A made-up stock and index; only tests use it."""
    random = np.random.default_rng(seed)
    close = 20 * np.exp(np.cumsum(random.normal(0, 0.025, days)))
    open_ = close * np.exp(random.normal(0, 0.012, days))
    high = np.maximum(open_, close) * (1 + random.uniform(0, 0.02, days))
    low = np.minimum(open_, close) * (1 - random.uniform(0, 0.02, days))
    volume = np.round(random.lognormal(15, 0.6, days), -2)
    index = 3000 * np.exp(np.cumsum(random.normal(0, 0.012, days)))
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close, "volume": volume, "amount": volume * (high + low + close) / 3,
        "float_shares": np.full(days, 2e8), "index_close": index, "index_high": index * 1.01, "index_low": index * 0.99})


@pytest.mark.parametrize("name", DAILY)
def test_no_look_ahead(name) -> None:
    formula, bars = _read(name), _market()
    whole = formula.evaluate(bars)
    for cut in (1, 37, 130, 301, len(bars) - 1):
        part = formula.evaluate(bars.iloc[:cut])
        for key, values in part.values.items():
            np.testing.assert_array_equal(values, whole.values[key][:cut], err_msg=f"{name} {key} cut at {cut}")
        for line, full in zip(part.lines, whole.lines):
            np.testing.assert_array_equal(line.values, full.values[:cut], err_msg=f"{name} {line.name}")
        for drawing, full in zip(part.drawings, whole.drawings):
            if drawing.caption:          # a caption stands on the last bar, wherever that is
                continue
            np.testing.assert_array_equal(drawing.at, full.at[:cut], err_msg=f"{name} line {drawing.line}")
            np.testing.assert_array_equal(drawing.price[drawing.at], full.price[:cut][drawing.at])


@pytest.mark.parametrize("name", DAILY)
def test_the_owners_files_give_numbers(name) -> None:
    formula = _read(name)
    result = formula.evaluate(_market())
    for output in formula.outputs:
        if output not in ("买点输出", "卖点输出"):   # DRAWNULL where there is no signal
            assert not np.isnan(result.values[output][-100:]).any(), output
    assert any(drawing.at.any() for drawing in result.drawings if not drawing.caption)


def test_without_the_index_only_what_rests_on_it_is_empty() -> None:
    bars = _market().drop(columns=["index_high", "index_low"])
    result = _read("主力资金流入").evaluate(bars)
    assert np.isnan(result.values["大盘资金"]).all()
    assert not np.isnan(result.values["主力资金"][-100:]).any() and not np.isnan(result.values["机构线"][-100:]).any()


# -- the chip model ------------------------------------------------------------

def _chips(low, high, average, turnover) -> cf.Chips:
    return cf.Chips(*(np.asarray(each, dtype=float) for each in (high, low, average, turnover)))


def test_chips_by_hand() -> None:
    # day 1 all at 10; day 2 a quarter of the float changes hands at 20
    chips = _chips([10, 20], [10, 20], [10, 20], [0.9, 0.25])
    step = 10 * (math.exp(cf.CHIP_STEP) - 1)
    assert chips.winner(np.array([9.0, 9.0]))[1] == 0
    assert chips.winner(np.array([10 + step, 10 + step]))[1] == pytest.approx(0.75)
    assert chips.winner(np.array([21.0, 21.0]))[1] == pytest.approx(1.0)
    assert chips.cost(50)[1] == pytest.approx(10, abs=step)
    assert chips.cost(80)[1] == pytest.approx(20, abs=2 * step)
    # a triangle from 10 to 12 with its peak at 11
    one = _chips([10], [12], [11], [0.5])
    assert one.winner(np.array([11.0]))[0] == pytest.approx(0.5, abs=2e-3)
    assert one.winner(np.array([10.5]))[0] == pytest.approx(0.125, abs=2e-3)
    assert one.cost(50)[0] == pytest.approx(11, abs=0.01)


def test_chips_stay_within_bounds() -> None:
    bars = _market(200)
    chips = _chips(bars.low, bars.high, bars.amount / bars.volume, bars.volume / bars.float_shares * 10)
    winners = [chips.winner(bars.close.to_numpy() * k) for k in (0.5, 0.9, 1.0, 1.1, 2.0)]
    for below, above in zip(winners, winners[1:]):
        assert (below <= above + 1e-12).all()
    assert min(w.min() for w in winners) >= 0 and max(w.max() for w in winners) <= 1
    costs = [chips.cost(p) for p in (0, 5, 50, 95, 100)]
    for below, above in zip(costs, costs[1:]):
        assert (below <= above + 1e-12).all()
    assert (costs[0] >= bars.low.cummin() * 0.998).all() and (costs[-1] <= bars.high.cummax() * 1.002).all()
    np.testing.assert_allclose(chips.winner(costs[2]), 0.5, atol=1e-9)


def test_chips_do_not_depend_on_the_scale_of_the_prices() -> None:
    bars = _market(200)
    scaled = bars.assign(**{c: bars[c] * 0.3137 for c in ("open", "high", "low", "close")}, volume=bars.volume / 0.3137,
                         float_shares=bars.float_shares / 0.3137)
    formula = cf.parse("W:WINNER(C); M:COST(50); R:M/C;")
    one, other = formula.evaluate(bars).values, formula.evaluate(scaled).values
    np.testing.assert_allclose(one["W"], other["W"], atol=1e-9)
    np.testing.assert_allclose(one["R"], other["R"], rtol=1e-9)


def test_chips_stop_where_the_float_is_unknown() -> None:
    chips = _chips([9, 9, 9, 9], [11, 11, 11, 11], [10, 10, 10, 10], [NAN, 0.1, NAN, 0.1])
    out = chips.winner(np.full(4, 12.0))
    assert np.isnan(out[[0, 2, 3]]).all() and out[1] == pytest.approx(1.0)
    assert np.isnan(_of("WINNER(C)", [1, 2])).all()


def test_turnover_above_the_float_replaces_every_holder() -> None:
    chips = _chips([10, 20], [10, 20], [10, 20], [1.0, 1.5])
    assert list(chips.winner(np.array([19.0, 19.0]))) == [1.0, 0.0]
    assert chips.cost(1)[1] == pytest.approx(20, rel=cf.CHIP_STEP) and chips.winner(np.array([21.0, 21.0]))[1] == pytest.approx(1.0)


def test_the_triangle_has_its_peak_at_the_average_price() -> None:
    # from 10 to 12 with the peak at 11.8: below 11 lies (11-10)^2 / (2 * 1.8) of it; with the peak in the middle, half
    assert _chips([10], [12], [11.8], [0.5]).winner(np.array([11.0]))[0] == pytest.approx(1 / 3.6, abs=2e-3)


def test_chips_built_from_bars_have_their_average_price_in_yuan() -> None:
    bars = {"high": [12.0], "low": [10.0], "volume": [1000.0], "amount": [11800.0], "float_shares": [5000.0]}
    assert _of("WINNER(C)", [11.0], **bars)[0] == pytest.approx(1 / 3.6, abs=2e-3)   # 11800 yuan for 1000 shares


def test_the_float_is_the_last_one_published() -> None:
    bars = {"float_shares": [NAN, 1000.0, NAN, 4000.0, NAN], "volume": [100.0] * 5}
    _same(_of("CAPITAL", [10] * 5, **bars), [NAN, 10, 10, 40, 40])
    result = cf.parse("W:WINNER(C);").evaluate(_bars([10] * 5, **bars))
    assert result.chips_from == 1 and np.isnan(result.values["W"][0]) and not np.isnan(result.values["W"][1:]).any()
    assert result.unknown == (cf.Gap("W", ((0, 0),), ("float",)),)


@pytest.mark.parametrize("expression, expected", [
    ("SUM(INDEXC,0)", [NAN, 1, NAN, 3, 7]), ("HHV(INDEXC,0)", [NAN, 1, NAN, 2, 4]),
    ("LLV(INDEXC,0)", [NAN, 1, NAN, 1, 1]), ("COUNT(INDEXC>1,0)", [NAN, 0, NAN, 1, 2]),
])
def test_what_runs_from_the_start_goes_on_after_a_gap(expression, expected) -> None:
    _same(_of(expression, [1] * 5, index_close=[NAN, 1, NAN, 2, 4]), expected)


def test_upnday_is_false_once_a_bar_did_not_rise_even_beside_an_unknown_one() -> None:
    _same(_of("UPNDAY(INDEXC,3)", [1] * 8, index_close=[1, 2, NAN, 3, 2, 3, 4, 5]), [NAN, NAN, NAN, NAN, 0, 0, 0, 1])
    _same(_of("UPNDAY(C,1)", [1, 2, 2]), [NAN, 1, 0])
    assert np.isnan(_of("UPNDAY(C,5000)", [1, 2, 3])).all()


def test_the_result_says_what_is_unknown_and_for_lack_of_which_input() -> None:
    formula = cf.parse("大盘:MA(INDEXC,2);\n换手:VOL/CAPITAL*100;\n收:C;\n买:=INDEXC>0 AND CAPITAL>0;\nDRAWICON(买,L,1);")
    index, floats = [1.0] * 6, [NAN, 1000.0, 1000, 1000, 1000, 1000]
    index[3] = NAN
    result = formula.evaluate(_bars([10] * 6, index_close=index, float_shares=floats))
    assert {(gap.name, gap.spans, gap.inputs) for gap in result.unknown} == {
        ("大盘", ((3, 4),), ("index",)), ("换手", ((0, 0),), ("float",)),        # the first bar of 大盘 is its warm-up
        ("买", ((0, 0), (3, 3)), ("index", "float"))}
    assert list(result.drawings[0].at) == [False, True, True, False, True, True]     # nothing was made up to find that out
    assert formula.evaluate(_bars([10] * 6, index_close=[1.0] * 6, float_shares=[1000.0] * 6)).unknown == ()


def test_a_gap_names_only_the_input_that_is_the_reason_for_it() -> None:
    """The float is missing on the first day, where the condition never reads it; the index is missing on the fourth."""
    bars = _bars([10] * 6, index_close=[1, 1, 1, NAN, 1, 1], float_shares=[NAN, 1000, 1000, 1000, 1000, 1000])
    result = cf.parse("Y:INDEXC+IF(C>0,1,CAPITAL);").evaluate(bars)
    assert result.unknown == (cf.Gap("Y", ((3, 3),), ("index",)),)


def test_a_file_may_ask_the_chips_only_so_much() -> None:
    lines = [f"A{k}:COST({k});" for k in range(cf.MOST_CHIPS)]
    cf.parse("".join(lines) + "again:COST(3);")                       # the same question twice is one walk
    with pytest.raises(cf.FormulaRefused, match="超过 40 个"):
        cf.parse("".join(lines) + "one:WINNER(C);")


def test_the_signals_an_unknown_day_takes_away_are_named() -> None:
    bars = _market()
    bars.loc[300, "index_close"] = NAN
    formula = _read("操盘线压力")
    whole, holed = formula.evaluate(_market()), formula.evaluate(bars)
    assert whole.unknown == ()
    for name, key in (("卖点输出", "卖点输出"), ("K状态", "顶部评分")):
        lost = np.isnan(holed.values[key]) & ~np.isnan(whole.values[key])
        if lost.any():
            assert any(gap.name == key and gap.inputs == ("index",) for gap in holed.unknown), key
    assert {gap.inputs for gap in holed.unknown} == {("index",)}
    assert all(first >= 300 for gap in holed.unknown for first, _ in gap.spans)


@pytest.mark.parametrize("text, reason", [
    ("A:=C;\nB:" + "(" * 200 + "C" + ")" * 200 + ";", "第 2 行：括号、负号和函数套了超过"),
    ("A:=C;\nB:" + "-" * 3000 + "C;", "第 2 行：括号、负号和函数套了超过"),
    ("A:=C;\nB:" + " OR ".join(["C>1"] * 1000) + ";", "第 2 行：一个式子里连起来的运算超过"),
    ("A:=C;\nB:C+" + "9" * 400 + ";", "第 2 行：这个数字太大了"),
    ("A:=C;\nB:SLOPE(C,100000000000);", "第 2 行：SLOPE 的周期超过 5000"),
    ("A:=C;\nB:UPNDAY(C,100000000);", "第 2 行：UPNDAY 的周期超过 5000"),
    ("A:=C;\nB:MA(C,1" + "0" * 200 + "*1" + "0" * 200 + ");", "第 2 行：MA 的参数不是一个有限的数"),
    ("A:=C;\nDRAWICON(C>1,C,1" + "0" * 200 + "*1" + "0" * 200 + ");", "第 2 行.*必须是常数"),
    ("A:=C;\nB:C;{" + "{" * 90_000, "第 2 行：从这里开始的注释 \\{ 没有结束"),
    ("A:=C;\n" + "/*" * 40_000, "第 2 行：从这里开始的注释 /\\* 没有结束"),
    ("A:=C;\n" + "B:C;" * 30_000, "第 2 行：文件超过 100000 个字符"),
    ("A:=C;\n" + "C;" * 1001, "第 2 行：语句超过 1000 句"),
])
def test_a_file_that_would_exhaust_the_machine_is_refused(text, reason) -> None:
    started = time.monotonic()
    with pytest.raises(cf.FormulaRefused, match=reason):
        cf.parse(text)
    assert time.monotonic() - started < 2


def test_the_limits_leave_room_for_long_formulas() -> None:
    deep = "IF(C>1," * 30 + "C" + ",0)" * 30
    assert _of(deep + "+" + "+".join(["C"] * 100), [2.0])[0] == 202


# -- one scale -----------------------------------------------------------------

def _ex_date() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ten for ten on the third day: the price halves, shares and trading double."""
    raw = pd.DataFrame({
        "symbol": "600000.SH", "trade_date": pd.date_range("2026-03-02", periods=4),
        "open": [20.0, 22, 11, 12], "high": [20.0, 22, 11, 12], "low": [20.0, 22, 11, 12], "close": [20.0, 22, 11, 12],
        "volume": [1000.0, 1000, 2000, 2000], "amount": [20000.0, 22000, 22000, 24000],
        "float_shares": [1e5, 1e5, 2e5, 2e5]})
    factors = pd.DataFrame({"symbol": "600000.SH", "effective_date": pd.to_datetime(["1900-01-01", "2026-03-04"]),
                            "hfq_factor": [1.0, 2.0]})
    return raw, factors


def test_one_scale_at_an_ex_date() -> None:
    raw, factors = _ex_date()
    bars = cf.one_scale(raw, factors)
    assert list(bars.close) == [10, 11, 11, 12] and list(bars.volume) == [2000] * 4
    assert list(bars.amount) == [20000, 22000, 22000, 24000] and list(bars.float_shares) == [2e5] * 4
    result = cf.parse("均价:AMOUNT/VOL/100; 差:CLOSE-均价; HSL:VOL/CAPITAL*100; V2:MA(VOL,2);").evaluate(bars)
    _same(result.values["差"], [0, 0, 0, 0])         # on the raw scale of volume this is -10 before the ex-date
    _same(result.values["HSL"], [1, 1, 1, 1])        # the day's turnover is unchanged
    _same(result.values["V2"][1:], [20, 20, 20])     # no jump of the volume at the issue
    # before the ex-date the same file gives the same averages, on the scale of that day
    earlier = cf.one_scale(raw.iloc[:2], factors)
    assert list(earlier.close) == [20, 22] and list(earlier.volume) == [1000, 1000]


def test_one_scale_wants_the_stocks_own_factors() -> None:
    raw, factors = _ex_date()
    with pytest.raises(ValueError, match="adjustment factors"):
        cf.one_scale(raw, factors.assign(symbol="000001.SZ"))
    assert cf.one_scale(raw.iloc[:0], factors).empty
