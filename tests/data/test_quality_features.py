"""Rules of the S4 quality figures: each test breaks one input and expects that rule, and only it, to say no."""

from __future__ import annotations

import copy
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import quality_features as qf
from quantagent.data.ashare.quality_filings import full_reports, read_statements
from scripts import u0_quality_features as program

NAMES = [f"{600000 + i}.SH" for i in range(100)]
QUARTERS = pd.to_datetime([f"{y}-{md}" for y in range(2021, 2027) for md in ("03-31", "06-30", "09-30", "12-31")])
FILED_ON = {3: "04-20", 6: "08-20", 9: "10-20", 12: "04-20"}


def _filed(quarter: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(f"{quarter.year + (quarter.month == 12)}-{FILED_ON[quarter.month]}")


def _amounts(quarter: pd.Timestamp) -> pd.DataFrame:
    i = np.arange(len(NAMES), dtype=float)
    revenue = 1000 + 10 * i
    rows = pd.DataFrame({"symbol": NAMES, "period_end": quarter, "net_profit": (quarter.month / 3) * (10 + i),
                         "net_profit_parent": (quarter.month / 3) * (9 + i), "revenue": revenue,
                         "operating_cost": revenue * (0.3 + i / 200 + quarter.month / 1000),
                         "equity_begin": 2000.0, "equity_end": 2100.0})
    if quarter == pd.Timestamp("2026-03-31"):          # two names whose last figure in the frozen file is empty
        rows.loc[8:9, "equity_end"] = -9000.0
    return pd.concat([rows, qf.figures(rows[list(qf.AMOUNTS)])], axis=1)


PERPETUAL = 300.0           # other equity instruments of every name but the first ten
WITH_THEM = NAMES[10:]


def _other() -> pd.DataFrame:
    days = pd.to_datetime(["2025-12-31", "2026-06-30", "2026-09-30"])
    out = pd.MultiIndex.from_product([NAMES, days], names=["symbol", "period_end"]).to_frame(index=False)
    return out.assign(amount=np.where(out["symbol"].isin(WITH_THEM), PERPETUAL, 0.0))


def _as_community(source: pd.DataFrame) -> pd.DataFrame:
    """In the new quarters the community file leaves other equity instruments out of the equity."""
    out, less = source.copy(), np.where(source["symbol"].isin(WITH_THEM), PERPETUAL, 0.0)
    without = qf.figures(source.assign(equity_begin=source["equity_begin"] - less, equity_end=source["equity_end"] - less)[
        list(qf.AMOUNTS)])["roe"]
    out["roe"] = out["roe"].where(out["period_end"] < "2026-06-30", without)
    return out


@pytest.fixture(scope="module")
def sound() -> dict:
    quarters = [q for q in QUARTERS if q <= pd.Timestamp("2026-09-30")]
    source = pd.concat([_amounts(q).assign(notice=_filed(q), version=_filed(q)) for q in quarters], ignore_index=True)
    ours = source[source["period_end"] <= "2026-03-31"].rename(columns={"notice": "announce_date"})[
        ["symbol", "period_end", "announce_date", *qf.FIGURES]]
    sessions = pd.bdate_range("2022-01-03", "2026-12-21")
    days = pd.MultiIndex.from_product([NAMES, sessions], names=["symbol", "trade_date"]).to_frame(index=False)
    past = days[days["trade_date"] <= qf.LAST_FROZEN].reset_index(drop=True)
    frozen = qf.as_first_built(past, ours)[["symbol", "trade_date", *qf.FIGURES]]
    return {"frozen": frozen, "names": NAMES, "quarterly": ours.reset_index(drop=True), "a": _as_community(source),
            "b": source.copy(), "s": source.copy(),
            "readings": source[source["period_end"] >= "2026-06-30"].assign(why="read", filed=pd.NaT),
            "first_filings": pd.DataFrame({"symbol": NAMES[:3], "period_end": pd.Timestamp("2026-06-30")}),
            "first_annual": pd.Series(2000.0, index=NAMES), "other_equity": _other(),
            "filed": pd.DataFrame({"symbol": source["symbol"], "report_period": source["period_end"],
                                   "filed": source["notice"], "revised": pd.NaT}),
            "sessions": days[days["trade_date"] > qf.LAST_FROZEN].reset_index(drop=True)}


def _tables(data: dict) -> dict:
    return program.compare(data)[0]


def _drawn(data: dict, group: str, quarter: pd.Timestamp) -> list[str]:
    return program.samples(data, *program.compare(data))[group][quarter]


def _failed(data: dict) -> set[str]:
    return {name for name, rule in program.check(data)[0].items() if not rule["passed"]}


def _cells(frame: pd.DataFrame, quarter: str, names: list[str], column: str = "period_end") -> pd.Series:
    return (frame[column] == pd.Timestamp(quarter)) & frame["symbol"].isin(names)


def test_sound_data_passes_every_rule(sound):
    rules, events, daily = program.check(sound)
    assert {name for name, rule in rules.items() if rule["passed"]} == {f"R{i}" for i in range(1, 9)} | {"R3b"}
    assert rules["R3b"]["names"] == 0 and rules["R2"]["only_by_the_second_definition"] == {"2026-06-30": 90, "2026-09-30": 90}
    one = daily[daily["symbol"] == NAMES[3]].set_index("trade_date")["roe"]
    june = _amounts(pd.Timestamp("2026-06-30")).set_index("symbol")["roe"][NAMES[3]]
    march = _amounts(pd.Timestamp("2026-03-31")).set_index("symbol")["roe"][NAMES[3]]
    assert rules["R7"]["jumped"] == [] and daily[daily["trade_date"] == "2026-08-19"]["roe"].isna().sum() == 2
    assert one["2026-08-19"] == march and one["2026-08-20"] == june      # from its publication day, not before


def _break(data: dict, how: str) -> dict:
    data = {k: v.copy() if hasattr(v, "copy") else copy.copy(v) for k, v in data.items()}
    if how == "another definition":
        data["a"].loc[_cells(data["a"], "2025-06-30", NAMES[:4]), "net_margin"] += 0.06
    elif how == "three names far off":
        data["a"].loc[_cells(data["a"], "2025-06-30", NAMES[:3]), "net_margin"] = 1e6
    elif how == "two versions, too few comparable":
        data["b"].loc[_cells(data["b"], "2026-03-31", NAMES[:21]), "version"] = pd.Timestamp("2026-09-01")
    elif how == "community differs in June":
        data["a"].loc[_cells(data["a"], "2026-06-30", NAMES[:4]), "gross_margin"] += 0.06
    elif how == "sina has no figure in September":
        data["s"].loc[_cells(data["s"], "2026-09-30", NAMES[:4]), "roe"] = np.nan
    elif how == "another publication day":
        data["a"].loc[_cells(data["a"], "2026-06-30", NAMES[:3]), "notice"] += pd.Timedelta(days=1)
    elif how == "delisted, and the community file has no row":
        data["filed"] = data["filed"][~_cells(data["filed"], "2026-06-30", NAMES[:1], "report_period")]
        data["a"] = data["a"][~_cells(data["a"], "2026-06-30", NAMES[:1])]
    elif how == "two wrong figures against the filings":
        for quarter in qf.NEW_QUARTERS:
            data["readings"].loc[_cells(data["readings"], str(quarter.date()), _drawn(data, "A", quarter)[:1]), "net_margin"] += 0.06
    elif how == "two wrong returns in the second sample":
        for quarter in qf.NEW_QUARTERS:
            data["readings"].loc[_cells(data["readings"], str(quarter.date()), _drawn(data, "B", quarter)[:1]), "roe"] += 0.06
    elif how == "one sampled filing not read":
        data["readings"] = data["readings"][~_cells(data["readings"], "2026-06-30", _drawn(data, "A", qf.JUNE)[:1])]
    elif how == "two filings of the second sample not read":
        data["readings"] = data["readings"][~_cells(data["readings"], "2026-06-30", _drawn(data, "B", qf.JUNE)[:2])]
    elif how == "too few names for the second sample":
        data["other_equity"].loc[data["other_equity"]["symbol"].isin(NAMES[25:]), "amount"] = 0.0
        data["a"] = data["a"].copy()
        plain = data["a"]["symbol"].isin(NAMES[25:])
        data["a"].loc[plain, "roe"] = data["b"].loc[plain, "roe"]
    elif how == "reports arrive after the deadline":
        for k, column in (("a", "notice"), ("b", "notice"), ("b", "version")):
            data[k].loc[_cells(data[k], "2026-06-30", NAMES[:6]), column] = pd.Timestamp("2026-09-02")
        chosen = _cells(data["filed"], "2026-06-30", NAMES[:6], "report_period")
        data["filed"].loc[chosen, "filed"] = pd.Timestamp("2026-09-02")
    elif how == "the frozen file is another one":
        data["frozen"].loc[7, "roe"] += 0.0001
    elif how == "values jump without a report":
        # the first program took the restated older quarter because it came later
        annual = data["quarterly"][_cells(data["quarterly"], "2025-12-31", NAMES[:2])]
        data["quarterly"] = pd.concat([data["quarterly"], annual.assign(announce_date=pd.Timestamp("2026-05-11"))],
                                      ignore_index=True)
        past = data["frozen"][["symbol", "trade_date"]]
        data["frozen"] = qf.as_first_built(past, data["quarterly"])[["symbol", "trade_date", *qf.FIGURES]]
    return data


@pytest.mark.parametrize("how,rules", [
    ("another definition", {"R1"}), ("three names far off", {"R1"}), ("two versions, too few comparable", {"R1"}),
    ("community differs in June", {"R2"}), ("sina has no figure in September", {"R2"}),
    ("another publication day", {"R3"}), ("delisted, and the community file has no row", {"R3"}),
    ("two wrong figures against the filings", {"R4"}), ("two wrong returns in the second sample", {"R4"}),
    ("one sampled filing not read", {"R4"}), ("two filings of the second sample not read", {"R4"}),
    ("too few names for the second sample", {"R4"}),
    ("reports arrive after the deadline", {"R5"}), ("the frozen file is another one", {"R6"}),
    ("values jump without a report", {"R7"})])
def test_a_broken_input_fails_its_rule(sound, how, rules):
    assert _failed(_break(sound, how)) == rules


def test_a_missing_or_repeated_session_is_not_accepted(sound):
    data = _break(sound, "nothing")
    data["sessions"] = pd.concat([data["sessions"], data["sessions"].iloc[[0]]])
    with pytest.raises(ValueError, match="twice"):
        program.check(data)


def test_where_the_sources_differ_the_filing_decides_and_without_it_the_figure_is_empty(sound):
    data = _break(sound, "nothing")
    differ = _cells(data["b"], "2026-06-30", NAMES[:2])
    data["b"].loc[differ, "roe"] += 5
    data["readings"] = data["readings"][~_cells(data["readings"], "2026-06-30", NAMES[1:2])]
    quarter = qf.NEW_QUARTERS[0]
    table = _tables(data)[quarter]
    dates = data["filed"][data["filed"]["report_period"] == quarter].set_index("symbol")[["filed", "revised"]]
    readings = data["readings"][data["readings"]["period_end"] == quarter].set_index("symbol")[list(qf.FIGURES)]
    out = qf.accept(table, quarter, dates, readings).set_index("symbol")
    assert out.at[NAMES[0], "roe"] == readings.at[NAMES[0], "roe"]
    assert np.isnan(out.at[NAMES[1], "roe"]) and out.at[NAMES[1], "net_margin"] == data["b"].loc[differ, "net_margin"].iloc[1]
    drawn = program.samples(data, *program.compare(data))
    assert not set(NAMES[:2]) & {*drawn["A"][quarter], *drawn["B"][quarter]}


@pytest.mark.parametrize("read,day", [("the same", "2026-08-20"), ("other figures", "2026-09-15"), ("not read", "2026-09-15")])
def test_a_corrected_report_counts_from_its_correction_unless_the_first_one_said_the_same(sound, read, day):
    quarter, one = qf.NEW_QUARTERS[0], NAMES[5]
    table = _tables(sound)[quarter]
    table.loc[one, "version_b"] = pd.Timestamp("2026-09-15")
    dates = sound["filed"][sound["filed"]["report_period"] == quarter].set_index("symbol")[["filed", "revised"]]
    readings = sound["readings"][sound["readings"]["period_end"] == quarter].set_index("symbol")[list(qf.FIGURES)].copy()
    if read == "other figures":
        readings.loc[one, "roe"] += 1
    elif read == "not read":
        readings = readings.drop(one)
    assert qf.accept(table, quarter, dates, readings).set_index("symbol").at[one, "announce_date"] == pd.Timestamp(day)


def test_one_source_alone_is_enough_to_send_a_figure_to_the_filing(sound):
    for tag in "abs":
        three = sound | {k: sound[k].copy() for k in "abs"}
        three[tag].loc[_cells(three[tag], "2026-06-30", NAMES[:1]), "roe"] += 1
        table = _tables(three)[qf.JUNE]
        assert not table.at[NAMES[0], "agreed_roe"] and table["agreed_roe"].sum() == len(NAMES) - 1


@pytest.mark.parametrize("where", ["a", "b", "filed"])
def test_the_latest_of_the_three_publication_days_counts(sound, where):
    quarter, day = qf.NEW_QUARTERS[0], pd.Timestamp("2026-08-25")
    table = _tables(sound)[quarter]
    dates = sound["filed"][sound["filed"]["report_period"] == quarter].set_index("symbol")[["filed", "revised"]]
    if where == "filed":
        dates.loc[NAMES[0], "filed"] = day
    else:
        table.loc[NAMES[0], f"notice_{where}"] = day
    out = qf.accept(table, quarter, dates, pd.DataFrame(columns=qf.FIGURES, dtype=float)).set_index("symbol")
    assert out.at[NAMES[0], "announce_date"] == day and (out["announce_date"].iloc[1:] == _filed(quarter)).all()


def test_without_the_second_definition_the_community_file_disagrees_and_the_value_taken_is_eastmoneys(sound):
    alone = qf.three_way(NAMES, qf.JUNE, sound["a"], sound["b"], sound["s"])
    both = _tables(sound)[qf.JUNE]
    assert alone["agreed_roe"].sum() == 10 and both["agreed_roe"].all() and list(both.index[both["second_only"]]) == WITH_THEM
    data = _break(sound, "nothing")                 # sina must say the same as eastmoney, whatever the community file says
    data["s"].loc[_cells(data["s"], "2026-06-30", WITH_THEM[:1]), "roe"] = data["a"].loc[
        _cells(data["a"], "2026-06-30", WITH_THEM[:1]), "roe"]
    assert not _tables(data)[qf.JUNE].at[WITH_THEM[0], "agreed_roe"]
    accepted = program.check(sound)[1].set_index(["symbol", "period_end"])["roe"]
    assert accepted[WITH_THEM[0], qf.JUNE] == sound["b"].set_index(["symbol", "period_end"]).at[(WITH_THEM[0], qf.JUNE), "roe"]


def _restated_opening(sound: dict, first_annual: float | None, first_march: float, printed: float | None) -> dict:
    """One name whose opening equity of June is another one in the source than the report of August printed."""
    data, one = _break(sound, "nothing"), NAMES[20]
    data["first_annual"][one] = np.nan if first_annual is None else first_annual
    march = data["quarterly"]["symbol"].eq(one) & data["quarterly"]["period_end"].eq("2026-03-31")
    data["quarterly"].loc[march, "roe"] += first_march
    chosen = _cells(data["readings"], "2026-06-30", [one])
    data["readings"].loc[chosen, "why"] = "opening equity"
    if printed is None:
        data["readings"] = data["readings"][~chosen]
    else:
        data["readings"].loc[chosen, "equity_begin"] = printed
    return data


@pytest.mark.parametrize("first_annual,first_march,listed", [
    (2000.0, 0.5, False), (2001.9, 0.5, False), (2002.1, 0.5, True), (None, 0.5, True), (1500.0, 0.0, False),
    (1500.0, 0.003, False), (1500.0, 0.004, True)])
def test_an_opening_equity_is_proven_by_the_annual_report_or_by_our_first_march_figure(sound, first_annual, first_march, listed):
    # March: roe 100 * 29 / 2050 = 1.4146; 0.5 % of the opening equity is worth 0.0035 of it
    _, openings = program.compare(_restated_opening(sound, first_annual, first_march, 1800.0))
    assert (NAMES[20] in openings) == listed


def test_a_small_march_figure_proves_nothing(sound):
    data = _restated_opening(sound, 1500.0, 0.0, 1800.0)
    for rows in (data["quarterly"], data["b"]):
        rows.loc[_cells(rows, "2026-03-31", [NAMES[20]]), "roe"] = 0.2
    assert NAMES[20] in program.compare(data)[1]


@pytest.mark.parametrize("printed,roe", [(1800.0, 100 * 58 / 1950), (None, np.nan)])
def test_the_opening_equity_that_is_not_proven_comes_from_the_first_report_or_the_figure_is_empty(sound, printed, roe):
    rules, events, _ = program.check(_restated_opening(sound, 1500.0, 0.5, printed))
    got = events[_cells(events, "2026-06-30", [NAMES[20]])]["roe"].iloc[0]
    assert (np.isnan(got) and np.isnan(roe)) or got == round(roe, 4)
    assert rules["R3b"]["passed"] and rules["R3b"]["unread"] == ([] if printed else [NAMES[20]])
    assert NAMES[20] not in {x for group in ("A", "B") for x in rules["R4"][group]["names"]["2026-06-30"]}


def test_a_reading_in_millions_meets_amounts_in_yuan():
    b = pd.DataFrame({"symbol": ["x", "y"], "period_end": qf.JUNE, "equity_end": [4.1636e10, 1.0e9]})
    row = dict.fromkeys(qf.AMOUNTS, 1.0)
    readings = pd.DataFrame([{"symbol": "x", "period_end": qf.JUNE, **row, "equity_begin": 44661.0, "equity_end": 41636.0},
                             {"symbol": "y", "period_end": qf.JUNE, **row, "equity_begin": 9.0e8, "equity_end": 9.5e8}])
    assert qf.in_yuan(readings, b)["equity_begin"].tolist() == [4.4661e10, 9.0e8]
    with pytest.raises(ValueError, match="x"):
        qf.in_yuan(readings.assign(equity_end=[416.0, 9.5e8]), b)


@pytest.mark.parametrize("change,counts", [
    ("nothing", True), ("a differs", False), ("no a, not read", False), ("no a, read with its day", True)])
def test_a_report_that_cninfo_does_not_list(sound, change, counts):
    """A delisted company: the day on which all sources agree, or the report itself."""
    data, one = _break(sound, "nothing"), NAMES[0]
    data["filed"] = data["filed"][~_cells(data["filed"], "2026-06-30", [one], "report_period")]
    if change == "a differs":
        data["a"].loc[_cells(data["a"], "2026-06-30", [one]), "notice"] += pd.Timedelta(days=1)
        with pytest.raises(ValueError, match=one):
            program.check(data)
        return
    if change != "nothing":
        data["a"] = data["a"][~_cells(data["a"], "2026-06-30", [one])]
    if change == "no a, not read":
        data["readings"] = data["readings"][~_cells(data["readings"], "2026-06-30", [one])]
    if change == "no a, read with its day":
        data["readings"].loc[_cells(data["readings"], "2026-06-30", [one]), "filed"] = _filed(qf.JUNE)
    rules, events, _ = program.check(data)
    row = events[_cells(events, "2026-06-30", [one])].iloc[0]
    assert rules["R3"]["passed"] and [x["name"] for x in rules["R3"]["not_in_cninfo_index"]] == [one]
    assert row["announce_date"] == _filed(qf.JUNE) and pd.notna(row[list(qf.FIGURES)]).all() == counts


def test_the_version_day_of_june_leaves_the_opening_table_out_and_that_of_september_does_not():
    def rows(days: dict, **amounts) -> pd.DataFrame:
        return pd.DataFrame([{"SECUCODE": "x", "REPORT_DATE": q, "NOTICE_DATE": n, "UPDATE_DATE": u, "CURRENCY": "CNY", **amounts}
                             for q, (n, u) in days.items()])
    reports = {"2026-06-30": ("2026-08-20", "2026-08-21"), "2026-09-30": ("2026-10-20", "2026-10-20")}
    income = rows(reports, NETPROFIT=1.0, PARENT_NETPROFIT=1.0, OPERATE_INCOME=10.0, OPERATE_COST=5.0)
    balance = rows(reports | {"2025-12-31": ("2026-04-20", "2026-11-05")}, TOTAL_PARENT_EQUITY=100.0)
    got = qf.eastmoney_quarters(income, balance).set_index("period_end")["version"]
    assert got[qf.JUNE] == pd.Timestamp("2026-08-21") and got[qf.SEPTEMBER] == pd.Timestamp("2026-11-05")


def test_march_is_compared_in_the_same_version_only_and_the_year_end_without_that_condition(sound):
    data = _break(sound, "nothing")
    for day, names in (("2025-12-31", NAMES), ("2026-03-31", NAMES[:15])):
        data["b"].loc[_cells(data["b"], day, names), "version"] = pd.Timestamp("2026-10-30")
    cells = program.check(data)[0]["R1"]["cells"]
    assert cells["b 2025-12-31 roe"]["same_version"] == 100 and cells["b 2026-03-31 roe"]["same_version"] == 85


def test_figures_and_when_they_are_empty():
    rows = pd.DataFrame([[12, 10, 200, 150, 90, 110], [12, 10, 200, np.nan, -300, 100], [1, 1, 0, 0, 1, 1]], columns=qf.AMOUNTS)
    out = qf.figures(rows)
    assert out.iloc[0].tolist() == [10.0, 6.0, 25.0]
    assert out.loc[1, ["roe", "gross_margin"]].isna().all() and out.loc[2, ["net_margin", "gross_margin"]].isna().all()


def test_a_restated_older_quarter_does_not_replace_a_newer_one():
    day = pd.Timestamp("2026-04-20")
    events = pd.DataFrame({"symbol": "x", "period_end": pd.to_datetime(["2025-12-31", "2024-12-31", "2025-09-30"]),
                           "announce_date": [day, day, day + pd.Timedelta(days=3)], "roe": [1.0, 2.0, 3.0]})
    days = pd.DataFrame({"symbol": "x", "trade_date": [day - pd.Timedelta(days=1), day, day + pd.Timedelta(days=5)]})
    held = qf.as_of(days, events)["roe"].tolist()
    assert np.isnan(held[0]) and held[1:] == [1.0, 1.0]


def test_a_name_outside_the_frozen_file_stays_out(sound):
    other = pd.DataFrame({"symbol": "999999.SH", "trade_date": [pd.Timestamp("2026-06-01")]})
    events = sound["quarterly"]
    assert "999999.SH" not in set(qf.extend(sound["frozen"], pd.concat([sound["sessions"], other]), events)["symbol"])


def test_nothing_is_built_over_a_folder_or_after_a_failed_rule(sound, tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="never overwrites"):
        program.build(tmp_path)
    monkeypatch.setattr(program, "load", lambda: _break(sound, "community differs in June"))
    assert program.build(tmp_path / "new") == 3 and not (tmp_path / "new").exists()
    assert "NOT BUILT: R2" in capsys.readouterr().out


STATEMENTS = """合并利润表
项目 本期金额 上期金额 变动比率
营业收入 900.00 800.00 12.50%
净利润 77.00 66.00 16.67%
2、合并资产负债表
单位：元
归属于母公司所有者权益（或股东
权益）合计 1,100.00 900.00
负债和所有者权益（或股东权益）总计 5,000.00 4,000.00
母公司资产负债表
归属于母公司所有者权益合计 7.00 8.00
4、合并利润表
一、营业总收入 210.00 170.00
其中：营业收入 七、61 200.00 160.00
二、营业总成本 190.00 150.00
其中：营业成本 150.00 120.00
五、净利润（净亏损以“－”号填
列） -12.00 9.00
1.归属于母公司股东的净利润（净亏
损以“-”号填列） (10.00) 8.00
七、综合收益总额 -12.00 9.00
母公司利润表
一、营业收入 1.00 2.00
"""


def test_the_filing_reader_takes_the_consolidated_statements_only():
    assert read_statements(STATEMENTS) == {"equity_end": 1100.0, "equity_begin": 900.0, "revenue": 200.0,
                                           "operating_cost": 150.0, "net_profit": -12.0, "net_profit_parent": -10.0}
    assert read_statements(STATEMENTS.split("2、")[0]) == {}         # the table that explains changes is no statement
    for note in ("注释61", "注释 61", "附注七、61"):
        assert read_statements(STATEMENTS.replace("营业收入 七、61", f"营业收入 {note}"))["revenue"] == 200.0
    # a trust company prints no revenue of its own: the row below is not that revenue
    empty = STATEMENTS.replace("其中：营业收入 七、61 200.00 160.00", "其中：营业收入\n利息收入 七、62 30.00 40.00")
    assert "revenue" not in read_statements(empty) and read_statements(empty)["operating_cost"] == 150.0
    assert "revenue" not in read_statements(STATEMENTS.replace("其中：营业收入 七、61 200.00 160.00\n", ""))


def test_of_two_files_put_up_at_once_under_one_title_the_larger_is_the_report(tmp_path):
    rows = [{"secCode": "600119", "announcementTitle": "公司2026年半年度报告" + tail, "announcementTime": when, "announcementId": i,
             "adjunctUrl": f"{i}.PDF", "adjunctSize": size}
            for i, when, size, tail in ((1, 5, 156, ""), (2, 5, 1027, ""), (3, 9, 5000, ""), (4, 4, 90, "摘要"))]
    (tmp_path / "semiannual_2026-08.json.gz").write_bytes(gzip.compress(json.dumps({"announcements": rows}).encode()))
    assert full_reports(tmp_path) == {("600119", "2026-06-30"): ("2", "2.PDF")}


def test_the_samples_hold_nothing_read_before_the_registration_and_share_no_name(sound):
    data, old = _break(sound, "nothing"), NAMES[50:60]
    data["first_filings"] = pd.DataFrame([(s, q) for s in old for q in qf.NEW_QUARTERS], columns=["symbol", "period_end"])
    drawn = program.samples(data, *program.compare(data))
    for quarter in qf.NEW_QUARTERS:
        first, second = set(drawn["A"][quarter]), set(drawn["B"][quarter])
        assert len(first) == 60 and len(second) >= 20 and not first & second and not (first | second) & set(old)


@pytest.mark.parametrize("why", ["opening equity, not required", "sources differ", "sample 20261231 A", "registered sample B"])
def test_a_filing_read_since_the_registration_does_not_change_the_draw(sound, why):
    before = program.samples(sound, *program.compare(sound))
    data = _break(sound, "nothing")
    data["readings"].loc[_cells(data["readings"], "2026-06-30", NAMES[40:44]), "why"] = why
    assert program.samples(data, *program.compare(data)) == before
    data["readings"] = data["readings"].iloc[:0]
    assert program.samples(data, *program.compare(data)) == before


def test_names_that_cninfo_does_not_list_do_not_count_against_the_share_of_equal_days(sound):
    data = _break(sound, "nothing")
    data["filed"] = data["filed"][~_cells(data["filed"], "2026-06-30", NAMES[:3], "report_period")]
    r3 = program.check(data)[0]["R3"]
    assert r3["passed"] and r3["days"]["2026-06-30"]["indexed"] == 97 and len(r3["not_in_cninfo_index"]) == 3


# ------------------------------------------------------------------------------------------------- carrying the file on

DAY = pd.Timestamp("2026-12-30")
COMPANY = pd.DataFrame([("600001.SH", "org1", "77", pd.Timestamp("2026-10-30"))], columns=["symbol", "orgId", "announcementId", "ann_date"])


class _Cninfo:
    """Serves the notices of each period, as pages of at most 30, and counts the questions."""

    def __init__(self, answers: dict[str, list[tuple[str, str]]], declared: int | None = None):
        self.answers, self.declared, self.asked = answers, declared, []

    def __call__(self, url, data, **_):
        self.asked.append(data["seDate"])
        rows = self.answers[data["seDate"].split("~")[0]]
        if isinstance(rows, Exception):
            raise rows
        page = rows[30 * (data["pageNum"] - 1):30 * data["pageNum"]]
        body = {"totalAnnouncement": len(rows) if self.declared is None else self.declared,
                "announcements": [{"announcementId": i, "announcementTitle": title, "announcementTime": 1797264000000} for i, title in page] or None}
        return type("Answer", (), {"raise_for_status": lambda self: None, "json": lambda self: body})()


def _ask(monkeypatch, tmp_path, answers, companies=COMPANY, **more):
    server = _Cninfo(answers, **more)
    monkeypatch.setattr("requests.post", server)
    monkeypatch.setattr(program, "SECONDS_BETWEEN_FILINGS", 0)
    return program.ask_all(companies, DAY, tmp_path), server


def test_an_empty_answer_counts_only_when_the_known_report_shows_over_the_longer_period(monkeypatch, tmp_path):
    answer, server = _ask(monkeypatch, tmp_path, {"2026-12-22": [], "2026-10-30": [("77", "2026年第三季度报告")]})
    assert answer["600001.SH"]["notices"] == {} and server.asked == ["2026-12-22~2026-12-30", "2026-10-30~2026-12-30"]
    again, server = _ask(monkeypatch, tmp_path, {})                      # the same day: the answer on disk is used
    assert again == answer and not server.asked
    for number, known in enumerate(([], [("78", "another notice")])):
        folder = tmp_path / str(number)
        folder.mkdir()
        answer, _ = _ask(monkeypatch, folder, {"2026-12-22": [], "2026-10-30": known})
        assert "77" in answer["600001.SH"]["error"] and not list(folder.iterdir())


def test_a_query_that_fails_or_is_short_is_no_answer_and_five_in_a_row_end_the_run(monkeypatch, tmp_path):
    answer, _ = _ask(monkeypatch, tmp_path, {"2026-12-22": OSError("refused")})
    assert "refused" in answer["600001.SH"]["error"]
    many = [(str(i), "a notice") for i in range(31)]
    answer, server = _ask(monkeypatch, tmp_path, {"2026-12-22": many}, declared=40)
    assert "40 notices declared, 31 received" in answer["600001.SH"]["error"] and len(server.asked) == 3
    assert not list(tmp_path.iterdir())
    six = pd.concat([COMPANY.assign(symbol=s) for s in NAMES[:6]])
    with pytest.raises(SystemExit, match="five queries in a row"):
        _ask(monkeypatch, tmp_path, {"2026-12-22": OSError("refused")}, companies=six)
    ten = pd.concat([COMPANY.assign(symbol=s, ann_date=pd.Timestamp("2026-10-01") + pd.Timedelta(days=i)) for i, s in enumerate(NAMES[:10])])
    known = {str(day.date()): [("77", "a report")] if i == 4 else [] for i, day in enumerate(ten["ann_date"])}
    answer, _ = _ask(monkeypatch, tmp_path, {"2026-12-22": [], **known}, companies=ten.iloc[:9])          # four, one good, four
    assert [s for s in answer if "error" not in answer[s]] == [NAMES[4]]
    (tmp_path / f"{NAMES[4]}.json").unlink()
    answer, _ = _ask(monkeypatch, tmp_path, {"2026-12-22": many})
    assert len(answer["600001.SH"]["notices"]) == 31 and answer["600001.SH"]["notices"]["30"] == "2026-12-15 a notice"


@pytest.mark.parametrize("title, hit", [
    ("2026年年度报告", True), ("2026年第一季度报告", True), ("2026年半年报（修订版）", True), ("关于前期会计差错更正的公告", True),
    ("公司章程（2026年12月修订）", True), ("关于追溯调整的公告", True), ("关于股份回购进展的公告", False)])
def test_titles_that_may_touch_a_report(title, hit):
    assert bool(program.TOUCHES_A_REPORT.search(title)) is hit


def test_any_change_in_a_table_of_eastmoney_is_listed():
    old = pd.DataFrame({"SECUCODE": NAMES[:5], "NOTICE_DATE": "2026-10-30", "NETPROFIT": [1.0, 2.0, None, 4.0, 5.0]})
    new = old.drop(index=4)
    new.loc[0, "NETPROFIT"], new.loc[1, "NOTICE_DATE"] = 1.01, "2026-12-23"
    new = pd.concat([new, pd.DataFrame({"SECUCODE": NAMES[5:7], "NOTICE_DATE": "2026-12-23", "NETPROFIT": 6.0})])
    changed = program.changed_rows(old, new.iloc[::-1], NAMES[:6])
    assert changed == {NAMES[0]: "NETPROFIT 1.0 -> 1.01", NAMES[1]: "NOTICE_DATE 2026-10-30 -> 2026-12-23", NAMES[4]: "row gone",
                       NAMES[5]: "new row"}


@pytest.fixture
def built(tmp_path, monkeypatch) -> dict:
    """A built file up to 24 December, a panel up to the 28th, and nothing found by the queries."""
    days = pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28"])
    panel = pd.MultiIndex.from_product([NAMES[:3], days], names=["symbol", "trade_date"]).to_frame(index=False).drop(index=6)
    events = pd.DataFrame({"symbol": NAMES[:2], "period_end": pd.Timestamp("2026-09-30"), "announce_date": pd.Timestamp("2026-10-30"),
                           "roe": [5.0, 6.0], "net_margin": 1.0, "gross_margin": 2.0, "origin": "source"})
    base = tmp_path / "base"
    base.mkdir()
    events.to_parquet(base / "published_quarters.parquet", index=False)
    kept = panel[(panel["trade_date"] <= "2026-12-24") & panel["symbol"].isin(NAMES[:2])]
    qf.as_of(kept, events)[["symbol", "trade_date", *qf.FIGURES]].to_parquet(base / "fin_features.parquet", index=False)
    panel.to_parquet(tmp_path / "panel.parquet", index=False)
    header = (program.REPO / "configs/s4_quality_notices.csv").read_text().splitlines()[0]
    (tmp_path / "notices.csv").write_text(header + "\n")
    monkeypatch.setattr(program, "PANEL", tmp_path / "panel.parquet")
    monkeypatch.setattr(program, "NOTICES", tmp_path / "notices.csv")
    monkeypatch.setattr(program, "coverage", lambda daily: {})
    found: list[tuple[str, str, str]] = []
    monkeypatch.setattr(program, "look", lambda day: pd.DataFrame(found, columns=["symbol", "reference", "what"]))
    return {"base": base, "out": tmp_path / "out", "found": found, "notices": tmp_path / "notices.csv", "header": header + "\n"}


def test_the_file_is_carried_on_with_the_old_rows_as_they_are(built):
    assert program.renew(built["base"], built["out"], DAY) == 0
    old, new = (pd.read_parquet(built[f] / "fin_features.parquet") for f in ("base", "out"))
    assert len(new) == 7 and new.groupby("symbol").size().tolist() == [4, 3]              # one name has no session on the 25th
    assert qf.same_cells(new[new["trade_date"] <= "2026-12-24"].reset_index(drop=True), old, qf.FIGURES) == 0
    assert set(new["symbol"]) == set(NAMES[:2]) and new.groupby("symbol")["roe"].unique().map(list).tolist() == [[5.0], [6.0]]
    with pytest.raises(SystemExit, match="never overwrites"):
        program.renew(built["base"], built["out"], DAY)


def test_a_hit_stops_until_it_is_entered_and_a_failed_query_always_stops(built, capsys):
    built["found"].append((NAMES[0], "900", "关于2026年第三季度报告的更正公告"))
    assert program.renew(built["base"], built["out"], DAY) == 3 and "900" in capsys.readouterr().out and not built["out"].exists()
    amounts = "10,10,100,40,200,200"
    built["notices"].write_text(built["header"] + f"{NAMES[0]},900,read,2026-09-30,2026-12-28,{amounts}\n{NAMES[1]},query,no,,,,,,,,\n")
    built["found"].append((NAMES[1], "query", "refused"))
    assert program.renew(built["base"], built["out"], DAY) == 3 and not built["out"].exists()
    built["found"].pop()
    assert program.renew(built["base"], built["out"], DAY) == 0
    new = pd.read_parquet(built["out"] / "fin_features.parquet")
    assert new.loc[new["symbol"] == NAMES[0], "roe"].tolist() == [5.0, 5.0, 5.0, 5.0]      # 10 / 200 is the same number
    assert new.loc[new["symbol"] == NAMES[0], "gross_margin"].tolist() == [2.0, 2.0, 2.0, 60.0]
    panel = pd.read_parquet(program.PANEL)
    pd.concat([panel, panel.tail(3).assign(symbol=NAMES[:3], trade_date=pd.Timestamp("2026-12-29"))]).to_parquet(program.PANEL)
    again = built["out"].with_name("again")                    # the hit is entered for good; the file is carried on from the new one
    assert program.renew(built["out"], again, DAY) == 0
    assert len(pd.read_parquet(again / "published_quarters.parquet")) == 3
    assert pd.read_parquet(again / "fin_features.parquet").groupby("symbol")["gross_margin"].last().tolist() == [60.0, 2.0]


def test_a_correction_from_a_day_that_the_file_holds_and_a_panel_of_the_same_day_are_refused(built):
    built["found"].append((NAMES[0], "900", "更正公告"))
    built["notices"].write_text(built["header"] + f"{NAMES[0]},900,read,2026-09-30,2026-12-24,10,10,100,40,200,200\n")
    with pytest.raises(SystemExit, match="already holds"):
        program.renew(built["base"], built["out"], DAY)
    built["notices"].write_text(built["header"] + f"{NAMES[0]},900,not about a report,,,,,,,,\n")
    with pytest.raises(SystemExit, match="may still come"):
        program.renew(built["base"], built["out"], pd.Timestamp("2026-12-28"))
    assert not built["out"].exists()
