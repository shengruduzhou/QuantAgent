"""Rules of the S4 quality figures: each test breaks one input and expects that rule, and only it, to say no."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import quality_features as qf
from quantagent.data.ashare.quality_filings import read_statements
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
    return {"frozen": frozen, "names": NAMES, "quarterly": ours.reset_index(drop=True), "a": source.copy(),
            "b": source.copy(), "s": source.copy(), "readings": source[source["period_end"] >= "2026-06-30"].copy(),
            "filed": pd.DataFrame({"symbol": source["symbol"], "report_period": source["period_end"],
                                   "filed": source["notice"], "revised": pd.NaT}),
            "sessions": days[days["trade_date"] > qf.LAST_FROZEN].reset_index(drop=True)}


def _failed(data: dict) -> set[str]:
    return {name for name, rule in program.check(data)[0].items() if not rule["passed"]}


def _cells(frame: pd.DataFrame, quarter: str, names: list[str], column: str = "period_end") -> pd.Series:
    return (frame[column] == pd.Timestamp(quarter)) & frame["symbol"].isin(names)


def test_sound_data_passes_every_rule(sound):
    rules, events, daily = program.check(sound)
    assert {name for name, rule in rules.items() if rule["passed"]} == {f"R{i}" for i in range(1, 9)}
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
    elif how == "not on cninfo":
        data["filed"] = data["filed"][~_cells(data["filed"], "2026-09-30", NAMES[:1], "report_period")]
    elif how == "two wrong figures against the filings":
        first, second = qf.draw_sample([qf.three_way(NAMES, q, data["a"], data["b"], data["s"]) for q in qf.NEW_QUARTERS])
        data["readings"].loc[_cells(data["readings"], "2026-06-30", first[:1]), "roe"] += 0.06
        data["readings"].loc[_cells(data["readings"], "2026-09-30", second[:1]), "roe"] += 0.06
    elif how == "one sampled filing not read":
        first, _ = qf.draw_sample([qf.three_way(NAMES, q, data["a"], data["b"], data["s"]) for q in qf.NEW_QUARTERS])
        data["readings"] = data["readings"][~_cells(data["readings"], "2026-06-30", first[:1])]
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
    ("another publication day", {"R3"}), ("not on cninfo", {"R3"}),
    ("two wrong figures against the filings", {"R4"}), ("one sampled filing not read", {"R4"}),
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
    table = qf.three_way(NAMES, quarter, data["a"], data["b"], data["s"])
    dates = data["filed"][data["filed"]["report_period"] == quarter].set_index("symbol")[["filed", "revised"]]
    readings = data["readings"][data["readings"]["period_end"] == quarter].set_index("symbol")[list(qf.FIGURES)]
    out = qf.accept(table, quarter, dates, readings).set_index("symbol")
    assert out.at[NAMES[0], "roe"] == readings.at[NAMES[0], "roe"]
    assert np.isnan(out.at[NAMES[1], "roe"]) and out.at[NAMES[1], "net_margin"] == data["b"].loc[differ, "net_margin"].iloc[1]
    assert not set(NAMES[:2]) & set(qf.draw_sample([table])[0])


@pytest.mark.parametrize("read,day", [("the same", "2026-08-20"), ("other figures", "2026-09-15"), ("not read", "2026-09-15")])
def test_a_corrected_report_counts_from_its_correction_unless_the_first_one_said_the_same(sound, read, day):
    quarter, one = qf.NEW_QUARTERS[0], NAMES[5]
    table = qf.three_way(NAMES, quarter, sound["a"], sound["b"], sound["s"])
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
        three = {k: sound[k].copy() for k in "abs"}
        three[tag].loc[_cells(three[tag], "2026-06-30", NAMES[:1]), "roe"] += 1
        table = qf.three_way(NAMES, qf.NEW_QUARTERS[0], three["a"], three["b"], three["s"])
        assert not table.at[NAMES[0], "agreed_roe"] and table["agreed_roe"].sum() == len(NAMES) - 1


@pytest.mark.parametrize("where", ["a", "b", "filed"])
def test_the_latest_of_the_three_publication_days_counts(sound, where):
    quarter, day = qf.NEW_QUARTERS[0], pd.Timestamp("2026-08-25")
    table = qf.three_way(NAMES, quarter, sound["a"], sound["b"], sound["s"])
    dates = sound["filed"][sound["filed"]["report_period"] == quarter].set_index("symbol")[["filed", "revised"]]
    if where == "filed":
        dates.loc[NAMES[0], "filed"] = day
    else:
        table.loc[NAMES[0], f"notice_{where}"] = day
    out = qf.accept(table, quarter, dates, pd.DataFrame(columns=qf.FIGURES, dtype=float)).set_index("symbol")
    assert out.at[NAMES[0], "announce_date"] == day and (out["announce_date"].iloc[1:] == _filed(quarter)).all()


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
    assert "revenue" not in read_statements(STATEMENTS.replace("其中：营业收入 七、61 200.00 160.00\n", ""))
