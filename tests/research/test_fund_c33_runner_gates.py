"""FUND_C33 section 8 as the runner applies it: order, records, gates 4, 5 and 6, and the lists of real characteristics."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.slow_characteristics import signal_panel
from quantagent.research import fund_c33 as R
from tests.research import fund_c33_data as data
from tests.research.fund_c33_bench import bench, real, runner  # noqa: F401
from tests.research.test_fund_c33_gates import answer, statements

M = data.market()
GAP = runner.Runner.early_gap                                 # as written; the real mode of the tests replaces it


def test_gates_run_in_order_and_a_failure_is_recorded(bench, monkeypatch):
    bench("lists")
    bench("gate", "3", expect=3)                             # gate 2 first
    bench("gate", "1", expect=3)                             # reads real statements
    assert bench.kinds() == []
    monkeypatch.setattr(runner.Runner, "gate2", lambda self: {"passed": False, "x": 1})
    bench("gate", "2", expect=3)
    bench("gate", "3", expect=3)
    monkeypatch.setattr(runner.Runner, "gate2", lambda self: {"passed": True, "x": 2})
    bench("gate", "2")
    assert bench.kinds() == [("gate2", "BLOCKED", 0), ("gate2", "PASS", 0)]
    monkeypatch.setattr(runner.Runner, "gate3", lambda self: {"passed": True})
    bench("gate", "3")
    bench.ledger.begin_run(bench.family, run_id="FUND_C33", command="x", git_hash="x", config_hash="x", window={}, planned_trials=1)
    bench("gate", "3", expect=3)                             # not after the trial has begun


def test_lists_of_other_code_do_not_reach_a_gate(bench, monkeypatch):
    bench("lists")
    monkeypatch.setattr(runner.Runner, "built_from", {"code": "newer"})
    bench("gate", "2", expect=3)
    bench("run", expect=3)
    assert bench.kinds() == []


# -- gate 4 ----------------------------------------------------------------------

@pytest.fixture
def placebo_script(bench, tmp_path, monkeypatch):
    script = tmp_path / "power/rev1/placebo_gate4.py"
    script.parent.mkdir(parents=True)
    script.write_text('''
import hashlib, json, os, sys, pandas as pd
mask, jobs, out = sys.argv[1:]
f, say = pd.read_parquet(mask), json.loads(os.environ["SAY"])
os.makedirs(out)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump({"gate4": "PASS", "b": 0.05, "signals": f.trade_date.nunique(), "rows": len(f), "mask_sha256": sha(mask),
           "script_sha256": sha(__file__), "not_in_power_study": 0, **say}, f := open(out + "/gate4.json", "w"))
f.close()
os._exit(say.get("exit", 0))        # sys.exit now and then aborts in a pyarrow thread
''')
    monkeypatch.setattr(runner, "POWER", tmp_path / "power")
    monkeypatch.setattr(runner.Runner, "inputs", lambda self: {"placebo_gate4.py": script})
    bench.ready((2, 3))
    return script


@pytest.mark.parametrize("say", [{"exit": 3}, {"exit": 1}, {"gate4": "FAIL"}, {"mask_sha256": "ab"}, {"script_sha256": "ab"},
                                 {"not_in_power_study": 1}])
def test_gate_4_passes_only_when_all_of_it_fits(bench, placebo_script, monkeypatch, say):
    monkeypatch.setenv("SAY", json.dumps(say))
    bench("gate", "4", expect=3)
    assert bench.ledger.read()[-1]["metrics"]["exit_code"] == say.get("exit", 0)      # tells an abort from a FAIL
    monkeypatch.setenv("SAY", "{}")
    bench("gate", "4")
    assert [k[1] for k in bench.kinds("gate4")] == ["BLOCKED", "PASS"]


def test_gate_4_hands_over_every_scored_name_of_all_signals(bench, placebo_script, monkeypatch):
    monkeypatch.setenv("SAY", "{}")
    bench("gate", "4")
    found = bench.ledger.read()[-1]["metrics"]
    main = pd.read_parquet(bench.out / "lists/main_benchmark.parquet")
    assert found["signals"] == len(M.signals) and found["rows"] == len(main) == (M.eligible & np.isfinite(R.placebo_items(M, 3)["roe_q"])).sum()
    placebo_script.write_text("raise SystemExit(1)")                                          # refuses, or crashes: not a pass
    bench.out = bench.tmp / "new"
    bench.ready((2, 3))
    bench("gate", "4", expect=3)


# -- gate 5 ----------------------------------------------------------------------

@pytest.fixture
def tables(real, tmp_path, monkeypatch):
    """Real mode on made-up statements; ``rebuild`` publishes a changed table under a new hash."""
    f, m = statements(), data.market()
    panel = signal_panel(R.panel_keys(m), f, f)
    monkeypatch.setattr(runner, "FUND", tmp_path)
    monkeypatch.setattr(runner, "CORRECTIONS", tmp_path / "corrections.csv")
    for k in ("income", "balance"):
        f.to_parquet(tmp_path / f"vendor_{k}_latest_vintage.parquet")
    items = R.on_grid(m, panel, R.ITEMS)
    for name, value in (("panel", panel), ("main_items", items), ("books", R.build_books(m, items))):
        monkeypatch.setattr(runner.Runner, name, value)
    path = tmp_path / "first_reported_values.parquet"
    monkeypatch.setattr(runner.Runner, "inputs", lambda self: {"first_reported_values": path})

    def rebuild(wrong=(), blank=(), by_hand=()):
        """``wrong``: what the reader gets wrong by a factor; ``blank``: what it does not read; ``by_hand``: removed by a correction row."""
        g = f.set_index("announcementId")
        for (a, field), factor in dict(wrong).items():
            g.loc[a, field] *= factor
        for a, field in [*blank, *by_hand]:
            g.loc[a, field] = np.nan
        rows = [f"{a},{field},,,,the line,why" for a, field in by_hand]
        runner.CORRECTIONS.write_text("\n".join(["announcement_id,field,value,printed,unit,quote,note", *rows]) + "\n")
        g.reset_index().to_parquet(path)
        real.out = real.tmp / f"out{len(list(real.tmp.glob('out*')))}"
        real.ready((1, 2, 3))                                # and not gate 4, which comes after registration
        return real
    real.true = f.set_index("announcementId")
    real.answers = tmp_path / "answers"
    real.rebuild = rebuild
    real.check = lambda expect, *more: real("gate", "5", "--answers", str(real.answers), *more, expect=expect)

    def reply():
        todo = pd.read_csv(real.answers / "to_check.csv", dtype=str)
        rows = [answer(real.true.loc[a, field], row_id=i) for i, a, field in zip(todo["row_id"], todo["announcement_id"], todo["field"])]
        pd.DataFrame(rows)[runner.gates.ANSWER_COLUMNS].to_csv(real.answers / "checked.csv", index=False)
    real.reply = reply
    return real


def drawn(table, n, seed, without=()):
    long = table.reset_index().melt(["announcementId"], ["net_profit_parent", "equity_parent", "total_assets"], "field")
    long = long[[key not in without for key in zip(long["announcementId"], long["field"])]].rename(columns={"announcementId": "announcement_id"})
    return list(runner.gates.draw(long, n, seed)[["announcement_id", "field"]].itertuples(index=False, name=None))


def test_the_checker_never_sees_our_values(tables, capfd):
    tables.rebuild().check(2)
    todo = pd.read_csv(tables.answers / "to_check.csv")
    assert list(todo.columns) == ["row_id", "symbol", "report_period", "report_type", "field", "announcement_id", "document_url"]
    assert len(todo) == 400 and todo["row_id"].is_monotonic_increasing                            # the order says nothing either
    assert "value" in pd.read_parquet(tables.answers / "readings.parquet") and tables.kinds("gate5") == []
    tables.reply()
    tables.check(0)
    assert tables.kinds("gate5", "gate5.sample", "gate5.count") == [("gate5.sample", "DRAWN", 0), ("gate5.count", "COUNTED", 0), ("gate5", "PASS", 0)]


def last_gate5(tables):
    return [r for r in tables.ledger.read(tables.family) if ":gate5#" in r["trial_id"]][-1]["metrics"]


def test_a_known_error_passes_only_after_a_correction(tables):
    first = drawn(tables.true, 400, 1)
    wrong = {first[0]: 1000}
    tables.rebuild(wrong=wrong).check(2)
    tables.reply()
    tables.check(3)                                          # 1 of 400 is allowed, but it may not stay in the table
    tables.rebuild(blank=[first[0]]).check(3)                # gone, but no row says why
    tables.rebuild(wrong=wrong, by_hand=[first[0]]).check(0)           # the earlier answers still count
    assert [(c["wrong"], c["rows"]) for c in last_gate5(tables)["samples"]] == [(1, 400)] and len(tables.kinds("gate5.sample")) == 1


def test_an_edited_answer_does_not_change_the_count(tables):
    """The auditor's case: three wrong rows, then answers that agree with our values."""
    first = drawn(tables.true, 400, 1)
    tables.rebuild(wrong={k: 1000 for k in first[:3]}).check(2)
    tables.reply()
    tables.check(3)
    before = (tables.answers / "checked.csv").read_bytes()
    for key in first[:3]:
        tables.true.loc[key] *= 1000
    tables.reply()                                           # every answer now equals the table
    tables.check(3)
    assert last_gate5(tables)["samples"][0]["wrong"] == 3 and len(tables.kinds("gate5.count")) == 1
    kept = {p.read_bytes() for p in (tables.answers / "versions").iterdir()}
    assert kept == {before, (tables.answers / "checked.csv").read_bytes()}
    (tables.answers / "versions" / f"{last_gate5(tables)['checked_sha256']}.csv").write_text("other")
    (tables.answers / "checked.csv").write_bytes(before)
    entries = len(tables.kinds("gate5"))
    tables.check(3)                                          # an earlier version was changed
    assert len(tables.kinds("gate5")) == entries


def test_a_change_after_the_draw_needs_a_second_sample(tables):
    """The first sample was good; then the reader changes readings that no list and no correction names."""
    first = drawn(tables.true, 400, 1)
    other = [k for k in drawn(tables.true, 900, 3) if k not in first]
    tables.rebuild().check(2)
    tables.reply()
    tables.check(0)
    tables.check(3, "--second-sample")                       # the same tables
    tables.rebuild(wrong={other[0]: 1.3}).check(3)
    assert last_gate5(tables)["changed_count"] == 1 and len(tables.kinds("gate5.sample")) == 1
    tables.check(3, "--second-sample")                       # drawn from the new table; its rows have no answers yet
    assert len(tables.kinds("gate5.sample")) == 2 and last_gate5(tables)["not_answered_count"] > 0


def test_a_failed_first_sample_is_replaced_once_after_a_rebuild(tables):
    first = drawn(tables.true, 400, 1)
    second = drawn(tables.true, 800, 2, without=set(first))
    bad, worse = {k: 1000 for k in first[:3]}, {k: 1000 for k in second[:5]}
    tables.rebuild(wrong=bad).check(2)
    tables.reply()
    tables.check(3)
    tables.check(3, "--second-sample")                       # the same tables: no new sample
    tables.rebuild(wrong=worse).check(3)                     # nor without the word
    assert len(tables.kinds("gate5.sample")) == 1
    tables.check(3, "--second-sample")                       # now drawn, and its rows have no answers yet
    todo = pd.read_csv(tables.answers / "to_check.csv")
    assert len(tables.kinds("gate5.sample")) == 2 and len(todo) >= 1200
    tables.reply()
    tables.check(3)                                          # 5 wrong of 800
    tables.rebuild().check(3)                                # all right now, but there is no third sample
    tables.check(3, "--second-sample")
    assert len(tables.kinds("gate5.sample")) == 2 and [c["wrong"] for c in last_gate5(tables)["samples"]] == [3, 5]


def test_a_good_second_sample_passes(tables):
    first = drawn(tables.true, 400, 1)
    tables.rebuild(wrong={k: 1000 for k in first[:3]}).check(2)
    tables.reply()
    tables.check(3)
    tables.rebuild().check(3, "--second-sample")
    tables.reply()
    tables.check(0)


def test_the_sample_cannot_be_drawn_anew_in_another_folder(tables):
    tables.rebuild().check(2)
    tables.answers = tables.tmp / "elsewhere"
    tables.check(3)
    assert len(tables.kinds("gate5.sample")) == 1


# -- gate 6 ----------------------------------------------------------------------

@pytest.fixture
def power(bench, tmp_path, monkeypatch):
    """A power study on the synthetic market; ``bend`` is applied to it after loading."""
    folder = tmp_path / "power"
    folder.mkdir()
    (folder / "fund_power.py").write_text("from tests.research.test_fund_c33_books import cells_of, pick\nclass Market: pass\n")
    monkeypatch.setattr(runner, "POWER", folder)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "fund_power", raising=False)
    monkeypatch.syspath_prepend(str(folder))
    import fund_power

    def make(*_):
        study = SimpleNamespace(syms=list(M.symbols), dates=M.signals, sig=np.arange(len(M.signals)), ok=M.eligible.copy(), ind=M.industry.copy(),
                                cap=M.cap.copy())
        getattr(fund_power, "bend", lambda s: None)(study)
        return study
    fund_power.Market = make
    tests = tmp_path / "seal.py"
    tests.write_text("def test_x(): pass\n")
    monkeypatch.setattr(runner, "SEAL_TESTS", tests)
    # the synthetic sample has 12 signals, gate 6 prices three of them
    monkeypatch.setattr(runner, "SHORT_RUN", slice(6, 9))
    bench.ready((2, 3, 4))
    yield fund_power
    sys.modules.pop("fund_power", None)


def test_gate_6_passes_on_an_equal_power_study(bench, power):
    bench("gate", "6")
    found = bench.ledger.read()[-1]["metrics"]
    assert found["signal_days_compared"] == 120 and found["days_cells_differ"] == found["days_names_differ"] == 0
    assert [k[0] for k in bench.kinds()][-2:] == ["priced.gate6", "gate6"]                        # priced under an entry of its own


@pytest.mark.parametrize("what", ["names", "signals", "eligible", "industry", "market_value", "cells", "picks", "dates", "child", "seal tests"])
def test_gate_6_fails_on_each_difference(bench, power, monkeypatch, what):
    def bend(s):
        if what == "names":
            s.syms = s.syms[::-1]
        elif what == "signals":
            s.dates = s.dates + pd.Timedelta(days=1)
        elif what == "eligible":
            s.ok[3, np.flatnonzero(s.ok[3])[0]] = False
        elif what == "industry":
            s.ind[2, 50] += 1
        elif what == "market_value":
            s.cap[2, 50] *= 1.01
    power.bend = bend
    if what == "cells":
        cells = power.cells_of
        power.cells_of = lambda *a: np.where((c := cells(*a)) >= 0, c.max() - c, c)        # the same names are picked
    if what == "picks":
        pick = power.pick
        power.pick = lambda *a: pick(*a)[1:]
    if what == "seal tests":
        runner.SEAL_TESTS.write_text("def test_x(): assert False\n")
    bench.crash = {"dates": "dates", "child": "b"}.get(what, "")
    bench("gate", "6", expect=3)
    assert bench.kinds("gate6") == [("gate6", "BLOCKED", 0)]


# -- the lists of real characteristics ---------------------------------------------

@pytest.fixture
def fund(monkeypatch, tmp_path):
    """The methods that read the published tables, on made-up ones."""
    monkeypatch.setattr(runner, "FUND", tmp_path)
    keys = R.panel_keys(M)
    panel = keys.assign(fundamentals_available_at=keys["trade_date"], **{k: 1.0 for k in R.ITEMS}, loss_two_years=0.0, negative_equity=0.0)
    return SimpleNamespace(real=True, market=M, panel=panel, folder=tmp_path, read_panel=runner.Runner.read_panel)


def test_loss_makers_are_the_flagged_names_and_unknown_is_not_flagged(fund):
    p = fund.panel
    p.loc[p["symbol"].eq(M.symbols[60]), "loss_two_years"] = 1.0
    p.loc[p["symbol"].eq(M.symbols[61]), "negative_equity"] = 1.0
    p.loc[p["symbol"].eq(M.symbols[62]), ["loss_two_years", "negative_equity"]] = np.nan
    out = runner.Runner.loss_makers(fund)
    assert set(np.flatnonzero(out.any(axis=0))) == {60, 61} and out[:, 60][M.listed[:, 60]].all()


def test_loss_makers_leave_both_books(bench, monkeypatch):
    flagged = np.zeros(M.cap.shape, bool)
    flagged[:, 100:104] = True
    monkeypatch.setattr(runner.Runner, "loss_makers", lambda self: flagged)
    bench("lists")
    for which in runner.CASH:
        here = pd.read_parquet(bench.out / f"lists/no_loss_makers_{which}.parquet")["symbol"]
        assert not here.isin(M.symbols[100:104]).any() and len(here)
    assert pd.read_parquet(bench.out / "lists/main_benchmark.parquet")["symbol"].isin(M.symbols[100:104]).any()


def test_a_panel_with_other_market_values_or_early_values_is_refused(fund):
    path = fund.folder / "slow_characteristics_restated.parquet"
    fund.panel.to_parquet(path)
    assert set(runner.Runner.items(fund, M, restated=True)) == set(R.ITEMS)
    row = fund.panel["symbol"].eq(M.symbols[80])
    fund.panel.assign(market_value=fund.panel["market_value"].where(~row, lambda v: v * 1.0001)).to_parquet(path)
    with pytest.raises(ValueError, match="other market values"):
        runner.Runner.items(fund, M, restated=True)
    fund.panel.assign(fundamentals_available_at=fund.panel["trade_date"] + pd.Timedelta(days=1)).to_parquet(path)
    with pytest.raises(ValueError, match="before its report"):
        runner.Runner.items(fund, M, restated=True)


def test_the_early_sample_is_cancelled_when_a_filing_of_its_time_was_not_read(fund, real, monkeypatch):
    f = pd.DataFrame({"symbol": ["000001.SZ", "600000.SH", "830001.BJ"], "report_period": pd.Timestamp("2012-12-31")})
    f.to_parquet(fund.folder / "periodic_reports.parquet")
    f.head(2).to_parquet(fund.folder / "first_reported_values.parquet")
    assert GAP(fund) is None
    f.head(1).to_parquet(fund.folder / "first_reported_values.parquet")
    assert GAP(fund).startswith("1 of 2 filings")
    f.iloc[:0].to_parquet(fund.folder / "periodic_reports.parquet")
    assert GAP(fund) is not None
    real("lists")                                            # its fixture reports a gap
    assert json.loads((real.out / "lists/lists.json").read_text())["cancelled"] == {"early_2014_2015": "not read"}
    assert not (real.out / "lists/early_2014_2015_strategy.parquet").exists()


def test_the_lists_of_the_secondary_runs(bench):
    bench("lists")

    def read(name, which="strategy"):
        return pd.read_parquet(bench.out / f"lists/{name}_{which}.parquet")
    main, late = read("main"), read("one_day_later")
    assert (late["symbol"] == main["symbol"]).all()
    moved, last = dict(zip(M.signals, M.executions)), M.signals[-1]
    assert all(b == (a if a == last else moved[a]) for a, b in zip(main["trade_date"], late["trade_date"]))
    assert late["trade_date"].max() == pd.Timestamp("2025-08-28")                             # nothing executes in September
    assert read("shenzhen", "benchmark")["symbol"].str.endswith(".SZ").all()
    assert read("one_size_group", "benchmark").equals(read("main", "benchmark"))
    assert (main["alpha_score"] == 0).all()                                                   # the list carries no score
    bench("lists", expect=3)
