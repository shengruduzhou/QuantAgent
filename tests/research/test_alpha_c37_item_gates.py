"""The gates of the three items from the numbers of shareholders and of the four from the notices, on a made-up store: they pass, and each notices its own fault."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from scripts import alpha_c37_item_gates as gates  # noqa: E402
from tests.research import hybrid_world as world  # noqa: E402

inputs = gates.inputs


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    store = world.store(tmp_path_factory.mktemp("gates") / "store")
    sources = world.sources(store)
    late = sources.holders["symbol"].isin(store.symbols[42:48]) & (sources.holders["report_period"] >= "2015-12-31")         # three of each exchange are overdue from May on
    reports = sources.holders[~late].sort_values(["symbol", "report_period"], ignore_index=True)
    before = [own[(own["report_period"] < r.report_period) & (own["available_at"] <= r.available_at)]["holders"] for _, own in reports.groupby("symbol") for r in own.itertuples()]
    ratio = [round(now / earlier.iloc[-1], 4) if len(earlier) else np.nan for now, earlier in zip(reports["holders"], before)]     # an annual report may come after that of the first quarter
    young = sources.listed.where(~sources.listed.index.isin(store.symbols[[*range(12, 23), *range(60, 71)]]), pd.Timestamp("2015-12-01"))          # a quarter of all: they count after a year only
    return store, sources.__class__(young, reports.assign(ratio_to_previous=ratio), sources.notices)


@pytest.fixture
def ask(made, monkeypatch):
    store, sources = made
    monkeypatch.setattr(gates, "YEARS", range(2016, 2017))
    monkeypatch.setattr(gates.runner, "KNOWN", {"20160629": 2019, "20161031": 2019})
    gone = pd.Series(pd.Timestamp("2016-12-01"), store.symbols[:10])
    return lambda whole=sources: gates.gates(store, whole, gone), sources, store, monkeypatch


def test_the_gates_pass_on_a_whole_table(ask):
    found = ask[0]()
    assert set(found) == set(inputs.HOLDERS) and all(one["passed"] and one["stock-days with a value of those drawn"] > 200 for one in found.values()), found


def test_each_gate_notices_its_own_fault(ask):
    run, sources, store, patch = ask
    own, few = inputs.holder_items, sources.holders["symbol"].isin(store.symbols[:10])
    out = run(sources.__class__(sources.listed, sources.holders.assign(quality_status=np.where(few, "no_number", "OK"))))
    assert out["value_per_holder"]["gate 6"] is False and out["value_per_holder"]["gate 8"] is True and out["report_earlier"]["passed"]
    out = run(sources.__class__(sources.listed, sources.holders[~sources.holders["symbol"].isin(store.symbols[store.symbols.str.endswith(".SH")][:5])]))
    assert out["report_earlier"]["gate 4"] is False and out["report_earlier"]["by year"]["2016"]["all"] > gates.IN_A_YEAR                # one exchange lacks more than the other

    def shifted(reports, cap, *rest):
        values, quarter = own(reports, cap, *rest)
        return {name: x + (name == "report_earlier") for name, x in values.items()}, quarter

    def looks_ahead(reports, cap, *rest):
        values, quarter = own(reports, cap, *rest)
        return {name: x + len(reports) * (name == "value_per_holder") for name, x in values.items()}, quarter

    patch.setattr(inputs, "holder_items", shifted)
    out = run()
    assert out["report_earlier"]["gate 8"] is False and not out["report_earlier"]["passed"] and out["report_earlier"]["gate 7"] is True and out["value_per_holder"]["passed"]
    patch.setattr(inputs, "holder_items", looks_ahead)
    out = run()
    assert out["value_per_holder"]["gate 7"] is False and any(out["value_per_holder"]["cells that differ on the cut days"].values()) and out["report_earlier"]["passed"]


def test_a_report_that_came_earlier_counts_where_a_stock_has_been_listed_for_a_year(ask):
    """Before that nobody has two annual reports, so what is missing there is no fault of the table."""
    run, sources, store, patch = ask
    young = sources.holders["symbol"].isin(sources.listed.index[sources.listed == "2015-12-01"])
    whole = sources.__class__(sources.listed, sources.holders[~young | (sources.holders["report_period"] >= "2015-12-31")])
    assert run(whole)["report_earlier"]["gate 4"] is True
    patch.setattr(gates, "A_YEAR_LISTED", ("holders_number_change",))
    assert run(whole)["report_earlier"]["gate 4"] is False                                # this table can tell the two readings apart


CLEAR = {name: [] for name in inputs.NOTICES}


@pytest.fixture
def notices(ask):
    _, sources, store, patch = ask
    return lambda whole=sources, against=CLEAR: gates.notice_gates(store, whole, against), sources, store, patch


def test_the_gates_of_the_notices_pass_on_a_whole_table(notices):
    run, sources, store, _ = notices
    found = run()
    assert set(found) == set(inputs.NOTICES) and all(one["passed"] and one["stock-days drawn because it is not zero"] == 30 for one in found.values()), found
    inside = np.asarray(store["universe"]) & (store.sessions.year == 2016) & store.symbols.str.endswith(".SH")[:, None]
    value = inputs.notice_items(sources.notices, store.symbols, store.sessions)["inquiry"]
    assert found["inquiry"]["share of the universe"]["2016"]["Shanghai"] == pytest.approx(value[inside].mean()) and 0 < value[inside].mean() < 1
    shut = run(against=CLEAR | {"inquiry": ["a class has failed"]})
    assert [name for name, one in shut.items() if not one["passed"]] == ["inquiry"] and shut["inquiry"]["against it"] == ["a class has failed"]


def test_by_hand_agrees_on_every_session_of_a_stock(notices):
    _, sources, store, _ = notices
    values, seen = inputs.notice_items(sources.notices, store.symbols, store.sessions), {name: set() for name in inputs.NOTICES}
    for s in (0, 30, 77):
        own = sources.notices[sources.notices["symbol"] == store.symbols[s]]
        for t in range(690, len(store.sessions)):
            for name, value in gates.by_hand_of_notices(own, store.sessions[t], store.sessions).items():
                assert value == values[name][s, t], (name, s, t)
                seen[name].add(value)
    assert all(both == {0.0, 1.0} for both in seen.values())


@pytest.mark.parametrize("name", list(inputs.NOTICES))
def test_each_gate_of_the_notices_notices_its_own_fault(notices, name):
    run, sources, _, patch = notices
    own, whole = inputs.notice_items, len(sources.notices)

    def failed(change):
        with patch.context() as now:
            now.setattr(inputs, "notice_items", lambda table, symbols, sessions: {n: change(x, len(table)) if n == name else x for n, x in own(table, symbols, sessions).items()})
            out = run()
        assert all(one["passed"] for n, one in out.items() if n != name)
        return {gate for gate, good in out[name].items() if gate.startswith("gate") and not good}

    assert failed(lambda x, n: np.roll(x, 40, axis=0)) == {"gate 8"}                       # another stock's
    assert failed(lambda x, n: np.where(np.arange(x.shape[1]) % 5 > 0, x, 1 - x)) == {"gate 8"}                # wrong on one day in five
    assert "gate 7" in failed(lambda x, n: np.where(np.arange(len(x))[:, None] == 0, n < whole, x))             # one stock knows how many notices are still to come
    assert failed(lambda x, n: x * 0) == {"gate 8"}                                        # nothing to compare is no proof


def test_a_rare_event_is_asked_for_where_it_is(notices):
    """Of 300 random stock-days hardly one has an event that only one stock ever had."""
    run, sources, store, patch = notices
    rest = sources.notices[~sources.notices["classes"].str.contains("exchange_inquiry")]
    one = pd.DataFrame({"symbol": store.symbols[3], "available_at": [store.sessions[900]], "kind": "notice", "classes": "exchange_inquiry", "stage": ""})
    rare, none = (replace(sources, notices=table) for table in (pd.concat([rest, one], ignore_index=True), rest))
    out = run(rare)["inquiry"]
    assert out["passed"], out
    out = run(none)["inquiry"]
    assert out["gate 8"] is False and not out["differences by hand"] and out["stock-days drawn because it is not zero"] == 0          # nothing to compare is no proof
    own = inputs.notice_items

    def too_long(table, symbols, sessions):
        x = own(table, symbols, sessions)
        x["inquiry"][3, 1151:1191] = 1                     # it ends with session 1150, in the year that is looked at
        return x

    patch.setattr(inputs, "notice_items", too_long)
    assert run(rare)["inquiry"]["gate 8"] is False


def test_the_end_of_a_reduction_counts_from_the_day_after_the_plan():
    days = pd.bdate_range("2016-01-04", periods=300)
    row = lambda day, classes, stage="": {"available_at": pd.Timestamp(day) + pd.Timedelta("18h"), "kind": "notice", "classes": classes, "stage": stage}
    running = lambda *rows, day="2016-04-29": gates.by_hand_of_notices(pd.DataFrame(rows), pd.Timestamp(day), days)["reduction_running"]
    plan = row("2016-03-01", "reduction_plan")
    assert running(plan) == 1 == running(plan, row("2016-03-01", "reduction_done", "ended")) == running(plan, row("2016-03-02", "reduction_done", "progress"))
    assert running(plan, row("2016-03-02", "other||reduction_done", "result")) == 0
    assert running(plan, row("2016-04-29", "reduction_done", "ended")) == 1 and running(plan, row("2016-04-28", "reduction_done", "ended")) == 0       # known from the next day on


def test_the_evidence_names_the_three_files_it_is_about(notices, tmp_path, monkeypatch):
    _, sources, store, patch = notices
    patch.setattr(gates, "DATA", tmp_path)
    patch.setattr(gates, "first_store", lambda: (store, {"universe.npy": "0"}))
    patch.setattr(gates.files, "sources", lambda data, which: sources)
    asked = []
    patch.setattr(gates.files, "notices_open", lambda verdict, classes, table, items: asked.append((verdict, classes, table, items)) or [])
    for file in ("v/notices.parquet", "v/verdict.json", "read.json"):
        (tmp_path / file).parent.mkdir(exist_ok=True)
        (tmp_path / file).write_text(file)
    gates.main(["notices", "--table", "v/notices.parquet", "--classes", "read.json", "--out", str(tmp_path / "out.json")])
    said = json.loads((tmp_path / "out.json").read_text())
    assert said["passed"] is True and {part: said[part] for part in ("table", "verdict", "notice classes")} == {
        part: {"file": file, "sha256": gates.hash_file(tmp_path / file)} for part, file in (("table", "v/notices.parquet"), ("verdict", "v/verdict.json"), ("notice classes", "read.json"))}
    assert asked == [(tmp_path / "v/verdict.json", tmp_path / "read.json", tmp_path / "v/notices.parquet", [name]) for name in inputs.NOTICES]
    with pytest.raises(SystemExit, match="refusing to write over"):
        gates.main(["notices", "--table", "v/notices.parquet", "--classes", "read.json", "--out", str(tmp_path / "out.json")])
    (tmp_path / "v/verdict.json").unlink()
    assert gates.of_notices("v/notices.parquet", "read.json")["verdict"]["sha256"] is None
