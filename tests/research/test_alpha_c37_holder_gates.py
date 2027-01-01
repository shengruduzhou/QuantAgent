"""The gates of the three items from the numbers of shareholders, on a made-up store: they pass, and each notices its own fault."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from scripts import alpha_c37_holder_gates as gates  # noqa: E402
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
    return store, sources.__class__(young, reports.assign(ratio_to_previous=ratio))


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
