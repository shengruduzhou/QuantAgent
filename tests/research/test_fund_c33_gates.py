"""FUND_C33 section 8, gates 1, 2, 3 and 5: each check fails when its own condition is broken."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import slow_characteristics as sc
from quantagent.data.manifest import hash_file
from quantagent.research import fund_c33 as R
from quantagent.research import fund_c33_gates as G
from tests.research import fund_c33_data as data

M = data.market()
LATE = M.symbols[70:80]                                       # large names, eligible every month


def books(missing=0.02, drop=None):
    items = R.placebo_items(M, 2, missing)
    if drop is not None:
        for a in items.values():
            a[drop] = np.nan
    return R.build_books(M, items), items


def master(gone=LATE):
    return data.master().assign(delisting_date=lambda f: pd.Series(pd.Timestamp("2025-08-01")).repeat(len(f)).to_numpy()).assign(
        delisting_date=lambda f: f["delisting_date"].where(f["symbol"].isin(gone)))


# -- gate 1 ----------------------------------------------------------------------

@pytest.fixture
def published(tmp_path):
    (tmp_path / "pit_statements.parquet").write_bytes(b"table")
    day = pd.Timestamp("2020-01-31")
    pd.DataFrame({"trade_date": [day] * 2, "fundamentals_available_at": [day, pd.NaT]}).to_parquet(tmp_path / "slow_characteristics.parquet")

    def stamp(**report):
        hashes = {}
        for name in ("pit_statements", "slow_characteristics"):
            hashes[name] = hash_file(tmp_path / f"{name}.parquet")
            (tmp_path / f"{name}.manifest.json").write_text(json.dumps(
                {"content_hashes": {"x": hashes[name]}, "pit_violation_count": 0}))
        (tmp_path / "truncation_report_v1.json").write_text(json.dumps({
            "pit_statements_sha256": hashes["pit_statements"], "panel_sha256": hashes["slow_characteristics"],
            "differences": 0, "cuts": {"2017-06-30": {}}, **report}))
    stamp()
    return tmp_path, stamp


def test_gate1_passes_on_a_published_and_rebuilt_panel(published):
    assert G.gate1_dates(published[0])["passed"]


def test_gate1_fails_on_each_missing_proof(published):
    folder, stamp = published
    stamp(differences=1)
    assert not G.gate1_dates(folder)["passed"]
    stamp(cuts={})
    assert not G.gate1_dates(folder)["passed"]
    stamp()
    (folder / "pit_statements.parquet").write_bytes(b"another table")          # not the one that was rebuilt
    assert not G.gate1_dates(folder)["passed"]
    stamp()
    (folder / "truncation_report_v1.json").unlink()
    assert not G.gate1_dates(folder)["passed"]


@pytest.mark.parametrize("trade, seen", [("2020-01-31", "2020-02-03"), ("2025-09-01", "2025-08-29")])
def test_gate1_fails_on_a_value_seen_too_early_or_a_day_too_late(published, trade, seen):
    folder, stamp = published
    pd.DataFrame({"trade_date": [pd.Timestamp(trade)], "fundamentals_available_at": [pd.Timestamp(seen)]}).to_parquet(
        folder / "slow_characteristics.parquet")
    stamp()
    assert not G.gate1_dates(folder)["passed"]


def test_gate1_fails_on_an_empty_folder(tmp_path):
    assert not G.gate1_dates(tmp_path)["passed"]


# -- gate 2 ----------------------------------------------------------------------

def test_gate2_passes_with_good_coverage_and_reports_it():
    b, items = books()
    out = G.gate2_coverage(M, b, items, master())
    assert out["passed"] and out["later_delisted"]["names"] == 10 and out["later_delisted"]["name_months"] == 110
    assert set(out["items_by_year"][2025]) == {"scored", *R.ITEMS}


@pytest.mark.parametrize("which", ["every_day", "every_size_third", "every_industry", "later_delisted"])
def test_gate2_fails_on_each_condition_alone(which):
    use = M.eligible
    drop = np.zeros(use.shape, bool)
    if which == "every_day":
        names = np.flatnonzero(use[4])
        drop[4, names[::5]] = True                            # 20% missing on one day, spread over sizes
    elif which == "every_size_third":
        names = np.flatnonzero(use[4])
        largest = names[np.argsort(M.cap[4][names])][-12:]    # 14% of the day, 43% of its largest third
        drop[4, largest] = True
    elif which == "every_industry":                           # 3 of the 8 eligible names of a small industry
        drop[:, [60, 80, 100]] = True
    else:
        drop[:, M.symbols.isin(LATE[:4])] = True
    m = M
    if which == "every_industry":
        small = np.broadcast_to(np.where(np.arange(len(M.symbols)) % 10 == 0, 1, 0), use.shape)
        m = dataclasses.replace(M, industry=small)
    items = R.placebo_items(m, 2, 0.0)
    for a in items.values():
        a[drop] = np.nan
    out = G.gate2_coverage(m, R.build_books(m, items), items, master())
    assert [k for k, ok in out["checks"].items() if not ok] == [which] and not out["passed"]


def test_gate2_judges_a_year_of_later_delisted_names_only_with_200_name_months(monkeypatch):
    drop = np.zeros(M.eligible.shape, bool)
    drop[np.ix_(M.signals.year == 2024, M.symbols.isin(LATE[:4]))] = True       # 60% of 40 name-months, 85% overall
    b, items = books(0.0, drop)
    assert G.gate2_coverage(M, b, items, master())["checks"]["later_delisted"]
    monkeypatch.setattr(G, "MIN_YEAR_NAMES", 40)
    assert not G.gate2_coverage(M, b, items, master())["checks"]["later_delisted"]


# -- gate 3 ----------------------------------------------------------------------

def event(symbol, day, kind="accounting_error_correction"):
    return {"symbol": symbol, "ann_date": pd.Timestamp(day), "event_kind": kind, "report_period": pd.NaT}


@pytest.fixture
def early(monkeypatch):
    monkeypatch.setattr(G, "LAST_CORRECTION_SIGNAL", pd.Timestamp("2025-01-31"))        # five of the synthetic signals


def test_gate3_passes_when_missing_scores_do_not_foretell_a_correction(early):
    drop = np.zeros(M.eligible.shape, bool)
    drop[:, ::10] = True                                      # the same tenth of both groups
    b, _ = books(0.0, drop)
    events = pd.DataFrame([event(s, "2025-06-02", k) for s in M.symbols[60:90] for k in G.CORRECTIONS])
    out = G.gate3_missingness(M, b, events)
    assert out["passed"] and out["name_months"] == M.eligible[:5].sum()
    assert out["any"]["name_months"] == out["report_correction"]["name_months"] == M.eligible[:5, 60:90].sum()


def test_gate3_fails_when_names_without_a_score_are_corrected_later(early):
    drop = np.zeros(M.eligible.shape, bool)
    drop[:, 60:64] = True
    b, _ = books(0.0, drop)
    events = pd.DataFrame([event(s, "2025-06-02") for s in M.symbols[60:90]])
    out = G.gate3_missingness(M, b, events)
    assert not out["passed"] and out["any"]["gap"] == pytest.approx(M.eligible[:5, 60:64].sum() / M.eligible[:5, 60:90].sum())
    only = G.gate3_missingness(M, b, events.assign(event_kind="report_correction"))
    assert not only["passed"]                                 # and nothing measured for accounting errors


def test_gate3_accounting_errors_must_hold_on_their_own(early):
    drop = np.zeros(M.eligible.shape, bool)
    drop[:, 60:61] = True
    b, _ = books(0.0, drop)
    events = pd.DataFrame([event(s, "2025-06-02", "corrected_version") for s in M.symbols[60:120]]
                          + [event(s, "2025-06-02") for s in M.symbols[60:64]])
    out = G.gate3_missingness(M, b, events)
    assert abs(out["any"]["gap"]) < 0.05 < out["accounting_error_correction"]["gap"] and not out["passed"]


@pytest.mark.parametrize("day, counted", [("2025-01-31", 4), ("2025-02-03", 5), ("2024-09-30", 0), ("2025-09-01", 0)])
def test_gate3_counts_corrections_after_the_signal_and_up_to_the_last_day(early, day, counted):
    b, _ = books(0.0)
    out = G.gate3_missingness(M, b, pd.DataFrame([event(M.symbols[119], day)]))
    assert out["any"]["name_months"] == counted


@pytest.mark.parametrize("day, counted", [("2024-12-30", 3), ("2024-12-31", 2)])
def test_gate3_window_ends_on_the_same_day_of_the_last_month_inclusive(early, monkeypatch, day, counted):
    monkeypatch.setattr(G, "WINDOW_MONTHS", 3)                # signals 2024-09-30, 10-31, 11-29, 12-31, 2025-01-31
    b, _ = books(0.0)
    assert G.gate3_missingness(M, b, pd.DataFrame([event(M.symbols[119], day)]))["any"]["name_months"] == counted


# -- gate 5 ----------------------------------------------------------------------

def statements():
    """Two years of readings for every name; one item set per signal."""
    ends = pd.date_range("2022-12-31", "2025-06-30", freq="QE")
    g = np.random.default_rng(0)
    f = pd.DataFrame([(s, e) for s in M.symbols for e in ends], columns=["symbol", "report_period"])
    f["available_at"] = f["report_period"] + pd.Timedelta(days=60)
    level = f["symbol"].map(dict(zip(M.symbols, g.uniform(5e7, 5e8, len(M.symbols)))))
    return f.assign(net_profit_parent=level * f["report_period"].dt.quarter / 4, equity_parent=8 * level,
                    total_assets=20 * level, document_url="finalpage/x.PDF")


def inputs(vendor_change=None, vendor_drop=()):
    f = statements()
    panel = sc.signal_panel(R.panel_keys(M), f, f)
    items = R.on_grid(M, panel, R.ITEMS)
    b = R.build_books(M, items)
    vendor = f[~f["symbol"].isin(vendor_drop)].copy()
    if vendor_change is not None:
        vendor_change(vendor)
    used = G.readings_used(M, b, items, panel)
    return used, G.numbers_to_check(used, f, vendor[["symbol", "report_period", "net_profit_parent"]],
                                    vendor[["symbol", "report_period", "equity_parent", "total_assets"]])[0], f


def test_gate5_lists_the_readings_behind_the_scores_and_no_others():
    used, listed, f = inputs()
    one = used[used["symbol"].eq(M.symbols[-1])]
    fields = {k: set(v) for k, v in one.groupby("field")["quarter"]}
    first = 2024 * 4 + 1                                      # newest report at 2024-09-30: 2024Q2
    assert min(fields["net_profit_parent"]) == first - 5 and min(fields["equity_parent"]) == first - 1
    assert max(fields["equity_parent"]) < max(fields["net_profit_parent"])                       # never the newest one
    assert not used["symbol"].isin(M.symbols[(~M.eligible).all(axis=0)]).any()
    assert listed["check"].value_counts().to_dict() == {"table_random": 400}


def test_gate5_lists_unit_and_sign_errors_against_the_vendor_and_missing_vendor_values():
    def change(v):
        row = v["symbol"].eq(M.symbols[-1]) & v["report_period"].eq("2024-06-30")
        v.loc[row, "net_profit_parent"] /= 1e4
        row = v["symbol"].eq(M.symbols[-2]) & v["report_period"].eq("2024-06-30")
        v.loc[row, "net_profit_parent"] *= -1
    _, listed, f = inputs(change, vendor_drop=[M.symbols[-3]])
    far = listed[listed["check"].eq("differs_from_vendor")]
    assert set(far["symbol"]) == {M.symbols[-1], M.symbols[-2]} and len(far) == 2
    assert set(listed.loc[listed["check"].eq("no_vendor_random"), "symbol"]) == {M.symbols[-3]}
    assert listed["filing_value"].isna().all() and listed["document_url"].notna().all()


def test_a_reading_without_vendor_value_is_compared_with_the_same_report_of_other_years():
    f = statements()
    name = M.symbols[-3]
    row = f["symbol"].eq(name) & f["report_period"].eq("2024-06-30")
    f.loc[row, "net_profit_parent"] *= 10
    used = pd.DataFrame({"symbol": name, "field": "net_profit_parent", "quarter": [2024 * 4 + 1, 2024 * 4 + 2]})
    none = f.iloc[:0]
    listed = G.numbers_to_check(used, f, none[["symbol", "report_period", "net_profit_parent"]],
                                none[["symbol", "report_period", "equity_parent", "total_assets"]])[0]
    assert listed.loc[listed["check"].eq("no_vendor_far_from_neighbours"), "report_period"].tolist() == ["2024-06-30"]
    alone = f[f["report_period"].eq("2024-06-30") | f["symbol"].ne(name)]                # no neighbour at all
    listed = G.numbers_to_check(used.head(1), alone, none[["symbol", "report_period", "net_profit_parent"]],
                                none[["symbol", "report_period", "equity_parent", "total_assets"]])[0]
    assert "no_vendor_far_from_neighbours" in set(listed["check"])


def test_gate5_reads_the_comparison_back():
    _, listed, _ = inputs(vendor_drop=[M.symbols[-3]])
    listed = pd.concat([listed, listed[listed["check"].eq("no_vendor_random")].head(1).assign(check="differs_from_vendor")])
    done = listed.assign(filing_value=listed["value"])
    random = int(listed["check"].eq("no_vendor_random").sum())
    judge = lambda f, n=3000: G.gate5_numbers(listed, f, n, random)  # noqa: E731
    assert judge(done)["passed"]
    assert judge(done.sample(frac=1, random_state=1))["passed"]                           # order does not matter
    table = np.flatnonzero(done["check"].eq("table_random"))
    for wrong, ok in ((2, True), (3, False)):                                             # 99.5% of 400
        f = done.copy()
        f.iloc[table[:wrong], f.columns.get_loc("filing_value")] *= 10_000
        assert judge(f)["passed"] is ok
    f = done.copy()
    f.loc[f["check"].eq("differs_from_vendor"), "filing_value"] = np.nan                  # one open row
    assert not judge(f, 1999)["passed"] and judge(f, 2000)["passed"]                      # 0.05% of the readings used
    f = done.copy()
    f.iloc[np.flatnonzero(f["check"].eq("no_vendor_random"))[0], f.columns.get_loc("filing_value")] = 1.0
    assert not judge(f)["passed"]                                                         # the same limit: none of these few
    assert not judge(listed)["passed"]                                                    # nothing filled in
    with pytest.raises(ValueError, match="not the prepared list"):
        judge(done.iloc[1:])
    with pytest.raises(ValueError, match="not the prepared list"):
        judge(done.assign(value=done["value"] * 2, filing_value=done["value"] * 2))
