"""FUND_C33 section 8, gates 1, 2, 3 and 5: each check fails when its own condition is broken."""
from __future__ import annotations

import dataclasses
import hashlib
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
    """Five published tables and a rebuild report; ``stamp`` writes manifests and report, ``change`` edits the report first."""
    day = pd.Timestamp("2020-01-31")
    for name in G.TABLES:
        pd.DataFrame({"trade_date": [day] * 2, "fundamentals_available_at": [day, pd.NaT], "name": name}).to_parquet(tmp_path / f"{name}.parquet")

    def stamp(change=lambda tables: None):
        tables = {}
        for name in G.TABLES:
            digest = hash_file(tmp_path / f"{name}.parquet")
            (tmp_path / f"{name}.manifest.json").write_text(json.dumps({"content_hashes": {"x": digest}, "pit_violation_count": 0}))
            tables[name] = {"sha256": digest, "cuts": {c: {"rows": 5, "differences": 0} for c in G.CUTS}}
        change(tables)
        (tmp_path / "truncation_report_v1.json").write_text(json.dumps({"tables": tables}))
    stamp()
    return tmp_path, stamp


def test_gate1_passes_on_published_and_rebuilt_tables(published):
    out = G.gate1_dates(published[0])
    assert out["passed"] and set(out["tables"]) == set(G.TABLES) and "slow_characteristics_restated" in G.TABLES
    assert G.CUTS == ("2017-06-30", "2019-04-26", "2021-10-29", "2024-05-10")


@pytest.mark.parametrize("name", G.TABLES)
def test_gate1_needs_every_table_at_every_cut(published, name):
    folder, stamp = published

    def edit(what):
        def change(tables):
            cut = tables[name]["cuts"][G.CUTS[2]]
            {"table": lambda: tables.pop(name), "cut": lambda: tables[name]["cuts"].pop(G.CUTS[2]), "no rows": lambda: cut.update(rows=0),
             "rows not said": lambda: cut.pop("rows"), "different": lambda: cut.update(differences=1),
             "differences not said": lambda: cut.pop("differences"), "another file": lambda: tables[name].update(sha256="ab" * 32)}[what]()
        return change
    for what in ("table", "cut", "no rows", "rows not said", "different", "differences not said", "another file"):
        stamp(edit(what))
        out = G.gate1_dates(folder)
        assert not out["passed"] and all(p.startswith(name + ":") for p in out["problems"]), what
    stamp()
    manifest = folder / f"{name}.manifest.json"
    for content in ({"content_hashes": {"x": "ab" * 32}, "pit_violation_count": 0},           # published with another content
                    {"content_hashes": {"x": hash_file(folder / f"{name}.parquet")}},          # dates never counted
                    {"content_hashes": {"x": hash_file(folder / f"{name}.parquet")}, "pit_violation_count": 1}):
        manifest.write_text(json.dumps(content))
        assert not G.gate1_dates(folder)["passed"]
    manifest.unlink()                                         # not published at all
    assert G.gate1_dates(folder)["problems"][0] == f"{name}: published"


@pytest.mark.parametrize("name", G.PANELS)
@pytest.mark.parametrize("trade, seen", [("2020-01-31", "2020-02-03"), ("2025-09-01", "2025-08-29")])
def test_gate1_fails_on_a_value_seen_too_early_or_a_day_too_late(published, name, trade, seen):
    folder, stamp = published
    pd.DataFrame({"trade_date": [pd.Timestamp(trade)], "fundamentals_available_at": [pd.Timestamp(seen)]}).to_parquet(folder / f"{name}.parquet")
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


def test_gate3_without_any_event_measures_nothing_and_fails(early):
    b, _ = books(0.05)
    none = pd.DataFrame([event(M.symbols[0], "2025-06-02")]).iloc[:0]
    out = G.gate3_missingness(M, b, none)
    assert not out["passed"] and out["any"] == {"name_months": 0, "gap": None}


# -- gate 5 ----------------------------------------------------------------------

def statements():
    """Two years of readings for every name; one item set per signal."""
    ends = pd.date_range("2022-12-31", "2025-06-30", freq="QE")
    g = np.random.default_rng(0)
    f = pd.DataFrame([(s, e) for s in M.symbols for e in ends], columns=["symbol", "report_period"])
    f["available_at"] = f["report_period"] + pd.Timedelta(days=60)
    level = f["symbol"].map(dict(zip(M.symbols, g.uniform(5e7, 5e8, len(M.symbols)))))
    return f.assign(net_profit_parent=(level * f["report_period"].dt.quarter / 4).round(2), equity_parent=(8 * level).round(2),
                    total_assets=(20 * level).round(2), document_url="finalpage/x.PDF", report_type="a report",
                    announcementId=[str(100000 + i) for i in range(len(f))])


def vendor(f):
    return f[["symbol", "report_period", "net_profit_parent"]], f[["symbol", "report_period", "equity_parent", "total_assets"]]


def inputs(vendor_change=None, vendor_drop=()):
    f = statements()
    panel = sc.signal_panel(R.panel_keys(M), f, f)
    items = R.on_grid(M, panel, R.ITEMS)
    b = R.build_books(M, items)
    v = f[~f["symbol"].isin(vendor_drop)].copy()
    if vendor_change is not None:
        vendor_change(v)
    used, table = G.readings_used(M, b, items, panel), G.readings_table(f, *vendor(v))
    return used, G.numbers_to_check(used, table, NOTHING), table


def by_hand(table, ids, value=""):
    """Rows of the corrections file; without a value the reading is removed."""
    rows = table.set_index("row_id").loc[list(ids)]
    return pd.DataFrame({"announcement_id": rows["announcement_id"], "field": rows["field"], "value": value}).reset_index(drop=True)


NOTHING = pd.DataFrame(columns=["announcement_id", "field", "value"])


def test_gate5_lists_the_readings_behind_the_scores_and_no_others():
    used, listed, table = inputs()
    one = used[used["symbol"].eq(M.symbols[-1])]
    fields = {k: set(v) for k, v in one.groupby("field")["quarter"]}
    first = 2024 * 4 + 1                                      # newest report at 2024-09-30: 2024Q2
    assert min(fields["net_profit_parent"]) == first - 5 and min(fields["equity_parent"]) == first - 1
    assert max(fields["equity_parent"]) < max(fields["net_profit_parent"])                       # never the newest one
    assert not used["symbol"].isin(M.symbols[(~M.eligible).all(axis=0)]).any()
    assert listed.empty and len(table) == 3 * len(statements()) and table["row_id"].is_unique


@pytest.mark.parametrize("factor, listed_too", [(1 / 1.45, False), (1.45, False), (1 / 1.55, True), (1.55, True), (-1, True), (0, True)])
def test_gate5_lists_what_differs_from_the_vendor_by_half_or_in_sign(factor, listed_too):
    def change(v):
        row = v["symbol"].eq(M.symbols[-1]) & v["report_period"].eq("2024-06-30")
        v.loc[row, "net_profit_parent"] *= factor
    _, listed, _ = inputs(change)
    assert listed["check"].tolist() == ["differs_from_vendor"] * listed_too
    assert listed["symbol"].tolist() == [M.symbols[-1]] * listed_too


def test_readings_without_a_vendor_value_are_drawn_at_random():
    _, listed, _ = inputs(vendor_drop=list(M.symbols[-9:]))
    assert listed["check"].eq("no_vendor_random").sum() == 100 and listed["vendor_value"].isna().all()


def test_a_reading_without_vendor_value_is_compared_with_the_same_report_of_other_years():
    f = statements()
    name = M.symbols[-3]
    f.loc[f["symbol"].eq(name) & f["report_period"].eq("2024-06-30"), "net_profit_parent"] *= 10
    used = pd.DataFrame({"symbol": name, "field": "net_profit_parent", "quarter": [2024 * 4 + 1, 2024 * 4 + 2]})
    listed = G.numbers_to_check(used, G.readings_table(f, *vendor(f.iloc[:0])), NOTHING)
    assert listed.loc[listed["check"].eq("no_vendor_far_from_neighbours"), "report_period"].tolist() == ["2024-06-30"]
    alone = f[f["report_period"].eq("2024-06-30") | f["symbol"].ne(name)]                # no neighbour at all
    listed = G.numbers_to_check(used.head(1), G.readings_table(alone, *vendor(f.iloc[:0])), NOTHING)
    assert "no_vendor_far_from_neighbours" in set(listed["check"])


def test_every_value_entered_by_hand_goes_to_the_checker(checked):
    """Otherwise a wrong correction of our own settles a wrong row of the sample and nobody ever looks at it."""
    used, listed, table = inputs()
    first, second, third = table["row_id"].iloc[[0, 5, 9]]
    corrections = pd.concat([by_hand(table, [first, second], "1"), by_hand(table, [third])])
    other = pd.DataFrame({"announcement_id": ["7"], "field": ["revenue"], "value": [""]})         # a field this test does not use
    listed = G.numbers_to_check(used, table, pd.concat([corrections, other]))
    assert listed["check"].tolist() == ["entered_by_hand"] * 2 and set(listed["row_id"]) == {first, second}
    t, _, sample, right = checked
    out = judge((t, listed, sample, right), corrections=pd.concat([corrections, other]))
    assert not out["passed"] and out["not_answered"] == sorted({first, second} - set(right["row_id"])) != []
    assert out["removed_by_hand"] == 1 and out["listed"] == {"entered_by_hand": 2}


def test_a_sample_is_the_smallest_hashes_and_added_readings_barely_change_it():
    table = inputs()[2]
    first = G.draw(table, 400, 1)
    key = {r: hashlib.sha256(f"1|{a}|{f}".encode()).hexdigest() for r, a, f in zip(table["row_id"], table["announcement_id"], table["field"])}
    assert set(first["row_id"]) == set(sorted(key, key=key.get)[:400])
    again = G.draw(table.sample(frac=0.98, random_state=0), 400, 1)
    assert len(set(first["row_id"]) & set(again["row_id"])) > 380
    assert len(set(first["row_id"]) & set(G.draw(table, 400, 2)["row_id"])) < 80                # another seed, another sample
    assert G.SAMPLES == ((400, 1, 2), (800, 2, 4)) and G.MAX_ILLEGIBLE == 0.0005


def answer(value, **change):
    row = {"row_id": "x", "filing_value": f"{value:.2f}", "printed": f"{value:,.2f}", "unit": "元",
           "quote": f"归属于上市公司股东的净利润（元） {value:,.2f} 1,234.00 5.10", "note": ""}
    return {**row, **change}


@pytest.mark.parametrize("row, status", [
    (answer(1234567.89), "answered"), (answer(-1234567.89), "answered"),
    (answer(0, filing_value="-1443900000", printed="（1,443.9）", unit="人民币百万元", quote="净利润 （1,443.9） 382.5"), "answered"),
    (answer(0, filing_value="1443900000", printed="１，４４３．９", unit="百万元", quote="净利润　１，４４３．９　382.5"), "answered"),
    (answer(1234567.89, quote=""), "invalid"),                                                # our value, no line of the filing
    (answer(1234567.89, quote="1,234,567.89"), "invalid"),                                    # no label beside it
    (answer(1234567.89, quote="净利润 1,234,567.80"), "invalid"),                              # not in the line
    (answer(1234567.89, quote="净利润 91,234,567.89"), "invalid"),                             # part of another figure
    (answer(1234567.89, unit="千元"), "invalid"), (answer(1234567.89, unit="美元"), "invalid"), (answer(1234567.89, printed=""), "invalid"),
    (answer(1234567.89, filing_value="1.2m"), "invalid"),
    (answer(0, filing_value="", note="扫描件，读不清"), "illegible"), (answer(0, filing_value=""), "missing")])
def test_an_answer_needs_the_printed_figure_its_unit_and_its_line(row, status):
    assert G.read_answer(row)[0] == status


def test_the_size_of_the_last_digit_follows_the_unit():
    status, value, step = G.read_answer(answer(0, filing_value="1443900000", printed="1,443.9", unit="百万元", quote="净利润 1,443.9"))
    assert (status, value) == ("answered", 1443900000) and step == pytest.approx(1e5)


@pytest.fixture(scope="module")
def checked():
    """The table, one suspicious reading, the first sample, and right answers for all of them."""
    def change(v):
        v.loc[v["symbol"].eq(M.symbols[-1]) & v["report_period"].eq("2024-06-30"), "total_assets"] *= 2
    _, listed, table = inputs(change)
    sample = G.draw(table, 400, 1)
    rows = pd.concat([listed, sample]).drop_duplicates("row_id")
    answers = pd.DataFrame([answer(v, row_id=i) for i, v in zip(rows["row_id"], rows["value"])])[G.ANSWER_COLUMNS]
    return table, listed, sample, answers


def judge(checked, answers=None, table=None, samples=None, ever=(), counted=(), drawn=None, corrections=NOTHING):
    """``drawn`` is the table of the last draw; unless given, the one judged now."""
    t, listed, sample, right = checked
    samples, table = [sample] if samples is None else samples, t if table is None else table
    known = set(right["row_id"]).union(ever, *(s["row_id"] for s in samples))
    return G.gate5_numbers(listed, samples, table, right if answers is None else answers, known, list(counted),
                           table if drawn is None else drawn, corrections)


def scaled(frame, ids, factor):
    return frame.assign(value=frame["value"].where(~frame["row_id"].isin(ids), frame["value"] * factor))


def unreadable(answers, ids):
    hit = answers["row_id"].isin(ids)
    return answers.assign(filing_value=answers["filing_value"].where(~hit, ""), note=answers["note"].where(~hit, "读不清"))


def test_gate5_passes_when_every_answer_equals_the_table(checked):
    out = judge(checked)
    assert out["passed"] and out["samples"] == [{"number": 1, "rows": 400, "wrong": 0, "allowed": 2, "wrong_rows": []}]
    assert judge(checked, checked[3].sample(frac=1, random_state=1))["passed"]                    # in any order


@pytest.mark.parametrize("factor", [1000, 1e-4, -1, 1.001])
def test_one_wrong_value_left_in_the_table_fails(checked, factor):
    table, listed, sample, _ = checked
    for wrong in (listed["row_id"].iloc[0], sample["row_id"].iloc[7]):
        bad = scaled(table, [wrong], factor)
        out = judge(checked, table=bad, samples=[scaled(sample, [wrong], factor)])
        assert not out["passed"] and out["wrong_values_left"] == [wrong]
        assert judge(checked, table=bad[bad["row_id"].ne(wrong)], samples=[scaled(sample, [wrong], factor)])["passed"]      # blanked
        assert judge(checked, samples=[scaled(sample, [wrong], factor)])["passed"]                                          # corrected


@pytest.mark.parametrize("wrong, passes", [(2, True), (3, False)])
def test_the_first_sample_allows_two_wrong_rows_as_drawn(checked, wrong, passes):
    """All are corrected in the current table; the count is that of the table the sample came from."""
    sample = scaled(checked[2], checked[2]["row_id"].iloc[:wrong], 1000)
    out = judge(checked, samples=[sample])
    assert out["passed"] is passes and out["samples"][0]["wrong"] == wrong and not out["wrong_values_left"]


@pytest.mark.parametrize("wrong, passes", [(4, True), (5, False)])
def test_the_second_sample_allows_four(checked, wrong, passes):
    table, _, first, answers = checked
    second = G.draw(table[~table["row_id"].isin(first["row_id"])], 800, 2)
    more = pd.DataFrame([answer(v, row_id=i) for i, v in zip(second["row_id"], second["value"])])[G.ANSWER_COLUMNS]
    samples = [scaled(first, first["row_id"].iloc[:9], 1000), scaled(second, second["row_id"].iloc[:wrong], 1000)]
    out = judge(checked, answers=pd.concat([answers, more]).drop_duplicates("row_id"), samples=samples)
    assert out["passed"] is passes and [s["wrong"] for s in out["samples"]] == [9, wrong]


def test_our_own_values_without_a_quote_are_no_answers(checked):
    out = judge(checked, checked[3].assign(quote=""))
    assert not out["passed"] and out["invalid_answers"] == out["not_answered_count"] == len(checked[3])


def test_a_row_without_an_answer_fails(checked):
    assert not judge(checked, checked[3].iloc[1:])["passed"]
    assert judge(checked, checked[3].iloc[1:])["not_answered"] == [checked[3]["row_id"].iloc[0]]


def test_answers_for_rows_that_were_never_listed_or_given_twice_are_refused(checked):
    extra = pd.concat([checked[3], checked[3].head(1).assign(row_id="f" * 16)])
    with pytest.raises(ValueError, match="never on a list"):
        judge(checked, extra)
    assert judge(checked, extra, ever=["f" * 16])["passed"]                                       # listed before a rebuild
    with pytest.raises(ValueError, match="twice"):
        judge(checked, pd.concat([checked[3], checked[3].head(1)]))
    with pytest.raises(ValueError, match="columns"):
        judge(checked, checked[3].drop(columns="quote"))


def test_a_reading_nobody_can_verify_is_blanked_and_there_are_few(checked, monkeypatch):
    table, listed, sample, answers = checked
    ids = answers["row_id"].iloc[:1]
    unread, without = unreadable(answers, ids), table[~table["row_id"].isin(ids)]
    assert not judge(checked, unread)["checks"]["no_illegible_value_left"]
    assert judge(checked, unread, table=without)["passed"]
    monkeypatch.setattr(G, "MAX_ILLEGIBLE", 0.9 / len(table))
    assert judge(checked, unread, table=without)["checks"]["few_illegible"] is False


@pytest.mark.parametrize("unread, passes", [(1, True), (2, False)])
def test_an_unreadable_row_of_the_sample_counts_as_wrong(checked, unread, passes, monkeypatch):
    monkeypatch.setattr(G, "MAX_ILLEGIBLE", 1)
    table, _, sample, answers = checked
    ids = [i for i in sample["row_id"]][:unread + 1]
    out = judge(checked, unreadable(answers, ids[1:]), table=table[~table["row_id"].isin(ids)], samples=[scaled(sample, ids[:1], 1000)])
    out2 = judge(checked, unreadable(answers, ids), table=table[~table["row_id"].isin(ids)])
    assert out["samples"][0]["wrong"] == out2["samples"][0]["wrong"] == unread + 1 and out["passed"] is out2["passed"] is passes


def test_the_first_count_of_a_sample_stands(checked):
    """Three wrong rows, then the answers are edited to agree with the table: the count stays."""
    table, _, sample, _ = checked
    ids = sorted(sample["row_id"].iloc[:3])
    bad, answers = scaled(sample, ids, 1000), checked[3]
    first = judge(checked, samples=[bad])["samples"]
    assert first == [{"number": 1, "rows": 400, "wrong": 3, "allowed": 2, "wrong_rows": ids}]
    agreeing = pd.DataFrame([answer(v, row_id=i) for i, v in zip(answers["row_id"], scaled(table, ids, 1000).set_index("row_id").loc[answers["row_id"], "value"])])
    again = judge(checked, agreeing[G.ANSWER_COLUMNS], table=scaled(table, ids, 1000), samples=[bad], counted=first)
    assert not again["passed"] and again["samples"] == first and again["checks"]["no_wrong_value_left"]


def test_a_row_counted_wrong_needs_a_change_or_a_correction(checked):
    """One wrong row is allowed, but an edited answer does not settle it."""
    table, _, sample, _ = checked
    one = [sample["row_id"].iloc[0]]
    first = [{"number": 1, "rows": 400, "wrong": 1, "allowed": 2, "wrong_rows": one}]
    out = judge(checked, counted=first)
    assert not out["passed"] and out["unsettled"] == one
    value = table.set_index("row_id")["value"][one[0]]
    assert judge(checked, counted=first, corrections=by_hand(table, one, repr(float(value))))["passed"]       # the table was right: say so with a quote


def test_before_every_answer_is_there_nothing_is_compared(checked):
    out = judge(checked, checked[3].iloc[1:], table=scaled(checked[0], checked[3]["row_id"].iloc[1:9], 1000))
    assert not out["passed"] and out["samples"] == [] and "wrong_values_left" not in out and "checks" not in out


def test_a_change_after_the_draw_needs_a_correction_row(checked):
    """The auditor's case: a tenth of the table times 1.3 after the draw, none of it on the list."""
    table, _, _, answers = checked
    rest = table.loc[~table["row_id"].isin(answers["row_id"]), "row_id"]
    many = rest.sample(frac=0.1, random_state=0)
    out = judge(checked, table=scaled(table, many, 1.3), drawn=table)
    assert not out["passed"] and out["changed_count"] == len(many) and out["checks"]["random_sample"]
    one = rest.iloc[:1]
    value = float(table.set_index("row_id")["value"][one.iloc[0]] * 1.3)
    changed, row = scaled(table, one, 1.3), by_hand(table, one, repr(value))
    assert judge(checked, table=changed, drawn=table, corrections=row)["passed"]
    assert not judge(checked, table=changed, drawn=table, corrections=by_hand(table, one, repr(value * 2)))["passed"]          # another value
    assert not judge(checked, table=changed, drawn=table, corrections=by_hand(table, one))["passed"]                          # should be gone
    gone = table[~table["row_id"].isin(one)]
    assert judge(checked, table=gone, drawn=table, corrections=by_hand(table, one))["passed"]
    assert not judge(checked, table=gone, drawn=table)["passed"] and not judge(checked, table=table, drawn=gone)["passed"]
    found = repr(float(table.set_index("row_id")["value"][one.iloc[0]]))
    assert judge(checked, table=table, drawn=gone, corrections=by_hand(table, one, found))["passed"]                          # read by hand
    late = table.assign(available_at=table["available_at"].where(~table["row_id"].isin(one), pd.Timestamp("2025-01-01")))
    assert not judge(checked, table=late, drawn=table, corrections=row)["passed"]                 # a date is not corrected by hand
