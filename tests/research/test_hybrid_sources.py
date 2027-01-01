"""The files of the hybrid model as they were on an evening: control 3 rebuilds from these alone."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.factors import fields as F  # noqa: E402
from quantagent.factors.library import library_ranks  # noqa: E402
from quantagent.research import hybrid_inputs as inputs  # noqa: E402
from quantagent.research import hybrid_sources as files  # noqa: E402
from tests.factors.test_fields import CALENDAR, DAYS, NAMES, _world  # noqa: E402


def _write(folder, world):
    def put(path, table):
        path = folder / path
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)

    put(F.PANELS["2016-01-04"], world["panel"])
    put(F.PANELS["2012-01-04"], world["panel"].iloc[:0].drop(columns="buy_excluded"))
    put("u0/pit/share_capital/share_capital.parquet", world["shares"])
    put("u0/pit/industry_sw/industry_sw.parquet", world["membership"])
    put("u0/security_master.parquet", world["listed"].rename("listing_date").rename_axis("symbol").reset_index())
    put("calendar.parquet", pd.DataFrame({"trade_date": CALENDAR, "is_open": True}))
    for name, table in world["flows"].items():
        put(F.MINUTES if name == "intraday" else f"flows/{name}.parquet", table)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """One company changes to an industry that has its first member on session 80, and whose name comes before the others."""
    folder, world = tmp_path_factory.mktemp("data"), _world()
    old = world["membership"].copy()
    old.loc[2, "end_date"] = DAYS[79]
    world["membership"] = pd.concat([old, pd.DataFrame({"symbol": [NAMES[2]], "industry": "Z first", "start_date": DAYS[80], "end_date": pd.NaT, "available_at": DAYS[80]})], ignore_index=True)
    _write(folder, world)
    return folder, F.build(**world)


def _until(folder, day):
    return files.fields_until(folder, folder / "flows", folder / "calendar.parquet", day)


@pytest.mark.parametrize("t", [25, 46, 70, 79, 85, 119])
def test_the_fields_of_a_day_come_out_again_from_what_was_public(made, t):
    folder, whole = made
    store, known = {**whole.values, "universe": whole.universe, "industry": whole.industry}, _until(folder, DAYS[t])
    assert known.sessions.equals(whole.sessions[:t + 1]) and len(known.symbols) == (5 if t < 30 else 6)                                    # one company comes to the market on session 30
    assert files.unlike(store, known, whole.symbols) == {}


def test_a_field_that_saw_a_later_day_is_named(made):
    folder, whole = made
    known, store = _until(folder, DAYS[25]), {name: x.copy() for name, x in {**whole.values, "universe": whole.universe, "industry": whole.industry}.items()}
    store["turnover"][1, 25] += 1e-6
    store["market_up"][0, 3] += 0.1
    store["universe"][2, 9] ^= True
    store["close"][list(whole.symbols).index("688006.SH"), 25] = 10                                    # not listed yet
    store["industry"][0, 10] += 1
    assert files.unlike(store, known, whole.symbols) == {"turnover": 1, "market_up": 1, "universe": 1, "close": 1, "industry": 1}
    with pytest.raises(ValueError, match="not in the store"):
        files.unlike(store, known, whole.symbols[1:])


def test_rows_made_public_later_change_nothing(made, tmp_path):
    folder, _ = made
    world, day = _world(), DAYS[60]
    before = _until(folder, day)
    late = day + pd.Timedelta(hours=23)
    world["flows"] = {name: table.assign(quality_status=table["quality_status"].where(table["available_at"] < late, "SUSPECT")) for name, table in world["flows"].items()}
    world["panel"] = world["panel"].assign(close=lambda p: p["close"].where(p["trade_date"] <= day, 1e6), is_st=lambda p: p["is_st"] | (p["trade_date"] > day))
    world["shares"] = world["shares"].assign(total_shares=lambda s: s["total_shares"].where(s["available_at"] <= day, 1.0))
    _write(tmp_path, world)
    after = _until(tmp_path, day)
    assert all(np.array_equal(x, after.values[name], equal_nan=True) for name, x in before.values.items()) and np.array_equal(before.universe, after.universe)


def test_no_row_from_after_the_evening_reaches_the_builder(made, monkeypatch):
    given = []
    monkeypatch.setattr(F, "build", lambda *a: given.append(a) or made[1])
    _until(made[0], DAYS[25])
    (panel, shares, membership, listed, calendar, flows), evening = given[0], DAYS[25] + F.DECISION
    assert panel["trade_date"].max() == DAYS[25] == calendar.max() and listed.max() <= evening and len(listed) == 5
    assert all(len(x) and x["available_at"].max() <= evening for name, x in {**flows, "shares": shares, "membership": membership}.items() if name not in ("unusual", "institutions", "holders"))
    assert set(flows) == {"margin", "block_trades", "unusual", "institutions", "holders", "intraday"} and len(flows["unusual"]) == 0


def _tables(folder):
    at = pd.DatetimeIndex([DAYS[10], DAYS[20] + pd.Timedelta(hours=21), DAYS[20] + pd.Timedelta(hours=23), pd.Timestamp("2025-09-01")])
    pd.DataFrame({"symbol": NAMES[:4], "report_period": DAYS[0], "ann_date": DAYS[9], "available_at": at, "holders": 5, "ratio_to_previous": 1.0, "same_number_quarters_ago": pd.NA,
                  "quality_status": "OK", "snippet": "x"}).to_parquet(folder / "holders.parquet")
    pd.DataFrame({"master_symbol": [*NAMES[:3], None], "symbol": "no", "available_at": at, "kind": "notice", "classes": "inquiry", "stage": ""}).to_parquet(folder / "notices.parquet")
    pd.DataFrame({"trade_date": DAYS[[10, 20, 21, 10]], "industry": ["b", "a", "a", "Z first"], "u28": [1.0, 2, 3, 4]}).to_parquet(folder / "news.parquet")
    return {name: folder / f"{name}.parquet" for name in ("holders", "notices", "news")}


def test_the_tables_of_the_flows_and_what_was_known_of_them(made, tmp_path):
    folder, whole = made
    got = files.sources(folder, _tables(tmp_path))
    assert len(got.holders) == 3 and list(got.notices["symbol"]) == NAMES[:3] and "master_symbol" not in got.notices                    # nothing after the last day, nothing of a stranger
    assert list(got.news["industry"]) == [2, 1, 1, 0] and whole.industry[2, 85] == 0 and whole.industry[2, 70] == 2                     # the numbers of the fields
    then = files.sources_until(got, DAYS[20])
    assert (len(then.holders), len(then.notices), list(then.news["u28"]), len(then.listed)) == (2, 2, [1, 2, 4], 5)                     # what came at 23:00 is of the next day
    assert files.sources(folder, {}).holders is None


def test_strange_tables_are_refused(made, tmp_path):
    folder, _ = made
    paths = _tables(tmp_path)
    with pytest.raises(ValueError, match="no such table"):
        files.sources(folder, {**paths, "top_holders": paths["news"]})
    for wrong in (pd.read_parquet(paths["news"]).replace("Z first", "nobody"), pd.read_parquet(paths["news"]).iloc[[0, 0]]):
        wrong.to_parquet(tmp_path / "wrong.parquet")
        with pytest.raises(ValueError, match="does not know, or one twice"):
            files.sources(folder, {"news": tmp_path / "wrong.parquet"})


# -- the proofs of the builders --------------------------------------------------------------------------

@pytest.fixture
def proven(tmp_path):
    """A result file about two factors on two days."""
    pd.DataFrame({"symbol": NAMES, "trade_date": DAYS[3], "a": 1.0, "b": 2.0}).to_parquet(tmp_path / "values.parquet")
    said = {"passed": True, "days": ["2020-01-06", "2020-01-07"], "columns": {"a": {"cells": 9}, "b": {"cells": 9}}, "inputs": {"panel": "1", "raw": "7"}, "outputs": {"factors": "2"},
            "code": {"builder.py": "5", "src/other.py": "6"}, "values": {"file": "values.parquet", "sha256": hash_file(tmp_path / "values.parquet")}}

    def ask(of=("a", "b"), registered=None, reads=None, **more):
        return files.proof({**json.loads(json.dumps(said)), **more}, tmp_path, of, {"factors": "2"} if reads is None else reads, registered or {"panel": "1", "factors": "2"}, ["2020-01-07", "2020-01-06"], "builder.py",
                           {"builder.py": "5", "src/other.py": "6", "/builder.py": "5", "../builder.py": "5"}.get)

    return tmp_path, ask


def test_a_proof_must_be_about_the_files_of_the_study(proven):
    folder, ask = proven
    assert ask() == folder / "values.parquet"
    for why, more in (("has not passed", {"passed": "PASS"}), ("its days are", {"days": ["2020-01-06"]}), (r"no cell was compared of \['c'\]", {"columns": {"a": {"cells": 1}, "b": {"cells": 1}, "c": {"cells": 0}}}),
                      ("names no input", {"inputs": {}}), (r"registered ones: \['panel'\]", {"inputs": {"panel": "3"}}), (r"the study reads: \['factors'\]", {"outputs": {"other": "2"}}), (r"the study reads: \['factors'\]", {"outputs": {}}),
                      ("does not hold its own program", {"code": {"src/other.py": "6"}}), (r"it names: \['builder.py'\]", {"code": {"builder.py": "7"}}), (r"it names: \['gone.py'\]", {"code": {"builder.py": "5", "gone.py": "5"}}),
                      (r"it names: \['/builder.py'\]", {"code": {"builder.py": "5", "/builder.py": "5"}}), (r"it names: \['../builder.py'\]", {"code": {"builder.py": "5", "../builder.py": "5"}}),
                      ("table of values", {"values": {"file": "values.parquet", "sha256": "5"}}), ("table of values", {"values": {"file": "none", "sha256": "5"}})):
        with pytest.raises(ValueError, match=why):
            ask(("a", "b", "c") if "'c'" in why else ("a", "b"), **more)
    with pytest.raises(ValueError, match=r"registered ones: \['factors'\]"):
        ask(registered={"panel": "1", "factors": "9"})
    with pytest.raises(ValueError, match="the study reads: none"):
        ask(reads={})


def test_the_library_is_ranked_from_the_values_of_the_builders(tmp_path):
    symbols, g = pd.Index([f"s{n:02d}" for n in range(40)]), np.random.default_rng(1)
    rows = pd.DataFrame({"symbol": symbols, "trade_date": DAYS[5], **{n: g.normal(size=40) for n in "abc"}})
    rows.loc[3, "a"] = np.nan
    universe = np.arange(40) != 7
    one, two = tmp_path / "one.parquet", tmp_path / "two.parquet"
    pd.concat([rows, rows.assign(trade_date=DAYS[6])])[["symbol", "trade_date", "a", "b"]].to_parquet(one)
    rows[["symbol", "trade_date", "c"]].to_parquet(two)
    stored = library_ranks({one: ["a", "b"], two: ["c"]}, symbols, DAYS[5:6], universe[:, None])

    def again(change):
        change.sample(frac=1, random_state=1).to_parquet(tmp_path / "values.parquet")
        return files.library_on(DAYS[5], {one: ["a", "b"], two: ["c"]}, tmp_path / "values.parquet", stored, symbols, universe)

    got, said = again(rows)
    assert np.array_equal(got, stored) and got.shape == (3, 40, 1) and said == {"another rank": [], "another value, the same ranks": []}
    outside, close = rows.copy(), rows.copy()
    outside.loc[7, "b"] = 99                                                                         # not in the universe of the day
    assert again(outside)[1] == {"another rank": [], "another value, the same ranks": ["b"]}
    close["c"] *= 2
    assert again(close)[1] == {"another rank": [], "another value, the same ranks": ["c"]}
    close.loc[4, "c"] = 99
    assert again(close)[1]["another rank"] == ["c"]
    middle = rows.sort_values("b").index[20]                                                         # missing and in the middle both are 0 in the store
    lost = rows.assign(a=rows["a"].fillna(rows["a"].median()))
    assert "a" in again(lost)[1]["another rank"] and "b" in again(rows.assign(b=rows["b"].where(rows.index != middle)))[1]["another rank"]
    pd.read_parquet(two).assign(c=np.nan).to_parquet(two)                                             # nobody has a value: 0 for all, and also for the only one who has
    stored = library_ranks({one: ["a", "b"], two: ["c"]}, symbols, DAYS[5:6], universe[:, None])
    assert again(rows.assign(c=np.nan))[1]["another rank"] == [] and again(rows.assign(c=np.where(np.arange(40) == 4, 1.0, np.nan)))[1]["another rank"] == ["c"]
    with pytest.raises(ValueError, match="no row on"):
        files.library_on(DAYS[6], {one: ["a", "b"], two: ["c"]}, tmp_path / "values.parquet", stored, symbols, universe)


def test_the_gates_of_a_table_are_about_this_file(tmp_path):
    table = tmp_path / "manifest.json"
    table.write_text("x")
    good = {"passed": True, "table": {"file": "manifest.json", "sha256": hash_file(table)}, "gates": {"P0": {"passed": True}, "P1": {"passed": True}}}
    names = ("P1", "P0")
    assert files.gates_open(good, table, names) == []
    for more, why in (({"passed": "yes"}, "it has not passed"), ({"gates": {}}, "lacks the gates ['P0', 'P1']"), ({"gates": {"P0": {"passed": True}}}, "lacks the gates ['P1']"), ({"gates": {**good["gates"], "P9": {"passed": True}}}, "has ['P9'] besides"),
                      ({"gates": {**good["gates"], "P1": {"passed": None}}}, "not passed: ['P1']"), ({"gates": {**good["gates"], "P1": {}}}, "not passed: ['P1']"),
                      ({"table": {**good["table"], "sha256": "0"}}, "another table"), ({"table": {**good["table"], "file": "other.json"}}, "another table"), ({"table": None}, "another table")):
        wrong = files.gates_open({**good, **more}, table, names)
        assert len(wrong) == 1 and why in wrong[0]
    assert "does not know yet" in files.gates_open(good, table, ())[0]
    assert files.GATES["published"] == ("P0", "P1", "P2", "P3", "P4", "P5", "P6") and len(files.GATES["company"]) == 6 and set(files.BUILDERS) == {"library", "company", "published"}


def test_the_items_a_gate_leaves_out_are_taken_by_name():
    items = ["a", "b", "c"]
    for lists in (["c", "a"], {"c": {"2016": 0.4}, "a": {}}):                             # the two builders write it in two ways
        assert files.dropped({"gates": {"P0": {"passed": True}, "P3": {"passed": True, "drop_out": lists}}}, items) == ["a", "c"]
    assert files.dropped({"gates": {"P3": {"drop_out": []}}}, items) == []
    for gates, why in (({}, "0 gates say"), ({"P3": {"passed": True}}, "0 gates say"), ({"P3": {"drop_out": []}, "P4": {"drop_out": []}}, "2 gates say"), ({"P3": {"drop_out": "a"}}, "not one with a list"), ({"P3": {"drop_out": ["z"]}}, r"\['z'\]")):
        with pytest.raises(ValueError, match=why):
            files.dropped({"gates": gates}, items)


def test_the_notices_need_every_gate_and_the_classes_of_each_item(tmp_path):
    """The files as ``u0_notice_build.py`` writes them, and a reading of the classes with the table it was drawn from."""
    table, verdict, classes = tmp_path / "notices.parquet", tmp_path / "verdict.json", tmp_path / "classes.json"
    table.write_text("rows")
    digest, right = hash_file(table), {"titles": 20, "precision": 1.0, "recall": 0.95, "passes": True}
    names = sorted({name for own in files.NOTICE_CLASSES.values() for name in own})
    assert set(files.NOTICE_CLASSES) == set(inputs.NOTICES) and len(names) == 6

    def write(gates=None, vendor=None, made=None, **more):
        status = dict.fromkeys(files.NOTICE_GATES, "PASS")
        built = {name: {"status": "NOT_RUN" if name == "2c_vendor" else "PASS"} for name in files.NOTICE_GATES} | (gates or {})
        (tmp_path / "gates.json").write_text(json.dumps({"gates": built}))
        (tmp_path / "vendor_check.json").write_text(json.dumps({"table_sha256": digest, **(vendor or {})}))
        (tmp_path / "notices.manifest.json").write_text(json.dumps({"content_sha256": digest, "partial": False, **(made or {})}))
        said = {"verdict": "PASS", "status": status, "gates_sha256": hash_file(tmp_path / "gates.json"), "vendor_check_sha256": hash_file(tmp_path / "vendor_check.json")}
        verdict.write_text(json.dumps({**said, **{k: v for k, v in more.items() if k != "read"}}))
        classes.write_text(json.dumps({"table_sha256": digest, "classes": dict.fromkeys(names, right), **more.get("read", {})}))
        return files.notices_open(verdict, classes, table, list(files.NOTICE_CLASSES))

    assert write() == []
    whole = dict.fromkeys(files.NOTICE_GATES, "PASS")
    for more, why in (({"verdict": "BLOCKED"}, "have not passed"), ({"status": {n: "PASS" for n in files.NOTICE_GATES if n != "7_cut"}, "gates": {}}, "lack the gates ['7_cut']"), ({"gates_sha256": "0"}, "about another ['gates']"),
                      ({"vendor_check_sha256": "0"}, "about another ['vendor_check']"), ({"status": {**whole, "5_times": "FAIL"}, "gates": {"5_times": {"status": "FAIL"}}}, "not passed: ['5_times']"),
                      ({"status": {**whole, "4_listing": "NOT_RUN"}, "gates": {"4_listing": {"status": "NOT_RUN"}}}, "not passed: ['4_listing']"),
                      ({"gates": {"5_times": {"status": "FAIL"}}}, "does not say what its gates say"), ({"vendor": {"table_sha256": "0"}}, "another table of notices: ['vendor check']"), ({"vendor": {"table_sha256": None}}, "another table of notices: ['vendor check']"), ({"made": {"content_sha256": "0"}}, "['manifest']"),
                      ({"read": {"table_sha256": "0"}}, "['reading of the classes']"), ({"made": {"partial": True}}, "not known to be whole"), ({"made": {"partial": None}}, "not known to be whole"),
                      ({"read": {"classes": {**dict.fromkeys(names, right), "exchange_inquiry": {**right, "passes": False}}}}, "inquiry reads classes that have not passed: ['exchange_inquiry']"),
                      ({"read": {"classes": {**dict.fromkeys(names, right), "buyback_plan": {**right, "recall": 0.94}}}}, "company_buying reads"),
                      ({"read": {"classes": {name: right for name in names if name != "reduction_done"}}}, "reduction_running reads classes that have not passed: ['reduction_done']")):
        found = write(**more)
        assert any(why in one for one in found) and len(found) <= 2, (more, found)
    write(read={"classes": {**dict.fromkeys(names, right), "exchange_inquiry": {**right, "passes": False}}})
    assert files.notices_open(verdict, classes, table, ["reduction_running", "company_buying", "investigation"]) == []        # a class that fails takes out its own item alone
    (tmp_path / "vendor_check.json").unlink()
    assert "cannot be read" in files.notices_open(verdict, classes, table, ["inquiry"])[0]

    earlier, carried, other = "e" * 64, tmp_path / "carried_over.json", ["these are about another table of notices: ['vendor check', 'reading of the classes']"]
    of_earlier = {"vendor": {"table_sha256": earlier}, "read": {"table_sha256": earlier}}
    good = {"passed": True, "from": {"file": "v2", "sha256": earlier}, "to": {"file": "v3", "sha256": digest}, "pairs": {"file": "pairs.csv", "sha256": "a" * 64}, "added": 5, "added outside the pairs": 0, "removed": 0, "changed": 0}

    def carry(content, **more):
        carried.write_text(json.dumps(content))
        return write(**({"carried_over_sha256": hash_file(carried)} | of_earlier | more))

    assert write(**of_earlier) == other                                                                # an earlier table without the file
    assert carry(good) == []
    assert carry(good, made={"content_sha256": earlier}) == ["these are about another table of notices: ['manifest']"]           # the manifest is always this table's own
    assert carry({**good, "from": {"sha256": "d" * 64}}) == other
    for bad in ({"passed": False}, {"to": {"sha256": "b" * 64}}, {"pairs": {}}, {"added": None}, {"added outside the pairs": 1}, {"removed": 1}, {"changed": 2}, {"changed": False}, {"removed": None}):
        found = carry({**good, **bad})
        assert found[1:] == other and "carried_over.json does not show" in found[0], bad
    for named in ("0" * 64, None):                                                                     # the verdict names the very file, or it does not count
        assert "carried_over.json does not show" in carry(good, carried_over_sha256=named)[0]
    assert carry([1])[1:] == other
    carried.unlink()
    assert "carried_over.json does not show" in write(carried_over_sha256="0" * 64)[0]
