"""ENG_DATA34: a second source is used only where two agree and every doubt stays UNKNOWN (made-up rows)."""
from __future__ import annotations

import hashlib
import importlib
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import second_source as ss
from quantagent.data.ashare.st_announcements import Calendar

REPO = Path(__file__).resolve().parents[2]
DAYS = pd.bdate_range("2020-03-02", periods=10)
CALENDAR = Calendar.from_dates(DAYS)


@pytest.fixture()
def command(monkeypatch, tmp_path):
    monkeypatch.setenv("QUANTAGENT_HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    sys.modules.pop("u0_second_source", None)
    module = importlib.import_module("u0_second_source")
    yield module
    sys.modules.pop("u0_second_source", None)


# --- files ---

def _pinned(content: bytes) -> ss.Pinned:
    return ss.Pinned("https://example.invalid/x", len(content), hashlib.sha256(content).hexdigest())


def test_a_file_of_another_content_never_gets_the_name(tmp_path) -> None:
    target = tmp_path / "raw/x"
    with pytest.raises(ss.SecondSourceError, match="sha256"):
        ss.fetch_file(target, _pinned(b"good"), lambda url: io.BytesIO(b"evil"), attempts=2, sleep=lambda s: None)
    assert list(target.parent.iterdir()) == []
    assert ss.fetch_file(target, _pinned(b"good"), lambda url: io.BytesIO(b"good")) == "new"
    assert ss.fetch_file(target, _pinned(b"good"), None) == "there"          # no request for a verified file
    target.write_bytes(b"evil")
    with pytest.raises(ss.SecondSourceError, match="not the pinned file"):
        ss.fetch_file(target, _pinned(b"good"), None)


@pytest.mark.parametrize("member", ["../out.txt", "/abs.txt", "a/model.pkl"])
def test_an_archive_with_a_bad_member_is_not_unpacked(tmp_path, member) -> None:
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a/good.txt", "1")
        z.writestr(member, "2")
    with pytest.raises(ss.SecondSourceError, match="refused members"):
        ss.unpack(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_link_is_refused_and_a_folder_can_stay_packed(tmp_path) -> None:
    linked = tmp_path / "a.tar.gz"
    with tarfile.open(linked, "w:gz") as t:
        info = tarfile.TarInfo("a/link.txt")
        info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
        t.addfile(info)
    with pytest.raises(ss.SecondSourceError):
        ss.unpack(linked, tmp_path / "out")
    packed = tmp_path / "b.zip"
    with zipfile.ZipFile(packed, "w") as z:
        z.writestr("a/good.txt", "1")
        z.writestr("a/financial/pit.data", "2")
    assert ss.unpack(packed, tmp_path / "b", leave="a/financial/") == 1
    assert [p.name for p in (tmp_path / "b").rglob("*") if p.is_file()] == ["good.txt"]


def test_fetch_needs_the_network_switch(command, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(command.ss, "fetch_file", lambda *a, **k: pytest.fail("a request without the switch"))
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "fetch"])
    with pytest.raises(SystemExit, match="allow-network"):
        command.main()


# --- readers ---

def test_qlib_bars_become_raw_prices_shares_and_yuan(tmp_path) -> None:
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars/day.txt").write_text("\n".join(str(d.date()) for d in DAYS[:4]))
    for name in ("sh600001", "sh000300"):                                   # an index is no stock
        folder = tmp_path / "features" / name
        folder.mkdir(parents=True)
        values = {"open": [5, 5], "high": [6, 6], "low": [4, 4], "close": [5, np.nan], "volume": [20, 20],
                  "amount": [100, 100], "factor": [0.5, 0.5]}
        for field, v in values.items():
            np.array([1, *v], dtype="<f4").tofile(folder / f"{field}.day.bin")
    bars = ss.read_qlib(tmp_path, DAYS[0], DAYS[3])
    assert len(bars) == 1 and bars["symbol"][0] == "600001.SH" and bars["trade_date"][0] == DAYS[1]
    assert bars.loc[0, ["open", "high", "low", "close", "volume", "amount"]].tolist() == [10, 12, 8, 10, 1000, 100000]


def test_a_minute_without_a_trade_does_not_set_the_open(tmp_path) -> None:
    stamp = pd.to_datetime(["2020-03-02 09:30", "2020-03-02 09:31", "2020-03-02 15:00", "2020-03-03 09:31"])
    pd.DataFrame({"timestamp": stamp, "open": [9.0, 10, 11, 1], "high": [9.0, 10, 12, 1], "low": [9.0, 10, 11, 1],
                  "close": [9.0, 10, 11.5, 1], "volume": [0, 100, 200, 5], "turnover": [0.0, 1000, 2300, 5]}
                 ).to_parquet(tmp_path / "m.parquet")
    day = ss.minute_daily(tmp_path / "m.parquet", "600001.SH", "2020-03-02", "2020-03-02")
    assert len(day) == 1
    assert day.iloc[0][["open", "high", "low", "close", "volume", "amount"]].tolist() == [10, 12, 10, 11.5, 300, 3300]


# --- the ST flag ---

def _rows(a, b) -> pd.DataFrame:
    return pd.DataFrame({"symbol": "600001.SH", "trade_date": DAYS[:len(a)], "a": pd.array(a, dtype="boolean"),
                         "b": pd.array(b, dtype="boolean")})


def _events(*rows) -> pd.DataFrame:
    return pd.DataFrame([{"symbol": "600001.SH", "event": e, "effective_date": pd.Timestamp(d), "effective_basis": basis,
                          "announcement_id": str(i)} for i, (e, d, basis) in enumerate(rows)],
                        columns=["symbol", "event", "effective_date", "effective_basis", "announcement_id"])


def _names(*rows) -> pd.DataFrame:
    return pd.DataFrame([{"symbol": "600001.SH", "observed_at": pd.Timestamp(d), "sec_name": n} for d, n in rows],
                        columns=["symbol", "observed_at", "sec_name"])


NA = pd.NA


def _states(a, b, events=(), names=()) -> list[str]:
    return ss.settle(_rows(a, b), _events(*events), _names(*names), CALENDAR)[0]["state"].tolist()


def test_a_row_only_one_source_has_is_a_difference() -> None:
    spans = ss.difference_spans(_rows([False, NA, NA, True], [False, False, True, True]))
    assert spans["pair"].tolist() == ["NA|False", "NA|True"] and spans["rows"].sum() == 2


def test_a_difference_without_evidence_stays_unknown() -> None:
    assert _states([False, True, True], [False, False, True]) == ["FALSE", "UNKNOWN", "TRUE"]


def test_the_date_read_in_the_notice_settles_the_day() -> None:
    a, b = [False, True, True, True], [False, False, False, True]
    assert _states(a, b, [("IMPLEMENT", DAYS[2], "body:start_field")]) == ["FALSE", "FALSE", "TRUE", "TRUE"]
    assert _states(a, b, [("IMPLEMENT", DAYS[2], "rule:next_session+1")]) == ["FALSE", "UNKNOWN", "UNKNOWN", "TRUE"]
    # effective on the session after the span: the whole span is still before the warning
    assert _states(a, b, [("IMPLEMENT", DAYS[3], "body:start_field")]) == ["FALSE", "FALSE", "FALSE", "TRUE"]


def test_events_and_names_that_contradict_settle_nothing() -> None:
    a, b = [False] + [NA] * 7, [False] * 8
    two = [("IMPLEMENT", DAYS[2], "body:x"), ("IMPLEMENT", DAYS[4], "body:x")]
    assert _states(a, b, two)[1:] == ["UNKNOWN"] * 7
    assert _states(a, b, names=[(DAYS[4], "某某股份")]) == ["FALSE"] * 8
    assert _states(a, b, names=[(DAYS[3], "某某股份"), (DAYS[5], "*ST某某")])[1:] == ["UNKNOWN"] * 7
    assert _states(a, b, [("REVOKE", DAYS[1], "body:x")], [(DAYS[5], "ST某某")])[1:] == ["UNKNOWN"] * 7


def test_a_delisting_period_is_not_st() -> None:
    assert _states([True, True, NA], [True, True, True], [("DELIST_PERIOD", DAYS[2], "body:x")]) == ["TRUE", "TRUE", "FALSE"]


def test_sessions_without_trade_are_unknown_where_the_state_changed() -> None:
    rows = pd.DataFrame({"symbol": "600001.SH", "trade_date": DAYS[[0, 2, 5]], "state": ["FALSE", "FALSE", "TRUE"]})
    out = ss.close_gaps(rows, CALENDAR)
    assert out.loc[out["state"].eq("UNKNOWN"), "trade_date"].tolist() == list(DAYS[3:5])


# --- bars ---

def _bar(symbol: str, day, **change) -> dict:
    return {"symbol": symbol, "trade_date": day, "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.2, "volume": 1000.0,
            "amount": 10100.0, **change}


@pytest.mark.parametrize("change", [{"close": 10.21}, {"volume": 1150.0}, {"amount": 10104.0}, {"amount": np.nan}])
def test_one_bad_row_keeps_the_whole_stock_out(change) -> None:
    first = pd.DataFrame([_bar(s, d) for s in ("600001.SH", "600002.SH") for d in DAYS[:2]])
    second = pd.DataFrame([_bar("600001.SH", DAYS[0]), _bar("600001.SH", DAYS[1], **change),
                           _bar("600002.SH", DAYS[0]), _bar("600002.SH", DAYS[1])])
    good, verdict = ss.confirmed_rows(first, first, second)
    assert set(good["symbol"]) == {"600002.SH"} and verdict["left_out"] == ["600001.SH"] and verdict["agree"] == 3


def test_turnover_in_another_unit_is_not_confirmed_by_agreement() -> None:
    lots = pd.DataFrame([_bar("600001.SH", DAYS[0], volume=10.0)])
    good, verdict = ss.confirmed_rows(lots, lots, lots)
    assert good.empty and verdict["by_field"]["units"] == 1


# --- factors ---

def test_factor_steps_move_to_the_next_traded_session_and_compare() -> None:
    levels = pd.DataFrame({"symbol": "600001.SH", "date": DAYS[[0, 2, 4]], "factor": [1.0, 1.1, 1.1005]})
    steps = ss.factor_steps(levels)
    assert steps["ex_date"].tolist() == [DAYS[2]]                            # a step below the tolerance is none
    traded = pd.DataFrame({"symbol": "600001.SH", "trade_date": DAYS[[0, 1, 5]]})
    moved = ss.on_traded_day(pd.concat([steps, steps.assign(ex_date=DAYS[3])]), traded)
    assert moved["ex_date"].tolist() == [DAYS[5]] and moved["step"][0] == pytest.approx(1.21)
    table = ss.compare_steps(steps, {"x": steps, "y": steps.iloc[:0]})
    assert table["x_equal"].tolist() == [True] and table["y_equal"].tolist() == [False]


# --- the FRESH panel ---

def _panel() -> pd.DataFrame:
    days = pd.bdate_range("2026-06-01", periods=4)
    base = {"available_at": days[0], "source": "s", "source_type": "t", "source_reliability": 0.7, "point_in_time_valid": True,
            "is_suspended": 0.0, "is_limit_up": 0.0, "is_limit_down": 0.0, "st_evidence_sha256": None,
            "is_st_provenance": "current_snapshot_broadcast_unverified_no_dated_evidence"}
    rows = [{**_bar(s, d, close=c), **base, "is_st": s == "600001.SH"} for s in ("600001.SH", "600002.SH")
            for d, c in zip(days, (10.0, 10.5, 10.5, 10.5)) if (s, d) != ("600002.SH", days[2])]
    out = pd.DataFrame(rows).sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    out.loc[out["symbol"].eq("600001.SH") & out["trade_date"].eq(days[1]), "is_limit_up"] = 1.0       # 5 % of a wrong ST
    return out


def _evidence(tmp_path, symbols):
    from quantagent.data.providers.st_pit import load_historical_st_evidence
    path = tmp_path / "e.parquet"
    pd.DataFrame({"symbol": symbols, "start_date": pd.DatetimeIndex(["2026-05-01"] * len(symbols)).as_unit("ns"),
                  "end_date": pd.DatetimeIndex(["2026-07-26"] * len(symbols)).as_unit("ns"),
                  "is_st": False, "available_at": "2026-05-01T00:00:00+08:00"}).to_parquet(path)
    return load_historical_st_evidence(path)


def test_the_missing_bar_the_state_and_its_flags_enter_together(command, tmp_path) -> None:
    from recompute_limit_flags import differences
    panel, day = _panel(), pd.bdate_range("2026-06-01", periods=4)[2]
    bars = pd.DataFrame([_bar("600002.SH", day, close=11.55, high=11.55)])
    none = lambda frame: pd.DataFrame({"symbol": pd.Series(dtype=str), "trade_date": pd.Series(dtype="datetime64[ns]")})
    out, changed, counts = command.new_panel(panel, bars, _evidence(tmp_path, ["600001.SH", "600002.SH"]), none, differences)
    assert len(out) == len(panel) + 1 and set(out["is_st_provenance"]) == {"dated_pit_st_evidence"} and not out["is_st"].any()
    added = out[out["symbol"].eq("600002.SH") & out["trade_date"].eq(day)].iloc[0]
    assert added["is_limit_up"] == 1.0 and added["source"] == command.SOURCE
    assert counts["is_st"] == {"false_to_true": 0, "true_to_false": 4, "stocks": 1, "true_on_added_rows": 0}
    assert counts["is_limit_up"]["true_to_false"] == 1 and counts["rows_given_dated_st"] == 7
    assert not (changed["symbol"].eq("600002.SH") & changed["trade_date"].eq(day)).any()          # added, not changed


def test_a_missing_bar_without_dated_st_is_refused(command, tmp_path) -> None:
    bars = pd.DataFrame([_bar("600002.SH", pd.bdate_range("2026-06-01", periods=4)[2])])
    with pytest.raises(SystemExit, match="no dated ST evidence"):
        command.new_panel(_panel(), bars, _evidence(tmp_path, ["600001.SH"]), None, None)


@pytest.mark.parametrize("report", [None, '{"accepted": false}'])
def test_the_live_panel_takes_no_unaccepted_evidence(command, monkeypatch, tmp_path, report) -> None:
    if report:
        (tmp_path / "check_st.json").write_text(report)
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "panel", "--apply"])
    with pytest.raises(SystemExit, match="refused"):
        command.main()


# --- ENG_ST34, ENG_ST35 ---

def test_a_day_is_not_st_only_where_the_source_has_the_stock_that_day() -> None:
    keys = pd.DataFrame({"symbol": "600001.SH", "trade_date": DAYS[:2]})
    flags = ss.listed_flags(keys, keys.iloc[1:]).set_index("trade_date")["a"]
    assert flags.tolist() == [False, True] and DAYS[2] not in flags.index


def test_the_wordings_of_the_exchanges_list() -> None:
    old, new = "ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计达到15%的证券", "ST、*ST证券连续三个交易日内收盘价格跌幅偏离值累计达到12%的证券"
    said = ss.named_state(pd.Series(["600001.SH", "600182.SH", "600182.SH"] + ["600001.SH"] * 3),
                          pd.Series([old, old, new, "非ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计达到20%的证券", "退市整理的证券",
                                     "有价格涨跌幅限制的日收盘价格涨幅偏离值达到7%的前五只证券"]))
    assert said.tolist() == ["TRUE", "", "TRUE", "FALSE", "FALSE", ""]


def test_unknown_rows_count_neither_for_nor_against_a_source() -> None:
    quality = ss.flag_quality(pd.Series(["TRUE", "TRUE", "FALSE", "UNKNOWN"]), np.array([True, False, True, True]))
    assert quality == {"st_rows": 3, "precision": 0.5, "recall": 0.5, "wrong_rows": 2, "unknown_rows": 1}


def _reading():
    days = pd.bdate_range("2020-01-01", periods=300)
    states = np.where((np.arange(300) >= 100) & (np.arange(300) < 200), "TRUE", "FALSE")
    rows = pd.concat([pd.DataFrame({"symbol": s, "trade_date": days, "state": states}) for s in ("600001.SH", "600002.SH")])
    rows = rows[~(rows["symbol"].eq("600002.SH") & rows["trade_date"].between(days[97], days[99]))]        # halted before its warning
    changes = pd.DataFrame([("600001.SH", "INTO_ST", days[99], days[100]), ("600001.SH", "OUT_OF_ST", days[199], days[200]),
                            ("600002.SH", "INTO_ST", days[96], days[100]), ("600002.SH", "OUT_OF_ST", days[199], days[200])],
                           columns=["symbol", "kind", "before", "day"])
    still = pd.DataFrame({"symbol": ["600001.SH"], "first": days[0], "last": days[99]})
    listed, key = ss.reading_windows(changes, still, 1, np.random.default_rng(35))
    read = key[["id", "kind", "day"]].rename(columns={"day": "effective_date"})
    return days, rows, listed, key, read


def test_the_readers_list_does_not_tell_what_is_in_a_window() -> None:
    _, _, listed, key, _ = _reading()
    assert list(listed.columns) == ["id", "symbol", "first", "last"] and len(listed) == 5
    held = key[key["kind"].ne("NONE")]
    assert (held["day"].between(held["first"], held["last"])).all() and (held["day"] - held["first"]).nunique() > 1
    assert key.loc[key["kind"].eq("NONE"), "last"].item() <= pd.bdate_range("2020-01-01", periods=300)[99]


def test_a_window_holds_every_day_on_which_the_change_can_have_taken_effect() -> None:
    """ENG_ST34 drew 60 days around the first session with trade: a warning early in a long halt lay before the window."""
    day, n = pd.Timestamp("2020-06-01"), 400
    halt = np.r_[np.zeros(n - 100, dtype=int), np.arange(100) * 3]                                       # up to 300 days
    changes = pd.DataFrame({"symbol": "600001.SH", "kind": "INTO_ST", "before": day - pd.to_timedelta(1 + halt, unit="D"), "day": day})
    still = pd.DataFrame({"symbol": [f"60{i:04d}.SH" for i in range(500)], "first": day, "last": day + pd.to_timedelta(np.arange(500) + 60, unit="D")})
    _, key = ss.reading_windows(changes, still, 300, np.random.default_rng(1))
    calm, held = key[key["kind"].eq("NONE")], key[key["kind"].ne("NONE")]
    early, late = (held["before"] + pd.Timedelta(days=1) - held["first"]).dt.days, (held["last"] - held["day"]).dt.days
    assert (early.min(), early.max()) == (5, 54) and (early + late).eq(60).all()
    lengths = [(part["last"] - part["first"]).dt.days for part in (held, calm)]
    assert lengths[0].min() == lengths[1].min() == 60 and set(lengths[1]) <= set(lengths[0]) and abs(lengths[0].mean() - lengths[1].mean()) < 15
    inside = calm.merge(still, on="symbol", suffixes=("", "_whole"))
    assert calm["symbol"].is_unique and len(inside) == 300 and (inside["first"].ge(inside["first_whole"]) & inside["last"].le(inside["last_whole"])).all()


def test_the_second_sample_leaves_out_the_first_and_repeats_what_was_missed(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import u0_st_sse_history as history
    days = pd.bdate_range("2020-01-01", periods=60)
    states = np.where(np.isin(np.arange(60) // 10, [1, 3]), "TRUE", "FALSE")                             # two spells for each name
    rows = pd.concat([pd.DataFrame({"symbol": f"60000{i}.SH", "trade_date": days, "state": states}) for i in range(4)])
    rows = rows[~(rows["symbol"].eq("600002.SH") & rows["trade_date"].between(days[5], days[9]))]
    first = pd.DataFrame([(1, "600002.SH", days[10], "INTO_ST"), (2, "600002.SH", days[20], "OUT_OF_ST"), (3, "600003.SH", days[30], "INTO_ST"),
                          (4, "600003.SH", days[40], "OUT_OF_ST"), (5, "600001.SH", pd.NaT, "NONE")], columns=["id", "symbol", "day", "kind"])
    found = history.changes_to_read(rows.sample(frac=1, random_state=0), first, [1], 6, np.random.default_rng(0))
    new = found[~found["again"]]
    assert len(new) == 12 and not new.merge(first, on=["symbol", "day"]).size and new["kind"].value_counts().tolist() == [6, 6]
    assert found.loc[found["again"], ["symbol", "kind", "before", "day"]].values.tolist() == [["600002.SH", "INTO_ST", days[4], days[10]]]
    assert (new["before"] == new["day"] - pd.offsets.BDay(1)).all()


def test_a_date_inside_a_halt_counts_as_the_first_session_with_trade() -> None:
    days, rows, _, key, read = _reading()
    perfect = ss.score_readings(key, read, rows)
    assert perfect["exact"] == 1.0 and perfect["ends"] == 4 and perfect["changes_the_table_lacks"] == []
    halted = key["symbol"].eq("600002.SH") & key["kind"].eq("INTO_ST")
    read.loc[halted.to_numpy(), "effective_date"] = days[98]
    assert ss.score_readings(key, read, rows)["exact"] == 1.0
    other = key["symbol"].eq("600001.SH") & key["kind"].eq("INTO_ST")
    read.loc[other.to_numpy(), "effective_date"] = days[98]                       # two sessions too early, and it did trade
    late = ss.score_readings(key, read, rows)
    assert late["exact"] == 0.75 and late["within_1"] == 0.75 and late["missed_ids"] == key.loc[other, "id"].tolist()


def test_a_change_the_table_lacks_and_a_missing_answer_are_seen() -> None:
    days, rows, _, key, read = _reading()
    calm = key["kind"].eq("NONE").to_numpy()
    read.loc[calm, ["kind", "effective_date"]] = ["INTO_ST", days[50]]
    score = ss.score_readings(key, read, rows)
    assert score["calm_windows_with_a_change"] == 1 and score["changes_the_table_lacks"] == key.loc[calm, "id"].tolist()
    with pytest.raises(ss.SecondSourceError, match="every window"):
        ss.score_readings(key, read.iloc[1:], rows)


def test_evidence_counts_only_with_the_check_it_was_built_from(command, tmp_path) -> None:
    import json
    path, check = tmp_path / "st_evidence_sse.parquet", tmp_path / "check.json"
    path.write_bytes(b"rows")
    check.write_text('{"accepted": true}')
    manifest = {"accepted": True, "sha256": ss.sha256_file(path), "check_sha256": ss.sha256_file(check)}
    path.with_name("st_evidence_sse.manifest.json").write_text(json.dumps(manifest))
    assert command.accepted_evidence(path)
    path.write_bytes(b"other rows")
    assert not command.accepted_evidence(path)
    path.write_bytes(b"rows")
    check.write_text('{"accepted": false}')
    assert not command.accepted_evidence(path)
