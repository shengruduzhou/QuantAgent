"""ENG_DATA34: a second source is used only where two agree and every doubt stays UNKNOWN (made-up rows)."""
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import hashlib
import importlib
import io
import json
import re
import sys
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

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


def test_a_link_inside_a_zip_is_refused(tmp_path) -> None:
    info = zipfile.ZipInfo("a/link.txt")
    info.external_attr = 0o120777 << 16                                     # unix mode of a symbolic link
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr(info, "/etc/passwd")
    with pytest.raises(ss.SecondSourceError, match="refused members"):
        ss.unpack(tmp_path / "a.zip", tmp_path / "out")
    assert not (tmp_path / "out").exists()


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


def test_a_check_that_compared_nothing_does_not_pass(command, monkeypatch) -> None:
    table = pd.DataFrame({"symbol": ["600001.SH"], "trade_date": [command.ST_WINDOW[1]], "state": ["TRUE"]})
    events = pd.DataFrame({"symbol": [], "effective_date": pd.Series(dtype="datetime64[ns]")})
    register = pd.DataFrame({"symbol": ["600001.SH"], "start_date": ["2026-07-28"], "is_st": [True]})   # no row of the 27th
    monkeypatch.setattr(command.pd, "read_parquet", lambda *a, **k: register)
    limit = command.last_day_limit(table, events)
    assert limit["compared"] == 0 and limit["pass"] is False
    register["start_date"] = "2026-07-27"
    limit = command.last_day_limit(table, events)
    assert limit["compared"] == 1 and limit["pass"] is True


def _second_build(command, monkeypatch, root: Path, holes: bool | None, bars: bool | None, factors: bool | None) -> dict:
    """``build`` on made-up outcomes; returns the manifests it wrote."""
    for part, outcome in (("holes", holes), ("bars", bars), ("factors", factors)):
        if outcome is not None:
            (root / f"check_{part}.json").write_text(json.dumps({"accepted": outcome}))
    day = pd.Timestamp("2020-03-02")
    pd.DataFrame([{"symbol": "600001.SH", "trade_date": day, "amount_ref": 1.0, "replaceable": True}]).to_parquet(
        root / "unmeasured_turnovers.parquet", index=False)
    pd.DataFrame([{"symbol": "600001.SH", "ex_date": day, "cry": 1.1, "inv": 1.1, "status": "ACCEPTED"}]).to_parquet(
        root / "later_ex_dates.parquet", index=False)
    certified = root / "certified.bin"
    certified.write_bytes(b"panel")
    monkeypatch.setattr(command, "CERTIFIED", certified)
    monkeypatch.setattr(command, "missing_bars", lambda *a: (pd.DataFrame([_bar("600001.SH", day)]), {}))
    assert command.cmd_build(argparse.Namespace(root=root)) == 0
    return {p.name.removesuffix(".manifest.json"): json.loads(p.read_text()) for p in root.glob("*.manifest.json")}


@pytest.mark.parametrize("outcome", [False, "False"])                       # text is no yes
def test_the_bars_of_a_refused_check_are_not_built(command, monkeypatch, tmp_path, outcome) -> None:
    assert "missing_bars" not in _second_build(command, monkeypatch, tmp_path, outcome, True, True)
    assert not (tmp_path / "missing_bars.parquet").exists()


def test_a_manifest_says_what_its_check_said(command, monkeypatch, tmp_path) -> None:
    built = _second_build(command, monkeypatch, tmp_path, True, None, False)
    assert built["missing_bars"]["check"] == "accepted" and built["missing_bars"]["source_boundaries"]
    assert built["measured_turnover"]["check"] == "not_run" and built["later_factor_steps"]["check"] == "not_accepted"


def test_the_certified_panel_must_have_the_very_bar(command, monkeypatch, tmp_path) -> None:
    day = DAYS[0]
    hole = {"symbols": ["600001.SH"], "start": str(day.date()), "end": str(day.date()), "rows": 1}
    command.PIT.mkdir(parents=True)
    pd.DataFrame({"trade_date": [day], "is_open": [True]}).to_parquet(command.PIT / "trading_calendar.parquet")
    bar = pd.DataFrame([_bar("600001.SH", day)])
    monkeypatch.setattr(command, "_inv", lambda *a, **k: bar)
    monkeypatch.setattr(command, "_minutes", lambda job: bar)
    monkeypatch.setattr(command, "CERTIFIED", tmp_path / "certified.parquet")
    bar.to_parquet(command.CERTIFIED, index=False)
    assert len(command.missing_bars(tmp_path, hole)[0]) == 1
    bar.assign(close=10.25).to_parquet(command.CERTIFIED, index=False)
    with pytest.raises(ss.SecondSourceError, match="certified panel"):
        command.missing_bars(tmp_path, hole)


# --- panel --apply on a made-up repository ---

PANEL_CODE = ("catchup_panel_chunked", "backfill_fresh_trailing_symbols", "recompute_limit_flags", "repair_panel_holes",
              "fresh_blind_daily")


class Live:
    """A checkout with a small panel, the two files registered as accepted, and the owner's decision."""

    def __init__(self, command, monkeypatch, tmp_path) -> None:
        self.command, self.monkeypatch = command, monkeypatch
        self.repo, self.root, self.out = tmp_path / "repo", tmp_path / "second_source", tmp_path / "out/panel.parquet"
        self.panel = self.repo / "runtime/data/v7/silver/market_panel/market_panel.parquet"
        self.bars = self.root / "missing_bars.parquet"
        self.evidence = self.root / "st35/st_evidence_sse.parquet"
        self.decision = self.repo / "configs/second_source_apply.json"
        for folder in (self.panel.parent, self.repo / "runtime/data/u0/pit", self.repo / "runtime/paper/fresh_blind",
                       self.root / "st35", self.decision.parent):
            folder.mkdir(parents=True)
        days = pd.bdate_range("2026-06-01", periods=4)
        _panel().assign(st_evidence_sha256="").to_parquet(self.panel, index=False)
        (self.panel.parent / "limit_rule.json").write_text('{"rule": "half_up"}')
        pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(self.repo / "runtime/data/u0/pit/trading_calendar.parquet")
        pd.DataFrame([_bar("600002.SH", days[2], close=10.5)]).to_parquet(self.bars, index=False)
        Path(_evidence(self.root / "st35", ["600001.SH", "600002.SH"]).source_path).rename(self.evidence)
        self.day = days[2]
        self.register()
        monkeypatch.setattr(command, "_integrity", lambda *a: {})

    def register(self) -> None:
        """The files as they are now are the accepted ones: check, manifest, registered sha256, owner's decision."""
        check = self.root / "st35/check.json"
        check.write_text('{"accepted": true}')
        self.evidence.with_name("st_evidence_sse.manifest.json").write_text(json.dumps(
            {"accepted": True, "sha256": ss.sha256_file(self.evidence), "check_sha256": ss.sha256_file(check)}))
        self.accepted = {"missing_bars.parquet": ss.sha256_file(self.bars), "st35/st_evidence_sse.parquet": ss.sha256_file(self.evidence)}
        self.monkeypatch.setattr(self.command.ss, "ACCEPTED", self.accepted, raising=False)
        self.decide()

    def decide(self, **change) -> None:
        record = {"registration": "ENG_ST35", "enabled": True, "decision": "made up for a test, 2026-12-26: yes",
                  "sha256": self.accepted, **change}
        self.decision.write_text(json.dumps(record))

    def run(self, *extra: str, apply: bool = True) -> int:
        where = ["--apply"] if apply else ["--output", str(self.out)]
        self.monkeypatch.setattr(sys, "argv", ["x", "--root", str(self.root), "panel", *where, "--repo-root", str(self.repo), *extra])
        return self.command.main()

    def refused(self, why: str, *extra: str) -> None:
        before = ss.sha256_file(self.panel)
        with pytest.raises(SystemExit, match=why):
            self.run(*extra)
        assert ss.sha256_file(self.panel) == before and [p.name for p in self.panel.parent.glob("*.parquet")] == ["market_panel.parquet"]
        assert not list(self.repo.rglob("rescore_due"))


@pytest.fixture()
def live(command, monkeypatch, tmp_path):
    # the panel step rebinds these modules' paths to the made-up checkout: it gets fresh ones, others keep theirs
    others = {name: sys.modules.pop(name) for name in PANEL_CODE if name in sys.modules}
    yield Live(command, monkeypatch, tmp_path)
    for name in PANEL_CODE:
        sys.modules.pop(name, None)
    sys.modules.update(others)


def test_without_any_file_the_live_panel_is_refused(command, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "panel", "--apply"])
    with pytest.raises(SystemExit, match="refused"):
        command.main()


def test_apply_writes_the_accepted_files(live) -> None:
    assert live.run() == 0
    out = pd.read_parquet(live.panel)
    added = out[out["symbol"].eq("600002.SH") & out["trade_date"].eq(live.day)]
    assert added["close"].tolist() == [10.5] and not out["is_st"].any()
    assert json.loads((live.root / "panel_apply.json").read_text())["decision"] == "made up for a test, 2026-12-26: yes"


def test_the_old_panel_stays_under_a_name_the_0800_guard_does_not_prune(live) -> None:
    old = ss.sha256_file(live.panel)
    assert live.run() == 0
    [backup] = [p for p in live.panel.parent.glob("*.parquet") if p != live.panel]
    assert ss.sha256_file(backup) == old and ss.sha256_file(live.panel) != old
    pruned = re.search(r"ls -1t \S+/(\S+)", (REPO / "scripts/coverage_guard.sh").read_text())[1]      # it keeps three of these
    assert pruned.startswith("market_panel.") and not fnmatch.fnmatch(backup.name, pruned)
    assert json.loads((live.root / "panel_apply.json").read_text())["backup"] == str(backup)


@pytest.mark.parametrize("stops", [False, True])
def test_from_the_change_of_the_panel_on_every_run_scores_the_whole_window(live, monkeypatch, stops) -> None:
    """Whoever stopped after --apply got new scores beside old ones on the repaired panel, and orders from them."""
    from quantagent.data.ashare import panel_version

    write, due, seen = panel_version.write_version, live.repo / "runtime/paper/fresh_blind/daily/rescore_due", []

    def writes(*args, **kwargs):
        seen.append(due.exists())
        if stops:
            raise OSError("no space left")
        return write(*args, **kwargs)
    monkeypatch.setattr(panel_version, "write_version", writes)
    if not stops:
        assert live.run(apply=False) == 0 and seen == [False] and not due.exists()          # a rehearsal asks for nothing
    seen.clear()
    if stops:
        with pytest.raises(OSError, match="no space left"):
            live.run()
    else:
        assert live.run() == 0
    assert seen == [True] and due.read_text().startswith("asked for ")
    import fresh_blind_daily as daily
    assert daily.rescore_due() == due                                                       # the very file that the daily run looks for


@pytest.mark.parametrize("name", ["bars", "evidence"])
def test_apply_takes_no_file_of_another_content(live, name) -> None:
    """The review's reproductions: bars no check ever saw, and a table that carries an accepted manifest."""
    path = getattr(live, name)
    frame = pd.read_parquet(path)
    if name == "bars":
        frame = frame.assign(open=99.0, high=99.0, low=99.0, close=99.0, volume=np.nan, amount=-1.0)
    else:
        frame = frame.assign(is_st=True)
    frame.to_parquet(path, index=False)
    check = live.root / "st35/check.json"
    live.evidence.with_name("st_evidence_sse.manifest.json").write_text(json.dumps(     # its own manifest agrees with it
        {"accepted": True, "sha256": ss.sha256_file(live.evidence), "check_sha256": ss.sha256_file(check)}))
    live.refused("not the accepted file")
    path.unlink()
    live.refused("is missing")


def test_apply_takes_no_other_table_by_name(live, tmp_path) -> None:
    other = tmp_path / "other.parquet"
    pd.read_parquet(live.evidence).assign(is_st=True).to_parquet(other, index=False)
    live.refused("--st-evidence", "--st-evidence", str(other))


@pytest.mark.parametrize("lock", ["runtime/paper/fresh_blind/.catchup_supervisor.lock", "runtime/paper/fresh_blind/.daily_run.lock",
                                  "runtime/data/v7/silver/market_panel/_staging_catchup/.catchup.lock"])
def test_apply_waits_for_no_other_writer_and_changes_nothing(live, lock) -> None:
    path, before = live.repo / lock, ss.sha256_file(live.panel)
    path.parent.mkdir(exist_ok=True)
    with open(path, "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert live.run() == 73
    assert ss.sha256_file(live.panel) == before and [p.name for p in live.panel.parent.glob("*.parquet")] == ["market_panel.parquet"]


def test_a_second_apply_adds_nothing(live) -> None:
    assert live.run() == 0
    written = ss.sha256_file(live.panel)
    with pytest.raises(SystemExit, match="already has"):
        live.run()
    assert ss.sha256_file(live.panel) == written


def test_a_second_check_blocks_apply_only_when_it_refuses(live) -> None:
    check = live.root / "st35/check.json"                                  # written anew by each run of `check`
    check.write_text('{"accepted": false, "checked_at": "later"}')
    live.refused("check was accepted")
    check.write_text('{"accepted": true, "checked_at": "later still"}')
    assert live.run() == 0


def test_apply_needs_the_owners_decision(live) -> None:
    live.decision.unlink()
    live.refused("decision")


@pytest.mark.parametrize("change", [
    {"enabled": False}, {"enabled": "true"}, {"decision": ""}, {"decision": "the owner said yes"}, {"decision": None},
    {"registration": "D-F6"}, {"sha256": {}}, {"sha256": None},
    {"sha256": {"missing_bars.parquet": "0" * 64, "st35/st_evidence_sse.parquet": "0" * 64}}])
def test_a_record_that_is_no_yes_for_these_two_files_is_refused(live, change) -> None:
    live.decide(**change)
    live.refused("decision")


@pytest.mark.parametrize("name", ["missing_bars.parquet", "st35/st_evidence_sse.parquet"])
def test_one_wrong_sha256_in_the_decision_is_enough_to_refuse(live, name) -> None:
    live.decide(sha256={**live.accepted, name: "0" * 64})
    live.refused("decision")


@pytest.mark.parametrize("text", ["[]", "{", ""])
def test_a_damaged_decision_is_refused(live, text) -> None:
    live.decision.write_text(text)
    live.refused("decision")


def test_the_rehearsal_needs_no_decision_and_leaves_the_live_panel(live) -> None:
    live.decision.unlink()
    before = ss.sha256_file(live.panel)
    assert live.run(apply=False) == 0
    assert ss.sha256_file(live.panel) == before and len(pd.read_parquet(live.out)) == len(_panel()) + 1


def test_apply_refuses_flags_that_would_change_outside_this_step(live) -> None:
    panel = pd.read_parquet(live.panel)
    stale = panel["symbol"].eq("600002.SH") & panel["trade_date"].eq(pd.Timestamp("2026-06-02"))
    panel.loc[stale, ["is_limit_up", "is_st_provenance"]] = 1.0, "dated_pit_st_evidence"     # a dated row, wrong before
    panel.to_parquet(live.panel, index=False)
    live.refused("outside this step")
    assert live.run(apply=False) == 0
    assert json.loads((live.root / "panel_rehearsal.json").read_text())["counts"]["flags_changed_outside_this_step"] == 1


@pytest.mark.parametrize("close, named", [(10.5, []), (15.0, ["600002.SH 2026-06-03 outside_band"])])
def test_an_added_bar_whose_flags_are_not_computed_is_named(live, close, named) -> None:
    pd.DataFrame([_bar("600002.SH", live.day, close=close, high=max(close, 10.5))]).to_parquet(live.bars, index=False)
    live.register()
    assert live.run(apply=False) == 0
    assert json.loads((live.root / "panel_rehearsal.json").read_text())["counts"]["added_rows_flags_not_computed"] == named


def test_an_added_first_bar_is_named_too(command, tmp_path) -> None:
    from recompute_limit_flags import differences
    day = pd.bdate_range("2026-06-01", periods=4)[0]
    bars = pd.DataFrame([_bar("600003.SH", day)])
    none = lambda frame: pd.DataFrame({"symbol": pd.Series(dtype=str), "trade_date": pd.Series(dtype="datetime64[ns]")})
    counts = command.new_panel(_panel(), bars, _evidence(tmp_path, ["600001.SH", "600003.SH"]), none, differences)[2]
    assert counts["added_rows_flags_not_computed"] == ["600003.SH 2026-06-01 no_previous_close"]


def test_the_registered_evidence_is_the_one_in_the_registration() -> None:
    text = (REPO / "docs/research/preregistrations/ENG_ST35_preregistration.md").read_text()
    assert ss.ACCEPTED["st35/st_evidence_sse.parquet"] in text
    assert ss.ACCEPTED["missing_bars.parquet"].startswith("59c691073b8b851d") and len(ss.ACCEPTED) == 2


def test_building_again_leaves_an_accepted_file_as_it_is(command, monkeypatch, tmp_path) -> None:
    frame = pd.DataFrame({"x": [1]})
    command._publish(tmp_path, "t", frame)
    first = ss.sha256_file(tmp_path / "t.parquet")
    monkeypatch.setattr(command.ss, "ACCEPTED", {"t.parquet": first})
    command._publish(tmp_path, "t", pd.DataFrame({"x": [2]}))
    assert ss.sha256_file(tmp_path / "t.parquet") == first
    assert json.loads((tmp_path / "t.manifest.json").read_text())["sha256"] == first


# --- ENG_ST34, ENG_ST35 ---

@pytest.fixture()
def history(command):
    sys.modules.pop("u0_st_sse_history", None)
    yield importlib.import_module("u0_st_sse_history")
    sys.modules.pop("u0_st_sse_history", None)


def _build(history, monkeypatch, root: Path, rows: pd.DataFrame, accepted: bool, registered: bool = True) -> int:
    import u0_st_announcements as st30

    folder = root / "st35"
    folder.mkdir(parents=True)
    rows.to_parquet(folder / "rows.SH.parquet", index=False)
    (folder / "check.json").write_text(json.dumps({"accepted": accepted}))
    monkeypatch.setattr(history, "TABLE", ss.sha256_file(folder / "rows.SH.parquet") if registered else "0" * 64)
    monkeypatch.setattr(st30, "_calendar", lambda: CALENDAR)
    return history.cmd_build(argparse.Namespace(root=root, candidate=False))


def _halted_rows() -> pd.DataFrame:
    """Out of ST until the third session, halted, in ST from the sixth."""
    return pd.DataFrame({"symbol": "600001.SH", "trade_date": DAYS[[0, 1, 2, 5, 6]], "state": ["FALSE"] * 3 + ["TRUE"] * 2})


@pytest.mark.parametrize("accepted, registered", [(False, True), (True, False)])
def test_no_evidence_from_a_refused_check_or_another_table(history, monkeypatch, tmp_path, accepted, registered) -> None:
    assert _build(history, monkeypatch, tmp_path, _halted_rows(), accepted, registered) == 4
    assert not list((tmp_path / "st35").glob("st_evidence*"))



def _ask(history, monkeypatch, root: Path, answer, *, allow: bool = True, **change) -> list:
    """``notices`` with a stand-in for cninfo; returns the requests it got."""
    import u0_st_announcements as st30

    lists = history.base.PIT / "_st_forward/cninfo_stock_lists"
    lists.mkdir(parents=True, exist_ok=True)
    (lists / "sh.json").write_text('{"stockList": [{"code": "600000", "orgId": "o"}]}')
    calls: list = []
    monkeypatch.setattr(st30, "_post", lambda payload, sleep: calls.append((payload, sleep)) or answer)
    asked = {"symbol": "600000.SH", "first": "2020-01-01", "last": "2020-03-01", **change}
    history.cmd_notices(argparse.Namespace(root=root, all=False, allow_network=allow, **asked))
    return calls


@pytest.mark.parametrize("answer", [{}, {"announcements": None}, {"totalAnnouncement": None}])
def test_an_answer_without_the_count_is_not_kept_as_no_notices(history, monkeypatch, tmp_path, answer) -> None:
    monkeypatch.setattr(history, "_quiet_hours", lambda: None)
    with pytest.raises(SystemExit, match="totalAnnouncement"):
        _ask(history, monkeypatch, tmp_path, answer)
    assert not list((tmp_path / "st35").rglob("*.json"))                   # no cache file


def test_no_notices_is_an_answer_and_is_read_again_without_the_network(history, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(history, "_quiet_hours", lambda: None)
    [(_, gap)] = _ask(history, monkeypatch, tmp_path, {"totalAnnouncement": 0, "announcements": None})
    assert gap >= 0.5                                                      # at most two requests a second
    assert _ask(history, monkeypatch, tmp_path, {}, allow=False) == []


def test_cninfo_is_asked_only_with_the_network_switch(history, monkeypatch, tmp_path) -> None:
    import requests

    monkeypatch.setattr(history, "_quiet_hours", lambda: None)
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("a request without the switch"))
    with pytest.raises(SystemExit, match="allow-network"):
        _ask(history, monkeypatch, tmp_path, {"totalAnnouncement": 0}, allow=False)
    with pytest.raises(SystemExit, match="allow-network"):
        history.cmd_notice(argparse.Namespace(root=tmp_path, url="finalpage/2020-01-01/1.PDF", chars=10, allow_network=False))
    for command_line in (["notices", "600000.SH", "2020-01-01", "2020-03-01"], ["notice", "finalpage/2020-01-01/1.PDF"]):
        monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), *command_line])
        with pytest.raises(SystemExit, match="allow-network"):
            history.main()


@pytest.mark.parametrize("change", [{"last": "x/../../../../../../escaped"}, {"first": "2020-01-01/.."}, {"symbol": "600000.SH/.."},
                                    {"symbol": "../../60"}])
def test_the_readers_words_do_not_choose_the_file(history, monkeypatch, tmp_path, change) -> None:
    monkeypatch.setattr(history, "_quiet_hours", lambda: None)
    with pytest.raises(SystemExit, match="symbol"):
        _ask(history, monkeypatch, tmp_path / "deep", {"totalAnnouncement": 0}, **change)
    assert not list(tmp_path.rglob("escaped.json")) and not list((tmp_path / "deep").rglob("*.json"))


@pytest.mark.parametrize("when, quiet", [("2026-12-28 05:44", False), ("2026-12-28 05:45", True), ("2026-12-28 08:00", True),
                                         ("2026-12-28 08:29", True), ("2026-12-28 08:30", False), ("2026-12-26 06:30", False)])
def test_cninfo_is_left_to_the_daily_job_until_its_deadline(history, when, quiet) -> None:
    now = pd.Timestamp(when, tz="Asia/Tokyo")                              # 2026-12-26 is a Saturday
    if quiet:
        with pytest.raises(SystemExit, match="daily job"):
            history._quiet_hours(now)
    else:
        history._quiet_hours(now)


def test_the_readers_command_keeps_the_quiet_hours(history, monkeypatch, tmp_path) -> None:
    hours = history._quiet_hours
    monkeypatch.setattr(history, "_quiet_hours", lambda: hours(pd.Timestamp("2026-12-28 06:30", tz="Asia/Tokyo")))
    with pytest.raises(SystemExit, match="daily job"):
        _ask(history, monkeypatch, tmp_path, {"totalAnnouncement": 0})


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


LONG = pd.bdate_range("2020-01-01", periods=300)


def _reading():
    """Two stocks with a spell each (sessions 100 to 199), one end of a third stock alone, two stocks without a change."""
    spell = np.where((np.arange(300) >= 100) & (np.arange(300) < 200), "TRUE", "FALSE")
    rows = pd.concat([pd.DataFrame({"symbol": s, "trade_date": LONG, "state": state}) for s, state in (
        ("600001.SH", spell), ("600002.SH", spell), ("600003.SH", np.where(np.arange(300) < 60, "FALSE", "TRUE")),
        ("600008.SH", "FALSE"), ("600009.SH", "TRUE"))])
    rows = rows[~(rows["symbol"].eq("600002.SH") & rows["trade_date"].between(LONG[97], LONG[99]))]        # halted before its warning
    ends = [(s, kind, LONG[at - 1 - halt], LONG[at]) for s, halt in (("600001.SH", 0), ("600002.SH", 3), ("600007.SH", 0), ("600006.SH", 0))
            for kind, at, halt in (("INTO_ST", 100, halt), ("OUT_OF_ST", 200, 0))]
    ends = pd.DataFrame([*ends, ("600003.SH", "INTO_ST", LONG[59], LONG[60])], columns=["symbol", "kind", "before", "day"])
    still = pd.DataFrame([("600008.SH", LONG[0], LONG[299]), ("600009.SH", LONG[0], LONG[299]), ("600003.SH", LONG[60], LONG[299])],
                         columns=["symbol", "first", "last"])
    lent = ends["symbol"].isin(["600006.SH", "600007.SH"])
    listed, key = ss.reading_windows(ends[~lent], ends[lent], still, 1, np.random.default_rng(35))
    read = key[["id", "kind", "day"]].rename(columns={"day": "effective_date"})
    return rows, listed, key, read


def test_nothing_on_the_readers_list_tells_which_windows_hold_a_change() -> None:
    _, listed, key, _ = _reading()
    assert list(listed.columns) == ["id", "symbol", "first", "last"] and len(listed) == 8
    assert listed["symbol"].value_counts().eq(2).all() and not listed["symbol"].isin(["600006.SH", "600007.SH"]).any()
    held, calm = key[key["kind"].ne("NONE")], key[key["kind"].eq("NONE")]
    assert held["day"].between(held["first"], held["last"]).all() and (held["day"] - held["first"]).nunique() > 1
    assert sorted(calm["symbol"].value_counts()) == [1, 2]
    two = calm[calm["symbol"].isin(["600008.SH", "600009.SH"])].sort_values("first")             # the place of a spell not on the list
    assert (two["first"].lt([LONG[100], LONG[200]]) & two["last"].gt([LONG[100], LONG[200]])).all()
    alone = key[key["symbol"].eq("600003.SH")].sort_values("first")                              # and as far apart
    assert alone["kind"].tolist() == ["INTO_ST", "NONE"] and 80 < (alone["first"].iloc[1] - alone["first"].iloc[0]).days < 200


def test_a_window_holds_every_day_on_which_the_change_can_have_taken_effect() -> None:
    """ENG_ST34 drew 60 days around the first session with trade: a warning early in a long halt lay before the window."""
    n, rng = 400, np.random.default_rng(1)
    into = pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D")
    halt = np.r_[np.zeros(n - 100, dtype=int), np.arange(100) * 3]                                       # up to 300 days
    name = pd.Series([f"60{i:04d}.SH" for i in range(n)])
    ends = pd.concat([pd.DataFrame({"symbol": name, "kind": "INTO_ST", "before": into - pd.to_timedelta(1 + halt, unit="D"), "day": into}),
                      pd.DataFrame({"symbol": name, "kind": "OUT_OF_ST", "before": into + pd.Timedelta(days=349), "day": into + pd.Timedelta(days=350)})])
    lent = ends["symbol"].isin(name.sample(n // 2, random_state=2))
    born = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 1200, 900), unit="D")
    still = pd.DataFrame({"symbol": [f"68{i:04d}.SH" for i in range(900)], "first": born, "last": born + pd.Timedelta(days=2400)})
    _, key = ss.reading_windows(ends[~lent], ends[lent], still, n // 2, rng)
    calm, held = key[key["kind"].eq("NONE")], key[key["kind"].ne("NONE")]
    early, late = (held["before"] + pd.Timedelta(days=1) - held["first"]).dt.days, (held["last"] - held["day"]).dt.days
    assert (early.min(), early.max()) == (5, 54) and (early + late).eq(60).all()
    assert len(calm) == len(held) == n and key["symbol"].value_counts().eq(2).all()
    for measure in (lambda f: (f["last"] - f["first"]).dt.days, lambda f: f["first"].dt.dayofyear, lambda f: f["first"].dt.year):
        assert ks_2samp(measure(held), measure(calm)).pvalue > 0.01
    inside = calm.merge(still, on="symbol", suffixes=("", "_whole"))
    assert len(inside) == n and (inside["first"].gt(inside["first_whole"]) & inside["last"].le(inside["last_whole"])).all()


def test_the_second_sample_leaves_out_what_was_read_and_repeats_what_was_missed(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import u0_st_sse_history as history
    days = pd.bdate_range("2020-01-01", periods=60)
    states = np.where(np.isin(np.arange(60) // 10, [1, 3]), "TRUE", "FALSE")                             # two spells for each name
    rows = pd.concat([pd.DataFrame({"symbol": f"60000{i}.SH", "trade_date": days, "state": states}) for i in range(6)])
    rows = rows[~(rows["symbol"].eq("600002.SH") & rows["trade_date"].between(days[5], days[9]))]
    had = pd.DataFrame([("600002.SH", days[10]), ("600003.SH", days[30]), ("600004.SH", days[10]), ("600004.SH", days[30])], columns=["symbol", "day"])
    missed = pd.DataFrame([("600002.SH", days[10], "INTO_ST")], columns=["symbol", "day", "kind"])
    new, places = history.changes_to_read(rows.sample(frac=1, random_state=0), had, missed, 3, np.random.default_rng(0))
    again = new[new["again"]]
    assert again[["symbol", "kind", "before", "day"]].values.tolist() == [["600002.SH", "INTO_ST", days[4], days[10]]]
    for part, stocks in ((new[~new["again"]], 3), (places, 1)):
        assert part["symbol"].value_counts().tolist() == [2] * stocks and set(part["symbol"]) <= {"600000.SH", "600001.SH", "600003.SH", "600005.SH"}
        assert not part.merge(had, on=["symbol", "day"]).size and (part["before"] == part["day"] - pd.offsets.BDay(1)).all()
    assert not set(new["symbol"]) & set(places["symbol"])


@pytest.mark.parametrize("command", [("notices", "600001.SH", "2020-01-01", "2020-02-01"), ("notice", "finalpage/2020-01-02/1.PDF")])
def test_the_reader_asks_cninfo_only_with_the_flag(command, monkeypatch, tmp_path) -> None:
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import requests
    import u0_st_announcements as st30
    import u0_st_sse_history as history

    def asked(*args, **kwargs):
        raise ConnectionError("asked")

    monkeypatch.setattr(requests, "get", asked)
    monkeypatch.setattr(st30, "_post", asked)
    monkeypatch.setattr(history, "_quiet_hours", lambda: None)
    monkeypatch.setattr(history.base, "PIT", tmp_path)
    lists = tmp_path / "_st_forward/cninfo_stock_lists/one.json"
    lists.parent.mkdir(parents=True)
    lists.write_text('{"stockList": [{"code": "600001", "orgId": "x"}]}')
    for flag, stops in (((), SystemExit), (("--allow-network",), ConnectionError)):
        monkeypatch.setattr("sys.argv", ["x", "--root", str(tmp_path), *command, *flag])
        with pytest.raises(stops, match="--allow-network" if stops is SystemExit else "asked"):
            history.main()
    assert not (tmp_path / "st35").exists()

def test_a_date_inside_a_halt_counts_as_the_first_session_with_trade() -> None:
    rows, _, key, read = _reading()
    perfect = ss.score_readings(key, read, rows)
    assert perfect["exact"] == perfect["exact_of_all"] == 1.0 and perfect["ends"] == 5 and perfect["extra"] == []
    halted = key["symbol"].eq("600002.SH") & key["kind"].eq("INTO_ST")
    read.loc[halted.to_numpy(), "effective_date"] = LONG[98]
    assert ss.score_readings(key, read, rows)["exact"] == 1.0
    other = key["symbol"].eq("600001.SH") & key["kind"].eq("INTO_ST")
    read.loc[other.to_numpy(), "effective_date"] = LONG[98]                       # two sessions too early, and it did trade
    late = ss.score_readings(key, read, rows)
    assert late["exact"] == late["within_1"] == 0.8 and late["missed_ids"] == key.loc[other, "id"].tolist() and late["extra"] == []


@pytest.mark.parametrize("kind, day", [("INTO_ST", LONG[50]), ("UNREADABLE", pd.NaT)])
def test_a_change_the_table_lacks_is_seen_in_every_window(kind, day) -> None:
    rows, _, key, read = _reading()
    calm = key["kind"].eq("NONE").to_numpy() & key["symbol"].ne("600003.SH").to_numpy()
    found = read.copy()
    found.loc[calm, ["kind", "effective_date"]] = [kind, day]
    assert ss.score_readings(key, found, rows)["calm_windows_with_a_change"] == 2
    held = key["symbol"].eq("600001.SH") & key["kind"].eq("OUT_OF_ST")
    more = pd.concat([read, read[held.to_numpy()].assign(kind=kind, effective_date=day)])
    score = ss.score_readings(key, more, rows)
    assert score["exact"] == 1.0 and score["calm_windows_with_a_change"] == 0 and score["extra"] == key.loc[held, "id"].tolist()


def test_changes_within_one_halt_are_taken_together() -> None:
    rows, _, key, read = _reading()
    held = key["symbol"].eq("600002.SH") & key["kind"].eq("INTO_ST")                                       # halted on sessions 97 to 99
    more = pd.concat([read, *(read[held.to_numpy()].assign(kind=k, effective_date=LONG[at]) for k, at in (("INTO_ST", 97), ("OUT_OF_ST", 98)))])
    assert ss.score_readings(key, more, rows)["extra"] == []                                               # in, out and in again: the table shows in
    first = ss.score_readings(key, more[~(more["kind"].eq("INTO_ST") & more["effective_date"].eq(LONG[97]))], rows)
    assert first["extra"] == key.loc[held, "id"].tolist()                                                  # out of ST first: it was not in
    calm = key[key["kind"].eq("NONE") & key["symbol"].ne("600003.SH")].iloc[0]
    quiet = rows[~(rows["symbol"].eq(calm["symbol"]) & rows["trade_date"].between(calm["first"], calm["first"] + pd.Timedelta(days=20)))]
    into, out = ("INTO_ST", "OUT_OF_ST") if calm["symbol"] == "600008.SH" else ("OUT_OF_ST", "INTO_ST")
    passing = pd.concat([read[read["id"].ne(calm["id"])], pd.DataFrame({"id": calm["id"], "kind": [into, out], "effective_date": [
        calm["first"] + pd.Timedelta(days=d) for d in (5, 10)]})])
    assert ss.score_readings(key, passing, quiet)["calm_windows_with_a_change"] == 0
    assert ss.score_readings(key, passing, rows)["calm_windows_with_a_change"] == 1


def test_what_cannot_be_read_counts_against_the_whole_and_a_broken_answer_is_refused() -> None:
    rows, _, key, read = _reading()
    held = key["symbol"].eq("600001.SH").to_numpy() & key["kind"].eq("INTO_ST").to_numpy()
    blind = read.copy()
    blind.loc[held, ["kind", "effective_date"]] = ["UNREADABLE", pd.NaT]
    score = ss.score_readings(key, blind, rows)
    assert (score["readable"], score["exact"], score["exact_of_all"], score["within_1_of_all"]) == (4, 1.0, 0.8, 0.8)
    with pytest.raises(ss.SecondSourceError, match="every window"):
        ss.score_readings(key, read.iloc[1:], rows)
    with pytest.raises(ss.SecondSourceError, match="no day"):
        ss.score_readings(key, read.assign(effective_date=pd.NaT), rows)
    with pytest.raises(ss.SecondSourceError, match="both a change and none"):
        ss.score_readings(key, pd.concat([read, read[held].assign(kind="NONE", effective_date=pd.NaT)]), rows)


def test_evidence_counts_only_while_its_check_accepts(command, tmp_path) -> None:
    path, check = tmp_path / "st_evidence_sse.parquet", tmp_path / "check.json"
    path.write_bytes(b"rows")
    check.write_text('{"accepted": true}')
    manifest = {"accepted": True, "sha256": ss.sha256_file(path), "check_sha256": ss.sha256_file(check)}
    path.with_name("st_evidence_sse.manifest.json").write_text(json.dumps(manifest))
    assert command.accepted_evidence(path)
    path.write_bytes(b"other rows")
    assert not command.accepted_evidence(path)
    path.write_bytes(b"rows")
    check.write_text('{"accepted": true, "checked_again": true}')          # run again, the same outcome
    assert command.accepted_evidence(path)
    check.write_text('{"accepted": false}')
    assert not command.accepted_evidence(path)


def test_a_session_without_trade_across_a_change_gets_no_evidence(history, monkeypatch, tmp_path) -> None:
    assert _build(history, monkeypatch, tmp_path, _halted_rows(), accepted=True) == 0
    table = pd.read_parquet(tmp_path / "st35/st_evidence_sse.parquet")
    covered = [bool(((table["start_date"] <= day) & (table["end_date"] >= day)).any()) for day in DAYS[:6]]
    assert covered == [True, True, True, False, False, True]


SCORE = {"ends": 100, "readable": 100, "exact": 1.0, "within_1": 1.0, "exact_of_all": 1.0, "exact_ends": 100,
         "calm_windows_with_a_change": 0, "extra": [], "missed_ids": []}


def _study_rows() -> pd.DataFrame:
    """One listed and one delisted stock, each out of ST and then in it, both sources agreeing."""
    state = ["FALSE"] * 5 + ["TRUE"] * 5
    return pd.concat([pd.DataFrame({"symbol": s, "trade_date": DAYS, "state": state, "a": pd.array([x == "TRUE" for x in state], "boolean"),
                                    "b": pd.array([x == "TRUE" for x in state], "boolean")}) for s in ("600001.SH", "000001.SZ", "000002.SZ")],
                     ignore_index=True)


def _check(history, monkeypatch, root: Path, *, score: dict = SCORE, band: bool = True, registered: bool = True) -> None:
    """``check`` with every input made up: all limits hold unless the arguments say otherwise."""
    base, folder = history.base, root / "st35"
    (folder / "reader").mkdir(parents=True)
    (root / "st34").mkdir()
    (root / "st34/check.json").write_text(json.dumps({"limits": {"A3": {"ends": 100, "readable": 100, "exact": 1.0}}}))
    (folder / "reader/readings.csv").write_text("id,kind,effective_date\n1,NONE,\n2,NONE,\n")
    key = pd.DataFrame({"id": [1, 2], "again": [False, True]})

    def settled(where: Path, suffix: str):
        rows = _study_rows()
        rows = rows[rows["symbol"].str.endswith(suffix)]
        rows.to_parquet(where / "st35" / f"rows{suffix}.parquet", index=False)
        return {"st_rows": 5, "st_rows_agreed": 5, "contradicting_rows": 0, "unknown_rows": 0}, rows

    _study_rows().loc[lambda f: f["symbol"].str.endswith(".SH")].to_parquet(root / "registered.parquet", index=False)
    monkeypatch.setattr(history, "TABLE", ss.sha256_file(root / "registered.parquet") if registered else "0" * 64)
    monkeypatch.setattr(history, "settled", settled)
    monkeypatch.setattr(history, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(history, "delisted_names", lambda: {"000002.SZ"})
    monkeypatch.setattr(history, "draw_reading", lambda *a: key)
    monkeypatch.setattr(history.ss, "score_readings", lambda *a: dict(score))
    monkeypatch.setattr(base, "st_notices", lambda: (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(base, "register_truth", lambda: pd.DataFrame({
        "symbol": ["000001.SZ", "000002.SZ"], "effective_start": DAYS[5], "effective_end": pd.NaT, "st_state": "TRUE"}))
    monkeypatch.setattr(base, "band_limits", lambda *a: ({"A5_C1": {"pass": band}, "A5_C2": {"pass": True}}, {}))
    monkeypatch.setattr(base, "last_day_limit", lambda *a: {"pass": True})
    monkeypatch.setattr(history, "UNUSUAL", root / "unusual.parquet")
    pd.DataFrame({"symbol": ["600001.SH"], "trade_date": [DAYS[0]], "reason": ["退市整理的证券"]}).to_parquet(history.UNUSUAL)
    history.cmd_check(argparse.Namespace(root=root))


def test_a_check_is_accepted_when_every_limit_holds(history, monkeypatch, tmp_path) -> None:
    _check(history, monkeypatch, tmp_path)
    record = json.loads((tmp_path / "st35/check.json").read_text())
    assert record["accepted"] is True and all(limit["pass"] for limit in record["limits"].values())


@pytest.mark.parametrize("name, change", [("A3", {"score": {**SCORE, "exact": 0.94}}), ("A3", {"score": {**SCORE, "within_1": 0.97}}),
                                          ("A3", {"score": {**SCORE, "readable": 79}}), ("A5_C1", {"band": False})])
def test_one_limit_that_fails_refuses_the_check(history, monkeypatch, tmp_path, name, change) -> None:
    _check(history, monkeypatch, tmp_path, **change)
    record = json.loads((tmp_path / "st35/check.json").read_text())
    assert record["accepted"] is False and record["limits"][name]["pass"] is False


def test_a_check_of_another_table_is_not_recorded(history, monkeypatch, tmp_path) -> None:
    with pytest.raises(SystemExit, match="not the one whose reading was registered"):
        _check(history, monkeypatch, tmp_path, registered=False)
    assert not (tmp_path / "st35/check.json").exists()
