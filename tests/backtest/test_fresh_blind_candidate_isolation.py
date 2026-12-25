"""Cycle 33: one blocked candidate no longer hides the others.

From 2026-11-26 the first candidate's ``missing_execution_bar`` ended
``step_books_and_fills``; nobody could see whether S2/S3 were blocked too, or by
which names. Runs the real step on a synthetic tree in a temp directory.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.fresh_blind_daily as runner

HELD_BY_S1 = "600000.SH"
OTHERS = [f"6001{i:02d}.SH" for i in range(29)]
HOLE = pd.Timestamp("2026-06-03")


def _notice(symbol: str) -> pd.DataFrame:
    """A company's own notice that its delisting period starts on 2026-06-01."""
    return pd.DataFrame({
        "symbol": [symbol], "event": "DELIST_PERIOD", "announcement_id": "1",
        "announcement_date": pd.Timestamp("2026-05-30"), "effective_date": pd.Timestamp("2026-06-01"),
        "effective_basis": "body:x", "title": "t"})


@pytest.fixture()
def fernet(monkeypatch):
    """CI installs only the ``[test]`` extra; these tests are not about encryption."""
    if importlib.util.find_spec("cryptography"):
        return

    class Fernet:
        def __init__(self, key):
            pass

        @staticmethod
        def generate_key():
            return b"stand-in"

        def encrypt(self, data):
            return b"stand-in:" + data
    module = types.ModuleType("cryptography.fernet")
    module.Fernet = Fernet
    monkeypatch.setitem(sys.modules, "cryptography", types.ModuleType("cryptography"))
    monkeypatch.setitem(sys.modules, "cryptography.fernet", module)


@pytest.fixture()
def tree(tmp_path, monkeypatch, fernet):
    repo = Path(runner.__file__).resolve().parents[1]
    sys.path[:0] = [str(repo / "scripts"), str(repo / "scripts/analysis")]
    import exp009_exposure_overlay as exp009

    days = pd.bdate_range("2025-10-01", "2026-06-12")
    rng = np.random.default_rng(0)
    parts = []
    for i, symbol in enumerate([HELD_BY_S1, *OTHERS]):
        close = np.round(10 + i * 0.1 + 0.01 * np.arange(len(days)) + rng.normal(0, .02, len(days)), 2)
        parts.append(pd.DataFrame({
            "symbol": symbol, "trade_date": days, "open": close, "high": close + .05,
            "low": close - .05, "close": close, "volume": 1e7, "amount": close * 1e7,
            "available_at": days + pd.Timedelta(days=1), "is_suspended": False, "is_st": False,
            "is_limit_up": False, "is_limit_down": False}))
    panel = pd.concat(parts, ignore_index=True)

    # S1 ranks short+mid, S2/S3 the median of three sleeves: only S1 wants HELD_BY_S1
    rank = {HELD_BY_S1: (30, 20, 1)}
    rank |= {s: (20 + j, 21 + j, 21 + j) for j, s in enumerate(OTHERS[:10])}
    rank |= {s: (1 + j, 1 + j, 2 + j) for j, s in enumerate(OTHERS[10:])}
    scores = pd.DataFrame([(d, s, *map(float, r)) for d in days if d >= runner.FRESH_START
                           for s, r in rank.items()],
                          columns=["trade_date", "symbol", "score_short_5d", "score_mid_5d_30d",
                                   "score_long_30d_120d"])
    root = tmp_path / "fresh_blind"
    for name in runner.DIRS:
        (root / name).mkdir(parents=True)
    scores.to_parquet(root / "daily/sleeve_scores.parquet")
    silver = tmp_path / "runtime/data/v7/silver"
    (silver / "market_panel").mkdir(parents=True)
    (silver / "sector_map").mkdir()
    pd.DataFrame({"symbol": list(rank), "sector_level_1": "x"}).to_parquet(
        silver / "sector_map/sector_map.parquet")
    pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(tmp_path / "calendar.parquet")
    _notice("600999.SH").to_parquet(tmp_path / "events.parquet")       # of a name nobody holds
    for name, value in {"REPO": tmp_path, "ROOT": root, "KEY_PATH": root / "test.key",
                        "PANEL": silver / "market_panel/market_panel.parquet",
                        "CALENDAR": tmp_path / "calendar.parquet", "SUSPENSION_DIRS": [],
                        "DELISTING_PERIOD_EVENTS": tmp_path / "events.parquet",
                        "DELISTINGS": []}.items():
        monkeypatch.setattr(runner, name, value)
    monkeypatch.setattr(exp009, "REPO", tmp_path)
    monkeypatch.chdir(tmp_path)                    # the simulator's audit log path is cwd-relative
    return panel, root


def _run(panel, root, day="2026-06-12"):
    panel.to_parquet(runner.PANEL)
    out = runner.step_books_and_fills(day)
    return out, {p.name.split("_")[1] for p in (root / "order_logs").iterdir()}


def test_every_candidate_gets_its_own_status_and_blockers(tree) -> None:
    panel, root = tree
    out, orders = _run(panel[~((panel.symbol == HELD_BY_S1) & (panel.trade_date == HOLE))], root)
    assert {c: b["status"] for c, b in out["books"].items()} == {
        "S1": "FAILED", "S2": "OK", "S3": "OK"}
    assert out["status"] == "PARTIAL" and "PARTIAL" in runner.FAILED_STATUSES
    day = str(HOLE.date())
    assert out["books"]["S1"]["blocking"] == [{
        "symbol": HELD_BY_S1, "reason": "missing_execution_bar", "sessions": 1,
        "first": day, "last": day}]
    assert orders == {"S2", "S3"}                  # a refused book leaves no order record
    assert {p.name.split("_")[1] for p in (root / "encrypted_performance").iterdir()} == {
        "S2.bin", "S3.bin"}
    gaps = json.loads((root / "risk_logs/2026-06-12_session_gaps.json").read_text())
    assert gaps["unexplained"] == {HELD_BY_S1: {"sessions": 1, "first": day, "last": day}}


def test_all_candidates_ok_on_a_complete_panel(tree) -> None:
    out, orders = _run(*tree)
    assert out["status"] == "OK" and orders == {"S1", "S2", "S3"}


def test_no_candidate_running_is_failed_not_partial() -> None:
    def boom():
        raise ValueError("x")
    one = runner.run_isolated(boom)
    assert one == {"status": "FAILED", "error": "ValueError: x", "blocking": []}
    assert runner.combined_status({"S1": one, "S2": one}) == "FAILED"
    assert runner.combined_status({}) == "FAILED"


def _files(root, cand="S1"):
    return {name: path.exists() for name, path in runner.output_paths("2026-06-12", cand).items()}


@pytest.mark.parametrize("fails", ["encrypt", "disk"])
def test_a_candidates_files_appear_together_or_not_at_all(tree, monkeypatch, fails) -> None:
    """Old code wrote the orders first and left them behind when encryption failed."""
    from cryptography.fernet import Fernet

    def boom(*args, **kwargs):
        raise OSError("no space left")
    panel, root = tree
    if fails == "encrypt":
        monkeypatch.setattr(Fernet, "encrypt", boom)
    else:
        real = Path.write_bytes
        monkeypatch.setattr(Path, "write_bytes", lambda self, data: boom()
                            if "fills" in self.name else real(self, data))
    out, _ = _run(panel, root)
    assert out["status"] == "FAILED" and "no space left" in out["books"]["S1"]["error"]
    left = [p for d in ("order_logs", "encrypted_performance", "fill_logs") for p in (root / d).iterdir()]
    assert left == []


def test_a_failed_publish_does_not_delete_the_earlier_set(tree, monkeypatch) -> None:
    _, root = tree
    runner.publish_outputs("2026-06-12", "S1", orders=b"1", performance=b"2", fills=b"3")
    with pytest.raises(KeyError):
        runner.publish_outputs("2026-06-12", "S1", orders=b"new", performance=b"new")
    assert runner.output_paths("2026-06-12", "S1")["orders"].read_bytes() == b"1"
    # a good rerun replaces the set and keeps the old one aside
    runner.publish_outputs("2026-06-12", "S1", orders=b"4", performance=b"5", fills=b"6")
    assert runner.output_paths("2026-06-12", "S1")["orders"].read_bytes() == b"4"
    old, = (root / "superseded").iterdir()
    assert sorted(p.read_bytes() for p in old.iterdir()) == [b"1", b"2", b"3"]


@pytest.fixture()
def daily_main(tree, monkeypatch):
    """The whole daily run with stubbed steps: ``run(scoring status, failing books)``."""
    _, root = tree
    monkeypatch.setattr(runner, "LEDGER", root / "ledger.jsonl")
    monkeypatch.setattr(runner, "PANEL", root / "ledger.jsonl")          # only hashed
    monkeypatch.setattr(sys, "argv", ["fresh_blind_daily.py"])
    for step in ("step_update_data", "step_suspension_refresh"):
        monkeypatch.setattr(runner, step, lambda dry: {"status": "OK"})
    monkeypatch.setattr(runner, "step_freshness", lambda: {"status": "OK"})

    def main(scoring, bad=()):
        def books(day):
            for cand in set(runner.BOOKS) - set(bad):
                runner.publish_outputs(day, cand, orders=b"o", performance=b"p", fills=b"f")
            return {"status": "PARTIAL" if bad else "OK",
                    "books": {c: {"status": "FAILED" if c in bad else "OK"} for c in runner.BOOKS}}
        monkeypatch.setattr(runner, "step_books_and_fills", books)
        monkeypatch.setattr(runner, "step_score", lambda rescore: {"status": scoring})
        (root / "ledger.jsonl").touch()
        return runner.main()
    return main


@pytest.mark.parametrize("later", ["candidate", "upstream"])
def test_a_later_failure_retires_the_earlier_success(tree, daily_main, later) -> None:
    _, root = tree
    main, today = daily_main, runner.datetime.now().strftime("%Y-%m-%d")

    def present():
        return {c for c in runner.BOOKS if all(
            p.exists() for p in runner.output_paths(today, c).values())}
    assert main("OK") == 0 and present() == {"S1", "S2", "S3"}
    if later == "candidate":
        assert main("OK", bad=["S1"]) == 1 and present() == {"S2", "S3"}
    else:
        assert main("FAILED") == 1 and present() == set()
    assert any(d.name.startswith(f"{today}_S1_") for d in (root / "superseded").iterdir())


@pytest.mark.parametrize("tail", ['{"record_ha', '{"record_hash": "y"}'])     # torn; newline lost
def test_a_damaged_ledger_stops_the_run_before_it_publishes(tree, daily_main, tail) -> None:
    _, root = tree
    (root / "ledger.jsonl").write_text('{"record_hash": "x"}\n' + tail)
    with pytest.raises(ValueError):
        daily_main("OK")
    assert not list((root / "order_logs").iterdir())


def test_a_file_that_cannot_be_retired_does_not_cost_the_record(tree, daily_main, monkeypatch) -> None:
    _, root = tree
    assert daily_main("OK") == 0
    monkeypatch.setattr(runner, "retire_outputs", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    assert daily_main("FAILED") == 1
    today = runner.datetime.now().strftime("%Y-%m-%d")
    steps = json.loads((root / f"daily/{today}_health.json").read_text())["steps"]
    assert steps["weights"]["retired_outputs"][0] == "S1 NOT RETIRED: disk full"
    records = [json.loads(line) for line in (root / "ledger.jsonl").read_text().splitlines()]
    assert [r["failed_job_count"] > 0 for r in records] == [False, True]


GONE = pd.Timestamp("2026-06-08")                  # HELD_BY_S1 is delisted


def _delisting_tree(tree, tmp_path, monkeypatch, *, notice=True):
    """HELD_BY_S1: delisting period from 2026-06-01, last bar 06-05, delisted 06-08."""
    panel, root = tree
    if notice:
        _notice(HELD_BY_S1).to_parquet(tmp_path / "events.parquet")
    pd.DataFrame({"symbol": [HELD_BY_S1], "effective_start": [GONE]}).to_parquet(
        tmp_path / "delistings.parquet")
    monkeypatch.setattr(runner, "DELISTINGS", [tmp_path / "delistings.parquet"])
    gone = (panel["symbol"] == HELD_BY_S1) & (panel["trade_date"] >= GONE)
    path = root / "daily/sleeve_scores.parquet"
    scores = pd.read_parquet(path)
    scores[~((scores["symbol"] == HELD_BY_S1) & (scores["trade_date"] >= GONE))].to_parquet(path)
    return panel[~gone], root


def _spy_on_inputs(monkeypatch) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Every (target book, market) handed to the strict simulator, in call order."""
    from quantagent.backtest import strict_v8

    calls, real = [], strict_v8.run_strict_backtest_v8

    def spy(tw, bt_panel, **kwargs):
        calls.append((tw, bt_panel))
        return real(tw, bt_panel, **kwargs)
    monkeypatch.setattr(strict_v8, "run_strict_backtest_v8", spy)
    return calls


def test_all_three_skip_the_delisting_period(tree, tmp_path, monkeypatch) -> None:
    assert runner.EXCLUDE_DELISTING_PERIOD == (*runner.BOOKS, "S4") == ("S1", "S2", "S3", "S4")
    calls = _spy_on_inputs(monkeypatch)
    panel, root = _delisting_tree(tree, tmp_path, monkeypatch)
    path = root / "daily/sleeve_scores.parquet"
    scores = pd.read_parquet(path)                                     # now every book wants the name
    scores.loc[scores["symbol"] == HELD_BY_S1, "score_long_30d_120d"] = 99.0
    scores.to_parquet(path)
    out, orders = _run(panel, root)
    assert out["status"] == "OK" and orders == {"S1", "S2", "S3"} and len(calls) == 3
    for book, market in calls:
        assert (book.loc[:"2026-05-29", HELD_BY_S1] > 0).any()
        assert (book.loc["2026-06-01":, HELD_BY_S1] == 0).all()
        assert market["delisting_writeoff"].sum() == 1


def test_s4_chooses_from_the_inputs_of_s2_and_by_the_same_rule(tree, tmp_path, monkeypatch) -> None:
    import dual_track_d1_integration as d1
    import s4_batch_replay as s4

    calls = _spy_on_inputs(monkeypatch)
    panel, root = _delisting_tree(tree, tmp_path, monkeypatch)
    path = root / "daily/sleeve_scores.parquet"
    scores = pd.read_parquet(path)
    scores.loc[scores["symbol"] == HELD_BY_S1, "score_long_30d_120d"] = 99.0
    scores.to_parquet(path)
    _run(panel, root)
    scores[["symbol", "trade_date"]].assign(roe=1.0, net_margin=1.0, gross_margin=1.0).to_parquet(tmp_path / "fin.parquet")
    for module, name, value in [(s4, "daily", runner), (s4, "REPO", tmp_path), (d1, "REPO", tmp_path),
                                (d1, "FIN", tmp_path / "fin.parquet"), (s4, "QUALITY", tmp_path / "none.parquet")]:
        monkeypatch.setattr(module, name, value)
    scored, flags = s4.blinded_inputs()

    def no_tilt(sessions):
        return dict.fromkeys(sessions, {"tau": 0.0, "weights": {}})
    pd.testing.assert_frame_equal(s4.positions(scored, flags, no_tilt, s4.delisting_rule), calls[1][0])       # = S2
    used, real = [], s4.positions
    monkeypatch.setattr(s4, "positions", lambda scored, flags, refits, rule: used.append(refits([0])[0]) or real(scored, flags, refits, rule))
    seen = s4.rule_check(scored, flags)
    assert (seen["rows"], seen["chosen"], seen["names"]) == (5, 0, [HELD_BY_S1]) and seen["chosen_without_the_rule"] > 0
    assert used[::2] == used[1::2] == [{"tau": 0.0, "weights": {}}, *({"tau": 0.5, "weights": {name: 1.0}} for name in s4.rw.COMPONENTS)]
    monkeypatch.setattr(runner, "EXCLUDE_DELISTING_PERIOD", ())
    assert s4.rule_check(scored, flags)["chosen"] > 0
    pd.read_parquet(tmp_path / "fin.parquet").to_parquet(tmp_path / "to_date.parquet")
    scores[scores["trade_date"] < "2026-06-01"][["symbol", "trade_date"]].assign(
        roe=1.0, net_margin=1.0, gross_margin=1.0).to_parquet(tmp_path / "fin.parquet")
    for file, share in (("none.parquet", 0.0), ("to_date.parquet", 1.0)):                                     # the frozen data end early
        monkeypatch.setattr(s4, "QUALITY", tmp_path / file)
        thinnest_after_the_first = s4.blinded_inputs()[0].query("trade_date > trade_date.min()")
        assert s4.coverage(thinnest_after_the_first)["quality"] == share


def test_no_candidate_chooses_a_halted_name(tree, monkeypatch) -> None:
    """A halt with evidence has a row in what all four decide on; a session without a row would look tradable."""
    import s4_batch_replay as s4

    panel, root = tree
    halted = panel["symbol"].eq(HELD_BY_S1) & panel["trade_date"].eq(HOLE)
    monkeypatch.setattr(runner, "with_suspension_rows", lambda bars, start: (
        pd.concat([bars, panel[halted].assign(is_suspended=True)]), {}))
    panel[~halted].to_parquet(runner.PANEL)
    scores = pd.read_parquet(root / "daily/sleeve_scores.parquet")
    flags = runner.decision_inputs(scores.copy())[3][s4.FLAGS]
    best = scores[["trade_date", "symbol"]].assign(alpha_score=scores["symbol"].eq(HELD_BY_S1).astype(float),
                                                   **dict.fromkeys(s4.rw.COMPONENTS, 0.0))
    for day, chosen in ((HOLE, False), (HOLE + pd.Timedelta(days=1), True)):
        book = s4.positions(best[best["trade_date"] == day], flags, s4.fixed_weights(**s4.NO_TILT))
        assert (HELD_BY_S1 in book) is chosen


def test_the_result_without_the_rule_can_be_produced(tree, tmp_path, monkeypatch) -> None:
    """The final verdict reports it: the name is held into its delisting, then written off."""
    calls = _spy_on_inputs(monkeypatch)
    panel, root = _delisting_tree(tree, tmp_path, monkeypatch)
    with_rule, _ = _run(panel, root)
    monkeypatch.setattr(runner, "EXCLUDE_DELISTING_PERIOD", ())
    without, orders = _run(panel, root)
    assert without["status"] == with_rule["status"] == "OK" and orders == {"S1", "S2", "S3"}
    assert without["delisting_period"]["books"] == [] and without["delisting_period"]["names"] == [HELD_BY_S1]
    assert calls[3][0].loc["2026-06-05", HELD_BY_S1] > 0 == calls[0][0].loc["2026-06-05", HELD_BY_S1]
    rows = calls[3][1].query("symbol == @HELD_BY_S1 and trade_date >= @GONE")
    # untradeable on the delisting day, zero on the first session after it
    assert list(rows["trade_date"].dt.strftime("%m-%d")) == ["06-08", "06-09"]
    assert list(rows["delisting_writeoff"]) == [False, True] and rows["is_suspended"].all()
    for other in (1, 2):                                               # S2 and S3 never held it
        pd.testing.assert_frame_equal(calls[other][0], calls[other + 3][0])


def test_without_delisting_evidence_no_book_runs(tree, tmp_path, monkeypatch) -> None:
    """Who is eligible is then unknown; the failure is recorded, not read as "nobody"."""
    panel, root = _delisting_tree(tree, tmp_path, monkeypatch)
    (tmp_path / "events.parquet").unlink()
    out, orders = _run(panel, root)
    assert out["status"] == "FAILED" and orders == set()
    assert all("FileNotFoundError" in b["error"] for b in out["books"].values())


@pytest.mark.parametrize("notices, reason", [
    (_notice(HELD_BY_S1).assign(event="ST_ON"), "no delisting-period notice"),
    (_notice(HELD_BY_S1).assign(announcement_date=pd.Timestamp("2026-04-20")), "is too old")])
def test_empty_or_outdated_evidence_is_not_read_as_nobody(tree, tmp_path, monkeypatch, notices,
                                                          reason) -> None:
    panel, root = _delisting_tree(tree, tmp_path, monkeypatch)
    notices.to_parquet(tmp_path / "events.parquet")
    out, orders = _run(panel, root)
    assert orders == set() and all(reason in b["error"] for b in out["books"].values())


def _book_with(tree, tmp_path, monkeypatch, **options):
    """Run under the decided rule; S1's target book and the market it is executed on."""
    calls = _spy_on_inputs(monkeypatch)
    out, orders = _run(*_delisting_tree(tree, tmp_path, monkeypatch, **options))
    assert out["status"] == "OK" and orders == {"S1", "S2", "S3"}, out
    return out["delisting_period"], {"book": calls[0][0], "market": calls[0][1]}


def test_a_name_in_its_delisting_period_is_not_eligible(tree, tmp_path, monkeypatch) -> None:
    report, seen = _book_with(tree, tmp_path, monkeypatch)
    weight = seen["book"][HELD_BY_S1]
    assert (weight[:"2026-05-29"] > 0).all() and (weight["2026-06-01":] == 0).all()
    assert report == {"books": ["S1", "S2", "S3", "S4"], "names": [HELD_BY_S1],
                      "newest_notice": "2026-05-30", "delisted_without_period_evidence": []}


def test_a_name_delisted_without_a_period_stops_its_holder(tree, tmp_path, monkeypatch) -> None:
    """A merger pays its holders: no evidence of a delisting period, no write-off at zero."""
    out, orders = _run(*_delisting_tree(tree, tmp_path, monkeypatch, notice=False))
    assert {c: b["status"] for c, b in out["books"].items()} == {"S1": "FAILED", "S2": "OK", "S3": "OK"}
    assert out["books"]["S1"]["blocking"][0]["symbol"] == HELD_BY_S1 and orders == {"S2", "S3"}
    assert out["delisting_period"]["names"] == []
    assert out["delisting_period"]["delisted_without_period_evidence"] == [HELD_BY_S1]
