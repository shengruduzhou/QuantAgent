"""Cycle 32: a current-max panel with holes / unverified ST is never reported healthy."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_freshness_is_incomplete_when_integrity_fails(tmp_path, monkeypatch) -> None:
    daily = _load("fresh_blind_daily")
    panel = tmp_path / "panel.parquet"
    pd.DataFrame({"symbol": ["600000.SH"], "trade_date": [pd.Timestamp.today().normalize()]}
                 ).to_parquet(panel)
    monkeypatch.setattr(daily, "PANEL", panel)
    monkeypatch.setattr(daily, "CALENDAR", tmp_path / "calendar.parquet")
    days = pd.date_range(end=pd.Timestamp.today().normalize(), periods=10)
    pd.DataFrame({"trade_date": [*days, pd.Timestamp("2099-12-31")], "is_open": True}
                 ).to_parquet(daily.CALENDAR)
    monkeypatch.setattr(daily, "integrity_report", lambda *a, **k: {
        "status": "INCOMPLETE", "problems": ["INTERIOR_HOLES_UNEXPLAINED 3 (1 symbols)"]})
    out = daily.step_freshness()
    assert out["status"] == "INCOMPLETE"            # old code: "OK" on max date alone
    assert out["integrity"]["problems"] == ["INTERIOR_HOLES_UNEXPLAINED 3 (1 symbols)"]

    def boom(*a, **k):
        raise OSError("calendar missing")
    monkeypatch.setattr(daily, "integrity_report", boom)
    assert daily.step_freshness()["status"] == "INCOMPLETE"


def test_healthcheck_surfaces_integrity_problems(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    health = _load("fresh_blind_healthcheck")
    fake = types.ModuleType("fresh_blind_daily")
    fake.integrity_report = lambda: {"status": "INCOMPLETE", "problems": [
        "INTERIOR_HOLES_UNEXPLAINED 3 (1 symbols)", "ST_PROVENANCE_UNVERIFIED 5 rows"]}
    monkeypatch.setitem(sys.modules, "fresh_blind_daily", fake)
    problems, _ = health.panel_integrity_problems()
    assert problems == ["PANEL_INTERIOR_HOLES_UNEXPLAINED 3 (1 symbols)",
                        "PANEL_ST_PROVENANCE_UNVERIFIED 5 rows"]
    fake.integrity_report = lambda: (_ for _ in ()).throw(OSError("unreadable"))
    problems, _ = health.panel_integrity_problems()
    assert problems and problems[0].startswith("PANEL_INTEGRITY_UNMEASURED")


def test_healthcheck_remediation_uses_the_guarded_writer() -> None:
    assert "scripts/catchup_panel_chunked.py" in (SCRIPTS / "fresh_blind_healthcheck.py").read_text()


def test_calendar_refresh_may_only_extend(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS.parent / "src"))
    mod = _load("u0_pit_intervals")
    old = pd.DataFrame({"trade_date": pd.to_datetime(["2026-12-30", "2026-12-31"])})
    ext = pd.DataFrame({"trade_date": pd.to_datetime(["2026-12-30", "2026-12-31", "2027-01-04"])})
    assert mod.calendar_regression(old, ext) is None
    assert "new last date" in mod.calendar_regression(old, old.iloc[:1])
    assert "disappear" in mod.calendar_regression(
        old, pd.DataFrame({"trade_date": pd.to_datetime(["2026-12-31", "2027-01-04"])}))


def _suspension_args(tmp_path, out):
    import argparse

    cal = tmp_path / "cal.parquet"
    pd.DataFrame({"trade_date": pd.to_datetime(["2026-11-23", "2026-11-24"])}).to_parquet(cal)
    return argparse.Namespace(calendar=str(cal), out_dir=str(out), start="2026-11-23",
                              end="2026-11-24", max_minutes=1.0)


def test_suspension_refresh_exit_codes_lock_and_atomic_files(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS.parent / "src"))
    mod = _load("u0_pit_intervals")
    monkeypatch.setattr(mod.time, "sleep", lambda *_: None)
    fake = types.ModuleType("akshare")

    def down(date):
        raise ConnectionError("vendor down")
    fake.stock_tfp_em = down
    monkeypatch.setitem(sys.modules, "akshare", fake)
    out = tmp_path / "fresh"
    # every date missing and nothing fetched: non-zero, not a silent success
    assert mod.cmd_suspension(_suspension_args(tmp_path, out)) == mod.EXIT_SUSPENSION_NOTHING_FETCHED

    calls = []

    def flaky(date):
        calls.append(date)
        if date == "20261123":
            raise ConnectionError("throttled")
        return pd.DataFrame({"代码": ["600000"], "名称": ["x"], "停牌时间": ["2026-11-24"],
                             "停牌截止时间": ["2026-11-24"], "停牌原因": ["r"]})
    fake.stock_tfp_em = flaky
    assert mod.cmd_suspension(_suspension_args(tmp_path, out)) == mod.EXIT_SUSPENSION_PARTIAL
    fake.stock_tfp_em = lambda date: pd.DataFrame()
    assert mod.cmd_suspension(_suspension_args(tmp_path, out)) == 0
    assert not list(out.rglob(".*.tmp-*"))            # tmp + os.replace leaves nothing behind

    import fcntl
    holder = open(out / ".suspension.lock", "w")
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert mod.cmd_suspension(_suspension_args(tmp_path, out)) == mod.EXIT_SUSPENSION_LOCKED
    finally:
        holder.close()


def test_partial_halt_refresh_counts_as_a_failed_job(monkeypatch) -> None:
    daily = _load("fresh_blind_daily")
    assert "PARTIAL" in daily.FAILED_STATUSES

    class R:
        returncode = 75
        stdout = stderr = ""
    monkeypatch.setattr(daily.subprocess, "run", lambda *a, **k: R())
    assert daily.step_suspension_refresh(False)["status"] == "PARTIAL"
    R.returncode = 3
    assert daily.step_suspension_refresh(False)["status"] == "FAILED"


def test_ledger_record_carries_freshness_and_integrity(tmp_path, monkeypatch) -> None:
    import fcntl
    import json

    daily = _load("fresh_blind_daily")
    root = tmp_path / "root"
    panel = tmp_path / "panel.parquet"
    pd.DataFrame({"symbol": ["600000.SH"], "trade_date": [pd.Timestamp("2026-11-24")]}).to_parquet(panel)
    monkeypatch.setattr(daily, "REPO", tmp_path)
    monkeypatch.setattr(daily, "ROOT", root)
    monkeypatch.setattr(daily, "LEDGER", root / "ledger.jsonl")
    monkeypatch.setattr(daily, "KEY_PATH", root / ".key")
    monkeypatch.setattr(daily, "get_key", lambda: b"k")  # cryptography is the optional [data] extra
    monkeypatch.setattr(daily, "PANEL", panel)
    monkeypatch.setattr(daily, "step_update_data", lambda dry: {"status": "OK"})
    monkeypatch.setattr(daily, "step_suspension_refresh", lambda dry: {"status": "OK"})
    monkeypatch.setattr(daily, "step_freshness", lambda: {
        "status": "INCOMPLETE",
        "integrity": {"status": "INCOMPLETE", "problems": ["INTERIOR_HOLES_UNEXPLAINED 41"]}})

    def score(rescore):
        assert rescore is True
        with open(root / ".daily_run.lock", "w") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)      # a second run has to wait
        return {"status": "OK"}
    monkeypatch.setattr(daily, "step_score", score)
    monkeypatch.setattr(daily, "step_books_and_fills", lambda today: {"status": "OK", "books": {}})
    monkeypatch.setattr(sys, "argv", ["fresh_blind_daily.py", "--rescore"])
    monkeypatch.chdir(tmp_path)  # main() chdirs to REPO; restore cwd at teardown
    assert daily.main() == 1
    record = json.loads((root / "ledger.jsonl").read_text().strip().splitlines()[-1])
    assert record["freshness_status"] == "INCOMPLETE"
    assert record["panel_integrity_status"] == "INCOMPLETE"
    assert record["panel_integrity_problems"] == ["INTERIOR_HOLES_UNEXPLAINED 41"]
    assert record["order_generation_status"] == "OK"     # orders exist, flagged by the above


@pytest.fixture
def scoring(tmp_path, monkeypatch):
    """The scoring step with a stand-in for the scorer's process: ``asked`` records what it was started with,
    ``validation`` and ``score`` are its answers. The step runs on one code file and one frozen model file. Like the
    scorer it ranks each session among every stock with a bar in the sessions it is asked for that has one by then
    (``names``). ``panel`` writes the bars; with the first ones the window is one session and one segment."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    daily, scorer = _load("fresh_blind_daily"), importlib.import_module("forward_daily_inference")
    code, model, certificate = tmp_path / "code.py", tmp_path / "runtime" / "model.pt", tmp_path / "cert.json"
    code.write_text("1")
    model.parent.mkdir()
    monkeypatch.chdir(tmp_path)
    for module, name, value in ((scorer, "ROOT", tmp_path), (scorer, "FROZEN", tmp_path / "frozen.json"),
                                (daily, "ROOT", tmp_path / "fresh"), (daily, "CERT", certificate),
                                (daily, "PANEL", tmp_path / "panel.parquet")):
        monkeypatch.setattr(module, name, value)
    outputs = [tmp_path / "fresh" / "daily" / f"{name}.parquet" for name in ("composite_forward", "sleeve_scores")]
    outputs[0].parent.mkdir(parents=True)
    run = types.SimpleNamespace(daily=daily, code=code, model=model, outputs=outputs, certificate=certificate,
                                asked=[], ended=[], parts=[], validation=0, score=0)

    def panel(bars: dict[str, list[str]], no_price: tuple = ()) -> None:
        pd.DataFrame([(symbol, day, None if (symbol, day) in no_price else 1.0) for symbol, days in bars.items() for day in days],
                     columns=["symbol", "trade_date", "close"]).astype({"trade_date": "datetime64[ns]"}).to_parquet(daily.PANEL)
    panel({"A": ["2026-05-07", "2026-05-08"]})

    def register(content: str, enabled: bool = True) -> str:
        model.write_text(content)
        scorer.FROZEN.write_text(json.dumps({"enabled": enabled, "decision": "the owner's words", "sha256": {
            "runtime/model.pt": hashlib.sha256(content.encode()).hexdigest()}}))
        return scorer.frozen_inputs()["id"]

    def certify(passes: bool) -> None:
        certificate.write_text(json.dumps({"passes": passes, "holds_for": {
            "code.py": hashlib.sha256(code.read_bytes()).hexdigest(), "frozen inputs": scorer.frozen_inputs()["id"]}}))

    def process(argv, **kwargs):
        assert "--allow-network" in argv and 0 < kwargs["timeout"] <= (
            daily.RESCORE_BUDGET_S if "--start" in argv else daily.SCORE_BUDGET_S)
        if "--validate" in argv:
            run.asked.append("validate")
            if run.validation in (0, 3):
                certify(run.validation == 0)
            return types.SimpleNamespace(returncode=run.validation, stdout="", stderr="scoring input missing: no close")
        run.asked.append(argv[argv.index("--start") + 1] if "--start" in argv else "new sessions")
        bars = pd.read_parquet(daily.PANEL)
        bars = bars[bars["trade_date"] <= pd.Timestamp(argv[argv.index("--end") + 1] if "--end" in argv else "2030-01-01")]
        days = sorted(bars["trade_date"].unique())
        days = [day for day in days if day >= pd.Timestamp("2026-05-08")] if "--start" in argv else days[-1:]
        run.ended += ["--end" in argv and argv[argv.index("--end") + 1]]
        bars = bars[bars["symbol"].isin(bars.loc[bars["trade_date"].isin(days) & bars["close"].gt(0), "symbol"])]
        run.parts.append([p.name for p in outputs[0].parent.glob(".segments_*")])
        for option in ("--output", "--sleeve-scores-output"):
            path = Path(argv[argv.index(option) + 1])
            before = pd.read_parquet(path) if path.exists() else None
            pd.concat([before, pd.DataFrame([{
                "trade_date": day, "names": bars.loc[bars["trade_date"] <= day, "symbol"].nunique(),
                "n": len(run.asked), "inputs": scorer.frozen_inputs()["id"]} for day in days])]).to_parquet(path)
            if run.score:                                            # breaks off after the first file
                break
        return types.SimpleNamespace(returncode=run.score, stdout="", stderr="a warning\nCUDA out of memory")
    monkeypatch.setattr(daily.subprocess, "run", process)
    run.register, run.certify, run.panel = register, certify, panel
    run.stored = lambda: [pd.read_parquet(path)["n"].tolist() for path in outputs]
    run.identity = register("1")
    certify(True)
    return run


def test_a_daily_run_adds_to_the_scores_and_a_rescore_replaces_them(scoring) -> None:
    daily = scoring.daily
    assert daily.step_score()["status"] == daily.step_score()["status"] == "OK" and scoring.stored() == [[1, 2], [1, 2]]
    out = daily.step_score(rescore=True)
    assert scoring.asked[2:] == ["2026-05-08"] and scoring.stored() == [[3], [3]]
    assert out["status"] == "OK" and out["inputs"] == scoring.identity
    assert out["certificate"] == hashlib.sha256(scoring.certificate.read_bytes()).hexdigest()
    assert {p.name for p in scoring.outputs[0].parent.iterdir()} == {*(p.name for p in scoring.outputs), "scores_with_other_inputs"}


def test_a_rescore_that_fails_leaves_the_scores_as_they_are(scoring, monkeypatch) -> None:
    daily = scoring.daily
    daily.step_score()
    scoring.score = 1
    out = daily.step_score(rescore=True)
    assert (out["status"], out["error"]) == ("FAILED", "CUDA out of memory") and scoring.stored() == [[1], [1]]
    scoring.score = 0                                               # what the failed one left behind is not added to
    assert daily.step_score(rescore=True)["status"] == "OK" and scoring.stored() == [[3], [3]]

    def too_slow(argv, **kwargs):
        raise daily.subprocess.TimeoutExpired(argv, kwargs["timeout"])
    monkeypatch.setattr(daily.subprocess, "run", too_slow)
    out = daily.step_score(rescore=True)                            # a record, not a crash
    assert out["error"] == f"scoring exceeded {daily.RESCORE_BUDGET_S}s" and scoring.stored() == [[3], [3]]
    assert daily.SCORE_BUDGET_S + daily.RESCORE_BUDGET_S <= 14400 - 3600        # the morning chain's budget, an hour for the rest


#: A trades throughout; B, C and D were halted before the window and trade again in it, B and C on the same day;
#: E is listed in it and has no bar before
DAYS = ["2026-05-08", "2026-05-11", "2026-05-12", "2026-05-13", "2026-05-14", "2026-05-15"]
BARS = {"A": ["2026-05-07", *DAYS], "B": ["2026-03-02", *DAYS[2:]], "C": ["2026-04-01", *DAYS[2:]],
        "D": ["2025-09-01", *DAYS[4:]], "E": DAYS[1:]}


def _names(scoring) -> list[dict]:
    """The stocks among which each session was ranked, from both files."""
    return [pd.read_parquet(path).set_index("trade_date")["names"].to_dict() for path in scoring.outputs]


def test_a_score_does_not_change_when_everything_after_its_session_is_deleted(scoring) -> None:
    """EXPERIMENT_LEDGER.md "分数的股票范围": in one run D, trading again on the 14th, changed the scores of the 8th."""
    scoring.panel(BARS)
    assert scoring.daily.step_score(rescore=True)["status"] == "OK"
    assert scoring.asked == ["2026-05-08"] * 3 and scoring.ended == ["2026-05-11", "2026-05-13", "2026-05-15"]
    full = _names(scoring)
    assert list(full[0].values()) == [1, 2, 4, 4, 5, 5]
    for day in DAYS:
        scoring.panel({symbol: [d for d in days if d <= day] for symbol, days in BARS.items()})
        assert scoring.daily.step_score(rescore=True)["status"] == "OK"
        assert _names(scoring) == [{d: n for d, n in own.items() if d <= pd.Timestamp(day)} for own in full], day


def test_a_stock_that_trades_again_changes_no_earlier_score(scoring) -> None:
    scoring.panel({**BARS, "D": ["2025-09-01"]})
    scoring.daily.step_score(rescore=True)
    without = _names(scoring)
    scoring.panel(BARS)
    scoring.daily.step_score(rescore=True)
    for before, now in zip(without, _names(scoring), strict=True):
        assert [day for day in now if now[day] != before[day]] == [pd.Timestamp(day) for day in DAYS[4:]]


@pytest.mark.parametrize("cause", ["the scorer fails", "a file is missing", "a session is missing", "the panel changes"])
def test_when_one_segment_fails_nothing_is_replaced_and_the_rescore_stays_due(scoring, monkeypatch, cause) -> None:
    daily = scoring.daily
    scoring.panel(BARS)
    daily.step_score(rescore=True)
    before = [path.read_bytes() for path in scoring.outputs]
    process = daily.subprocess.run

    def breaks_in_the_second(argv, **kwargs):
        done = process(argv, **kwargs)
        if len(scoring.asked) % 3 == 2:
            path = Path(argv[argv.index("--output") + 1])
            if cause == "the scorer fails":
                done.returncode = 1
            elif cause == "a file is missing":
                path.unlink()
            elif cause == "a session is missing":
                pd.read_parquet(path)[:-1].to_parquet(path)
            else:
                scoring.panel({**BARS, "F": DAYS})
        return done
    monkeypatch.setattr(daily.subprocess, "run", breaks_in_the_second)
    assert daily.step_score(rescore=True)["status"] == "FAILED"
    assert [path.read_bytes() for path in scoring.outputs] == before
    assert {p.name for p in scoring.outputs[0].parent.iterdir()} == {*(p.name for p in scoring.outputs), "rescore_due"}
    monkeypatch.setattr(daily.subprocess, "run", process)
    assert daily.step_score()["status"] == "OK" and scoring.ended[-1] == "2026-05-15"                  # still due


def test_a_segment_ends_before_the_first_price_and_not_before_a_row_without_one(scoring) -> None:
    scoring.panel({**BARS, "B": ["2026-03-02", *DAYS[1:]], "C": ["2026-04-01", *DAYS[1:]]}, (("B", DAYS[1]), ("C", DAYS[1])))
    scoring.daily.step_score(rescore=True)                           # both have a row on the 11th, but the scorer ranks what has a price
    assert scoring.ended == ["2026-05-11", "2026-05-13", "2026-05-15"] and list(_names(scoring)[0].values())[:2] == [1, 2]


def test_what_a_killed_rescore_left_behind_is_removed_by_the_next(scoring) -> None:
    folder = scoring.outputs[0].parent
    for name in (".segments_abc", ".segments_def", "scores_with_other_inputs"):
        (folder / name).mkdir()
        (folder / name / "part.parquet").write_text("x")
    scoring.daily.step_score()                                       # a run that adds a session leaves them alone
    assert len(list(folder.glob(".segments_*"))) == 2
    scoring.daily.step_score(rescore=True)
    assert [len(names) for names in scoring.parts] == [2, 1]         # only its own while it ran
    assert not list(folder.glob(".segments_*")) and (folder / "scores_with_other_inputs/part.parquet").exists()


def test_a_rescore_says_how_long_it_took(scoring, monkeypatch, capsys) -> None:
    clock, process = [0.0], scoring.daily.subprocess.run
    scoring.panel(BARS)

    def slow(argv, **kwargs):
        clock[0] += 200
        return process(argv, **kwargs)
    monkeypatch.setattr(scoring.daily.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(scoring.daily.subprocess, "run", slow)
    assert scoring.daily.step_score(rescore=True)["rescore_s"] == 600 and "rescore_s" not in scoring.daily.step_score()
    assert "scored to 2026-05-13 (2 of 3) in 200 s" in capsys.readouterr().out


def test_all_segments_together_have_one_time_limit(scoring, monkeypatch) -> None:
    daily, clock, given, process = scoring.daily, [0.0], [], scoring.daily.subprocess.run
    scoring.panel(BARS)

    def slow(argv, **kwargs):
        given.append(kwargs["timeout"])
        clock[0] += 3000
        return process(argv, **kwargs)
    monkeypatch.setattr(daily.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(daily.subprocess, "run", slow)
    daily.step_score(rescore=True)
    assert given == [7200, 4200, 1200]


def test_the_files_say_which_sessions_were_scored_by_segments(scoring, tmp_path) -> None:
    import score_segments as segments

    daily, panel = scoring.daily, scoring.daily.PANEL
    assert segments.not_by_segments(scoring.outputs, panel) is None                                   # no files
    scoring.panel(BARS)
    daily.step_score(rescore=True)
    assert segments.not_by_segments(scoring.outputs, panel) == 0
    assert [pd.read_parquet(path)["scored_to"].dt.day.tolist() for path in scoring.outputs] == [[11, 11, 13, 13, 15, 15]] * 2
    scoring.panel({**BARS, "A": [*BARS["A"], "2026-05-18"]})
    assert segments.not_by_segments(scoring.outputs, panel) == 1                                      # a new session without scores
    daily.step_score()                                                                               # what a daily run adds
    assert segments.not_by_segments(scoring.outputs, panel) == 1 and not segments.whole(scoring.outputs[0])
    assert daily.step_score(rescore=True)["kept_old_scores"] is None and segments.not_by_segments(scoring.outputs, panel) == 0
    scoring.panel({**BARS, "A": [*BARS["A"], "2026-05-18"], "F": ["2026-04-01", DAYS[3]]})             # a bar added since
    assert segments.not_by_segments(scoring.outputs, panel) == 1                                      # the 12th knew of it
    pd.read_parquet(scoring.outputs[1]).drop(columns="scored_to").to_parquet(scoring.outputs[1])      # one file, in one piece
    assert segments.whole(scoring.outputs[1]) and segments.not_by_segments(scoring.outputs, panel) == 7
    scoring.outputs[1].write_bytes(b"")
    assert segments.not_by_segments(scoring.outputs, panel) is None
    daily.step_score(rescore=True)
    good = pd.read_parquet(scoring.outputs[1])
    assert segments.not_by_segments(scoring.outputs, panel) == 0
    for rows, count in ((good[:0], 7), (good[:-1], 1), (good[2:5], 4), (good.assign(trade_date=good["trade_date"] + pd.Timedelta(days=70)), 14)):
        rows.to_parquet(scoring.outputs[1])                          # sessions that only one file holds, or that the panel does not
        assert segments.not_by_segments(scoring.outputs, panel) == count


def test_scores_made_in_one_piece_are_kept_when_only_the_method_changes(scoring) -> None:
    scoring.daily.step_score()
    before = [path.read_bytes() for path in scoring.outputs]
    assert len(scoring.daily.step_score(rescore=True)["kept_old_scores"]) == 2
    archive = scoring.outputs[0].parent / "scores_with_other_inputs"
    assert [next(archive.glob(f"*/{path.name}")).read_bytes() for path in scoring.outputs] == before
    again = scoring.daily.step_score(rescore=True)                              # both by segments now: nothing more is kept
    assert len(again["kept_old_scores"]) == 2


@pytest.mark.parametrize("which", [0, 1])
def test_scores_made_with_other_inputs_are_kept_when_they_are_replaced(scoring, which) -> None:
    scoring.daily.step_score()
    old = pd.read_parquet(scoring.outputs[which]).drop(columns="inputs")       # as they were before D-F7
    old.to_parquet(scoring.outputs[which])
    before = [path.read_bytes() for path in scoring.outputs]
    out = scoring.daily.step_score(rescore=True)
    archive = scoring.outputs[0].parent / "scores_with_other_inputs"
    kept = {path.name: path for path in archive.glob("*/*")}
    assert [kept[path.name].read_bytes() for path in scoring.outputs] == before and scoring.stored() == [[2], [2]]
    assert out["kept_old_scores"] == {
        path.relative_to(archive).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in kept.values()}
    old.to_parquet(scoring.outputs[which])                                     # as if the rescore had been cut off
    again = scoring.daily.step_score(rescore=True)["kept_old_scores"]
    assert len(again) == 4 and out["kept_old_scores"].items() <= again.items()  # the first archive stays on record


@pytest.mark.parametrize("damage", [lambda content: b"not a parquet file", lambda content: b"",
                                    lambda content: content[:-40] + b"\xff" * 32 + content[-8:]])
def test_a_rescore_repairs_a_damaged_score_file_and_keeps_it(scoring, damage) -> None:
    scoring.daily.step_score()
    broken = damage(scoring.outputs[0].read_bytes())
    scoring.outputs[0].write_bytes(broken)
    assert scoring.daily.step_score(rescore=True)["status"] == "OK" and scoring.stored() == [[2], [2]]
    (kept,) = (scoring.outputs[0].parent / "scores_with_other_inputs").glob(f"*/{scoring.outputs[0].name}")
    assert kept.read_bytes() == broken


@pytest.mark.parametrize("content", ["{", "[]", "{}", "null"])
def test_a_damaged_certificate_or_registration_is_a_failed_run_with_a_record(scoring, content) -> None:
    scoring.validation = 1
    for path in (scoring.certificate, scoring.model.parents[1] / "frozen.json"):
        path.write_text(content)
        out = scoring.daily.step_score()
        assert out["status"] == "FAILED" and out["error"]
    assert "new sessions" not in scoring.asked


@pytest.mark.parametrize("cause", ["the scorer fails", "no decision yet", "the check fails"])
def test_a_rescore_that_did_not_succeed_stays_due(scoring, cause) -> None:
    daily = scoring.daily
    daily.step_score()                                              # scored from bars that turn out to be wrong
    if cause == "the scorer fails":
        scoring.score = 1
    elif cause == "no decision yet":
        scoring.register("1", enabled=False)
    else:
        scoring.code.write_text("2")
        scoring.validation = 1
    assert daily.step_score(rescore=True)["status"] == "FAILED"
    scoring.score = scoring.validation = 0
    scoring.register("1")
    assert daily.step_score()["status"] == "OK" and scoring.asked[-1] == "2026-05-08"     # the whole window, not the new sessions
    assert daily.step_score()["status"] == "OK" and scoring.asked[-1] == "new sessions"


def test_nothing_is_scored_before_the_owner_has_decided_or_with_a_changed_model(scoring) -> None:
    scoring.daily.step_score()
    scoring.register("2", enabled=False)
    out = scoring.daily.step_score(rescore=True)
    assert out["status"] == "FAILED" and out["error"].startswith("scoring input not decided: frozen.json")
    scoring.register("2")
    scoring.model.write_text("3")
    out = scoring.daily.step_score(rescore=True)
    assert out["status"] == "FAILED" and out["error"].startswith("scoring input changed: runtime/model.pt")
    assert scoring.asked == ["new sessions"] and scoring.stored() == [[1], [1]]


@pytest.mark.parametrize("certificate", ["missing", "of July", "older than the code", "of other inputs"])
def test_scoring_needs_a_certificate_for_the_code_and_the_inputs_as_they_are(scoring, certificate) -> None:
    daily = scoring.daily
    if certificate == "missing":
        scoring.certificate.unlink()
    elif certificate == "of July":
        scoring.certificate.write_text(json.dumps({"passes": True}))
    elif certificate == "older than the code":
        scoring.code.write_text("2")
    else:
        scoring.register("2")
    before = scoring.certificate.read_bytes() if scoring.certificate.exists() else None
    scoring.validation = 1                                          # the check itself breaks off
    out = daily.step_score(rescore=True)
    assert out["status"] == "FAILED" and out["error"].startswith("no new fidelity certificate (")
    assert out["error"].endswith("scoring input missing: no close") and not any(p.exists() for p in scoring.outputs)
    assert (scoring.certificate.read_bytes() if scoring.certificate.exists() else None) == before
    scoring.validation = 3                                          # it runs and does not pass
    assert daily.step_score()["status"] == daily.step_score()["status"] == "FIDELITY_CERT_FAILED"
    assert scoring.asked == ["validate"] * 3                        # what made it fail may have been repaired
    scoring.validation = 0
    out = daily.step_score()
    assert out["status"] == "OK" and out["certificate_renewed_after"] == ["a check that did not pass"]
    assert "certificate_renewed_after" not in daily.step_score()
    assert scoring.asked[3:] == ["validate", "2026-05-08", "new sessions"]
    scoring.code.write_text("3")
    assert daily.step_score()["certificate_renewed_after"] == ["code.py"]


def test_a_certificate_for_other_code_than_the_present_does_not_count(scoring, monkeypatch) -> None:
    scoring.code.write_text("2")
    process = scoring.daily.subprocess.run

    def and_the_code_changes_again(argv, **kwargs):
        done = process(argv, **kwargs)
        scoring.code.write_text("3")
        return done
    monkeypatch.setattr(scoring.daily.subprocess, "run", and_the_code_changes_again)
    assert scoring.daily.step_score()["status"] == "FIDELITY_CERT_FAILED" and scoring.asked == ["validate"]


def test_remediation_timeout_is_recorded_not_raised(monkeypatch) -> None:
    import subprocess

    monkeypatch.syspath_prepend(str(SCRIPTS))
    health = _load("fresh_blind_healthcheck")

    def slow(*a, **k):
        raise subprocess.TimeoutExpired(cmd=a[0], timeout=k.get("timeout"))
    monkeypatch.setattr(health.subprocess, "run", slow)
    problems: list[str] = []
    assert health.run_remediation(["scripts/catchup_panel_chunked.py"], 7200, problems) is None
    assert problems == ["AUTO_REMEDIATION_TIMEOUT scripts/catchup_panel_chunked.py after 7200s"]


def test_ledger_counts_a_locked_halt_refresh_explicitly(tmp_path, monkeypatch) -> None:
    import json

    daily = _load("fresh_blind_daily")
    root = tmp_path / "root"
    panel = tmp_path / "panel.parquet"
    pd.DataFrame({"symbol": ["600000.SH"], "trade_date": [pd.Timestamp("2026-11-24")]}).to_parquet(panel)
    for name, value in (("REPO", tmp_path), ("ROOT", root), ("LEDGER", root / "l.jsonl"),
                        ("KEY_PATH", root / ".key"), ("PANEL", panel)):
        monkeypatch.setattr(daily, name, value)
    monkeypatch.setattr(daily, "get_key", lambda: b"k")  # cryptography is the optional [data] extra

    class R:
        returncode = 73
        stdout = stderr = ""
    monkeypatch.setattr(daily.subprocess, "run", lambda *a, **k: R())
    monkeypatch.setattr(daily, "step_update_data", lambda dry: {"status": "OK"})
    monkeypatch.setattr(daily, "step_freshness", lambda: {
        "status": "OK", "integrity": {"status": "COMPLETE", "problems": []}})
    scored = {"status": "FIDELITY_CERT_FAILED", "inputs": "an id", "certificate": "a hash", "certificate_renewed_after": ["x.py"],
              "kept_old_scores": {"a folder/a file": "a hash"}, "rescore_s": 2423}
    monkeypatch.setattr(daily, "step_score", lambda rescore: scored)
    monkeypatch.setattr(sys, "argv", ["fresh_blind_daily.py"])
    monkeypatch.chdir(tmp_path)  # main() chdirs to REPO; restore cwd at teardown
    daily.main()
    record = json.loads((root / "l.jsonl").read_text().strip().splitlines()[-1])
    assert (record["scoring_inputs"], record["fidelity_certificate"], record["certificate_renewed_after"]) == (
        "an id", "a hash", ["x.py"])                    # hashed into the ledger with the day they belong to
    assert (record["kept_old_scores"], record["rescore_s"]) == (scored["kept_old_scores"], 2423)
    assert record["failed_job_count"] == 1 and record["order_generation_status"] == "BLOCKED_UPSTREAM"
    assert record["suspension_evidence_status"] == "SKIPPED_LOCKED"
    assert record["skipped_job_count"] == 1
    assert record["skipped_jobs"] == ["suspension_evidence"]
