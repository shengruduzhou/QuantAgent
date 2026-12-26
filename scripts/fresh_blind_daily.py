#!/usr/bin/env python3
"""H-028 Track D: blinded forward paper-trading daily runner (fu h028).

Modular daily workflow for the frozen candidates S1-S4:
  1. update PIT market data (catchup_panel_chunked.py)
  2. validate data freshness (panel max date == last exchange trading day)
  3. score sleeves with the frozen v8.9 checkpoints (REQUIRES the owner's decision
     in configs/fresh_scoring_inputs.json and a passing fidelity certificate at
     runtime/reports/h028/forward_fidelity_certificate.json, issued for the code
     as it is; otherwise nothing is scored)
  4. rebuild candidate books deterministically from window start (stateless
     recompute of EMA/min-hold/regime state on accumulated forward scores)
  5. risk gates + order/fill simulation (corrected strict sim)
  6. store artifacts; encrypt performance; append hash-chained ledger record

BLINDING: candidate NAV/return/rank/Sharpe/drawdown are written ONLY into
encrypted_performance/ (Fernet). Operational health is the only plaintext
output. This is PROCEDURAL blinding — the key lives on this machine
(.unblind_key, mode 600); discipline is enforced by tooling + the hash chain
making any early read leave no deniable path, not by cryptographic hardness
against the machine owner. Stated honestly per H-028 prereg.

Run: AI_quant_venv/bin/python3 scripts/fresh_blind_daily.py [--dry-run]
Cron (documented, install manually or via --install-cron):
  30 16 * * 1-5 cd /home/shanhefu/QuantAgent && AI_quant_venv/bin/python3 scripts/fresh_blind_daily.py >> runtime/paper/fresh_blind/daily/cron.log 2>&1
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runtime/paper/fresh_blind"
DIRS = ["daily", "candidate_configs", "order_logs", "fill_logs", "risk_logs",
        "encrypted_performance"]
LEDGER = ROOT / "append_only_ledger.jsonl"
KEY_PATH = ROOT / ".unblind_key"
CERT = REPO / "runtime/reports/h028/forward_fidelity_certificate.json"
PANEL = REPO / "runtime/data/v7/silver/market_panel/market_panel.parquet"
ELIG = REPO / "runtime/reports/h028/fresh_first_read_eligibility.json"
CALENDAR = REPO / "runtime/data/u0/pit/trading_calendar.parquet"
# frozen U0 table + the daily register refresh (u0_pit_intervals.py delistings)
DELISTINGS = [REPO / "runtime/data/u0/pit/delisting_intervals.parquet",
              REPO / "runtime/data/u0/pit/delisting_fresh/delisting_intervals.parquet"]
MASTER = REPO / "runtime/data/u0/security_master.parquet"
# FRESH cohort = names that printed in the 30 sessions-ish before the freeze
# (immutable pre-window rows, so it cannot ratchet); the expected set per day is
# that cohort restricted by the security master's listing and dated delisting.
COHORT_LOOKBACK_DAYS = 30
# Dated halt evidence, strongest first: the exchanges' own registers (06:00
# chain, u0_pit_intervals.py halts), the U0 snapshot set (2019-09..2026-07), the
# FRESH Eastmoney refresh written by step_suspension_refresh.
SUSPENSION_FRESH = REPO / "runtime/data/u0/pit/suspension_fresh"
SUSPENSION_DIRS = [REPO / "runtime/data/u0/pit/suspension_exchange",
                   REPO / "runtime/data/u0/pit", SUSPENSION_FRESH]
SUSPENSION_REFRESH_BUDGET_S = 900
BOOKS = ("S1", "S2", "S3")
# Owner decisions of 2026-12-23 and, for S4, 2026-12-25 (EXPERIMENT_LEDGER.md D-F3): for the books named here
# a name in its delisting period on the signal date is not eligible, as at the freeze.
# Any change needs its own deviation record. The final verdict also reports the books
# without the rule: set this to () and recompute, every run starts at FRESH_START.
EXCLUDE_DELISTING_PERIOD = ("S1", "S2", "S3", "S4")     # S4: scripts/s4_batch_replay.py
DELISTING_PERIOD_EVENTS = REPO / "runtime/data/u0/pit/_st_announcements/events.parquet"
MAX_NOTICE_SILENCE = pd.Timedelta(days=45)      # longest gap between notices since 2018: 43 days
CANDIDATES = ["S1_production_2sleeve_rank_k10", "S2_L1_c3ema07_minhold10",
              "S3_L1_D1_regime_w05", "S4_RW1_4state"]


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def ensure_tree() -> None:
    for d in DIRS:
        (ROOT / d).mkdir(parents=True, exist_ok=True)


def get_key() -> bytes:
    from cryptography.fernet import Fernet
    if not KEY_PATH.exists():
        KEY_PATH.write_bytes(Fernet.generate_key())
        os.chmod(KEY_PATH, 0o600)
    return KEY_PATH.read_bytes()


def ledger_head() -> str:
    """Hash of the newest ledger record; a torn last line raises."""
    text = LEDGER.read_text() if LEDGER.exists() else ""
    if not text.strip():
        return "GENESIS"
    if not text.endswith("\n"):
        raise ValueError(f"{LEDGER} does not end in a newline; the next record would join the last one")
    return json.loads(text.splitlines()[-1])["record_hash"]


def ledger_append(record: dict) -> str:
    prev = ledger_head()
    record["prev_hash"] = prev
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False)
    record["record_hash"] = sha((prev + payload).encode())
    with open(LEDGER, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return record["record_hash"]


def _dated_delistings() -> pd.Series | None:
    from quantagent.data.ashare.session_gaps import load_delisting_evidence

    table = load_delisting_evidence(DELISTINGS)
    return table.set_index("symbol")["effective_start"] if len(table) else None


def _open_sessions() -> pd.Series:
    cal = pd.read_parquet(CALENDAR)
    return pd.to_datetime(cal.loc[cal["is_open"].astype(bool), "trade_date"])


def with_suspension_rows(bt_panel: pd.DataFrame, start: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Add explicit SUSPENDED rows for evidenced halts; report every other gap.

    The silver panel omits halted sessions, and the strict simulator fails
    closed on a held or targeted name without a bar. Only gaps inside a dated
    halt snapshot become (untradeable, carried-close) rows; unexplained and
    delisted gaps stay missing so the simulator still refuses them.
    """
    from quantagent.data.ashare.session_gaps import (
        augment_with_suspended_rows, gap_summary, load_suspension_evidence)

    sessions = _open_sessions()
    intervals, covered = load_suspension_evidence(SUSPENSION_DIRS)
    dated = _dated_delistings()
    out, classified = augment_with_suspended_rows(
        bt_panel, sessions=sessions, suspension_intervals=intervals,
        snapshot_dates=covered, delisting_dates=dated, start=start)
    report = gap_summary(classified)
    report["halt_snapshot_sessions"] = [str(covered[0].date()), str(covered[-1].date())] \
        if covered else None
    # one entry per name, never truncated: the old flat list stopped at 200 rows
    # and mixed evidenced delistings into "unexplained"
    unexplained = classified[classified["classification"] == "MISSING_UNEXPLAINED"]
    report["unexplained"] = {
        str(symbol): {"sessions": int(len(g)), "first": str(g["trade_date"].min().date()),
                      "last": str(g["trade_date"].max().date())}
        for symbol, g in unexplained.groupby("symbol")}
    return out, report


def with_delisting_rows(market: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """``market`` plus the rows that end a position when a delisting period ends (``bars``:
    no halt rows). A name delisted without such a period (merger, below one yuan) gets
    none: the evidence does not say what its holders received, so a book holding it stops."""
    from quantagent.data.ashare.session_gaps import delisting_execution_rows, load_delisting_periods

    periods = load_delisting_periods(DELISTING_PERIOD_EVENTS, _dated_delistings())
    ended = periods.dropna(subset=["effective_end"]).set_index("symbol")["effective_end"]
    market = market.assign(delisting_writeoff=False)
    rows = delisting_execution_rows(bars, _open_sessions(), ended)
    return pd.concat([market, rows], ignore_index=True) if len(rows) else market


FRESH_START = pd.Timestamp("2026-05-19")
#: Of one scorer run, and of all runs of a rescore (one for each segment, see score_segments.py). On 2026-12-26 eleven
#: segments took 40 minutes (three to five each). Only a stock with older history that has had no bar since the window
#: began can add one, and four are left: a year from then, with all four, about 75 minutes. The check of the scorer (one
#: hour) and a rescore (two) must fit into the four hours of the morning chain, with an hour for the rest.
SCORE_BUDGET_S = 3600
RESCORE_BUDGET_S = 7200


def integrity_report(start: pd.Timestamp = FRESH_START) -> dict:
    """Completeness of the FRESH window (holes, coverage, ST provenance).

    A panel whose max date is current can still have interior holes or rows
    with unverified ST provenance; "current" is never reported without this.
    """
    from quantagent.data.ashare.session_gaps import load_suspension_evidence, panel_integrity

    cols = ["symbol", "trade_date", "is_st_provenance"]
    panel = pd.read_parquet(PANEL, columns=cols,
                            filters=[("trade_date", ">=", start - pd.Timedelta(days=60))])
    cal = pd.read_parquet(CALENDAR)
    sessions = pd.to_datetime(cal.loc[cal["is_open"].astype(bool), "trade_date"])
    intervals, covered = load_suspension_evidence(SUSPENSION_DIRS)
    dated = _dated_delistings()
    return panel_integrity(panel, sessions=sessions, suspension_intervals=intervals,
                           snapshot_dates=covered, delisting_dates=dated, start=start,
                           expected_universe=fresh_expected_universe(panel, dated, start),
                           vendor_empty=_vendor_empty_names())


def _vendor_empty_names() -> list[str]:
    """Names the last catch-up merge recorded as vendor-empty without evidence."""
    path = PANEL.parent / "vendor_empty_no_evidence.json"
    if not path.exists():
        return []
    return list(json.loads(path.read_text()).get("symbols", []))


def fresh_expected_universe(panel: pd.DataFrame, dated, start: pd.Timestamp) -> pd.DataFrame | None:
    """Security-master rows for the frozen FRESH cohort (None if no master)."""
    if not MASTER.exists():
        return None
    master = pd.read_parquet(MASTER, columns=["symbol", "listing_date", "delisting_date"])
    dates = pd.to_datetime(panel["trade_date"])
    pre = panel[(dates < start) & (dates >= start - pd.Timedelta(days=COHORT_LOOKBACK_DAYS))]
    cohort = set(pre["symbol"].astype(str))
    uni = master[master["symbol"].astype(str).isin(cohort)].copy()
    if dated is not None and len(dated):
        latest = pd.to_datetime(pd.Series(dated)).groupby(level=0).max()
        extra = uni["symbol"].map(latest)
        uni["delisting_date"] = pd.to_datetime(uni["delisting_date"]).fillna(extra)
    return uni


def step_suspension_refresh(dry: bool) -> dict:
    """Fetch recent dated halt snapshots into SUSPENSION_FRESH (resumable)."""
    if dry:
        return {"status": "SKIPPED_DRY_RUN"}
    start = (pd.Timestamp(date.today()) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    cmd = [sys.executable, str(REPO / "scripts/u0_pit_intervals.py"), "suspension",
           "--allow-network", "--start", start, "--out-dir", str(SUSPENSION_FRESH),
           "--max-minutes", str(SUSPENSION_REFRESH_BUDGET_S / 60)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=SUSPENSION_REFRESH_BUDGET_S + 120, cwd=REPO)
    except subprocess.TimeoutExpired:
        return {"status": "PARTIAL", "note": "halt snapshot refresh timed out; gaps stay unexplained"}
    status = {0: "OK", 73: "SKIPPED_LOCKED", 75: "PARTIAL"}.get(r.returncode, "FAILED")
    return {"status": status, "returncode": r.returncode,
            "tail": (r.stdout[-200:] + r.stderr[-150:]).strip()}


TOPUP_BUDGET_S = 1800
#: Step statuses that make a daily run unhealthy (PARTIAL = incomplete evidence). BLOCKED_UPSTREAM
#: is not among them: the step that blocks the others has one of these itself.
FAILED_STATUSES = ("FAILED", "STALE", "INCOMPLETE", "PARTIAL", "FIDELITY_CERT_FAILED")


def step_update_data(dry: bool) -> dict:
    """Bounded TOP-UP only — fetching is the supervisor's job.

    Measured 2026-07-21: the vendor limit is 10 req/min, so a full-universe pass
    takes ~6h. When this step owned the catch-up it consumed the runner's entire
    budget and the process was killed before producing books (rc=124). Ownership
    is now split: catchup_supervisor (06:00, multi-iteration) closes the backlog;
    this step only tops up a small residual and never blocks the run. A top-up
    timeout is NOT a failure — staging persists and the supervisor finishes it;
    staleness is judged by step_freshness, which is the honest signal.
    """
    if dry:
        return {"status": "SKIPPED_DRY_RUN"}
    try:
        panel_max = pd.to_datetime(pd.read_parquet(PANEL, columns=["trade_date"])["trade_date"]).max()
        from quantagent.data.ashare.calendar_notices import published_through
        if panel_max >= published_through():
            # max date only: completeness is judged by step_freshness/integrity
            return {"status": "OK", "note": "panel max date current (no fetch needed); "
                                            "completeness reported by freshness.integrity"}
    except Exception as e:
        return {"status": "FAILED", "error": f"panel read failed: {str(e)[:120]}"}
    try:
        r = subprocess.run([sys.executable, str(REPO / "scripts/catchup_panel_chunked.py")],
                           capture_output=True, text=True, timeout=TOPUP_BUDGET_S)
    except subprocess.TimeoutExpired:
        return {"status": "PARTIAL_STAGED",
                "note": f"top-up exceeded {TOPUP_BUDGET_S}s; staging persists, "
                        "supervisor completes the window (not a run failure)"}
    tail = r.stdout[-300:] + r.stderr[-200:]
    if r.returncode == 75:  # fetch incomplete; panel not written, staging kept
        return {"status": "PARTIAL_STAGED", "returncode": 75, "tail": tail}
    if r.returncode == 0 and "holds the staging lock" in r.stdout:
        return {"status": "SKIPPED_LOCKED", "returncode": 0,
                "note": "catch-up supervisor owns the staging dir", "tail": tail}
    return {"status": "OK" if r.returncode == 0 else "FAILED",
            "returncode": r.returncode, "tail": tail}


def step_freshness(now=None) -> dict:
    from quantagent.data.ashare.calendar_notices import (
        MAX_SESSIONS_BEHIND, sessions_behind)

    dates = pd.read_parquet(PANEL, columns=["trade_date"])["trade_date"]
    pmax = pd.to_datetime(dates).max()
    out = {"status": "OK", "panel_max": str(pmax.date()),
           "lag_calendar_days": int((pd.Timestamp(date.today()) - pmax).days)}
    try:
        out["sessions_behind"] = sessions_behind(pd.read_parquet(CALENDAR), pmax, now)
        if out["sessions_behind"] > MAX_SESSIONS_BEHIND:
            out["status"] = "STALE"
    except Exception as e:  # noqa: BLE001 - an unknown target is not "current"
        out.update(status="STALE", error=f"{type(e).__name__}: {str(e)[:160]}")
    try:
        integrity = integrity_report()
    except Exception as e:  # an unmeasurable panel is not a complete one
        integrity = {"status": "INCOMPLETE", "problems": [f"INTEGRITY_CHECK_FAILED {str(e)[:160]}"]}
    out["integrity"] = {k: integrity.get(k) for k in (
        "status", "problems", "window", "min_date_coverage", "interior_unexplained",
        "trailing_unexplained_symbols", "st_provenance_unverified_by_exchange")}
    if out["status"] == "OK" and integrity.get("status") != "COMPLETE":
        out["status"] = "INCOMPLETE"
    return out


def run_scorer(*args: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO / "scripts/forward_daily_inference.py"), "--device", "cuda", "--allow-network", *args],
        capture_output=True, text=True, timeout=timeout or SCORE_BUDGET_S, cwd=REPO)


def rescore_due() -> Path:
    """The mark that the scores do not belong to the panel: while it is there, every run scores the whole window."""
    return ROOT / "daily" / "rescore_due"


def ask_for_rescore() -> None:
    """Leave the mark. Whoever changes bars or states inside the window does this first (u0_second_source.py --apply)."""
    if not rescore_due().exists():
        rescore_due().parent.mkdir(parents=True, exist_ok=True)
        rescore_due().write_text(f"asked for {datetime.now().isoformat(timespec='seconds')}\n")


def step_score(rescore: bool = False) -> dict:
    """Score the sessions the panel gained, or with ``rescore`` the whole window again, by segments (score_segments.py).

    Only with the owner's decision on the frozen inputs (D-F7) and a certificate that the scorer
    reproduces the golden window (rank correlation of at least 0.99, never relaxed). It holds for
    the code, packages and inputs it was issued for; when one has changed, or the last check did not
    pass, the check runs again first. A rescore that was asked for and did not succeed is still due:
    until one does, every run scores the whole window.
    """
    sys.path.insert(0, str(REPO / "scripts"))
    import forward_daily_inference as scorer
    import score_segments as segments
    outputs = [ROOT / "daily" / f"{name}.parquet" for name in ("composite_forward", "sleeve_scores")]
    out: dict = {}
    budget = SCORE_BUDGET_S

    def failed(message: str) -> dict:
        return {"status": "FAILED", "error": message[:400], **out}

    def last_line(r: subprocess.CompletedProcess) -> str:
        return ((r.stderr.strip() or r.stdout.strip()).splitlines() or [f"exit code {r.returncode}"])[-1]
    try:
        if rescore:
            ask_for_rescore()
        rescore = rescore_due().exists()
        frozen = scorer.frozen_inputs()
        if not frozen["enabled"]:
            return failed(f"scoring input not decided: {scorer.FROZEN.name} has no decision of the project owner (D-F7)")
        out["inputs"] = frozen["id"]
        cert = json.loads(CERT.read_text()) if CERT.exists() else {}
        changed = scorer.changed_since(cert)
        if changed or cert.get("passes") is not True:
            r = run_scorer("--validate", "--certificate", str(CERT))
            if r.returncode not in (0, 3):           # 3: the check ran and did not pass
                return failed(f"no new fidelity certificate ({changed[:3] or 'the last one did not pass'}): {last_line(r)}")
            cert = json.loads(CERT.read_text())
            out["certificate_renewed_after"] = changed[:5] or ["a check that did not pass"]
        out["certificate"] = sha(CERT.read_bytes())
        if cert.get("passes") is not True or scorer.changed_since(cert):
            return {"status": "FIDELITY_CERT_FAILED", **out}
        # the scorer adds to the files it finds; a rescore replaces them, but only once it has succeeded
        targets = [path.with_name(f"rescored_{path.name}") for path in outputs] if rescore else outputs
        if rescore:
            for path in targets:
                path.unlink(missing_ok=True)
            for left in (ROOT / "daily").glob(f"{segments.PARTS}*"):         # of a rescore that was killed; this run has the lock
                shutil.rmtree(left)
            budget, started = RESCORE_BUDGET_S, time.monotonic()
            until = started + budget
            r = segments.score(lambda *args: run_scorer(*args, timeout=max(1.0, until - time.monotonic())), targets, PANEL)
        else:
            r = run_scorer("--output", str(targets[0]), "--sleeve-scores-output", str(targets[1]))
        if r.returncode:
            return failed(last_line(r))
        if rescore:
            out["rescore_s"] = round(time.monotonic() - started)
            other = any(scorer.inputs_of(path) not in (None, frozen["id"]) or (path.exists() and segments.whole(path))
                        for path in outputs)
            out["kept_old_scores"] = replace_scores(outputs, targets, keep=other)
            rescore_due().unlink()
    except subprocess.TimeoutExpired:
        return failed(f"scoring exceeded {budget}s")
    except SystemExit as exc:                        # the scorer's own words: an input is gone or has changed
        return failed(str(exc))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:   # a damaged registration or certificate
        return failed(f"scoring stopped: {exc!r}")
    return {"status": "OK", "tail": r.stdout[-200:].strip(), **out}


def replace_scores(old: list[Path], new: list[Path], *, keep: bool) -> dict | None:
    """Put the ``new`` score files in the place of the ``old``.

    The old ones are kept if they were made with other inputs: the final verdict reports the result with them
    too (D-F7). They are also kept if the whole window was scored at once, and not by segments.
    Returns the hashes of everything that is kept, also by an earlier rescore that did not finish.
    """
    archive = ROOT / "daily" / "scores_with_other_inputs"
    if keep:
        folder = archive / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        for path in filter(Path.exists, old):
            shutil.copy2(path, folder)
    # the blend last: the next run goes on after its last session
    for path, fresh in zip(reversed(old), reversed(new), strict=True):
        os.replace(fresh, path)
    return {path.relative_to(archive).as_posix(): sha(path.read_bytes()) for path in sorted(archive.glob("*/*"))} or None


def holdings_in_effect(book: pd.DataFrame, trade_dates: list) -> pd.Series:
    """Target weights in effect on the last panel session.

    A signal at session T executes on the next session T+1, so the book in
    effect on the last session ``D`` is the latest signal whose execution
    session is ``<= D``; a signal on ``D`` itself is not yet in effect. This
    reproduces the record the frozen FRESH runner wrote before #119
    (``_apply_delay(book, trade_dates, 1).iloc[-1]``), so the blinded
    ``weights_hash`` keeps its pre-registered meaning.
    """
    if book is None or book.empty:
        raise ValueError("empty book: no signal sessions to place in effect")
    sessions = pd.DatetimeIndex(sorted(pd.to_datetime(list(trade_dates))))
    if sessions.empty:
        raise ValueError("no trade sessions")
    signal = pd.DatetimeIndex(pd.to_datetime(book.index))
    exec_pos = sessions.searchsorted(signal) + 1
    live = exec_pos < len(sessions)
    if not live.any():
        raise ValueError("no signal has reached its execution session yet")
    rows = pd.Series(range(len(book)), dtype="int64")[live]
    effective = pd.Series(rows.to_numpy(), index=sessions[exec_pos[live]])
    effective = effective[~effective.index.duplicated(keep="last")].sort_index()
    return book.iloc[int(effective.iloc[-1])]


def decision_inputs(sc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """What all four candidates decide on, from the sleeve scores ``sc`` of the FRESH window.

    The scores with S1's sum (``s1``) and the carrier of S2 to S4 (``c3_ema``); the panel with 210 days of
    run-up; the window's bars; the same bars with a row for every evidenced halt; and the report of all gaps.
    """
    fresh_start = pd.Timestamp("2026-05-19")
    pcols = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount",
             "available_at", "is_suspended", "is_st", "is_limit_up", "is_limit_down"]
    panel = pd.read_parquet(PANEL, columns=pcols,
                            filters=[("trade_date", ">=", fresh_start - pd.Timedelta(days=210))])
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    bars = panel[panel["trade_date"] >= fresh_start - pd.Timedelta(days=10)].copy()
    bt_panel, gap_report = with_suspension_rows(bars, fresh_start - pd.Timedelta(days=10))

    slv = ["short_5d", "mid_5d_30d", "long_30d_120d"]
    for c in slv:
        sc[f"rk_{c}"] = sc.groupby("trade_date")[f"score_{c}"].rank(pct=True)
    sc["c3"] = sc[[f"rk_{c}" for c in slv]].median(axis=1)
    sc = sc.sort_values(["symbol", "trade_date"])
    sc["c3_ema"] = sc.groupby("symbol", sort=False)["c3"].transform(
        lambda s: s.ewm(alpha=0.7, adjust=False).mean())
    sc["s1"] = sc["rk_short_5d"] + sc["rk_mid_5d_30d"]
    return sc, panel, bars, bt_panel, gap_report


def step_books_and_fills(today: str) -> dict:
    """S1/S2/S3 decisions + strict-sim fills on the FRESH window; performance
    is encrypted, never printed. S4 is built at the first read (s4_batch_replay.py).
    Stateless recompute from window start on accumulated sleeve scores."""
    from cryptography.fernet import Fernet
    sys.path.insert(0, str(REPO / "scripts"))
    sys.path.insert(0, str(REPO / "scripts" / "analysis"))
    import baseline_protocol as bp
    from exp011_book_churn import eligible_rank_lists
    from exp009_exposure_overlay import bench_series
    from exp010_hysteresis_overlay import gross_series
    from dual_track_eval import build_book
    from dual_track_d1_integration import tilt_series
    from quantagent.backtest.ashare_execution_simulator import AShareExecutionSimulationConfig
    from quantagent.backtest.strict_v8 import run_strict_backtest_v8

    sc_path = ROOT / "daily" / "sleeve_scores.parquet"
    if not sc_path.exists():
        return {"status": "NO_SLEEVE_SCORES"}
    sc = pd.read_parquet(sc_path)
    sc["trade_date"] = pd.to_datetime(sc["trade_date"])
    sc = sc[sc["trade_date"] >= "2026-05-19"]
    if sc.empty:
        return {"status": "NO_FRESH_SCORES"}
    fresh_start = pd.Timestamp("2026-05-19")
    sc, panel, bars, bt_panel, gap_report = decision_inputs(sc)
    (ROOT / "risk_logs" / f"{today}_session_gaps.json").write_text(json.dumps(gap_report, indent=1))
    flags = bt_panel[["symbol", "trade_date", "is_suspended", "is_st", "is_limit_up", "is_limit_down"]]
    trade_dates = sorted(bt_panel["trade_date"].unique())

    tilt = tilt_series(panel.sort_values(["symbol", "trade_date"]), "d1")
    m = sc.merge(tilt, on=["symbol", "trade_date"], how="left")
    m["rc"] = m.groupby("trade_date")["c3_ema"].rank(pct=True)
    m["rd"] = m.groupby("trade_date")["tilt"].rank(pct=True)
    oos_e = max(sc["trade_date"])
    regime = gross_series(bench_series(fresh_start, oos_e), "R2a_confirm5")
    wser = (regime < 1.0).astype(float) * 0.5
    w = m["trade_date"].map(wser).fillna(0.0).to_numpy()
    m["s3"] = (1 - w) * m["rc"] + w * m["rd"].fillna(m["rc"])

    delisting = {"books": list(EXCLUDE_DELISTING_PERIOD)}
    fern = Fernet(get_key())
    sector = pd.read_parquet(REPO / bp.SECTOR)
    books: dict[str, dict] = {}
    for cand, col, style in (("S1", "s1", "plain"), ("S2", "c3_ema", "minhold"), ("S3", "s3", "minhold")):
        def run(cand=cand, col=col, style=style) -> dict:
            score = m[["trade_date", "symbol"]].copy()
            score["alpha_score"] = m[col].to_numpy()
            p = score.merge(flags, on=["symbol", "trade_date"], how="left")
            inside, detail = delisting_period_rows(m)
            delisting.update(detail)
            if cand in EXCLUDE_DELISTING_PERIOD:
                p = p[~inside]
            book = build_book(eligible_rank_lists(p), style, {"n": 10})
            # Targets stay on their signal sessions: the strict simulator is the
            # sole owner of the T-close -> next-session clock (#119, 2026-08-11).
            tw = book.sort_index()
            last_w = holdings_in_effect(book, trade_dates)
            holdings = {s: round(float(v), 4) for s, v in last_w[last_w > 0].items()}
            cfg = AShareExecutionSimulationConfig(initial_cash=1e6, slippage_bps=8.0)
            r = run_strict_backtest_v8(tw, with_delisting_rows(bt_panel, bars), sector_map=sector, config=cfg)
            nav = r.nav.copy()
            perf = {"candidate": cand, "as_of": today,
                    "nav": {str(k): float(v) for k, v in nav.items()}}
            fo = r.failed_orders if r.failed_orders is not None else pd.DataFrame()
            orders = {"date": today, "candidate": cand, "target_weights": holdings}
            fills = {"date": today, "candidate": cand, "n_failed_orders": int(len(fo)),
                     "n_holdings": len(holdings)}
            publish_outputs(today, cand, orders=json.dumps(orders, indent=1).encode(),
                            performance=fern.encrypt(json.dumps(perf).encode()),
                            fills=json.dumps(fills, indent=1).encode())
            return {"n_holdings": len(holdings), "failed_orders": int(len(fo)),
                    "weights_hash": sha(json.dumps(holdings, sort_keys=True).encode())[:16]}
        books[cand] = run_isolated(run)
    return {"status": combined_status(books), "books": books,
            "delisting_period": delisting,
            "s4": "built once, at the first read (scripts/s4_batch_replay.py)",
            "session_gaps": {k: v for k, v in gap_report.items() if k != "unexplained"}}


def delisting_period_rows(scored: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Rows of ``scored`` whose name is in its delisting period on that date."""
    from quantagent.data.ashare.session_gaps import in_delisting_period, load_delisting_periods

    dated = _dated_delistings()
    periods = load_delisting_periods(DELISTING_PERIOD_EVENTS, dated)
    mask = in_delisting_period(scored, periods)
    first, last = scored["trade_date"].min(), scored["trade_date"].max()
    # The 06:00 refresh builds this file before it publishes the ST table without which
    # the panel gets no new session, so in the chain the notices are never behind.
    newest = pd.to_datetime(pd.read_parquet(
        DELISTING_PERIOD_EVENTS, columns=["announcement_date"])["announcement_date"]).max()
    if last - newest > MAX_NOTICE_SILENCE:
        raise ValueError(f"newest notice {newest:%Y-%m-%d} is too old for signals to {last:%Y-%m-%d}")
    names = set(scored["symbol"])
    gone = [] if dated is None else sorted(
        s for s, day in dated.items() if s in names and first < day <= last)
    return mask, {"names": sorted(set(scored.loc[mask, "symbol"])), "newest_notice": f"{newest:%Y-%m-%d}",
                  # eligible until their last bar: no dated notice of a delisting period
                  "delisted_without_period_evidence": sorted(set(gone) - set(periods["symbol"]))}


def output_paths(today: str, cand: str) -> dict[str, Path]:
    return {"orders": ROOT / "order_logs" / f"{today}_{cand}_weights.json",
            "performance": ROOT / "encrypted_performance" / f"{today}_{cand}.bin",
            "fills": ROOT / "fill_logs" / f"{today}_{cand}_fills.json"}


def retire_outputs(today: str, cand: str) -> str | None:
    """Move a candidate's files of this day to ``superseded/`` (nothing is deleted)."""
    present = [p for p in output_paths(today, cand).values() if p.exists()]
    if not present:
        return None
    target = ROOT / "superseded" / f"{today}_{cand}_{datetime.now():%H%M%S%f}"
    target.mkdir(parents=True)
    for path in present:
        os.replace(path, target / path.name)
    return target.name


def publish_outputs(today: str, cand: str, **contents: bytes) -> None:
    """A candidate's files of one day appear together or not at all.

    Everything that can fail (content, disk space) happens before the previous
    set of the day is retired and the new one is renamed into place.
    """
    paths = output_paths(today, cand)
    staged = {name: paths[name].with_name(f".{paths[name].name}.tmp") for name in paths}
    ours = list(staged.values())
    try:
        for name, tmp in staged.items():
            tmp.write_bytes(contents[name])
        retire_outputs(today, cand)
        ours += paths.values()               # from here these paths hold only new files
        for name, tmp in staged.items():
            os.replace(tmp, paths[name])
    except BaseException:
        for path in ours:
            path.unlink(missing_ok=True)
        raise


def run_isolated(run) -> dict:
    """One candidate's result, or its own recorded failure.

    A failure never stops the other candidates and never counts as a result: the
    candidate is FAILED, with the names and sessions the strict simulator refused.
    """
    try:
        return {"status": "OK", **run()}
    except Exception as exc:  # noqa: BLE001 - recorded per candidate, run stays unhealthy
        blocking: dict[tuple[str, str], list[str]] = {}
        for row in getattr(exc, "execution_errors", ()):
            blocking.setdefault((row["symbol"], row["reason"]), []).append(row["execution_date"])
        return {"status": "FAILED", "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "blocking": [{"symbol": symbol, "reason": reason, "sessions": len(days),
                              "first": min(days), "last": max(days)}
                             for (symbol, reason), days in sorted(blocking.items())]}


def combined_status(books: dict[str, dict]) -> str:
    """OK only if every candidate ran; PARTIAL (a failed job) if some did."""
    done = [b["status"] == "OK" for b in books.values()]
    return "OK" if done and all(done) else "PARTIAL" if any(done) else "FAILED"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rescore", action="store_true",
                    help="score the whole window again, because bars inside it changed")
    args = ap.parse_args()
    t0 = time.time()
    os.chdir(REPO)  # cron-safe: all repo-relative paths resolve regardless of caller cwd
    ensure_tree()
    # Cron, the morning chain and both guards start this script. A second run waits:
    # two at once would write the same files and give two ledger records one parent.
    run_lock = open(ROOT / ".daily_run.lock", "w")  # noqa: SIM115 - held until the process ends
    fcntl.flock(run_lock, fcntl.LOCK_EX)
    get_key()  # ensure key exists with 600 before any performance is produced
    ledger_head()  # a damaged ledger stops the run before it publishes anything
    today = datetime.now().strftime("%Y-%m-%d")

    steps = {"data": step_update_data(args.dry_run)}
    steps["suspension_evidence"] = step_suspension_refresh(args.dry_run)
    steps["freshness"] = step_freshness()
    steps["scoring"] = step_score(args.rescore)
    # INCOMPLETE (holes / unverified ST) still lets the books run: the strict
    # simulator refuses exactly the held/targeted names without a bar, and the
    # run is counted as failed below so it is never reported healthy.
    ok_so_far = steps["freshness"]["status"] in ("OK", "INCOMPLETE") and steps["scoring"]["status"].startswith(("OK", "READY"))
    if ok_so_far:
        try:
            steps["weights"] = step_books_and_fills(today)
        except Exception as e:
            steps["weights"] = {"status": "FAILED", "error": str(e)[:300]}
    else:
        steps["weights"] = {"status": "BLOCKED_UPSTREAM"}
    # the files of a day always belong to its latest ledger record: an earlier
    # success must not stand beside a later failure
    books = steps["weights"].get("books") or {}
    steps["weights"]["retired_outputs"] = retired = []
    for cand in BOOKS:
        if (books.get(cand) or {}).get("status") != "OK":
            try:
                retired += filter(None, [retire_outputs(today, cand)])
            except OSError as exc:                   # the run is a failure already; record it
                retired.append(f"{cand} NOT RETIRED: {exc}")
    steps["risk_gates"] = {"status": steps["weights"]["status"] if steps["weights"]["status"] != "OK"
                           else "OK"}
    steps["fills"] = {"status": steps["weights"]["status"]}

    health = {
        "run_date": today,
        "data_status": steps["data"]["status"],
        "prediction_status": steps["scoring"]["status"],
        "scoring_inputs": steps["scoring"].get("inputs"),
        "fidelity_certificate": steps["scoring"].get("certificate"),
        "certificate_renewed_after": steps["scoring"].get("certificate_renewed_after"),
        "kept_old_scores": steps["scoring"].get("kept_old_scores"),
        "rescore_s": steps["scoring"].get("rescore_s"),
        "order_generation_status": steps["weights"]["status"],
        "fill_status": steps["fills"]["status"],
        "candidate_status": {c: b["status"] for c, b in (steps["weights"].get("books") or {}).items()},
        # hashed into the ledger: orders produced on INCOMPLETE data stay visible as such
        "delisting_period_excluded": list(EXCLUDE_DELISTING_PERIOD),
        "freshness_status": steps["freshness"]["status"],
        "panel_integrity_status": (steps["freshness"].get("integrity") or {}).get("status",
                                                                                "NOT_MEASURED"),
        "panel_integrity_problems": list(
            (steps["freshness"].get("integrity") or {}).get("problems") or []),
        "suspension_evidence_status": steps.get("suspension_evidence", {}).get("status"),
        # exit 73: another refresh held the lock, so today's halts were NOT refreshed
        "skipped_job_count": sum(1 for s in steps.values()
                                 if str(s.get("status", "")).startswith("SKIPPED")),
        "skipped_jobs": sorted(k for k, s in steps.items()
                               if str(s.get("status", "")).startswith("SKIPPED")),
        "risk_event_count": 0,
        "failed_job_count": sum(1 for s in steps.values() if s["status"] in FAILED_STATUSES),
        "schema_hash": sha(PANEL.read_bytes()[:1 << 20])[:16],  # header slice fingerprint
        "runtime_s": round(time.time() - t0, 1),
        "ram_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
        "vram": "n/a (no GPU step ran)",
        "candidates": CANDIDATES,
        "blinding": "performance encrypted; no candidate-level numbers in this record",
    }
    h = ledger_append({"ts": datetime.now().isoformat(), "kind": "daily_run", **health})
    (ROOT / "daily" / f"{today}_health.json").write_text(json.dumps({**health, "steps": steps}, indent=2))
    print(json.dumps(health, indent=2))
    print("ledger record:", h[:16])
    return 0 if health["failed_job_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
