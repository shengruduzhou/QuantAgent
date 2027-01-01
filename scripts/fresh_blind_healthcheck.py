#!/usr/bin/env python3
"""Blind forward-paper standing healthcheck (H-029 activation, continuous
monitoring mandate).

Runs after the daily blind run (cron 17:30 weekdays). Checks, in order:
  1. ledger hash chain VALID;
  2. a daily_run record exists for the last expected trading day;
  3. that record has failed_job_count == 0 and all step statuses OK;
  4. panel freshness (at most one published session missing) AND completeness of the FRESH
     window: per-date coverage, unexplained interior holes, names that stopped
     printing without a dated delisting, ST rows without dated provenance
     (fresh_blind_daily.integrity_report) -- "current" is not "complete";
  5. fidelity certificate still passes=true (never relaxed silently);
  6. every candidate's own status, the trading calendar's remaining horizon, and
     the age of the exchange halt / delisting evidence.

The result is written to ``health.json`` (schema: docs/OPERATIONS.md section 1),
one entry per check with its status, since-when and consecutive failing days.

Bounded auto-remediation (recorded, never silent):
  - if the ONLY failure is the data step's backlog timeout and the panel lag
    is <= 6 calendar days, run one standalone catch-up + one runner retry.
Any FAIL -> ALERT file (runtime/paper/fresh_blind/ALERT.txt) + nonzero exit; a
WARN is only in health.json and the log. A healthy check removes the ALERT file. All checks append to
healthcheck.log. NO candidate performance is read or printed here.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runtime/paper/fresh_blind"
LEDGER = ROOT / "append_only_ledger.jsonl"
ALERT = ROOT / "ALERT.txt"
LOG = ROOT / "healthcheck.log"
PANEL = REPO / "runtime/data/v7/silver/market_panel/market_panel.parquet"
PIT = REPO / "runtime/data/u0/pit"
HEALTH = ROOT / "health.json"
SCHEMA_VERSION = "fresh_health/1"
CALENDAR_WARN_DAYS, CALENDAR_FAIL_DAYS = 30, 10
#: a session this close that only the State Council notice supports is overdue
PROVISIONAL_WARN_DAYS = 10
EVIDENCE_WARN_DAYS, EVIDENCE_FAIL_DAYS = 4, 10
CERT = REPO / "runtime/reports/h028/forward_fidelity_certificate.json"

sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
from fresh_blind_status import first_read_refusals, read_ledger, verify_chain  # noqa: E402


def run_remediation(cmd: list[str], timeout_s: int, problems: list[str]) -> int | None:
    """Run one remediation call; a timeout is recorded as a problem, never raised."""
    try:
        return subprocess.run([sys.executable, *cmd], capture_output=True, text=True,
                              timeout=timeout_s).returncode
    except subprocess.TimeoutExpired:
        problems.append(f"AUTO_REMEDIATION_TIMEOUT {cmd[0]} after {timeout_s}s")
        return None


def panel_integrity_problems() -> tuple[list[str], dict]:
    try:
        from fresh_blind_daily import integrity_report
        report = integrity_report()
    except Exception as e:  # noqa: BLE001 - an unmeasurable panel is unhealthy
        return [f"PANEL_INTEGRITY_UNMEASURED {type(e).__name__}: {str(e)[:160]}"], {}
    return [f"PANEL_{p}" for p in report.get("problems", [])], report


def log(msg: str) -> None:
    with open(LOG, "a") as f:
        f.write(f"{datetime.now().isoformat()} {msg}\n")
    print(msg, flush=True)


def check(check_id: str, title: str, fail=(), warn=(), **evidence) -> dict:
    status = "FAIL" if fail else "WARN" if warn else "OK"
    return {"id": check_id, "title": title, "status": status, "detail": [*fail, *warn],
            "evidence": evidence}


def daily_records() -> list[dict]:
    """The last ``daily_run`` record of every run date, oldest first.

    A line that cannot be read is skipped here; ``verify_chain`` reports it.
    """
    last = {r["run_date"]: r for r in read_ledger(LEDGER)
            if r.get("kind") == "daily_run" and r.get("run_date")}
    return [last[day] for day in sorted(last)]


def run_failure(record: dict) -> str | None:
    if record.get("failed_job_count", 1) == 0:
        return None
    return (f"LAST_RUN_HAD_FAILURES ({record['run_date']}: data={record.get('data_status')} "
            f"pred={record.get('prediction_status')} orders={record.get('order_generation_status')})")


def ledger_streak(records: list[dict], failing) -> dict:
    """Since when, and for how many runs in a row, ``failing(record)`` holds."""
    streak = 0
    while streak < len(records) and failing(records[-1 - streak]):
        streak += 1
    return {"since": records[-streak]["run_date"], "consecutive_failures": streak} if streak else {}


def candidate_checks(records: list[dict]) -> list[dict]:
    """One check per candidate from the last run's own status record (no numbers)."""
    if not records:
        return []
    last = records[-1]
    statuses = last.get("candidate_status") or {}
    if not statuses and last.get("order_generation_status") != "OK":
        return [{**check("orders", "Order generation", [
            f"ORDERS_{last.get('order_generation_status')} (no per-candidate record)"]),
            **ledger_streak(records, lambda r: r.get("order_generation_status") != "OK")}]
    detail_path = ROOT / "daily" / f"{last['run_date']}_health.json"
    books = {}
    if detail_path.exists():
        books = json.loads(detail_path.read_text()).get("steps", {}).get("weights", {}).get("books", {})
    out = []
    for name, status in statuses.items():
        book = books.get(name, {})
        blocking = book.get("blocking") or []
        fail = [] if status == "OK" else [
            f"{b['symbol']} {b['reason']} {b['sessions']} sessions {b['first']}..{b['last']}"
            for b in blocking] or [str(book.get("error", status))]
        one = check(f"candidate_{name}", f"Candidate {name} orders and fills", fail,
                    blocking=blocking, run_date=last["run_date"])
        out.append({**one, **ledger_streak(
            records, lambda r, n=name: (r.get("candidate_status") or {}).get(
                n, r.get("order_generation_status")) != "OK")})
    return out


def freshness_check(pmax: pd.Timestamp, lag: int, now=None) -> dict:
    """Published sessions the panel lacks (rule: ``calendar_notices``)."""
    title, fail, behind = "Panel is current", [], None
    try:
        from quantagent.data.ashare.calendar_notices import (
            MAX_SESSIONS_BEHIND, last_published_session, sessions_behind)
        calendar = pd.read_parquet(PIT / "trading_calendar.parquet")
        target, behind = last_published_session(calendar, now), sessions_behind(calendar, pmax, now)
        if behind > MAX_SESSIONS_BEHIND:
            fail.append(f"PANEL_STALE max={pmax.date()} {behind} sessions behind {target.date()}")
    except Exception as e:  # noqa: BLE001 - an unknown target is not "current"
        fail.append(f"PANEL_FRESHNESS_UNKNOWN {type(e).__name__}: {str(e)[:160]}")
    return check("panel_freshness", title, fail, panel_max=str(pmax.date()), lag_days=lag,
                 sessions_behind=behind)


def calendar_check(today: date) -> tuple[dict, dict | None]:
    title = "Trading calendar horizon"
    try:
        from quantagent.data.ashare.calendar_notices import calendar_horizon
        table = pd.read_parquet(PIT / "trading_calendar.parquet")
        horizon = calendar_horizon(table, today)
    except Exception as e:  # noqa: BLE001 - no readable calendar stops every writer
        return check("trading_calendar", title, [f"CALENDAR_UNREADABLE {type(e).__name__}: {str(e)[:120]}"]), None
    left, fail, warn = horizon["days_remaining"], [], []
    try:
        manifest = json.loads((PIT / "trading_calendar_manifest.json").read_text())
    except (OSError, ValueError):
        manifest = {}
    if not manifest:         # then a conflict or a failed refresh would go unseen
        warn.append("CALENDAR_MANIFEST_MISSING: the last calendar refresh is unknown")
    if left < CALENDAR_WARN_DAYS:
        (fail if left < CALENDAR_FAIL_DAYS else warn).append(
            f"CALENDAR_EXPIRES {horizon['last_session']} ({left} days)")
    if manifest.get("conflict"):
        fail.append(f"CALENDAR_CONFLICT {str(manifest['conflict'])[:200]}")
    if manifest.get("vendor_error"):
        warn.append(f"CALENDAR_VENDOR_ERROR {manifest['vendor_error'][:120]}")
    if "quality_status" in table.columns:
        dates = pd.to_datetime(table["trade_date"])
        near = (dates >= pd.Timestamp(today)) & \
               (dates <= pd.Timestamp(today) + pd.Timedelta(days=PROVISIONAL_WARN_DAYS)) & \
            table["quality_status"].astype(str).str.startswith("PROVISIONAL")
        if near.any():
            warn.append(f"CALENDAR_PROVISIONAL from {dates[near].min().date()}: no exchange notice yet")
    deadline = {"id": "trading_calendar_expiry", "date": horizon["last_session"],
                "days_remaining": left, "action": "scripts/u0_pit_intervals.py calendar --allow-network"}
    return check("trading_calendar", title, fail, warn, **horizon), deadline


def evidence_check(today: date) -> dict:
    """How old the exchange registers behind SUSPENDED / DELISTED are."""
    fail, warn, ages = [], [], {}

    def judge(name: str, as_of: str | None) -> None:
        ages[name] = as_of
        if as_of is None:
            warn.append(f"EVIDENCE_NEVER_READ {name}")
            return
        age = (pd.Timestamp(today) - pd.Timestamp(as_of)).days
        if age > EVIDENCE_WARN_DAYS:
            (fail if age > EVIDENCE_FAIL_DAYS else warn).append(f"EVIDENCE_STALE {name} as of {as_of}")

    halts = PIT / "suspension_exchange/suspension_manifest.json"
    manifest = json.loads(halts.read_text()) if halts.exists() else {}
    last_read = manifest.get("last_read", {})
    warn += [f"EVIDENCE_READ_FAILED halts {e}" for e in manifest.get("errors", [])]
    for exchange in ("SSE", "SZSE"):
        judge(f"halts_{exchange}", last_read.get(exchange))
    gone = PIT / "delisting_fresh/delisting_manifest.json"
    manifest = json.loads(gone.read_text()) if gone.exists() else {}
    refused = manifest.get("refused")
    if refused:
        warn.append(f"EVIDENCE_REFUSED delistings {refused}")
    for source in manifest.get("unread", {}):
        warn.append(f"EVIDENCE_READ_FAILED delistings {'SSE' if source.endswith('sh_delist') else 'SZSE'}")
    # a refused refresh is newer than the table in force and says nothing about its age
    accepted = manifest.get("accepted_at") or (None if refused else manifest.get("generated"))
    judge("delistings", accepted and str(accepted)[:10])
    return check("exchange_evidence", "Exchange halt and delisting registers", fail, warn, as_of=ages)


def st_register_check(now=None) -> dict:
    """Is the Shenzhen ST register being read, or is a backup (ENG_ST33, ENG_ST36) in use?

    A row at or before the last read must have been compared; later rows belong to the
    present interruption and must be the ones the table in force holds.
    """
    title, fail, warn, facts = "Shenzhen ST register", [], [], {}
    try:
        from quantagent.data.ashare import st_sz_backup as rule, st_two_lists
        from quantagent.data.ashare.calendar_notices import sessions_behind
        from quantagent.data.ashare.st_announcements import Calendar

        def record(path: Path) -> dict:
            return json.loads(path.read_text()) if path.exists() else {}
        manifest = json.loads((PIT / "st_manifest_v2.json").read_text())
        status = record(PIT / "_st_sz_backup/status.json")
        book = PIT / "_st_sz_backup/journal.parquet"
        journal = pd.read_parquet(book) if book.exists() else pd.DataFrame()
        pending, wrong = rule.with_status(journal, rule.UNCOMPARED), rule.wrong_rows(journal)
        calendar = pd.read_parquet(PIT / "trading_calendar.parquet")
        read, late, present = manifest["szse_register_as_of"], pending, pending
        behind = sessions_behind(calendar, read, now)

        def switched_on(name: str, registration: str) -> bool:
            record(REPO / "configs" / name)                       # an unreadable switch is told, not taken for off
            return bool(rule.decision_in(REPO / "configs" / name, registration))
        two_lists = switched_on("st_two_lists.json", st_two_lists.REGISTRATION)
        enabled = not two_lists and switched_on("st_sz_backup.json", rule.REGISTRATION)
        if len(pending) or (behind and enabled):
            # the rows in force follow the register of their table, which need not be the newest stored
            newest = manifest["szse_register"] if manifest.get("sz_backup") else max(
                (PIT / "_st_announcements").glob("szse_register_*.parquet"))
            newest = pd.read_parquet(newest, columns=["retrieved_at"])["retrieved_at"].iloc[0]
            days = Calendar.from_dates(calendar.loc[calendar["is_open"].astype(bool), "trade_date"])
            settled = rule.settled_session(newest, days)
        if len(pending):
            late, present = (pending[pending["trade_date"].le(settled)], pending[pending["trade_date"].gt(settled)])
        facts = {"last_read": read, "limit": None if two_lists else rule.MAX_SESSIONS,
                 "backup_sessions": sorted(str(d.date()) for d in present["trade_date"].unique())
                 if len(present) else [], "uncompared_rows": len(late), "wrong_rows": len(wrong)}
        if behind:
            # read on a morning without cninfo (ENG_ST36 §3.3): stored, but the table in force is older
            alone = max((p.stem[-8:] for p in (PIT / "_st_announcements/szse_without_cninfo").glob(
                "szse_register_*.parquet")), default="")
            facts["read_without_cninfo"] = str(pd.Timestamp(alone).date()) if alone > read.replace("-", "") else None
            warn.append(f"SZSE_REGISTER_ALONE {facts['read_without_cninfo']} table {read}"
                        if facts["read_without_cninfo"] else f"SZSE_REGISTER_NOT_READ since {read}")
            if enabled and not len(rule.wrong_rows(journal, rule.REGISTRATION)):
                usable = days.sessions[days.sessions > settled][:rule.MAX_SESSIONS]
                facts["backup_ends"] = str(min(usable[-1], rule.LAST_SESSION).date())
        if two_lists and (behind or len(present)):
            facts["backup_ends"] = str(st_two_lists.LAST_SESSION.date())
        if len(late):
            fail.append(f"ST_BACKUP_NOT_COMPARED {len(late)} rows up to {late['trade_date'].max().date()}, "
                        "which the last register read settles")
        used = manifest.get("sz_backup")
        if used and used["rows"] != len(present):
            fail.append(f"ST_BACKUP_JOURNAL holds {len(present)} of the {used['rows']} rows in force")
        if used and used.get("registration") == "ENG_ST36":
            warn.append(f"ST_TWO_LISTS_IN_USE {len(facts['backup_sessions'])} sessions")
        elif used:
            warn.append(f"ST_BACKUP_IN_USE {len(facts['backup_sessions'])} of {rule.MAX_SESSIONS} sessions")
        elif len(present):
            fail.append(f"ST_BACKUP_NOT_IN_FORCE {len(present)} published rows, withdrawn and not yet compared")
        if status.get("state") in ("REFUSED", "READ_INCOMPLETE") and \
                pd.Timestamp(status["at"]) > pd.Timestamp(manifest["generated"]):
            fail += [f"ST_BACKUP_{status['state']} {r}" for r in status["reasons"][:3]]
        held = rule.uncorrected(PANEL, wrong)
        fail += [f"ST_BACKUP_WRONG_ROW {r.symbol} {r.trade_date.date()} still in the panel"
                 for r in held.head(5).itertuples()]
        on = "ENG_ST36" if two_lists else rule.REGISTRATION if enabled else None
        ended = len(rule.wrong_rows(journal, on)) or (PIT / f"_st_sz_backup/ended_{on}.json").exists()
        if on and ended and not len(held):
            warn.append(f"ST_BACKUP_ENDED {on}: a new registration is needed")
    except Exception as e:  # noqa: BLE001 - an unreadable record is not a healthy register
        fail.append(f"ST_REGISTER_UNKNOWN {type(e).__name__}: {str(e)[:160]}")
    return check("st_register", title, fail, warn, **facts)


def eod_snapshot_check(now=None) -> dict:
    """The closing snapshot of the last five sessions; a missed evening cannot be captured later."""
    title, root = "Whole-market closing snapshot captured", PIT.parent / "eod_snapshots"
    try:
        from quantagent.data.ashare.calendar_notices import require_covers
        now = (pd.Timestamp.now(tz="Asia/Shanghai") if now is None else pd.Timestamp(now)).tz_localize(None)
        opened = require_covers(pd.read_parquet(PIT / "trading_calendar.parquet"), now)
        # the first of the two evening runs starts 16:40 CST and is killed after 15 minutes
        due = [f"{d.date()}" for d in opened if d + pd.Timedelta(hours=17) <= now][-5:]
        have = {p.parent.name for p in (root / "published").glob("20*/manifest.json")}
        missing = [d for d in due if d not in have and d >= min(have, default=due[-1])]
        warn = []
        for day in missing:
            refused = sorted((root / "refused").glob(f"{day}_*.json"))
            why = json.loads(refused[-1].read_text())["reasons"] if refused else ["no run left a record"]
            warn.append(f"EOD_SNAPSHOT_MISSING {day}: {'; '.join(why)[:200]}")
    except Exception as e:  # noqa: BLE001 - unmeasured is not captured
        return check("eod_snapshot", title, warn=[f"EOD_SNAPSHOT_UNKNOWN {type(e).__name__}: {str(e)[:160]}"])
    return check("eod_snapshot", title, warn=warn, last_published=max(have, default=None), missing=missing)


def collect(today: date) -> tuple[list[dict], list[dict], dict]:
    ok, n = verify_chain()
    checks = [check("ledger_chain", "Ledger hash chain",
                    [] if ok else [f"LEDGER_CHAIN_BROKEN at record {n}"], records=n)]
    records = daily_records()
    rec = records[-1] if records else None
    fail = []
    if rec is None:
        fail.append("NO_DAILY_RECORDS")
    else:
        rec_age = (pd.Timestamp(today) - pd.Timestamp(rec["run_date"])).days
        if today.weekday() < 5 and rec_age > 1:
            fail.append(f"STALE_DAILY_RECORD last={rec['run_date']} age={rec_age}d")
    checks.append(check("daily_run_recent", "Daily run happened", fail,
                        last_run=rec and rec["run_date"]))
    failure = run_failure(rec) if rec else None
    checks.append({**check("daily_run", "Daily run without failed steps", [failure] if failure else []),
                   **ledger_streak(records, run_failure)})
    checks += candidate_checks(records)
    pmax = pd.to_datetime(pd.read_parquet(PANEL, columns=["trade_date"])["trade_date"]).max()
    lag = (pd.Timestamp(today) - pmax).days
    checks.append(freshness_check(pmax, lag))
    integrity_problems, integrity = panel_integrity_problems()
    checks.append(check("panel_integrity", "FRESH window is complete", integrity_problems,
                        window=integrity.get("window"),
                        min_date_coverage=integrity.get("min_date_coverage"),
                        interior_unexplained=integrity.get("interior_unexplained")))
    cert_ok = CERT.exists() and json.loads(CERT.read_text()).get("passes") is True
    checks.append(check("fidelity_certificate", "Scoring fidelity certificate",
                        [] if cert_ok else ["FIDELITY_CERT_MISSING_OR_FAILING"]))
    calendar, deadline = calendar_check(today)
    register = st_register_check()
    checks += [calendar, evidence_check(today), register, eod_snapshot_check()]
    deadlines = [deadline] if deadline else []
    if register["evidence"].get("backup_ends"):
        deadlines.append({"id": "st_backup_ends", "date": register["evidence"]["backup_ends"],
                          "action": "have the Shenzhen ST register read again, or ask the owner"})
    try:
        refusals = first_read_refusals(str(today))
    except Exception as e:  # noqa: BLE001 - unknown is not "nothing forbids it"
        log(f"the refusals of the first read are unknown: {type(e).__name__}: {str(e)[:160]}")
        refusals = None
    facts = {"chain_ok": ok, "chain_records": n, "record": rec, "lag": lag, "cert_ok": cert_ok,
             "first_read_refusals": refusals}
    return checks, deadlines, facts


def with_history(checks: list[dict], previous: dict, today: date) -> list[dict]:
    """Fill ``since`` / ``consecutive_failures`` the ledger did not provide.

    Counted in days on which the healthcheck ran, so two runs on one day count
    once; a check that failed before its first record starts at that record.
    """
    before = {c["id"]: c for c in previous.get("checks", [])}
    same_day = str(previous.get("generated_at", ""))[:10] == str(today)
    for one in checks:
        old = before.get(one["id"], {})
        if one["status"] == "OK":
            one.update(since=old["since"] if old.get("status") == "OK" else str(today),
                       consecutive_failures=0)
        elif "since" not in one:
            again = old.get("status") in ("WARN", "FAIL")
            one["since"] = old["since"] if again else str(today)
            one["consecutive_failures"] = old["consecutive_failures"] + (not same_day) if again else 1
    return checks


def write_health(checks: list[dict], deadlines: list[dict], now: datetime,
                 first_read: list[str] | None = None) -> dict:
    try:
        previous = json.loads(HEALTH.read_text()) if HEALTH.exists() else {}
    except ValueError:
        previous = {}
    statuses = {c["status"] for c in checks}
    overall = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "OK"
    following = pd.Timestamp(now.date()) + pd.offsets.BDay(1) + pd.Timedelta(hours=19)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now.astimezone().isoformat(timespec="seconds"),
        # a reader must treat an older file as "healthcheck itself did not run"
        "stale_after": following.to_pydatetime().astimezone().isoformat(timespec="seconds"),
        "overall": overall,
        "last_without_failures": previous.get("last_without_failures") if overall == "FAIL"
        else str(now.date()),
        "checks": with_history(checks, previous, now.date()),
        "deadlines": deadlines,
        # what still forbids the first read of the blinded test; null = could not be worked out
        "first_read_refusals": first_read,
        "blinding": "operational status only; no candidate performance",
    }
    tmp = HEALTH.with_name(f".{HEALTH.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    os.replace(tmp, HEALTH)
    return payload


def main() -> int:
    os.chdir(REPO)
    now = datetime.now()
    try:
        checks, deadlines, facts = collect(now.date())
        failing = [c["id"] for c in checks if c["status"] == "FAIL"]
        # bounded auto-remediation: data backlog only, and only once per invocation
        rec = facts["record"]
        data_timeout = bool(rec) and str(rec.get("data_status", "")).startswith("FAILED") \
            and "TIMEOUT" in json.dumps(rec)
        if failing and data_timeout and facts["lag"] <= 6 and facts["cert_ok"] and facts["chain_ok"]:
            log(f"AUTO_REMEDIATION: standalone catch-up (lag {facts['lag']}d) + runner retry")
            timeouts: list[str] = []
            # the guarded writer: calendar expiry + per-session window coverage
            rc1 = run_remediation(["scripts/catchup_panel_chunked.py"], 7200, timeouts)
            rc2 = run_remediation(["scripts/fresh_blind_daily.py"], 10800, timeouts)
            log(f"AUTO_REMEDIATION result: catch-up rc={rc1} runner rc={rc2}")
            checks, deadlines, facts = collect(now.date())
            checks.append(check("auto_remediation", "Automatic data backlog repair", timeouts))
    except Exception as e:  # noqa: BLE001 - a crashed healthcheck must not look like the last good one
        checks, deadlines = [check("healthcheck", "Healthcheck itself", [
            f"HEALTHCHECK_CRASHED {type(e).__name__}: {str(e)[:200]}"])], []
        facts = {"chain_records": None}
    payload = write_health(checks, deadlines, now, facts.get("first_read_refusals"))
    problems = [d for c in checks if c["status"] == "FAIL" for d in c["detail"]]
    warnings = [d for c in checks if c["status"] == "WARN" for d in c["detail"]]
    if warnings:
        log("WARNINGS: " + "; ".join(warnings))
    if problems:
        ALERT.write_text(f"{datetime.now().isoformat()}\n" + "\n".join(problems) + "\n")
        log("UNHEALTHY: " + "; ".join(problems))
        return 1
    if ALERT.exists():
        ALERT.unlink()
    log(f"HEALTHY ({len(payload['checks'])} checks, chain {facts['chain_records']} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
