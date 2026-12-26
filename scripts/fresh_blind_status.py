#!/usr/bin/env python3
"""H-028 Track D: blinded status reader.

Shows ONLY operational health from the append-only ledger. It has no code that
decrypts or displays a candidate's performance. With
--i-am-the-preregistered-first-read it says why the first read is not allowed
today (``first_read_refusals``). Nothing here or elsewhere records a read of the
key or the encrypted files; the reader has to register the first read in the
experiment ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runtime/paper/fresh_blind"
LEDGER = ROOT / "append_only_ledger.jsonl"
ELIG = REPO / "runtime/reports/h028/fresh_first_read_eligibility.json"
PANEL = REPO / "runtime/data/v7/silver/market_panel/market_panel.parquet"
ACCESS_LOG = REPO / "runtime/state/holdout_access_log.jsonl"
S4_CERT = REPO / "runtime/reports/h030/s4_readiness_certificate.json"
MANIFEST = REPO / "runtime/reports/h028/frozen_candidate_manifest.json"
PREREG = REPO / "configs/preregistered_evals.json"
SCORES = [ROOT / "daily" / f"{name}.parquet" for name in ("composite_forward", "sleeve_scores")]
ST_BACKUP = REPO / "runtime/data/u0/pit/_st_sz_backup/journal.parquet"
#: First blinded session. A constant, because the guard in configs/quarantined_windows.json
#: is lifted for the read itself.
FRESH_START = "2026-05-19"
FIRST_READ = "2026-11-11"       # registered on 2026-07-13; a recomputed date may only be later
S4_CUTOFFS = 26                 # refit dates in the frozen EXP-023 trace
#: What S4's learner logs before it reads the period (s4_batch_replay.py --first-read).
S4_READ = "registered first read: S4 learns its weights"


def read_ledger(path: Path | None = None) -> list[dict]:
    """Every line in order. One that holds no record (torn by a kill or a full disk)
    has the kind ``unreadable_ledger_line``: it may have been anything."""
    path = path or LEDGER
    text = path.read_text(errors="replace").strip() if path.exists() else ""
    out = []
    for line in text.split("\n") if text else []:
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        out.append(record if isinstance(record, dict) else {"kind": "unreadable_ledger_line"})
    return out


def verify_chain(path: Path | None = None) -> tuple[bool, int]:
    """(is every record intact and linked to the one before, how many are)."""
    prev, records = "GENESIS", read_ledger(path)
    for n, record in enumerate(records):
        claimed = record.pop("record_hash", None)
        payload = json.dumps(record, sort_keys=True, ensure_ascii=False)
        if record.get("prev_hash") != prev or hashlib.sha256((prev + payload).encode()).hexdigest() != claimed:
            return False, n
        prev = claimed
    return True, len(records)


def _json(path: Path) -> dict:
    """The JSON object in ``path``, or an empty one if there is none to read."""
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def s4_learned(record: dict) -> bool:
    """Whether S4's learner left this record. That is a part of the registered read, not an access before it; the
    program itself allows it once. The reason alone proves nothing: ``--allow-quarantined`` takes any text."""
    program, window = record.get("argv"), record.get("requested_window")
    return (record.get("reason") == S4_READ and isinstance(window, list) and window[:1] == ["2025-09-01"]
            and isinstance(program, list) and Path(str(next(iter(program), ""))).name == "s4_batch_replay.py")


def _may_touch_fresh(record: dict) -> bool:
    """Whether a logged evaluation reached the blinded period; without a readable end it may have."""
    import pandas as pd

    days = record.get("requested_window") or re.findall(r"\d{4}-\d\d-\d\d", str(record.get("window_touched")))
    try:
        return len(days) < 2 or not all(pd.Timestamp(day) < pd.Timestamp(FRESH_START) for day in days)
    except (TypeError, ValueError):
        return True


def _uncompared_backup_rows() -> int:
    """Rows of the Shenzhen ST backup that the exchange's register has not confirmed or refuted."""
    if not ST_BACKUP.exists():
        return 0
    import pandas as pd

    from quantagent.data.ashare import st_sz_backup as rule

    return len(rule.with_status(pd.read_parquet(ST_BACKUP), rule.UNCOMPARED))


def _state_of_scores() -> tuple[int | None, bool]:
    """How many sessions have no scores made by segments (None: it cannot be told), and whether a rescore is due."""
    from fresh_blind_daily import rescore_due
    from score_segments import not_by_segments

    return not_by_segments(SCORES, PANEL), rescore_due().exists()


def first_read_refusals(today: str) -> list[str]:
    """Registered conditions that do not hold, or that no file shows to hold.

    From configs/preregistered_evals.json: the date, 120 sessions in the panel,
    decisions of all candidates, frozen predictions unchanged, no earlier access;
    from configs/quarantined_windows.json: the panel rebuilt and checked; from D-F6: no
    row of the ST backup left to compare; from the ledger entry on the stocks of a score:
    every session scored by segments (score_segments.py), and no rescore still due. Each daily
    run rebuilds the decisions of S1 to S3 from the first day, so the last run stands
    for all dates. S4 is replayed in one batch at the first read (H-030 Track F2), so
    its certificate must be as recent as that run.
    """
    import pandas as pd

    needed = _json(PREREG)["first_read_eligibility"]["min_fresh_trading_days"]
    first = _json(ELIG).get("first_eligible_unblinding_date")
    days = pd.read_parquet(PANEL, columns=["trade_date"])["trade_date"] if PANEL.exists() else pd.Series(dtype=object)
    sessions = days[pd.to_datetime(days) >= FRESH_START].nunique()
    records = read_ledger()
    runs = [r for r in records if r.get("kind") == "daily_run"]
    last = runs[-1] if runs else {}
    ran = str(last.get("run_date") or "never")
    age = pd.Timestamp(today) - pd.to_datetime(ran, errors="coerce")
    status = last.get("candidate_status") or {}
    undecided = [book for book in ("S1", "S2", "S3") if status.get(book) != "OK"]
    replay = _json(S4_CERT)
    try:
        sleeves = _json(MANIFEST)["shared_prediction_source"]["sleeves"].values()
        changed = [s["path"] for s in sleeves if _sha256(REPO / s["path"]) != s["sha256"]]
    except (AttributeError, KeyError, TypeError):
        sleeves, changed = (), []
    backup = _uncompared_backup_rows()
    whole, due = _state_of_scores()
    looked = sum(_may_touch_fresh(r) for r in read_ledger(ACCESS_LOG)
                 if not s4_learned(r)) if ACCESS_LOG.exists() else "unknown"
    holds = {
        f"the first eligible date is {first or 'unknown'}": isinstance(first, str) and FIRST_READ <= first <= today,
        f"the panel holds {sessions} of {needed} sessions since {FRESH_START}": sessions >= needed,
        f"the panel integrity of the last run is {last.get('panel_integrity_status')}":
            last.get("panel_integrity_status") == "COMPLETE",
        f"no decisions of {', '.join(undecided)} in the last run": not undecided,
        f"the last run was {ran}": pd.Timedelta(0) <= age <= pd.Timedelta(days=4),
        "S4 was not replayed since the last run (scripts/s4_batch_replay.py)":
            replay.get("refit_cutoffs_replayed") == S4_CUTOFFS
            and str(replay.get("generated") or "") >= str(last.get("ts") or "never"),
        f"S4 cannot be replayed: {'; '.join(replay.get('not_ready_because') or ['no certificate'])}":
            replay.get("decision") == "S4_BATCH_REPLAY_READY",
        "the replay of S4 does not exclude stocks in their delisting period (D-F3)":
            replay.get("excludes_delisting_period") is True,
        f"frozen predictions missing or changed: {', '.join(changed) or 'no manifest'}": bool(sleeves) and not changed,
        f"{'unknown' if whole is None else whole} sessions have no scores made by segments": whole == 0,
        "a rescore of the whole window is due: the scores may not belong to the panel": not due,
        "the ledger chain is broken": verify_chain()[0],
        f"{len(records) - len(runs)} ledger records are not daily runs: the results may have been read":
            len(records) == len(runs),
        f"logged evaluations that may touch the period: {looked}": looked == 0,
        f"{backup} rows of the Shenzhen ST backup are not compared with the register (D-F6)": backup == 0,
    }
    return [reason for reason, ok in holds.items() if not ok]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--i-am-the-preregistered-first-read", action="store_true")
    args = ap.parse_args()
    ok, n = verify_chain()
    print(f"ledger: {n} records, chain {'VALID' if ok else 'BROKEN'}")
    for rec in read_ledger()[-3:]:
        print(" ", rec.get("run_date"), rec.get("data_status"),
              rec.get("prediction_status"), "failed:", rec.get("failed_job_count"))
    if not args.i_am_the_preregistered_first_read:
        print("performance: [BLINDED]")
        return 0
    refusals = first_read_refusals(date.today().isoformat())
    if refusals:
        print("REFUSED: " + "; ".join(refusals) + ". Reading now is a protocol violation.")
        return 2
    print("the measured conditions hold; check the others in configs/preregistered_evals.json "
          "(first_read_eligibility, read_protocol) and register the read before it happens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
