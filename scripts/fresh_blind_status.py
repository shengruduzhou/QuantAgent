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


def first_read_refusals(today: str) -> list[str]:
    """Registered conditions that do not hold, or that no file shows to hold.

    From configs/preregistered_evals.json (date, 120 sessions in the panel, decisions
    of all candidates, no earlier access) and configs/quarantined_windows.json (panel
    rebuilt and checked). Each daily run rebuilds the decisions of S1 to S3 from the
    first day, so the last run stands for all dates. S4 is replayed in one batch at
    the first read (H-030 Track F2); its certificate must say that this works.
    """
    import pandas as pd

    needed = json.loads((REPO / "configs/preregistered_evals.json").read_text())[
        "first_read_eligibility"]["min_fresh_trading_days"]
    start = max(w["start"] for w in json.loads(
        (REPO / "configs/quarantined_windows.json").read_text())["windows"])
    try:
        first = json.loads(ELIG.read_text())["first_eligible_unblinding_date"]
    except (OSError, ValueError, KeyError):
        first = None
    days = pd.read_parquet(PANEL, columns=["trade_date"])["trade_date"] if PANEL.exists() else pd.Series(dtype=object)
    sessions = days[pd.to_datetime(days) >= start].nunique()
    records = read_ledger()
    runs = [r for r in records if r.get("kind") == "daily_run"]
    last = runs[-1] if runs else {}
    ran = last.get("run_date") or "never"
    status = last.get("candidate_status") or {}
    try:
        replay = json.loads(S4_CERT.read_text())["decision"] == "S4_BATCH_REPLAY_READY"
    except (OSError, ValueError, KeyError):
        replay = False
    undecided = [c for c in last.get("candidates") or ["any candidate"]
                 if status.get(c) != "OK" and not (replay and c == "S4_RW1_4state")]
    windows = [re.findall(r"\d{4}-\d\d-\d\d", str(r.get("requested_window") or r.get("window_touched")))
               for r in read_ledger(ACCESS_LOG)]
    looked = sum(not w or max(w) >= start for w in windows)
    holds = {
        f"the first eligible date is {first or 'unknown'}": bool(first) and today >= first,
        f"the panel holds {sessions} of {needed} sessions since {start}": sessions >= needed,
        f"the panel integrity of the last run is {last.get('panel_integrity_status')}":
            last.get("panel_integrity_status") == "OK",
        f"no decisions of {', '.join(undecided)} (S1 to S3: last run; S4: replay certificate)": not undecided,
        f"the last run was {ran}": bool(runs) and pd.Timestamp(today) - pd.Timestamp(ran) <= pd.Timedelta(days=4),
        "the ledger chain is broken": verify_chain()[0],
        f"{len(records) - len(runs)} ledger records are not daily runs: the results may have been read":
            len(records) == len(runs),
        f"{looked} logged evaluations touch the period": not looked,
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
