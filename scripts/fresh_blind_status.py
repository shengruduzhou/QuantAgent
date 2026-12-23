#!/usr/bin/env python3
"""H-028 Track D: blinded status reader.

Shows ONLY operational health from the append-only ledger. It has no code that
decrypts or displays a candidate's performance. With
--i-am-the-preregistered-first-read it says whether the registered conditions it
can measure hold: the first eligible date, an intact ledger, a complete panel.
Nothing here or elsewhere records a read of the key or the encrypted files; the
reader has to register the first read in the experiment ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runtime/paper/fresh_blind"
LEDGER = ROOT / "append_only_ledger.jsonl"
ELIG = REPO / "runtime/reports/h028/fresh_first_read_eligibility.json"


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
    """Registered conditions for the first read that do not hold, as far as they are measured."""
    first = json.loads(ELIG.read_text()).get("first_eligible_unblinding_date") if ELIG.exists() else None
    runs = [r for r in read_ledger() if r.get("kind") == "daily_run"]
    panel = runs[-1].get("panel_integrity_status") if runs else None
    out = [] if first and today >= first else [f"first eligible date is {first or 'unknown'}"]
    out += [] if verify_chain()[0] else ["the ledger chain is broken"]
    return out + ([] if panel == "OK" else [f"panel integrity of the last run is {panel or 'unknown'}"])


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
