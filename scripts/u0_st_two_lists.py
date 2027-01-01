#!/usr/bin/env python3
"""ST rows from the two name lists of a session while the registers cannot be read (ENG_ST36).

  enabled   exit 0 if configs/st_two_lists.json turns the rule on, else 1
  publish   the 06:00 job's refresh was refused or not answered: add the rows of the sessions
            after the last complete read to its table, or leave that table in force (exit 3)
  replay    the registration's test on stored files, once; refuses while it is a draft

No command asks any site. The journal, the restoring of the table before each refresh, the
comparison once the registers answer and the correction of the price table are those of
u0_st_sz_backup.py. Rules: docs/research/preregistrations/ENG_ST36_preregistration.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import u0_eod_snapshot as eod  # noqa: E402
import u0_st_forward as st31  # noqa: E402
import u0_st_sz_backup as daily  # noqa: E402
from quantagent.data.ashare import st_sz_backup as backup  # noqa: E402
from quantagent.data.ashare import st_two_lists as rule  # noqa: E402

CONFIG = REPO / "configs/st_two_lists.json"
PREREG = REPO / "docs/research/preregistrations/ENG_ST36_preregistration.md"
ENDPOINT = f"{eod.eod.ENDPOINT}; tickflow.exchanges.get_instruments"


def result_path() -> Path:
    return daily.HOME / f"replay_{rule.REGISTRATION}.json"


def decision() -> str:
    return daily.decision_in(CONFIG, rule.REGISTRATION)


def read_lists(sessions, calendar) -> tuple[dict, dict, dict]:
    """Per session: what both lists show, what the morning list alone shows, and where they are from.

    A session without one of the two has no entry in the first. A file that cannot be read,
    or a published capture that fails its hashes, stops the caller.
    """
    lists = st31._snapshots([f for f in st31._snapshot_files() if f.name >= f"instruments_{sessions[0]:%Y%m%d}"])
    lists = lists.assign(taken=pd.to_datetime([backup.china_time(t) for t in lists["retrieved_at"]]), evening=False)
    captured, both, morning, seen = set(eod.published_sessions()), {}, {}, {}
    for session in sessions:
        full = rule.morning_list(lists, session, calendar)
        if full.empty:
            continue
        morning[session] = rule.shown(full, session, calendar)
        if session not in captured:
            continue
        capture = backup.evening_names(eod.load_published(session)[1])
        if rule.of_the_evening(capture, session):
            both[session] = rule.shown(pd.concat([full, capture], ignore_index=True), session, calendar)
            name = full["snapshot_file"].iloc[0]
            sha = daily.sha256_file(st31.CACHE / "instrument_snapshots" / name)
            seen[session] = (str(full["retrieved_at"].iloc[0]), f"{name} {sha[:16]}; eod_snapshots/{session.date()} "
                                                                f"{eod.published_hash(session)[:16]}")
    return both, morning, seen


def _publish(facts: dict) -> None:
    gap = daily.interruption(facts)
    reasons = list(gap.problems)
    result = json.loads(result_path().read_text())["verdict"] if result_path().exists() else "NOT_RUN"
    if result != "PASS":
        reasons.append(f"the replay of {rule.REGISTRATION} did not pass: {result}")
    if reasons:
        raise daily.Refused(*reasons)
    both, _, seen = read_lists(gap.sessions, gap.calendar)
    facts["sessions_without_both_lists"] = [str(s.date()) for s in gap.sessions if s not in both]
    if not both:
        raise daily.Refused("no session after the last complete read has both of its name lists")
    out = rule.state_rows(gap.sessions, rule.covered_on(gap.table, gap.settled), both)
    if gone := daily.not_reproduced(gap.pending, out):
        raise daily.Refused(*gone)
    daily.put_in_force(facts, gap, out, source=rule.SOURCE, evidence_id=rule.EVIDENCE_ID, endpoint=ENDPOINT, seen=seen)


def _truth(read: dict, calendar, sessions) -> pd.DataFrame:
    """The registers on ``sessions``: Shenzhen's own, and for Shanghai and Beijing what ENG_ST31 published."""
    master = st31._master()
    listed = {s: backup.covered_securities(master, s) for s in sessions}
    shenzhen = daily._truth(read["register"], set().union(*listed.values()), calendar, sessions[0], sessions[-1])
    shenzhen = shenzhen[[symbol in listed[day] for symbol, day in zip(shenzhen["symbol"], shenzhen["trade_date"])]]
    others = daily._forward_truth(read, unknown=True)
    others = others[others["trade_date"].isin(sessions)]
    if others.empty:
        raise SystemExit("ENG_ST31 has published nothing with the last register read; Shanghai and Beijing cannot be judged")
    return pd.concat([shenzhen, others[shenzhen.columns]], ignore_index=True)


def _demanded(sessions) -> dict[pd.Timestamp, set[str]]:
    """Per session, the stocks the catch-up would need a state for, by its own list."""
    import catchup_panel_chunked as cu

    panel = pd.read_parquet(cu.PANEL, columns=backup.KEYS, filters=[("trade_date", "<", cu.COHORT_START)])
    master, gone = pd.read_parquet(cu.MASTER), cu.load_delisting_evidence(cu.DELISTINGS)
    dated = set(pd.read_parquet(daily.EVIDENCE, columns=["symbol"])["symbol"])      # others it leaves out by name
    return {s: dated & set(cu.seed_universe(panel, master, gone, s, s)[0]) for s in sessions}


def _halted(sessions) -> dict[pd.Timestamp, set[str]]:
    """Per session, the stocks that the halt registers of Shanghai and Shenzhen name."""
    halts = pd.read_parquet(daily.PIT / "suspension_exchange/suspension_intervals.parquet")
    first, last = (pd.to_datetime(halts[c]).dt.normalize() for c in ("effective_start", "effective_end"))
    return {s: set(halts.loc[first.le(s) & last.ge(s), "symbol"]) for s in sessions}


def cmd_replay(_args) -> int:
    target = result_path()
    if "草案，未登记" in PREREG.read_text(encoding="utf-8"):
        raise SystemExit(f"{rule.REGISTRATION} is a draft: no list may be compared with a register before its review")
    if target.exists():
        raise SystemExit(f"the replay runs once; its result is {target}")
    if st31._git("status", "--porcelain"):
        raise SystemExit("commit the code before the replay")
    calendar, read = st31._calendar(), daily.last_read()
    if read["lost"]:
        raise SystemExit(f"the last register read lacks {read['lost']} changes of earlier reads")
    settled = backup.settled_session(read["read_at"], calendar)
    sessions = backup.interruption(rule.REPLAY_FROM - pd.Timedelta(days=1), settled, calendar)
    before = calendar.sessions[calendar.sessions < sessions[0]][-1:]
    both, morning, seen = read_lists(sessions, calendar)
    truth = _truth(read, calendar, before.append(sessions))
    needed, resting = _demanded(sessions), _halted(sessions)
    parts = {"both_lists": rule.score(truth, both, needed, resting),
             "morning_list": rule.score(truth, morning, needed, resting)}
    report = {"registration": rule.REGISTRATION, "verdict": rule.verdict(parts),
              "at": daily._now().isoformat(timespec="seconds"), "code_commit": st31._git("rev-parse", "HEAD"),
              "register_read": read["path"], "sessions": [str(s.date()) for s in sessions],
              "without_a_morning_list": [str(s.date()) for s in sessions if s not in morning],
              "files": {str(s.date()): files for s, (_, files) in seen.items()}, "parts": parts}
    daily._replace(target, lambda p: p.write_text(json.dumps(report, ensure_ascii=False, indent=1)))
    print(json.dumps({**report, "files": len(seen), "parts": {
        name: {k: v for k, v in part.items() if not isinstance(v, list)} for name, part in parts.items()}}, indent=1))
    return 0 if report["verdict"] == "PASS" else daily.EXIT_REFUSED


def cmd_enabled(_args) -> int:
    return 0 if decision() else 1


def cmd_publish(_args) -> int:
    return daily.attempt(_publish, decision(), CONFIG, registration=rule.REGISTRATION, limit=None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, func in (("enabled", cmd_enabled), ("publish", cmd_publish), ("replay", cmd_replay)):
        sub.add_parser(name).set_defaults(func=func)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
