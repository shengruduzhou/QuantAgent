#!/usr/bin/env python3
"""ST rows from the two name lists of a session while the registers cannot be read (ENG_ST36).

  enabled   exit 0 if configs/st_two_lists.json turns the rule on, else 1
  publish   the 06:00 job's refresh was refused or not answered: add the rows of the sessions
            after the last complete read to its table, or leave that table in force (exit 3)
  replay    the registration's test on stored files, once; refuses while it is a draft

No command asks any site. A Shenzhen register that the refresh could still read is used for
Shenzhen, and first judges what the two lists have said of Shenzhen so far. The journal,
the restoring of the table before each refresh, the comparison once the registers answer
and the correction of the price table are those of u0_st_sz_backup.py.
Rules: docs/research/preregistrations/ENG_ST36_preregistration.md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import u0_eod_snapshot as eod  # noqa: E402
import u0_st_announcements as st30  # noqa: E402
import u0_st_forward as st31  # noqa: E402
import u0_st_sz_backup as daily  # noqa: E402
from quantagent.data.ashare import st_sz_backup as backup  # noqa: E402
from quantagent.data.ashare import st_two_lists as rule  # noqa: E402
from quantagent.data.ashare.st_announcements import STATE_UNKNOWN  # noqa: E402
from quantagent.data.providers.st_pit import rows_needed  # noqa: E402

CONFIG = REPO / "configs/st_two_lists.json"
PREREG = REPO / "docs/research/preregistrations/ENG_ST36_preregistration.md"
LEDGER = REPO / "docs/research/ledgers/EXPERIMENT_LEDGER.md"
ENDPOINT = f"{eod.eod.ENDPOINT}; tickflow.exchanges.get_instruments"


def result_path() -> Path:
    return daily.HOME / f"replay_{rule.REGISTRATION}.json"


def ended_path() -> Path:
    """Written once, when a register contradicts a Shenzhen row of the two lists, published or not."""
    return daily.HOME / f"ended_{rule.REGISTRATION}.json"


def decision() -> str:
    return backup.decision_in(CONFIG, rule.REGISTRATION)


def evening_list(session) -> pd.DataFrame | None:
    """The published capture of that evening; one that fails its hashes stops the caller."""
    if session not in set(eod.published_sessions()):
        return None
    capture = backup.evening_names(eod.load_published(session)[1])
    return capture if rule.of_the_evening(capture, session) else None


def read_lists(sessions, calendar) -> tuple[dict, dict, dict]:
    """Per session: what both lists show, what the morning list alone shows, and where they are from.

    A session without one of the two has no entry in the first. A file that cannot be read,
    or a published capture that fails its hashes, stops the caller.
    """
    lists = st31._snapshots([f for f in st31._snapshot_files() if f.name >= f"instruments_{sessions[0]:%Y%m%d}"])
    lists = lists.assign(taken=pd.to_datetime([backup.china_time(t) for t in lists["retrieved_at"]]), evening=False)
    both, morning, seen = {}, {}, {}
    for session in sessions:
        full = rule.morning_list(lists, session, calendar)
        if full.empty:
            continue
        morning[session] = rule.shown(full, session, calendar)
        if (capture := evening_list(session)) is not None:
            both[session] = rule.shown(pd.concat([full, capture], ignore_index=True), session, calendar)
            name = full["snapshot_file"].iloc[0]
            sha = daily.sha256_file(st31.CACHE / "instrument_snapshots" / name)
            seen[session] = (str(full["retrieved_at"].iloc[0]), f"{name} {sha[:16]}; eod_snapshots/{session.date()} "
                                                                f"{eod.published_hash(session)[:16]}")
    return both, morning, seen


def _complete_read(now) -> dict:
    """The last complete read: the register from which the table in force was built.

    A newer one whose table was never built (`build` failed) counts from the next day on like
    one read without cninfo. On its own day both registers were read, and the rule stays off.
    """
    newest = daily.last_read()
    of_the_table = json.loads(daily.MANIFEST.read_text())["szse_register"]
    if newest["path"] == of_the_table or backup.china_time(newest["read_at"]).date() == backup.china_time(now).date():
        return newest
    return daily.newest_of([p for p in sorted(st31.ST30_CACHE.glob("szse_register_*.parquet")) if p.name <= Path(of_the_table).name])


def shenzhen_alone(main: dict, now, facts: dict) -> dict | None:
    """The newest register read without cninfo that lacks no change, if newer than the last complete read.

    One that lacks a change stops everything on the day it was read, and is passed over after that.
    """
    at = {p: pd.Timestamp(pd.read_parquet(p, columns=["retrieved_at"]).iloc[0, 0])
          for folder in (st31.ST30_CACHE, st31.ST30_CACHE / st30.SZSE_ALONE) for p in folder.glob("szse_register_*.parquet")}
    newer = sorted((p for p in at if at[p] > main["read_at"]), key=at.get)
    earlier = [p for p in sorted(st31.ST30_CACHE.glob("szse_register_*.parquet")) if p not in newer]
    for last in range(len(newer), 0, -1):
        read = daily.newest_of([*earlier, *newer[:last]])
        if not read["lost"]:
            return read
        if backup.china_time(read["read_at"]).date() == backup.china_time(now).date():
            raise daily.Refused(f"the Shenzhen register read today without cninfo lacks {read['lost']} changes of earlier reads")
        facts.setdefault("incomplete_shenzhen_reads", []).append(Path(read["path"]).name)
    return None


def _end(facts: dict, gap, truth: pd.DataFrame, settled, wrong: pd.DataFrame) -> None:
    """Record the contradiction for good: in a file, and in the journal for the rows that were published."""
    rows = [[r.symbol, str(r.trade_date.date()), r.state] for r in wrong.itertuples()]
    daily._replace(ended_path(), lambda p: p.write_text(json.dumps(
        {"registration": rule.REGISTRATION, "at": gap.now.isoformat(timespec="seconds"),
         "register": facts["shenzhen_register"], "contradicted": rows}, ensure_ascii=False, indent=1)))
    if len(gap.pending):
        judged = backup.compare(gap.book, truth.assign(source=Path(facts["shenzhen_register"]).name), settled)
        daily._replace(daily.JOURNAL, lambda p: judged.to_parquet(p, index=False))
    raise daily.Refused(f"{rule.REGISTRATION} ended: the Shenzhen register contradicts {len(rows)} rows of the two "
                        f"lists, e.g. {rows[0][0]} {rows[0][1]}")


def _by_the_register(facts: dict, gap, out: pd.DataFrame) -> pd.DataFrame:
    """``out`` with Shenzhen from a register read without cninfo, as far as that read vouches for it."""
    read = shenzhen_alone(gap.read, gap.now, facts)
    if read is None:
        return out
    facts |= {"shenzhen_register": read["path"], "shenzhen_register_read_at": read["read_at"].isoformat()}
    settled = backup.settled_session(read["read_at"], gap.calendar)
    known = gap.sessions[gap.sessions <= settled]
    if not len(known):
        return out
    here = out["symbol"].str.endswith(".SZ") & out["trade_date"].isin(known)
    said = [out.loc[here, [*backup.KEYS, "state"]]]
    if len(gap.pending):
        said.append(gap.pending.assign(state=gap.pending["is_st"].map(backup._BOOL_STATE))[[*backup.KEYS, "state"]])
    said = pd.concat(said, ignore_index=True).drop_duplicates()
    shenzhen = sorted({s for s in said["symbol"] if s.endswith(".SZ")})
    truth = daily._truth(read["register"], shenzhen, gap.calendar, known[0], known[-1])
    if len(wrong := backup.contradictions(said, truth)):
        _end(facts, gap, truth, settled, wrong)
    facts["shenzhen_from_the_register"] = [str(s.date()) for s in known]
    path = Path(read["path"])
    own = truth[truth["symbol"].isin(set(out["symbol"]))]
    own = own[backup.KEYS].assign(
        state=own["truth"].map(backup._BOOL_STATE), source=rule.REGISTER_SOURCE, evidence_id=rule.REGISTER_EVIDENCE_ID,
        source_endpoint=read["register"]["source_endpoint"].iloc[0], retrieved_at=read["read_at"].isoformat(),
        name_list=f"{path.parent.name}/{path.name} {daily.sha256_file(path)[:16]}")
    return pd.concat([out[~here], own], ignore_index=True)


def ledger_problems() -> list[str]:
    """§6: what the blinded test does with these sessions is registered before the first one is used.

    Looked for by code, not by wording: an entry that begins with D-F11, and D-F11 in every
    numbered point that names the second results (those with D-F5, D-F6 and D-F7; there are two).
    """
    own, points, text = [], [], LEDGER.read_text(encoding="utf-8")
    for item in re.split(r"\n(?=\s*(?:[-*]|\d+\.)\s|\s*(?:\n|#|$))", "\n" + text):
        codes = set(re.findall(r"D-F\d+", item))
        if re.match(r"\W*D-F11(?!\d)", item):
            own.append(item)
        elif re.match(r"\s*\d+\.\s", item) and {"D-F5", "D-F6", "D-F7"} <= codes:
            points.append("D-F11" in codes)
    problems = []
    if not own:
        problems.append("it has no entry of its own")
    elif any("〈日期〉" in item for item in own):
        problems.append("its entry still says 〈日期〉 for the day of the owner's decision")
    if len(points) < 2 or not all(points):
        problems.append(f"{sum(points)} of the {max(2, len(points))} points that name the second results name it")
    return [f"D-F11 in EXPERIMENT_LEDGER.md: {'; '.join(problems)}"] if problems else []


def _publish(facts: dict) -> None:
    if ended_path().exists():
        raise daily.Refused(f"{rule.REGISTRATION} ended: a register contradicted it, see {ended_path()}")
    gap = daily.interruption(facts, _complete_read(daily._now()))
    reasons = list(gap.problems)
    result = json.loads(result_path().read_text())["verdict"] if result_path().exists() else "NOT_RUN"
    if result != "PASS":
        reasons.append(f"the replay of {rule.REGISTRATION} did not pass: {result}")
    reasons += ledger_problems()
    if gap.sessions[-1] > rule.LAST_SESSION:
        reasons.append(f"{rule.REGISTRATION} covers sessions up to {rule.LAST_SESSION.date()}")
    if reasons:
        raise daily.Refused(*reasons)
    both, _, seen = read_lists(gap.sessions, gap.calendar)
    facts["sessions_without_both_lists"] = [str(s.date()) for s in gap.sessions if s not in both]
    out = rule.state_rows(gap.sessions, rule.covered_on(gap.table, gap.settled), both)
    out = out.assign(source=rule.SOURCE, evidence_id=rule.EVIDENCE_ID, source_endpoint=ENDPOINT,
                     retrieved_at=out["trade_date"].map({s: at for s, (at, _) in seen.items()}),
                     name_list=out["trade_date"].map({s: files for s, (_, files) in seen.items()}))
    out = _by_the_register(facts, gap, out)                # first of all: may the rule go on at all
    if not both:
        raise daily.Refused("no session after the last complete read has both of its name lists")
    if gone := daily.not_reproduced(gap.pending, out):
        raise daily.Refused(*gone)
    facts["needed_without_a_state"] = _still_missing(gap, out)
    daily.put_in_force(facts, gap, out)


def _truth(read: dict, calendar, sessions) -> pd.DataFrame:
    """The registers on ``sessions``: Shenzhen's own, and for Shanghai and Beijing what ENG_ST31 published.

    A session on which one of the three exchanges has no state at all stops the caller.
    """
    master = st31._master()
    listed = {s: backup.covered_securities(master, s) for s in sessions}
    shenzhen = daily._truth(read["register"], set().union(*listed.values()), calendar, sessions[0], sessions[-1])
    shenzhen = shenzhen[[symbol in listed[day] for symbol, day in zip(shenzhen["symbol"], shenzhen["trade_date"])]]
    others = daily._forward_truth(read, unknown=True)
    others = others[others["trade_date"].isin(sessions)]
    truth = pd.concat([shenzhen, others[shenzhen.columns]], ignore_index=True)
    known = truth[truth["truth"].notna()]
    have = set(zip(known["trade_date"], known["symbol"].str[-2:]))
    if short := [f"{s.date()} {exchange}" for s in sessions for exchange in ("SZ", "SH", "BJ") if (s, exchange) not in have]:
        raise SystemExit(f"no result: the registers give no state at all on {', '.join(short[:6])} ({len(short)} gaps)")
    return truth


def _demanded(sessions, calendar, dated: set[str]) -> dict[pd.Timestamp, set[str]]:
    """Per session, the stocks whose state the catch-up asks for on that day, by its own functions.

    Its window for a session begins on the day after the one before, so a Monday's holds the
    weekend. A longer one, after days of waiting, asks for the same stocks on each of its days.
    ``dated``: the stocks with any dated evidence; others it leaves out by name.
    """
    import catchup_panel_chunked as cu

    panel = pd.read_parquet(cu.PANEL, columns=backup.KEYS, filters=[("trade_date", "<", cu.COHORT_START)])
    master, gone = pd.read_parquet(cu.MASTER), cu.load_delisting_evidence(cu.DELISTINGS)
    left, out = cu.dated_delistings(master, gone), {}
    for session in sessions:
        start = calendar.sessions[calendar.sessions < session][-1] + pd.Timedelta(days=1)
        seed = dated & set(cu.seed_universe(panel, master, gone, start, session)[0])
        out[session] = set(rows_needed(sorted(seed), [session], left)["symbol"])
    return out


def _still_missing(gap, out: pd.DataFrame) -> dict[str, list[str]] | str:
    """Per waiting session, the stocks without a row for which the catch-up will stop."""
    import catchup_panel_chunked as cu

    if not cu.PANEL.exists():
        return "no price table"
    have = out[out["state"].ne(STATE_UNKNOWN)].groupby("trade_date")["symbol"].agg(set)
    needed = _demanded(gap.sessions, gap.calendar, set(gap.table["symbol"]))
    return {str(s.date()): short for s in gap.sessions if (short := sorted(needed[s] - have.get(s, set())))}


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
    if lacking := [str(s.date()) for s in sessions if s >= rule.CAPTURES_FROM and evening_list(s) is None]:
        raise SystemExit(f"no result: no published capture of the evening of {', '.join(lacking)}")
    both, morning, seen = read_lists(sessions, calendar)
    truth = _truth(read, calendar, before.append(sessions))
    dated = set(pd.read_parquet(daily.EVIDENCE, columns=["symbol"])["symbol"])
    needed, resting = _demanded(sessions, calendar, dated), _halted(sessions)
    parts = {"both_lists": rule.score(truth, both, needed, resting),
             "morning_list": rule.score(truth, morning, needed, resting)}
    for part in parts.values():
        part["share_of_changes_that_may_still_be_wrong"] = rule.most_still_wrong(part["changes"])
    report = {"registration": rule.REGISTRATION, "verdict": rule.verdict(parts),
              "meaning": "mostly a check of program and files: a PASS is almost no new evidence (section 5)",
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
