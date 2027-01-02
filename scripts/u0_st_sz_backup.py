#!/usr/bin/env python3
"""Backup rows while the Shenzhen ST register at www.szse.cn does not answer (ENG_ST33).

The journal, the table of the last complete read, the comparison and the correction also serve
the rows of ENG_ST36 (u0_st_two_lists.py), which takes over `publish` while it is switched on.

  enabled        exit 0 if configs/st_sz_backup.json turns the backup on, else 1
  begin          before a refresh asks cninfo or the register: put the table of the last
                 complete read back in force if backup rows are in it, and keep a list of
                 the notices stored so far
  publish        the register was not read today: check every condition of the registration
                 and add the rows of the interruption, all exchanges, to the table of the
                 last complete read; or leave that table in force (exit 3)
  reconcile      the register was read: compare every published backup row
  correct-panel  list wrong backup rows still in the FRESH panel; --output writes a corrected copy

No command asks any site. The registration's measurement is u0_st_sz_backup_replay.py.
Rules: docs/research/preregistrations/ENG_ST33_preregistration.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import signal
import sys
from pathlib import Path
from typing import NamedTuple

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import u0_eod_snapshot as eod  # noqa: E402
import u0_st_announcements as st30  # noqa: E402
import u0_st_forward as st31  # noqa: E402
from quantagent.data.ashare import st_forward as fwd  # noqa: E402
from quantagent.data.ashare import st_sz_backup as rule  # noqa: E402
from quantagent.data.ashare.st_announcements import (  # noqa: E402
    STATE_EVENTS,
    STATE_TRUE,
    STATE_UNKNOWN,
    Calendar,
    classify_title,
)
from quantagent.data.ashare.panel_version import sha256_file  # noqa: E402
from quantagent.data.providers.st_pit import load_historical_st_evidence  # noqa: E402

CONFIG = REPO / "configs/st_sz_backup.json"
PIT = st31.U0 / "pit"
EVIDENCE = PIT / "st_pit_evidence.parquet"
MANIFEST = PIT / "st_manifest_v2.json"
HOME = PIT / "_st_sz_backup"
JOURNAL = HOME / "journal.parquet"
STATUS = HOME / "status.json"
NOTICES_SEEN = HOME / "notices_seen.json"          # per query and month: every notice id ever stored
LAST_READ = HOME / "last_read"                      # table and manifest of the last complete read
EXIT_REFUSED = 3


def _now() -> pd.Timestamp:
    return pd.Timestamp(dt.datetime.now(dt.timezone.utc))


def _replace(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_status(state: str, **fields) -> dict:
    record = {"registration": rule.REGISTRATION, "state": state,
              "at": _now().isoformat(timespec="seconds"), **fields}
    _replace(STATUS, lambda p: p.write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str)))
    print(json.dumps(record, ensure_ascii=False, indent=1, default=str))
    return record


def decision() -> str:
    """The owner's decision that turns the backup on for the registration this code implements; empty while it is off."""
    return rule.decision_in(CONFIG, rule.REGISTRATION)


def journal() -> pd.DataFrame:
    """Every row ever published. ``LAST_READ`` is only written after a journal."""
    if LAST_READ.exists() and not JOURNAL.exists():
        raise Refused("the journal of the published rows is gone")
    return pd.read_parquet(JOURNAL) if JOURNAL.exists() else pd.DataFrame()


def last_read() -> dict:
    """The newest register read, and how many changes of any earlier read it lacks."""
    return newest_of(sorted(st31.ST30_CACHE.glob("szse_register_*.parquet")))


def newest_of(reads: list[Path]) -> dict:
    """The last of ``reads``, compared with all before it."""
    if len(reads) < 2:
        raise SystemExit("fewer than two stored register reads; completeness cannot be shown")
    register = pd.read_parquet(reads[-1])
    history = [pd.read_parquet(p.with_name(p.name.replace("szse_register_", "szse_name_history_")))
               for p in reads]
    return {"path": str(reads[-1]), "register": register,
            "read_at": pd.Timestamp(register["retrieved_at"].iloc[0]),
            "lost": rule.lost_changes(pd.concat(history[:-1]), history[-1])}


def _truth(register: pd.DataFrame, symbols, calendar, lo, hi) -> pd.DataFrame:
    return st31._register_truth(register, sorted(symbols), calendar, lo, hi)


def _crawl_markers(since, now) -> dict[str, dict | None]:
    """One record per query, exchange and month from ``since`` to today, with what its pages say."""
    markers: dict[str, dict | None] = {}
    for month, _ in st30._months(str(pd.Timestamp(since).date()), str(rule.china_time(now).date())):
        for plate, _start in st30.PLATES:
            names = [("query", plate)] + [("query_kw", f"{plate}_kw{i}")
                                          for i in range(len(st30.TITLE_KEYWORDS))]
            for folder, name in names:
                tag = f"{folder}/{name}_{month:%Y%m}"
                try:
                    record = json.loads((st31.ST30_CACHE / f"{tag}.done.json").read_text())
                    pages = [json.loads((st31.ST30_CACHE / f"{tag}_p{n}.json").read_text())
                             for n in range(1, record["pages"] + 1)]
                    markers[tag] = record | {
                        "totals": [page.get("totalAnnouncement") for page in pages],
                        "ids": sorted({str(n["announcementId"]) for page in pages
                                       for n in page.get("announcements") or []})}
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    markers[tag] = None
    return markers


def _notice_text_problems(since) -> list[str]:
    ann = st30.load_announcements(st31.ST30_CACHE)
    recent = ann[ann["announcement_date"].ge(pd.Timestamp(since))]
    recent = recent[recent["title"].map(classify_title).isin(STATE_EVENTS)]
    out = []
    for notice in recent["announcementId"].astype(str):
        path = st31.ST30_CACHE / "pdf_text" / f"{notice}.json"
        try:
            failed = bool(json.loads(path.read_text()).get("error"))
        except (OSError, ValueError):
            failed = True
        if failed:
            out.append(f"the text of notice {notice} was not fetched; delete {path} (if it exists) to ask again")
    return out


def _put_back() -> None:
    """If backup rows are in force, replace them by the table of the last complete read."""
    used = json.loads(MANIFEST.read_text()).get("sz_backup")
    if not used:
        return
    copies = {path: LAST_READ / path.name for path in (EVIDENCE, MANIFEST)}
    if {p.name: sha256_file(copy) for p, copy in copies.items()} != used["last_read_sha256"]:
        raise Refused("the kept table of the last complete read is not the one the backup rows were added to")
    for path, copy in copies.items():                      # the manifest last: until then a rerun repeats this
        _replace(path, lambda tmp, copy=copy: shutil.copyfile(copy, tmp))


def _remember_notices() -> None:
    """Add the notices now stored to those of earlier runs: the crawl replaces its answers."""
    seen = json.loads(NOTICES_SEEN.read_text())["notices"] if NOTICES_SEEN.exists() else {}
    for tag, record in _crawl_markers(rule.FIRST_SESSION, _now()).items():
        if record is not None:
            seen[tag] = sorted(set(seen.get(tag, [])) | set(record["ids"]))
    _replace(NOTICES_SEEN, lambda p: p.write_text(json.dumps(
        {"at": _now().isoformat(timespec="seconds"), "notices": seen})))


def _notices_seen(now) -> dict[str, list[str]] | None:
    if not NOTICES_SEEN.exists():
        return None
    record = json.loads(NOTICES_SEEN.read_text())
    today = rule.china_time(record["at"]).normalize() == rule.china_time(now).normalize()
    return record["notices"] if today else None


def cmd_begin(_args) -> int:
    _put_back()
    _remember_notices()
    return 0


def cmd_enabled(_args) -> int:
    return 0 if decision() else 1


class Refused(Exception):
    """Conditions of the registration that do not hold, one text each."""


def cmd_publish(_args) -> int:
    return attempt(_publish, decision(), CONFIG, registration=rule.REGISTRATION, limit=rule.MAX_SESSIONS)


def attempt(publish, allowed: str, switch: Path, **about) -> int:
    """Run ``publish(facts)``; whatever stops it, the table of the last complete read is in force."""
    def stopped(signum, _frame):
        raise SystemExit(f"stopped by signal {signum}")
    previous = signal.signal(signal.SIGTERM, stopped)      # `timeout` in the 06:00 job sends it
    facts: dict = {**about, "decision": allowed}
    reasons: list[str] = []
    try:
        _put_back()
        if not facts["decision"]:
            print(f"{about['registration']} is switched off ({switch})")
            return EXIT_REFUSED
        publish(facts)
        _write_status("IN_USE", **facts)
        return 0
    except Refused as exc:
        reasons += exc.args
    except (Exception, SystemExit) as exc:                 # anything unforeseen also refuses
        reasons.append(f"{type(exc).__name__}: {str(exc)[:300]}")
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN if reasons else previous)
    try:
        _put_back()
    except Exception as exc:  # noqa: BLE001 - put on record; the health record is FAIL
        reasons.append(f"the backup rows are still in force: {type(exc).__name__}: {str(exc)[:300]}")
    _write_status("REFUSED", **facts, reasons=reasons)
    signal.signal(signal.SIGTERM, previous)
    return EXIT_REFUSED


class Interruption(NamedTuple):
    """The sessions after the last complete read, and the files every backup row is added to."""
    now: pd.Timestamp
    calendar: Calendar
    as_of: pd.Timestamp
    read: dict
    settled: pd.Timestamp
    sessions: pd.DatetimeIndex
    book: pd.DataFrame
    pending: pd.DataFrame                # published rows that nothing has been compared with yet
    table: pd.DataFrame
    manifest: dict
    problems: list[str]


def interruption(facts: dict, read: dict | None = None) -> Interruption:
    """What every backup needs first, whatever its rows come from; the same conditions for all.

    ``read``: the last complete read, if it is not the newest stored register.
    """
    now, calendar = _now(), st31._calendar()
    as_of = pd.Timestamp(st31._default_as_of())
    read = read or last_read()
    settled = rule.settled_session(read["read_at"], calendar)
    sessions = rule.interruption(settled, as_of, calendar)
    facts |= {"register_read": read["path"], "register_read_at": read["read_at"].isoformat(),
              "settled_through": str(settled.date()), "as_of": str(as_of.date()),
              "sessions": [str(s.date()) for s in sessions]}
    book = journal()
    wrong = rule.wrong_rows(book, facts["registration"])
    if len(wrong):
        raise Refused(f"{facts['registration']} ended: {len(wrong)} published rows were wrong")
    if not len(sessions):
        raise Refused("the last complete read already covers every session up to the as-of date")
    pending = rule.with_status(book, rule.UNCOMPARED)
    if len(pending) and pending["trade_date"].min() <= settled:
        raise Refused("rows of an earlier interruption were never compared; see `reconcile`")
    table, manifest = pd.read_parquet(EVIDENCE), json.loads(MANIFEST.read_text())
    problems = [f"the last read lacks {read['lost']} changes of earlier reads"] if read["lost"] else []
    if manifest["szse_register"] != read["path"]:
        problems.append(f"the table in force is from {manifest['szse_register']}, not from the last read")
    if manifest["eng_st31"]["status"] != "PUBLISHED":
        problems.append(f"ENG_ST31 at the last read: {manifest['eng_st31']['status']}")
    return Interruption(now, calendar, as_of, read, settled, sessions, book, pending, table, manifest, problems)


def not_reproduced(pending: pd.DataFrame, rows: pd.DataFrame) -> list[str]:
    gone = rule.withdrawn(pending, rows) if len(pending) else pending
    return [f"{r.symbol} {r.trade_date.date()} was published as {'ST' if r.is_st else 'not ST'}, "
            f"today it is {r.state}" for r in gone.itertuples()]


def _publish(facts: dict) -> None:
    gap = interruption(facts)
    now, calendar, as_of, read, settled, sessions, _, pending, table, manifest, reasons = gap
    files = st31._snapshot_files()
    lists = st31._snapshots([f for f in files if f.name >= f"instruments_{sessions[0]:%Y%m%d}"])
    lists["taken"] = [rule.china_time(t) for t in lists["retrieved_at"]]
    taken_at = lists.loc[lists["taken"].eq(lists["taken"].max()), "retrieved_at"].max() if len(lists) else None
    evenings = [s for s in eod.published_sessions() if s in sessions]
    facts["evening_captures"] = {str(s.date()): eod.published_hash(s) for s in evenings}
    lists = pd.concat([lists.assign(evening=False),
                       *(rule.evening_names(eod.load_published(s)[1]) for s in evenings)], ignore_index=True)
    reasons += rule.limit_problems(sessions)
    reasons += rule.name_list_problems(taken_at, now, sessions[-1])
    # every month from the window's first: a change may rest on a notice of an earlier month
    reasons += rule.crawl_problems(_crawl_markers(rule.FIRST_SESSION, now), now, _notices_seen(now))
    reasons += _notice_text_problems(settled)
    if reasons:
        raise Refused(*reasons)

    _, rows, _ = st31._production(calendar, as_of)
    covered = rule.covered_securities(st31._master(), settled)
    rows = rows[rows["symbol"].isin(covered) | ~rows["symbol"].str.endswith(".SZ")]
    truth = _truth(read["register"], covered, calendar, rule.FIRST_SESSION, as_of)
    reasons = rule.agreement_problems(rows, truth, settled)
    reasons += rule.monitor_problems(rows, truth, settled, calendar, st31.MONITORED)
    reasons += rule.changed_history(table, rows, calendar, as_of=manifest["eng_st31"]["as_of"])
    reasons += not_reproduced(pending, rows)
    if reasons:
        raise Refused(*reasons)

    out = rule.backup_rows(rows, sessions, covered, lists, calendar, pending).assign(
        source=rule.SOURCE, evidence_id=rule.EVIDENCE_ID, retrieved_at=str(taken_at), name_list=files[-1].name,
        source_endpoint=f"tickflow.exchanges.get_instruments; {st31.QUERY_URL}")
    facts["name_list"] = files[-1].name
    put_in_force(facts, gap, out)


def put_in_force(facts: dict, gap: Interruption, out: pd.DataFrame) -> None:
    """Record the new rows of ``out``, then put it in force after the table of the last complete read.

    Each row says where it is from: ``source``, ``source_endpoint``, ``evidence_id``, when that
    was read (``retrieved_at``) and which file or files hold it (``name_list``).
    """
    calendar, as_of, table, manifest = gap.calendar, gap.as_of, gap.table, gap.manifest
    new = out[out["state"].ne(STATE_UNKNOWN)]
    if len(gap.pending):
        known = pd.MultiIndex.from_frame(gap.pending[rule.KEYS])
        new = new[~pd.MultiIndex.from_frame(new[rule.KEYS]).isin(known)]
    entries = pd.DataFrame({
        "symbol": new["symbol"], "trade_date": new["trade_date"], "is_st": new["state"].eq(STATE_TRUE),
        "source": new["source"], "source_endpoint": new["source_endpoint"], "retrieved_at": new["retrieved_at"],
        "available_at": new["trade_date"].dt.strftime("%Y-%m-%dT00:00:00+08:00"),
        "quality_status": rule.UNCOMPARED, "register_is_st": pd.Series(pd.NA, index=new.index, dtype="boolean"),
        "compared_with": "", "registration": facts["registration"],
        "published_at": gap.now.isoformat(timespec="seconds"), "name_list": new["name_list"],
        "register_read": Path(gap.read["path"]).name})
    extended = pd.concat([gap.book, entries], ignore_index=True)
    if extended.duplicated(rule.KEYS).any():
        raise Refused("the journal would hold two rows for one security and session")

    unknown = out[out["state"].eq(STATE_UNKNOWN)]
    facts |= {"session_number": len(gap.sessions), "rows": int(len(out) - len(unknown)),
              "st_rows": int(out["state"].eq(STATE_TRUE).sum()), "unknown_rows": int(len(unknown)),
              "unknown_securities": sorted(unknown["symbol"].unique())[:20]}
    evidence, staged = rule.splice(table, out, calendar, as_of=as_of), HOME / "next.parquet"
    _replace(staged, lambda p: evidence.to_parquet(p, index=False))
    load_historical_st_evidence(staged)                    # refuses overlapping or late rows
    facts["seed_coverage"] = st31._seed_coverage(staged, as_of)
    # In this order a stop at any point is safe: a row nobody recorded is never in force,
    # and a manifest that names the backup makes the next `begin` restore the old table.
    _replace(JOURNAL, lambda p: extended.to_parquet(p, index=False))
    for path in (EVIDENCE, MANIFEST):
        _replace(LAST_READ / path.name, lambda p, path=path: shutil.copyfile(path, p))
    manifest["pit_evidence"] |= {"rows": int(len(evidence)), "symbols": int(evidence["symbol"].nunique())}
    manifest["sz_backup"] = {"state": "IN_USE", **facts, "last_read_sha256": {
        path.name: sha256_file(LAST_READ / path.name) for path in (EVIDENCE, MANIFEST)}}
    _replace(MANIFEST, lambda p: p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str)))
    os.replace(staged, EVIDENCE)


def _forward_truth(read: dict, *, unknown: bool = False) -> pd.DataFrame:
    """Shanghai and Beijing states ENG_ST31 published with this read; empty if it withheld them.

    Its UNKNOWN rows are left out, or with ``unknown`` kept without a truth.
    """
    manifest = json.loads(MANIFEST.read_text())
    forward = pd.read_parquet(st31.CACHE / "forward_rows.parquet")
    if manifest["eng_st31"]["status"] != "PUBLISHED" or manifest["szse_register"] != read["path"] \
            or "sz_backup" in manifest:
        forward = forward.iloc[:0]
    forward = forward[~forward["symbol"].str.endswith(".SZ") & (unknown | forward["state"].ne(STATE_UNKNOWN))]
    truth = forward["state"].eq(STATE_TRUE)
    return pd.DataFrame({"symbol": forward["symbol"], "trade_date": forward["trade_date"],
                         "truth": truth.astype("boolean").mask(forward["state"].eq(STATE_UNKNOWN)) if unknown else truth,
                         "source": f"ENG_ST31 forward register of {manifest['eng_st31']['as_of']}"})


def cmd_reconcile(_args) -> int:
    book = journal()
    pending = rule.with_status(book, rule.UNCOMPARED)
    last = {"registration": book["registration"].iloc[-1]} if len(book) else {}
    if not len(pending):
        if STATUS.exists():
            _write_status("NOT_IN_USE", **last, wrong_rows=int(len(rule.wrong_rows(book))))
        return 0
    calendar, read = st31._calendar(), last_read()
    facts = {**last, "register_read": read["path"], "register_read_at": read["read_at"].isoformat()}
    if read["read_at"] <= pd.to_datetime(pending["published_at"]).max():
        print("the register has not been read since the last backup row was published")
        return 0
    if read["lost"]:
        _write_status("READ_INCOMPLETE", **facts, uncompared_rows=int(len(pending)),
                      reasons=[f"the new read lacks {read['lost']} changes of earlier reads"])
        return EXIT_REFUSED
    settled = rule.settled_session(read["read_at"], calendar)
    shenzhen = pending.loc[pending["symbol"].str.endswith(".SZ"), "symbol"].unique()
    truth = _truth(read["register"], shenzhen, calendar, pending["trade_date"].min(), pending["trade_date"].max())
    judged = rule.compare(book, pd.concat([truth.assign(source=Path(read["path"]).name), _forward_truth(read)],
                                          ignore_index=True), settled)
    _replace(JOURNAL, lambda p: judged.to_parquet(p, index=False))
    wrong, left = rule.wrong_rows(judged), rule.with_status(judged, rule.UNCOMPARED)
    due = left[left["trade_date"].le(settled)]
    _write_status("ENDED" if len(wrong) else "NOT_COMPARED" if len(due) else "NOT_IN_USE", **facts,
                  compared_rows=int(len(pending) - len(left)), uncompared_rows=int(len(due)),
                  compared_sessions=sorted(str(d.date()) for d in pending["trade_date"].unique()),
                  wrong_rows=int(len(wrong)), wrong=_listing(wrong),
                  reasons=[f"ENG_ST31 gives no state for {r.symbol} {r.trade_date.date()}"
                           for r in due.head(5).itertuples()])
    return EXIT_REFUSED if len(due) else 0


def _listing(wrong: pd.DataFrame) -> list[dict]:
    return [{"symbol": r.symbol, "session": str(r.trade_date.date()), "published_is_st": bool(r.is_st),
             "register_is_st": bool(r.register_is_st)} for r in wrong.itertuples()]


def _evidence_of(row) -> str:
    """The hash of the file that gives a corrected row its state.

    The evidence table if it does; while the registers are not both back it may not reach that
    day, and then the Shenzhen register with which the row was compared.
    """
    table = pd.read_parquet(EVIDENCE)
    own = table[table["symbol"].eq(row.symbol) & pd.to_datetime(table["start_date"]).le(row.trade_date)
                & pd.to_datetime(table["end_date"]).ge(row.trade_date)]
    if len(own) and bool(own["is_st"].iloc[0]) == bool(row.register_is_st):
        return sha256_file(EVIDENCE)
    for folder in (st31.ST30_CACHE, st31.ST30_CACHE / st30.SZSE_ALONE):
        if str(row.compared_with).startswith("szse_register_") and (folder / row.compared_with).exists():
            return sha256_file(folder / row.compared_with)
    raise SystemExit(f"no stored file gives {row.symbol} {row.trade_date.date()} its corrected state; nothing written")


def cmd_correct_panel(args) -> int:
    """Report the wrong rows; with --output write a corrected NEW version, never the live panel."""
    import catchup_panel_chunked as cu
    from quantagent.data.ashare.panel_version import read_from, write_version

    wrong = rule.wrong_rows(journal())
    held = rule.uncorrected(cu.PANEL, wrong)
    summary = {"wrong_rows": _listing(wrong), "still_wrong_in_panel": _listing(held)}
    if args.output and len(held):
        target = Path(args.output).resolve()
        if target.exists() or cu.PANEL.parent.resolve() in target.parents or cu.PANEL.is_symlink():
            raise SystemExit(f"refusing {target}: write a new file outside the live panel's folder, "
                             f"and {cu.PANEL} may not be a link")
        source_sha, start = sha256_file(cu.PANEL), held["trade_date"].min()
        keyed = read_from(cu.PANEL, start).set_index(["symbol", "trade_date"])
        where = pd.MultiIndex.from_frame(held[["symbol", "trade_date"]])
        keyed.loc[where, "is_st"] = held["register_is_st"].astype(bool).to_numpy()
        keyed.loc[where, "st_evidence_sha256"] = [_evidence_of(row) for row in held.itertuples()]
        changed = pd.concat([held[["symbol", "trade_date"]].assign(column=c)
                             for c in ("is_st", "st_evidence_sha256")])
        summary |= {"source_sha256": source_sha, "output": str(target), "output_sha256": write_version(
            cu.PANEL, target, start, keyed.reset_index().sort_values(["trade_date", "symbol"]),
            source_sha=source_sha, added=changed.iloc[:0], changed=changed)}
    print(json.dumps(summary, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, func in (("enabled", cmd_enabled), ("begin", cmd_begin), ("publish", cmd_publish),
                       ("reconcile", cmd_reconcile)):
        sub.add_parser(name).set_defaults(func=func)
    fix = sub.add_parser("correct-panel")
    fix.add_argument("--output", default=None, help="write a corrected NEW panel version here")
    fix.set_defaults(func=cmd_correct_panel)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
