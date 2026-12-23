#!/usr/bin/env python3
"""Backup rows for the Shenzhen ST register while www.szse.cn does not answer (ENG_ST33).

  enabled        exit 0 if configs/st_sz_backup.json turns the backup on, else 1
  publish        the register was not read today: check every condition of the
                 registration, publish ENG_ST31's Shanghai/Beijing rows (unchanged code)
                 and add the Shenzhen rows of the interruption; or change nothing (exit 3)
  reconcile      the register was read: compare every published backup row with it
  correct-panel  list wrong backup rows still in the FRESH panel; --output writes a corrected copy

No command asks any site. The registration's measurement is u0_st_sz_backup_replay.py. Rules: docs/research/preregistrations/ENG_ST33_preregistration.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import u0_st_announcements as st30  # noqa: E402
import u0_st_forward as st31  # noqa: E402
from quantagent.data.ashare import st_forward as fwd  # noqa: E402
from quantagent.data.ashare import st_sz_backup as rule  # noqa: E402
from quantagent.data.ashare.st_announcements import (  # noqa: E402
    STATE_EVENTS,
    STATE_TRUE,
    STATE_UNKNOWN,
    classify_title,
)
from quantagent.data.providers.st_pit import load_historical_st_evidence  # noqa: E402

CONFIG = REPO / "configs/st_sz_backup.json"
PIT = st31.U0 / "pit"
EVIDENCE = PIT / "st_pit_evidence.parquet"
MANIFEST = PIT / "st_manifest_v2.json"
HOME = PIT / "_st_sz_backup"
JOURNAL = HOME / "journal.parquet"
STATUS = HOME / "status.json"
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


def is_enabled() -> bool:
    """Only for the registration this code implements, and only with a named decision."""
    try:
        config = json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return False
    return (config.get("enabled") is True and config.get("registration") == rule.REGISTRATION
            and bool(str(config.get("decision") or "").strip()))


def journal() -> pd.DataFrame:
    return pd.read_parquet(JOURNAL) if JOURNAL.exists() else pd.DataFrame()


def last_read() -> dict:
    """The newest register read, and how many changes of any earlier read it lacks."""
    reads = sorted(st31.ST30_CACHE.glob("szse_register_*.parquet"))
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
    """One record per query, exchange and month from ``since`` to today."""
    markers: dict[str, dict | None] = {}
    for month, _ in st30._months(str(pd.Timestamp(since).date()), str(rule.china_time(now).date())):
        for plate, _start in st30.PLATES:
            names = [("query", plate)] + [("query_kw", f"{plate}_kw{i}")
                                          for i in range(len(st30.TITLE_KEYWORDS))]
            for folder, name in names:
                tag = f"{folder}/{name}_{month:%Y%m}"
                try:
                    markers[tag] = json.loads((st31.ST30_CACHE / f"{tag}.done.json").read_text())
                except (OSError, ValueError):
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


def cmd_enabled(_args) -> int:
    return 0 if is_enabled() else 1


class Refused(Exception):
    """Conditions of the registration that do not hold, one text each."""


def cmd_publish(_args) -> int:
    if not is_enabled():
        print(f"{rule.REGISTRATION} is switched off ({CONFIG})")
        return EXIT_REFUSED
    facts: dict = {"limit": rule.MAX_SESSIONS}
    try:
        _publish(facts)
    except Refused as exc:
        reasons = list(exc.args)
    except (Exception, SystemExit) as exc:                 # anything unforeseen also refuses
        reasons = [f"{type(exc).__name__}: {str(exc)[:300]}"]
    else:
        _write_status("IN_USE", **facts)
        return 0
    _write_status("REFUSED", **facts, reasons=reasons)
    return EXIT_REFUSED


def _publish(facts: dict) -> None:
    now, calendar = _now(), st31._calendar()
    as_of = pd.Timestamp(st31._default_as_of())
    read = last_read()
    settled = rule.settled_session(read["read_at"], calendar)
    sessions = rule.interruption(settled, as_of, calendar)
    facts |= {"register_read": read["path"], "register_read_at": read["read_at"].isoformat(),
              "settled_through": str(settled.date()), "as_of": str(as_of.date()),
              "sessions": [str(s.date()) for s in sessions]}
    book = journal()
    if len(rule.wrong_rows(book)):
        raise Refused(f"{rule.REGISTRATION} ended: {len(rule.wrong_rows(book))} published rows were wrong")
    if not len(sessions):
        raise Refused("the last complete read already covers every session up to the as-of date")
    lists = st31._snapshot_files()
    names = st31._snapshots(lists[-1:])
    reasons = [f"the last read lacks {read['lost']} changes of earlier reads"] if read["lost"] else []
    reasons += rule.limit_problems(sessions)
    reasons += rule.name_list_problems(names["retrieved_at"].iloc[0] if len(names) else None, now, sessions[-1])
    reasons += rule.crawl_problems(_crawl_markers(settled, now), now)
    reasons += _notice_text_problems(settled)
    if reasons:
        raise Refused(*reasons)

    _, rows, _ = st31._production(calendar, as_of, exchanges=("SZSE",))
    covered = rule.covered_securities(st31._master(), settled)
    rows = rows[rows["symbol"].isin(covered)]
    truth = _truth(read["register"], covered, calendar, rule.FIRST_SESSION, as_of)
    pending = rule.with_status(book, rule.UNCOMPARED)
    gone = rule.withdrawn(pending, rows) if len(pending) else pending
    reasons = rule.agreement_problems(rows, truth, settled)
    reasons += [f"{r.symbol} {r.trade_date.date()} was published as {'ST' if r.is_st else 'not ST'}, "
                f"today it is {r.state}" for r in gone.itertuples()]
    if reasons:
        raise Refused(*reasons)

    out = rule.backup_rows(rows, sessions, covered, set(names["symbol"]), pending)
    new = out[out["state"].ne(STATE_UNKNOWN)]
    if len(pending):
        seen = pd.MultiIndex.from_frame(pending[rule.KEYS])
        new = new[~pd.MultiIndex.from_frame(new[rule.KEYS]).isin(seen)]
    entries = pd.DataFrame({
        "symbol": new["symbol"], "trade_date": new["trade_date"], "is_st": new["state"].eq(STATE_TRUE),
        "source": rule.SOURCE, "source_endpoint": f"tickflow.exchanges.get_instruments; {st31.QUERY_URL}",
        "retrieved_at": str(names["retrieved_at"].iloc[0]),
        "available_at": new["trade_date"].dt.strftime("%Y-%m-%dT00:00:00+08:00"),
        "quality_status": rule.UNCOMPARED, "register_is_st": pd.Series(pd.NA, index=new.index, dtype="boolean"),
        "registration": rule.REGISTRATION, "published_at": now.isoformat(timespec="seconds"),
        "name_list": lists[-1].name, "register_read": Path(read["path"]).name})
    # The journal first: a row nobody recorded must never be in force.
    _replace(JOURNAL, lambda p: pd.concat([book, entries], ignore_index=True).to_parquet(p, index=False))

    unknown = out[out["state"].eq(STATE_UNKNOWN)]
    facts |= {"session_number": len(sessions), "rows": int(len(out) - len(unknown)),
              "st_rows": int(out["state"].eq(STATE_TRUE).sum()), "unknown_rows": int(len(unknown)),
              "unknown_securities": sorted(unknown["symbol"].unique())[:20], "name_list": lists[-1].name}
    earlier = {path: path.read_bytes() for path in (EVIDENCE, MANIFEST)}
    done = False
    try:
        st31.cmd_publish(argparse.Namespace(as_of=str(as_of.date())))
        manifest = json.loads(MANIFEST.read_text())
        if manifest["eng_st31"]["status"] != "PUBLISHED" or manifest["szse_register"] != read["path"]:
            raise Refused(f"ENG_ST31 publish: {manifest['eng_st31']['status']}, {manifest['szse_register']}")
        evidence = rule.splice(pd.read_parquet(EVIDENCE), out, calendar, as_of=as_of)
        _replace(EVIDENCE, lambda p: evidence.to_parquet(p, index=False))
        load_historical_st_evidence(EVIDENCE)              # refuses overlapping or late rows
        facts["seed_coverage"] = st31._seed_coverage(EVIDENCE, as_of)
        manifest["pit_evidence"]["rows"] = int(len(evidence))
        manifest["sz_backup"] = {"registration": rule.REGISTRATION, "state": "IN_USE", **facts}
        _replace(MANIFEST, lambda p: p.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str)))
        done = True
    finally:
        if not done:                                       # the last complete read stays in force
            for path, content in earlier.items():
                _replace(path, lambda p, c=content: p.write_bytes(c))


def cmd_reconcile(_args) -> int:
    book = journal()
    pending = rule.with_status(book, rule.UNCOMPARED)
    if not len(pending):
        if STATUS.exists():
            _write_status("NOT_IN_USE", wrong_rows=int(len(rule.wrong_rows(book))))
        return 0
    calendar, read = st31._calendar(), last_read()
    facts = {"register_read": read["path"], "register_read_at": read["read_at"].isoformat()}
    if read["read_at"] <= pd.to_datetime(pending["published_at"]).max():
        print("the register has not been read since the last backup row was published")
        return 0
    if read["lost"]:
        _write_status("READ_INCOMPLETE", **facts, uncompared_rows=int(len(pending)),
                      reasons=[f"the new read lacks {read['lost']} changes of earlier reads"])
        return EXIT_REFUSED
    settled = rule.settled_session(read["read_at"], calendar)
    truth = _truth(read["register"], pending["symbol"].unique(), calendar,
                   pending["trade_date"].min(), pending["trade_date"].max())
    judged = rule.compare(book, truth, settled)
    _replace(JOURNAL, lambda p: judged.to_parquet(p, index=False))
    wrong = rule.wrong_rows(judged)
    _write_status("ENDED" if len(wrong) else "NOT_IN_USE", **facts,
                  compared_rows=int(len(pending) - len(rule.with_status(judged, rule.UNCOMPARED))),
                  compared_sessions=sorted(str(d.date()) for d in pending["trade_date"].unique()),
                  wrong_rows=int(len(wrong)), wrong=_listing(wrong))
    return 0


def _listing(wrong: pd.DataFrame) -> list[dict]:
    return [{"symbol": r.symbol, "session": str(r.trade_date.date()), "published_is_st": bool(r.is_st),
             "register_is_st": bool(r.register_is_st)} for r in wrong.itertuples()]


def cmd_correct_panel(args) -> int:
    """Report the wrong rows; with --output write a corrected NEW version, never the live panel."""
    import catchup_panel_chunked as cu
    from quantagent.data.ashare.panel_version import read_from, sha256_file, write_version

    wrong = rule.wrong_rows(journal())
    held = rule.uncorrected(cu.PANEL, wrong)
    summary = {"wrong_rows": _listing(wrong), "still_wrong_in_panel": _listing(held)}
    if args.output and len(held):
        target = Path(args.output).resolve()
        if target.exists() or cu.PANEL.parent.resolve() in target.parents:
            raise SystemExit(f"refusing {target}: write a new file outside the live panel's folder")
        source_sha, start = sha256_file(cu.PANEL), held["trade_date"].min()
        keyed = read_from(cu.PANEL, start).set_index(["symbol", "trade_date"])
        where = pd.MultiIndex.from_frame(held[["symbol", "trade_date"]])
        keyed.loc[where, "is_st"] = held["register_is_st"].astype(bool).to_numpy()
        keyed.loc[where, "st_evidence_sha256"] = sha256_file(EVIDENCE)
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
    for name, func in (("enabled", cmd_enabled), ("publish", cmd_publish), ("reconcile", cmd_reconcile)):
        sub.add_parser(name).set_defaults(func=func)
    fix = sub.add_parser("correct-panel")
    fix.add_argument("--output", default=None, help="write a corrected NEW panel version here")
    fix.set_defaults(func=cmd_correct_panel)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
