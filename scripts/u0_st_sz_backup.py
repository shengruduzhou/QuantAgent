#!/usr/bin/env python3
"""Backup rows for the Shenzhen ST register while www.szse.cn does not answer (ENG_ST33).

  enabled        exit 0 if configs/st_sz_backup.json turns the backup on, else 1
  publish        the register was not read today: check every condition of the
                 registration, publish ENG_ST31's Shanghai/Beijing rows (unchanged code)
                 and add the Shenzhen rows of the interruption; or change nothing (exit 3)
  reconcile      the register was read: compare every published backup row with it
  correct-panel  list wrong backup rows still in the FRESH panel; --output writes a corrected copy
  replay         the registration's measurement on stored data (reads only)

No command asks any site. Rules: docs/research/preregistrations/ENG_ST33_preregistration.md.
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


def _with_status(book: pd.DataFrame, status: str) -> pd.DataFrame:
    return book[book["quality_status"].eq(status)] if len(book) else book


def wrong_rows(book: pd.DataFrame) -> pd.DataFrame:
    """Contradicted rows of this registration; any of them has ended the backup."""
    wrong = _with_status(book, rule.CONTRADICTED)
    return wrong[wrong["registration"].eq(rule.REGISTRATION)] if len(wrong) else wrong


def last_read() -> dict:
    """The newest register read, and how many changes of the one before it lacks."""
    reads = sorted(st31.ST30_CACHE.glob("szse_register_*.parquet"))
    if len(reads) < 2:
        raise SystemExit("fewer than two stored register reads; completeness cannot be shown")
    register = pd.read_parquet(reads[-1])
    history = [pd.read_parquet(p.with_name(p.name.replace("szse_register_", "szse_name_history_")))
               for p in reads[-2:]]
    return {"path": str(reads[-1]), "register": register,
            "read_at": pd.Timestamp(register["retrieved_at"].iloc[0]),
            "lost": rule.lost_changes(*history)}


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


def cmd_publish(args) -> int:
    if not is_enabled():
        print(f"{rule.REGISTRATION} is switched off ({CONFIG})")
        return EXIT_REFUSED
    now, calendar = _now(), st31._calendar()
    as_of = pd.Timestamp(st31._default_as_of())
    read = last_read()
    settled = rule.settled_session(read["read_at"], calendar)
    sessions = rule.interruption(settled, as_of, calendar)
    facts = {"register_read": read["path"], "register_read_at": read["read_at"].isoformat(),
             "settled_through": str(settled.date()), "as_of": str(as_of.date()),
             "sessions": [str(s.date()) for s in sessions], "limit": rule.MAX_SESSIONS}

    def refuse(reasons: list[str]) -> int:
        _write_status("REFUSED", **facts, reasons=reasons)
        return EXIT_REFUSED

    book = journal()
    if len(wrong_rows(book)):
        return refuse([f"{rule.REGISTRATION} ended: {len(wrong_rows(book))} published rows were wrong"])
    if not len(sessions):
        return refuse(["the last complete read already covers every session up to the as-of date"])
    lists = st31._snapshot_files()
    names = st31._snapshots(lists[-1:])
    reasons = [f"the last read lacks {read['lost']} changes of the read before"] if read["lost"] else []
    reasons += rule.limit_problems(sessions)
    reasons += rule.name_list_problems(names["retrieved_at"].iloc[0] if len(names) else None, now, sessions[-1])
    reasons += rule.crawl_problems(_crawl_markers(settled, now), now)
    reasons += _notice_text_problems(settled)
    if reasons:
        return refuse(reasons)

    _, rows, _ = st31._production(calendar, as_of, exchanges=("SZSE",))
    covered = rule.covered_securities(st31._master(), settled)
    rows = rows[rows["symbol"].isin(covered)]
    truth = _truth(read["register"], covered, calendar, rule.FIRST_SESSION, as_of)
    pending = _with_status(book, rule.UNCOMPARED)
    gone = rule.withdrawn(pending, rows) if len(pending) else pending
    reasons = rule.agreement_problems(rows, truth, settled)
    reasons += [f"{r.symbol} {r.trade_date.date()} was published as {'ST' if r.is_st else 'not ST'}, "
                f"today it is {r.state}" for r in gone.itertuples()]
    if reasons:
        return refuse(reasons)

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
            return refuse([f"ENG_ST31 publish: {manifest['eng_st31']['status']}, {manifest['szse_register']}"])
        evidence = rule.splice(pd.read_parquet(EVIDENCE), out, calendar, as_of=as_of)
        _replace(EVIDENCE, lambda p: evidence.to_parquet(p, index=False))
        load_historical_st_evidence(EVIDENCE)              # refuses overlapping or late rows
        facts["seed_coverage"] = st31._seed_coverage(EVIDENCE, as_of)
        manifest["pit_evidence"]["rows"] = int(len(evidence))
        manifest["sz_backup"] = {"registration": rule.REGISTRATION, "state": "IN_USE", **facts}
        _replace(MANIFEST, lambda p: p.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str)))
        done = True
    except (Exception, SystemExit) as exc:
        return refuse([f"{type(exc).__name__}: {str(exc)[:300]}"])
    finally:
        if not done:                                       # the last complete read stays in force
            for path, content in earlier.items():
                _replace(path, lambda p, c=content: p.write_bytes(c))
    _write_status("IN_USE", **facts)
    return 0


def cmd_reconcile(_args) -> int:
    book = journal()
    pending = _with_status(book, rule.UNCOMPARED)
    if not len(pending):
        if STATUS.exists():
            _write_status("NOT_IN_USE", wrong_rows=int(len(wrong_rows(book))))
        return 0
    calendar, read = st31._calendar(), last_read()
    facts = {"register_read": read["path"], "register_read_at": read["read_at"].isoformat()}
    if read["read_at"] <= pd.to_datetime(pending["published_at"]).max():
        print("the register has not been read since the last backup row was published")
        return 0
    if read["lost"]:
        _write_status("READ_INCOMPLETE", **facts, uncompared_rows=int(len(pending)),
                      reasons=[f"the new read lacks {read['lost']} changes of the read before"])
        return EXIT_REFUSED
    settled = rule.settled_session(read["read_at"], calendar)
    truth = _truth(read["register"], pending["symbol"].unique(), calendar,
                   pending["trade_date"].min(), pending["trade_date"].max())
    judged = rule.compare(book, truth, settled)
    _replace(JOURNAL, lambda p: judged.to_parquet(p, index=False))
    wrong = wrong_rows(judged)
    _write_status("ENDED" if len(wrong) else "NOT_IN_USE", **facts,
                  compared_rows=int(len(pending) - len(_with_status(judged, rule.UNCOMPARED))),
                  compared_sessions=sorted(str(d.date()) for d in pending["trade_date"].unique()),
                  wrong_rows=int(len(wrong)), wrong=_listing(wrong))
    return 0


def _listing(wrong: pd.DataFrame) -> list[dict]:
    return [{"symbol": r.symbol, "session": str(r.trade_date.date()), "published_is_st": bool(r.is_st),
             "register_is_st": bool(r.register_is_st)} for r in wrong.itertuples()]


def uncorrected(panel_path: Path, wrong: pd.DataFrame) -> pd.DataFrame:
    """The wrong backup rows that the panel still holds with the wrong state."""
    if not len(wrong):
        return wrong
    panel = pd.read_parquet(panel_path, columns=[*rule.KEYS, "is_st"],
                            filters=[("trade_date", ">=", wrong["trade_date"].min())])
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    held = wrong.merge(panel.rename(columns={"is_st": "panel_is_st"}), on=rule.KEYS, how="inner")
    return held[held["panel_is_st"].astype(bool).ne(held["register_is_st"].astype(bool))]


def cmd_correct_panel(args) -> int:
    """Report the wrong rows; with --output write a corrected NEW version, never the live panel."""
    import catchup_panel_chunked as cu
    from quantagent.data.ashare.panel_version import read_from, sha256_file, write_version

    wrong = wrong_rows(journal())
    held = uncorrected(cu.PANEL, wrong)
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


# ---------------------------------------------------------------------------
# Measurement (registration §5)
# ---------------------------------------------------------------------------

def _known(events, names, snapshots, list_obs, universe, calendar, session, *, variant: str):
    """Events, observations and the newest name list, as available the morning after ``session``."""
    morning = calendar.next_session_after(session)
    cutoff = morning if variant == "next_day_notices" else session
    lists = snapshots[snapshots["taken"].lt(morning + rule.PRE_OPEN)]
    events = events[events["announcement_date"].le(cutoff)]
    names = names[names["observed_at"].le(cutoff)]
    if variant.startswith("no_notices"):              # none from the day of the first name list on
        first = snapshots["taken"].min().normalize()
        events = events[events["announcement_date"].lt(first)]
        if variant == "no_notices_lists_only":
            names = names[names["observed_at"].lt(first)]
    list_obs = list_obs[list_obs["ref"].isin(lists["snapshot_file"])]
    since = st31._a0_time().tz_convert(None).normalize() - pd.Timedelta(days=st31.EVENT_LOOKBACK_DAYS)
    active = st31._active(universe, events, list_obs, since=since)
    names = names[names["source"].ne("cninfo:company") | names["symbol"].isin(active)]
    newest = lists[lists["taken"].eq(lists["taken"].max())] if len(lists) else lists
    return events, pd.concat([list_obs, names], ignore_index=True), newest


def replay_runs(calendar, last, covered, *, variant: str = "rule") -> tuple[dict, dict]:
    """Forward rows as computed the morning after every session up to ``last``."""
    snapshots = st31._snapshots(st31._snapshot_files())
    snapshots["taken"] = [rule.china_time(t) for t in snapshots["retrieved_at"]]
    universe = st31._universe(("SZSE",), snapshots.iloc[:0], calendar)
    universe = universe[universe["symbol"].isin(covered)]
    events, notice_names = st31._events()
    events = events[events["symbol"].isin(covered)]
    names = pd.concat([notice_names, st31._company_name_obs("prod")], ignore_index=True)
    names = names[names["symbol"].isin(covered)]
    list_obs = st31._snapshot_obs(snapshots[snapshots["symbol"].isin(covered)], st31._a0_time())
    first_list = snapshots["taken"].min().normalize()
    runs, listed = {}, {}
    for session in rule.interruption(rule.FIRST_SESSION - pd.Timedelta(days=1), last, calendar):
        if variant.startswith("no_notices") and session < first_list:
            continue
        known, observed, newest = _known(events, names, snapshots, list_obs, universe, calendar,
                                         session, variant=variant)
        rows, _ = fwd.run_forward(universe=universe, events=known, observations=observed,
                                  calendar=calendar, as_of=session)
        runs[session] = rows.pivot(index="symbol", columns="trade_date", values="state")
        # condition 2: a list taken after the pre-open of the session
        listed[session] = (set(newest["symbol"]) if len(newest)
                           and newest["taken"].iloc[0] >= session + rule.PRE_OPEN else None)
        print(variant, session.date(), "list" if listed[session] else "no list", flush=True)
    return runs, listed


def _flips(truth: pd.DataFrame) -> pd.DataFrame:
    ordered = truth.sort_values(rule.KEYS)
    before = ordered.groupby("symbol")["truth"].shift(1)
    return ordered[before.notna() & ordered["truth"].ne(before)]


def score(runs: dict, listed: dict, truth: pd.DataFrame) -> dict:
    """Judge the rows of every run, and every interruption that starts after a session."""
    wide = truth.pivot(index="symbol", columns="trade_date", values="truth")
    flips = _flips(truth)
    per_session, replays = {}, []
    for session, states in runs.items():
        state = states[session].reindex(wide.index)
        if listed[session] is not None:
            state = state.where(state.index.isin(listed[session]))
        state, true = state.fillna(STATE_UNKNOWN), wide[session]
        emitted = state.ne(STATE_UNKNOWN)
        wrong = emitted & state.eq(STATE_TRUE).ne(true)
        changed = flips.loc[flips["trade_date"].eq(session), "symbol"]
        per_session[session] = {
            "name_list": listed[session] is not None, "rows": int(len(state)),
            "wrong": sorted(state.index[wrong]), "no_row": int((~emitted).sum()),
            "no_row_securities": sorted(state.index[~emitted])[:20], "changes": int(len(changed)),
            "changes_on_the_day": int((emitted & ~wrong)[changed].sum()),
            "changes_unknown": int((~emitted)[changed].sum()), "changes_wrong": int(wrong[changed].sum())}
    ordered = sorted(runs)
    for read in ordered[:-1]:
        window = [s for s in ordered if s > read][:rule.MAX_SESSIONS]
        past = [s for s in ordered if s <= read]
        disagree = withdrawn = 0
        for run in window:
            seen = runs[run].reindex(wide.index)
            known = seen[past].isin([STATE_TRUE, "FALSE"])
            disagree += int((known & seen[past].eq(STATE_TRUE).ne(wide[past])).to_numpy().sum())
            for earlier in (s for s in window if s < run):
                published = runs[earlier][earlier].reindex(wide.index)
                withdrawn += int((published.isin([STATE_TRUE, "FALSE"]) & published.ne(seen[earlier])).sum())
        total = {k: sum(per_session[s][k] for s in window)
                 for k in ("rows", "no_row", "changes", "changes_on_the_day")}
        replays.append({
            "last_read": str(read.date()), "sessions": len(window), **total,
            "name_list_throughout": all(per_session[s]["name_list"] for s in window),
            "wrong_rows": sum(len(per_session[s]["wrong"]) for s in window),
            "contradictions_at_start": disagree, "withdrawn_rows": withdrawn,
            "wrong_rows_if_last_state_is_carried_on": sum(int(wide[s].ne(wide[read]).sum())
                                                          for s in window)})

    def part(keep) -> dict:
        chosen = [v for v in per_session.values() if keep(v)]
        longest = current = 0
        for value in chosen:
            current = 0 if value["wrong"] else current + 1
            longest = max(longest, current)
        total = {k: sum(v[k] for v in chosen) for k in
                 ("rows", "no_row", "changes", "changes_on_the_day", "changes_unknown", "changes_wrong")}
        return {"sessions": len(chosen), **total, "wrong_rows": sum(len(v["wrong"]) for v in chosen),
                "longest_run_without_error": longest, "sessions_over_6": len(chosen) // 6}
    parts = {"all": part(lambda v: True), "with_name_list": part(lambda v: v["name_list"]),
             "without_name_list": part(lambda v: not v["name_list"])}
    total = parts["all"]
    return {"parts": parts, "acceptance": {
        "B1_no_wrong_row": total["wrong_rows"] == 0,
        "B2_rows_missing_at_most_half_percent": total["no_row"] <= 0.005 * total["rows"],
        "B3_changes_on_the_day_or_unknown":
            total["changes"] == total["changes_on_the_day"] + total["changes_unknown"],
        "B4_no_row_withdrawn": all(r["withdrawn_rows"] == 0 for r in replays),
        "condition_4_at_every_start": all(r["contradictions_at_start"] == 0 for r in replays)},
        "sessions": {str(s.date()): v for s, v in per_session.items()}, "replays": replays}


def _first_seen(flips: pd.DataFrame) -> list[dict]:
    """For each change: the first name list and the first stored register read showing it."""
    lists = [(f.name, st31._snapshots([f]).set_index("symbol")["name"].map(fwd.is_marked))
             for f in st31._snapshot_files()]
    reads = []
    for path in sorted(st31.ST30_CACHE.glob("szse_register_*.parquet")):
        frame = pd.read_parquet(path)
        reads.append((str(rule.china_time(frame["retrieved_at"].iloc[0]))[:19], frame))
    out = []
    for change in flips.itertuples():
        def read_shows(frame) -> bool:
            own = frame[frame["symbol"].eq(change.symbol)]
            starts, ends = pd.to_datetime(own["effective_start"]), pd.to_datetime(own["effective_end"])
            inside = (starts.le(change.trade_date) & (ends.isna() | ends.gt(change.trade_date))).any()
            return bool(inside) == bool(change.truth)
        out.append({"symbol": change.symbol, "session": str(change.trade_date.date()),
                    "to": "ST" if change.truth else "not ST",
                    "first_name_list": next((n for n, marked in lists
                                             if marked.get(change.symbol) == change.truth), None),
                    "first_register_read": next((t for t, f in reads if read_shows(f)), None)})
    return out


def cmd_replay(args) -> int:
    calendar, read, out = st31._calendar(), last_read(), Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give the replay a new folder")
    settled = rule.settled_session(read["read_at"], calendar)
    covered = rule.covered_securities(st31._master(), settled)
    before = calendar.sessions[calendar.sessions < rule.FIRST_SESSION][-1]
    truth = _truth(read["register"], covered, calendar, before, settled)
    report = {"registration": rule.REGISTRATION, "at": _now().isoformat(timespec="seconds"),
              "code_commit": st31._git("rev-parse", "HEAD"),
              "uncommitted": st31._git("status", "--porcelain"),
              "register_read": read["path"], "settled_through": str(settled.date()),
              "securities": len(covered), "limit": rule.MAX_SESSIONS, "variants": {}}
    for variant in args.variants.split(","):
        runs, listed = replay_runs(calendar, settled, covered, variant=variant)
        report["variants"][variant] = score(runs, listed, truth)
    report["changes"] = _first_seen(_flips(truth))
    histories = sorted(st31.ST30_CACHE.glob("szse_name_history_*.parquet"))
    report["register_reads"] = {"stored": len(histories), "lost_changes": sum(
        rule.lost_changes(pd.read_parquet(a), pd.read_parquet(b)) for a, b in zip(histories, histories[1:]))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "replay.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    for variant, result in report["variants"].items():
        print(variant, json.dumps({"parts": result["parts"], "acceptance": result["acceptance"]}, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, func in (("enabled", cmd_enabled), ("publish", cmd_publish), ("reconcile", cmd_reconcile)):
        sub.add_parser(name).set_defaults(func=func)
    fix = sub.add_parser("correct-panel")
    fix.add_argument("--output", default=None, help="write a corrected NEW panel version here")
    fix.set_defaults(func=cmd_correct_panel)
    rp = sub.add_parser("replay")
    rp.add_argument("--output", required=True)
    rp.add_argument("--variants", default="rule,next_day_notices,no_notices,no_notices_lists_only")
    rp.set_defaults(func=cmd_replay)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
