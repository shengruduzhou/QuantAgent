#!/usr/bin/env python3
"""The measurement of ENG_ST33 (registration §5) on stored data; reads only, asks no site.

Every session from 2026-07-27 on is computed as it would have been the morning after, and
judged by the last stored read of the Shenzhen register. Rules: ``st_sz_backup``; the
daily commands are in ``u0_st_sz_backup.py``.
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

import u0_st_forward as st31  # noqa: E402
import u0_st_sz_backup as daily  # noqa: E402
from quantagent.data.ashare import st_forward as fwd  # noqa: E402
from quantagent.data.ashare import st_sz_backup as rule  # noqa: E402
from quantagent.data.ashare.st_announcements import STATE_TRUE, STATE_UNKNOWN  # noqa: E402


def _known(events, names, snapshots, list_obs, universe, calendar, session, *, variant: str):
    """Events, observations and the name lists, as available the morning after ``session``."""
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
    return events, pd.concat([list_obs, names], ignore_index=True), lists


def replay_runs(calendar, last, covered, *, variant: str = "rule") -> tuple[dict, dict]:
    """Forward rows as computed the morning after every session up to ``last``, and what the
    name lists of that session show (``None`` without a list: the rule would refuse)."""
    snapshots = st31._snapshots(st31._snapshot_files())
    snapshots["taken"] = [rule.china_time(t) for t in snapshots["retrieved_at"]]
    snapshots["evening"] = False                      # the replay ends before the first evening capture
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
        known, observed, lists = _known(events, names, snapshots, list_obs, universe, calendar,
                                         session, variant=variant)
        rows, _ = fwd.run_forward(universe=universe, events=known, observations=observed,
                                  calendar=calendar, as_of=session)
        runs[session] = rows.pivot(index="symbol", columns="trade_date", values="state")
        # condition 2: a list taken after the pre-open of the session
        listed[session] = rule.list_marks(lists, session, calendar) if lists["taken"].ge(
            session + rule.PRE_OPEN).any() else None
        print(variant, session.date(), "no list" if listed[session] is None else "list", flush=True)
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
            state = state.where(rule.confirmed_by_list(state, listed[session]))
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="a new folder")
    parser.add_argument("--variants", default="rule,next_day_notices,no_notices,no_notices_lists_only")
    args = parser.parse_args()
    calendar, read, out = st31._calendar(), daily.last_read(), Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give the replay a new folder")
    settled = rule.settled_session(read["read_at"], calendar)
    covered = rule.covered_securities(st31._master(), settled)
    before = calendar.sessions[calendar.sessions < rule.FIRST_SESSION][-1]
    truth = daily._truth(read["register"], covered, calendar, before, settled)
    report = {"registration": rule.REGISTRATION, "at": daily._now().isoformat(timespec="seconds"),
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


if __name__ == "__main__":
    raise SystemExit(main())
