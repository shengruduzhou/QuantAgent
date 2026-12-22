#!/usr/bin/env python3
"""Ask the vendor again for bars missing inside the FRESH window.

The catch-up only appends sessions after the panel's last date, so a session
the vendor had not published for one name on the day (or a name dropped by an
old bug) stayed a hole for ever. This script takes every gap that no dated
evidence explains, requests the name's bars once more, and adds exactly the
missing ones the vendor now has.

A name's answer is used only if it agrees with the bars the panel already holds
(same raw close and volume) and its units check out (amount / volume inside
[low, high]). A bar whose ST state is undated and has no value to carry is
found but not added. Sessions the vendor does not have stay MISSING_UNEXPLAINED; they
are asked again after ``REASK_DAYS``. No bar is ever inferred.

  repair_panel_holes.py                             plan only, no network
  repair_panel_holes.py --allow-network --output P  a new panel version
  repair_panel_holes.py --allow-network --apply     the live panel (06:00 chain)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import backfill_fresh_trailing_symbols as bf  # noqa: E402
import catchup_panel_chunked as cu  # noqa: E402
from quantagent.data.ashare.calendar_notices import last_published_session  # noqa: E402
from quantagent.data.ashare.panel_version import (  # noqa: E402
    PanelVersionError,
    read_from,
    sha256_file,
    write_version,
)
from quantagent.data.ashare.session_gaps import (  # noqa: E402
    GAP_UNEXPLAINED,
    classified_gaps,
    gap_summary,
    load_delisting_evidence,
    load_suspension_evidence,
)

SOURCE = "tickflow_hole_repair"
REASK_DAYS = 7
CONTEXT_BARS = 10
CONTEXT_DAYS = 60
BAR_COLUMNS = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"]
FLAG_COLUMNS = ["is_limit_up", "is_limit_down", "is_suspended"]
EXIT_LOCKED = 73


def find_holes(panel: pd.DataFrame, calendar: pd.DataFrame, extra_halt_dirs=()) -> pd.DataFrame:
    """Gaps since the FRESH start that no halt or delisting evidence explains."""
    recent = panel[panel["trade_date"] >= cu.COHORT_START - pd.Timedelta(days=CONTEXT_DAYS)]
    halts, covered = load_suspension_evidence([*extra_halt_dirs, *cu.SUSPENSION_DIRS])
    delistings = load_delisting_evidence(cu.DELISTINGS)
    dated = delistings.set_index("symbol")["effective_start"] if len(delistings) else None
    sessions = calendar.loc[calendar["is_open"].astype(bool), "trade_date"]
    return classified_gaps(recent[["symbol", "trade_date"]], sessions, halts, covered, dated,
                           cu.COHORT_START)


def due(holes: pd.DataFrame, asked: dict, now: pd.Timestamp) -> list[str]:
    """Names with an unexplained session the vendor has not recently denied having."""
    names = []
    for symbol, own in holes.groupby("symbol"):
        last = asked.get(symbol)
        if last and now - pd.Timestamp(last["asked_at"]) < pd.Timedelta(days=REASK_DAYS) \
                and set(own["trade_date"].dt.strftime("%Y-%m-%d")) <= set(last["absent"]):
            continue
        names.append(str(symbol))
    return names


def check_answer(kline: pd.DataFrame, own_bars: pd.DataFrame) -> str | None:
    """Why a vendor answer must not be used, or None."""
    if kline["trade_date"].duplicated().any():
        return "DUPLICATE_DATES"
    joined = own_bars.merge(kline, on="trade_date", suffixes=("", "_v"))
    if len(joined):
        if ((joined["close"] - joined["close_v"]).abs() > 1e-6).any():
            return "CLOSE_DISAGREES_WITH_PANEL"
        if ((joined["volume"] - joined["volume_v"]).abs() > 1e-3 * joined["volume"].abs()).any():
            return "VOLUME_DISAGREES_WITH_PANEL"
    traded = kline[kline["volume"] > 0]
    vwap = traded["amount"] / traded["volume"]
    if ((vwap < traded["low"] - 0.01) | (vwap > traded["high"] + 0.01)).any():
        return "UNITS_NOT_VERIFIED"
    return None


def normalise(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    frame = pd.DataFrame(raw).copy()
    if frame.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    frame["symbol"] = symbol
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    for column in BAR_COLUMNS[2:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["volume"] *= 100.0                                     # lots -> shares
    return frame[BAR_COLUMNS].sort_values("trade_date").reset_index(drop=True)


def request(names: list[str], holes: pd.DataFrame, calendar: pd.DataFrame, max_requests: int,
            fetch=None, sleep=time.sleep) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """One request per name at the vendor's rate limit; failures are reported."""
    if fetch is None:
        client = cu.rep._tf_client()

        def fetch(symbol, count):
            return cu.rep.fetch_with_retry(client, symbol, count=count)
    sessions = pd.to_datetime(calendar["trade_date"])
    today = pd.Timestamp.now().normalize()
    answers, failed = {}, []
    for index, symbol in enumerate(names[:max_requests]):
        if index:
            sleep(60.0 / bf.REQUESTS_PER_MINUTE)
        first = holes.loc[holes["symbol"] == symbol, "trade_date"].min()
        count = int(((sessions >= first) & (sessions <= today)).sum()) + CONTEXT_BARS
        raw = fetch(symbol, count)
        if raw is None:
            failed.append(symbol)
        else:
            answers[symbol] = normalise(raw, symbol)
    return answers, failed


def rows_to_add(panel: pd.DataFrame, holes: pd.DataFrame,
                answers: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, dict]]:
    verdicts: dict[str, dict] = {}
    parts = []
    window = panel[panel["trade_date"] >= cu.COHORT_START]
    for symbol, kline in answers.items():
        want = set(holes.loc[holes["symbol"] == symbol, "trade_date"])
        problem = check_answer(kline, window.loc[window["symbol"] == symbol, BAR_COLUMNS[1:]])
        if problem:
            verdicts[symbol] = {"verdict": problem, "wanted": len(want), "found": 0,
                                "absent": sorted(str(d.date()) for d in want)}
            continue
        found = kline[kline["trade_date"].isin(want) & (kline["volume"] > 0)
                      & kline[["open", "high", "low", "close"]].gt(0).all(axis=1)]
        parts.append(found)
        absent = sorted(str(d.date()) for d in want - set(found["trade_date"]))
        verdicts[symbol] = {"verdict": "FOUND_ALL" if not absent else
                            "FOUND_SOME" if len(found) else "VENDOR_HAS_NONE",
                            "wanted": len(want), "found": int(len(found)), "absent": absent}
    new = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=BAR_COLUMNS)
    return new, verdicts


def keep_attributable(panel: pd.DataFrame, new: pd.DataFrame,
                      evidence) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Leave out rows whose ST state nobody can state.

    Same rule as the trailing backfill: without dated ST evidence a row may only
    carry the value of the symbol's existing unknown-ST rows. A symbol without
    such rows keeps the hole for the undated sessions; its dated ones are added.
    """
    if not len(new):
        return new, {}
    _, refused = bf.split_symbols_without_st_value(panel, new, evidence)
    out = new["symbol"].isin(refused) & ~bf.coverage_mask(new, evidence.frame).to_numpy(dtype=bool)
    left = {str(symbol): sorted(str(d.date()) for d in own["trade_date"])
            for symbol, own in new[out].groupby("symbol")}
    return new[~out].reset_index(drop=True), left


def merge(panel: pd.DataFrame, history: pd.DataFrame, new: pd.DataFrame,
          answers: dict[str, pd.DataFrame], evidence) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel + new rows, and the flags of the bar after each hole recomputed.

    That bar's limit flags were derived from the close *before* the hole. Returns
    the merged panel and a before/after table of the changed flags. ``history``
    holds the ST columns of the concerned names over the whole panel.
    """
    new = bf.attach_st_or_unknown(history, new, evidence)
    # previous closes come from the vendor's own raw series: the panel's bars
    # before the window are not raw
    chain = pd.concat([answers[s] for s in sorted(set(new["symbol"]))], ignore_index=True)
    chain = chain.sort_values(["symbol", "trade_date"])
    chain["prev_close"] = chain.groupby("symbol")["close"].shift(1)
    chain["prev_date"] = chain.groupby("symbol")["trade_date"].shift(1)
    keys = ["symbol", "trade_date"]
    new = new.merge(chain[keys + ["prev_close"]], on=keys, how="left")
    new = cu.tradability_flags(new).drop(columns=["prev_close"])
    new["available_at"] = new["trade_date"] + pd.Timedelta(days=1)
    new["source"], new["source_type"], new["source_reliability"] = SOURCE, "vendor_api", 0.9
    new["point_in_time_valid"] = True
    for column in panel.columns:
        if column not in new.columns:
            new[column] = pd.NA
    merged = pd.concat([panel, new[list(panel.columns)]], ignore_index=True)
    if merged.duplicated(keys).any():
        raise SystemExit("repair rows collide with existing panel rows; refusing")

    after_hole = chain.merge(new[keys].rename(columns={"trade_date": "prev_date"}),
                             on=["symbol", "prev_date"])[keys + ["prev_close"]]
    old = merged.reset_index().merge(after_hole, on=keys)
    old = old[old["source"] != SOURCE]
    fresh = cu.tradability_flags(old.copy())
    changes = []
    for column in FLAG_COLUMNS:
        before, after = old[column].astype(float), fresh[column].astype(float)
        moved = before != after
        changes.append(pd.DataFrame({"symbol": old["symbol"], "trade_date": old["trade_date"],
                                     "column": column, "before": before, "after": after})[moved])
        merged.loc[old["index"][moved], column] = after[moved].to_numpy()
    merged = merged.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    return merged, pd.concat(changes, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=None, help="read runtime/ from this checkout")
    ap.add_argument("--extra-halt-dir", action="append", default=[])
    ap.add_argument("--delisting-table", action="append", default=[])
    ap.add_argument("--allow-network", action="store_true")
    ap.add_argument("--max-requests", type=int, default=60)
    ap.add_argument("--output", default=None, help="write a NEW panel version here")
    ap.add_argument("--apply", action="store_true", help="replace the live panel atomically")
    ap.add_argument("--record-dir", default=None,
                    help="request ledger, added rows and report (default: <panel dir>/hole_repair)")
    ap.add_argument("--historical-st-path", default=cu.default_historical_st_path())
    args = ap.parse_args()
    if args.repo_root:
        bf.rebind_repo(Path(args.repo_root))
    cu.DELISTINGS = [*cu.DELISTINGS, *map(Path, args.delisting_table)]
    if args.output:
        bf.check_output_path(Path(args.output), cu.PANEL)
    records = Path(args.record_dir) if args.record_dir else cu.PANEL.parent / "hole_repair"
    ledger_path = records / "requests.json"
    lock = cu._acquire_staging_lock(cu.STAGING) if args.apply else None
    if args.apply and lock is None:
        print("the catch-up holds the staging lock; not repairing now")
        return EXIT_LOCKED

    evidence = cu._load_required_st_evidence(args.historical_st_path)
    calendar = pd.read_parquet(cu.CALENDAR)
    # an ended calendar would undercount the bars to request and record bars the
    # vendor has as absent
    last_published_session(calendar)
    panel_sha = sha256_file(cu.PANEL)
    start = cu.COHORT_START - pd.Timedelta(days=CONTEXT_DAYS)
    panel = read_from(cu.PANEL, start)        # holes, bars and flags all lie after this
    gaps = find_holes(panel, calendar, map(Path, args.extra_halt_dir))
    holes = gaps[gaps["classification"] == GAP_UNEXPLAINED]
    asked = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    names = due(holes, asked, now)
    report: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "panel_sha256": panel_sha, "limit_rule": cu.window_limit_rule(), "gaps": gap_summary(gaps),
                    "unexplained_sessions": int(len(holes)),
                    "unexplained_symbols": int(holes["symbol"].nunique()), "due": names,
                    "mode": "plan"}
    if args.allow_network and names:
        report["mode"] = "repair"
        answers, failed = request(names, holes, calendar, args.max_requests)
        new, verdicts = rows_to_add(panel, holes, answers)
        # the ST value to carry may be older than the loaded part
        history = pd.read_parquet(cu.PANEL, columns=["symbol", "trade_date", "is_st", "is_st_provenance"],
                                  filters=[("symbol", "in", sorted(set(new["symbol"])))]
                                  ) if len(new) else None
        new, undated = keep_attributable(history, new, evidence)
        for symbol, days in undated.items():
            verdicts[symbol]["found"] -= len(days)
            verdicts[symbol].update(verdict="BAR_FOUND_BUT_ST_UNDATED", no_dated_st=days,
                                    absent=sorted({*verdicts[symbol]["absent"], *days}))
        report.update(request_failed=failed, verdicts=verdicts, rows_added=int(len(new)))
        stamp = f"{datetime.now():%Y%m%dT%H%M%S}"
        records.mkdir(parents=True, exist_ok=True)
        if len(new) and (args.output or args.apply):
            merged, flags = merge(panel, history, new, answers, evidence)
            added = merged[merged["source"] == SOURCE].merge(new[["symbol", "trade_date"]])
            added.to_parquet(records / f"added_{stamp}.parquet", index=False)
            flags.to_parquet(records / f"flags_changed_{stamp}.parquet", index=False)
            report["flags_changed"] = int(len(flags))
            target = Path(args.output) if args.output else cu.PANEL
            report["output"] = str(target)
            report["output_sha256"] = write_version(cu.PANEL, target, start, merged,
                                                    source_sha=panel_sha, added=new, changed=flags)
        for symbol, verdict in verdicts.items():
            asked[symbol] = {"asked_at": now.isoformat(timespec="seconds"),
                             "verdict": verdict["verdict"], "absent": verdict["absent"]}
        tmp = ledger_path.with_name(f".{ledger_path.name}.tmp-{os.getpid()}")
        tmp.write_text(json.dumps(asked, indent=1, sort_keys=True))
        os.replace(tmp, ledger_path)
        (records / f"report_{stamp}.json").write_text(json.dumps(report, indent=1, default=str))
    if lock is not None:
        lock.close()
    print(json.dumps(report, indent=1, default=str, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
