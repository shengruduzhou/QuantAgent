#!/usr/bin/env python3
"""The month-end lists of FUND_F33 (docs/research/preregistrations/FUND_F33_preregistration.md).

  prove    rebuild the last registered lists of FUND_C33 with this program; every name must be the same
  inputs   the dated inputs of one signal day, each in a new folder (industry, shares, reports, listing dates, ST)
  list     both lists of one signal day, written once into the hash-chained ledger
  status   which lists exist, when they were made, what they rest on, what is missing for the next one

A list counts only if the document is REGISTERED, this code passed ``prove``, the day is a month's last
session and the next session has not opened. ``list --practice`` needs none of that; it goes to a ledger
of its own and never counts. No return is computed here, and no price after the signal day is read.

Exit codes: 0 done; 2 network not allowed; 3 refused; 73 another run holds the lock.
"""
from __future__ import annotations

import argparse
import fcntl
import functools
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import u0_eod_snapshot  # noqa: E402
import u0_fundamentals  # noqa: E402
import u0_fundamentals_build as fundamentals_build  # noqa: E402
from quantagent.data.ashare import disclosures, industry_sw, share_capital  # noqa: E402
from quantagent.data.ashare.fetch_window import JST, paused_reason  # noqa: E402
from quantagent.data.ashare.fundamental_sources import CNINFO_CATEGORIES, CninfoDisclosureSource  # noqa: E402
from quantagent.data.ashare.http import HOST_MIN_INTERVAL, RETRY_OK, HttpClient, utc_now  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.research import fund_c33 as rules  # noqa: E402
from quantagent.research import fund_forward as forward  # noqa: E402
from quantagent.research.trial_ledger import TrialLedger, config_hash, current_git_hash  # noqa: E402

RUNTIME = Path("/home/shanhefu/QuantAgent/runtime")
DATA = RUNTIME / "data"
U0 = DATA / "u0"
BOOK = RUNTIME / "paper/fund_forward"
REGISTERED_RUN = RUNTIME / "archives/audits/cycle33/fund_c33_run/lists"
DOC = REPO / "docs/research/preregistrations/FUND_F33_preregistration.md"
#: everything the names follow from besides the inputs; a proof holds for exactly these files and versions
CODE = [REPO / p for p in (
    "scripts/fund_forward.py", "src/quantagent/research/fund_forward.py", "src/quantagent/research/fund_c33.py",
    "src/quantagent/data/ashare/slow_characteristics.py", "src/quantagent/data/ashare/share_capital.py",
    "src/quantagent/data/ashare/industry_sw.py")]
RUN_ID, FAMILY = "FUND_F33", "fund_forward_book"
BOOKS = ("strategy", "benchmark")
MAX_AGE_DAYS = 35                              # section 4: an older industry or share table gives no list
BASE_COVERED = {rules.TABLES: "2026-12-22"}    # last day of the announcement windows behind the registered tables
OVERLAP_DAYS = 10                              # asked again, in case a filing appeared late in cninfo's index
PERIODIC = ("annual", "semiannual", "q1", "q3")


class Refused(SystemExit):
    def __init__(self, reason: str):
        print(f"REFUSED: {reason}", flush=True)
        super().__init__(3)


def now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(tz=JST)).tz_convert(forward.SHANGHAI)


def write_new(path: Path, payload: dict) -> None:
    with path.open("x") as handle:
        json.dump(payload, handle, indent=1, ensure_ascii=False, default=str)


def sessions() -> pd.DatetimeIndex:
    u0_eod_snapshot.U0 = U0
    return u0_eod_snapshot.open_sessions()


def ledger(practice: bool = False) -> TrialLedger:
    return TrialLedger(BOOK / ("practice.jsonl" if practice else "ledger.jsonl"))


def entries(kind: str, practice: bool = False) -> list[dict]:
    return [r for r in ledger(practice).read(FAMILY) if r["trial_id"].startswith(f"{RUN_ID}:{kind}")]


def record(kind: str, name: str, config: str, window: dict, metrics: dict, verdict: str, practice: bool = False) -> dict:
    return ledger(practice).record_trial(FAMILY, f"{RUN_ID}:{kind}:{name}", "scripts/fund_forward.py", current_git_hash(), config,
                                         window, metrics, verdict, trials=0)


def fingerprint() -> dict:
    return {"code": {str(p.relative_to(REPO)): hash_file(p) for p in CODE},
            "versions": {"python": platform.python_version(), **{n: version(n) for n in ("numpy", "pandas", "pyarrow")}}}


def uncommitted() -> str:
    return subprocess.run(["git", "status", "--porcelain", "--", "docs/research", "src", "scripts", "configs"], cwd=REPO,
                          capture_output=True, text=True, check=True).stdout.strip()


@contextmanager
def alone():
    BOOK.mkdir(parents=True, exist_ok=True)
    with (BOOK / ".lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another fund_forward run holds the lock")
            raise SystemExit(73) from None
        yield


# -- prove -----------------------------------------------------------------------------------------
def cmd_prove(args) -> None:
    """The forward program on the certified panel, day by day, against the lists of the registered run."""
    code, dirty = fingerprint(), uncommitted()              # before the work: what is certified is what was loaded
    wanted, given = {}, json.loads((REGISTERED_RUN / "lists.json").read_text())["files"]
    for which in BOOKS:
        path = REGISTERED_RUN / f"main_{which}.parquet"
        if hash_file(path) != given[path.name]:
            raise Refused(f"{path} is not the list the registered run wrote")
        wanted[which] = pd.read_parquet(path).groupby("trade_date")["symbol"].agg(set)
    days = pd.DatetimeIndex(wanted["strategy"].index)[-args.last:]
    earlier = pd.DatetimeIndex(wanted["strategy"].index)[:-args.last]
    held = wanted["strategy"][earlier[-1]] if len(earlier) else set()
    rules.guard(days[0], rules.LAST_DAY)
    calendar = sessions()
    tables = {"industry": pd.read_parquet(U0 / "pit/industry_sw/industry_sw.parquet"),
              "shares": pd.read_parquet(U0 / "pit/share_capital/share_capital.parquet"),
              "listing": pd.read_parquet(U0 / "security_master.parquet")}
    folder = U0 / "fundamentals" / rules.TABLES
    last = [("available_at", "<=", rules.LAST_DAY)]
    reports, readings = (pd.read_parquet(folder / f"{n}.parquet", filters=last) for n in ("periodic_reports", "first_reported_values"))
    panel, compared = ds.dataset(str(DATA / rules.MAIN.panel)), []
    for day in days:
        span, field = forward.window(day, calendar), ds.field("trade_date")
        rows = panel.to_table(columns=forward.PRICE_COLUMNS, filter=(field >= span[0]) & (field <= day)).to_pandas()
        market = forward.day_market(rows, day, forward.next_session(day, calendar), **tables)
        books = forward.day_books(market, forward.day_items(market, reports, readings), held)
        names = {which: set(books.names(market, which)["symbol"]) for which in BOOKS}
        compared.append({"day": str(day.date()), **{w: len(names[w]) for w in BOOKS},
                         **{f"{w}_differ": len(names[w] ^ wanted[w][day]) for w in BOOKS}})
        held = names["strategy"]
        print(compared[-1], flush=True)
    differ = sum(row[f"{w}_differ"] for row in compared for w in BOOKS)
    if fingerprint() != code:
        raise Refused("the code changed while the proof ran")
    verdict = "PASS" if not differ and len(days) >= 24 and not dirty else "NOT A PROOF"
    if not dirty:
        with alone():
            record("proof", str(len(entries("proof")) + 1), config_hash(code), {"start": compared[0]["day"], "end": compared[-1]["day"]},
                   {"signal_days": len(days), "names_that_differ": differ, "panel": hash_file(DATA / rules.MAIN.panel),
                    "registered_lists": given["main_strategy.parquet"], **code}, verdict)
    print(json.dumps({"signal_days": len(days), "names_that_differ": differ, "verdict": verdict,
                      "uncommitted": dirty.splitlines()[:5]}, indent=1))
    if verdict != "PASS":
        raise SystemExit(3)


# -- inputs ----------------------------------------------------------------------------------------
def input_folders(signal: pd.Timestamp) -> tuple[Path, Path]:
    """(industry, shares, listing dates, ST), (statements); one pair per signal day."""
    return U0 / f"pit_{signal.date()}_fund_forward", U0 / "fundamentals" / f"fwd_{signal:%Y%m%d}"


def step(folder: Path, name: str, build) -> None:
    """One input: ``build`` fills a temporary folder and returns the notes; it appears whole or not at all."""
    target = folder / name
    if target.exists():
        print(f"{name}: already there, {len(checked(target)['files'])} files verified", flush=True)
        return
    begun, partial = time.monotonic(), folder / f".{name}.partial-{now():%H%M%S}"
    partial.mkdir(parents=True)
    try:
        notes = build(partial)
    except BaseException:                      # raw answers stay in ``_raw`` beside it; a half table does not
        shutil.rmtree(partial)
        raise
    write_new(partial / "manifest.json", {"input": name, "retrieved_at": utc_now(), "seconds": round(time.monotonic() - begun, 1), **notes,
              "files": {p.relative_to(partial).as_posix(): hash_file(p) for p in sorted(partial.rglob("*")) if p.is_file()}})
    partial.rename(target)
    print(f"{name}: {json.dumps(notes, ensure_ascii=False, default=str)} ({time.monotonic() - begun:.0f} s)", flush=True)


def checked(folder: Path) -> dict:
    """The manifest of a finished input whose files are the ones it names."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if damaged := [n for n, digest in manifest["files"].items() if not (folder / n).exists() or hash_file(folder / n) != digest]:
        raise Refused(f"{folder} was changed after it was written: {damaged[:3]}")
    return manifest


def registered_days() -> tuple[pd.DatetimeIndex, pd.Index]:
    f = pd.read_parquet(REGISTERED_RUN / "main_benchmark.parquet", columns=["trade_date", "symbol"])
    return pd.DatetimeIndex(np.sort(f["trade_date"].unique()))[-24:], pd.Index(np.sort(f["symbol"].unique()))


def fetch_industry(folder: Path) -> dict:
    """Shenwan's whole change list as of today; rules of ``scripts/u0_industry_sw.py``, without its cut-off."""
    client = HttpClient(timeout=60, max_attempts=8, follow_redirects=False, max_bytes=industry_sw.MAX_FILE_BYTES)
    raw = {name: industry_sw.download(client, name) for name in industry_sw.FILES}
    (folder / "_raw").mkdir()
    for name, (content, _) in raw.items():
        (folder / "_raw" / industry_sw.FILES[name]).write_bytes(content)
    before = json.loads((U0 / "pit/industry_sw/manifest.json").read_text())["extra"]["vendor_rows"]
    history = industry_sw.parse_history(raw["history"][0])
    if len(history) < before:
        raise Refused(f"the vendor served {len(history)} industry rows, fewer than the {before} it had before")
    codes = dict(zip((s := pd.read_parquet(U0 / "security_master.parquet")["symbol"]).str[:6], s))
    table = industry_sw.build_intervals(history.assign(symbol=history["code"].map(codes)).dropna(subset=["symbol"]),
                                        {k: industry_sw.parse_level1(raw[k][0]) for k in ("SW2014", "SW2021")})
    table = table.assign(source="swsresearch", source_endpoint=industry_sw.BASE_URL + industry_sw.FILES["history"],
                         retrieved_at=raw["history"][1], quality_status=RETRY_OK)[industry_sw.COLUMNS]
    table.to_parquet(folder / "industry_sw.parquet", index=False)
    days, names = registered_days()
    old = pd.read_parquet(U0 / "pit/industry_sw/industry_sw.parquet")
    then, now_ = (np.array([*labels, "unknown"])[code] for code, labels in (industry_sw.industry_codes(t, days, names) for t in (old, table)))
    return {"vendor_rows": len(history), "newest_inclusion": history["inclusion"].max(),
            "name_days_changed_in_the_last_24_registered_months": int((then != now_).sum())}


def fetch_shares(signal: pd.Timestamp):
    def build(folder: Path) -> dict:
        """The vendor's whole history, some weeks ahead: rows count from their own ``available_at``."""
        client = HttpClient(timeout=30, max_attempts=4, follow_redirects=False, max_bytes=share_capital.MAX_PAGE_BYTES)
        ends = [("1984-01-01", "1999-12-31"), *((f"{y}-01-01", f"{y}-12-31") for y in range(2000, signal.year)),
                (f"{signal.year}-01-01", str((signal + pd.Timedelta(days=MAX_AGE_DAYS)).date()))]
        parts = []
        for start, end in ends:
            parts.append(share_capital.fetch_window(client, start, end))
            print(f"shares {start}..{end}: {len(parts[-1])} rows", flush=True)
        table = pd.concat(parts, ignore_index=True)
        old = pd.read_parquet(U0 / "pit/share_capital/share_capital.parquet")
        if len(table) < len(old):
            raise Refused(f"the vendor served {len(table)} share records, fewer than the {len(old)} it had before")
        table.to_parquet(folder / "share_capital.parquet", index=False)
        days, names = registered_days()
        then, now_ = (share_capital.shares_asof(t, days, names, "total_shares") for t in (old, table))
        return {"rows": len(table), "newest_effective_date": table["effective_date"].max(),
                "name_days_changed_in_the_last_24_registered_months": int((~np.isclose(then, now_, equal_nan=True)).sum())}
    return build


def copy_listing(folder: Path) -> dict:
    instruments = sorted((U0 / "pit/_st_forward/instrument_snapshots").glob("instruments_*.parquet"))[-1]
    table = forward.listing_dates(pd.read_parquet(U0 / "security_master.parquet"), pd.read_parquet(instruments))
    table.to_parquet(folder / "listing_dates.parquet", index=False)
    return {"instrument_list": instruments.name, "names": len(table), "without_a_date": int(table["listing_date"].isna().sum())}


def copy_st(folder: Path) -> dict:
    """The dated register, for comparison with the names of the evening: the signal day's own state is the capture's."""
    table = pd.read_parquet(U0 / "pit/st_pit_evidence.parquet")
    table.to_parquet(folder / "st_pit_evidence.parquet", index=False)
    return {"rows": len(table), "register_ends": pd.to_datetime(table["end_date"]).max()}


def statements_base(before: Path) -> tuple[Path, pd.Timestamp]:
    """The newest finished statement tables older than ``before``, and the last announcement day they cover."""
    done = sorted(p for p in (U0 / "fundamentals").glob("fwd_*") if (p / "tables/manifest.json").exists() and p.name < before.name)
    if done:
        return done[-1] / "tables", pd.Timestamp(checked(done[-1] / "tables")["covered_to"])
    return U0 / "fundamentals" / rules.TABLES, pd.Timestamp(BASE_COVERED[rules.TABLES])


def fetch_statements(signal: pd.Timestamp, root: Path, listing: pd.DataFrame, workers: int):
    """Reports announced since the tables of the last time, read by the same reader; older rows do not change."""
    def build(folder: Path) -> dict:
        if reason := paused_reason(datetime.now(JST)):
            raise Refused(f"cninfo belongs to the morning job: {reason}")
        base, covered = statements_base(root)
        to = signal - pd.Timedelta(days=1)                 # a report of the signal day itself is usable from the next session
        if to <= covered:
            raise Refused(f"{base} covers announcements up to {covered.date()} already")
        source, window = CninfoDisclosureSource(), ((covered - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d"), to.strftime("%Y-%m-%d"))
        for name in PERIODIC:
            u0_fundamentals._announcement_window(source, root / "_raw/announcements", name, {"category": CNINFO_CATEGORIES[name]}, *window)
        old = pd.read_parquet(base / "announcements.parquet")
        found = fundamentals_build.load_announcements(root)
        found["announcementId"] = found["announcementId"].astype(str)
        found = found[~found["announcementId"].isin(old["announcementId"].astype(str))].drop_duplicates("announcementId")
        both = pd.concat([old, found], ignore_index=True)
        both["symbol"] = both["symbol"].fillna(disclosures.map_symbols(both, listing))
        both[old.columns].to_parquet(folder / "announcements.parquet", index=False)
        calendar = sessions()
        first = fundamentals_build.first_reports(both, calendar)[1]
        previous = pd.read_parquet(base / "periodic_reports.parquet")
        keys = ["symbol", "report_period"]
        fresh = first.merge(previous[keys], on=keys, how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
        reports = pd.concat([previous, fresh[previous.columns]], ignore_index=True)
        reports.to_parquet(folder / "periodic_reports.parquet", index=False)
        readings, needed = pd.read_parquet(base / "first_reported_values.parquet"), fresh[fresh["symbol"].str.endswith((".SH", ".SZ"))]
        others: list = []
        if len(needed):
            args = argparse.Namespace(root=root, version=folder.relative_to(root), threads=4, workers=workers, per_second=2.0,
                                      stop_at=fundamentals_build.time(5, 45))
            jobs = list(zip(needed["announcementId"].astype(str), needed["document_url"], needed["report_type"]))
            fundamentals_build.guarded_fetch(args, jobs, root / "_raw/filings.sqlite")
            by_hand = fundamentals_build.load_corrections()
            new, others = fundamentals_build.read_documents(args, needed, by_hand[by_hand["announcement_id"].isin(needed["announcementId"].astype(str))])
            if missing := len(needed) - len(new):
                raise Refused(f"{missing} of {len(needed)} new reports could not be downloaded; run this again")
            readings = pd.concat([readings, new[readings.columns]], ignore_index=True)
        readings.to_parquet(folder / "first_reported_values.parquet", index=False)
        value = readings.merge(fresh[keys], on=keys)["net_profit_parent"]
        return {"base": base.relative_to(U0).as_posix(), "covered_to": to, "announcements_added": len(found), "reports_added": len(fresh),
                "of_them_shanghai_and_shenzhen": len(needed), "with_a_net_profit": int(value.notna().sum()),
                "documents_of_another_company": others}
    return build


def cmd_inputs(args) -> None:
    signal, moment = pd.Timestamp(args.signal), now()
    if signal not in sessions() or moment < signal.tz_localize(forward.SHANGHAI):
        raise Refused(f"{signal.date()} is not a trading session, or has not begun")
    if not args.allow_network:
        print("refusing to touch the network without --allow-network")
        raise SystemExit(2)
    if moment < (signal + forward.CLOSE).tz_localize(forward.SHANGHAI) and set(args.only) & {"industry", "shares", "st"}:
        raise Refused("before the close only --only listing statements may be fetched")
    folder, root = input_folders(signal)
    HOST_MIN_INTERVAL.update({"static.cninfo.com.cn": 0.5, "www.cninfo.com.cn": 0.5})       # other jobs use cninfo too
    with alone():
        failed = []
        for name, where, build in (
                ("listing", folder, copy_listing), ("st", folder, copy_st), ("industry", folder, fetch_industry),
                ("shares", folder, fetch_shares(signal)),
                ("tables", root, lambda out: fetch_statements(signal, root, pd.read_parquet(folder / "listing/listing_dates.parquet"),
                                                              args.workers)(out))):
            if name not in args.only and not (name == "tables" and "statements" in args.only):
                continue
            try:                                # one source that does not answer must not cost the others
                step(where, name, build)
            except (Exception, SystemExit) as error:  # noqa: BLE001 - reported and returned as a failure
                failed.append(name)
                print(f"{name}: FAILED {type(error).__name__}: {error}", flush=True)
    if failed:
        raise Refused(f"no result for {failed}; run the same command again, what is finished stays")


# -- list ------------------------------------------------------------------------------------------
def newest(name: str, signal: pd.Timestamp) -> tuple[Path, dict, int]:
    """The input of the signal day, else the newest earlier one (section 4), and its age in days at the signal."""
    found = sorted(p.parent for p in U0.glob(f"pit_????-??-??_fund_forward/{name}/manifest.json") if p.parts[-3][4:14] <= str(signal.date()))
    if not found:
        raise Refused(f"no {name} table; run: inputs --signal {signal.date()} --allow-network")
    manifest = checked(found[-1])
    taken = pd.Timestamp(manifest["retrieved_at"]).tz_convert(forward.SHANGHAI).tz_localize(None).normalize()
    age = max(0, (signal - taken).days)
    if age > MAX_AGE_DAYS:
        raise Refused(f"the newest {name} table is {age} days older than the signal; the limit is {MAX_AGE_DAYS}")
    return found[-1], manifest, age


def bars_of(day: pd.Timestamp, files: dict[str, str]) -> pd.DataFrame | None:
    """Turnover of an earlier session: that evening's capture, else the vendor bars of the extended panel."""
    if day in u0_eod_snapshot.published_sessions():
        rows = forward.rows_of_capture(*u0_eod_snapshot.load_published(day))
        files[f"session {day.date()}"] = f"capture {u0_eod_snapshot.published_hash(day)}"
        return rows
    for path in sorted((U0 / "panel/extended").glob("????-??-??/forward_holdout_bars_raw.parquet"), reverse=True):
        rows = pd.read_parquet(path, columns=["symbol", "trade_date", "close", "amount"], filters=[("trade_date", "==", day)])
        if len(rows):
            files[f"session {day.date()}"] = f"extended panel {path.parent.name} {hash_file_once(path)}"
            return forward.rows_of_bars(rows)
    return None


@functools.lru_cache(maxsize=None)             # one file serves several sessions
def hash_file_once(path: Path) -> str:
    return hash_file(path)


def previous_list(signal: pd.Timestamp) -> tuple[str | None, set[str]]:
    """The newest list before ``signal`` that was made on time, unchanged since."""
    earlier = [e for e in entries("list") if e["window"]["signal"] < str(signal.date())]
    if not earlier:
        return None, set()
    entry = max(earlier, key=lambda e: e["window"]["signal"])
    path = BOOK / entry["metrics"]["folder"] / "strategy.parquet"
    if hash_file(path) != entry["metrics"]["sha256"]["strategy"]:
        raise Refused(f"{path} is not the list the ledger names")
    return entry["window"]["signal"], set(pd.read_parquet(path)["symbol"])


def may_count(signal: pd.Timestamp, calendar: pd.DatetimeIndex) -> list[str]:
    """What keeps a list of this day from counting; empty when nothing does."""
    problems, text = [], DOC.read_text()
    if not re.search(r"^\*\*状态：REGISTERED\*\*", text, re.M):
        problems.append("the document is not REGISTERED")
    for path in CODE[:3]:
        if hash_file(path) not in text:
            problems.append(f"the document does not give the sha256 of {path.relative_to(REPO)}")
    if uncommitted():
        problems.append("the text or the code has changes that are not committed")
    proofs = [e for e in entries("proof") if e["verdict"] == "PASS" and e["config_hash"] == config_hash(fingerprint())]
    if not proofs:
        problems.append("this code has not passed `prove`")
    if signal not in forward.month_ends(calendar):
        problems.append(f"{signal.date()} is not the last session of a month")
    if now() >= forward.deadline(signal, calendar):
        problems.append(f"the next session has opened ({forward.deadline(signal, calendar)})")
    if [e for e in entries("list") if e["window"]["signal"] >= str(signal.date())]:
        problems.append("the ledger holds a list of this day or a later one")
    return problems


def cmd_list(args) -> None:
    signal, calendar = pd.Timestamp(args.signal), sessions()
    if not args.practice and (problems := may_count(signal, calendar)):
        raise Refused("; ".join(problems))
    if signal not in u0_eod_snapshot.published_sessions():
        raise Refused(f"no published capture of {signal.date()}; run: u0_eod_snapshot.py capture --allow-network")
    with alone():
        make_list(signal, calendar, args.practice)


def make_list(signal: pd.Timestamp, calendar: pd.DatetimeIndex, practice: bool) -> None:
    files: dict[str, str] = {}
    span = forward.window(signal, calendar)
    parts = {day: bars_of(day, files) for day in span}
    if gone := [str(d.date()) for d, rows in parts.items() if rows is None]:
        raise Refused(f"no turnover for {gone}: neither a capture nor vendor bars")
    bars, evidence = u0_eod_snapshot.load_published(signal)
    ages, tables = {}, {}
    for name, file in (("industry", "industry_sw"), ("shares", "share_capital"), ("listing", "listing_dates"), ("st", "st_pit_evidence")):
        folder, manifest, ages[name] = newest(name, signal)
        tables[name] = pd.read_parquet(folder / f"{file}.parquet")
        files[name] = f"{folder.relative_to(U0)} {manifest['files'][f'{file}.parquet']}"
    root = input_folders(signal)[1] / "tables"
    if not root.exists():
        raise Refused(f"the reports announced up to the day before are not there; run: inputs --signal {signal.date()} --allow-network")
    statements = checked(root)
    for name in ("periodic_reports", "first_reported_values"):
        files[name] = f"{root.relative_to(U0)} {statements['files'][f'{name}.parquet']}"
    market = forward.day_market(pd.concat(parts.values(), ignore_index=True), signal, forward.next_session(signal, calendar),
                                tables["listing"], tables["industry"], tables["shares"])
    items = forward.day_items(market, *(pd.read_parquet(root / f"{n}.parquet") for n in ("periodic_reports", "first_reported_values")))
    since, held = previous_list(signal)
    books = forward.day_books(market, items, held)
    chosen = set(books.names(market, "strategy")["symbol"])
    facts = {**forward.coverage(market, items, books), "held_from": since, "entered": len(chosen - held), "left": len(held - chosen),
             **checks(market, books, evidence, tables, signal), "input_age_days": ages,
             "statements": {k: statements[k] for k in ("base", "covered_to", "reports_added", "with_a_net_profit", "documents_of_another_company")},
             "sessions_from_captures": sum(v.startswith("capture") for v in files.values())}
    moment = now()
    if not practice and (problems := may_count(signal, calendar)):
        raise Refused("; ".join(problems))
    folder = BOOK / ("practice" if practice else "lists") / f"{signal.date()}_{moment:%Y%m%dT%H%M%S}"
    folder.mkdir(parents=True)
    for which in BOOKS:
        books.names(market, which).assign(alpha_score=0.0).to_parquet(folder / f"{which}.parquet", index=False)
    use = books.use[0]
    pd.DataFrame({"symbol": market.symbols[use], "industry": np.array(market.industries)[market.industry[0, use]], "cell": books.cell[0, use],
                  "market_value": market.cap[0, use], **{n: items[n][0, use] for n in rules.ITEMS}, "score": books.score[0, use],
                  "selected": books.chosen[0, use]}).to_parquet(folder / "scores.parquet", index=False)
    metrics = {"folder": folder.relative_to(BOOK).as_posix(), "practice": practice, "facts": facts, "inputs": files,
               "sha256": {n: hash_file(folder / f"{n}.parquet") for n in (*BOOKS, "scores")},
               "execution": str(market.executions[0].date()), "deadline": str(forward.deadline(signal, calendar)),
               "document_sha256": hash_file(DOC), "sessions_read": [str(span[0].date()), str(signal.date())], **fingerprint()}
    entry = record("practice" if practice else "list", f"{signal.date()}" + (f":{moment:%Y%m%dT%H%M%S}" if practice else ""),
                   config_hash({**fingerprint(), "inputs": files}), {"signal": str(signal.date())}, metrics,
                   "PRACTICE, NEVER COUNTED" if practice else "MADE ON TIME", practice)
    write_new(folder / "list.json", entry)
    print(json.dumps({"folder": str(folder), "facts": facts, "recorded_at": entry["recorded_at"], "record_hash": entry["record_hash"],
                      "verdict": entry["verdict"]}, indent=1, ensure_ascii=False, default=str))
    if practice and (counted := [e for e in entries("list") if e["window"]["signal"] == str(signal.date())]):
        was = set(pd.read_parquet(BOOK / counted[0]["metrics"]["folder"] / "strategy.parquet")["symbol"])
        print(f"beside the counted list of this day: {len(chosen - was)} names more, {len(was - chosen)} fewer; the counted list stands")


def checks(market: rules.Market, books: rules.Books, evidence: pd.DataFrame, tables: dict, signal: pd.Timestamp) -> dict:
    """Second opinions on what decided the universe. None of them changes the list."""
    facts = evidence.set_index("symbol").reindex(market.symbols)
    captured = facts["total_shares"].to_numpy(float)
    close = market.cap[0] / share_capital.shares_asof(tables["shares"], market.signals, market.symbols, "total_shares")[0]
    ours, off = market.cap[0] / close, np.zeros(len(market.symbols), bool)
    both = np.isfinite(ours) & np.isfinite(captured) & market.listed[0]
    off[both] = np.abs(captured[both] / ours[both] - 1) > 1e-6
    register = tables["st"][(pd.to_datetime(tables["st"]["start_date"]) <= signal) & (pd.to_datetime(tables["st"]["end_date"]) >= signal)]
    state = register.drop_duplicates("symbol", keep="last").set_index("symbol")["is_st"].reindex(market.symbols)
    known = state.notna().to_numpy() & market.listed[0]
    by_name, dying = (facts[c].eq(True).to_numpy() for c in ("risk_warning", "delisting_period"))
    differ = known & (state.eq(True).to_numpy() != by_name)
    names = lambda mask: market.symbols[mask].tolist()[:20]  # noqa: E731
    return {"shares": {"compared": int(both.sum()), "differ": int(off.sum()), "differ_among_eligible": int((off & market.eligible[0]).sum()),
                       "differ_by_over_1_percent": names(both & (np.abs(captured / ours - 1) > 0.01)),
                       "listed_without_a_record": names(market.listed[0] & ~np.isfinite(ours))},
            "st": {"by_name": int(by_name.sum()), "register_knows": int(known.sum()), "differ": names(differ)},
            "in_delisting_period": {"listed": int(dying.sum()), "selected": names(dying & books.chosen[0])},
            "suspect_rows_among_scored": int((facts["quality_status"].ne("OK").to_numpy() & books.use[0]).sum())}


# -- status ----------------------------------------------------------------------------------------
def cmd_status(args) -> None:
    calendar, moment = sessions(), now()
    made, ends = entries("list"), forward.month_ends(calendar)
    print(f"document: {next(line for line in DOC.read_text().splitlines() if '状态' in line)[:60]}")
    print(f"proofs of this code: {sum(e['verdict'] == 'PASS' and e['config_hash'] == config_hash(fingerprint()) for e in entries('proof'))}")
    for title, rows in (("counted lists", made), ("practice lists, never counted", entries("practice", True))):
        print(f"\n{title}: {len(rows)}")
        for e in rows:
            m, f = e["metrics"], e["metrics"]["facts"]
            same = all(hash_file(BOOK / m["folder"] / f"{n}.parquet") == m["sha256"][n] for n in BOOKS)
            print(f"  {e['window']['signal']} made {pd.Timestamp(e['recorded_at']).tz_convert(JST):%m-%d %H:%M} JST: {f['selected']} of {f['scored']} scored, "
                  f"{f['eligible']} eligible; items {f['item_share']}; +{f['entered']} -{f['left']}; oldest input {max(f['input_age_days'].values())} days; "
                  f"files {'verified' if same else 'CHANGED'}")
    if made:
        first = pd.Timestamp(made[0]["window"]["signal"])
        have = {e["window"]["signal"] for e in made}
        missed = [str(d.date()) for d in ends if d > first and str(d.date()) not in have and moment >= forward.deadline(d, calendar)]
        print(f"months without a list, lost for good: {missed or 'none'}")
    signal = next(d for d in ends if moment < forward.deadline(d, calendar))
    span, have = forward.window(signal, calendar), set(u0_eod_snapshot.published_sessions())
    vendor = pd.DatetimeIndex([])
    if panels := sorted((U0 / "panel/extended").glob("????-??-??/forward_holdout_bars_raw.parquet")):
        column = pd.read_parquet(panels[-1], columns=["trade_date"], filters=[("trade_date", ">=", span[0])])
        vendor = pd.DatetimeIndex(column["trade_date"].unique())
    print(f"\nnext signal {signal.date()}, to be made by {forward.deadline(signal, calendar).tz_convert(JST):%Y-%m-%d %H:%M} JST")
    past = [d for d in span if d not in have and d not in vendor and d < moment.tz_localize(None).normalize()]
    print(f"  turnover: missing {[str(d.date()) for d in past] or 'nothing so far'}; "
          f"evening captures still to take: {[str(d.date()) for d in span if d >= moment.tz_localize(None).normalize() and d not in have]}")
    folder, root = input_folders(signal)
    for name in ("industry", "shares", "listing", "st"):
        found = sorted(U0.glob(f"pit_????-??-??_fund_forward/{name}/manifest.json"))
        print(f"  {name}: {'this signal day' if (folder / name).exists() else f'newest of {found[-1].parts[-3][4:14]}' if found else 'none'}")
    print(f"  reports: {'read' if (root / 'tables').exists() else 'not read yet for this signal day'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prove = sub.add_parser("prove")
    prove.add_argument("--last", type=int, default=24, help="number of registered signal days, counted from the last")
    inputs = sub.add_parser("inputs")
    inputs.add_argument("--signal", required=True)
    inputs.add_argument("--allow-network", action="store_true")
    inputs.add_argument("--only", nargs="+", choices=("listing", "st", "industry", "shares", "statements"),
                        default=["listing", "st", "industry", "shares", "statements"])
    inputs.add_argument("--workers", type=int, default=2)
    make = sub.add_parser("list")
    make.add_argument("--signal", required=True)
    make.add_argument("--practice", action="store_true")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    {"prove": cmd_prove, "inputs": cmd_inputs, "list": cmd_list, "status": cmd_status}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
