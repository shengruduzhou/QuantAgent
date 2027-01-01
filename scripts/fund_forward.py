#!/usr/bin/env python3
"""The month-end lists of FUND_F33 (docs/research/preregistrations/FUND_F33_preregistration.md).

  prove    rebuild the last registered lists of FUND_C33 with this program; every name must be the same
  inputs   the dated inputs of one signal day, each in a new folder (industry, shares, reports, listing dates, ST)
  list     both lists of one signal day, written once into the hash-chained ledger
  month-end  the evening's work in one command: inputs, list, status; does nothing on any other day
  pushed   records the time a remote gave to the push of a list's hash
  status   which lists exist and when they were made; everything that would stop the next one; its coverage

A list counts only if the document is REGISTERED, this code passed ``prove``, the readings passed their
check, the day is a month's last session and the next session has not opened. ``list --practice`` needs none
of that; it goes to a ledger of its own, never counts, and is refused for a month end without its counted
list. No return is computed here, and no price after the signal day is read.

Exit codes: 0 done; 1 a program error; 2 network not allowed; 3 refused; 5 the host refused us; 73 another run holds the lock.
"""
from __future__ import annotations

import argparse
import fcntl
import functools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, time as clock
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
from quantagent.data.ashare.datacenter import MAX_PAGE_BYTES  # noqa: E402
from quantagent.data.ashare.fetch_window import DEFAULT_STOP_AT, JST, paused_reason, refusal  # noqa: E402
from quantagent.data.ashare.fundamental_sources import CNINFO_CATEGORIES, CninfoDisclosureSource  # noqa: E402
from quantagent.data.ashare.http import HOST_MIN_INTERVAL, RETRY_OK, RETRY_PERMANENT, HttpClient, utc_now  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.research import fund_c33 as rules  # noqa: E402
from quantagent.research import fund_forward as forward  # noqa: E402
from quantagent.research.trial_ledger import TrialLedger, TrialLedgerCorruption, config_hash, current_git_hash  # noqa: E402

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
#: The statement tables every forward table is built on, and the last announcement day they cover. After a repair the new
#: version is named here: tables that began at another base are then no longer used.
BASE_TABLES, BASE_COVERED = "v6_20261226a", "2026-12-22"
OVERLAP_DAYS = 70                              # asked again: what is stored of these days must come back
PERIODIC = ("annual", "semiannual", "q1", "q3")
EVENING = clock(17, 0)                         # Japan time; the morning job of the day is over, or holds its lock
MIN_FREE_GB = 5
INPUTS = ("listing", "st", "industry", "shares", "statements")


class Refused(SystemExit):
    def __init__(self, reason: str):
        print(f"REFUSED: {reason}", flush=True)
        super().__init__(3)
        self.reason = reason

    def __str__(self) -> str:
        return self.reason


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
    try:
        return [r for r in ledger(practice).read(FAMILY) if r["trial_id"].startswith(f"{RUN_ID}:{kind}:")]
    except TrialLedgerCorruption as error:
        raise Refused(f"the ledger is damaged: {error}; the repair is in docs/OPERATIONS.md section 1") from error


def record(kind: str, name: str, config: str, window: dict, metrics: dict, verdict: str, practice: bool = False) -> dict:
    return ledger(practice).record_trial(FAMILY, f"{RUN_ID}:{kind}:{name}", "scripts/fund_forward.py", current_git_hash(), config,
                                         window, metrics, verdict, trials=0)


def fingerprint() -> dict:
    return {"code": {str(p.relative_to(REPO)): hash_file(p) for p in CODE},
            "versions": {"python": platform.python_version(), **{n: version(n) for n in ("numpy", "pandas", "pyarrow")}}}


def settle(folder: Path) -> None:
    """On the disk, not only in memory: the ledger must never name a file that a power cut can still take away."""
    for path in (*(p for p in folder.rglob("*") if p.is_file()), *(p for p in folder.rglob("*") if p.is_dir()), folder, folder.parent):
        handle = os.open(path, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)


def crowded() -> str | None:
    BOOK.mkdir(parents=True, exist_ok=True)
    free = {p: shutil.disk_usage(p).free / 1e9 for p in (BOOK, U0)}
    return next((f"only {gb:.1f} GB are free under {p}; {MIN_FREE_GB} are needed" for p, gb in free.items() if gb < MIN_FREE_GB), None)


def pause_from() -> clock:
    """From which time of a weekday today's morning run must be done. In the evening only its lock counts: a morning run
    that broke off must not cost the month (the supervisor's log shows this on two days of the week of 2026-12-21)."""
    return clock.max if datetime.now(JST).time() >= EVENING else DEFAULT_STOP_AT


def network_free() -> None:
    if reason := paused_reason(datetime.now(JST), stop_at=pause_from()):
        raise Refused(f"the network belongs to the morning job: {reason}")


def uncommitted() -> str:
    return subprocess.run(["git", "status", "--porcelain", "--", "docs/research", "src", "scripts", "configs"], cwd=REPO,
                          capture_output=True, text=True, check=True).stdout.rstrip()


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
def input_folder(signal: pd.Timestamp) -> Path:
    """Industry, shares, listing dates and ST of one signal day."""
    return U0 / f"pit_{signal.date()}_fund_forward"


def finished(root: Path) -> bool:
    return (root / "tables/manifest.json").exists()


def begins_at_the_base(tables: Path) -> bool:
    """Whether the tables were extended, step by step, from ``BASE_TABLES`` and from nothing else."""
    while tables.name == "tables":
        tables = U0 / json.loads((tables / "manifest.json").read_text())["base"]
    return tables == U0 / "fundamentals" / BASE_TABLES


def statement_root(signal: pd.Timestamp) -> Path:
    """Folder of the signal day's statement tables. Tables that began at another base keep their name; new ones get the next."""
    first = U0 / "fundamentals" / f"fwd_{signal:%Y%m%d}"
    for n in range(26):
        root = first.with_name(first.name + (chr(ord("a") + n) if n else ""))
        if not finished(root) or begins_at_the_base(root / "tables"):
            return root
    raise Refused(f"{first}: no name left")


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
    settle(partial)
    partial.rename(target)
    settle(target)
    print(f"{name}: {json.dumps(notes, ensure_ascii=False, default=str)} ({time.monotonic() - begun:.0f} s)", flush=True)


def damaged(folder: Path) -> list[str]:
    files = json.loads((folder / "manifest.json").read_text())["files"]
    return [n for n, digest in files.items() if not (folder / n).exists() or hash_file(folder / n) != digest]


def checked(folder: Path) -> dict:
    """The manifest of a finished input whose files are the ones it names."""
    if wrong := damaged(folder):
        raise Refused(f"{folder} was changed after it was written: {wrong[:3]}; move it aside and run `inputs` again")
    return json.loads((folder / "manifest.json").read_text())


def registered_days() -> tuple[pd.DatetimeIndex, pd.Index]:
    f = pd.read_parquet(REGISTERED_RUN / "main_benchmark.parquet", columns=["trade_date", "symbol"])
    return pd.DatetimeIndex(np.sort(f["trade_date"].unique()))[-24:], pd.Index(np.sort(f["symbol"].unique()))


def fetch_industry(folder: Path) -> dict:
    """Shenwan's whole change list as of today; rules of ``scripts/u0_industry_sw.py``, without its cut-off.

    Codes are mapped with the listing dates of the same signal day: the security master ends in July 2026.
    """
    listing = pd.read_parquet(folder.parent / "listing/listing_dates.parquet")
    network_free()
    client = HttpClient(timeout=60, max_attempts=8, follow_redirects=False, max_bytes=industry_sw.MAX_FILE_BYTES)
    raw = {name: industry_sw.download(client, name) for name in industry_sw.FILES}
    (folder / "_raw").mkdir()
    for name, (content, _) in raw.items():
        (folder / "_raw" / industry_sw.FILES[name]).write_bytes(content)
    before = json.loads((U0 / "pit/industry_sw/manifest.json").read_text())["extra"]["vendor_rows"]
    history = industry_sw.parse_history(raw["history"][0])
    if len(history) < before:
        raise Refused(f"the vendor served {len(history)} industry rows, fewer than the {before} it had before")
    codes = dict(zip(listing["symbol"].str[:6], listing["symbol"]))
    if len(codes) != len(listing):
        raise Refused("two listed names share a code")
    table = industry_sw.build_intervals(history.assign(symbol=history["code"].map(codes)).dropna(subset=["symbol"]),
                                        {k: industry_sw.parse_level1(raw[k][0]) for k in ("SW2014", "SW2021")})
    table = table.assign(source="swsresearch", source_endpoint=industry_sw.BASE_URL + industry_sw.FILES["history"],
                         retrieved_at=raw["history"][1], quality_status=RETRY_OK)[industry_sw.COLUMNS]
    table.to_parquet(folder / "industry_sw.parquet", index=False)
    days, names = registered_days()
    old = pd.read_parquet(U0 / "pit/industry_sw/industry_sw.parquet")
    then, now_ = (np.array([*labels, "unknown"])[code] for code, labels in (industry_sw.industry_codes(t, days, names) for t in (old, table)))
    return {"vendor_rows": len(history), "names": int(table["symbol"].nunique()), "newest_inclusion": history["inclusion"].max(),
            "name_days_changed_in_the_last_24_registered_months": int((then != now_).sum())}


def fetch_shares(signal: pd.Timestamp):
    def build(folder: Path) -> dict:
        """The vendor's whole history, some weeks ahead: rows count from their own ``available_at``."""
        client = HttpClient(timeout=30, max_attempts=4, follow_redirects=False, max_bytes=MAX_PAGE_BYTES)
        ends = [("1984-01-01", "1999-12-31"), *((f"{y}-01-01", f"{y}-12-31") for y in range(2000, signal.year)),
                (f"{signal.year}-01-01", str((signal + pd.Timedelta(days=MAX_AGE_DAYS)).date()))]
        parts = []
        for start, end in ends:
            network_free()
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


def finished_statements(before: str) -> list[Path]:
    """Finished statement folders that began at the base, oldest first, up to the name ``before``."""
    return sorted(p for p in (U0 / "fundamentals").glob("fwd_[0-9]*") if p.name < before and finished(p) and begins_at_the_base(p / "tables"))


def statements_base(root: Path) -> tuple[Path, pd.Timestamp]:
    """The newest finished statement tables before ``root`` that began at the base, and the last announcement day they cover."""
    if done := finished_statements(root.name):
        return done[-1] / "tables", pd.Timestamp(checked(done[-1] / "tables")["covered_to"])
    return U0 / "fundamentals" / BASE_TABLES, pd.Timestamp(BASE_COVERED)


class CountedDisclosures(CninfoDisclosureSource):
    """No announcement is an answer only when the source says so with the number zero."""

    def query_page(self, **query):
        outcome = super().query_page(**query)
        count = (outcome.payload or {}).get("totalAnnouncement") if outcome.ok else 0
        if type(count) is not int:
            outcome.ok, outcome.retry_class, outcome.error = False, RETRY_PERMANENT, f"totalAnnouncement is {count!r}, not a count"
        return outcome


def incomplete_windows(raw: Path) -> list[Path]:
    return [p for p in sorted(raw.glob("*.json.gz")) if not fundamentals_build.read_gz(p)["complete"]]


def announced(root: Path, stored: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, withdrawn: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    """(every periodic report cninfo lists for the window, stored ones it has replaced or withdrawn).

    What is ``stored`` for these days must come back: a wrong "nothing found" would otherwise pass for a month
    without reports. cninfo does replace a document by another number on the same day (2 of 5,684 within four days of
    December 2026); that counts as coming back, and our reading stays that of the first document. It has to be the same
    kind of document: the abstract or a corrected version of that day is not the report. One that is gone
    altogether stops the step until a person has looked and named it (``withdrawn``).
    """
    raw, source = root / "_raw/announcements", CountedDisclosures()
    for path in incomplete_windows(raw):                     # of an earlier try; a file that exists is not asked for again
        path.unlink()
    for name in PERIODIC:
        network_free()
        u0_fundamentals._announcement_window(source, raw, name, {"category": CNINFO_CATEGORIES[name]}, str(start.date()), str(end.date()))
    if short := incomplete_windows(raw):
        for path in short:
            path.unlink()
        raise Refused(f"cninfo served fewer announcements than it declared: {[p.name for p in short]}; run this again")
    if any(fundamentals_build.read_gz(p)["announcements"] for p in raw.glob("*.json.gz")):
        found = fundamentals_build.load_announcements(root).astype({"announcementId": str}).drop_duplicates("announcementId")
    else:
        found = stored.iloc[:0]
    days = pd.to_datetime(stored["ann_date"])
    due = stored[stored["category"].isin(PERIODIC) & (days >= start) & (days <= end)]
    lost, same = due[~due["announcementId"].astype(str).isin(found["announcementId"])], ["secCode", "category", "ann_date", "doc_kind", "is_revised"]
    gone = [f"{r.announcementId} {r.secCode} {r.title}" for r in lost.itertuples()]
    listed = pd.MultiIndex.from_frame(found[same].astype(str))
    lost = lost[~pd.MultiIndex.from_frame(lost[same].astype(str)).isin(listed) & ~lost["announcementId"].astype(str).isin(withdrawn)]
    if len(lost):
        for path in raw.glob("*.json.gz"):                   # the answer is not to be trusted: ask again next time
            path.unlink()
        raise Refused(f"cninfo no longer lists {len(lost)} of the {len(due)} stored announcements of {start.date()}..{end.date()}: "
                      + "; ".join(f"{r.announcementId} {r.secCode} {r.title}" for r in lost.head(10).itertuples())
                      + ". Run this again; if cninfo's own page does not show them either, name them with --withdrawn")
    return found, gone


class Download(argparse.Namespace):
    """What the reader's downloader asks for; it looks at ``stop_at`` again and again while it runs."""

    @property
    def stop_at(self) -> clock:
        return pause_from()


def fetch_statements(signal: pd.Timestamp, root: Path, listing: pd.DataFrame, workers: int, withdrawn: tuple[str, ...] = ()):
    """Reports announced since the tables of the last time, read by the same reader; older rows do not change."""
    def build(folder: Path) -> dict:
        base, covered = statements_base(root)
        to = signal - pd.Timedelta(days=1)                 # a report of the signal day itself is usable from the next session
        old = pd.read_parquet(base / "announcements.parquet")
        start = min(covered, to) - pd.Timedelta(days=OVERLAP_DAYS)
        found, gone = announced(root, old, start, to, withdrawn)
        found = found[~found["announcementId"].isin(old["announcementId"].astype(str))]
        both = pd.concat([old, found], ignore_index=True)
        both["symbol"] = both["symbol"].fillna(disclosures.map_symbols(both, listing))
        both[old.columns].to_parquet(folder / "announcements.parquet", index=False)
        first = fundamentals_build.first_reports(both, sessions())[1]
        previous = pd.read_parquet(base / "periodic_reports.parquet")
        keys = ["symbol", "report_period"]
        fresh = first.merge(previous[keys], on=keys, how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
        reports = pd.concat([previous, fresh[previous.columns]], ignore_index=True)
        reports.to_parquet(folder / "periodic_reports.parquet", index=False)
        readings, needed = pd.read_parquet(base / "first_reported_values.parquet"), fresh[fresh["symbol"].str.endswith((".SH", ".SZ"))]
        needed = needed.assign(announcementId=needed["announcementId"].astype(str))
        others: list = []
        if len(needed):
            args = Download(root=root, version=folder.relative_to(root), threads=4, workers=workers, per_second=2.0)
            jobs = list(zip(needed["announcementId"], needed["document_url"], needed["report_type"]))
            network_free()
            fundamentals_build.guarded_fetch(args, jobs, root / "_raw/filings.sqlite")
            by_hand = fundamentals_build.load_corrections()
            new, others = fundamentals_build.read_documents(args, needed, by_hand[by_hand["announcement_id"].isin(needed["announcementId"])])
            if len(missing := needed[~needed["announcementId"].isin(new["announcementId"])]):
                raise Refused(f"{len(missing)} of {len(needed)} new reports could not be downloaded; run this again: " + "; ".join(
                    f"{r.symbol} {r.report_period:%Y-%m-%d} {r.document_url}" for r in missing.head(10).itertuples()))
            readings = pd.concat([readings, new[readings.columns]], ignore_index=True)
        readings.to_parquet(folder / "first_reported_values.parquet", index=False)
        value = readings.merge(fresh[keys], on=keys)["net_profit_parent"]
        return {"base": base.relative_to(U0).as_posix(), "covered_to": max(covered, to), "asked_from": start, "replaced_or_withdrawn_by_cninfo": gone,
                "withdrawn_according_to_a_person": list(withdrawn), "announcements_added": len(found),
                "reports_added": len(fresh), "of_them_shanghai_and_shenzhen": len(needed), "with_a_net_profit": int(value.notna().sum()),
                "documents_of_another_company": others}
    return build


def missing_inputs(signal: pd.Timestamp) -> list[str]:
    folder = input_folder(signal)
    return [n for n in INPUTS if not (finished(statement_root(signal)) if n == "statements" else (folder / n / "manifest.json").exists())]


def cmd_inputs(args) -> None:
    signal, moment = pd.Timestamp(args.signal), now()
    if signal not in sessions() or moment < signal.tz_localize(forward.SHANGHAI):
        raise Refused(f"{signal.date()} is not a trading session, or has not begun")
    if not args.allow_network:
        print("refusing to touch the network without --allow-network")
        raise SystemExit(2)
    if moment < (signal + forward.CLOSE).tz_localize(forward.SHANGHAI) and set(args.only) & {"industry", "shares", "st"}:
        raise Refused("before the close only --only listing statements may be fetched")
    if full := crowded():
        raise Refused(full)
    folder, root = input_folder(signal), statement_root(signal)
    wanted = {*args.only, *(["listing"] if {"industry", "statements"} & set(args.only) else [])}       # both map codes with it
    HOST_MIN_INTERVAL.update({"static.cninfo.com.cn": 0.5, "www.cninfo.com.cn": 0.5})       # other jobs use cninfo too
    with alone():
        failed = []
        for name, where, build in (
                ("listing", folder, copy_listing), ("st", folder, copy_st), ("industry", folder, fetch_industry),
                ("shares", folder, fetch_shares(signal)),
                ("tables", root, lambda out: fetch_statements(signal, root, pd.read_parquet(folder / "listing/listing_dates.parquet"),
                                                              args.workers, tuple(args.withdrawn))(out))):
            if ("statements" if name == "tables" else name) not in wanted:
                continue
            try:                                # one source that does not answer must not cost the others
                step(where, name, build)
            except (Exception, SystemExit) as error:  # noqa: BLE001 - reported and returned as a failure
                failed.append("statements" if name == "tables" else name)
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


def standing() -> list[str]:
    """What keeps any list from counting, whatever its day: document, code, proof, readings."""
    problems, text, code = [], DOC.read_text(), fingerprint()
    if not re.search(r"^\*\*状态：REGISTERED\*\*", text, re.M):
        problems.append("the document is not REGISTERED")
    if absent := [str(path.relative_to(REPO)) for path in CODE[:3] if hash_file(path) not in text]:
        problems.append(f"the document does not give the sha256 of {', '.join(absent)}")
    if dirty := uncommitted().splitlines():
        problems.append(f"{len(dirty)} files with changes that are not committed: {', '.join(line[3:] for line in dirty[:10])}")
    proofs = [e for e in entries("proof") if e["verdict"] == "PASS"]
    if not any(e["config_hash"] == config_hash(code) for e in proofs):
        last = proofs[-1]["metrics"] if proofs else {}
        moved = [f"{name} ({last.get(part, {}).get(name)} -> {value})" if part == "versions" else name
                 for part in ("code", "versions") for name, value in code[part].items() if last.get(part, {}).get(name) != value]
        problems.append("this code has not passed `prove`" + (f"; different from the last proof: {', '.join(moved)}" if proofs else ""))
    counts = entries("check.count")
    if not counts or counts[-1]["verdict"] != "PASS":
        problems.append("the check of 400 readings has not passed" + (f": {counts[-1]['verdict']}" if counts else ""))
    return problems


def may_count(signal: pd.Timestamp, calendar: pd.DatetimeIndex) -> list[str]:
    """What keeps a list of this day from counting; empty when nothing does."""
    problems = standing()
    if signal not in forward.month_ends(calendar):
        problems.append(f"{signal.date()} is not the last session of a month")
    if now() >= forward.deadline(signal, calendar):
        problems.append(f"the next session has opened ({forward.deadline(signal, calendar)})")
    if later := [e["window"]["signal"] for e in entries("list") if e["window"]["signal"] >= str(signal.date())]:
        problems.append(f"the ledger holds a list of this day or a later one: {later}")
    return problems


def counted_days() -> set[str]:
    return {e["window"]["signal"] for e in entries("list")}


def cmd_list(args) -> None:
    signal, calendar = pd.Timestamp(args.signal), sessions()
    if not args.practice and (problems := may_count(signal, calendar)):
        raise Refused("; ".join(problems))
    if args.practice and signal in forward.month_ends(calendar) and str(signal.date()) not in counted_days():
        raise Refused(f"{signal.date()} is a month end without its counted list: no practice list of such a day; `status` shows the coverage")
    if signal not in u0_eod_snapshot.published_sessions():
        raise Refused(f"no published capture of {signal.date()}; run: u0_eod_snapshot.py capture --allow-network")
    if full := crowded():
        raise Refused(full)
    with alone():
        make_list(signal, calendar, args.practice)


def prepared(signal: pd.Timestamp, calendar: pd.DatetimeIndex, root: Path) -> tuple[rules.Market, dict, pd.DataFrame, dict, dict, dict]:
    """(market, characteristics, evidence of the evening, tables, facts, inputs with their hashes) of one captured day.

    Refuses inputs that are not whole. Everything is decided on coverage; no name has been chosen yet.
    """
    files: dict[str, str] = {}
    parts = {day: bars_of(day, files) for day in forward.window(signal, calendar)}
    if gone := [str(d.date()) for d, rows in parts.items() if rows is None]:
        raise Refused(f"no turnover for {gone}: neither a capture nor vendor bars")
    evidence, facts, tables = u0_eod_snapshot.load_published(signal)[1], {"input_age_days": {}}, {}
    for name, file in (("industry", "industry_sw"), ("shares", "share_capital"), ("listing", "listing_dates"), ("st", "st_pit_evidence")):
        folder, manifest, facts["input_age_days"][name] = newest(name, signal)
        tables[name] = pd.read_parquet(folder / f"{file}.parquet")
        files[name] = f"{folder.relative_to(U0)} {manifest['files'][f'{file}.parquet']}"
        if name == "industry":
            vendor_codes = industry_sw.parse_history((folder / "_raw" / industry_sw.FILES["history"]).read_bytes())["code"].unique()
        if name == "shares":
            of_the_evening = pd.Timestamp(manifest["retrieved_at"]) >= (signal + forward.CLOSE).tz_localize(forward.SHANGHAI)
    rows = pd.concat(parts.values(), ignore_index=True)
    held = forward.rows_per_session(rows, tables["listing"], u0_eod_snapshot.delisting_dates())
    if half := {str(d.date()): round(v, 4) for d, v in held.items() if v < forward.MIN_SESSION_ROWS}:
        raise Refused(f"sessions with rows for less than {forward.MIN_SESSION_ROWS:.0%} of the listed names: {half}")
    facts["lowest_session_rows"] = round(min(held.values()), 4)
    if not of_the_evening:
        facts["shares_unknown_because_unlike_the_capture"] = strange = forward.unlike_the_capture(tables["shares"], evidence, signal)
        tables["shares"] = tables["shares"][~tables["shares"]["symbol"].isin(strange)]
    statements = checked(root / "tables")
    for name in ("periodic_reports", "first_reported_values"):
        files[name] = f"{root.relative_to(U0)}/tables {statements['files'][f'{name}.parquet']}"
    market = forward.day_market(rows, signal, forward.next_session(signal, calendar), tables["listing"], tables["industry"], tables["shares"])
    if lost := forward.without_industry_row(market, tables["listing"], tables["industry"], vendor_codes):
        raise Refused(f"the vendor has an industry for these names and our table has no row: {lost}")
    items = forward.day_items(market, *(pd.read_parquet(root / f"tables/{n}.parquet") for n in ("periodic_reports", "first_reported_values")))
    facts = {**forward.coverage(market, items), **facts,
             "statements": {k: statements[k] for k in ("base", "covered_to", "reports_added", "with_a_net_profit", "documents_of_another_company")},
             "sessions_from_captures": sum(v.startswith("capture") for v in files.values())}
    return market, items, evidence, tables, facts, files


def make_list(signal: pd.Timestamp, calendar: pd.DatetimeIndex, practice: bool) -> None:
    root = statement_root(signal)
    if not finished(root):
        raise Refused(f"the reports announced up to the day before are not there; run: inputs --signal {signal.date()} --allow-network")
    market, items, evidence, tables, found, files = prepared(signal, calendar, root)
    if thin := forward.too_thin(found):
        raise Refused(f"no list from this coverage, only the inputs may be repaired: {'; '.join(thin)}")
    since, held = previous_list(signal)
    books = forward.day_books(market, items, held)
    chosen = set(books.names(market, "strategy")["symbol"])
    facts = {**found, **forward.chosen_facts(books), "held_from": since, "entered": len(chosen - held), "left": len(held - chosen),
             **checks(market, books, evidence, tables, signal)}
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
    settle(folder)
    span = forward.window(signal, calendar)
    metrics = {"folder": folder.relative_to(BOOK).as_posix(), "practice": practice, "facts": facts, "inputs": files,
               "sha256": {n: hash_file(folder / f"{n}.parquet") for n in (*BOOKS, "scores")},
               "execution": str(market.executions[0].date()), "deadline": str(forward.deadline(signal, calendar)),
               "document_sha256": hash_file(DOC), "sessions_read": [str(span[0].date()), str(signal.date())], **fingerprint()}
    entry = record("practice" if practice else "list", f"{signal.date()}" + (f":{moment:%Y%m%dT%H%M%S}" if practice else ""),
                   config_hash({**fingerprint(), "inputs": files}), {"signal": str(signal.date())}, metrics,
                   "PRACTICE, NEVER COUNTED" if practice else "MADE ON TIME", practice)
    write_new(folder / "list.json", entry)
    settle(folder)
    print(json.dumps({"folder": str(folder), "facts": facts, "recorded_at": entry["recorded_at"], "record_hash": entry["record_hash"],
                      "verdict": entry["verdict"]}, indent=1, ensure_ascii=False, default=str))
    if "why_below_97_percent" in facts:
        print("fewer than 97% of the eligible names have a score: the reason must be written into EXPERIMENT_LEDGER with this list")
    if not practice:
        print(f"now write {entry['record_hash']} into docs/research/ledgers/EXPERIMENT_LEDGER.md and push before {metrics['deadline']}; "
              "then record the remote's time with `pushed`")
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


def cmd_pushed(args) -> None:
    """The time a remote gave to the push of a list's hash, into the next entry of the ledger (section 3)."""
    entry = next((e for e in entries("list") if e["window"]["signal"] == args.signal), None)
    created = pd.Timestamp(args.created_at)
    if entry is None or created.tzinfo is None or [e for e in entries("pushed") if e["window"]["signal"] == args.signal]:
        raise Refused(f"no counted list of {args.signal}, its push is recorded already, or --created-at has no time zone")
    if not pd.Timestamp(entry["recorded_at"]) <= created <= now():
        raise Refused(f"{created} is before the list was made ({entry['recorded_at']}) or in the future")
    on_time = created < pd.Timestamp(entry["metrics"]["deadline"])
    with alone():
        record("pushed", args.signal, entry["config_hash"], {"signal": args.signal},
               {"list_hash": entry["record_hash"], "run_id": args.run_id, "created_at": args.created_at, "deadline": entry["metrics"]["deadline"]},
               "OUTSIDE TIME BEFORE THE OPENING" if on_time else "OUTSIDE TIME AFTER THE OPENING")
    print("recorded" if on_time else "recorded; it is after the opening: the list has no outside evidence of its time")


def cmd_month_end(args) -> None:
    """Inputs, list and status of this evening. It adds no rule: each step refuses by its own."""
    calendar, moment = sessions(), now()
    today = moment.tz_localize(None).normalize()
    if today not in forward.month_ends(calendar) or moment < (today + forward.CLOSE).tz_localize(forward.SHANGHAI):
        print(f"{moment:%Y-%m-%d %H:%M} Shanghai: not after the close of a month's last session; nothing to do")
        before = [d for d in forward.month_ends(calendar) if d < today]
        if before and str(before[-1].date()) not in counted_days() and moment < forward.deadline(before[-1], calendar):
            print(f"{before[-1].date()} has no counted list yet; until {forward.deadline(before[-1], calendar)}: list --signal {before[-1].date()}")
        return
    if str(today.date()) in counted_days():
        print(f"the list of {today.date()} is made; nothing to do")
        return cmd_status(args)
    if not args.allow_network:
        print("refusing to touch the network without --allow-network")
        raise SystemExit(2)
    if today not in u0_eod_snapshot.published_sessions():
        raise Refused(f"this evening's capture ({today.date()}) is missing, and without it there is no list; before midnight in Shanghai run: "
                      "u0_eod_snapshot.py capture --allow-network")
    args.signal, args.practice = str(today.date()), False
    if missing := missing_inputs(today):
        args.only = missing
        try:
            cmd_inputs(args)
        except SystemExit:
            print(f"stopped at the inputs. If only the industry or share table is missing, `list --signal {args.signal}` may use one that is "
                  f"at most {MAX_AGE_DAYS} days old")
            raise
    cmd_list(args)
    cmd_status(args)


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
    print(f"lists whose push has no outside time yet: {sorted(counted_days() - {e['window']['signal'] for e in entries('pushed')}) or 'none'}")
    signal = next((d for d in ends if moment < forward.deadline(d, calendar) and str(d.date()) not in counted_days()), None)
    if signal is None:
        print(f"\nno next signal: the calendar ends on {calendar[-1].date()} and has to be extended")
        return
    print(f"\nnext signal {signal.date()}, to be made by {forward.deadline(signal, calendar).tz_convert(JST):%Y-%m-%d %H:%M} JST")
    stops, steps = blockers(signal, calendar, moment)
    print("  would stop it now:" + ("".join(f"\n    - {x}" for x in stops) or " nothing"))
    print("  still to do:" + ("".join(f"\n    - {x}" for x in steps) or " nothing but the list"), flush=True)
    captured = [d for d in u0_eod_snapshot.published_sessions() if d <= signal]
    if captured and (done := finished_statements(f"fwd_{signal:%Y%m%d}~")):
        try:
            facts = prepared(captured[-1], calendar, done[-1])[4]
            print(f"coverage of the inputs at the last captured session {captured[-1].date()} (no name is chosen): "
                  + json.dumps(facts, ensure_ascii=False, default=str))
            print("  below the floors: " + ("; ".join(forward.too_thin(facts)) or "nothing"))
        except (Exception, SystemExit) as error:  # noqa: BLE001 - the page above must be seen in any case
            print(f"coverage cannot be measured: {type(error).__name__}: {error}")


def blockers(signal: pd.Timestamp, calendar: pd.DatetimeIndex, moment: pd.Timestamp) -> tuple[list[str], list[str]]:
    """(what would stop the list of ``signal`` as things stand, what its evening still has to bring)."""
    stops, steps, today = standing(), [], moment.tz_localize(None).normalize()
    span, have = forward.window(signal, calendar), set(u0_eod_snapshot.published_sessions())
    vendor = pd.DatetimeIndex([])
    if panels := sorted((U0 / "panel/extended").glob("????-??-??/forward_holdout_bars_raw.parquet")):
        vendor = pd.DatetimeIndex(pd.read_parquet(panels[-1], columns=["trade_date"], filters=[("trade_date", ">=", span[0])])["trade_date"].unique())
    if gone := [str(d.date()) for d in span[:-1] if d not in have and d not in vendor and d < today]:
        stops.append(f"no turnover for {', '.join(gone)}: neither a capture nor vendor bars")
    if signal not in have and today > signal:
        stops.append(f"the capture of {signal.date()} was not taken; it cannot be taken any more")
    if later := [str(d.date()) for d in span if d not in have and d >= today]:
        steps.append(f"evening captures of {', '.join(later)}")
    root, base = statement_root(signal), statements_base(statement_root(signal))[0]
    folders = [f for f in (*(input_folder(signal) / n for n in INPUTS[:-1]), root / "tables") if (f / "manifest.json").exists()]
    stops += [f"{f} was changed after it was written: {wrong[:3]}" for f in folders if (wrong := damaged(f))]
    if marker := refusal(root / "_raw/HOST_REFUSED.json"):
        stops.append(f"cninfo refused us at {marker['at']} ({marker['reason']}): {root / '_raw/HOST_REFUSED.json'} has to be looked at and removed by hand")
    if full := crowded():
        stops.append(full)
    if missing := missing_inputs(signal):
        steps.append(f"inputs: {', '.join(missing)} (statements will start from {base.relative_to(U0)})")
        if reason := paused_reason(datetime.now(JST), stop_at=pause_from()):
            stops.append(f"the network is not free now: {reason}")
        for name in {"industry", "shares"} & set(missing):
            found = sorted(U0.glob(f"pit_????-??-??_fund_forward/{name}/manifest.json"))
            taken = pd.Timestamp(json.loads(found[-1].read_text())["retrieved_at"]).tz_convert(forward.SHANGHAI) if found else None
            steps.append(f"{name}: " + (f"if the source does not answer, the table of {taken:%Y-%m-%d} "
                                        f"{'may be used' if (signal - taken.tz_localize(None).normalize()).days <= MAX_AGE_DAYS else 'is too old'}"
                                        if found else "no older table to fall back on"))
    return stops, steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prove = sub.add_parser("prove")
    prove.add_argument("--last", type=int, default=24, help="number of registered signal days, counted from the last")
    inputs = sub.add_parser("inputs")
    inputs.add_argument("--signal", required=True)
    inputs.add_argument("--allow-network", action="store_true")
    inputs.add_argument("--only", nargs="+", choices=INPUTS, default=list(INPUTS))
    inputs.add_argument("--workers", type=int, default=2)
    inputs.add_argument("--withdrawn", nargs="+", default=[], help="stored announcements a person found to be gone from cninfo")
    make = sub.add_parser("list")
    make.add_argument("--signal", required=True)
    make.add_argument("--practice", action="store_true")
    evening = sub.add_parser("month-end")
    evening.add_argument("--allow-network", action="store_true")
    evening.add_argument("--workers", type=int, default=2)
    evening.add_argument("--withdrawn", nargs="+", default=[], help="as for inputs")
    pushed = sub.add_parser("pushed")
    pushed.add_argument("--signal", required=True)
    pushed.add_argument("--run-id", required=True, help="the CI run that the push started")
    pushed.add_argument("--created-at", required=True, help="its created_at, with time zone, as the remote gives it")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    {"prove": cmd_prove, "inputs": cmd_inputs, "list": cmd_list, "status": cmd_status, "month-end": cmd_month_end,
     "pushed": cmd_pushed}[args.command](args)
    return 0


def run() -> int:
    try:
        return main()
    except SystemExit as stop:
        if stop.code is None or isinstance(stop.code, int):
            return stop.code or 0
        print(stop.code, file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 - shown in full, and an exit code that stops a chain of commands
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    code = run()
    sys.stdout.flush()                             # everything is on disk: a library thread that aborts at exit must not
    sys.stderr.flush()                             # turn finished work into a crash
    os._exit(code)
