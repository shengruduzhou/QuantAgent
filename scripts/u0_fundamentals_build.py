"""PIT fundamentals: builds from the cached raw responses (no vendor queries except filings).

  index            first publication per periodic report + restatement events
  vendor           Sina latest-vintage statements, wide per (symbol, period, statement)
  fetch-filings    download every first document and extract first-reported values
  original         first-reported headline values from the stored documents, with the hand corrections
  pit              the PIT statement table
  fetch-notices    guidance and flash notices of names the vendor tables miss
  events           guidance, flash results and analyst ratings
  notice-values    one row per preview and flash result as first published, with the gates that need no reader
  notice-sample    random notices for the readers, and the program's own readings in a file of its own
  features         single-quarter characteristics on the signal days of FUND_C33
  truncation       rebuild every table from data cut at several dates and compare
  addendum         download and read the reports that cninfo's report categories leave out (CONFIGS list), for ``daily``
  rests            figures broken over a line end in the filings behind ``daily``: their last digits, or why they are left
  daily            the three items on every session of 2012 to 2025-08-29, with its gates, to <root>/daily_v4/
  daily-read       records what two independent readers found in the filings of the daily table (--answers, --reader, one each)
  holders          the number of shareholders in every first report, with its gates, to <root>/holders_<tag>/
  holders-second-source
                   that table against Eastmoney's holder counts (downloads them with --allow-network)
  holders-sheet    240 excerpts for two readers who do not see the program's answers, and its answers elsewhere

Artifacts and manifests go to ``<root>/<version>/``; nothing is overwritten.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
import unicodedata
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, time
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
import pyarrow
import requests

import quantagent
from quantagent.data.ashare import (disclosures, earnings_events, filing_store, filing_values, fundamental_events,
                                    pit_fundamentals, slow_characteristics)
from quantagent.data.ashare import holder_counts, holder_pages
from quantagent.data.ashare.broken_figures import completed
from quantagent.data.ashare.datacenter import ENDPOINT as DATACENTER, MAX_PAGE_BYTES, DatacenterError, fetch_rows
from quantagent.data.ashare.fetch_window import JST, HostRefused, paused_reason, record_refusal, refusal
from quantagent.data.ashare.filing_values import FIELDS, UNITS
from quantagent.data.ashare.http import HOST_MIN_INTERVAL, HttpClient, utc_now
from quantagent.data.ashare.guidance_values import notice_period, read_preview
from quantagent.data.ashare.vendor_statements import SINA_FIELDS, parse_payload
from quantagent.data.manifest import build_manifest_for_frame, hash_file
from quantagent.factors import company_fields
from quantagent.factors.fields import PANELS
from quantagent.research import company_fields_gates as checks
from quantagent.research import fund_c33

DATA = Path("/home/shanhefu/QuantAgent/runtime/data/u0")
DEFAULT_ROOT = DATA / "fundamentals"
VERSION = fund_c33.TABLES
PANEL = "slow_characteristics"
DAILY, PREVIOUS = "daily_v4", "daily_v3"
#: first publications that the index lacks: cninfo filed them under another type, or the title is mistyped. Only ``daily`` reads them
ADDENDUM = "addendum_20261226b"
#: the list of these documents (``CONFIGS``) and the folder that holds their stored texts; a new table is read from the same store
ADDENDUM_DOCUMENTS = "addendum_20261226"
#: the last digits of figures broken over a line end; only ``daily`` reads them
RESTS, PREVIOUS_RESTS = "rests_20261226b", "rests_20261226"
STUDY_PANEL = "gold/full_universe_r33/scoring_panel.parquet"
#: readings that two readers have compared with the filings (data gate 5 of FUND_C33)
READ_ALREADY = DATA.parents[1] / "archives/audits/cycle33/fund_check/gate5/checked.csv"
BUILDER = "data-engineer agent, cycle 33"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
#: documents read by a person: whose report each is. ``document_of`` = ``symbol`` clears a false alarm
OTHER_COMPANY = CONFIGS / "fundamentals_other_company.csv"
#: readings set or removed by hand, each with the line of the filing it rests on
CORRECTIONS = CONFIGS / "fundamentals_corrections.csv"
HOLDERS_ONE_CLASS = CORRECTIONS.with_name("holders_one_class.csv")


#: dates at which a table is rebuilt from what had been published by then
TRUNCATION_CUTS = "2017-06-30,2019-04-26,2021-10-29,2024-05-10"
NOTICE_CUTS = "2016-08-31,2019-01-31,2020-04-30,2022-07-29,2024-04-30"


def read_gz(path: Path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def save(frame: pd.DataFrame, path: Path, *, vendor: str, pit_violations: int | None,
         warnings: tuple[str, ...] = (), extra: dict | None = None, raw: tuple = ()) -> None:
    """Write a new parquet + manifest; refuses to replace an existing artifact."""
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}; use a new --version")
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f".{path.name}.unfinished")
    frame.to_parquet(unfinished, index=False, compression="zstd")
    os.replace(unfinished, path)
    dates = frame[next(c for c in ("available_at", "trade_date", "ann_date", "report_period") if c in frame)]
    manifest = build_manifest_for_frame(
        dataset_name=path.stem, vendor=vendor, frame=frame, output_paths=[path], raw_paths=raw,
        start_date=str(dates.min()), end_date=str(dates.max()),
        symbols=sorted(frame["symbol"].dropna().unique()) if "symbol" in frame else (),
        universe="U0 security master incl. delisted", pit_violation_count=pit_violations,
        warnings=warnings, extra=extra)
    os.replace(manifest.write(path.with_name(f".{path.stem}.manifest.unfinished")), path.with_suffix(".manifest.json"))
    print(f"{path} rows={len(frame)} symbols={frame['symbol'].nunique() if 'symbol' in frame else '-'} "
          f"sha256={hash_file(path)}")


def load_master() -> pd.DataFrame:
    return pd.read_parquet(DATA / "security_master.parquet",
                           columns=["symbol", "code", "board", "listing_date", "delisting_date"])


def reviewed_documents() -> pd.Series:
    """announcement id -> True when the document is another company's, False when it is the filer's own."""
    rows = pd.read_csv(OTHER_COMPANY, dtype=str)
    if rows.isna().any(axis=None) or rows["announcement_id"].duplicated().any():
        raise SystemExit(f"{OTHER_COMPANY}: empty cell or duplicate announcement_id")
    return rows.set_index("announcement_id")["document_of"].ne(rows.set_index("announcement_id")["symbol"])


def load_sessions() -> pd.Series:
    calendar = pd.read_parquet(DATA / "pit" / "trading_calendar.parquet")
    return calendar.loc[calendar["is_open"], "trade_date"]


def load_announcements(root: Path) -> pd.DataFrame:
    frames, incomplete = [], []
    for path in sorted((root / "_raw" / "announcements").glob("*.json.gz")):
        body = read_gz(path)
        category = path.name.split("_")[0]
        if not body["complete"]:
            incomplete.append(path.name)
        if body["announcements"]:
            part = disclosures.normalise_announcements(body["announcements"], category)
            part["retrieved_at"] = body["retrieved_at"]
            frames.append(part)
    if incomplete:
        raise SystemExit(f"incomplete announcement windows: {incomplete}")
    return pd.concat(frames, ignore_index=True)


def first_reports(announcements: pd.DataFrame, sessions) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(report documents, first publication per company and period) from the announcement table."""
    filings = disclosures.report_filings(announcements)
    first = disclosures.first_publications(filings, sessions)
    first["source"], first["source_endpoint"] = "cninfo", "hisAnnouncement/query"
    first["retrieved_at"] = first["announcementId"].map(announcements.set_index("announcementId")["retrieved_at"])
    first["quality_status"] = np.where(first["first_doc_is_revised"], "FIRST_DOC_IS_REVISED", "OK")
    return filings, first


def cmd_index(args) -> None:
    out, master, sessions = args.root / args.version, load_master(), load_sessions()
    raw = load_announcements(args.root)
    raw["symbol"] = disclosures.map_symbols(raw, master)
    # one announcement can answer several queries; a periodic category wins over the rest
    raw["_rank"] = ~raw["category"].isin(disclosures.PERIOD_END)
    unique = raw.sort_values(["_rank", "category"]).drop_duplicates("announcementId").drop(columns="_rank")
    reviewed = reviewed_documents()
    foreign = unique["announcementId"].astype(str).isin(reviewed.index[reviewed])
    if int(foreign.sum()) != int(reviewed.sum()):
        raise SystemExit(f"{OTHER_COMPANY} names documents that are not in the index")
    unique.loc[foreign, "doc_kind"] = "other"
    filings, first = first_reports(unique, sessions)
    events = disclosures.restatement_events(unique[~foreign], filings, sessions)
    events["source"], events["source_endpoint"] = "cninfo", "hisAnnouncement/query"
    counts = {
        "announcements": int(len(unique)), "unmapped_symbol": int(unique["symbol"].isna().sum()),
        "unmapped_codes": int(unique.loc[unique["symbol"].isna(), "secCode"].nunique()),
        "report_documents": int(len(filings)), "documents_of_another_company": int(foreign.sum()),
        "excluded_impossible_period": int(filings["period_basis"].eq("impossible").sum()),
        "excluded_unmapped_documents": int(filings["symbol"].isna().sum()),
        "period_inferred": int(first["period_basis"].eq("inferred").sum()),
        "first_doc_is_revised": int(first["first_doc_is_revised"].sum()),
        "undatable_available_at": int(first["available_at"].isna().sum())}
    print(json.dumps(counts, indent=1))
    save(unique[["announcementId", "symbol", "secCode", "orgId", "secName", "category", "ann_date", "title",
                 "doc_kind", "is_revised", "is_cancelled", "adjunctUrl", "adjunctSize", "retrieved_at"]],
         out / "announcements.parquet", vendor="cninfo", pit_violations=0, extra=counts)
    save(first, out / "periodic_reports.parquet", vendor="cninfo",
         pit_violations=int((first["available_at"] <= first["ann_date"]).sum()), extra=counts)
    save(events, out / "restatement_events.parquet", vendor="cninfo",
         pit_violations=int((events["available_at"] <= events["ann_date"]).sum()),
         extra={"by_kind": events["event_kind"].value_counts().to_dict(),
                "without_period": int(events["report_period"].isna().sum())})


def _parse_files(paths: list[Path]) -> pd.DataFrame:
    return pd.concat([parse_payload(read_gz(p)) for p in paths], ignore_index=True)


def cmd_vendor(args) -> None:
    out, master = args.root / args.version, load_master()
    for statement in ("income", "balance", "cashflow"):
        paths = sorted((args.root / "_raw" / "sina" / statement).glob("*.json.gz"))
        missing = set(master["symbol"]) - {p.name.removesuffix(".json.gz") for p in paths}
        if missing:
            raise SystemExit(f"{statement}: {len(missing)} symbols not downloaded, e.g. {sorted(missing)[:5]}")
        with ProcessPoolExecutor(args.workers) as pool:
            frame = pd.concat(pool.map(_parse_files, [paths[i::64] for i in range(64)]), ignore_index=True)
        frame = frame.sort_values(["symbol", "report_period"]).reset_index(drop=True)
        empty = sorted(set(master["symbol"]) - set(frame["symbol"]))
        save(frame, out / f"vendor_{statement}_latest_vintage.parquet", vendor="sina", pit_violations=None,
             warnings=("latest_vintage_only_never_join_on_original_ann_date",),
             extra={"symbols_with_no_data": empty, "duplicate_keys":
                    int(frame.duplicated(["symbol", "report_period"]).sum())})


def filing_jobs(args) -> tuple[pd.DataFrame, pd.Series]:
    """(reports in download order, mask of those the registered build needs).

    Needed: Shanghai and Shenzhen periods up to ``--needed-until``. They come first;
    within each part delisted names, then annual reports, then the rest, newest first.
    """
    first = pd.read_parquet(args.root / args.version / "periodic_reports.parquet")
    first = first[first["report_period"] >= args.since]
    gone = load_master().loc[lambda m: m["delisting_date"].notna(), "symbol"]
    needed = first["symbol"].str.endswith((".SH", ".SZ")) & (first["report_period"] <= args.needed_until)
    first = first.assign(_later=~needed, _order=np.where(
        first["symbol"].isin(gone), 0, np.where(first["report_type"].eq("annual"), 1, 2)))
    first = first.sort_values(["_later", "_order", "ann_date"], ascending=[True, True, False])
    return first.drop(columns=["_later", "_order"]), needed.loc[first.index]


def guarded_fetch(args, jobs: list, store: Path) -> None:
    """Download in sessions that keep clear of the morning supervisor; stop on a refusal."""
    marker = args.root / "_raw" / "HOST_REFUSED.json"

    def paused() -> str | None:
        return paused_reason(datetime.now(JST), stop_at=args.stop_at)

    def log(message: str) -> None:
        print(f"{datetime.now(JST).isoformat(timespec='seconds')} {message}", flush=True)

    if args.threads > 8 or args.per_second > 4:
        raise SystemExit("cninfo downloads are limited to 8 threads and 4 per second")
    if known := refusal(marker):
        raise SystemExit(f"the host refused us at {known['at']} ({known['reason']}); {marker} must be "
                         "removed by hand after that has been looked at")
    while True:
        said = None
        while reason := paused():
            if reason != said:
                log(f"PAUSED {reason}")
            said = reason
            sleep(60)
        counts = filing_store.check_store(store)
        done = filing_store.stored_ids(filing_store.open_store(store))
        todo = [j for j in jobs if str(j[0]) not in done]
        log(f"SESSION store check {counts}; skipping {len(jobs) - len(todo)} stored, {len(todo)} to do")
        if not todo:
            return
        try:
            stats = filing_store.fetch_filings(todo, store, threads=args.threads, workers=args.workers, paused=paused)
        except HostRefused as exc:
            record_refusal(marker, str(exc))
            log(f"HOST_REFUSED {exc}; stopped, will not retry")
            raise SystemExit(5) from exc
        log(f"SESSION END {stats}")
        if not stats["stopped"]:
            return


def cmd_fetch_filings(args) -> None:
    first, _ = filing_jobs(args)
    guarded_fetch(args, list(zip(first["announcementId"], first["document_url"], first["report_type"])),
                  args.root / "_raw" / "filings.sqlite")


def load_corrections() -> pd.DataFrame:
    return pd.read_csv(CORRECTIONS, dtype=str, keep_default_na=False).apply(lambda column: column.str.strip())


def _plain(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def apply_corrections(frame: pd.DataFrame, rows: pd.DataFrame, texts: dict[str, str]) -> int:
    """Set or remove readings by hand, in place; refuses a figure that is not in its quote, and a quote that is
    not in the stored text of its filing (``texts``; blanks do not count)."""
    place = {aid: i for i, aid in zip(frame.index, frame["announcementId"])}
    problems = [f"duplicate {key}" for key in rows.loc[rows.duplicated(["announcement_id", "field"]), "announcement_id"]]
    for r in rows.itertuples():
        bad = [word for word, wrong in (
            ("unknown announcement", r.announcement_id not in place), ("unknown field", r.field not in FIELDS),
            ("no quote or note", not (r.quote and r.note)), ("unknown unit", bool(r.value) and r.unit not in UNITS),
            ("the quote is not in the filing", _plain(r.quote) not in _plain(texts.get(r.announcement_id, "")))) if wrong]
        if not bad and r.value:
            printed = r.printed.replace(",", "")
            try:
                if Decimal(r.value) != Decimal(printed) * Decimal(UNITS[r.unit]):
                    bad.append("value is not printed x unit")
                elif r.printed not in r.quote:
                    bad.append("the quote does not hold the printed figure")
            except InvalidOperation:
                bad.append("not a number")
        problems += [f"{r.announcement_id} {r.field}: {word}" for word in bad]
        if not bad:
            step = UNITS[r.unit] * 10.0 ** -len(r.printed.partition(".")[2]) if r.value else np.nan
            frame.loc[place[r.announcement_id], [r.field, f"{r.field}_step"]] = float(r.value or "nan"), step
    if problems:
        raise SystemExit(f"{CORRECTIONS}: " + "; ".join(problems))
    return len(rows)


def read_documents(args, first: pd.DataFrame, corrections: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """(first-reported values of ``first``, documents that turned out to be another company's)."""
    rows = []
    kinds = dict(zip(first["announcementId"].astype(str), first["report_type"]))
    for aid, sha, cells, (name, codes), error, when in filing_store.reparse(
            args.root / "_raw" / "filings.sqlite", kinds, args.workers):
        row = {"announcementId": aid, "name": name, "codes": codes, "document_sha256": sha, "retrieved_at": when,
               "extract_error": error, "revenue_is_total": "总" in cells.get("revenue", {}).get("label", "")}
        for field in FIELDS:
            cell = cells.get(field)
            row[field] = cell["blind"] if cell else None
            row[f"{field}_step"] = cell["unit"] * 10.0 ** -cell["decimals"][0] if cell else None
        rows.append(row)
    values = pd.DataFrame(rows).astype({c: float for f in FIELDS for c in (f, f"{f}_step")})
    frame = first[["symbol", "report_period", "report_type", "ann_date", "available_at", "announcementId",
                   "document_url", "first_doc_is_revised"]]
    frame = frame.assign(announcementId=frame["announcementId"].astype(str)).merge(values, on="announcementId")
    apply_corrections(frame, corrections,
                      filing_store.stored_texts(args.root / "_raw" / "filings.sqlite", corrections["announcement_id"]))
    filers = pd.read_parquet(args.root / args.version / "announcements.parquet",
                             columns=["secCode", "symbol"]).dropna().drop_duplicates()
    other = disclosures.of_another_company(frame, dict(zip(filers["secCode"].astype(str), filers["symbol"])))
    other &= ~frame["announcementId"].isin(reviewed_documents().index)
    unknown = frame.loc[other, ["announcementId", "symbol", "name", "codes"]].to_dict("records")
    if twice := sorted(set(corrections["announcement_id"]) & set(frame.loc[other, "announcementId"])):
        raise SystemExit(f"{CORRECTIONS}: {twice} are reports of another company; they give no value")
    frame.loc[other, [c for f in FIELDS for c in (f, f"{f}_step")]] = np.nan
    got = frame[list(FIELDS)].notna()
    frame["source"], frame["source_endpoint"] = "cninfo", "static finalpage document"
    frame["quality_status"] = np.select([other, got.all(axis=1), got.any(axis=1)],
                                        ["OTHER_COMPANY", "OK", "PARTIAL"], "NO_VALUE")
    return frame.drop(columns=["name", "codes"]).sort_values(["symbol", "report_period"]), unknown


def cmd_original(args) -> None:
    out, corrections = args.root / args.version, load_corrections()
    first = pd.read_parquet(out / "periodic_reports.parquet")
    frame, unknown = read_documents(args, first, corrections)
    if unknown:
        print(f"documents of another company give no value; review them and add them to {OTHER_COMPANY}: {unknown}")
    save(frame, out / "first_reported_values.parquet", vendor="cninfo",
         pit_violations=int((frame["available_at"] <= frame["ann_date"]).sum()),
         extra={"reports_in_index": int(len(first)), "documents_read": int(len(frame)),
                "field_present_share": frame[list(FIELDS)].notna().mean().round(5).to_dict(),
                "quality": frame["quality_status"].value_counts().to_dict(), "documents_of_another_company": unknown,
                "corrections_sha256": hash_file(CORRECTIONS), "corrections_applied": len(corrections),
                "reader_sha256": hash_file(Path(filing_values.__file__)),
                "pypdf_versions": filing_store.extractor_versions(
                    args.root / "_raw" / "filings.sqlite", frame["announcementId"])})


def pit_inputs(args) -> dict:
    out = args.root / args.version
    decision = json.loads((args.root / "vintage_audit" / f"report_{args.tag}.json").read_text())
    if decision["rule_B"]["decision"] != "PASS":
        raise SystemExit("ENG_FV33 rule B failed: extracted values may not be labelled first reported")
    accepted = set(decision["accepted_fields"])
    inherit = {"income": "unsampled_flow_fields", "cashflow": "unsampled_flow_fields",
               "balance": "unsampled_balance_fields"}
    for statement, columns in SINA_FIELDS.items():
        if decision[inherit[statement]] == "ACCEPT":
            accepted |= set(columns.values()) - set(FIELDS)
    return {"reports": pd.read_parquet(out / "periodic_reports.parquet"),
            "vendor": {s: pd.read_parquet(out / f"vendor_{s}_latest_vintage.parquet")
                       for s in ("income", "balance", "cashflow")},
            "original": pd.read_parquet(out / "first_reported_values.parquet"),
            "events": pd.read_parquet(out / "restatement_events.parquet"),
            "sessions": load_sessions(), "accepted_fields": sorted(accepted)}


def cmd_pit(args) -> None:
    source = pit_inputs(args)
    table, counts = pit_fundamentals.build_pit_statements(**source)
    master = load_master().set_index("symbol")
    year = table["report_period"].dt.year
    gone = table["symbol"].map(master["delisting_date"].notna())
    first = table[table["ann_date"].eq(table["first_ann_date"])]
    coverage = {name: first[mask].groupby(year[mask.index][mask])["symbol"].nunique().to_dict()
                for name, mask in (("listed", ~gone.loc[first.index]), ("delisted", gone.loc[first.index]))}
    table["source"], table["source_endpoint"] = "cninfo+sina", "first documents + getFinanceReport2022"
    inputs = (source["reports"], source["original"], *source["vendor"].values())
    table["retrieved_at"] = max(frame["retrieved_at"].max() for frame in inputs)
    table["quality_status"] = table["value_vintage"].str.upper()
    print(json.dumps(counts, indent=1))
    save(table, args.root / args.version / "pit_statements.parquet", vendor="cninfo+sina",
         pit_violations=int((table["available_at"] <= table["ann_date"]).sum()),
         warnings=("detail_withheld_marks_periods_later_restated_never_use_it_or_its_missingness_as_a_signal",),
         extra={"counts": counts, "symbols_with_first_report_by_year": coverage})


def notices(ann: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Every preview and flash notice of a company in ``ann``, announced from ``start`` to ``end``."""
    return ann[ann["category"].eq("guidance") & ann["symbol"].notna() & ann["doc_kind"].ne("foreign")
               & ann["ann_date"].between(start, end)]


def cmd_fetch_notices(args) -> None:
    """Every guidance and flash notice of delisted names, plus a survivor sample for error rates.

    With ``--every-notice FROM TO``: those of all Shanghai and Shenzhen names announced in that time, into a
    store of its own (``notices_all.sqlite``), which the event tables of ``build`` do not read.
    """
    ann = pd.read_parquet(args.root / args.version / "announcements.parquet")
    if args.every_notice:
        chosen = notices(ann, *args.every_notice)
        chosen = chosen[chosen["symbol"].str.endswith((".SH", ".SZ"))].sort_values("ann_date", ascending=False)
        store = "notices_all.sqlite"
        print(f"notices of all names={len(chosen)}")
    else:
        gone = set(load_master().loc[lambda m: m["delisting_date"].notna(), "symbol"])
        ann = notices(ann, "2010-01-01", "2100-01-01")
        mine = ann[ann["symbol"].isin(gone)]
        check = ann[~ann["symbol"].isin(gone)].sample(600, random_state=20261223)
        chosen, store = pd.concat([mine, check]), "notices.sqlite"
        print(f"delisted notices={len(mine)} survivor check={len(check)}")
    jobs = [(a, u, "annual") for a, u in zip(chosen["announcementId"], chosen["adjunctUrl"])]
    guarded_fetch(args, jobs, args.root / "_raw" / store)


def read_events(root: Path, kind: str) -> list[dict]:
    rows = []
    for path in sorted((root / "_raw" / kind).glob("*.json.gz")):
        body = read_gz(path)
        rows += [{**r, "_retrieved_at": body["retrieved_at"]} for r in body["rows"]]
    return rows


def preview_columns(text: str, title: str, prior: float | None) -> dict:
    """What a preview says of its period's profit, as columns of a table."""
    read = read_preview(text, title, prior)
    return {"profit_lower": read.lower, "profit_upper": read.upper, "growth_lower": read.growth_lower,
            "growth_upper": read.growth_upper, "basis": read.basis, "reading": read.status, "snippet": read.quote}


def notice_events(args, table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(guidance, flash) read from cninfo notices held in the notice store."""
    ann = pd.read_parquet(args.root / args.version / "announcements.parquet")
    ann = ann.set_index(ann["announcementId"].astype(str))
    profit = table.rename(columns={"income_net_profit_parent": "profit"})[
        ["symbol", "report_period", "available_at", "profit"]].dropna()
    keyed = {k: g for k, g in profit.groupby("symbol")}
    guidance, flash = [], []
    store = filing_store.open_store(args.root / "_raw" / "notices.sqlite")
    for aid, parsed, text_z, when in store.execute(
            "SELECT announcement_id, parsed, text_z, retrieved_at FROM filings WHERE error IS NULL"):
        info, text = ann.loc[aid], zlib.decompress(text_z).decode()
        is_flash = "快报" in info["title"]
        period = notice_period(info["title"], text, info["ann_date"])
        row = {"symbol": info["symbol"], "report_period": pd.Timestamp(period) if period else pd.NaT,
               "ann_date": info["ann_date"], "is_revision": bool(re.search("修正|更正|补充", info["title"])),
               "provenance": "original_notice", "source_id": aid, "source": "cninfo",
               "source_endpoint": "static finalpage document", "retrieved_at": when}
        if is_flash:
            cells = json.loads(parsed or "{}")
            flash.append({**row, **{f: cells[f]["blind"] for f in FIELDS if f in cells}})
            continue
        prior = None
        if period and info["symbol"] in keyed:
            g = keyed[info["symbol"]]
            g = g[g["report_period"].eq(pd.Timestamp(period) - pd.DateOffset(years=1))
                  & (g["available_at"] <= info["ann_date"])]
            prior = float(g["profit"].iloc[-1]) if len(g) else None
        guidance.append({**row, **preview_columns(text, info["title"], prior)})
    return pd.DataFrame(guidance), pd.DataFrame(flash)


def cmd_events(args) -> None:
    out, master, sessions = args.root / args.version, load_master(), load_sessions()
    by_code = dict(zip(master["code"].astype(str), master["symbol"]))
    gone = set(master.loc[master["delisting_date"].notna(), "symbol"])
    table = pd.read_parquet(out / "pit_statements.parquet", columns=[
        "symbol", "report_period", "available_at", "income_net_profit_parent"])
    vendor = fundamental_events.eastmoney_guidance(read_events(args.root, "guidance"), by_code, sessions)
    vendor = vendor[vendor["symbol"].notna()].drop_duplicates(["symbol", "report_period"])
    read, flash_read = notice_events(args, table)
    for frame in (read, flash_read):
        frame["available_at"] = fundamental_events.next_session(frame["ann_date"], sessions)

    # error rate of the reader on survivors, against the vendor row of the same date
    check = read[~read["symbol"].isin(gone)].merge(vendor, on=["symbol", "report_period", "ann_date"],
                                                   suffixes=("", "_v"))
    check = check[check["profit_lower_v"].notna()]
    close = lambda a, b: (a - b).abs() <= np.maximum(6e3, 0.006 * b.abs())  # noqa: E731
    good = close(check["profit_lower"], check["profit_lower_v"]) & close(check["profit_upper"], check["profit_upper_v"])
    # does the single vendor date belong to the first notice or to its revision?
    ann = pd.read_parquet(out / "announcements.parquet")
    ann = ann[ann["category"].eq("guidance") & ann["symbol"].notna() & ~ann["title"].str.contains("快报")]
    ann = ann.assign(report_period=pd.to_datetime([notice_period(t) for t in ann["title"]]))
    span = ann.dropna(subset=["report_period"]).groupby(["symbol", "report_period"])["ann_date"].agg(["min", "max", "nunique"])
    span = span[span["nunique"] > 1].reset_index().merge(vendor, on=["symbol", "report_period"])
    counts = {"vendor_rows": int(len(vendor)), "vendor_delisted_symbols": int(vendor["symbol"].isin(gone).sum()),
              "delisted_names_with_guidance_notices": int(ann.loc[ann["symbol"].isin(gone), "symbol"].nunique()),
              "reader_check_n": int(len(check)), "reader_read": round(float(check["profit_lower"].notna().mean()), 4),
              "reader_correct_of_read": round(float(good[check["profit_lower"].notna()].mean()), 4),
              "revised_periods": int(len(span)),
              "vendor_date_is_last_notice": round(float(span["ann_date"].eq(span["max"]).mean()), 4),
              "vendor_date_is_first_notice": round(float(span["ann_date"].eq(span["min"]).mean()), 4)}
    vendor, counts["vendor_rows_moved_to_last_notice"] = fundamental_events.date_at_last_notice(
        vendor, span.set_index(["symbol", "report_period"])["max"], sessions)
    mine = read[read["symbol"].isin(gone)].copy()
    counts["delisted_notices_read"] = int(len(mine))
    counts["excluded_delisted_notice_without_period"] = int(mine["report_period"].isna().sum())
    mine["quality_status"] = np.where(mine["profit_lower"].notna(), "OK", "TEXT_ONLY")
    vendor = vendor[~vendor["symbol"].isin(set(mine["symbol"]))]
    columns = fundamental_events.GUIDANCE_COLUMNS
    guidance = pd.concat([vendor[columns], mine.reindex(columns=columns)], ignore_index=True)
    guidance = guidance[guidance["report_period"].notna() & guidance["available_at"].notna()]
    guidance["is_revision"] = guidance["is_revision"].astype("boolean")
    counts["delisted_symbols_in_table"] = int(guidance.loc[guidance["symbol"].isin(gone), "symbol"].nunique())
    print(json.dumps(counts, indent=1))
    violations = lambda f: int((f["available_at"] <= f["ann_date"]).sum())  # noqa: E731
    save(guidance.sort_values(["symbol", "available_at"]), out / "guidance_events.parquet", vendor="eastmoney+cninfo",
         pit_violations=violations(guidance), extra=counts,
         warnings=("vendor_rows_keep_only_the_last_notice_of_a_period",
                   "guidance_inside_quarterly_reports_is_absent_for_delisted_names"))

    raw = pd.DataFrame(read_events(args.root, "flash"))
    flash = pd.DataFrame({
        "symbol": raw["SECURITY_CODE"].map(by_code), "report_period": pd.to_datetime(raw["REPORT_DATE"]),
        "ann_date": pd.to_datetime(raw[["NOTICE_DATE", "UPDATE_DATE"]].max(axis=1)),
        "revenue": raw["TOTAL_OPERATE_INCOME"], "net_profit_parent": raw["PARENT_NETPROFIT"],
        "provenance": "vendor_latest_row", "source_id": raw["SECURITY_CODE"], "source": "eastmoney",
        "source_endpoint": "RPT_FCI_PERFORMANCEE", "retrieved_at": raw["_retrieved_at"], "quality_status": "OK"})
    flash["available_at"] = fundamental_events.next_session(flash["ann_date"], sessions)
    late = flash_read[flash_read["symbol"].isin(gone)].copy()
    late["quality_status"] = np.where(late["net_profit_parent"].notna(), "OK", "TEXT_ONLY")
    flash = pd.concat([flash[~flash["symbol"].isin(set(late["symbol"]))], late.drop(columns="is_revision")], ignore_index=True)
    flash = flash[flash["symbol"].notna() & flash["report_period"].notna() & flash["available_at"].notna()]
    flash_gone = flash["symbol"].isin(gone)
    save(flash.sort_values(["symbol", "available_at"]), out / "flash_events.parquet", vendor="eastmoney+cninfo",
         pit_violations=violations(flash),
         extra={"delisted_symbols": int(flash.loc[flash_gone, "symbol"].nunique()), "delisted_rows": int(flash_gone.sum())})

    ratings = fundamental_events.rating_events(read_events(args.root, "research"), by_code, sessions)
    unmapped = int(ratings["symbol"].isna().sum())
    ratings = ratings[ratings["symbol"].notna() & ratings["available_at"].notna()]
    save(ratings.sort_values(["symbol", "available_at"]), out / "rating_events.parquet", vendor="eastmoney",
         pit_violations=violations(ratings), extra={
             "unmapped_reports": unmapped, "delisted_symbols": int(ratings.loc[ratings["symbol"].isin(gone), "symbol"].nunique()),
             "reports_by_year": ratings["publish_date"].dt.year.value_counts().sort_index().to_dict(),
             "received_more_than_1_day_late": int(((ratings["ann_date"] - ratings["publish_date"]).dt.days > 1).sum())})


def stored_notices(path: Path, wanted: set[str]) -> dict[str, tuple]:
    """id -> (url, sha256, text, retrieved_at, error) of the ``wanted`` notices; the store is only read, it may be growing."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
    rows = db.execute("SELECT announcement_id, url, sha256, text_z, retrieved_at, error FROM filings")
    found = {aid: (url, sha, None if error is not None or text_z is None else zlib.decompress(text_z).decode(), when, error)
             for aid, url, sha, text_z, when, error in rows if aid in wanted}
    db.close()
    return found


#: The reader as frozen on notices published before 2018-10, by the sha256 of its two files. Nothing seen in
#: a later notice may change them. A build refuses files that differ.
FROZEN_READER = {
    "guidance_values.py": "02630abffaaf49d14396a83f19fb277e318cf403ed97ff71bafa16c7b6d14651",
    "earnings_events.py": "879775c5981566cbac34d7f52546f195f19aa3ec8e258144b32205a86c4a61fe",
}


def reader_state() -> dict:
    """The sha256 of the reader's files as they are now, and the commit that holds exactly these."""
    folder = Path(earnings_events.__file__).parent
    names = [str(folder / name) for name in FROZEN_READER]

    def git(*command: str) -> str:
        return subprocess.run(["git", *command, "--", *names], cwd=folder, capture_output=True, text=True, check=True).stdout.strip()

    return {"reader": {name: hash_file(folder / name) for name in FROZEN_READER},
            "reader_commit": "not committed" if git("status", "--porcelain") else git("log", "-1", "--format=%H")}


#: the time table v1 covers, and so the only one a sample is drawn from
NOTICE_WINDOW = ("2012-01-01", "2026-12-25")
#: ... and the sha256 of the catalogue it lists the notices of (v6_20261226a); another one would give another sample
NOTICE_CATALOGUE = "bee97e1a28cdbe473a1d2e89869f8c50f15623b3a71b7514b47def8eb6ea6587"


def cmd_notice_values(args) -> None:
    """Every preview and flash result of Shanghai and Shenzhen names as first published, and gates G1, G2b (list) and G3.

    Nothing is written when a row could be used on the day of its notice or a rebuild at a cut differs.
    """
    state = {**reader_state(), "command_sha256": hash_file(Path(__file__))}
    if state["reader"] != FROZEN_READER and not args.allow_partial:
        raise SystemExit(f"the reader is not the frozen one: {state['reader']}")
    if args.allow_partial and re.match(r"v\d", args.tag):
        raise SystemExit("--allow-partial rehearses: give it a --tag that is not a version")
    if args.cuts and re.match(r"v\d", args.tag):
        raise SystemExit(f"a version is checked at {NOTICE_CUTS}: no --cuts with this --tag")
    out, sessions = DATA / "earnings_events" / args.tag, load_sessions()
    gone = set(load_master().loc[lambda m: m["delisting_date"].notna(), "symbol"])
    source = args.root / args.version
    start, end = args.every_notice or NOTICE_WINDOW
    # all earlier ones too: a notice of January can revise one of the October before
    listed = notices(pd.read_parquet(source / "announcements.parquet"), "2000-01-01", end)
    listed = listed[listed["symbol"].str.endswith((".SH", ".SZ"))]
    original = pd.read_parquet(source / "first_reported_values.parquet")
    texts: dict[str, tuple] = {}                                # read once: the store may be growing
    stores = [args.root / "_raw" / name for name in ("notices_all.sqlite", *(("notices.sqlite",) if args.allow_partial else ()))]
    for store in stores:
        have = {aid for aid, row in texts.items() if row[2] is not None}
        for aid, row in stored_notices(store, set(listed["announcementId"].astype(str)) - have).items():
            if row[2] is not None or aid not in texts:
                texts[aid] = row

    def table_of(notes: pd.DataFrame, reported: pd.DataFrame) -> pd.DataFrame:
        whole = earnings_events.notice_table(notes, texts, reported, sessions, args.workers)
        return whole[whole["ann_date"] >= start].reset_index(drop=True)

    table = table_of(listed, original)
    fetched = float((~table["quality_status"].isin(earnings_events.NO_TEXT)).mean())
    if fetched < 0.99 and not args.allow_partial:
        raise SystemExit(f"only {fetched:.2%} of the notices are stored; --allow-partial rehearses on them")

    report: dict = {"stores": [str(s) for s in stores], "from": start, "to": end, "notices": len(table), "stored_share": round(fetched, 4),
                    "status": table.groupby(["kind", "quality_status"]).size().rename("n").reset_index().to_dict("records")}
    coverage = earnings_events.completeness(table, gone)
    totals = coverage.groupby("later_delisted")[["notices", "fetched", "first", "first_no_text", "first_read"]].sum()
    report["G1"] = {"by_group": coverage.to_dict("records"), "totals": {
        ("later_delisted" if k else "listed"): {**{c: int(v) for c, v in r.items()}, "read_of_first": round(float(r["first_read"] / max(r["first"], 1)), 4)}
        for k, r in totals.iterrows()}}
    late = ~(table["available_at"] > table["ann_date"])
    report["G3"] = {"available_not_after_announcement": int(late.sum()), "cuts": {}}
    for cut in (pd.Timestamp(c) for c in (args.cuts or NOTICE_CUTS).split(",")):
        if not (table["ann_date"] <= cut).any() or not (table["ann_date"] > cut).any():
            raise SystemExit(f"a cut at {cut.date()} checks nothing: the table has no notice before it or none after it")
        rebuilt = table_of(listed[listed["ann_date"] <= cut], original[original["available_at"] <= cut])
        report["G3"]["cuts"][str(cut.date())] = table_differences(table[table["ann_date"] <= cut], rebuilt, ["document_id"])
    if late.any() or any(cut["differences"] for cut in report["G3"]["cuts"].values()):
        raise SystemExit(f"look-ahead, nothing is written: {report['G3']}")
    by_code = {code: symbol for code, symbol in load_master()[["code", "symbol"]].astype(str).itertuples(index=False)}
    guided = fundamental_events.eastmoney_guidance(read_events(args.root, "guidance"), by_code, sessions)
    guided = guided.assign(kind="preview", vendor_value=(guided["profit_lower"] + guided["profit_upper"]) / 2)
    raw = pd.DataFrame(read_events(args.root, "flash"))
    flash = pd.DataFrame({"symbol": raw["SECURITY_CODE"].map(by_code), "report_period": pd.to_datetime(raw["REPORT_DATE"]), "kind": "flash",
                          "ann_date": pd.to_datetime(raw["NOTICE_DATE"]), "vendor_value": raw["PARENT_NETPROFIT"].astype(float)})
    keys = ["symbol", "report_period", "ann_date", "kind"]
    vendor = pd.concat([guided[[*keys, "vendor_value"]], flash]).dropna().drop_duplicates(keys)
    reported = original.dropna(subset=["net_profit_parent"]).drop_duplicates(["symbol", "report_period"]).set_index(
        ["symbol", "report_period"])["net_profit_parent"]
    to_check = earnings_events.outliers(table, vendor, reported)
    report["G2b"] = {"to_check": len(to_check), "far_from_vendor": int(to_check["far_from_vendor"].sum()),
                     "far_from_report": int(to_check["far_from_report"].sum()), "compared_with_vendor": len(table[table["middle"].notna()].merge(vendor, on=keys))}

    warnings = ("rehearsal_on_a_partial_store_not_for_research",) if args.allow_partial else ()
    if state["reader"] != FROZEN_READER:
        warnings += ("read_with_a_reader_that_is_not_the_frozen_one",)
    extra = {**state, "from": start, "to": end, "rehearsal": bool(args.allow_partial), "statements": str(source),
             "announcements_sha256": hash_file(source / "announcements.parquet"),
             "first_reported_sha256": hash_file(source / "first_reported_values.parquet"), "stored_share": report["stored_share"]}
    save(table, out / "earnings_notices.parquet", vendor="cninfo", pit_violations=int(late.sum()), warnings=warnings, extra=extra)
    save(to_check.assign(retrieved_at=table["retrieved_at"].dropna().max()), out / "outliers_to_check.parquet", vendor="cninfo+eastmoney",
         pit_violations=None, warnings=(*warnings, "holds_later_values_only_to_check_the_reader_never_a_feature"))
    (out / "gates.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "G1"} | {"G1": report["G1"]["totals"]}, ensure_ascii=False, indent=1, default=str))


#: gate G2: notices since the reader was frozen on earlier ones, and the draw
SAMPLE_FROM, SAMPLE_SIZE, SAMPLE_SEED = "2018-10-01", 300, 20261226


def cmd_notice_sample(args) -> None:
    """Draw the random sample of gate G2: once, from table v1 of the whole ``NOTICE_WINDOW``, whatever the arguments.

    ``v1_for_readers/sample.jsonl`` holds the texts and nothing else is in that folder; the program's
    readings of the same notices stay beside the table, in ``sample_key.parquet``.
    """
    folder = DATA / "earnings_events" / args.tag
    path, key, readers = folder / "earnings_notices.parquet", folder / "sample_key.parquet", folder.with_name(f"{args.tag}_for_readers")
    made = json.loads(path.with_suffix(".manifest.json").read_text())
    table_sha = hash_file(path)
    if made["content_hashes"] != {str(path): table_sha}:
        raise SystemExit(f"{path} is not the table its manifest describes")
    if made["extra"].get("rehearsal", True):
        raise SystemExit("the sample is drawn from the complete table, not from a rehearsal")
    if not made["extra"].get("reader") == reader_state()["reader"] == FROZEN_READER:
        raise SystemExit("the table was not read by the frozen reader, or the reader has changed since")
    if made["pit_violation_count"] != 0:
        raise SystemExit("the table has rows with look-ahead")
    if args.tag != "v1" or [made["extra"].get("from"), made["extra"].get("to")] != list(NOTICE_WINDOW):
        raise SystemExit(f"the sample is drawn from table v1 of {NOTICE_WINDOW} only")
    if made["extra"].get("announcements_sha256") != NOTICE_CATALOGUE:
        raise SystemExit("the table was made from another catalogue than the registered one")
    drawn = [*folder.parent.glob("*_for_readers"), *folder.parent.glob("*/sample_key.parquet")]
    if drawn:
        raise SystemExit(f"{drawn[0]} exists: the sample is drawn once")
    table = pd.read_parquet(path)
    sample = earnings_events.draw_sample(table[table["ann_date"] >= SAMPLE_FROM], SAMPLE_SIZE, SAMPLE_SEED)
    texts = stored_notices(args.root / "_raw" / "notices_all.sqlite", set(sample["document_id"]))
    other = [r.document_id for r in sample.itertuples()
             if r.document_id not in texts or texts[r.document_id][1] != r.sha256 or texts[r.document_id][2] is None]
    if other:
        raise SystemExit(f"the store no longer holds the documents the table was read from: {other[:5]}")
    readers.mkdir()
    with (readers / "sample.jsonl").open("w") as f:
        for n, row in enumerate(sample.itertuples(index=False), 1):
            f.write(json.dumps({"number": n, "document_id": row.document_id, "document_url": row.document_url, "symbol": row.symbol,
                                "ann_date": str(row.ann_date.date()), "title": row.title, "text": texts[row.document_id][2]}, ensure_ascii=False) + "\n")
    save(sample, key, vendor="cninfo", pit_violations=None, warnings=("not_for_the_readers",),
         extra={"seed": SAMPLE_SEED, "from": SAMPLE_FROM, "size": SAMPLE_SIZE, "table_sha256": table_sha, "reader": made["extra"]["reader"],
                "reader_commit": made["extra"]["reader_commit"], "command_sha256": hash_file(Path(__file__)),
                "readers_file_sha256": hash_file(readers / "sample.jsonl")})


def feature_keys() -> pd.DataFrame:
    """Every listed A share on the signal days of FUND_C33 (and of its 2014-2015 check), with market value."""
    return pd.concat([fund_c33.panel_keys(fund_c33.load_market(DATA.parent, sample))
                      for sample in (fund_c33.EARLY, fund_c33.MAIN)], ignore_index=True)


def feature_inputs(args) -> dict:
    """First publications and filing readings up to the last day the test may read."""
    out, last = args.root / args.version, [("available_at", "<=", fund_c33.LAST_DAY)]
    return {"reports": pd.read_parquet(out / "periodic_reports.parquet", filters=last),
            "readings": pd.read_parquet(out / "first_reported_values.parquet", filters=last)}


def cmd_features(args) -> None:
    """The panel of the test, and the variant in which restated values replace first ones from their own date."""
    out, keys, inputs = args.root / args.version, feature_keys(), feature_inputs(args)
    table = pd.read_parquet(out / "pit_statements.parquet", filters=[("available_at", "<=", fund_c33.LAST_DAY)])
    gone = load_master().set_index("symbol")["delisting_date"].notna()
    for name, restated in ((PANEL, None), (f"{PANEL}_restated", table)):
        panel = slow_characteristics.signal_panel(keys, **inputs, restated=restated)
        if (panel["fundamentals_available_at"] > panel["trade_date"]).any():
            raise SystemExit("lookahead rows")
        have = panel[list(slow_characteristics.ITEMS)].notna()
        coverage = have.groupby([panel["symbol"].map(gone), panel["trade_date"].dt.year]).mean().round(4)
        save(panel, out / f"{name}.parquet", vendor="derived", pit_violations=0,
             warnings=("no_predictive_statistic_was_computed_first_look_must_be_preregistered",),
             extra={"coverage_by_delisted_year": {f"{'delisted' if k[0] else 'listed'}|{k[1]}": row
                                                  for k, row in coverage.to_dict("index").items()}})


def text_stores(root: Path) -> tuple[Path, Path]:
    """Where the texts of the filings are: those of the index, those of the addendum."""
    return root / "_raw/filings.sqlite", root / ADDENDUM_DOCUMENTS / "_raw/filings.sqlite"


def cmd_addendum(args) -> None:
    """The documents of the list, read by the reader of the other tables, into ``<root>/<ADDENDUM>/``."""
    folder, documents, code = args.root / ADDENDUM, args.root / ADDENDUM_DOCUMENTS, code_state()
    if folder.exists():
        raise SystemExit(f"refusing to write into {folder}")
    listed = pd.read_csv(CONFIGS / f"fundamentals_{ADDENDUM_DOCUMENTS}.csv", dtype=str)
    listed = listed.assign(**{c: pd.to_datetime(listed[c]) for c in ("report_period", "ann_date")})
    index = pd.read_parquet(args.root / args.version / "periodic_reports.parquet")
    if len(listed.merge(index, on=["symbol", "report_period"])) or listed.duplicated(["symbol", "report_period"]).any():
        raise SystemExit("the addendum repeats a report")
    kinds = {end: kind for kind, end in disclosures.PERIOD_END.items()}
    first = listed.rename(columns={"announcement_id": "announcementId"}).assign(
        report_type=listed["report_period"].dt.strftime("%m-%d").map(kinds), first_doc_is_revised=False, source="cninfo",
        source_endpoint="hisAnnouncement/query by company", available_at=disclosures.next_session(listed["ann_date"], load_sessions()))
    args = argparse.Namespace(**{**vars(args), "root": documents, "version": Path("..") / args.version, "threads": 1, "per_second": 1.0})
    HOST_MIN_INTERVAL["static.cninfo.com.cn"] = 1.0
    guarded_fetch(args, list(zip(first["announcementId"], first["document_url"], first["report_type"])), documents / "_raw" / "filings.sqlite")
    readings, others = read_documents(args, first, load_corrections().iloc[:0])
    if others or len(readings) != len(first) or readings["document_sha256"].isna().any():
        raise SystemExit(f"{int(readings['document_sha256'].notna().sum())} of {len(first)} documents stored; of another company: {others}; run it again")
    first["retrieved_at"] = first["announcementId"].map(readings.set_index("announcementId")["retrieved_at"])
    violations = int((first["available_at"] <= first["ann_date"]).sum())
    save(first, folder / "periodic_reports.parquet", vendor="cninfo", pit_violations=violations, extra={
        **code, "by_cause": first["cause"].value_counts().to_dict()})
    save(readings, folder / "first_reported_values.parquet", vendor="cninfo", pit_violations=violations, extra={
        **code, "quality": readings["quality_status"].value_counts().to_dict(), "reader_sha256": hash_file(Path(filing_values.__file__))})


def code_state() -> dict:
    """The commit and the versions that build a table; refuses changed files and a package from another folder."""
    repo = Path(__file__).resolve().parents[1]
    if not Path(quantagent.__file__).resolve().is_relative_to(repo / "src"):
        raise SystemExit(f"quantagent was imported from {quantagent.__file__}, not from {repo}")

    def git(*command: str) -> str:
        return subprocess.run(["git", *command], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

    if git("status", "--porcelain"):
        raise SystemExit("commit first: the manifest names the commit that built the table")
    return {"commit": git("rev-parse", "HEAD"), "versions": {
        "python": sys.version.split()[0], **{m.__name__: m.__version__ for m in (pd, np, pyarrow)}}}


def _rests_job(item: tuple) -> tuple:
    announcement, text, kind = item
    return announcement, completed(zlib.decompress(text).decode(), kind) if text else {}


def read_rests(store: Path, kinds: dict[str, str], workers: int):
    """(announcement id, ``broken_figures.completed``) of every stored filing in ``kinds``; the store is only read."""
    db, ids = sqlite3.connect(f"file:{store.resolve()}?mode=ro", uri=True), sorted(kinds)
    with ProcessPoolExecutor(workers) as cpu:
        for start in range(0, len(ids), 2000):
            part = ids[start: start + 2000]
            rows = db.execute(f"SELECT announcement_id, text_z FROM filings WHERE announcement_id IN ({','.join('?' * len(part))})", part).fetchall()
            yield from cpu.map(_rests_job, [(a, z, kinds[a]) for a, z in rows], chunksize=50)
    db.close()


def cmd_rests(args) -> None:
    """``<root>/<RESTS>/figures.parquet``: every reading behind ``daily`` whose figure is broken over a line end."""
    parts, code = [], code_state()
    for folder, store in zip((args.version, ADDENDUM), text_stores(args.root)):
        readings = pd.read_parquet(args.root / folder / "first_reported_values.parquet", filters=[("available_at", "<=", company_fields.LAST_DAY)])
        readings = readings.astype({"announcementId": str}).set_index("announcementId")
        found = pd.DataFrame([{"announcementId": a, "field": f, **cell} for a, cells in read_rests(store, readings["report_type"].to_dict(), args.workers)
                              for f, cell in cells.items()], columns=["announcementId", "field", "printed", "value", "how"])
        about = readings.loc[found["announcementId"]]
        used = [about[f].iloc[i] for i, f in enumerate(found["field"])]            # a value set by hand is not the one read again
        found = found.assign(**{c: about[c].to_numpy() for c in ("symbol", "report_period", "ann_date", "available_at", "retrieved_at", "document_url")})
        parts.append(found[found["printed"].eq(used)])
    found = pd.concat(parts, ignore_index=True).astype({"printed": float, "value": float})
    found = found.assign(source="cninfo", source_endpoint="static finalpage document", quality_status=np.where(found["value"].notna(), "OK", "LEFT"))
    save(found, args.root / RESTS / "figures.parquet", vendor="cninfo", pit_violations=int((found["available_at"] <= found["ann_date"]).sum()),
         extra={**code, "by_kind": found["how"].value_counts().to_dict()})


def cmd_daily(args) -> None:
    """The company items on every session. The gates come first: a table that fails one is not written."""
    out, code = args.root / DAILY, code_state()
    if out.exists():
        raise SystemExit(f"refusing to write into {out}")
    tables, pit = args.root / args.version, DATA / "pit"
    paths = {name: tables / f"{name}.parquet" for name in (
        "periodic_reports", "first_reported_values", PANEL, "vendor_income_latest_vintage", "vendor_balance_latest_vintage")}
    paths |= {f"added_{name}": args.root / ADDENDUM / f"{name}.parquet" for name in ("periodic_reports", "first_reported_values")}
    paths |= {"rests": args.root / RESTS / "figures.parquet", "previous_rests": args.root / PREVIOUS_RESTS / "figures.parquet",
              "previous": args.root / PREVIOUS / "company_fields.parquet"}
    paths |= {"shares": pit / "share_capital/share_capital.parquet", "industry": pit / "industry_sw/industry_sw.parquet",
              "master": DATA / "security_master.parquet", "scoring": DATA.parent / STUDY_PANEL, "read": READ_ALREADY}
    paths |= {p: DATA.parent / p for p in sorted({*PANELS.values(), fund_c33.MAIN.panel, fund_c33.EARLY.panel})}

    def hashes() -> dict[str, str]:
        return {str(p.relative_to(DATA.parent) if p.is_relative_to(DATA.parent) else p): hash_file(p) for p in paths.values()}

    before, inputs = hashes(), feature_inputs(args)
    last = [("available_at", "<=", company_fields.LAST_DAY)]
    more = {k: pd.concat([inputs[k], pd.read_parquet(paths[f"added_{n}"], filters=last)], ignore_index=True)
            for k, n in (("reports", "periodic_reports"), ("readings", "first_reported_values"))}
    close, shares = company_fields.closes(DATA.parent), pd.read_parquet(paths["shares"])
    keys = company_fields.market_values(close, shares)
    registered, extended = (company_fields.registered_items(keys, **x) for x in (inputs, more))
    gates = {"G1": checks.gate_monthly(registered, pd.read_parquet(paths[PANEL]))}
    against_v1 = checks.changes_by_rule(registered, extended, more["readings"])
    del registered, extended
    rests = pd.read_parquet(paths["rests"])
    more["readings"] = checks.with_rests(more["readings"], rests)
    table = company_fields.with_rules(company_fields.registered_items(keys, **more), more["readings"])
    markets = {name: fund_c33.load_market(DATA.parent, s) for name, s in (("2014-2015", fund_c33.EARLY), ("2016-2025", fund_c33.MAIN))}
    scoring = pd.read_parquet(paths["scoring"], filters=[("trade_date", "<=", company_fields.LAST_DAY), ("buy_excluded", "==", False)],
                              columns=["symbol", "trade_date", "mask_is_suspended", "mask_is_st", "mask_seasoning", "buy_excluded"])
    gates |= {"G2": checks.gate_cuts(table, close, shares, **more), "G3": checks.gate_coverage(table, markets, load_master(), scoring),
              "G4": checks.gate_changes(table, more["reports"], keys),
              "G6": checks.gate_previous(table, pd.read_parquet(paths["previous"]), more["readings"],
                                        checks.changed_rests(rests, pd.read_parquet(paths["previous_rests"])), "assets_not_known")}
    early = checks.early_cells(table, **more)
    sheet, candidates = checks.reading_sheet(more["readings"], *(pd.read_parquet(paths[f"vendor_{k}_latest_vintage"]) for k in ("income", "balance")),
                                             set(pd.read_csv(paths["read"], dtype=str)["row_id"]))
    result = {"gates": gates, "cells_from_before_their_publication": early, "changes_against_daily_v1": against_v1, "rests_of_figures": rests["how"].value_counts().to_dict(),
              "G5": {"status": "PARTLY READ", "sheet": f"{len(sheet)} of {candidates} distant readings, seeds {checks.SHEET_SEEDS}",
                     "passes_with": "g5_reading.json (command daily-read), by two readers who did not build the table"},
              "described": checks.described(table, more["readings"])}
    result = json.loads(json.dumps(result, default=lambda x: x.item()))
    print(json.dumps({k: v for k, v in result.items() if k != "described"}, indent=1))
    if failed := [name for name, gate in gates.items() if not gate["passed"]] + ["early cells"] * any(early.values()):
        raise SystemExit(f"{failed} failed; nothing was written")
    if before != hashes():
        raise SystemExit("an input changed during the build; nothing was written")
    result["G5"] |= write_sheet(sheet, args.root, out)
    save(table, out / "company_fields.parquet", vendor="derived", pit_violations=sum(early.values()),
         warnings=("no_predictive_statistic_was_computed_first_look_must_be_preregistered", "G5_partly_read"), raw=tuple(paths.values()),
         extra={**code, "built_by": BUILDER, "inputs_sha256": before, "units": company_fields.UNITS, **result})


#: what a reader of the filings is not told: our figure, the vendor's, and in which draw the row was
NOT_FOR_READERS = ["draw", "our_value", "vendor_value"]


def write_sheet(sheet: pd.DataFrame, root: Path, out: Path) -> dict[str, str]:
    """``reading/sheet.csv``, the key, and ``for_readers/``: the same rows without ``NOT_FOR_READERS``, in the order of their hashes,
    with the text of every filing. Returns the sha256 of both sheets."""
    names = pd.read_parquet(DATA / "security_master.parquet", columns=["symbol", "name"]).drop_duplicates("symbol").set_index("symbol")["name"]
    sheet = sheet.assign(filing_text=sheet["announcement_id"] + ".txt")[[c for c in sheet if c not in checks.ANSWERS] + ["filing_text", *checks.ANSWERS]]
    sheet.insert(3, "company", sheet["symbol"].map(names))
    texts = {}
    for store in text_stores(root):
        texts |= filing_store.stored_texts(store, sheet["announcement_id"])
    if lacking := set(sheet["announcement_id"]) - set(texts):
        raise SystemExit(f"no text of {sorted(lacking)}; nothing was written")
    files = {"sheet_sha256": out / "reading/sheet.csv", "readers_sheet_sha256": out / "for_readers/sheet.csv"}
    for path, rows in zip(files.values(), (sheet, sheet.drop(columns=NOT_FOR_READERS).sort_values("row_id"))):
        path.parent.mkdir(parents=True)
        rows.to_csv(path, index=False, encoding="utf-8-sig")
    for announcement, text in texts.items():
        (out / "for_readers" / f"{announcement}.txt").write_text(text, encoding="utf-8")
    return {name: hash_file(path) for name, path in files.items()}


def cmd_daily_read(args) -> None:
    """G5: compares the filled sheets of two readers with each other and the table, and records the result for exactly that table."""
    out = args.root / DAILY
    table, target = out / "company_fields.parquet", out / "g5_reading.json"
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    manifest = json.loads(table.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    digest = hash_file(table)
    if digest not in manifest["content_hashes"].values():
        raise SystemExit("the manifest is that of another table")
    sheets = {name: hash_file(out / folder / "sheet.csv") for name, folder in (("sheet_sha256", "reading"), ("readers_sheet_sha256", "for_readers"))}
    if sheets != {name: manifest["extra"]["G5"][name] for name in sheets}:
        raise SystemExit("reading/sheet.csv or for_readers/sheet.csv is not the sheet that was written with the table")
    files, readers = args.answers or [], [name.strip() for name in args.reader or []]
    if len(files) != 2 or len(set(readers)) != 2:
        raise SystemExit("daily-read takes two readers and a file of each")
    answers_sha256 = {name: hash_file(p) for name, p in zip(readers, files)}
    if len(set(answers_sha256.values())) != 2:
        raise SystemExit("daily-read takes two different files: these are the same or a copy")
    sheet, *answers = (pd.read_csv(p, dtype=str, encoding="utf-8-sig", keep_default_na=False) for p in (out / "reading/sheet.csv", *files))
    found = checks.gate_readings(sheet, dict(zip(readers, answers)), manifest["extra"]["built_by"])
    unfinished = target.with_name(".g5_reading.unfinished")
    unfinished.write_text(json.dumps({**found, "table_sha256": digest, **sheets, "answers_sha256": answers_sha256,
                                      "answers": {name: str(p.resolve()) for name, p in zip(readers, files)},
                                      "recorded_at": datetime.now(JST).isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(unfinished, target)
    print(json.dumps(found, ensure_ascii=False, indent=1))


#: columns of periodic_reports that describe documents published after the first one
LATER_DOCUMENTS = ("first_revised_version_date", "n_versions")


def table_differences(published: pd.DataFrame, rebuilt: pd.DataFrame, keys: list[str], leave_out: tuple = ()) -> dict:
    """Compared rows and every difference: a row that one side lacks counts once, an unequal cell once."""
    now, past = (t.drop(columns=[*leave_out]).set_index(keys).sort_index() for t in (published, rebuilt))
    both = now.index.intersection(past.index)
    now_, past_ = now.loc[both], past.loc[both]
    cells = {c: int((~(now_[c].eq(past_[c]) | (now_[c].isna() & past_[c].isna()))).sum()) for c in now}
    result = {"rows": len(now), "rows_only_published": len(now) - len(both), "rows_only_rebuilt": len(past) - len(both),
              "unequal_cells": {c: n for c, n in cells.items() if n}}
    result["differences"] = result["rows_only_published"] + result["rows_only_rebuilt"] + sum(cells.values())
    return result


def cmd_truncation(args) -> None:
    """Rebuild every table from what had been published by each cut-off date and compare it with the published one.

    The first publications, the readings and both panels must not differ in a cell. The statement
    table must hold no headline flow or restated value that its rebuild at the cut lacks.
    """
    out, sessions, source = args.root / args.version, load_sessions(), pit_inputs(args)
    names = ("periodic_reports", "first_reported_values", "pit_statements", PANEL, f"{PANEL}_restated")
    published = {name: pd.read_parquet(out / f"{name}.parquet") for name in names}
    announcements, corrections = pd.read_parquet(out / "announcements.parquet"), load_corrections()
    keyed = {k: f.set_index(["symbol", "report_period"]) for k, f in source["vendor"].items()}
    source["vendor"]["balance"] = keyed["balance"].assign(
        par_ratio=pit_fundamentals.par_ratio(keyed["income"], keyed["balance"])).reset_index()

    announced = published["periodic_reports"].set_index(["symbol", "report_period"])["ann_date"]
    corrected = pit_fundamentals.last_corrections(announced, source["events"])

    def as_of(frame: pd.DataFrame, cut: pd.Timestamp) -> pd.DataFrame:
        # The vendor overwrites its copy. Published after the cut, or corrected after it, a period
        # shows nothing of what the copy held at the cut: only registered capital, which
        # restatements do not touch, is kept.
        frame = frame.copy()
        keep = {"symbol", "report_period", *pit_fundamentals.SHARE_FACTS, *pit_fundamentals.VENDOR_META}
        gone = (frame["vendor_publish_date"] > cut) | pd.MultiIndex.from_frame(
            frame[["symbol", "report_period"]]).isin(corrected.index[corrected > cut])
        frame.loc[gone, [c for c in frame if c not in keep]] = np.nan
        return frame

    tables = {name: {"sha256": hash_file(out / f"{name}.parquet"), "cuts": {}} for name in names}
    unused: dict[str, dict] = {}
    for cut in (pd.Timestamp(c) for c in (args.cuts or TRUNCATION_CUTS).split(",")):
        _, reports = first_reports(announcements[announcements["ann_date"] <= cut], sessions)
        readings, _ = read_documents(args, reports, corrections[
            corrections["announcement_id"].isin(reports["announcementId"].astype(str))])
        statements, _ = pit_fundamentals.build_pit_statements(**{
            **source, "reports": reports, "original": readings,
            "events": source["events"][source["events"]["ann_date"] <= cut],
            "vendor": {k: as_of(f, cut) for k, f in source["vendor"].items()}})
        statements = statements[statements["available_at"] <= cut]
        leaks = pit_fundamentals.values_from_after(published["pit_statements"], statements, cut)
        # accepted balance items may rest on a later vendor copy; that is what the audit measured
        must_hold = [i for i in leaks.index if i[0] == "restated" or i[1].startswith(("income_", "cashflow_"))]
        found = {"pit_statements": {
            "rows": int((published["pit_statements"]["available_at"] <= cut).sum()),
            "differences": int(leaks.loc[must_hold, "from_later"].sum())}}
        unused[str(cut.date())] = {f"{vintage}|{column}": row.to_dict() for (vintage, column), row
                                   in leaks.drop(index=must_hold)[lambda t: t["from_later"] > 0].iterrows()}
        for name, rebuilt, leave_out in (("periodic_reports", reports, LATER_DOCUMENTS),
                                         ("first_reported_values", readings, ())):
            then = published[name][published[name]["ann_date"] <= cut]
            found[name] = table_differences(then, rebuilt, ["symbol", "report_period"], leave_out)
        for name, restated in ((PANEL, None), (f"{PANEL}_restated", statements)):
            then = published[name][published[name]["trade_date"] <= cut]
            rebuilt = slow_characteristics.signal_panel(
                then[["symbol", "trade_date", "market_value"]], reports, readings, restated=restated)
            found[name] = table_differences(then, rebuilt, ["symbol", "trade_date"])
        for name in names:
            tables[name]["cuts"][str(cut.date())] = found[name]
        print(cut.date(), json.dumps(found), flush=True)
    cuts = [cut for table in tables.values() for cut in table["cuts"].values()]
    differences = sum(cut["differences"] for cut in cuts)
    (out / f"truncation_report_{args.tag}.json").write_text(json.dumps({
        "tables": tables, "differences": differences, "columns_left_out": {"periodic_reports": LATER_DOCUMENTS},
        "unused_vendor_balance_items_from_after_cut": unused}, indent=1))
    if differences or not all(cut["rows"] for cut in cuts):
        raise SystemExit(f"FAILED: {differences} values were not known at the cut, or a table had no rows to compare")


MEMORY_LIMIT_GB = 6.0


def cmd_build(args) -> None:
    """original -> pit -> events -> features -> truncation, each in its own process.

    Refuses to start until every filing the registered test needs is stored, unless
    ``--allow-partial`` (for rehearsals under another --root).
    """
    first, needed = filing_jobs(args)
    db = filing_store.open_store(args.root / "_raw" / "filings.sqlite")
    have = first["announcementId"].astype(str).isin(filing_store.stored_ids(db))
    status = {"needed_filings": int(needed.sum()), "needed_stored": int((needed & have).sum()),
              "later_filings": int((~needed).sum()), "later_stored": int((~needed & have).sum())}
    print(json.dumps(status), flush=True)
    if status["needed_stored"] < status["needed_filings"] and not args.allow_partial:
        raise SystemExit("BLOCKED: needed filings are not all stored")
    stages = {}
    for stage in ("original", "pit", "events", "features", "truncation"):
        command = [sys.executable, __file__, stage, "--root", str(args.root), "--version", args.version,
                   "--tag", args.tag, "--workers", str(args.workers), "--cuts", args.cuts or TRUNCATION_CUTS]
        begun = datetime.now(JST)
        process = subprocess.Popen(command)
        _, code, usage = os.wait4(process.pid, 0)
        stages[stage] = {"seconds": round((datetime.now(JST) - begun).total_seconds()),
                         "peak_gb": round(usage.ru_maxrss / 1024 ** 2, 2)}
        print(f"STAGE {stage} {stages[stage]} exit={os.waitstatus_to_exitcode(code)}", flush=True)
        if code or stages[stage]["peak_gb"] > MEMORY_LIMIT_GB:
            raise SystemExit(f"{stage} failed or exceeded {MEMORY_LIMIT_GB} GB")
    (args.root / args.version / f"build_{args.tag}.json").write_text(
        json.dumps({**status, "stages": stages}, indent=1))


#: at most this many processes read the stored texts
HOLDER_WORKERS = 3
#: gates of the holder counts, version 3, written before version 3 was built. They differ from those of
#: versions 1 and 2 (whose failures docs/DATA.md keeps) because those counted pre-listing periods, which
#: have no public shareholders, and compared all ordinary shares with a vendor that often counts A shares.
#: G2: among reports of companies listed at the period end, a number in this share of every year x type
#: G3: where the vendor has a number it equals ``holders`` or ``holders_a``: overall, and in every cell
#: G4: the jumps beyond this factor are listed      G5: misreadings a blind reading of 240 rows may find
HOLDERS_MIN_NUMBER, HOLDERS_MIN_EQUAL, HOLDERS_MIN_EQUAL_CELL = 0.97, 0.99, 0.98
HOLDERS_JUMP, HOLDERS_MAX_MISREAD = 5.0, 1
#: gate 3 also needs the vendor to hold this share of the table's numbers. The floor was set after v3 had been
#: seen (0.927): it guards against a later loss and is no evidence for this table
HOLDERS_MIN_COMPARED = 0.90
HOLDERS_REPORT, HOLDERS_RAW = "RPT_HOLDERNUM_DET", "holder_counts_eastmoney"
HOLDERS_PAGES, HOLDERS_REFETCH = "holder_pages.sqlite", ("pages_not_stored", "no_number")
#: the blind sheet: rows, seed, unusual cases among them, rows per file, characters of one excerpt
HOLDERS_SEED, HOLDERS_SHEET_ROWS, HOLDERS_PER_FILE, HOLDER_EXCERPT = 20261227, 240, 60, 1200
HOLDERS_UNUSUAL = {"read_sum": 15, "split_or_layout": 25, "long_jump": 10, "later_date": 10}
#: where a reader should look; independent of what the program took. The last form is a table whose words
#: stand only behind its values
HOLDER_PLACE = re.compile(r"股\s*东\s*(?:总|人\s*数|户\s*数|数)|普\s*通\s*股\s*股(?!东\s*(?:权益|大会))|共\s*有[^。\n]{0,8}股\s*东"
                          r"|报\s*告\s*期\s*末?[^。]{0,12}?\d{1,3}(?:,\d{3})+\s*(?=\(|年\s*度\s*报\s*告|报\s*告\s*期\s*末)")
HOLDER_WINDOW = (150, 300)


def wrong_documents() -> set[str]:
    """Documents of which the corrections table keeps no figure: filed under the wrong report."""
    rows = load_corrections()
    blank = rows[rows["value"] == ""].groupby("announcement_id")["field"].nunique()
    return set(blank.index[blank == len(FIELDS)])


def mark_one_class(table: pd.DataFrame, root: Path) -> None:
    """The listed cells that count one share class or do not add up, in place.

    Where the report gives the other class as well (``holder_counts.second_classes``), ``holders`` is the
    sum, or the total where the report prints it. Where it does not, ``holders`` is empty (``one_class``)
    and ``holders_a`` holds the A count if the report says that it is one. A later number stays only if
    the report prints it with classes that add up to it. ``read_number`` in the list is what the reader
    takes from the cell and ``second_count`` what the rule finds for the other classes (empty: nothing);
    a row that is missing or reads otherwise ends the build.
    """
    listed = pd.read_csv(HOLDERS_ONE_CLASS, dtype=str, keep_default_na=False)
    texts = holder_whole_texts(root, list(listed["announcement_id"]))
    place, problems = dict(zip(table["announcement_id"], table.index)), []
    for row in listed.itertuples():
        i = place.get(row.announcement_id)
        if i is None or pd.isna(table.at[i, "holders"]) or table.at[i, "holders"] != int(row.read_number):
            problems.append(row.announcement_id)
            continue
        text, later = texts.get(row.announcement_id, ""), table.at[i, "holders_later"]
        if pd.notna(later) and not holder_counts.breakdown_adds_up(text, int(later)):
            table.loc[i, ["holders_later", "later_date_kind"]] = pd.NA, None
        a = int(row.holders_a) if row.holders_a else None
        other = holder_counts.second_classes(text, a) if a else None
        if (sum(other[0].values()) if other else None) != (int(row.second_count) if row.second_count else None):
            problems.append(row.announcement_id)
            continue
        if other is None:
            table.loc[i, ["holders", "holders_a"]] = pd.NA, pd.NA if a is None else a
            table.at[i, "quality"] = "one_class"
            continue
        total = a + sum(other[0].values())
        table.loc[i, ["holders", "holders_a"]] = total, a
        table.at[i, "quality"] = "read" if holder_counts.breakdown_adds_up(text, total) else "read_sum"
        table.at[i, "snippet"] = f"{table.at[i, 'snippet']} || {other[1]}"
    if problems:
        raise SystemExit(f"{HOLDERS_ONE_CLASS}: the table does not read these as listed: {problems}")


def holder_whole_texts(root: Path, ids: list[str]) -> dict[str, str]:
    """The stored text of each document and, behind it, the pages of it that were fetched again."""
    texts: dict[str, str] = {}
    for store in text_stores(root):
        db = sqlite3.connect(read_only(store), uri=True)
        for aid in ids:
            if found := db.execute("SELECT text_z FROM filings WHERE announcement_id = ?", (aid,)).fetchone():
                texts[aid] = zlib.decompress(found[0]).decode("utf-8", "replace") if found[0] else ""
        db.close()
    pages_store = root / "_raw" / HOLDERS_PAGES
    if pages_store.exists():
        db = sqlite3.connect(read_only(pages_store), uri=True)
        for aid in list(texts):
            if pages := holder_pages.stored_pages(db, aid):
                texts[aid] += "\f。" + "\f".join(text for text, _ in pages)
        db.close()
    return texts


def read_only(store: Path) -> str:
    """URI that opens ``store`` without writing: ``immutable`` unless changes still wait in its log."""
    if not store.is_file():
        raise SystemExit(f"{store} does not exist")     # an immutable open would create an empty file
    log = Path(f"{store}-wal")
    return f"file:{store.resolve()}?{'mode=ro' if log.exists() and log.stat().st_size else 'immutable=1'}"


def _read_report(text: str, cut: bool, fetched: list | None, period, lowest: int) -> tuple:
    """(reading, where it was read): the stored text, then the pages fetched again, then their layout.

    ``cut`` says that the stored text ends before the document does.
    """
    reading = holder_counts.read_holders(text, period, lowest)
    if reading.quality == "no_words" and cut:
        reading = replace(reading, quality="pages_not_stored")
    if reading.quality not in HOLDERS_REFETCH or fetched is None:
        return reading, "stored"
    other = None
    for name, body in (("fetched", "\n\f".join(t for t, _ in fetched)),
                       ("fetched_layout", "\n\f".join(layout for _, layout in fetched))):
        got = holder_counts.read_holders(body, period, lowest, context=text)
        if got.holders is not None:
            if got.holders_later is None:
                got = replace(got, holders_later=reading.holders_later, later_date_kind=reading.later_date_kind)
            return got, name
        other = other or got
    # no number anywhere: the pages give the clearer reason, or say that the words stand without one
    if other.quality not in ("no_words", "no_number", "no_text"):
        return other, "fetched"
    if reading.quality == "pages_not_stored":
        return replace(reading, quality="no_number" if other.quality == "no_number" else "no_words"), "fetched"
    return reading, "stored"


def _holders_job(item: tuple) -> list[dict]:
    store, pages_store, part = item
    db = sqlite3.connect(read_only(store), uri=True)
    stored = db.execute("SELECT announcement_id, sha256, retrieved_at, pages, text_z FROM filings WHERE announcement_id "
                        f"IN ({','.join('?' * len(part))})", [aid for aid, *_ in part]).fetchall()
    db.close()
    again = sqlite3.connect(read_only(pages_store), uri=True) if pages_store.exists() else None
    wanted, rows = {aid: rest for aid, *rest in part}, []
    for aid, sha, when, pages, text_z in stored:
        period, listed = wanted[aid]
        text = zlib.decompress(text_z).decode("utf-8", "replace") if text_z else ""
        fetched = holder_pages.stored_pages(again, aid, sha) if again else None
        # pages = 0 is an HTML document, which is stored whole
        cut = bool(pages) and text.count("\f") + 1 < pages
        reading, source = _read_report(text, cut, fetched, period, holder_counts.PLAUSIBLE[0])
        before = None
        if not listed:
            # an unlisted company may have a handful of holders; what was printed is kept apart
            early, source = _read_report(text, cut, fetched, period, 2)
            before = early.holders
            reading = replace(early, holders=None, holders_a=None, holders_later=reading.holders_later,
                              later_date_kind=reading.later_date_kind, quality="before_listing")
        rows.append({"announcement_id": aid, "stored_sha256": sha, "retrieved_at": when, "holders": reading.holders,
                     "holders_a": reading.holders_a, "holders_before_listing": before,
                     "holders_later": reading.holders_later, "later_date_kind": reading.later_date_kind,
                     "other_values": list(reading.other_values), "label": reading.label, "snippet": reading.snippet,
                     "quality": reading.quality, "read_from": source, "split_label": reading.split_label})
    if again:
        again.close()
    return rows


def holder_documents(args) -> list[tuple[Path, pd.DataFrame]]:
    """(store of the texts, first reports whose texts it holds): those of the index, those of the addendum."""
    columns = ["symbol", "report_period", "report_type", "ann_date", "available_at", "announcementId",
               "document_sha256", "quality_status"]
    return [(store, pd.read_parquet(args.root / folder / "first_reported_values.parquet", columns=columns)
             .astype({"announcementId": str}).rename(columns={"announcementId": "announcement_id"}))
            for folder, store in zip((args.version, ADDENDUM), text_stores(args.root))]


def store_digest(store: Path, ids: list[str]) -> dict:
    """What was read of one text store, too large to hash as a file: a digest over its documents."""
    db, total, ids = sqlite3.connect(read_only(store), uri=True), hashlib.sha256(), sorted(ids)
    for start in range(0, len(ids), 900):
        part = ids[start:start + 900]
        for aid, sha, text_z in sorted(db.execute("SELECT announcement_id, sha256, text_z FROM filings WHERE "
                                                  f"announcement_id IN ({','.join('?' * len(part))})", part)):
            total.update(f"{aid} {sha} {hashlib.sha256(text_z or b'').hexdigest()}\n".encode())
    db.close()
    return {"documents": len(ids), "sha256": total.hexdigest()}


def pages_digest(store: Path) -> dict:
    """The same for the store of pages fetched again: every document's state and every page."""
    db, total = sqlite3.connect(read_only(store), uri=True), hashlib.sha256()
    documents = db.execute("SELECT announcement_id, sha256, status FROM documents ORDER BY announcement_id").fetchall()
    for row in documents:
        total.update(f"{row[0]} {row[1]} {row[2]}\n".encode())
    for aid, sha, page, text_z, layout_z in db.execute(
            "SELECT announcement_id, sha256, page, text_z, layout_z FROM pages ORDER BY announcement_id, page"):
        total.update(f"{aid} {sha} {page} {hashlib.sha256(text_z).hexdigest()} "
                     f"{hashlib.sha256(layout_z).hexdigest()}\n".encode())
    db.close()
    return {"documents": len(documents), "sha256": total.hexdigest()}


def holder_inputs(args) -> dict:
    """The sha256 of everything the table is built from."""
    pages_store = args.root / "_raw" / HOLDERS_PAGES
    files = [*(args.root / folder / "first_reported_values.parquet" for folder in (args.version, ADDENDUM)),
             DATA / "security_master.parquet", CORRECTIONS, HOLDERS_ONE_CLASS]
    return {"files": {str(path): hash_file(path) for path in files},
            "text_stores": {str(store): store_digest(store, list(first["announcement_id"]))
                            for store, first in holder_documents(args)},
            "page_store": {str(pages_store): pages_digest(pages_store)} if pages_store.exists() else None,
            "digest_of_a_store": "sha256 over one line per document: id, document sha256, sha256 of the stored "
                                 "compressed text (pages: and of each page's text and layout)"}


def add_history(table: pd.DataFrame) -> None:
    """Two marks a user can set limits on without looking ahead: each row against the company's earlier
    reports that were available no later than itself.

    ``ratio_to_previous``: the number over the latest earlier one. ``same_number_quarters_ago``: the
    smallest number of quarters (1 to 4) back at which the same number stood, a repeated (stale) figure.
    """
    ratio, stood = pd.Series(np.nan, index=table.index), pd.Series(pd.NA, index=table.index, dtype="Int64")
    have = table[table["holders"].notna()].sort_values(["symbol", "report_period"])
    for _, rows in have.groupby("symbol", sort=False):
        earlier: list[tuple] = []
        for i, period, available, holders in zip(rows.index, rows["report_period"], rows["available_at"],
                                                 rows["holders"]):
            known = [(p, n) for p, a, n in earlier if a <= available]
            if known:
                ratio[i] = round(holders / known[-1][1], 4)
            for p, n in reversed(known):
                quarters = (period.year - p.year) * 4 + (period.month - p.month) // 3
                if quarters <= 4 and n == holders:
                    stood[i] = quarters
                    break
            earlier.append((period, available, holders))
    table["ratio_to_previous"], table["same_number_quarters_ago"] = ratio, stood


def one_report_outliers(table: pd.DataFrame, vendor: pd.DataFrame) -> pd.DataFrame:
    """Numbers more than HOLDERS_JUMP times off both the previous and the next report of the company, which
    the second source does not have: mostly misprints of the reports.

    The test uses the next report, so it is known only afterwards: listed beside the table, nothing changed.
    """
    key = ["symbol", "report_period"]
    have = table[table["holders"].notna()].sort_values(key).merge(
        vendor[[*key, "HOLDER_NUM"]].drop_duplicates(key), on=key, how="left")
    number = have["holders"].astype(float)
    group = number.groupby(have["symbol"])
    before, after = group.shift(), group.shift(-1)
    off = ((number > HOLDERS_JUMP * before) & (number > HOLDERS_JUMP * after)) | (
        (number * HOLDERS_JUMP < before) & (number * HOLDERS_JUMP < after))
    held = have["HOLDER_NUM"].eq(number) | have["HOLDER_NUM"].eq(have["holders_a"].astype(float))
    out = have.assign(previous_holders=before, next_holders=after, second_source=have["HOLDER_NUM"],
                      note="known only afterwards: uses the next report and the second source")[off & ~held]
    return out[[*key, "report_type", "announcement_id", "previous_holders", "holders", "next_holders",
                "second_source", "note"]]


def holder_table(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per first report, the first reports)."""
    listing = load_master().set_index("symbol")["listing_date"]
    pages_store, jobs, firsts = args.root / "_raw" / HOLDERS_PAGES, [], []
    if not pages_store.exists() and not args.without_pages:
        raise SystemExit(f"{pages_store} is missing; --without-pages builds the table that says what to fetch")
    for store, first in holder_documents(args):
        listed = ~(first["report_period"] < pd.to_datetime(first["symbol"].map(listing)))
        work = [(a, p.date(), bool(x)) for a, p, x in zip(first["announcement_id"], first["report_period"], listed)]
        jobs += [(store, pages_store, work[i:i + 900]) for i in range(0, len(work), 900)]
        firsts.append(first)
    first = pd.concat(firsts, ignore_index=True)
    with ProcessPoolExecutor(min(args.workers, HOLDER_WORKERS)) as pool:
        read = pd.DataFrame([row for rows in pool.map(_holders_job, jobs) for row in rows])
    table = first.rename(columns={"quality_status": "report_status"}).merge(
        read, on="announcement_id", how="left", validate="one_to_one")
    if absent := table.loc[table["stored_sha256"].isna(), "announcement_id"].tolist():
        raise SystemExit(f"{len(absent)} documents named by the report table are not in the text store, "
                         f"e.g. {absent[:3]}")
    if changed := int(table["stored_sha256"].ne(table["document_sha256"]).sum()):
        raise SystemExit(f"{changed} stored documents are not the ones the report table names")
    other = table["report_status"].eq("OTHER_COMPANY")
    numbers = ["holders", "holders_a", "holders_before_listing", "holders_later"]
    table.loc[other, [*numbers, "later_date_kind", "label", "snippet"]] = None
    table.loc[other, "quality"] = "other_company"
    table["other_values"] = [v if isinstance(v, list) and not o else [] for v, o in zip(table["other_values"], other)]
    table["split_label"] = table["split_label"].astype(bool)
    table = table.astype({c: "Int64" for c in numbers})
    wrong = table["announcement_id"].isin(wrong_documents())
    table.loc[wrong, numbers] = pd.NA
    table.loc[wrong, ["later_date_kind", "label", "snippet"]] = None
    table.loc[wrong, "quality"] = "wrong_document"
    table["other_values"] = [[] if w else v for v, w in zip(table["other_values"], wrong)]
    mark_one_class(table, args.root)
    table["source"], table["source_endpoint"] = "cninfo", "static finalpage document"
    table["quality_status"] = np.where(table["holders"].notna(), "OK", "NO_VALUE")
    table = table.sort_values(["symbol", "report_period"]).reset_index(drop=True)
    add_history(table)
    columns = ["symbol", "report_period", "report_type", "ann_date", "available_at", "announcement_id",
               "document_sha256", "holders", "holders_a", "holders_before_listing", "holders_later",
               "later_date_kind", "other_values", "label", "snippet", "quality", "read_from", "split_label",
               "ratio_to_previous", "same_number_quarters_ago", "source", "source_endpoint", "retrieved_at",
               "quality_status"]
    return table[columns], first


def by_cell(frame: pd.DataFrame) -> pd.core.groupby.DataFrameGroupBy:
    """Rows grouped by year of the report period and report type."""
    return frame.groupby(frame["report_period"].dt.year.astype(str) + " " + frame["report_type"])


def holder_jumps(table: pd.DataFrame) -> pd.DataFrame:
    """Rows more than HOLDERS_JUMP times above or below the company's previous report that has a number."""
    have = table[table["holders"].notna()].sort_values(["symbol", "report_period"])
    before = have.groupby("symbol")[["report_period", "holders", "announcement_id", "snippet"]].shift()
    have = have.assign(**{f"previous_{c}": before[c] for c in before})
    ratio = have["holders"].astype(float) / have["previous_holders"].astype(float)
    jumps = have[(ratio > HOLDERS_JUMP) | (ratio < 1 / HOLDERS_JUMP)]
    return jumps.assign(ratio=ratio[jumps.index].round(3))[[
        "symbol", "report_period", "report_type", "previous_report_period", "previous_holders", "holders", "ratio",
        "announcement_id", "snippet", "previous_announcement_id", "previous_snippet"]]


def listed_at_period_end(table: pd.DataFrame, master: pd.DataFrame) -> pd.Series:
    """Whether the company was listed on the last day of the report period."""
    by = master.set_index("symbol")
    start = pd.to_datetime(table["symbol"].map(by["listing_date"]))
    end = pd.to_datetime(table["symbol"].map(by["delisting_date"]))
    return ~(table["report_period"] < start) & ~(table["report_period"] >= end)


def holder_gates(table: pd.DataFrame, first: pd.DataFrame, master: pd.DataFrame) -> dict:
    """The gates that need neither a second source nor a reader, by year and report type."""
    key = ["symbol", "report_period"]
    missing = first[key].merge(table[key], on=key, how="left", indicator=True)["_merge"].ne("both")
    listed = listed_at_period_end(table, master)
    cells = {}
    for cell, rows in by_cell(table[listed]):
        cells[cell] = {"rows": len(rows), "with_a_number": round(float(rows["holders"].notna().mean()), 5),
                       "with_a_later_number": int(rows["holders_later"].notna().sum()),
                       "with_an_a_share_number": int(rows["holders_a"].notna().sum()),
                       "quality": rows["quality"].value_counts().to_dict()}
    failed = {c: v["with_a_number"] for c, v in cells.items() if v["with_a_number"] < HOLDERS_MIN_NUMBER}
    jumps = holder_jumps(table)
    return {
        "G1_every_first_report_has_a_row": {
            "first_reports": len(first), "rows": len(table), "without_a_row": int(missing.sum()),
            "rows_twice": int(table.duplicated(key).sum()),
            "status": "PASS" if not missing.any() and len(first) == len(table)
            and not table.duplicated(key).any() else "FAIL"},
        "G2_number_among_listed_companies_by_year_and_type": {
            "threshold": HOLDERS_MIN_NUMBER, "rows_listed": int(listed.sum()), "rows_not_listed": int((~listed).sum()),
            "cells": len(cells), "failed_cells": failed,
            "with_a_number_overall": round(float(table.loc[listed, "holders"].notna().mean()), 5),
            "status": "FAIL" if failed else "PASS", "by_cell": cells},
        "G3_equal_to_the_second_source": {"threshold": HOLDERS_MIN_EQUAL, "threshold_by_cell": HOLDERS_MIN_EQUAL_CELL,
                                          "status": "NOT_RUN",
                                          "written_by": "holders-second-source, to second_source.json"},
        "G4_jumps_against_the_previous_report": {
            "factor": HOLDERS_JUMP, "count": len(jumps),
            "rows": json.loads(jumps.to_json(orient="records", date_format="iso", force_ascii=False))},
        "G5_blind_reading": {"rows": HOLDERS_SHEET_ROWS, "max_misreadings": HOLDERS_MAX_MISREAD, "status": "NOT_RUN",
                             "written_by": "the readers of holders_<tag>_for_readers, not by this program"}}


def record_gates(manifest: Path, gates: dict, **extra) -> None:
    """A manifest says passed only if every gate was run and passed; gates run later are merged into it."""
    body = json.loads(manifest.read_text(encoding="utf-8"))
    status = body["extra"].get("gates", {}) | {name: gate.get("status", "reported") for name, gate in gates.items()}
    body["extra"] |= {"gates": status, **extra}
    body["warnings"] = [w for w in body["warnings"] if not re.match(r"G\d_\w+ is ", w)] + [
        f"{name} is {s}" for name, s in status.items() if s in ("NOT_RUN", "FAIL")]
    if "FAIL" in status.values():
        body["quality_status"] = "failed"
    elif body["quality_status"] != "failed":
        body["quality_status"] = "warning" if body["warnings"] else "passed"
    unfinished = manifest.with_name(f".{manifest.name}.unfinished")
    unfinished.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(unfinished, manifest)


def unfinished_folder(out: Path, hint: str) -> Path:
    """Where ``out`` is written before it takes its name; neither may exist already."""
    unfinished = out.with_name(f"{out.name}.partial")
    for path in (out, unfinished):
        if path.exists():
            raise SystemExit(f"refusing to write into {path}; {hint}")
    return unfinished


def cmd_holders(args) -> int:
    """``<root>/holders_<tag>/holders.parquet``: reads only the stored texts and the two report tables."""
    out, code = args.root / f"holders_{args.tag}", code_state()
    partial_folder = unfinished_folder(out, "use a new --tag")
    table, first = holder_table(args)
    gates = holder_gates(table, first, load_master())
    inputs = holder_inputs(args)
    pages_store = args.root / "_raw" / HOLDERS_PAGES
    save(table, partial_folder / "holders.parquet", vendor="cninfo",
         pit_violations=int((table["available_at"] <= table["ann_date"]).sum()),
         raw=(*(args.root / folder / "first_reported_values.parquet" for folder in (args.version, ADDENDUM)),
              *([pages_store] if pages_store.exists() else [])),
         extra={**code, "built_by": BUILDER, "inputs": inputs, "quality": table["quality"].value_counts().to_dict(),
                "reader_sha256": hash_file(Path(holder_counts.__file__))})
    manifest = partial_folder / "holders.manifest.json"
    record_gates(manifest, gates)
    manifest.write_text(manifest.read_text(encoding="utf-8").replace(str(partial_folder), str(out)), encoding="utf-8")
    (partial_folder / "checks.json").write_text(json.dumps(
        {"table_sha256": hash_file(partial_folder / "holders.parquet"), "gates": gates}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    partial_folder.rename(out)
    print(f"wrote {out}")
    for name, gate in gates.items():
        print(name, json.dumps({k: v for k, v in gate.items() if k not in ("by_cell", "rows")}, ensure_ascii=False))
    return 4 if any(gate.get("status") == "FAIL" for gate in gates.values()) else 0


def fetch_holder_counts(raw: Path, ends: pd.DatetimeIndex) -> None:
    """One file per period end not yet stored; one request a second; the first refusal ends the run."""
    HOST_MIN_INTERVAL["datacenter-web.eastmoney.com"] = 1.0
    client = HttpClient(timeout=30, max_attempts=1, follow_redirects=False, max_bytes=MAX_PAGE_BYTES)
    columns = ("SECURITY_CODE", "SECURITY_NAME_ABBR", "END_DATE", "HOLDER_NUM", "HOLD_NOTICE_DATE")
    raw.mkdir(parents=True, exist_ok=True)
    for end in ends:
        path, where = raw / f"{end.date()}.json.gz", f"(END_DATE='{end.date()}')"
        if path.exists():
            continue
        try:
            rows = fetch_rows(client, HOLDERS_REPORT, columns, where, ("SECURITY_CODE", "END_DATE"), empty_ok=True)
        except DatacenterError as exc:
            raise SystemExit(f"stopped at the first refusal or incomplete answer, will not retry: {exc}") from exc
        unfinished = path.with_name(f".{path.name}.unfinished")
        unfinished.write_bytes(gzip.compress(json.dumps(
            {"report": HOLDERS_REPORT, "endpoint": DATACENTER, "where": where, "retrieved_at": utc_now(),
             "complete": True, "rows": rows}, ensure_ascii=False).encode()))
        os.replace(unfinished, path)
        print(f"{utc_now()} {end.date()} rows={len(rows)}", flush=True)


def holder_vendor(raw: Path, ends: pd.DatetimeIndex, master: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(the vendor's count per symbol and period end, what was read)."""
    if lacking := [str(end.date()) for end in ends if not (raw / f"{end.date()}.json.gz").exists()]:
        raise SystemExit(f"{len(lacking)} period ends not downloaded, e.g. {lacking[:3]}; pass --allow-network")
    frame = pd.DataFrame([row for end in ends for row in read_gz(raw / f"{end.date()}.json.gz")["rows"]])
    frame["symbol"] = frame["SECURITY_CODE"].map(master.drop_duplicates("code").set_index("code")["symbol"])
    frame["report_period"] = pd.to_datetime(frame["END_DATE"])
    seen = {"rows": len(frame), "codes": int(frame["SECURITY_CODE"].nunique()),
            "codes_not_in_the_master": int(frame.loc[frame["symbol"].isna(), "SECURITY_CODE"].nunique()),
            "rows_without_a_count": int(frame["HOLDER_NUM"].isna().sum()),
            "files_sha256": {str(end.date()): hash_file(raw / f"{end.date()}.json.gz") for end in ends}}
    return frame.dropna(subset=["symbol", "HOLDER_NUM"]), seen


def compare_holders(table: pd.DataFrame, vendor: pd.DataFrame, delisted: set) -> tuple[dict, pd.DataFrame]:
    """(gate 3 and what the vendor lacks, every row where the two differ)."""
    key = ["symbol", "report_period"]
    both = table.merge(vendor[[*key, "HOLDER_NUM", "HOLD_NOTICE_DATE"]].drop_duplicates(key), on=key, how="left")
    compared = both[both["holders"].notna() & both["HOLDER_NUM"].notna()].copy()
    ours, theirs = compared["holders"].astype(float), compared["HOLDER_NUM"].astype(float)
    # the vendor often counts the A shares only: like is compared with like
    equal = ours.eq(theirs) | compared["holders_a"].astype(float).eq(theirs)
    cells = {cell: {"compared": len(rows), "equal": round(float(rows["equal"].mean()), 5)}
             for cell, rows in by_cell(compared.assign(equal=equal))}
    differ = compared[~equal].copy()
    far = (differ["holders"].astype(float) / differ["HOLDER_NUM"].astype(float) - 1).abs()
    differ["difference"] = np.select(
        [differ["HOLDER_NUM"].eq(differ["holders_later"].astype(float)),
         np.array([h in values for h, values in zip(differ["HOLDER_NUM"], differ["other_values"])], dtype=bool),
         differ["quality"].eq("read_sum"), far <= 0.001, far <= 0.05],
        ["vendor_has_the_later_number", "vendor_has_another_printed_value", "our_sum_of_classes",
         "within_0.1_percent", "within_5_percent"], "further_apart")
    companies = table.drop_duplicates("symbol")["symbol"]
    present = set(vendor["symbol"])
    lacking = {name: {"companies": int(len(group)), "without_any_vendor_row": int((~group.isin(present)).sum()),
                      "share": round(float((~group.isin(present)).mean()), 5) if len(group) else None}
               for name, group in (("delisted", companies[companies.isin(delisted)]),
                                   ("listed", companies[~companies.isin(delisted)]))}
    absent = both["holders"].notna() & both["HOLDER_NUM"].isna()
    gate = {"threshold": HOLDERS_MIN_EQUAL, "threshold_by_cell": HOLDERS_MIN_EQUAL_CELL, "compared": len(compared),
            "equal": int(equal.sum()), "equal_to_the_a_share_number_only": int((equal & ~ours.eq(theirs)).sum()),
            "share_equal": round(float(equal.mean()), 5) if len(compared) else None,
            "failed_cells": {c: v["equal"] for c, v in cells.items() if v["equal"] < HOLDERS_MIN_EQUAL_CELL},
            "by_cell": cells, "differences_by_kind": differ["difference"].value_counts().to_dict()}
    covered = len(compared) / max(int(table["holders"].notna().sum()), 1)
    gate |= {"share_compared": round(covered, 5), "min_share_compared": HOLDERS_MIN_COMPARED}
    gate["status"] = "NOT_RUN" if not len(compared) else "FAIL" if (
        gate["failed_cells"] or equal.mean() < HOLDERS_MIN_EQUAL or covered < HOLDERS_MIN_COMPARED) else "PASS"
    return {"G3_equal_to_the_second_source": gate, "companies_the_vendor_lacks": lacking,
            "our_values_without_a_vendor_value": {
                "delisted": int((absent & both["symbol"].isin(delisted)).sum()),
                "listed": int((absent & ~both["symbol"].isin(delisted)).sum())},
            "vendor_values_where_ours_is_empty": int((both["holders"].isna() & both["HOLDER_NUM"].notna()).sum())}, differ


def cmd_holders_second_source(args) -> int:
    """The table against Eastmoney, which is compared with and never copied into it."""
    out = args.root / f"holders_{args.tag}"
    result, differences = out / "second_source.json", out / "second_source_differences.csv"
    if result.exists():
        raise SystemExit(f"refusing to overwrite {result}")
    table, table_sha = pd.read_parquet(out / "holders.parquet"), hash_file(out / "holders.parquet")
    checks = json.loads((out / "checks.json").read_text(encoding="utf-8"))
    if checks["table_sha256"] != table_sha:
        raise SystemExit(f"{out / 'checks.json'} belongs to another table")
    ends = pd.date_range(table["report_period"].min(), table["report_period"].max(), freq="QE")
    raw = args.root / "_raw" / HOLDERS_RAW
    if args.allow_network:
        fetch_holder_counts(raw, ends)
    master = load_master()
    vendor, seen = holder_vendor(raw, ends, master)
    found, differ = compare_holders(table, vendor, set(master.loc[master["delisting_date"].notna(), "symbol"]))
    outliers = out / "misprints_known_only_afterwards.csv"
    for path, frame in ((differences, differ), (outliers, one_report_outliers(table, vendor))):
        frame.to_csv(path.with_name(f".{path.name}.unfinished"), index=False, encoding="utf-8-sig")
        os.replace(path.with_name(f".{path.name}.unfinished"), path)
    verdict = json.dumps({"table_sha256": table_sha, "vendor": seen, **found,
                          "differences_sha256": hash_file(differences),
                          "misprints_known_only_afterwards_sha256": hash_file(outliers)}, ensure_ascii=False, indent=1)
    # the manifest and the checks first: second_source.json, written last, says that the run is complete
    name = "G3_equal_to_the_second_source"
    record_gates(out / "holders.manifest.json", {name: found[name]},
                 gate_3={"table_sha256": table_sha, "second_source_sha256": hashlib.sha256(verdict.encode()).hexdigest()})
    checks["gates"][name] = found[name]
    for path, content in ((out / "checks.json", json.dumps(checks, ensure_ascii=False, indent=1)), (result, verdict)):
        unfinished = path.with_name(f".{path.name}.unfinished")
        unfinished.write_text(content, encoding="utf-8")
        os.replace(unfinished, path)
    gate = found["G3_equal_to_the_second_source"]
    print(json.dumps({**{k: v for k, v in gate.items() if k != "by_cell"},
                      **{k: v for k, v in found.items() if k != "G3_equal_to_the_second_source"}}, ensure_ascii=False))
    return 0 if gate["status"] == "PASS" else 4


def holder_excerpt(text: str, code: str) -> str:
    """At most HOLDER_EXCERPT characters around the words, the company's stock code masked.

    Places that look like the table of the period end are taken first; they are then
    shown in the order of the document. What the program took plays no part.
    """
    places = []
    for place in HOLDER_PLACE.finditer(text):
        near = text[max(0, place.start() - 40):place.end() + 80]
        score = bool(re.search(r"报\s*告\s*期\s*末|截\s*[至止]", near)) * 2 + bool(re.search(r"\d{1,3},\d{3}|\d\s*户", near))
        places.append((-score, place.start(), place.end()))
    budget = HOLDER_EXCERPT
    while True:
        excerpt = _excerpt(text, sorted(places), budget, code)
        if len(excerpt) <= HOLDER_EXCERPT:      # separators and page marks count too
            return excerpt
        budget -= len(excerpt) - HOLDER_EXCERPT


def _excerpt(text: str, places: list, budget: int, code: str) -> str:
    spans: list[list[int]] = []
    used = 0
    for _, begin, stop in places:
        start, end = max(0, begin - HOLDER_WINDOW[0]), min(len(text), stop + HOLDER_WINDOW[1])
        for a, b in spans:                      # only what is not shown yet
            if a <= start <= b:
                start = b
            if a <= end <= b:
                end = a
        end = min(end, start + budget - used)
        if end - start < 40:
            continue
        spans.append([start, end])
        used += end - start
    shown: list[list[int]] = []
    for start, end in sorted(spans):
        if shown and start <= shown[-1][1]:
            shown[-1][1] = max(shown[-1][1], end)
        else:
            shown.append([start, end])
    excerpt = "\n[...]\n".join(text[a:b] for a, b in shown).replace("\f", "\n[new page]\n")
    return re.sub(rf"(?<!\d){code}(?!\d)", "XXXXXX", excerpt) or "(the words do not occur)"


def holder_sample(table: pd.DataFrame) -> pd.DataFrame:
    """HOLDERS_SHEET_ROWS rows with a number: the unusual cases, then every year and report type alike."""
    draw = random.Random(HOLDERS_SEED)
    have = table[table["holders"].notna()]
    jumps = set(holder_jumps(table)["announcement_id"])
    pools = {"read_sum": have["quality"].eq("read_sum"),
             "split_or_layout": have["split_label"] | have["read_from"].ne("stored"),
             "long_jump": have["announcement_id"].isin(jumps), "later_date": have["holders_later"].notna()}
    taken: dict[int, str] = {}
    for name, wanted in HOLDERS_UNUSUAL.items():
        left = [i for i in have.index[pools[name]] if i not in taken]
        taken |= dict.fromkeys(draw.sample(left, min(wanted, len(left))), name)
    ordinary = ~(pools["read_sum"] | pools["split_or_layout"] | pools["long_jump"])
    cells = {cell: [i for i in rows.index if i not in taken] for cell, rows in by_cell(have[ordinary])}
    rest = min(HOLDERS_SHEET_ROWS - len(taken), sum(map(len, cells.values())))
    share = {cell: min(rest // len(cells), len(rows)) for cell, rows in cells.items()}
    order = draw.sample(sorted(cells), len(cells))
    while sum(share.values()) < rest:
        for cell in order:
            if sum(share.values()) < rest and share[cell] < len(cells[cell]):
                share[cell] += 1
    for cell in sorted(cells):
        taken |= dict.fromkeys(draw.sample(cells[cell], share[cell]), "by_year_and_type")
    picked = draw.sample(sorted(taken), len(taken))
    return table.loc[picked].assign(draw=[taken[i] for i in picked],
                                    row_id=[f"R{n:03d}" for n in range(1, len(picked) + 1)])


def holder_read_texts(root: Path, rows: pd.DataFrame) -> dict[str, str]:
    """For each row the text its number was read from."""
    texts, again = {}, root / "_raw" / HOLDERS_PAGES
    for aid, source in zip(rows["announcement_id"], rows["read_from"]):
        if source != "stored":
            db = sqlite3.connect(read_only(again), uri=True)
            pages = holder_pages.stored_pages(db, aid)
            texts[aid] = "\n\f".join(layout if source == "fetched_layout" else text for text, layout in pages)
            db.close()
    for store in text_stores(root):
        db = sqlite3.connect(read_only(store), uri=True)
        for aid in rows["announcement_id"]:
            if aid not in texts and (found := db.execute("SELECT text_z FROM filings WHERE announcement_id = ?",
                                                         (aid,)).fetchone()):
                texts[aid] = zlib.decompress(found[0]).decode("utf-8", "replace") if found[0] else ""
        db.close()
    return texts


def cmd_holders_pages(args) -> None:
    """Fetch again the reports of ``holders_<tag>`` whose number lies past the stored pages or beside its words."""
    if not args.allow_network:
        raise SystemExit("holders-pages downloads from cninfo: give --allow-network")
    (args.root / "_raw").mkdir(parents=True, exist_ok=True)
    with (args.root / "_raw" / "holder_pages.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:                      # two runs would double the pace
            raise SystemExit(f"another holders-pages run holds {lock.name}") from exc
        _fetch_holder_pages(args)


def _fetch_holder_pages(args) -> None:
    marker = args.root / "_raw" / "HOST_REFUSED.json"
    if known := refusal(marker):
        raise SystemExit(f"the host refused us at {known['at']} ({known['reason']}); {marker} must be "
                         "removed by hand after that has been looked at")
    table = pd.read_parquet(args.root / f"holders_{args.tag}" / "holders.parquet")
    wanted = table[table["quality"].isin(HOLDERS_REFETCH)]
    stored = {}
    for store in text_stores(args.root):
        if store.exists():
            db = sqlite3.connect(read_only(store), uri=True)
            stored.update({r[0]: (r[1], r[2]) for r in db.execute("SELECT announcement_id, url, sha256 FROM filings")})
            db.close()
    jobs = [(aid, *stored[aid]) for aid in wanted["announcement_id"]]

    def paused() -> str | None:
        if known := refusal(marker):
            raise HostRefused(f"another job was refused: {known['reason']}")
        return paused_reason(datetime.now(JST), stop_at=args.stop_at)

    session = requests.Session()           # one connection
    session.headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64) research-crawler"
    try:
        counts = holder_pages.fetch_pages(jobs, args.root / "_raw" / HOLDERS_PAGES, partial(holder_pages.download, session),
                                          workers=min(args.workers, HOLDER_WORKERS - 1), paused=paused,
                                          log=lambda line: print(line, flush=True))
    except HostRefused as exc:
        if not refusal(marker):          # another job's record stays as it is
            record_refusal(marker, f"holders-pages: {exc}")
        print(f"HOST_REFUSED {exc}; stopped, will not retry", flush=True)
        raise SystemExit(5) from exc
    print(f"{utc_now()} holder pages done {counts}")


def cmd_holders_sheet(args) -> None:
    """``<root>/holders_<tag>_for_readers/sheet_<n>.csv`` for blind readers; the program's answers go elsewhere."""
    folder, key = args.root / f"holders_{args.tag}_for_readers", args.root / f"holders_{args.tag}_reader_key"
    partial_folder, partial_key = (unfinished_folder(path, "move it aside") for path in (folder, key))
    manifest = json.loads((args.root / f"holders_{args.tag}" / "holders.manifest.json").read_text(encoding="utf-8"))
    if manifest["extra"]["gates"]["G3_equal_to_the_second_source"] == "FAIL":
        raise SystemExit("gate 3 has failed for this table: no sheet for readers")
    table = pd.read_parquet(args.root / f"holders_{args.tag}" / "holders.parquet")
    sample = holder_sample(table)
    texts = holder_read_texts(args.root, sample)
    sheet = pd.DataFrame({"row_id": sample["row_id"], "report_type": sample["report_type"],
                          "report_period": sample["report_period"].dt.date,
                          "excerpt": [holder_excerpt(texts[a], s[:6]) for a, s in
                                      zip(sample["announcement_id"], sample["symbol"])],
                          "holders_at_period_end": "", "of_which_a_shares": "", "holders_at_a_later_date": "",
                          "which_later_date": "", "note": ""})
    printed = [any(f in re.sub(r"\s+", "", e) for f in (f"{h:,}", str(h))) or q == "read_sum"
               for e, h, q in zip(sheet["excerpt"], sample["holders"], sample["quality"])]
    partial_folder.mkdir(parents=True)
    partial_key.mkdir(parents=True)
    files = {}
    for n, start in enumerate(range(0, len(sheet), HOLDERS_PER_FILE), 1):
        path = partial_folder / f"sheet_{n}.csv"
        sheet.iloc[start:start + HOLDERS_PER_FILE].to_csv(path, index=False, encoding="utf-8-sig")
        files[path.name] = hash_file(path)
    (partial_folder / "README.txt").write_text(HOLDER_INSTRUCTIONS, encoding="utf-8")
    sample.drop(columns="other_values").assign(
        other_values=sample["other_values"].map(lambda v: " ".join(str(int(x)) for x in v)),
        number_is_in_the_excerpt=printed).to_csv(partial_key / "key.csv", index=False, encoding="utf-8-sig")
    facts = {"seed": HOLDERS_SEED, "rows": len(sample), "draw": sample["draw"].value_counts().to_dict(),
             "rows_whose_excerpt_lacks_the_number": int(len(printed) - sum(printed)), "sheet_sha256": files,
             "key_sha256": hash_file(partial_key / "key.csv"),
             "table_sha256": hash_file(args.root / f"holders_{args.tag}" / "holders.parquet")}
    (partial_key / "key.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1), encoding="utf-8")
    partial_key.rename(key)
    partial_folder.rename(folder)                   # the readers' folder appears last, and complete
    print(json.dumps({"folder": str(folder), **facts}, ensure_ascii=False))


HOLDER_INSTRUCTIONS = """Each row of sheet_*.csv is one periodic report of a Chinese listed company: its type, its period
end, and pieces of its text around the words for the number of shareholders (the stock code is masked).
Fill, from the excerpt alone:
  holders_at_period_end    the number of shareholders at the period end: all ordinary shares together
                           (if only counts by class are printed, their sum)
  of_which_a_shares        the holders of A shares, only if the excerpt prints them by class
  holders_at_a_later_date  the number the report also gives for a later date, else empty
  which_later_date         that date in the report's own words
  note                     "unclear" or "not in the excerpt" with a word on why, where you cannot say
Do not guess and do not repair a number: write what is printed. Never count preferred shares or
shares with special voting rights.
"""


COMMANDS = {"build": cmd_build, "index": cmd_index, "vendor": cmd_vendor, "fetch-filings": cmd_fetch_filings,
            "original": cmd_original, "pit": cmd_pit, "fetch-notices": cmd_fetch_notices,
            "events": cmd_events, "notice-values": cmd_notice_values, "notice-sample": cmd_notice_sample, "features": cmd_features,
            "truncation": cmd_truncation, "addendum": cmd_addendum, "rests": cmd_rests, "daily": cmd_daily, "daily-read": cmd_daily_read,
            "holders": cmd_holders, "holders-second-source": cmd_holders_second_source,
            "holders-pages": cmd_holders_pages, "holders-sheet": cmd_holders_sheet}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-second", type=float, default=4.0, help="document downloads per second")
    parser.add_argument("--stop-at", type=time.fromisoformat, default=time(5, 45),
                        help="fetch: JST weekday time from which nothing is downloaded until the\n"
                             "morning supervisor has logged that day's end line")
    parser.add_argument("--needed-until", default="2025-06-30",
                        help="fetch-filings, build: last SH/SZ report period the registered test needs")
    parser.add_argument("--allow-partial", action="store_true", help="build, notice-values: rehearse on what is stored; no other command heeds it")
    parser.add_argument("--tag", help="names the output; the holders commands require it (default elsewhere: v1)")
    parser.add_argument("--since", default="2010-12-31", help="fetch-filings: earliest report period")
    parser.add_argument("--cuts", help=f"truncation: default {TRUNCATION_CUTS}; notice-values: default {NOTICE_CUTS}")
    parser.add_argument("--every-notice", nargs=2, metavar=("FROM", "TO"),
                        help="fetch-notices, notice-values: previews and flash results of all names in this time")
    parser.add_argument("--without-pages", action="store_true",
                        help="holders: build although no pages have been fetched again yet")
    parser.add_argument("--allow-network", action="store_true", help="holders-second-source, holders-pages: allow the requests")
    parser.add_argument("--answers", type=Path, nargs="*", help="daily-read: the filled sheet of each reader")
    parser.add_argument("--reader", nargs="*", help="daily-read: who read the filings, in the order of --answers")
    args = parser.parse_args()
    if args.tag is None:
        if args.command.startswith("holders"):
            parser.error(f"{args.command} needs --tag")
        args.tag = "v1"
    HOST_MIN_INTERVAL["static.cninfo.com.cn"] = 1.0 / args.per_second
    return COMMANDS[args.command](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
