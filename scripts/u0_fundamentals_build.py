"""PIT fundamentals: builds from the cached raw responses (no vendor queries except filings).

  index            first publication per periodic report + restatement events
  vendor           Sina latest-vintage statements, wide per (symbol, period, statement)
  audit-sample     draw the ENG_FV33 sample (run once, before audit-fetch)
  audit-fetch      download the sampled original documents
  audit-compare    vendor value vs the figure printed in the original document
  audit-report     apply the pre-registered rules to comparison + hand adjudication
  fetch-filings    download every first document and extract first-reported values
  original         first-reported headline values from the stored documents
  pit              the PIT statement table
  fetch-notices    guidance and flash notices of names the vendor tables miss
  events           guidance, flash results and analyst ratings
  features         single-quarter characteristics on the signal days of FUND_C33
  truncation       rebuild from data cut at several dates and compare with the panel

Artifacts and manifests go to ``<root>/<version>/``; nothing is overwritten.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, time
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd

from quantagent.data.ashare import (disclosures, filing_store, fundamental_events, pit_fundamentals,
                                    slow_characteristics)
from quantagent.data.ashare.fetch_window import JST, HostRefused, paused_reason, record_refusal, refusal
from quantagent.data.ashare.filing_values import FIELDS, matches
from quantagent.data.ashare.http import HOST_MIN_INTERVAL
from quantagent.data.ashare.guidance_values import guidance_period, parse_guidance
from quantagent.data.ashare.vendor_statements import SINA_FIELDS, parse_payload
from quantagent.data.manifest import build_manifest_for_frame, hash_file
from quantagent.research import fund_c33

DATA = Path("/home/shanhefu/QuantAgent/runtime/data/u0")
DEFAULT_ROOT = DATA / "fundamentals"
VERSION = fund_c33.TABLES
PANEL = "slow_characteristics"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
#: documents read by a person: whose report each is. ``document_of`` = ``symbol`` clears a false alarm
OTHER_COMPANY = CONFIGS / "fundamentals_other_company.csv"


def read_gz(path: Path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def save(frame: pd.DataFrame, path: Path, *, vendor: str, pit_violations: int | None,
         warnings: tuple[str, ...] = (), extra: dict | None = None, raw: tuple = ()) -> None:
    """Write a new parquet + manifest; refuses to replace an existing artifact."""
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}; use a new --version")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")
    dates = frame[next(c for c in ("available_at", "trade_date", "ann_date", "report_period") if c in frame)]
    manifest = build_manifest_for_frame(
        dataset_name=path.stem, vendor=vendor, frame=frame, output_paths=[path], raw_paths=raw,
        start_date=str(dates.min()), end_date=str(dates.max()),
        symbols=sorted(frame["symbol"].dropna().unique()) if "symbol" in frame else (),
        universe="U0 security master incl. delisted", pit_violation_count=pit_violations,
        warnings=warnings, extra=extra)
    manifest.write(path.with_suffix(".manifest.json"))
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
    filings = disclosures.report_filings(unique)
    first = disclosures.first_publications(filings, sessions)
    first["source"], first["source_endpoint"] = "cninfo", "hisAnnouncement/query"
    first["retrieved_at"] = first["announcementId"].map(unique.set_index("announcementId")["retrieved_at"])
    first["quality_status"] = np.where(first["first_doc_is_revised"], "FIRST_DOC_IS_REVISED", "OK")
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


# -- ENG_FV33 vintage audit ---------------------------------------------------

AUDIT_SEED = 20261223
YEAR_BLOCKS = [(2010, 2012), (2013, 2015), (2016, 2018), (2019, 2021), (2022, 2025)]


def audit_population(args) -> pd.DataFrame:
    out = args.root / args.version
    first = pd.read_parquet(out / "periodic_reports.parquet")
    master = load_master()
    dev = {str(r["id"]) for r in json.loads((args.root / "vintage_audit" / "dev_ids.json").read_text())}
    pop = first.merge(master[["symbol", "board", "listing_date", "delisting_date"]], on="symbol")
    pop = pop[pop["report_period"].between("2010-12-31", "2025-09-30")
              & (pop["ann_date"] >= pop["listing_date"])
              & (pop["delisting_date"].isna() | (pop["ann_date"] <= pop["delisting_date"]))
              & ~pop["announcementId"].astype(str).isin(dev)]
    for statement in ("income", "balance", "cashflow"):
        keys = pd.read_parquet(out / f"vendor_{statement}_latest_vintage.parquet",
                               columns=["symbol", "report_period"])
        pop = pop.merge(keys, on=["symbol", "report_period"])
    year = pop["report_period"].dt.year
    pop["block"] = np.select([year.between(a, b) for a, b in YEAR_BLOCKS],
                             [f"{a}-{b}" for a, b in YEAR_BLOCKS], default="")
    pop["delisted"] = pop["delisting_date"].notna()
    return pop.sort_values(["symbol", "report_period"]).reset_index(drop=True)


def cmd_audit_sample(args) -> None:
    pop, rng = audit_population(args), np.random.default_rng(AUDIT_SEED)
    parts = []
    for (_block, _kind, delisted), group in pop.groupby(["block", "report_type", "delisted"], sort=True):
        take = min(len(group), 20 if delisted else 60)
        part = group.iloc[np.sort(rng.choice(len(group), take, replace=False))].copy()
        part["stratum_size"], part["stratum_n"] = len(group), take
        parts.append(part)
    sample = pd.concat(parts, ignore_index=True)
    path = args.root / "vintage_audit" / "sample.parquet"
    if path.exists():
        raise SystemExit("the audit sample is drawn once")
    sample.to_parquet(path, index=False)
    print(f"population={len(pop)} sample={len(sample)} sha256={hash_file(path)}")
    print(sample.groupby(["delisted", "report_type"]).size().unstack())


def cmd_audit_fetch(args) -> None:
    sample = pd.read_parquet(args.root / "vintage_audit" / "sample.parquet")
    jobs = list(zip(sample["announcementId"], sample["document_url"], sample["report_type"]))
    guarded_fetch(args, jobs, args.root / "vintage_audit" / "filings.sqlite")


def vendor_core(out: Path) -> pd.DataFrame:
    """The five audited fields (revenue under both of its printed names)."""
    frames = [pd.read_parquet(out / f"vendor_{s}_latest_vintage.parquet",
                              columns=["symbol", "report_period", *cols])
              for s, cols in (("income", ["vendor_publish_date", "revenue", "total_revenue", "net_profit_parent"]),
                              ("balance", ["total_assets", "equity_parent"]),
                              ("cashflow", ["operating_cash_flow"]))]
    core = frames[0]
    for frame in frames[1:]:
        core = core.merge(frame, on=["symbol", "report_period"], how="outer")
    return core


def compare_filing(parsed: dict, vendor: dict) -> list[dict]:
    """One row per field: the vendor value against the current-period printed figure."""
    rows = []
    for field in FIELDS:
        cell = parsed.get(field)
        column = "total_revenue" if field == "revenue" and cell and "总" in cell["label"] else field
        value = vendor.get(column)
        row = {"field": field, "vendor_value": value, "blind": None, "match_index": None,
               "printed": None, "snippet": None, "unit": None, "print_step": None}
        if cell:
            row.update(blind=cell["blind"], printed=json.dumps(cell["values"]), snippet=cell["snippet"],
                       unit=cell["unit"], print_step=cell["unit"] * 10.0 ** -cell["decimals"][0])
        if value is None or pd.isna(value):
            row["status"] = "VENDOR_MISSING"
        elif not cell:
            row["status"] = "TO_ADJUDICATE"
        else:
            hits = [i for i, (p, d) in enumerate(zip(cell["values"], cell["decimals"]))
                    if matches(value, p, cell["unit"], d)]
            blind = cell["blind"]
            row["match_index"] = hits[0] if hits else None
            same = bool(hits) and (blind is None or cell["values"][hits[0]] == blind)
            row["status"] = "SAME" if same else "TO_ADJUDICATE"
        rows.append(row)
    return rows


def cmd_audit_compare(args) -> None:
    folder = args.root / "vintage_audit"
    sample = pd.read_parquet(folder / "sample.parquet")
    core = vendor_core(args.root / args.version).set_index(["symbol", "report_period"])
    store = dict(filing_store.open_store(folder / "filings.sqlite").execute(
        "SELECT announcement_id, parsed FROM filings"))
    rows = []
    for item in sample.itertuples():
        parsed = json.loads(store.get(str(item.announcementId)) or "{}")
        vendor = core.loc[(item.symbol, item.report_period)].to_dict()
        for row in compare_filing(parsed, vendor):
            rows.append({"symbol": item.symbol, "report_period": item.report_period,
                         "report_type": item.report_type, "announcementId": item.announcementId, **row})
    result = pd.DataFrame(rows)
    path = folder / f"comparison_{args.tag}.parquet"
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    result.to_parquet(path, index=False)
    print(result.groupby(["field", "status"]).size().unstack(fill_value=0))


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


def wilson(p: float, n: float, z: float = 1.959964) -> tuple[float, float]:
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def stratified_share(flag: pd.Series, stratum: pd.Series, size: pd.Series) -> dict:
    """Population share with N_h/N weights, smoothed within-stratum variance, n_eff Wilson CI."""
    g = pd.DataFrame({"x": flag.astype(float), "h": stratum, "N": size}).groupby("h").agg(
        x=("x", "sum"), n=("x", "size"), N=("N", "first"))
    w = g["N"] / g["N"].sum()
    p = float((w * g["x"] / g["n"]).sum())
    smooth = (g["x"] + 0.5) / (g["n"] + 1)
    var = float((w ** 2 * smooth * (1 - smooth) / g["n"] * (1 - g["n"] / g["N"]).clip(lower=0)).sum())
    centre = p if 0 < p < 1 else float((w * smooth).sum())
    low, high = wilson(p, centre * (1 - centre) / var) if var > 0 else (p, p)
    return {"n": int(len(flag)), "events": int(flag.sum()), "share": round(p, 5),
            "ci95": [round(max(low, 0), 5), round(min(high, 1), 5)]}


def cmd_audit_report(args) -> None:
    """Rules A, B and C of ENG_FV33, from the comparison table and the hand readings."""
    folder, out = args.root / "vintage_audit", args.root / args.version
    sample = pd.read_parquet(folder / "sample.parquet")
    rows = pd.read_parquet(folder / f"comparison_{args.tag}.parquet")
    hand = pd.DataFrame(json.loads((folder / "adjudication.json").read_text()))
    hand["announcementId"] = hand["announcementId"].astype(str)
    rows["announcementId"] = rows["announcementId"].astype(str)
    rows = rows.merge(hand[["announcementId", "field", "verdict", "first_reported", "evidence"]],
                      on=["announcementId", "field"], how="left", validate="one_to_one")
    open_items = rows["status"].eq("TO_ADJUDICATE") & rows["verdict"].isna()
    if open_items.any():
        raise SystemExit(f"{int(open_items.sum())} comparisons not adjudicated")
    rows["final"] = rows["verdict"].where(rows["status"].eq("TO_ADJUDICATE"), rows["status"])
    differs = rows["final"].eq("DIFF")
    rows["rel_error"] = np.where(differs, (rows["vendor_value"] - rows["first_reported"]).abs()
                                 / rows["first_reported"].abs(), 0.0)
    flip = differs & (np.sign(rows["vendor_value"]) != np.sign(rows["first_reported"]))
    unreadable = rows["final"].eq("UNREADABLE")
    rows["material"] = (rows["rel_error"] > 0.01) | flip | unreadable
    rows["severe"] = (rows["rel_error"] > 0.10) | flip
    events = pd.read_parquet(out / "restatement_events.parquet")
    events = events[events["event_kind"].isin(["corrected_version", "report_correction",
                                               "accounting_error_correction"])]
    last = events.groupby(["symbol", "report_period"])["ann_date"].max().rename("last_event").reset_index()
    sample = sample.merge(last, on=["symbol", "report_period"], how="left")
    sample["known_restatement"] = sample["last_event"] > sample["ann_date"]
    sample["stratum"] = sample["block"] + "|" + sample["report_type"] + "|" + sample["delisted"].astype(str)
    sample["announcementId"] = sample["announcementId"].astype(str)
    rows = rows.merge(sample[["announcementId", "block", "delisted", "stratum", "stratum_size",
                              "known_restatement"]], on="announcementId", validate="many_to_one")
    share = lambda d, c: stratified_share(d[c], d["stratum"], d["stratum_size"])  # noqa: E731
    report: dict = {"rule_A": {}, "rule_B": {}, "sample_size": int(len(sample)),
                    "known_restatement_in_sample": int(sample["known_restatement"].sum())}
    for field in FIELDS:
        data = rows[rows["field"].eq(field) & rows["final"].ne("VENDOR_MISSING")]
        clean = data[~data["known_restatement"]]
        by_type = {k: share(g, "material")["share"] for k, g in clean.groupby("report_type")}
        whole, gone = share(clean, "material"), share(clean[clean["delisted"]], "material")
        nonzero = data.loc[data["final"].eq("DIFF"), "rel_error"]
        report["rule_A"][field] = {
            "decision": "ACCEPT" if whole["ci95"][1] <= 0.05 and gone["ci95"][1] <= 0.10
            and max(by_type.values()) <= 0.075 else "REJECT",
            "unflagged_material": whole, "unflagged_material_delisted": gone,
            "unflagged_material_by_type": by_type,
            "all_any_difference": share(data.assign(d=data["final"].ne("SAME")), "d"),
            "all_material": share(data, "material"), "all_severe": share(data, "severe"),
            "all_material_by_block": {k: share(g, "material")["share"] for k, g in data.groupby("block")},
            "all_material_surviving_vs_delisted": {str(k): share(g, "material")["share"]
                                                   for k, g in data.groupby("delisted")},
            "rel_error_quantiles_of_differences": nonzero.quantile([.5, .75, .9, 1.0]).round(4).to_dict(),
            "vendor_missing": int((rows["field"].eq(field) & rows["final"].eq("VENDOR_MISSING")).sum()),
            "unreadable": int(data["final"].eq("UNREADABLE").sum())}
    # rule B: the layout-only choice against the settled first-reported value
    truth = rows["first_reported"].where(rows["verdict"].notna(), rows["vendor_value"])
    known = truth.notna() & rows["final"].isin(["SAME", "DIFF"])
    blind = rows["blind"].notna()
    right = (rows["blind"] - truth).abs() <= np.maximum(1.0, rows["print_step"].fillna(0) * 0.51)
    report["rule_B"] = {
        "blind_present": round(float(blind[known].mean()), 5), "blind_correct": round(float(right[known & blind].mean()), 5),
        "n": int(known.sum()), "wrong": rows.loc[known & blind & ~right, ["announcementId", "field"]].to_dict("records"),
        "present_by_field": blind[known].groupby(rows.loc[known, "field"]).mean().round(4).to_dict()}
    report["rule_B"]["decision"] = "PASS" if report["rule_B"]["blind_present"] >= 0.95 \
        and report["rule_B"]["blind_correct"] >= 0.995 else "FAIL"
    report["rule_C"] = date_check(args)
    flows = [report["rule_A"][f]["decision"] for f in ("revenue", "net_profit_parent", "operating_cash_flow")]
    stocks = [report["rule_A"][f]["decision"] for f in ("total_assets", "equity_parent")]
    report["accepted_fields"] = [f for f in FIELDS if report["rule_A"][f]["decision"] == "ACCEPT"]
    report["unsampled_flow_fields"] = "REJECT" if "REJECT" in flows else "ACCEPT"
    report["unsampled_balance_fields"] = "REJECT" if "REJECT" in stocks else "ACCEPT"
    rows.to_parquet(folder / f"adjudicated_{args.tag}.parquet", index=False)
    path = folder / f"report_{args.tag}.json"
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    print(path.read_text())


def date_check(args) -> dict:
    """Rule C: first cninfo date against Eastmoney's first notice date (listed names)."""
    rows = []
    for path in sorted((args.root / "_raw" / "summary").glob("*.json.gz")):
        rows += [(r["SECURITY_CODE"], r["REPORTDATE"], r["NOTICE_DATE"]) for r in read_gz(path)["rows"]]
    theirs = pd.DataFrame(rows, columns=["code", "report_period", "notice_date"])
    theirs["report_period"], theirs["notice_date"] = (pd.to_datetime(theirs[c]) for c in ("report_period", "notice_date"))
    theirs["symbol"] = theirs["code"].map(load_master().set_index("code")["symbol"])
    theirs = theirs.dropna().drop_duplicates(["symbol", "report_period"])
    first = pd.read_parquet(args.root / args.version / "periodic_reports.parquet")
    both = first.merge(theirs, on=["symbol", "report_period"])
    gap = (both["ann_date"] - both["notice_date"]).dt.days
    by_year = (gap.abs() <= 1).groupby(both["report_period"].dt.year).mean().round(4).to_dict()
    share = float((gap.abs() <= 1).mean())
    return {"compared": int(len(both)), "vendor_only": int(len(theirs) - len(both)),
            "within_1_day": round(share, 5), "ours_later": round(float((gap > 1).mean()), 5),
            "ours_earlier": round(float((gap < -1).mean()), 5), "within_1_day_by_year": by_year,
            "decision": "PASS" if share >= 0.98 else "FAIL"}


def cmd_original(args) -> None:
    out = args.root / args.version
    first = pd.read_parquet(out / "periodic_reports.parquet")
    rows = []
    kinds = dict(zip(first["announcementId"].astype(str), first["report_type"]))
    for aid, sha, cells, (name, codes), error, when in filing_store.reparse(args.root / "_raw" / "filings.sqlite", kinds, args.workers):
        row = {"announcementId": aid, "name": name, "codes": codes, "document_sha256": sha, "retrieved_at": when, "extract_error": error,
               "revenue_is_total": "总" in cells.get("revenue", {}).get("label", "")}
        for field in FIELDS:
            cell = cells.get(field)
            row[field] = cell["blind"] if cell else None
            row[f"{field}_step"] = cell["unit"] * 10.0 ** -cell["decimals"][0] if cell else None
        rows.append(row)
    values = pd.DataFrame(rows).astype({f: float for f in FIELDS})
    first["announcementId"] = first["announcementId"].astype(str)
    frame = first[["symbol", "report_period", "report_type", "ann_date", "available_at", "announcementId",
                   "document_url", "first_doc_is_revised"]].merge(values, on="announcementId")
    filers = pd.read_parquet(out / "announcements.parquet", columns=["secCode", "symbol"]).dropna().drop_duplicates()
    other = disclosures.of_another_company(frame, dict(zip(filers["secCode"].astype(str), filers["symbol"])))
    other &= ~frame["announcementId"].isin(reviewed_documents().index)
    frame.loc[other, [c for f in FIELDS for c in (f, f"{f}_step")]] = np.nan
    unknown = frame.loc[other, ["announcementId", "symbol", "name", "codes"]].to_dict("records")
    if unknown:
        print(f"documents of another company, no value read; review and add to {OTHER_COMPANY}: {unknown}")
    frame = frame.drop(columns=["name", "codes"])
    got = frame[list(FIELDS)].notna()
    frame["source"], frame["source_endpoint"] = "cninfo", "static finalpage document"
    frame["quality_status"] = np.where(got.all(axis=1), "OK", np.where(got.any(axis=1), "PARTIAL", "NO_VALUE"))
    frame.loc[other, "quality_status"] = "OTHER_COMPANY"
    save(frame.sort_values(["symbol", "report_period"]), out / "first_reported_values.parquet", vendor="cninfo",
         pit_violations=int((frame["available_at"] <= frame["ann_date"]).sum()),
         extra={"reports_in_index": int(len(first)), "documents_of_another_company": unknown, "documents_read": int(len(frame)),
                "field_present_share": got.mean().round(5).to_dict(),
                "quality": frame["quality_status"].value_counts().to_dict()})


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
    table, counts = pit_fundamentals.build_pit_statements(**pit_inputs(args))
    master = load_master().set_index("symbol")
    year = table["report_period"].dt.year
    gone = table["symbol"].map(master["delisting_date"].notna())
    first = table[table["ann_date"].eq(table["first_ann_date"])]
    coverage = {name: first[mask].groupby(year[mask.index][mask])["symbol"].nunique().to_dict()
                for name, mask in (("listed", ~gone.loc[first.index]), ("delisted", gone.loc[first.index]))}
    table["source"], table["source_endpoint"] = "cninfo+sina", "first documents + getFinanceReport2022"
    table["retrieved_at"], table["quality_status"] = args.version, table["value_vintage"].str.upper()
    print(json.dumps(counts, indent=1))
    save(table, args.root / args.version / "pit_statements.parquet", vendor="cninfo+sina",
         pit_violations=int((table["available_at"] <= table["ann_date"]).sum()),
         warnings=("detail_withheld_marks_periods_later_restated_never_use_it_or_its_missingness_as_a_signal",),
         extra={"counts": counts, "symbols_with_first_report_by_year": coverage})


def cmd_fetch_notices(args) -> None:
    """Every guidance and flash notice of delisted names, plus a survivor sample for error rates."""
    ann = pd.read_parquet(args.root / args.version / "announcements.parquet")
    gone = set(load_master().loc[lambda m: m["delisting_date"].notna(), "symbol"])
    ann = ann[ann["category"].eq("guidance") & ann["symbol"].notna() & ann["doc_kind"].ne("foreign")
              & (ann["ann_date"] >= "2010-01-01")]
    mine = ann[ann["symbol"].isin(gone)]
    check = ann[~ann["symbol"].isin(gone)].sample(600, random_state=AUDIT_SEED)
    chosen = pd.concat([mine, check])
    print(f"delisted notices={len(mine)} survivor check={len(check)}")
    jobs = [(a, u, "annual") for a, u in zip(chosen["announcementId"], chosen["adjunctUrl"])]
    guarded_fetch(args, jobs, args.root / "_raw" / "notices.sqlite")


def read_events(root: Path, kind: str) -> list[dict]:
    rows = []
    for path in sorted((root / "_raw" / kind).glob("*.json.gz")):
        body = read_gz(path)
        rows += [{**r, "_retrieved_at": body["retrieved_at"]} for r in body["rows"]]
    return rows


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
        period = guidance_period(info["title"], text)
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
        guidance.append({**row, **(parse_guidance(text, prior=prior, revision=row["is_revision"]) or {})})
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
    ann = ann.assign(report_period=pd.to_datetime([guidance_period(t) for t in ann["title"]]))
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


def cmd_truncation(args) -> None:
    """Rebuild everything as if collected on each cut-off date and compare history.

    The panel must not differ in a single value. The statement table must hold no headline
    flow or restated value that its rebuild at the cut lacks.
    """
    out, source, features, report, failures = args.root / args.version, pit_inputs(args), feature_inputs(args), {}, 0
    full = pd.read_parquet(out / "pit_statements.parquet")
    published = pd.read_parquet(out / f"{PANEL}.parquet")
    values = [c for c in published if c not in ("symbol", "trade_date", "market_value")]
    keyed = {k: f.set_index(["symbol", "report_period"]) for k, f in source["vendor"].items()}
    source["vendor"]["balance"] = keyed["balance"].assign(
        par_ratio=pit_fundamentals.par_ratio(keyed["income"], keyed["balance"])).reset_index()

    def as_of(frame: pd.DataFrame, cut: pd.Timestamp) -> pd.DataFrame:
        # a latest-vintage row published after the cut did not exist in this form; only
        # registered capital, which restatements do not touch, is kept
        frame = frame.copy()
        keep = {"symbol", "report_period", "vendor_publish_date", *pit_fundamentals.SHARE_FACTS,
                *pit_fundamentals.VENDOR_META}
        frame.loc[frame["vendor_publish_date"] > cut, [c for c in frame if c not in keep]] = np.nan
        return frame

    for cut in (pd.Timestamp(c) for c in args.cuts.split(",")):
        known = {**source, "reports": source["reports"][source["reports"]["ann_date"] <= cut],
                 "original": source["original"][source["original"]["ann_date"] <= cut],
                 "events": source["events"][source["events"]["ann_date"] <= cut],
                 "vendor": {k: as_of(f, cut) for k, f in source["vendor"].items()}}
        table, _ = pit_fundamentals.build_pit_statements(**known)
        table = table[table["available_at"] <= cut]
        leaks = pit_fundamentals.values_from_after(full, table, cut)
        now = published[published["trade_date"] <= cut].reset_index(drop=True)
        past = slow_characteristics.signal_panel(now[["symbol", "trade_date", "market_value"]], **{
            k: f[f["ann_date"] <= cut] for k, f in features.items()})
        differs = {c: int((~(now[c].eq(past[c]) | (now[c].isna() & past[c].isna()))).sum()) for c in values}
        # accepted balance items may rest on a later vendor copy; that is what the audit measured
        must_hold = [i for i in leaks.index if i[0] == "restated" or i[1].startswith(("income_", "cashflow_"))]
        report[str(cut.date())] = {
            "panel_rows": int(len(now)), "panel_values": int(now[list(slow_characteristics.ITEMS)].notna().sum().sum()),
            "panel_differences": differs, "table_flow_or_restated_values_from_after_cut": int(
                leaks.loc[must_hold, "from_later"].sum()),
            "table_values_from_after_cut": {f"{vintage}|{column}": row.to_dict()
                                            for (vintage, column), row in leaks[leaks["from_later"] > 0].iterrows()}}
        print(cut.date(), json.dumps(report[str(cut.date())]), flush=True)
        failures += sum(differs.values()) + report[str(cut.date())]["table_flow_or_restated_values_from_after_cut"]
    (out / f"truncation_report_{args.tag}.json").write_text(json.dumps({
        "pit_statements_sha256": hash_file(out / "pit_statements.parquet"),
        "panel_sha256": hash_file(out / f"{PANEL}.parquet"), "differences": failures, "cuts": report}, indent=1))
    if failures:
        raise SystemExit(f"FAILED: {failures} values were not known at the cut")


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
                   "--tag", args.tag, "--workers", str(args.workers), "--cuts", args.cuts]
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


COMMANDS = {"build": cmd_build, "index": cmd_index, "vendor": cmd_vendor, "audit-sample": cmd_audit_sample,
            "audit-fetch": cmd_audit_fetch, "audit-compare": cmd_audit_compare,
            "audit-report": cmd_audit_report, "fetch-filings": cmd_fetch_filings,
            "original": cmd_original, "pit": cmd_pit, "fetch-notices": cmd_fetch_notices,
            "events": cmd_events, "features": cmd_features, "truncation": cmd_truncation}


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
    parser.add_argument("--allow-partial", action="store_true", help="build: rehearse on what is stored")
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--since", default="2010-12-31", help="fetch-filings: earliest report period")
    parser.add_argument("--cuts", default="2017-06-30,2019-04-26,2021-10-29,2024-05-10")
    args = parser.parse_args()
    HOST_MIN_INTERVAL["static.cninfo.com.cn"] = 1.0 / args.per_second
    COMMANDS[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
