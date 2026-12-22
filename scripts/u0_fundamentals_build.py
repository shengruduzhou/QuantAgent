"""PIT fundamentals: builds from the cached raw responses (no vendor queries except filings).

  index            first publication per periodic report + restatement events
  vendor           Sina latest-vintage statements, wide per (symbol, period, statement)
  audit-sample     draw the ENG_FV33 sample (run once, before audit-fetch)
  audit-fetch      download the sampled original documents
  audit-compare    vendor value vs the figure printed in the original document
  fetch-filings    download every first document and extract first-reported values

Artifacts and manifests go to ``<root>/<version>/``; nothing is overwritten.
"""
from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare import disclosures, filing_store
from quantagent.data.ashare.filing_values import FIELDS, matches
from quantagent.data.ashare.vendor_statements import parse_payload
from quantagent.data.manifest import build_manifest_for_frame, hash_file

DATA = Path("/home/shanhefu/QuantAgent/runtime/data/u0")
DEFAULT_ROOT = DATA / "fundamentals"
VERSION = "v1_20261223"


def read_gz(path: Path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def save(frame: pd.DataFrame, path: Path, *, vendor: str, pit_violations: int | None,
         warnings: tuple[str, ...] = (), extra: dict | None = None, raw: tuple = ()) -> None:
    """Write a new parquet + manifest; refuses to replace an existing artifact."""
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}; use a new --version")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")
    dates = frame[next(c for c in ("available_at", "ann_date", "report_period") if c in frame)]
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
    filings = disclosures.report_filings(unique)
    first = disclosures.first_publications(filings, sessions)
    first["source"], first["source_endpoint"] = "cninfo", "hisAnnouncement/query"
    first["retrieved_at"] = first["announcementId"].map(unique.set_index("announcementId")["retrieved_at"])
    first["quality_status"] = np.where(first["first_doc_is_revised"], "FIRST_DOC_IS_REVISED", "OK")
    events = disclosures.restatement_events(unique, filings, sessions)
    events["source"], events["source_endpoint"] = "cninfo", "hisAnnouncement/query"
    counts = {
        "announcements": int(len(unique)), "unmapped_symbol": int(unique["symbol"].isna().sum()),
        "unmapped_codes": int(unique.loc[unique["symbol"].isna(), "secCode"].nunique()),
        "report_documents": int(len(filings)),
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
                             [f"{a}-{b}" for a, b in YEAR_BLOCKS])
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
    print(filing_store.fetch_filings(jobs, args.root / "vintage_audit" / "filings.sqlite",
                                     threads=args.threads, workers=args.workers))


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
               "printed": None, "snippet": None, "unit": None}
        if cell:
            row.update(blind=cell["blind"], printed=json.dumps(cell["values"]), snippet=cell["snippet"],
                       unit=cell["unit"])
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


def cmd_fetch_filings(args) -> None:
    first = pd.read_parquet(args.root / args.version / "periodic_reports.parquet")
    first = first[first["report_period"] >= args.since].sort_values("ann_date", ascending=False)
    jobs = list(zip(first["announcementId"], first["document_url"], first["report_type"]))
    print(filing_store.fetch_filings(jobs, args.root / "_raw" / "filings.sqlite",
                                     threads=args.threads, workers=args.workers))


COMMANDS = {"index": cmd_index, "vendor": cmd_vendor, "audit-sample": cmd_audit_sample,
            "audit-fetch": cmd_audit_fetch, "audit-compare": cmd_audit_compare,
            "fetch-filings": cmd_fetch_filings}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--since", default="2010-12-31", help="fetch-filings: earliest report period")
    args = parser.parse_args()
    COMMANDS[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
