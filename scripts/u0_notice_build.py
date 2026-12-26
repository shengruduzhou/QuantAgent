"""Build the notice table from the windows that ``u0_notice_index.py fetch`` wrote, and check it.

    build --tag v1            all windows of 2012-01-01 .. 2026-12-25; refuses while some are missing
    build --tag t1 --partial  what is finished now (a trial; the gates that need more say NOT_RUN)
    codes --tag v1            title forms per category code, the input for naming the codes
    categories --tag v1       rewrite configs/notice_categories.json: the names read by hand stay, the counts
                              and years per code are measured from that tag's profile

Kept apart from the download program, which must stay as the running process loaded it.
No network. No price or return is read. Nothing is ever overwritten.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

import quantagent
from quantagent.data.ashare import notice_index as ni

DATA = Path("/home/shanhefu/QuantAgent/runtime/data/u0")
ROOT = DATA / "notice_index"
MASTER = DATA / "security_master.parquet"
DELISTED = DATA / "pit/delisting_intervals.parquet"
FILINGS = DATA / "fundamentals/v6_20261226a"
REPO = Path(__file__).resolve().parents[1]
NAMES = REPO / "configs/notice_categories.json"


def code_state() -> dict:
    """The commit that builds; refuses changed files and a package from another folder."""
    if not Path(quantagent.__file__).resolve().is_relative_to(REPO / "src"):
        raise SystemExit(f"quantagent was imported from {quantagent.__file__}, not from {REPO}")

    def git(*command: str) -> str:
        return subprocess.run(["git", *command], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()

    if git("status", "--porcelain"):
        raise SystemExit("commit first: the manifest names the commit that built the table")
    return {"commit": git("rev-parse", "HEAD")}


def references(args) -> tuple[dict, tuple[dict, dict], dict]:
    """(tables the gates compare with, symbol maps, hashes of every reference file)."""
    master = pd.read_parquet(args.master)
    for column in ("listing_date", "delisting_date"):
        master[column] = pd.to_datetime(master[column])
    files = [args.master, args.delisted, args.filings / "announcements.parquet",
             args.filings / "periodic_reports.parquet", args.filings / "guidance_events.parquet",
             args.filings / "flash_events.parquet", args.root / "raw/stocklist.json.gz"]
    hashes = {str(path): ni.file_sha256(path) for path in files}
    announcements = pd.read_parquet(files[2], columns=["announcementId", "secCode", "orgId", "ann_date"])
    announcements.columns = ["announcement_id", "sec_code", "org_id", "date"]
    listed = json.loads(gzip.decompress(files[6].read_bytes()))["stockList"]
    companies = [(str(r.get("code")), str(r.get("orgId"))) for r in listed]
    companies += list(announcements[["sec_code", "org_id"]].drop_duplicates().itertuples(index=False, name=None))
    maps = ni.symbol_maps(master, companies)

    first = pd.read_parquet(files[3], columns=["announcementId", "secCode", "ann_date"])
    first.columns = ["announcement_id", "sec_code", "date"]
    previews, vendor = [], []
    for path in files[4:6]:
        events = pd.read_parquet(path, columns=["symbol", "ann_date", "source", "source_id"])
        own = events[events["source"] == "cninfo"]
        previews.append(pd.DataFrame({"announcement_id": own["source_id"].astype(str),
                                      "sec_code": own["symbol"].str[:6], "date": own["ann_date"]}))
        other = events[events["source"] != "cninfo"]
        vendor.append(pd.DataFrame({"master_symbol": other["symbol"],
                                    "date": pd.to_datetime(other["ann_date"]).dt.normalize()}))
    previews = pd.concat(previews, ignore_index=True).drop_duplicates("announcement_id")
    # the code a preview was filed under, where the filing index knows it (former codes)
    filed = announcements.set_index("announcement_id")["sec_code"]
    previews["sec_code"] = previews["announcement_id"].map(filed).fillna(previews["sec_code"])

    gone = master.loc[master["delisting_date"] >= "2012-01-01", ["symbol", "delisting_date"]]
    intervals = pd.read_parquet(args.delisted)
    extra = intervals[intervals["status"].eq("delisted") & ~intervals["symbol"].isin(master["symbol"])]
    extra = pd.DataFrame({"symbol": extra["symbol"], "delisting_date": pd.to_datetime(extra["effective_start"])})
    delisted = pd.concat([gone, extra[extra["delisting_date"] >= "2012-01-01"]], ignore_index=True)

    refs = {"master": master, "delisted": delisted, "vendor": pd.concat(vendor, ignore_index=True),
            "known": {"filing_index": announcements[["announcement_id", "sec_code", "date"]],
                      "first_periodic_reports": first, "previews_and_flash_read_from_notices": previews},
            "held": pd.concat([announcements[["announcement_id", "sec_code", "date"]], previews], ignore_index=True)}
    return refs, maps, hashes


def names_of(path: Path) -> dict:
    return json.loads(path.read_text())["codes"] if path.exists() else {}


def cmd_build(args) -> None:
    code = code_state()
    out, raw = args.root / args.tag, args.root / "raw"
    if out.exists():
        raise SystemExit(f"refusing to write into {out}; use a new --tag")
    records = ni.finished_windows(raw)
    expected = ni.expected_windows()
    missing = [n for n in expected if n not in records]
    if missing and not args.partial:
        raise SystemExit(f"{len(missing)} of {len(expected)} windows are not downloaded, e.g. {missing[:4]}; "
                         "--partial builds a trial table")
    refs, maps, hashes = references(args)
    out.mkdir(parents=True)
    table = out / "notices.parquet"
    stats = ni.write_table(raw, records, table, maps)
    gates = ni.run_gates(raw, table, records, stats, refs, maps, names_of(args.names), expected)
    status = {name: g["status"] for name, g in gates.items()}
    verdict = "PASS" if set(status.values()) == {ni.PASS} else "BLOCKED"
    (out / "gates.json").write_text(json.dumps({"verdict": verdict, "status": status, "gates": gates},
                                               ensure_ascii=False, indent=1, default=str))
    rows = ni.pq.ParquetFile(table).metadata.num_rows
    manifest = {"dataset_name": "notices", "vendor": "cninfo", "source_endpoint": ni.ENDPOINT, **code,
                "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "rows": rows,
                "partial": bool(missing), "windows": len(records), "windows_missing": len(missing),
                "content_sha256": ni.file_sha256(table), "verdict": verdict, "gate_status": status,
                "reference_sha256": hashes,
                "names_sha256": ni.file_sha256(args.names) if args.names.exists() else None,
                "raw_sha256": {n: r["raw_sha256"] for n, r in sorted(records.items())},
                "warnings": ["index of notices only, no documents",
                             "time_known is false for 00:00, 06:00-07:00 and 23:59:59 stamps"]}
    (out / "notices.manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"rows": rows, "windows": len(records), "missing": len(missing), "verdict": verdict,
                      "status": status, "sha256": manifest["content_sha256"]}, indent=1))


def cmd_codes(args) -> None:
    target = args.root / args.tag / "code_profile.json"
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    profile = ni.code_profile(args.root / args.tag / "notices.parquet")
    target.write_text(json.dumps(profile, ensure_ascii=False, indent=1))
    print(f"{target} codes={len(profile)} on_{ni.CODE_NAMED_FROM}_or_more="
          f"{sum(e['rows'] >= ni.CODE_NAMED_FROM for e in profile.values())}")


def cmd_categories(args) -> None:
    profile = json.loads((args.root / args.tag / "code_profile.json").read_text())
    doc = json.loads(args.names.read_text())
    answers = ni.stored_answers(args.site_answers)
    titles = args.root / args.tag / "stored_answers.parquet"
    if not titles.exists():
        answers.to_parquet(titles, index=False)
    stored = ni.code_profile(titles, per_year=600)
    stored = json.loads(json.dumps(stored))
    out = ni.catalogue(profile, doc, ni.site_category_codes(answers), stored)
    out["measured_from"] = {"tag": args.tag,
                            "table_sha256": ni.file_sha256(args.root / args.tag / "notices.parquet")}
    args.names.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    large = [e for e in out["codes"].values() if e.get("rows", 0) >= ni.CODE_NAMED_FROM]
    print(f"{args.names} codes={len(out['codes'])} on_{ni.CODE_NAMED_FROM}_or_more={len(large)} "
          f"unnamed={sum(not e['name'] for e in large)} "
          f"titles_of_3_years={sum(max(len(e['title_years']), len(e.get('stored_title_years', []))) >= 3 for e in large)}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "codes", "categories"):
        p = sub.add_parser(name)
        p.add_argument("--tag", required=True)
        p.add_argument("--root", type=Path, default=ROOT)
        if name == "build":
            p.add_argument("--partial", action="store_true", help="a trial on the finished windows only")
            p.add_argument("--master", type=Path, default=MASTER)
            p.add_argument("--delisted", type=Path, default=DELISTED)
            p.add_argument("--filings", type=Path, default=FILINGS)
            p.add_argument("--names", type=Path, default=NAMES)
        if name == "categories":
            p.add_argument("--names", type=Path, default=NAMES)
            p.add_argument("--site-answers", type=Path, default=FILINGS.parent / "_raw/announcements")
    args = parser.parse_args(argv)
    {"build": cmd_build, "codes": cmd_codes, "categories": cmd_categories}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
