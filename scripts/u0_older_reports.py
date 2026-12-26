"""The periodic reports of 2009-12-31 to 2013-09-30, read with the reader of the later ones.

  list    the first publication of every report, and its corrected versions, from the announcement index of ``fund_c33.TABLES``,
          which begins in 2007; nothing is asked of cninfo for it
  fetch   their texts, into a store of their own; keeps clear of the morning job, stops at a refusal, goes on where it stopped

The stores and tables of the later reports are read, never written. Output: ``runtime/data/u0/fundamentals/older_v1/``.
"""
from __future__ import annotations

import argparse
from datetime import time
from pathlib import Path

import pandas as pd

from quantagent.data.ashare import disclosures
from quantagent.data.ashare.http import HOST_MIN_INTERVAL
from scripts import u0_fundamentals_build as build

FIRST, LAST = pd.Timestamp("2009-12-31"), pd.Timestamp("2013-09-30")
STORE, FOLDER = "_raw/filings_older.sqlite", "older_v1"
#: the list, fixed on 2026-12-27 before its texts were asked for: 35,641 first publications and 2,582 corrected versions of every company
#: with A shares in Shanghai or Shenzhen at the time. All of it is read; it neither grows nor shrinks
LISTED = 38_223, "83a3de7a233a49086f2fcc3ea3f6e0c45c536da04b2f2d5beea722fd723c88fb"
PER_SECOND = 2.0                                 # another download asks cninfo twice a second as well; four are allowed


def wanted(first: pd.DataFrame, announcements: pd.DataFrame) -> pd.DataFrame:
    """The reports to download, in that order: first publications, the newest periods first, then the corrected versions."""
    a_shares = r"^(?:60|68|00|30)\d{4}\.S[HZ]$"
    first = first[first["report_period"].between(FIRST, LAST) & first["symbol"].str.match(a_shares)]
    later = disclosures.report_filings(announcements[announcements["symbol"].str.match(a_shares, na=False)])
    later = later[later["report_period"].between(FIRST, LAST) & later["is_revised"] & later["period_basis"].ne("impossible")
                  & ~later["announcementId"].isin(first["announcementId"])].rename(columns={"adjunctUrl": "document_url"})
    parts = [f.sort_values(["report_period", "symbol", "announcementId"], ascending=[False, True, True]).assign(corrected_version=number)
             for number, f in ((False, first), (True, later))]
    columns = [c for c in first if c in later]
    out = pd.concat(parts)[[*columns, *(c for c in first if c not in columns), "corrected_version"]].reset_index(drop=True)
    if out["announcementId"].duplicated().any() or out["document_url"].isna().any():
        raise ValueError("a document twice, or one without an address")
    return out


def cmd_list(args) -> None:
    source = args.root / build.VERSION
    paths = [source / f"{name}.parquet" for name in ("periodic_reports", "announcements")]
    found = wanted(*map(pd.read_parquet, paths))
    build.save(found, args.root / FOLDER / "reports.parquet", vendor="cninfo", pit_violations=int((found["available_at"] <= found["ann_date"]).sum()), raw=tuple(paths),
               extra={"first": int((~found["corrected_version"]).sum()), "corrected_versions": int(found["corrected_version"].sum())})


def fixed_list(root: Path) -> pd.DataFrame:
    path = root / FOLDER / "reports.parquet"
    f = pd.read_parquet(path)
    if (len(f), build.hash_file(path)) != LISTED:
        raise SystemExit(f"{path} is not the fixed list")
    return f.astype({"announcementId": str})


def cmd_fetch(args) -> None:
    f = fixed_list(args.root)
    if args.trial:
        f = f.sample(args.trial, random_state=1)
    HOST_MIN_INTERVAL["static.cninfo.com.cn"] = 1 / PER_SECOND
    args.per_second = PER_SECOND
    build.guarded_fetch(args, list(zip(f["announcementId"], f["document_url"], f["report_type"])), args.root / STORE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("list", "fetch"))
    parser.add_argument("--root", type=Path, default=build.DEFAULT_ROOT)
    parser.add_argument("--trial", type=int, help="fetch: only that many, drawn at random")
    args = parser.parse_args()
    args.threads, args.workers, args.stop_at = 6, 2, time(5, 45)          # the pace is kept however many wait for an answer
    {"list": cmd_list, "fetch": cmd_fetch}[args.command](args)


if __name__ == "__main__":
    main()
