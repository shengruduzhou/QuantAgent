#!/usr/bin/env python3
"""Count what the manifests of the stored share capital and of the dated industries never counted; writes ``checks.json`` beside the table.

No network. Every file is only read, and the result names each one by its sha256; one that changes meanwhile leaves no result.

  AI_quant_venv/bin/python3 scripts/u0_company_table_checks.py share-capital runtime/data/u0/pit/share_capital \\
      --holders runtime/data/u0/fundamentals/top_holders_v6 --master runtime/data/u0/security_master.parquet
  AI_quant_venv/bin/python3 scripts/u0_company_table_checks.py industries runtime/data/u0/pit/industry_sw
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.data.ashare import company_table_checks as checks  # noqa: E402
from quantagent.data.ashare.http import utc_now  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402

TABLES = {"share-capital": "share_capital.parquet", "industries": "industry_sw.parquet"}
HOLDERS = ["announcement_id", "symbol", "report_period", "report_type", "list", "shares", "percent", "row_quality"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", choices=TABLES)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--holders", type=Path, help="folder with holders.parquet, the ten largest holders read from the reports")
    parser.add_argument("--master", type=Path, help="security master: which companies are delisted")
    args = parser.parse_args(argv)
    if args.table == "share-capital" and (args.holders is None or args.master is None):
        parser.error("the share capital is compared with the reports: --holders and --master are needed")
    files = {"table": args.folder / TABLES[args.table]}
    if args.table == "share-capital":
        files |= {"holders": args.holders / "holders.parquet", "master": args.master, "manifest": args.folder / "manifest.json"}
    digests, table = {name: hash_file(path) for name, path in files.items()}, pd.read_parquet(files["table"])
    said: dict[str, object] = {"table": files["table"].name, "table_sha256": digests["table"], "checked_at": utc_now()}
    if args.table == "industries":
        said["too_early"] = checks.early_industry_rows(table)
        passed = said["too_early"]["of"] > 0 and said["too_early"]["rows"] == said["too_early"]["overlapping"] == 0
    else:
        master = pd.read_parquet(files["master"], columns=["symbol", "status"])
        end = pd.Timestamp(json.loads(files["manifest"].read_text())["end_date"])
        said["too_early"] = checks.early_share_rows(table)
        said["against_reports"] = checks.against_reports(table, checks.printed_totals(pd.read_parquet(files["holders"], columns=HOLDERS)),
                                                         set(master.loc[master["status"].eq("delisted"), "symbol"]), end)
        said["read"] = {name: {"file": str(files[name]), "sha256": digests[name]} for name in ("holders", "master", "manifest")}
        passed = said["too_early"]["of"] > 0 and said["too_early"]["rows"] == 0 and said["against_reports"]["passed"]
    if changed := [str(path) for name, path in files.items() if hash_file(path) != digests[name]]:
        parser.error(f"changed while it was read, nothing written: {', '.join(changed)}")
    target = args.folder / "checks.json"
    partial = target.with_suffix(".partial")
    partial.write_text(json.dumps({**said, "passed": passed}, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(target)
    print(json.dumps({**said, "passed": passed}, ensure_ascii=False, indent=1))
    return 0 if passed else 4


if __name__ == "__main__":
    raise SystemExit(main())
