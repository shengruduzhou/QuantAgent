#!/usr/bin/env python3
"""The check of 400 readings before the first counted list (FUND_F33 section 4).

  draw     the sample: the 400 readings with the smallest sha256(seed | announcement | item), from the tables the list will use
  fetch    every filing of the sample once from cninfo, held against the sha256 kept with its reading
  folders  eight batches for each of the two readers, cut differently; a filing's rows stay together
  merge    after both readers: disputes and at least ten undisputed rows for a third one
  finish   after the third reader: one answer per row, and the sha256 of every raw answer into the ledger
  count    the comparison with our readings, once; PASS with at most two wrong rows

Nobody who reads sees our values, and nothing here prints them. Rules, tools and merging are those of FUND_C33
section 8 item 5, taken from its archive by hash. A second sample (seed 4) is drawn only after the first has failed
and only from other tables; there is no third.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import fund_forward as app  # noqa: E402
from quantagent.data.ashare import cninfo_door  # noqa: E402
from quantagent.data.ashare.http import HttpClient  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.research import fund_c33 as rules  # noqa: E402
from quantagent.research import fund_c33_gates as gates  # noqa: E402

READERS = app.RUNTIME / "archives/audits/cycle33/fund_check/gate5/readers"
TOOLS = {                                       # sha256 of the files that check used
    "RULES.md": "257222a775896bcd856bf266a84f5f425b901c5c4ccc3088ae8f4619b13e7f05",
    "tools/batches.py": "73596913d6e1002839254aca298a7d1c0d9616bf88b96a18c7dcd9603d1fafdf",
    "tools/merge.py": "a62bfb16ce09a20f87293a842d89dea317c48625d23d1cf906d1d5527905d54e",
    "tools/check.py": "a56f68e4e2a2935c9522bdf53774f2aa02267c3bdf18560cbf9d1501d417f7eb",
    "tools/pages.py": "92cce63ef9dafee8bf8a26693a02584b24305a3771c75093e6ae3f3b5fea2ccc",
    "tools/tables.py": "54b8798136f210f7d910d0f77892e4685e7f00a81b77d8da4f4cef9eb206b624"}
ROWS, SEEDS, ALLOWED, BATCHES = 400, (3, 4), 2, 8
FIELDS = ["net_profit_parent", "equity_parent", "total_assets"]
FILE_SERVER, MAX_PDF = "http://static.cninfo.com.cn/", 120 << 20


def population(readings: pd.DataFrame) -> pd.DataFrame:
    """Every figure we read in a report of a Shanghai or Shenzhen share that became usable after the registered sample."""
    f = readings[readings["symbol"].str.fullmatch(rules.A_SHARE) & (readings["available_at"] > pd.Timestamp(rules.LAST_DAY))]
    f = f.rename(columns={"announcementId": "announcement_id"}).astype({"announcement_id": str})
    keep = ["symbol", "report_period", "report_type", "available_at", "announcement_id", "document_url", "document_sha256"]
    table = f.melt(keep, FIELDS, "field", "value").dropna(subset=["value"]).sort_values(["symbol", "report_period", "field"])
    return table.assign(row_id=[gates.row_id(a, x) for a, x in zip(table["announcement_id"], table["field"])],
                        report_period=pd.to_datetime(table["report_period"]).dt.date.astype(str)).reset_index(drop=True)


def the_draw() -> dict:
    drawn = app.entries("check.draw")
    if not drawn:
        raise app.Refused("no sample has been drawn")
    return drawn[-1]


def table_of(draw: dict) -> pd.DataFrame:
    """The readings the sample was drawn from, unchanged since."""
    path = app.U0 / draw["metrics"]["tables"] / "first_reported_values.parquet"
    if hash_file(path) != draw["metrics"]["first_reported_values_sha256"]:
        raise app.Refused(f"{path} is not the table of the draw")
    return population(pd.read_parquet(path))


def sample_of(draw: dict) -> pd.DataFrame:
    sample = table_of(draw).set_index("row_id", drop=False).loc[draw["metrics"]["row_ids"]]
    return sample.reset_index(drop=True)


def tool(name: str) -> Path:
    path = READERS / name
    if hash_file(path) != TOOLS[name]:
        raise app.Refused(f"{path} is not the file of the FUND_C33 check")
    return path


def root_of(draw: dict) -> Path:
    return app.U0 / "fundamentals" / draw["metrics"]["folder"]


def cmd_draw(args) -> None:
    earlier, counts = app.entries("check.draw"), app.entries("check.count")
    tables = app.finished_statements("fwd_~")[-1] / "tables"
    if app.damaged(tables):
        raise app.Refused(f"{tables} was changed after it was written")
    digest = hash_file(tables / "first_reported_values.parquet")
    if earlier and (len(earlier) >= len(SEEDS) or len(counts) < len(earlier) or counts[-1]["verdict"] == "PASS"
                    or digest == earlier[-1]["metrics"]["first_reported_values_sha256"]):
        raise app.Refused("a second sample is drawn once, after the first has failed and from other tables; there is no third")
    if dirty := app.uncommitted():
        raise app.Refused(f"the program that draws has to be committed first: {dirty}")
    table, seed = population(pd.read_parquet(tables / "first_reported_values.parquet")), SEEDS[len(earlier)]
    if len(table) < ROWS:
        raise app.Refused(f"only {len(table)} readings to draw from")
    sample, folder = gates.draw(table, ROWS, seed), f"fwd_check_{args.date}"
    root = app.U0 / "fundamentals" / folder
    root.mkdir(parents=True)
    sample.sort_values("row_id")[gates.LIST_COLUMNS].to_csv(root / "asked.csv", index=False)
    with app.alone():
        entry = app.record("check.draw", str(len(earlier) + 1), hash_file(Path(__file__)), {"available_after": str(rules.LAST_DAY)}, {
            "seed": seed, "rows": ROWS, "allowed": ALLOWED, "population": len(table), "filings": int(sample["announcement_id"].nunique()),
            "tables": tables.relative_to(app.U0).as_posix(), "first_reported_values_sha256": digest, "folder": folder,
            "asked_sha256": hash_file(root / "asked.csv"), "tools": TOOLS, "row_ids": sample["row_id"].tolist()}, "DRAWN")
    print({k: v for k, v in entry["metrics"].items() if k not in ("row_ids", "tools")})
    print("by report:", sample.groupby(["report_period", "report_type"]).size().to_dict())


def cmd_fetch(args) -> None:
    if not args.allow_network:
        print("refusing to touch the network without --allow-network")
        raise SystemExit(2)
    if full := app.crowded():
        raise app.Refused(full)
    draw = the_draw()
    folder, failed = root_of(draw) / "pdf", []
    folder.mkdir(exist_ok=True)
    client = HttpClient(timeout=90, max_attempts=3, follow_redirects=False, max_bytes=MAX_PDF)
    for n, r in enumerate(sample_of(draw).drop_duplicates("announcement_id").itertuples(), 1):
        path = folder / f"{hashlib.sha256(r.announcement_id.encode()).hexdigest()[:12]}.pdf"
        if path.exists():
            continue
        app.network_free()
        try:
            outcome = client.get(FILE_SERVER + r.document_url.lstrip("/"), encoding="latin-1")      # bytes, unchanged
        except (cninfo_door.Refused, cninfo_door.NotNow) as error:
            raise app.Refused(f"cninfo: {error}; look at it before trying again") from error
        content = (outcome.text or "").encode("latin-1") if outcome.ok else b""
        if hashlib.sha256(content).hexdigest() != r.document_sha256:
            failed.append(f"{r.symbol} {r.report_period} {r.document_url}: {outcome.error or 'other content'}")
            if len(failed) > 25:
                break
            continue
        partial = path.with_suffix(".partial")
        partial.write_bytes(content)
        partial.rename(path)
        if n % 50 == 0:
            print(f"{n} filings", flush=True)
    print(f"{len(list(folder.glob('*.pdf')))} filings are there; not fetched: {failed or 'none'}")
    if failed:
        raise SystemExit(3)


def run_tool(name: str, *arguments: object) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    if code := subprocess.run([sys.executable, str(tool(name)), *map(str, arguments)], env=env, check=False).returncode:
        raise app.Refused(f"{name} ended with {code}")


def cut(root: Path, rows: str, size: int, who: str) -> None:
    for name in TOOLS:
        tool(name)
    run_tool("tools/batches.py", root / rows, root / "pdf", root, tool("RULES.md"), size, who)


def cmd_folders(args) -> None:
    draw = the_draw()
    root, filings = root_of(draw), draw["metrics"]["filings"]
    if len(list((root / "pdf").glob("*.pdf"))) != filings:
        raise app.Refused(f"not all {filings} filings are there; run fetch")
    cut(root, "asked.csv", filings // BATCHES, "ab")
    print({who: len(list((root / who).iterdir())) for who in "ab"})


def cmd_merge(args) -> None:
    root = root_of(the_draw())
    run_tool("tools/merge.py", "first", root)
    if not (root / "merged.csv").read_text().count(",format,"):
        cut(root, "list_c.csv", 10**6, "c")


def raw_answers(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hash_file(p) for p in sorted(root.glob("[abc]/*/answers.csv"))}


def cmd_finish(args) -> None:
    draw = the_draw()
    number, root = draw["trial_id"].rsplit(":", 1)[1], root_of(draw)
    run_tool("tools/merge.py", "final", root)
    with app.alone():
        entry = app.record("check.answers", number, hash_file(Path(__file__)), {}, {
            "answers": raw_answers(root), "checked_sha256": hash_file(root / "checked.csv"), "readers": args.readers}, "IN, NOT COMPARED")
    print(f"{len(entry['metrics']['answers'])} raw answers are in the ledger, not compared yet")


def cmd_count(args) -> None:
    draw = the_draw()
    number, root = draw["trial_id"].rsplit(":", 1)[1], root_of(draw)
    answers = [e for e in app.entries("check.answers") if e["trial_id"].endswith(f":{number}")]
    if not answers or [e for e in app.entries("check.count") if e["trial_id"].endswith(f":{number}")]:
        raise app.Refused("the answers are not in the ledger, or this sample has been counted: it is counted once")
    if raw_answers(root) != answers[-1]["metrics"]["answers"] or hash_file(root / "checked.csv") != answers[-1]["metrics"]["checked_sha256"]:
        raise app.Refused("the answers are not those in the ledger")
    table, sample = table_of(draw), sample_of(draw)
    found = gates.gate5_numbers(sample.assign(check="random_sample"), [sample], table,
                                pd.read_csv(root / "checked.csv", dtype=str, keep_default_na=False), set(sample["row_id"]), [],
                                table[gates.DRAWN_COLUMNS], app.fundamentals_build.load_corrections())
    if found["not_answered_count"]:
        raise app.Refused(f"{found['not_answered_count']} rows have no answer")
    counted = found["samples"][0]
    verdict = "PASS" if counted["rows"] == ROWS and counted["wrong"] <= ALLOWED else "FAIL"
    with app.alone():
        app.record("check.count", number, hash_file(Path(__file__)), {}, {
            "rows": counted["rows"], "wrong": counted["wrong"], "allowed": ALLOWED, "wrong_rows": counted["wrong_rows"],
            "illegible": found["illegible"], "tables": draw["metrics"]["tables"], "checked_sha256": answers[-1]["metrics"]["checked_sha256"]}, verdict)
    print({"rows": counted["rows"], "wrong": counted["wrong"], "allowed": ALLOWED, "illegible": found["illegible"], "verdict": verdict,
           "wrong_rows": counted["wrong_rows"]})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("draw").add_argument("--date", required=True, help="YYYYMMDD in the folder's name")
    sub.add_parser("fetch").add_argument("--allow-network", action="store_true")
    sub.add_parser("folders")
    sub.add_parser("merge")
    sub.add_parser("finish").add_argument("--readers", required=True, help="the models that read, e.g. a=...,b=...,c=...")
    sub.add_parser("count")
    args = parser.parse_args(argv)
    {"draw": cmd_draw, "fetch": cmd_fetch, "folders": cmd_folders, "merge": cmd_merge, "finish": cmd_finish, "count": cmd_count}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
