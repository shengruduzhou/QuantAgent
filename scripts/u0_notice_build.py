"""Build the notice table from the windows that ``u0_notice_index.py fetch`` wrote, and check it.

    build --tag v1            all windows of 2012-01-01 .. 2026-12-25; refuses while some are missing
    build --tag t1 --partial  what is finished now (a trial; the gates that need more say NOT_RUN)
    build --tag v3 --gap configs/notice_gap_pairs.csv
                              the same with the later answers for the listed companies and days
    gap-list --tag v2 --out configs/notice_gap_pairs.csv
                              companies and days our company lists hid (``u0_notice_index.py gap-fetch`` asks them)
    regate --tag v2           run the gates of today's code on a built table; refuses if it is not rebuilt byte
                              for byte; writes gates_<commit>.json beside gates.json
    compare --old v2 --tag v3 --gap configs/notice_gap_pairs.csv
                              is the new table the old one plus the listed rows; do the drawn readings carry over
    codes --tag v1            title forms per category code, the input for naming the codes
    vendor-check --tag v1 --allow-network
                              gate 2c: drawn company-months against Eastmoney's notice list (1 request a second)
    titles --tag v1           titles for two blind readers, and the rules' answers kept apart
    categories --tag v1       rewrite configs/notice_categories.json: the names read by hand stay, the counts
                              and years per code are measured from that tag's profile

Kept apart from the download program, which must stay as the running process loaded it.
Only vendor-check uses the network. No price or return is read. Nothing is ever overwritten.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

import quantagent
from quantagent.data.ashare import notice_index as ni
from quantagent.data.ashare import notice_vendor_check as vendor_check
from quantagent.data.ashare import notice_classes as nc
from quantagent.data.ashare import notice_gap
from quantagent.data.ashare.notice_classes import Rules

DATA = Path("/home/shanhefu/QuantAgent/runtime/data/u0")
ROOT = DATA / "notice_index"
MASTER = DATA / "security_master.parquet"
DELISTED = DATA / "pit/delisting_intervals.parquet"
FILINGS = DATA / "fundamentals/v6_20261226a"
REPO = Path(__file__).resolve().parents[1]
NAMES = REPO / "configs/notice_categories.json"
CLASSES = REPO / "configs/notice_classes.json"
SCOPE = REPO / "configs/notice_vendor_scope.json"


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


def build_relation(root: Path, out: Path, notices: Path, maps: tuple[dict, dict], rules: Rules) -> tuple[dict, dict]:
    """The second tab as its own table ``relation.parquet`` with its own counts: (gate, manifest entry)."""
    raw = root / "raw_relation"
    records = ni.finished_windows(raw) if raw.exists() else {}
    if not records:
        return ni.gate(ni.NOT_RUN, note="the relation tab is not downloaded"), {}
    table = out / "relation.parquet"
    stats = ni.write_table(raw, records, table, maps, rules)
    frame = pd.read_parquet(table, columns=["announcement_id", "sec_code", "symbol", "published_at", "dated",
                                            "time_known"])
    ids = pd.read_parquet(notices, columns=["announcement_id"])["announcement_id"]
    gate = ni.gate_relation(frame, ids, records, ni.expected_windows(plates=ni.RELATION_PLATES), stats)
    return gate, {"rows": len(frame), "content_sha256": ni.file_sha256(table), "windows": sorted(records),
                  "raw_sha256": {n: r["raw_sha256"] for n, r in sorted(records.items())}}


def cmd_build(args) -> None:
    code = code_state()
    out = args.root / args.tag
    if out.exists():
        raise SystemExit(f"refusing to write into {out}; use a new --tag")
    made = make(args, out)
    gates, manifest = made["gates"], {**made["manifest"], **code}
    (out / "gates.json").write_text(json.dumps(gates, ensure_ascii=False, indent=1, default=str))
    (out / "notices.manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"rows": manifest["rows"], "windows": manifest["windows"], "missing": manifest["windows_missing"],
                      "verdict": gates["verdict"], "status": gates["status"],
                      "sha256": manifest["content_sha256"]}, indent=1))


def make(args, out: Path) -> dict:
    """The table(s) into ``out``, which it creates, with what the gates and the manifest say."""
    raw = args.root / "raw"
    records = ni.finished_windows(raw)
    expected = ni.expected_windows()
    missing = [n for n in expected if n not in records]
    if missing and not args.partial:
        raise SystemExit(f"{len(missing)} of {len(expected)} windows are not downloaded, e.g. {missing[:4]}; "
                         "--partial builds a trial table")
    gap = []
    if args.gap:
        groups = notice_gap.read_pairs(args.gap)
        gap = notice_gap.gap_parts(args.root / "raw_gap", groups)
    refs, maps, hashes = references(args)
    out.mkdir(parents=True)
    table, rules = out / "notices.parquet", Rules(args.classes)
    stats = ni.write_table(raw, records, table, maps, rules, gap)
    gates = ni.run_gates(raw, table, records, stats, refs, maps, rules, names_of(args.names), expected)
    if gap:
        gates["1_windows"]["rows_fetched_later"] = stats["gap_rows"]
    gates["9_relation_tab"], relation = build_relation(args.root, out, table, maps, rules)
    status = {name: g["status"] for name, g in gates.items()}
    verdict = "PASS" if set(status.values()) == {ni.PASS} else "BLOCKED"
    rows = ni.pq.ParquetFile(table).metadata.num_rows
    manifest = {"dataset_name": "notices", "vendor": "cninfo", "source_endpoint": ni.ENDPOINT,
                "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "rows": rows,
                "partial": bool(missing), "windows": len(records), "windows_missing": len(missing),
                "content_sha256": ni.file_sha256(table), "verdict": verdict, "gate_status": status,
                "reference_sha256": hashes, "classes_sha256": ni.file_sha256(args.classes),
                "replaced_limits": ni.REPLACED,
                "names_sha256": ni.file_sha256(args.names) if args.names.exists() else None,
                "raw_sha256": {n: r["raw_sha256"] for n, r in sorted(records.items())}, "relation_tab": relation,
                "warnings": ["index of notices only, no documents",
                             "time_known is false for first-minute (00:00:00-00:00:59), 06:00-07:00 and "
                             "23:59:59 stamps"]}
    if gap:
        manifest["gap"] = {"pairs_file": args.gap.name, "pairs_sha256": ni.file_sha256(args.gap),
                           "rows_added": int(sum(stats["gap_rows"].values())),
                           "raw_sha256": {part["stem"]: part["raw_sha256"] for part in gap}}
    return {"gates": {"verdict": verdict, "status": status, "gates": gates}, "manifest": manifest}


def cmd_regate(args) -> None:
    code = code_state()
    out = args.root / args.tag
    built = json.loads((out / "notices.manifest.json").read_text())
    target = out / f"gates_{code['commit'][:8]}.json"
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    with tempfile.TemporaryDirectory(dir=args.work) as work:
        made = make(args, Path(work) / args.tag)
    manifest = made["manifest"]
    same = {"notices": manifest["content_sha256"] == built["content_sha256"],
            "relation": manifest["relation_tab"].get("content_sha256") == built["relation_tab"].get("content_sha256")}
    if not all(same.values()):
        raise SystemExit(f"not the same table when built again ({same}); nothing written")
    target.write_text(json.dumps(
        {**made["gates"], **code, "gated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "table_sha256": built["content_sha256"], "built_by_commit": built["commit"],
         "names_sha256": manifest["names_sha256"]}, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({"file": str(target), "verdict": made["gates"]["verdict"], "status": made["gates"]["status"]},
                     indent=1))


def latest_gates(out: Path) -> Path:
    """The newest ``regate`` of a build, else the gates it was built with."""
    later = sorted(out.glob("gates_*.json"), key=lambda p: json.loads(p.read_text())["gated_at"])
    return later[-1] if later else out / "gates.json"


def cmd_gap_list(args) -> None:
    raw = args.root / "raw"
    windows = {name: sorted(r["days_short"]) for name, r in ni.finished_windows(raw).items() if r["days_short"]}
    listed = json.loads(gzip.decompress((raw / "stocklist.json.gz").read_bytes()))["stockList"]
    own = {str(r.get("code")): str(r.get("orgId")) for r in listed}
    rows = notice_gap.gap_pairs(raw, windows, args.root / args.tag / "notices.parquet", own)
    notice_gap.write_pairs(args.out, rows)
    print(f"{args.out} lines={len(rows)} codes={len({r['code'] for r in rows})} "
          f"days={len({(r['window'], r['day']) for r in rows})} sha256={ni.file_sha256(args.out)}")


def cmd_compare(args) -> None:
    code = code_state()
    old, new = args.root / args.old, args.root / args.tag
    # before the old table's draw only the rows can be compared; that file leaves the name free
    target = new / ("carryover.json" if (old / "vendor_check.json").exists() else "carryover_rows.json")
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    manifests = [json.loads((folder / "notices.manifest.json").read_text()) for folder in (old, new)]
    for folder, manifest in zip((old, new), manifests):
        check_tables(folder, manifest)
    if (old / "vendor_check.json").exists():
        drawn_with = json.loads((old / "vendor_check.json").read_text()).get("exclude_tags")
        if sorted(args.exclude_tag) != drawn_with:
            raise SystemExit(f"the draw of {args.old} had --exclude-tag {drawn_with}: give the same")
    pairs = {(c, day) for (_, day), group in notice_gap.read_pairs(args.gap).items() for c in group["codes"]}
    cells = notice_gap.compare_tables(old / "notices.parquet", new / "notices.parquet", pairs)
    relation = [ni.file_sha256(folder / "relation.parquet") for folder in (old, new)]
    rules_same = (manifests[0]["classes_sha256"] == manifests[1]["classes_sha256"] and subprocess.run(
        ["git", "diff", "--quiet", manifests[0]["commit"], manifests[1]["commit"], "--",
         "src/quantagent/data/ashare/notice_classes.py"], cwd=REPO).returncode == 0)
    same = cells["same_but_for_the_listed_rows"] and relation[0] == relation[1] and rules_same
    vendor = {"status": "NOT_RUN", "note": f"{args.old} has no vendor_check.json"}
    if same and (old / "vendor_check.json").exists():
        result = json.loads((old / "vendor_check.json").read_text())
        if result["table_sha256"] != manifests[0]["content_sha256"]:
            raise SystemExit("the vendor result is of another table")
        tables = [vendor_inputs(args.root, tag, args.exclude_tag) for tag in (args.old, args.tag)]
        if tables[0][1:3] != tables[1][1:3]:
            raise SystemExit("the two builds do not have the same windows")
        vendor = notice_gap.carry_vendor(result, old / "vendor_answers.jsonl.gz", tables[0][0], tables[1][0],
                                         tables[0][2], vendor_check.Scope(args.scope))
        vendor["old_status"] = result["status"]
        vendor["old_result_sha256"] = ni.file_sha256(old / "vendor_check.json")
        vendor["scope_sha256"] = ni.file_sha256(args.scope)
    elif not same:
        vendor = {"status": "DOES_NOT_CARRY", "note": "the new table differs beyond the listed rows"}
    out = {**code, "compared_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "old": {"tag": args.old, "sha256": manifests[0]["content_sha256"], "relation_sha256": relation[0]},
           "new": {"tag": args.tag, "sha256": manifests[1]["content_sha256"], "relation_sha256": relation[1]},
           "pairs_sha256": ni.file_sha256(args.gap), "rows": cells, "classes_and_rules_unchanged": rules_same,
           "title_reading_carries": same, "vendor": vendor}
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"file": str(target), "title_reading_carries": same, "vendor": vendor["status"],
                      "added_rows": cells["added_rows"]}, indent=1))
    if same and vendor["status"] in ("PASS", "FAIL"):
        write_verdict(new, vendor["status"], source=target)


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


def cmd_vendor_check(args) -> None:
    if not args.allow_network:
        raise SystemExit("vendor-check uses the network: pass --allow-network")
    code = code_state()
    out = args.root / args.tag
    target = out / "vendor_check.json"
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    master = pd.read_parquet(args.master)
    for column in ("listing_date", "delisting_date"):
        master[column] = pd.to_datetime(master[column])
    table, built, downloaded, manifest = vendor_inputs(args.root, args.tag, args.exclude_tag)
    try:
        result = vendor_check.run(table, master, built, out, vendor_check.Scope(args.scope),
                                  downloaded=downloaded, expect_draw=args.draw_sha256)
    except vendor_check.Stopped as exc:
        raise SystemExit(f"the vendor stopped us: {exc}; not retried") from exc
    result = {**code, "table_sha256": manifest["content_sha256"],
              "relation_sha256": manifest["relation_tab"]["content_sha256"],
              "exclude_tags": sorted(args.exclude_tag), "scope_sha256": ni.file_sha256(args.scope),
              "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **result}
    with open(target, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=1))
    write_verdict(out, result["status"])
    print(json.dumps({k: v for k, v in result.items() if k != "company_months"}, indent=1))


def check_tables(folder: Path, manifest: dict) -> None:
    """Both tables are the ones the manifest of the build names."""
    for name, sha in (("notices", manifest.get("content_sha256")),
                      ("relation", (manifest.get("relation_tab") or {}).get("content_sha256"))):
        if sha and ni.file_sha256(folder / f"{name}.parquet") != sha:
            raise SystemExit(f"{folder}/{name}.parquet is not the table its manifest names")


def days_held(root: Path, manifest: dict) -> dict[tuple[str, str], str]:
    """(exchange, month) -> the last day the build holds of it, from the records of its windows.

    A month the second tab holds for fewer days is held only that far.
    """
    ends: dict[tuple[str, str], str] = {}
    for folder, windows in (("raw", manifest["raw_sha256"]),
                            ("raw_relation", manifest["relation_tab"]["raw_sha256"])):
        records = ni.finished_windows(root / folder)
        changed = [n for n, sha in windows.items() if records.get(n, {}).get("raw_sha256") != sha]
        if changed:
            raise SystemExit(f"{folder}: the records of {changed[:3]} are not those the table was built from")
        for name in sorted(windows):
            exchange, month = name.split("_")
            last = records[name]["window"][1]
            for plate in ("sh", "sz") if exchange == "all" else (exchange,):
                if folder == "raw":
                    ends[plate, month] = last
                elif (plate, month) in ends:
                    ends[plate, month] = min(ends[plate, month], last)
    return ends


def vendor_inputs(root: Path, tag: str, exclude: list[str]) -> tuple[pd.DataFrame, set, dict, dict]:
    """Rows of both tabs, the windows the comparison may draw from, and all windows of the build
    with the last day held of each.

    A window is drawn from when the second tab's month is in the build too, and when no
    build named in ``exclude`` had it. Which notices can be judged depends on all windows
    the build holds, drawn from or not.
    """
    out = root / tag
    manifest = json.loads((out / "notices.manifest.json").read_text())
    if not manifest.get("relation_tab"):
        raise SystemExit("the build has no second tab: fetch --tab relation, then build a new tag")
    if not (manifest.get("content_sha256") and manifest["relation_tab"].get("content_sha256")):
        raise SystemExit("the manifest does not name the sha256 of both tables")
    check_tables(out, manifest)
    columns = ["master_symbol", "name", "title", "dated"]
    table = pd.concat([pd.read_parquet(out / f"{name}.parquet", columns=columns).assign(tab=name)
                       for name in ("notices", "relation")], ignore_index=True)
    held = days_held(root, manifest)
    built = set(held)
    second = ni.built_months(dict.fromkeys(manifest["relation_tab"]["windows"]))
    relation = {month for _, month in second if all((p, month) in second for p in ni.RELATION_PLATES)}
    used = set()
    for other in exclude:
        used |= ni.built_months(json.loads((root / other / "notices.manifest.json").read_text())["raw_sha256"])
    return table, {(p, m) for p, m in built - used if m in relation}, held, manifest


def write_verdict(out: Path, vendor_status: str, source: Path | None = None) -> str:
    """The build's latest gates with gate 2c filled in from the comparison (``source``); they stay as written."""
    gates, source = latest_gates(out), source or out / "vendor_check.json"
    built = json.loads(gates.read_text())["gates"]
    status = {name: entry["status"] for name, entry in built.items()} | {"2c_vendor": vendor_status}
    verdict = "PASS" if all(v == ni.PASS for v in status.values()) else "BLOCKED"
    (out / "verdict.json").write_text(json.dumps(
        {"verdict": verdict, "status": status, "gates_file": gates.name, "gates_sha256": ni.file_sha256(gates),
         "vendor_from": source.name, "vendor_sha256": ni.file_sha256(source)}, indent=1))
    return verdict


def cmd_titles(args) -> None:
    """Titles without answers in one folder; the rules' answers in another."""
    folder, key = args.root / f"titles_{args.tag}", args.root / f"titles_{args.tag}_key"
    if folder.exists() or key.exists():
        raise SystemExit(f"refusing to write into {folder} or {key}")
    table = pd.read_parquet(args.root / args.tag / "notices.parquet",
                            columns=["announcement_id", "name", "title", "dated", "kind", "classes", "stage"])
    rules = Rules(args.classes)
    sample = title_sample(table, rules.names)
    folder.mkdir(parents=True)
    key.mkdir()
    sample[["item", "year", "name", "title"]].to_csv(folder / "titles.csv", index=False)
    (folder / "classes.csv").write_text("class,zh,en\n" + "".join(
        f'{n},"{rules.meanings[n][0]}","{rules.meanings[n][1]}"\n' for n in rules.names), encoding="utf-8")
    (folder / "how_to_read.txt").write_text(rules.reading_rule["zh"] + "\n" + rules.reading_rule["en"] + "\n",
                                            encoding="utf-8")
    sample[["item", "announcement_id", "drawn_for", "kind", "classes", "stage"]].to_csv(key / "answers.csv", index=False)
    print(f"{folder}/titles.csv rows={len(sample)} without_class={int((sample['classes'] == '').sum())}; "
          f"answers in {key}")


def title_sample(table: pd.DataFrame, names: list[str], *, per_class: int = nc.TITLES_PER_CLASS,
                 without: int = nc.TITLES_WITHOUT_CLASS, seed: int = nc.READING_SEED) -> pd.DataFrame:
    """``per_class`` titles of each class spread over the years, ``without`` titles without a class."""
    table = table.assign(year=table["dated"].dt.year, classes=table["classes"].fillna(""))
    shuffled = table.sample(frac=1.0, random_state=seed)
    of = shuffled["classes"].str.split("||", regex=False)
    none = {year: group.index.tolist() for year, group in shuffled[shuffled["classes"] == ""].groupby("year")}

    def spread(pools: dict, count: int, taken: dict) -> None:
        while count and any(pools.values()):
            for cell in sorted(pools):
                while pools[cell] and pools[cell][-1] in taken:
                    pools[cell].pop()
                if count and pools[cell]:
                    taken[pools[cell].pop()] = cell
                    count -= 1

    drawn: dict = {}
    for name in names:
        pools = {year: group.index.tolist()
                 for year, group in shuffled[of.map(lambda c: name in c)].groupby("year")}
        taken = dict.fromkeys(drawn)
        spread(pools, per_class, taken)
        drawn.update({i: f"{year} {name}" for i, year in taken.items() if i not in drawn})
    others: dict = {}
    spread(none, without, others)
    drawn.update({i: f"{year} none" for i, year in others.items()})
    sample = table.loc[list(drawn)].assign(drawn_for=list(drawn.values()))
    sample = sample.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    sample.insert(0, "item", range(1, len(sample) + 1))
    return sample


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "codes", "categories", "vendor-check", "titles", "regate", "gap-list", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--tag", required=True)
        p.add_argument("--root", type=Path, default=ROOT)
        if name in ("build", "regate"):
            p.add_argument("--partial", action="store_true", help="a trial on the finished windows only")
            p.add_argument("--gap", type=Path, help="the list of later answers to add")
            p.add_argument("--master", type=Path, default=MASTER)
            p.add_argument("--delisted", type=Path, default=DELISTED)
            p.add_argument("--filings", type=Path, default=FILINGS)
            p.add_argument("--names", type=Path, default=NAMES)
        if name == "regate":
            p.add_argument("--work", type=Path, help="where the table is built again, then removed")
        if name == "gap-list":
            p.add_argument("--out", type=Path, required=True)
        if name == "compare":
            p.add_argument("--old", required=True)
            p.add_argument("--gap", type=Path, required=True)
            p.add_argument("--scope", type=Path, default=SCOPE)
            p.add_argument("--exclude-tag", action="append", default=[], help="as the old draw had it")
        if name in ("build", "regate", "titles"):
            p.add_argument("--classes", type=Path, default=CLASSES)
        if name == "vendor-check":
            p.add_argument("--allow-network", action="store_true")
            p.add_argument("--scope", type=Path, default=SCOPE)
            p.add_argument("--exclude-tag", action="append", default=[], help="do not draw from its windows")
            p.add_argument("--draw-sha256", help="refuse, before any request, another draw than this")
            p.add_argument("--master", type=Path, default=MASTER)
        if name == "categories":
            p.add_argument("--names", type=Path, default=NAMES)
            p.add_argument("--site-answers", type=Path, default=FILINGS.parent / "_raw/announcements")
    args = parser.parse_args(argv)
    {"build": cmd_build, "codes": cmd_codes, "categories": cmd_categories, "vendor-check": cmd_vendor_check,
     "titles": cmd_titles, "regate": cmd_regate, "gap-list": cmd_gap_list, "compare": cmd_compare}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
