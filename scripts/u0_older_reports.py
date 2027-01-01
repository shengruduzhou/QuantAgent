"""The periodic reports of 2009-12-31 to 2013-09-30, read with the reader of the later ones.

  list    the first publication of every report, and its corrected versions, from the announcement index of ``fund_c33.TABLES``,
          which begins in 2007; nothing is asked of cninfo for it
  fetch   their texts, into a store of their own; keeps clear of the morning job, stops at a refusal, goes on where it stopped
  read    the five figures of every document: first publications, their broken figures, and apart from them the corrected versions, which nobody checks
  cross   what was not read and why, and the readings against each other: last year's columns, the quarters of a year, jumps
  draw    the documents to check (revision A5 of ENG_FV33), once, into configs/; to be committed before ``sheet``
  sheet   what two readers read blind, and apart from it the key
  judge   their answers; writes the sheet of the third reader, or of the 400 further controls, when the rules want one, else the verdict on every year

The stores and tables of the later reports are read, never written. Output: ``runtime/data/u0/fundamentals/older_v1/``.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from collections.abc import Iterable
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare import disclosures, filing_store
from quantagent.data.ashare.http import HOST_MIN_INTERVAL
from quantagent.data.ashare.slow_characteristics import quarter_number
from quantagent.factors.company_items import _shares_then
from quantagent.research import older_reports_check as check
from quantagent.research.company_fields_gates import with_rests
from scripts import u0_fundamentals_build as build

FIRST, LAST = pd.Timestamp("2009-12-31"), pd.Timestamp("2013-09-30")
STORE, FOLDER = "_raw/filings_older.sqlite", "older_v1"
#: the list, fixed on 2026-12-27 before its texts were asked for: 35,641 first publications and 2,582 corrected versions of every company
#: with A shares in Shanghai or Shenzhen at the time. All of it is read; it neither grows nor shrinks
LISTED = 38_223, "83a3de7a233a49086f2fcc3ea3f6e0c45c536da04b2f2d5beea722fd723c88fb"
SAMPLE, SAMPLE_SHA256 = build.CONFIGS / "fundamentals_older_sample.csv", "6911c11fea4d2c46f861c73e247a9c3baa985627db51a3d96146d63da620a337"      # set and committed with the draw, before any comparison; the .json beside it says by which reader
#: what reads a document; the draw writes down its commit
READER = ("filing_values", "broken_figures", "filing_store", "disclosures")
TRIAL = 50                                       # documents read on 2026-12-27 before the rules of the check were written: ``fetch --trial 50``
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


def documents(root: Path) -> argparse.Namespace:
    """What ``build.read_documents`` wants to know, with the store of the older reports in the place of the other one."""
    store = root / FOLDER / "documents/_raw/filings.sqlite"
    if not store.exists():
        store.parent.mkdir(parents=True, exist_ok=True)
        store.symlink_to(root / STORE)
    return argparse.Namespace(root=root / FOLDER / "documents", version=root / build.VERSION, workers=2)


def missing(root: Path, f: pd.DataFrame) -> set[str]:
    db = filing_store.open_store(root / STORE)
    try:
        return set(f["announcementId"]) - filing_store.stored_ids(db)
    finally:
        db.close()


def reader() -> dict:
    """sha256 of the files that read a document, and the commit that changed one of them last."""
    folder = Path(disclosures.__file__).parent
    paths = [*(folder / f"{name}.py" for name in READER), Path(build.__file__)]
    commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", *map(str, paths)], cwd=folder, capture_output=True, text=True, check=True).stdout.strip()
    return {"reader_commit": commit, "reader_sha256": {p.name: build.hash_file(p) for p in paths}}


def cmd_read(args) -> None:
    out, f, code = args.root / FOLDER, fixed_list(args.root), build.code_state() | reader()
    lacking = missing(args.root, f)
    if len(lacking) != args.missing:
        raise SystemExit(f"{len(lacking)} documents are not stored; run fetch again, or say --missing {len(lacking)}")
    if (out / "readings.parquet").exists():
        raise SystemExit(f"refusing to overwrite {out / 'readings.parquet'}")
    where, none = documents(args.root), build.load_corrections().iloc[:0]
    for name, rows in (("readings", f[~f["corrected_version"]]), ("readings_of_corrected_versions", f[f["corrected_version"]])):
        found, others = build.read_documents(where, rows, none)
        if name != "readings":
            found["quality_status"] = "NOT_CHECKED"
        build.save(found, out / f"{name}.parquet", vendor="cninfo", pit_violations=int((found["available_at"] <= found["ann_date"]).sum()), raw=(out / "reports.parquet",),
                   warnings=("not_checked_not_for_any_item",) if name != "readings" else (),
                   extra={**code, "documents_listed": len(rows), "not_stored": len(lacking & set(rows["announcementId"])), "documents_of_another_company": others,
                          "field_present_share": found[list(build.FIELDS)].notna().mean().round(5).to_dict(), "quality": found["quality_status"].value_counts().to_dict()})
    save_rests(args, code)


def save_rests(args, code: dict) -> None:
    """The figures broken over a line end, as ``build.cmd_rests`` finds them in the later reports."""
    out = args.root / FOLDER
    read = pd.read_parquet(out / "readings.parquet").astype({"announcementId": str}).set_index("announcementId")
    found = pd.DataFrame([{"announcementId": a, "field": f, **cell} for a, cells in build.read_rests(args.root / STORE, read["report_type"].to_dict(), 2)
                          for f, cell in cells.items()], columns=["announcementId", "field", "printed", "value", "how"])
    about = read.loc[found["announcementId"]]
    found = found.assign(**{c: about[c].to_numpy() for c in ("symbol", "report_period", "ann_date", "available_at", "retrieved_at", "document_url")})
    found = found[found["printed"].eq([about[f].iloc[i] for i, f in enumerate(found["field"])])].astype({"printed": float, "value": float})
    found = found.assign(source="cninfo", source_endpoint="static finalpage document", quality_status=np.where(found["value"].notna(), "OK", "LEFT"))
    build.save(found, out / "rests.parquet", vendor="cninfo", pit_violations=int((found["available_at"] <= found["ann_date"]).sum()), raw=(out / "readings.parquet",),
               extra={**code, "by_kind": found["how"].value_counts().to_dict()})


def why_unread(cells: dict, has_text: bool, others: bool) -> dict[str, str]:
    """{figure: reason} of the figures of one document that the program did not read."""
    out = {}
    for field in build.FIELDS:
        cell = cells.get(field)
        if others or cell is None or cell["blind"] is None:
            out[field] = "report of another company" if others else "no text in the document" if not has_text else "no row with the name" if cell is None else \
                "one figure or none in the row" if len(cell["values"]) < 2 else "columns not certain"
    return out


def last_year(cells: dict, field: str, period: pd.Timestamp, known: dict) -> bool | None:
    """Whether another column of the row prints what the company first reported a year before (balances of a quarter: at the end of last year); None when unknown."""
    balance = field in ("total_assets", "equity_parent")
    before = known.get(pd.Timestamp(period.year - 1, 12, 31) if balance else period - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0), {}).get(field)
    cell = cells.get(field)
    if before is None or np.isnan(before) or cell is None or cell["blind"] is None or len(cell["values"]) < 2:
        return None
    return any(build.filing_values.matches(before, v, cell["unit"], d) for v, d in zip(cell["values"], cell["decimals"]))


def cross_checks(readings: pd.DataFrame, parsed: Iterable[tuple[str, dict, bool]]) -> dict:
    """``parsed``: (announcement, cells, has a text). Nothing of the vendor is used."""
    f = readings.assign(announcementId=readings["announcementId"].astype(str), year=readings["report_period"].dt.year)
    known = {s: g.set_index("report_period")[list(build.FIELDS)].to_dict("index") for s, g in f.groupby("symbol")}
    about, unread, printed = f.set_index("announcementId"), [], []
    for a, cells, has_text in parsed:
        r = about.loc[a]
        unread += [(r["year"], r["report_type"], r["symbol"][-2:], field, why) for field, why in why_unread(cells, has_text, r["quality_status"] == "OTHER_COMPANY").items()]
        printed += [(r["year"], field, same) for field in build.FIELDS if (same := last_year(cells, field, r["report_period"], known[r["symbol"]])) is not None]
    unread = pd.DataFrame(unread, columns=["year", "type", "exchange", "field", "why"])
    printed = pd.DataFrame(printed, columns=["year", "field", "same"])
    f = f.sort_values(["symbol", "report_period"])
    prior = f.groupby("symbol")[["report_period", "total_assets", "equity_parent", "revenue"]].shift()
    next_quarter = (quarter_number(f["report_period"]) - quarter_number(prior["report_period"].fillna(pd.Timestamp(1990, 3, 31)))).eq(1)
    ratio = {c: (f[c] / prior[c])[next_quarter] for c in ("total_assets", "equity_parent")}
    falls = next_quarter & f["report_period"].dt.month.ne(3) & (f["revenue"] < prior["revenue"])      # the year to date of sales grows with every quarter
    pairs = next_quarter & f["report_period"].dt.month.ne(3) & f["revenue"].notna() & prior["revenue"].notna()
    jumps = pd.concat([f.loc[r.index[(r > 3) | (r < 1 / 3)], ["announcementId", "symbol", "report_period"]].assign(what=c, ratio=r[(r > 3) | (r < 1 / 3)]) for c, r in ratio.items()]
                      + [f.loc[falls, ["announcementId", "symbol", "report_period"]].assign(what="revenue of the year to date falls", ratio=(f["revenue"] / prior["revenue"])[falls])])

    def table(g) -> dict:
        return {str(k): (v if isinstance(v, int) else round(float(v), 5)) for k, v in g.items()}

    return {"documents": table(f.groupby("year").size()), "read_share": {field: table(f.groupby("year")[field].agg(lambda x: x.notna().mean())) for field in build.FIELDS},
            "read_share_by_type": {f"{y} {k}": round(float(g[list(build.FIELDS)].notna().to_numpy().mean()), 5) for (y, k), g in f.groupby(["year", "report_type"])},
            "unread_largest_groups": [[*map(str, k), int(n)] for k, n in unread.groupby(["why", "field", "type", "exchange"]).size().sort_values(ascending=False).head(40).items()],
            "unread_by_year_and_reason": {str(y): {str(k): int(n) for k, n in g["why"].value_counts().items()} for y, g in unread.groupby("year")},
            "last_year_printed_again": {str(field): {str(y): [round(float(x.mean()), 5), len(x)] for y, x in g.groupby("year")["same"]} for field, g in printed.groupby("field")},
            "sales_year_to_date_fall": [int(falls.sum()), int(pairs.sum())], "balances_more_than_three_times": {c: [int(((r > 3) | (r < 1 / 3)).sum()), int(r.notna().sum())] for c, r in ratio.items()},
            "jumps": jumps.astype(str).to_dict("records")}


def cmd_cross(args) -> None:
    folder, code = args.root / FOLDER, build.code_state() | reader()
    target = folder / "cross.json"
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    readings = with_rests(pd.read_parquet(folder / "readings.parquet"), pd.read_parquet(folder / "rests.parquet"))
    kinds = dict(zip(readings["announcementId"].astype(str), readings["report_type"]))
    parsed = ((a, cells, bool(cells) or bool(filing_store.stored_texts(args.root / STORE, [a]).get(a, "").strip())) for a, _, cells, *_ in filing_store.reparse(args.root / STORE, kinds, 2))
    result = cross_checks(readings, parsed)
    target.write_text(json.dumps({**code, "readings_sha256": build.hash_file(folder / "readings.parquet"), **result}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "jumps"}, ensure_ascii=False, indent=1))


def seen_before(root: Path, f: pd.DataFrame) -> set[str]:
    """Documents that were read before the check: those the reader was made with, the sample of the first audit, and the trial."""
    audit = root / "vintage_audit"
    developed = {str(r["id"]) for r in json.loads((audit / "dev_ids.json").read_text(encoding="utf-8"))}
    return developed | set(pd.read_parquet(audit / "sample.parquet")["announcementId"].astype(str)) | set(f.sample(TRIAL, random_state=1)["announcementId"])


def never_used(root: Path, f: pd.DataFrame, reader_commit: str) -> dict:
    """That nobody made the reader with a document of the population: no other store of ours has the text of one, and the reader is older than this store."""
    others = [p for p in sorted(root.glob("**/filings*.sqlite")) if not p.samefile(root / STORE)]
    listed, seen, found = set(f["announcementId"]), seen_before(root, f), {}
    for path in others:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        found[str(path.relative_to(root))] = sorted(({str(a) for (a,) in db.execute("SELECT announcement_id FROM filings")} & listed) - seen)
        db.close()
    db = sqlite3.connect(f"file:{root / STORE}?mode=ro", uri=True)
    first, = db.execute("SELECT min(retrieved_at) FROM filings").fetchone()
    db.close()
    changed = subprocess.run(["git", "log", "-1", "--format=%cI", reader_commit], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    if any(found.values()) or pd.Timestamp(changed) >= pd.Timestamp(first):
        raise SystemExit(f"documents of the list were read before: {found}; the reader is of {changed}, the first text of {first}")
    return {"other_stores_with_a_text_of_the_population": {name: len(x) for name, x in found.items()}, "reader_last_changed": changed, "first_older_text": first}


def drawn(root: Path) -> tuple[pd.DataFrame, np.random.Generator]:
    """The sample, and the generator as the draw leaves it."""
    f, rng = fixed_list(root), np.random.default_rng(check.SEED)
    everyone = check.population(f, build.load_master().set_index("symbol")["delisting_date"], seen_before(root, f))
    assets = pd.read_parquet(root / build.VERSION / "vendor_balance_latest_vintage.parquet", columns=["symbol", "report_period", "total_assets"])
    return check.draw(everyone, assets.set_index(["symbol", "report_period"])["total_assets"], rng), rng


def cmd_draw(args) -> None:
    code, lacking = build.code_state() | reader(), missing(args.root, fixed_list(args.root))
    if len(lacking) != args.missing:
        raise SystemExit(f"{len(lacking)} documents are not stored; run fetch again, or say --missing {len(lacking)}")
    if SAMPLE.exists():
        raise SystemExit("the sample is drawn once")
    code |= never_used(args.root, fixed_list(args.root), code["reader_commit"])
    sample, _ = drawn(args.root)
    sample.to_csv(SAMPLE, index=False)
    about = json.dumps({"documents": len(sample), "sha256": build.hash_file(SAMPLE), "not_stored": sorted(lacking & set(sample["announcementId"])), **code}, indent=1)
    SAMPLE.with_suffix(".json").write_text(about + "\n", encoding="utf-8")
    print(about)
    print(sample.groupby(["year", "report_type", "chosen", "delisted"]).size().unstack([2, 3], fill_value=0))


def vendor_figures(root: Path) -> pd.DataFrame:
    tables = (("income", ["revenue", "total_revenue", "net_profit_parent"]), ("balance", ["total_assets", "equity_parent"]), ("cashflow", ["operating_cash_flow"]))
    return pd.concat([pd.read_parquet(root / build.VERSION / f"vendor_{name}_latest_vintage.parquet", columns=["symbol", "report_period", *columns])
                      .drop_duplicates(["symbol", "report_period"]).set_index(["symbol", "report_period"]) for name, columns in tables], axis=1)


def cmd_sheet(args) -> None:
    code, folder, out = build.code_state() | reader(), args.root / FOLDER, args.root / FOLDER / "check"
    if out.exists():
        raise SystemExit(f"refusing to write into {out}")
    if build.hash_file(SAMPLE) != SAMPLE_SHA256:
        raise SystemExit("the sample is not the committed one")
    reader_then = json.loads(SAMPLE.with_suffix(".json").read_text(encoding="utf-8"))["reader_sha256"]
    for name in ("readings", "rests"):
        if json.loads((folder / f"{name}.manifest.json").read_text(encoding="utf-8"))["extra"]["reader_sha256"] != reader_then or code["reader_sha256"] != reader_then:
            raise SystemExit(f"{name} and the draw are not of the same reader")
    sample, rng = drawn(args.root)
    if sample.to_csv(index=False) != SAMPLE.read_text(encoding="utf-8"):
        raise SystemExit("the draw does not give the sample again")
    readings = with_rests(pd.read_parquet(folder / "readings.parquet"), pd.read_parquet(folder / "rests.parquet"))
    texts = filing_store.stored_texts(args.root / STORE, sample["announcementId"])
    db = sqlite3.connect(f"file:{args.root / STORE}?mode=ro", uri=True)
    pages = dict(db.execute("SELECT announcement_id, pages FROM filings").fetchall())
    db.close()
    found = check.figures(sample, readings, vendor_figures(args.root), {a: (bool(t.strip()), t.count("\f") + 1 >= pages[a]) for a, t in texts.items()})
    key, more = check.to_read(found, SAMPLE_SHA256, rng)
    for name, frame in (("figures", found), ("key", key), ("more", more)):
        (out / "key").mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out / "key" / f"{name}.parquet", index=False)
    write_sheet(out, "sheet", key, texts)
    (out / "for_readers/rules.txt").write_text(check.RULES, encoding="utf-8")
    asked = key[~key["control"]]
    about = {**code, "sample_sha256": SAMPLE_SHA256, "sheet_sha256": build.hash_file(out / "for_readers/sheet.csv"), "rows": len(key), "controls": int(key["control"].sum()),
             "share_counts": int(asked["field"].eq(check.SHARES).sum()), "not_equal_to_the_vendor": int((asked["ours"].notna()).sum()),
             "not_read_by_the_program": int((asked["ours"].isna() & asked["field"].ne(check.SHARES)).sum()), "without_a_text": int((~found["text"]).sum()),
             **{f"{name}_sha256": build.hash_file(out / "key" / f"{name}.parquet") for name in ("figures", "key", "more")}}
    (out / "key/about.json").write_text(json.dumps(about, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(about, ensure_ascii=False, indent=1))


def write_sheet(out: Path, name: str, key: pd.DataFrame, texts: dict[str, str]) -> Path:
    rows, path, n = check.for_readers(key).reset_index(drop=True), out / f"for_readers/{name}.csv", 1
    while path.exists():                         # another one after a reader was replaced
        if pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig").equals(rows):
            raise SystemExit(f"{path} is there already: give its answers")
        n += 1
        path = out / f"for_readers/{name}_{n}.csv"
    (path.parent / "texts").mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False, encoding="utf-8-sig")
    for a in key["announcementId"].unique():
        (path.parent / "texts" / f"{a}.txt").write_text(texts[a], encoding="utf-8")
    return path


def reading(out: Path, sheet: str, place: int, path: Path, of: pd.DataFrame, between: list[str], voids: list[dict]) -> tuple[dict, str]:
    """(the answers of one reader, what he still has to do). They stand from the first time they are given: another file in his place only after it was void;
    that of the third reader stands as long as the two (``between``) that he decides between. Rows that are not in the form he writes again once, in the file
    ``<name>.again.csv`` beside his answers."""
    given = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    answers, malformed = check.answers(of, given)
    register, digest, void = out / "answers.json", build.hash_file(path), {v["sha256"] for v in voids}
    known = json.loads(register.read_text(encoding="utf-8")) if register.exists() else []
    stands = [k for k in known if (k["sheet"], k["place"], k["between"]) == (sheet, place, between) and k["sha256"] not in void]
    if any(k["sha256"] != digest for k in stands):
        raise SystemExit(f"reader {place} of {sheet}.csv has answered already: {stands[0]['sha256']}")
    if not stands:
        stands = [{"sheet": sheet, "place": place, "sha256": digest, "between": between, "written_again": None, "rows_written_again": len(malformed), "still_not_in_the_form": 0}]
        known += stands
    todo, again = "", path.with_suffix(".again.csv")
    if malformed and not again.exists():
        form = out / f"for_readers/again_{sheet}_{place}_{digest[:8]}.csv"
        check.for_readers(of[of["row_id"].isin(malformed)]).to_csv(form, index=False, encoding="utf-8-sig")
        lines = [n for n, i in enumerate(given["row_id"], 2) if i in set(malformed)]
        todo = f"reader {place} of {sheet}.csv: the lines {lines} are not in the form; the same reader writes them again, once: {form}, his answers as {again}"
    elif malformed:
        answers, still = check.answers(of, given, pd.read_csv(again, dtype=str, keep_default_na=False, encoding="utf-8-sig"))
        if stands[0]["written_again"] not in (None, build.hash_file(again)):
            raise SystemExit(f"reader {place} of {sheet}.csv has written these rows again already: {stands[0]['written_again']}")
        stands[0] |= {"written_again": build.hash_file(again), "still_not_in_the_form": len(still)}
    register.write_text(json.dumps(known, indent=1), encoding="utf-8")
    return answers, todo


def cmd_judge(args) -> None:
    """``--answers`` first reader, second reader; ``--third``, ``--more`` first, second and (when asked for) third reader of the further controls."""
    code, out = build.code_state(), args.root / FOLDER / "check"
    about = json.loads((out / "key/about.json").read_text(encoding="utf-8"))
    paths = {name: out / "key" / f"{name}.parquet" for name in ("figures", "key", "more")}
    if any(build.hash_file(p) != about[f"{n}_sha256"] for n, p in paths.items()) or build.hash_file(out / "for_readers/sheet.csv") != about["sheet_sha256"] or about["sample_sha256"] != SAMPLE_SHA256:
        raise SystemExit("the key or the sheet is not the one that was written with the committed sample")
    files = [*args.answers, *([args.third] if args.third else []), *(args.more or [])]
    digests = {str(p): build.hash_file(p) for p in files}
    if len(args.answers) != 2 or len(set(digests.values())) != len(files):
        raise SystemExit("two readers, and a file of its own for every reading")
    voids = json.loads((out / "void.json").read_text(encoding="utf-8")) if (out / "void.json").exists() else []
    if used := {v["sha256"] for v in voids} & set(digests.values()):
        raise SystemExit(f"the answers {sorted(used)} are void")
    found, key, more = map(pd.read_parquet, paths.values())

    def two_readers(paths: list[Path], of: pd.DataFrame, sheet: str) -> tuple[dict, dict]:
        read = [reading(out, sheet, n, p, of, [], voids) for n, p in enumerate(paths, 1)]
        if todo := [x for _, x in read if x]:
            raise SystemExit("\n".join(todo))
        return read[0][0], read[1][0]

    def third_reader(of: pd.DataFrame, both: tuple[dict, dict], between: list[Path], path: Path | None, sheet: str, name: str) -> dict:
        ask = of[of["row_id"].isin(check.disputed(of, *both))]
        if not len(ask):
            return {}
        if path is None:
            written = write_sheet(out, name, ask, filing_store.stored_texts(args.root / STORE, ask["announcementId"]))
            raise SystemExit(f"the two readers differ in {len(ask)} rows: {written} is for a third")
        answers, todo = reading(out, sheet, 3, path, ask, [digests[str(p)] for p in between], voids)
        if todo:
            raise SystemExit(todo)
        return answers

    readers = two_readers(args.answers, key, "sheet")
    if bool(args.more) != (out / "for_readers/more_sheet.csv").exists():
        raise SystemExit("the further controls are read when, and as soon as, their sheet is there: --more")
    third = third_reader(key, readers, args.answers, args.third, "sheet", "third_sheet")
    others = None
    if args.more:
        both = two_readers(args.more[:2], more, "more_sheet")
        others = more, both, third_reader(more, both, args.more[:2], args.more[2] if len(args.more) > 2 else None, "more_sheet", "more_third_sheet")
    shares = pd.read_parquet(build.DATA / "pit/share_capital/share_capital.parquet")
    of = fixed_list(args.root).set_index("announcementId").loc[found.loc[found["year"].eq(2011) & found["report_type"].eq("annual"), "announcementId"].unique()]
    none = pd.DataFrame({"symbol": pd.Series(dtype=str), "trade_date": pd.Series(dtype="datetime64[ns]"), "ca_share_ratio": pd.Series(dtype=float)})
    then = pd.Series(_shares_then(shares, none, of["symbol"], of["report_period"].to_numpy(), of["available_at"].to_numpy()), of.index)
    result = check.judge(found, key, readers, third, then, others)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if result["status"] == "400 MORE CONTROLS":
        write_sheet(out, "more_sheet", more, filing_store.stored_texts(args.root / STORE, more["announcementId"]))
    if result["status"] == "READ AGAIN":
        of = args.answers if result["void_sheet"] == "sheet" else args.more
        voids += [{"place": n + 1, "sheet": result["void_sheet"], "sha256": digests[str(of[n])]} for n, void in enumerate(result["void_readers"]) if void]
        (out / "void.json").write_text(json.dumps(voids, indent=1), encoding="utf-8")
        if max(sum(v["place"] == n for v in voids) for n in (1, 2)) > check.REPLACED:
            result = check.not_finished(result)
    if result["status"] in ("JUDGED", "NOT FINISHED"):
        target = out / "judgement.json"
        if target.exists():
            raise SystemExit(f"refusing to overwrite {target}")
        target.write_text(json.dumps({**code, **about, "answers_sha256": digests, "answers": json.loads((out / "answers.json").read_text(encoding="utf-8")), "void_answers": voids, **result}, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("list", "fetch", "read", "cross", "draw", "sheet", "judge"))
    parser.add_argument("--root", type=Path, default=build.DEFAULT_ROOT)
    parser.add_argument("--trial", type=int, help="fetch: only that many, drawn at random")
    parser.add_argument("--missing", type=int, default=0, help="read, draw: so many documents could not be had, after repeated tries")
    parser.add_argument("--answers", type=Path, nargs=2, help="judge: the filled sheets of the two readers")
    parser.add_argument("--third", type=Path, help="judge: that of the third reader")
    parser.add_argument("--more", type=Path, nargs="+", help="judge: the two, or three, filled sheets of the further controls")
    args = parser.parse_args()
    args.threads, args.workers, args.stop_at = 6, 2, time(5, 45)          # the pace is kept however many wait for an answer
    {"list": cmd_list, "fetch": cmd_fetch, "read": cmd_read, "cross": cmd_cross, "draw": cmd_draw, "sheet": cmd_sheet, "judge": cmd_judge}[args.command](args)


if __name__ == "__main__":
    main()
