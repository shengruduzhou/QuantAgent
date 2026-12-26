#!/usr/bin/env python3
"""Gate G2b of EVENT_C33: the readings far from a second source are read again in the notice, blind.

  list      which of them a second figure confirms, a spot check of those, and the notices to read in random order; once
            the verdict of gate G2 stands in the text
  rest      the confirmed ones of a kind whose spot check failed, as a second list
  settle    settles the answers, counts once, and writes what the notices say beside the table

The rules are section 6 of docs/research/preregistrations/EVENT_C33_preregistration.md. The answers have the form of gate G2,
and ``pages``, ``sheets`` and ``third`` of u0_notice_reading.py serve here with ``--sample``. The readers are told
nothing but the notices: not that these were picked, and no figure of anybody.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd

from quantagent.data.ashare.earnings_events import READ
from quantagent.data.ashare.notice_corrections import corrected, told
from quantagent.data.manifest import hash_file
from scripts import u0_notice_reading as reading
from scripts.u0_fundamentals_build import load_master, save, stored_notices

SPOT, SPOT_SEED, SPOT_WRONG = 100, 20261227, 1
#: of the rows with a figure at most so many may be wrong, in the whole table and on either side of the day the reader was frozen
WRONG_SHARE, FROZEN_ON = 0.005, pd.Timestamp("2018-10-01")
#: ... companies later delisted and the others may differ by so much, and so many of the notices read may stay unread
GROUPS_APART, UNREAD_SHARE = 0.01, 0.02
FAR = ["document_id", "vendor_value", "reported", "far_from_vendor", "far_from_report"]
CONFIRMED = {"vendor": "the vendor's figure of the same day", "growth": "the printed growth and last year's profit as first published"}


def value_of(rows: pd.DataFrame) -> pd.Series:
    return ((rows["lower"] + rows["upper"]) / 2).fillna(rows["lower"]).fillna(rows["upper"])


def confirmed(rows: pd.DataFrame, reported: pd.DataFrame) -> pd.Series:
    """What confirms a reading: ``vendor``, ``growth``, or nothing.

    The growth is held against last year's profit as first published and known on the day, never as the notice prints it:
    amount, growth and that profit can all be read from the wrong column and fit each other. The slack is the reader's own,
    without its allowance for figures printed in round units.
    """
    vendor = (value_of(rows) - rows["vendor_value"]).abs() <= 0.001 * rows["vendor_value"].abs()
    before = pd.Series([next((float(its.value) for its in reading.year_before(reported, *row)), np.nan)
                        for row in rows[["symbol", "report_period", "ann_date"]].itertuples(index=False)], rows.index, dtype=float)
    grown = np.sort(np.column_stack([before + before.abs() * rows[name].fillna(rows[other])
                                     for name, other in (("growth_lower", "growth_upper"), ("growth_upper", "growth_lower"))]), axis=1)
    have = np.sort(np.column_stack([rows["lower"].fillna(rows["upper"]), rows["upper"].fillna(rows["lower"])]), axis=1)
    fits = (np.abs(grown - have) <= np.maximum(0.012 * before.abs().to_numpy()[:, None], 0.02 * np.abs(grown))).all(axis=1)
    growth = rows["basis"].isin(("amount", "table")).to_numpy() & fits
    return pd.Series(np.where(vendor, "vendor", np.where(growth, "growth", "")), rows.index)


def outlying(args) -> pd.DataFrame:
    """The outliers: rows of the table with the figures they are far from and what confirms them all the same."""
    far = pd.read_parquet(args.table / "outliers_to_check.parquet", columns=FAR)
    rows = pd.read_parquet(args.table / "earnings_notices.parquet").merge(far, on="document_id", validate="one_to_one")
    if len(rows) != len(far):
        raise SystemExit("the list holds documents that are not in the table")
    return rows.assign(confirmed_by=confirmed(rows, pd.read_parquet(args.reported)))


def given_out(args, name: str) -> tuple[Path, Path]:
    """The readers' notices of a list, ``second`` or ``more``, and its key; the name tells a reader nothing."""
    return args.table.with_name(f"{args.table.name}_{name}") / "sample.jsonl", args.table / f"outliers/{name}_key.parquet"


def hand_out(args, name: str, rows: pd.DataFrame) -> None:
    """Writes the notices in random order for the readers, and beside the table which they are."""
    readers, key = given_out(args, name)
    if readers.parent.exists() or key.exists():
        raise SystemExit(f"{readers.parent} or {key} exists: a list is made once")
    rows = rows.sort_values("document_id").sample(frac=1, random_state=SPOT_SEED).reset_index(drop=True)
    texts = stored_notices(args.store, set(rows["document_id"]))
    other = [aid for aid, sha256 in rows[["document_id", "sha256"]].itertuples(index=False) if aid not in texts or texts[aid][1] != sha256 or texts[aid][2] is None]
    if other:
        raise SystemExit(f"the store no longer holds the documents the table was read from: {other[:5]}")
    readers.parent.mkdir()
    with readers.open("w", encoding="utf-8") as file:
        for number, row in enumerate(rows.itertuples(index=False), 1):
            file.write(json.dumps({"number": number, "document_id": row.document_id, "document_url": row.document_url, "symbol": row.symbol,
                                   "ann_date": f"{row.ann_date:%Y-%m-%d}", "title": row.title, "text": texts[row.document_id][2]}, ensure_ascii=False) + "\n")
    save(rows, key, vendor="cninfo+eastmoney", pit_violations=None, warnings=("not_for_the_readers", "holds_later_values_never_a_feature"),
         extra={"readers_file_sha256": hash_file(readers), "seed": SPOT_SEED})
    print(f"{len(rows)} notices to read; sha256 of the readers' file {hash_file(readers)}")


def committed() -> None:
    if reading.uncommitted(reading.TEXT, Path(__file__), Path(reading.__file__)):
        raise SystemExit("the rules or the programs are not committed")


def cmd_list(args) -> None:
    committed()
    verdict = args.table / "reading/result.json"
    if not verdict.exists() or hash_file(verdict) not in reading.TEXT.read_text("utf-8"):
        raise SystemExit("the outliers are opened after the sha256 of gate G2's result stands in the text")
    if not json.loads(verdict.read_text("utf-8"))["passed"]:
        raise SystemExit("gate G2 has not passed: the table is not used, and there is nothing to correct")
    rows = outlying(args)
    sampled = rows["document_id"].isin(pd.read_parquet(args.table / "sample_key.parquet", columns=["document_id"])["document_id"])
    fresh, draw = rows[~sampled], random.Random(SPOT_SEED)
    spot = {name: draw.sample(sorted(its["document_id"]), min(SPOT, len(its))) for name in CONFIRMED for its in [fresh[fresh["confirmed_by"].eq(name)]]}
    drawn = fresh["document_id"].isin([aid for ids in spot.values() for aid in ids])
    print(json.dumps({"outliers": len(rows), "read_for_gate_G2": int(sampled.sum()), "confirmed": {name: int(fresh["confirmed_by"].eq(name).sum()) for name in CONFIRMED},
                      "spot_checks": {name: len(ids) for name, ids in spot.items()}, "by_nothing": int(fresh["confirmed_by"].eq("").sum())}))
    hand_out(args, "second", fresh[fresh["confirmed_by"].eq("") | drawn])


def cmd_rest(args) -> None:
    committed()
    again = args.table / "outliers/spot_checks.json"
    failed = json.loads(again.read_text("utf-8"))["to_read"] if again.exists() else []
    if not failed:
        raise SystemExit("no spot check has failed")
    rows = outlying(args)
    done = pd.concat([pd.read_parquet(path, columns=["document_id"]) for path in (args.table / "sample_key.parquet", given_out(args, "second")[1])])["document_id"]
    hand_out(args, "more", rows[rows["confirmed_by"].isin(failed) & ~rows["document_id"].isin(done)])


def said(row: pd.Series, parts: dict[tuple[str, str], dict], reported: pd.DataFrame) -> dict[str, object]:
    """The five columns of a notice as its readers settled them; a cell nobody can read, or one of several parts, is missing."""
    kind, period = reading.named(row)
    if (kind, period) not in parts:
        results = [key for key in parts if key[0] != "neither" and key[1] != reading.UNCLEAR]
        results = [key for key in results if key[0] == kind] or results
        kind, period = results[0] if len(results) == 1 else ("other" if parts and all(its == "neither" for its, _ in parts) else row["kind"], "")
    part, end = parts.get((kind, period)), pd.Timestamp(period) if period else pd.NaT
    if part is None:
        return {"kind": kind, "report_period": end, "lower": np.nan, "upper": np.nan, "prior_profit": np.nan}
    first = reading.year_before(reported, row["symbol"], end, row["ann_date"]) if period else []
    same_part = (kind, period) == reading.named(row)
    prior = row["prior_profit"] if same_part else np.nan
    if pd.isna(prior) and not same_part or pd.notna(prior) and not reading.among(prior, [*part["priors"], *first]):
        prior = next((float(its.value) for its in [*part["priors"], *first]), np.nan)
    new = {"kind": kind, "report_period": end, "prior_profit": prior}
    for name, bound in zip(("lower", "upper"), reading.bounds(part, prior)):
        kept = same_part and pd.notna(row[name]) and isinstance(bound, reading.Figure) and reading.among(row[name], [bound])
        new[name] = row[name] if kept else np.nan if isinstance(bound, str) else float(bound.value)
    return new


def quotes(paths: list[Path]) -> dict[int, str]:
    """The words of each notice that hold its figures, from the first reader who copied any."""
    words: dict[int, str] = {}
    for path in paths:
        for row in json.loads(path.read_text("utf-8")):
            words.setdefault(row["number"], " / ".join(part.get("quote", "") for part in row["parts"])[:600])
    return words


def judged(rows: pd.DataFrame, paths: list[Path], reported: pd.DataFrame) -> tuple[pd.DataFrame, list[dict], dict]:
    """The rows of one list with what is wrong in each, the corrections, and how often the readers were apart."""
    settled, agreement = reading.settled_answers(paths, len(rows))
    words, faults, changes = quotes(paths), [], []
    for number, (_, row) in enumerate(rows.iterrows(), 1):
        why = reading.fault(row, settled[number], reading.year_before(reported, row["symbol"], row["report_period"], row["ann_date"]))
        faults.append(why)
        if why:
            changes += [{"document_id": row["document_id"], "item": item, "old": told(row[item]), "new": told(new), "quote": words[number]}
                        for item, new in said(row, settled[number], reported).items() if told(row[item]) != told(new)]
    return rows.assign(fault=faults), changes, agreement


def share(wrong: int, of: int) -> float:
    return round(wrong / of, 6) if of else float("nan")


def verdict(table: pd.DataFrame, looked: pd.DataFrame, gone: set[str]) -> dict:
    """The gate's figures: ``looked`` holds every outlier that was read, with its ``fault``; ``here``: read for this gate."""
    wrong, read_here = looked[looked["fault"].notna()], int(looked["here"].sum())
    read = table[table["quality_status"].isin(READ)]
    groups = {"all": lambda f: f["symbol"].notna(), "before_2018_10": lambda f: f["ann_date"] < FROZEN_ON, "from_2018_10": lambda f: f["ann_date"] >= FROZEN_ON,
              "later_delisted": lambda f: f["symbol"].isin(gone), "listed": lambda f: ~f["symbol"].isin(gone)}
    shares = {name: {"wrong": int(of(wrong).sum()), "read": int(of(read).sum()), "share": share(int(of(wrong).sum()), int(of(read).sum()))} for name, of in groups.items()}
    unread = int((wrong["here"] & wrong["fault"].str.contains("cannot be read|no two readers")).sum())
    checks = {"wrong_at_most_0.5%": all(shares[name]["share"] <= WRONG_SHARE for name in ("all", "before_2018_10", "from_2018_10")),
              "delisted_and_listed_within_1_point": abs(shares["later_delisted"]["share"] - shares["listed"]["share"]) <= GROUPS_APART,
              "unread_at_most_2%": unread <= UNREAD_SHARE * read_here}
    picked = np.select([wrong["far_from_vendor"] & wrong["far_from_report"], wrong["far_from_vendor"]], ["both", "vendor only"], "later report only")
    return {"passed": all(checks.values()), "checks": checks, "shares": shares, "unread": unread, "read_one_by_one": read_here,
            "corrected_by_year": {str(year): int(n) for year, n in wrong.groupby(wrong["ann_date"].dt.year).size().items()},
            "corrected_by_reason_to_look": {str(name): int(n) for name, n in pd.Series(picked).value_counts().items()}}


def towards(looked: pd.DataFrame, after: pd.DataFrame) -> dict[str, int]:
    """Whether the corrected figures lie nearer to the later report or farther from it: the bias of looking only at outliers."""
    wrong = looked[looked["fault"].notna()]
    new = value_of(after.set_index("document_id").loc[wrong["document_id"]]).to_numpy()
    was, now = (value_of(wrong) - wrong["reported"]).abs().to_numpy(), np.abs(new - wrong["reported"].to_numpy())
    known = np.isfinite(was) & np.isfinite(now)
    return {"nearer": int((known & (now < was)).sum()), "farther": int((known & (now > was)).sum()), "the_same": int((known & (now == was)).sum()),
            "now_missing": int(np.isnan(new).sum()), "no_later_report": int((np.isnan(wrong["reported"].to_numpy()) & ~np.isnan(new)).sum())}


def cmd_settle(args) -> None:
    out = args.table / "outliers"
    if (out / "result.json").exists():
        raise SystemExit(f"{out / 'result.json'} exists: the outliers are counted once")
    committed()
    lists = {"second": args.answers[:3], **({"more": args.answers[3:]} if len(args.answers) > 3 else {})}
    given = {name: reading.named_answers(paths) for name, paths in {"sample": args.sample_answers, **lists}.items()}
    if given["sample"] != json.loads((args.table / "reading/result.json").read_text("utf-8"))["answers_sha256"]:
        raise SystemExit("--sample-answers are not those gate G2 was judged by")
    for name in lists:
        readers, key = given_out(args, name)
        ids = [row["document_id"] for row in reading.sample(readers)]
        if (json.loads(key.with_suffix(".manifest.json").read_text("utf-8"))["extra"]["readers_file_sha256"] != hash_file(readers)
                or pd.read_parquet(key, columns=["document_id"])["document_id"].tolist() != ids):
            raise SystemExit(f"{readers} is not the list that was handed out")
    reported = pd.read_parquet(args.reported)
    looked, changes, agreement = [], [], {}
    for name, paths in lists.items():
        rows, found, agreement[name] = judged(pd.read_parquet(given_out(args, name)[1]), paths, reported)
        looked.append(rows)
        changes += [change | {"answers": name} for change in found]
    spot = {name: int(looked[0].loc[looked[0]["confirmed_by"].eq(name), "fault"].notna().sum()) for name in CONFIRMED}
    failed = [name for name, wrong in spot.items() if wrong > SPOT_WRONG]
    (out / "spot_checks.json").write_text(json.dumps({"wrong": spot, "to_read": failed}), "utf-8")
    if failed and len(lists) == 1:
        print(json.dumps({"spot_checks_wrong": spot}))
        print(f"the confirmed ones have to be read too: {', '.join(CONFIRMED[name] for name in failed)}; make their list with `rest`")
        raise SystemExit(5)
    # the verdict of gate G2 stands for the outliers that were in its sample; what it found wrong is corrected as well
    sample, found, _ = judged(pd.read_parquet(args.table / "sample_key.parquet").reset_index(drop=True), args.sample_answers, reported)
    changes += [change | {"answers": "sample"} for change in found]
    far = pd.read_parquet(args.table / "outliers_to_check.parquet", columns=FAR)
    looked = pd.concat([*(rows.assign(here=True) for rows in looked), sample.merge(far, on="document_id").assign(here=False)], ignore_index=True)
    if looked["document_id"].duplicated().any():
        raise SystemExit("a notice was read for two lists")
    table = pd.read_parquet(args.table / "earnings_notices.parquet")
    master = load_master()
    result = verdict(table, looked, set(master.loc[master["delisting_date"].notna(), "symbol"]))
    corrections = pd.DataFrame(changes, columns=["document_id", "item", "old", "new", "quote", "answers"])
    corrections["answers_sha256"] = corrections["answers"].map({name: ";".join(shas.values()) for name, shas in given.items()})
    corrections = corrections.merge(table[["document_id", "symbol", "ann_date", "available_at", "document_url", "retrieved_at"]], on="document_id", validate="many_to_one")
    after = corrected(table, corrections)
    result |= {"corrected_notices": int(corrections["document_id"].nunique()), "corrected_cells": len(corrections), "towards_the_later_report": towards(looked, after),
               "first_or_revision_changed": int((after[["is_first", "is_revision"]].to_numpy() != table[["is_first", "is_revision"]].to_numpy()).any(axis=1).sum()),
               "spot_checks_wrong": spot, "readers": agreement, "answers_sha256": given, "program_sha256": hash_file(Path(__file__))}
    save(corrections, out / "corrections.parquet", vendor="cninfo", pit_violations=None, warnings=("which_rows_were_read_again_depends_on_later_reports",),
         extra={"table_sha256": hash_file(args.table / "earnings_notices.parquet"), "answers_sha256": given})
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    raise SystemExit(0 if result["passed"] else 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["list", "rest", "settle"])
    parser.add_argument("--answers", type=Path, nargs="+", default=[], help="settle: of the three readers of the list, then of those of the rest")
    parser.add_argument("--sample-answers", type=Path, nargs=3, help="settle: the three answers gate G2 was judged by")
    parser.add_argument("--table", type=Path, default=reading.TABLE)
    parser.add_argument("--reported", type=Path, default=reading.REPORTED)
    parser.add_argument("--store", type=Path, default=reading.RAW / "notices_all.sqlite")
    args = parser.parse_args()
    if args.command == "settle" and (len(args.answers) not in (3, 6) or not args.sample_answers):
        parser.error("settle: --answers of three or six files and --sample-answers")
    {"list": cmd_list, "rest": cmd_rest, "settle": cmd_settle}[args.command](args)


if __name__ == "__main__":
    main()
