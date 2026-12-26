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
from scipy.stats import binomtest

from quantagent.data.ashare import notice_corrections
from quantagent.data.ashare.earnings_events import READ
from quantagent.data.ashare.notice_corrections import corrected, told
from quantagent.data.manifest import hash_file
from scripts import u0_notice_reading as reading
from scripts.u0_fundamentals_build import load_master, save, stored_notices

#: what decides about a figure; its sha256 stands in the text with those of the lists
PROGRAMS = tuple(Path(module) for module in (__file__, reading.__file__, notice_corrections.__file__))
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


def hand_out(args, name: str, rows: pd.DataFrame, **extra) -> None:
    """Writes the notices in random order for the readers, and beside the table which they are; prints what the text has to name."""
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
         extra={"readers_file_sha256": hash_file(readers), "seed": SPOT_SEED, **extra})
    print(f"{len(rows)} notices to read; for the text:", json.dumps({path.name: hash_file(path) for path in (readers, key, *PROGRAMS)}, indent=1), sep="\n")


def committed(*named: Path) -> None:
    """The rules and the programs are committed, and the text holds the sha256 of every ``named`` file."""
    if reading.uncommitted(reading.TEXT, *PROGRAMS):
        raise SystemExit("the rules or the programs are not committed")
    if missing := [path.name for path in named if hash_file(path) not in reading.TEXT.read_text("utf-8")]:
        raise SystemExit(f"the text does not hold the sha256 of {missing}")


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
    counts = {"outliers": len(rows), "read_for_gate_G2": int(sampled.sum()), "confirmed": {name: int(fresh["confirmed_by"].eq(name).sum()) for name in CONFIRMED},
              "spot_checks": {name: len(ids) for name, ids in spot.items()}, "by_nothing": int(fresh["confirmed_by"].eq("").sum())}
    print(json.dumps(counts))
    hand_out(args, "second", fresh[fresh["confirmed_by"].eq("") | drawn], counts=counts)


def cmd_rest(args) -> None:
    committed()
    again = args.table / "outliers/spot_checks.json"
    failed = json.loads(again.read_text("utf-8"))["to_read"] if again.exists() else []
    if not failed:
        raise SystemExit("no spot check has failed")
    rows = outlying(args)
    done = pd.concat([pd.read_parquet(path, columns=["document_id"]) for path in (args.table / "sample_key.parquet", given_out(args, "second")[1])])["document_id"]
    hand_out(args, "more", rows[rows["confirmed_by"].isin(failed) & ~rows["document_id"].isin(done)])


def left_open(paths: list[Path], settled: dict[int, dict]) -> set[int]:
    """The notices in which two or more readers each have a part that no other has: any of them may be the program's."""
    told_by = [reading.answers(path) for path in paths]
    return {number for number, parts in settled.items() if sum(bool(its.get(number, {}).keys() - parts.keys()) for its in told_by) > 1}


def meant(row: pd.Series, parts: dict[tuple[str, str], dict], open_part: bool) -> tuple[str, str]:
    """Which part of a notice its row holds: the program's own, else the only result there is of that kind, or at all.

    ``("other", "")``: the notice announces no result. ``(kind, "")``: nobody can say, which is so as well where a part's
    period cannot be read or ``open_part``: the only one left would then be another part's figures.
    """
    if (own := reading.named(row)) in parts:
        return own
    if not open_part and all(period != reading.UNCLEAR for _, period in parts):
        if parts and all(kind == "neither" for kind, _ in parts):
            return "other", ""
        results = [key for key in parts if key[0] != "neither"]
        results = [key for key in results if key[0] == own[0]] or results
        if len(results) == 1:
            return results[0]
    return row["kind"], ""


def unread(row: pd.Series, parts: dict[tuple[str, str], dict], open_part: bool) -> bool:
    """Whether nobody can say what the row should hold, whatever else is wrong with it."""
    kind, period = meant(row, parts, open_part)
    part = parts.get((kind, period))
    return kind != "other" if part is None else reading.UNCLEAR in reading.bounds(part, row["prior_profit"])


def said(row: pd.Series, parts: dict[tuple[str, str], dict], open_part: bool, reported: pd.DataFrame) -> dict[str, object]:
    """The five columns of a notice as its readers settled them; a cell nobody can read, or one of several parts, is missing."""
    kind, period = meant(row, parts, open_part)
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
            words.setdefault(row["number"], " / ".join(part.get("quote") or "" for part in row["parts"])[:600])
    return words


def judged(rows: pd.DataFrame, settled: dict[int, dict], open_ones: set[int], words: dict[int, str], reported: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """The rows of one list with what is wrong in each, and the corrections."""
    faults, dim, changes = [], [], []
    for number, (_, row) in enumerate(rows.iterrows(), 1):
        why = reading.fault(row, settled[number], reading.year_before(reported, row["symbol"], row["report_period"], row["ann_date"]))
        faults.append(why)
        dim.append(why is not None and unread(row, settled[number], number in open_ones))
        if why:
            changes += [{"document_id": row["document_id"], "item": item, "old": told(row[item]), "new": told(new), "quote": words[number]}
                        for item, new in said(row, settled[number], number in open_ones, reported).items() if told(row[item]) != told(new)]
    return rows.assign(fault=faults, unread=dim), changes


def firsts_lost(table: pd.DataFrame, corrections: pd.DataFrame) -> int:
    """How many other notices are no longer the first on their period because a row that lost its own may have been about it."""
    blank = corrections.loc[corrections["item"].eq("report_period") & corrections["new"].eq(""), "document_id"]
    after = corrected(table, corrections[corrections["document_id"].isin(blank)])
    return int((table["is_first"].to_numpy() & ~after["is_first"].to_numpy() & ~table["document_id"].isin(blank).to_numpy()).sum())


def share(wrong: int, of: int) -> float:
    return round(wrong / of, 6) if of else float("nan")


def outside(others: pd.DataFrame) -> dict:
    """How often the rows that are no outliers were wrong, by the ones gate G2 happened to draw; reported, never judged."""
    wrong = int(others["fault"].notna().sum())
    interval = binomtest(wrong, len(others)).proportion_ci(0.95, "exact") if len(others) else (0.0, 1.0)
    return {"read": len(others), "wrong": wrong, "share_95%": [round(float(end), 5) for end in interval]}


def verdict(table: pd.DataFrame, looked: pd.DataFrame, gone: set[str]) -> dict:
    """The gate's figures: ``looked`` holds every outlier that was read, with its ``fault``; ``here``: read for this gate."""
    wrong, read_here = looked[looked["fault"].notna()], int(looked["here"].sum())
    read = table[table["quality_status"].isin(READ)]
    groups = {"all": lambda f: f["symbol"].notna(), "before_2018_10": lambda f: f["ann_date"] < FROZEN_ON, "from_2018_10": lambda f: f["ann_date"] >= FROZEN_ON,
              "later_delisted": lambda f: f["symbol"].isin(gone), "listed": lambda f: ~f["symbol"].isin(gone)}
    shares = {name: {"wrong": int(of(wrong).sum()), "read": int(of(read).sum()), "share": share(int(of(wrong).sum()), int(of(read).sum()))} for name, of in groups.items()}
    dim = wrong[wrong["here"] & wrong["unread"]]
    checks = {"wrong_at_most_0.5%": all(shares[name]["share"] <= WRONG_SHARE for name in ("all", "before_2018_10", "from_2018_10")),
              "delisted_and_listed_within_1_point": abs(shares["later_delisted"]["share"] - shares["listed"]["share"]) <= GROUPS_APART,
              "unread_at_most_2%": len(dim) <= UNREAD_SHARE * read_here}
    picked = np.select([wrong["far_from_vendor"] & wrong["far_from_report"], wrong["far_from_vendor"]], ["both", "vendor only"], "later report only")
    return {"passed": all(checks.values()), "checks": checks, "shares": shares, "unread": len(dim), "read_one_by_one": read_here,
            "unread_by_what_confirmed_them": {name or "nothing": int(n) for name, n in dim["confirmed_by"].value_counts().items()},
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
    out, table_file, key_file = args.table / "outliers", args.table / "earnings_notices.parquet", args.table / "sample_key.parquet"
    if (out / "result.json").exists():
        raise SystemExit(f"{out / 'result.json'} exists: the outliers are counted once")
    lists = {"second": args.answers[:3], **({"more": args.answers[3:]} if len(args.answers) > 3 else {})}
    committed(*PROGRAMS, *(path for name in lists for path in given_out(args, name)))
    answers = {"sample": args.sample_answers, **lists}
    given = {name: reading.named_answers(paths) for name, paths in answers.items()}
    if given["sample"] != json.loads((args.table / "reading/result.json").read_text("utf-8"))["answers_sha256"]:
        raise SystemExit("--sample-answers are not those gate G2 was judged by")
    # every answer is read, and refused if it is out of form, before anything it is compared with is opened
    ids = {name: [row["document_id"] for row in reading.sample(given_out(args, name)[0])] for name in lists}
    settled = {name: reading.settled_answers(paths, len(ids[name]) if name in ids else reading.SIZE) for name, paths in answers.items()}
    words = {name: quotes(paths) for name, paths in answers.items()}
    open_ones = {name: left_open(paths, settled[name][0]) for name, paths in answers.items()}
    keys = {name: pd.read_parquet(given_out(args, name)[1]) for name in lists}
    if wrong := [name for name, key in keys.items() if key["document_id"].tolist() != ids[name]]:
        raise SystemExit(f"the key is not that of the list handed out: {wrong}")
    reported, looked, changes = pd.read_parquet(args.reported), {}, []
    for name, rows in {**keys, "sample": pd.read_parquet(key_file).reset_index(drop=True)}.items():
        looked[name], found = judged(rows, settled[name][0], open_ones[name], words[name], reported)
        changes += [change | {"answers": name} for change in found]
    counts = json.loads(given_out(args, "second")[1].with_suffix(".manifest.json").read_text("utf-8"))["extra"]["counts"]
    spot = {name: int(looked["second"].loc[looked["second"]["confirmed_by"].eq(name), "fault"].notna().sum()) for name in CONFIRMED}
    to_read = [name for name, wrong in spot.items() if wrong > SPOT_WRONG and counts["confirmed"][name] > counts["spot_checks"][name]]
    if to_read and "more" not in lists:
        (out / "spot_checks.json").write_text(json.dumps({"wrong": spot, "to_read": to_read}), "utf-8")
        print(json.dumps({"spot_checks_wrong": spot}))
        print(f"the confirmed ones have to be read too: {', '.join(CONFIRMED[name] for name in to_read)}; make their list with `rest`")
        raise SystemExit(5)
    # the verdict of gate G2 stands for the outliers that were in its sample; what it found wrong is corrected as well
    far, sample = pd.read_parquet(args.table / "outliers_to_check.parquet", columns=FAR), looked.pop("sample")
    others = sample[~sample["document_id"].isin(far["document_id"]) & sample["quality_status"].isin(READ)]
    looked = pd.concat([*(rows.assign(here=True) for rows in looked.values()), sample.merge(far, on="document_id").assign(here=False)], ignore_index=True)
    if looked["document_id"].duplicated().any():
        raise SystemExit("a notice was read for two lists")
    table, master = pd.read_parquet(table_file), load_master()
    result = verdict(table, looked, set(master.loc[master["delisting_date"].notna(), "symbol"]))
    corrections = pd.DataFrame(changes, columns=["document_id", "item", "old", "new", "quote", "answers"])
    corrections["answers_sha256"] = corrections["answers"].map({name: ";".join(shas.values()) for name, shas in given.items()})
    corrections = corrections.merge(table[["document_id", "symbol", "ann_date", "available_at", "document_url", "retrieved_at"]], on="document_id", validate="many_to_one")
    after = corrected(table, corrections)
    result |= {"corrected_notices": int(corrections["document_id"].nunique()), "corrected_cells": len(corrections), "towards_the_later_report": towards(looked, after),
               "first_or_revision_changed": int((after[["is_first", "is_revision"]].to_numpy() != table[["is_first", "is_revision"]].to_numpy()).any(axis=1).sum()),
               "firsts_lost_to_a_row_without_period": firsts_lost(table, corrections), "counts": counts, "sampled_for_G2_and_no_outlier": outside(others),
               "spot_checks_wrong": spot, "readers": {name: agreement for name, (_, agreement) in settled.items()}, "answers_sha256": given}
    save(corrections, out / "corrections.parquet", vendor="cninfo", pit_violations=None, warnings=("which_rows_were_read_again_depends_on_later_reports",),
         extra={"table_sha256": hash_file(table_file), "answers_sha256": given})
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
