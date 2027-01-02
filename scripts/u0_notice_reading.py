#!/usr/bin/env python3
"""Gate G2 of EVENT_C33: 300 profit notices read blind, and what the frozen reader made of them.

  pages     with --allow-network, the original of every notice of the sample, and its text with the columns kept apart
  sheets    the readers' sample in files of a few dozen notices, with the rules beside them
  third     the notices on which the two readers differ, and twenty others among them, for a third reader
  judge     settles every cell from the three answers, then opens the program's readings and counts, once

The rules are section 6 of docs/research/preregistrations/EVENT_C33_preregistration.md. Only ``judge`` opens the
program's readings, and only for answers whose sha256 stand in the committed text. An answer file is a JSON list with
every notice once, in the form that RULES describe.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import unicodedata

import pandas as pd
import pypdf

from quantagent.data.ashare import cninfo_door, filing_store
from quantagent.data.ashare.earnings_events import READ
from quantagent.data.ashare.fetch_window import JST, HostRefused, paused_reason, record_refusal, refusal
from quantagent.data.manifest import hash_file

ROOT = Path(__file__).resolve().parents[1]
TEXT = ROOT / "docs/research/preregistrations/EVENT_C33_preregistration.md"
RUNTIME = Path("/home/shanhefu/QuantAgent/runtime/data/u0")
SAMPLE = RUNTIME / "earnings_events/v1_for_readers/sample.jsonl"
TABLE = RUNTIME / "earnings_events/v1"
RAW = RUNTIME / "fundamentals/_raw"
REPORTED = RUNTIME / "fundamentals/v6_20261226a/first_reported_values.parquet"
SIZE, UNDISPUTED, SEED = 300, 20, 20270107

ABSENT, UNCLEAR = "原文没有", "读不准"
KINDS = ("preview", "flash", "neither")
CELLS = ("lower", "upper", "change_lower", "change_upper")
UNITS = {"元": 1, "千元": 10**3, "万元": 10**4, "百万元": 10**6, "亿元": 10**8, "%": 1}
PRINTED = re.compile(r"(-?)(\d[\d,]*)(\.\d+)?(元|千元|万元|百万元|亿元|%)")
#: at most so many wrong, by the number of notices the program says it has read: with a fixed 6 a poor reader that
#: leaves many out would pass
LIMITS = ((294, 6), (261, 5), (227, 4), (192, 3), (156, 2))

RULES = f"""What to copy from each notice

You see the title, the date and the text of notices of Chinese listed companies, as extracted from the PDF. A label, a
number or a word may be broken over two or more lines: join its parts. If the text is empty or garbled, or the columns of
a table cannot be told apart, open the notice itself: pdf/<number>.txt, its text with the columns kept apart, and
pdf/<number>.pdf.

Return one JSON list with every notice once: its number and its parts, a list. A notice can hold several parts: several periods, or a flash
result (业绩快报) together with a preview (业绩预告). Copy every part separately. A notice that announces no result has one
part: kind neither, period_end empty, {ABSENT} in every other cell, change_of none. Each part has these cells:

kind          preview: the company estimates a result (业绩预告, 预计, 预增, 预亏 ...); flash: 业绩快报, preliminary figures of a
              period that is over; neither: no result of the company itself. A notice that only tells the result of a
              subsidiary is neither. A correction keeps the kind of what it corrects: 业绩快报修正公告 is flash,
              业绩预告修正公告 is preview.
period_end    the last day of the period that begins on January 1, written like 2019-06-30 (半年度 = 06-30, 前三季度 =
              09-30). Never the single second, third or fourth quarter; the first quarter is a period of its own (03-31).
lower, upper  net profit attributable to the shareholders of the listed company (归属于上市公司股东的净利润), as printed and
              with its unit: 3,000万元. By size, a loss is negative: 亏损3,000万元至5,000万元 is lower -5,000万元, upper
              -3,000万元; 亏损超过5,000万元 is upper -5,000万元 and lower {ABSENT}; 盈利不低于3,000万元 is lower 3,000万元 and
              upper {ABSENT}. One figure, or 约: the same in both. A figure printed in several places: the finest one.
              A corrected notice (修正): the corrected figures, not the ones announced before. If only 净利润 is printed,
              take it and say so in the note. Not to be copied: profit after non-recurring items (扣除非经常性损益) alone,
              the figure of a single quarter alone, and what the profit would be without some item.
change_lower, change_upper
              only where the part prints NO amount: the printed change against the same period of the year before, with
              % or a unit; a rise is positive, a fall negative; 为上年同期的130% is 30%. By size, as above. If a change in
              yuan and one in % are printed, the one in yuan. 增长2倍 is 200%, 持平 is 0%. Where the profit itself is
              printed: {ABSENT} in both.
change_of     only then: profit or loss, whichever the notice says rises or falls (亏损减少30% is loss, -30%); else none.
prior         the same profit for the same period of the year before, as the notice itself prints it; before the
              restatement if it prints one before and one after it (调整前). A loss is negative here too.
prior_adjusted
              that profit after the restatement (调整后), only if both are printed; else {ABSENT}.
quote         the words of the notice that hold the figures.

A figure is digits, with or without commas and decimals, and its unit (元, 千元, 万元, 百万元, 亿元 or %), a minus sign before
it if it is negative and no plus sign: 3000万 is 3000万元. An empty cell does not exist: write {ABSENT} if the notice does
not print the figure, {UNCLEAR} if it does but you cannot read it with certainty (for period_end too). These two are not
the same. Never guess, compute nothing, use nothing but the notice.
"""


@dataclass(frozen=True)
class Figure:
    value: Decimal
    #: half a unit of the last digit it was printed with, at least 1 yuan
    half: Decimal
    unit: str


def figure(cell: str) -> Figure | str:
    """A figure as printed, with the precision it was printed in; or the reader's word that there is none or no telling."""
    text = unicodedata.normalize("NFKC", cell).replace("−", "-").replace(" ", "")
    if text in (ABSENT, UNCLEAR):
        return text
    found = PRINTED.fullmatch(text)
    if not found:
        raise SystemExit(f"neither a figure with its unit nor {ABSENT} nor {UNCLEAR}: {cell!r}")
    sign, whole, decimals, unit = found.groups()
    value = Decimal(whole.replace(",", "") + (decimals or "")) * UNITS[unit]
    half = Decimal(UNITS[unit]) / 2 / 10 ** len((decimals or ".")[1:])
    return Figure(-value if sign else value, half if unit == "%" else max(half, Decimal(1)), "%" if unit == "%" else "元")


def same(one: Figure | str, other: Figure | str) -> bool:
    """Two readings of a cell agree: both say the notice has no such figure, or the figures are one at two precisions."""
    if isinstance(one, str) or isinstance(other, str):
        return one == other == ABSENT
    return one.unit == other.unit and abs(one.value - other.value) <= max(one.half, other.half)


def finer(one: Figure | str, other: Figure | str) -> Figure | str:
    return one if isinstance(one, str) or one.half <= other.half else other


def parts_of(row: dict) -> dict[tuple[str, str], dict]:
    """What one reader copied from a notice, by part. A part that is given twice keeps only what both say."""
    parts: dict[tuple[str, str], dict] = {}
    if not row["parts"]:
        raise SystemExit(f"notice {row['number']}: no part; a notice without a result has one part of the kind neither")
    for part in row["parts"]:
        dated = part["kind"] == "neither" or part["period_end"] == UNCLEAR or (re.fullmatch(r"\d{4}-\d\d-\d\d", part["period_end"]) and pd.notna(pd.to_datetime(part["period_end"], errors="coerce")))
        if part["kind"] not in KINDS or part["change_of"] not in ("profit", "loss", "none") or not dated:
            raise SystemExit(f"notice {row['number']}: {part['kind']!r}, {part['period_end']!r}, {part['change_of']!r}")
        key = (part["kind"], "" if part["kind"] == "neither" else part["period_end"])
        priors = [figure(part[name]) for name in ("prior", "prior_adjusted")]
        cells = {**{name: figure(part[name]) for name in CELLS}, "change_of": part["change_of"],
                 "priors": [one for one in priors if one != ABSENT]}
        parts[key] = settle_part(parts[key], cells, None) if key in parts else cells
    return parts


def only_change(part: dict) -> bool:
    """No amount is printed, so the change is what counts."""
    return part["lower"] == part["upper"] == ABSENT


def alike(one: dict, other: dict) -> bool:
    """Two readings of a part agree in every cell that counts."""
    names = CELLS if only_change(one) and only_change(other) else CELLS[:2]
    known = all(any(same(prior, its) for its in there) for here, there in ((one["priors"], other["priors"]), (other["priors"], one["priors"])) for prior in here)
    return known and all(same(one[name], other[name]) for name in names) and (len(names) == 2 or one["change_of"] == other["change_of"])


def settle_part(one: dict, other: dict, third: dict | None) -> dict:
    """The value two of the readers have, cell by cell; a cell in which no two agree cannot be read."""
    pairs = [(one, other)] + ([(one, third), (other, third)] if third else [])
    settled: dict = {name: next((finer(a[name], b[name]) for a, b in pairs if same(a[name], b[name])), UNCLEAR) for name in CELLS}
    settled["change_of"] = next((a["change_of"] for a, b in pairs if a["change_of"] == b["change_of"]), UNCLEAR)
    settled["priors"] = [finer(prior, its) for a, b in pairs for prior in a["priors"] for its in b["priors"] if same(prior, its)]
    return settled


def settle(one: dict, other: dict, third: dict | None) -> dict[tuple[str, str], dict]:
    """The parts of a notice that two of the readers have."""
    settled = {}
    for key in {**one, **other}:
        having = [parts[key] for parts in (one, other, third) if parts and key in parts]
        if len(having) > 1:
            settled[key] = settle_part(*having[:2], having[2] if len(having) > 2 else None)
    return settled


def disputed(one: dict, other: dict) -> bool:
    return one.keys() != other.keys() or not all(alike(one[key], other[key]) for key in one)


def bounds(part: dict, prior: float | None) -> tuple[Figure | str, Figure | str]:
    """The printed bounds; without a printed amount those that follow from the printed change and last year's profit."""
    if not only_change(part):
        return part["lower"], part["upper"]
    low, high = part["change_lower"], part["change_upper"]
    if low == high == ABSENT or pd.isna(prior):
        return ABSENT, ABSENT
    if part["change_of"] not in ("profit", "loss"):
        return UNCLEAR, UNCLEAR
    was, loss = Decimal(str(prior)), part["change_of"] == "loss"

    def moved(change: Figure | str) -> Figure | str:
        if isinstance(change, str):
            return change
        by = change.value if change.unit == "元" else (was if loss else abs(was)) * change.value / 100
        value = was - by if loss and change.unit == "元" else was + by
        return Figure(value, max(abs(value) / 10_000, Decimal(1)), "元")

    return (moved(high), moved(low)) if loss else (moved(low), moved(high))  # the larger the loss, the lower the profit


def among(value: float, figures: list[Figure]) -> bool:
    return any(its.unit == "元" and abs(Decimal(str(value)) - its.value) <= its.half for its in figures)


def named(row: pd.Series) -> tuple[str, str]:
    """What the program takes a notice for, in the readers' words: its kind and its period."""
    kind = "neither" if row["kind"] == "other" else row["kind"]
    return kind, "" if kind == "neither" or pd.isna(row["report_period"]) else f"{row['report_period']:%Y-%m-%d}"


def fault(row: pd.Series, parts: dict[tuple[str, str], dict], reported: list[Figure]) -> str | None:
    """What is wrong with the program's reading of one notice, or None. ``reported``: last year's profit as first published."""
    read, (kind, period) = row["quality_status"] in READ, named(row)
    if not parts:
        return "no two readers agree on what it is" if read else None
    if kind not in {its for its, _ in parts}:
        return "kind"
    if (kind, period) not in parts:
        # a program that says it could not tell the period has not told a wrong one; nor is one wrong that nobody can read
        known = [end for its, end in parts if its == kind and end != UNCLEAR]
        return "period" if read or (known and row["quality_status"] != "NO_PERIOD") else None
    if not read:
        return None
    part, prior = parts[kind, period], row["prior_profit"]
    for name, told in zip(("lower", "upper"), bounds(part, prior)):
        if told == UNCLEAR:
            return f"{name}: the notice cannot be read with certainty"
        if told == ABSENT:
            if pd.notna(row[name]):
                return f"{name}: the notice prints none"
        elif pd.isna(row[name]) or not among(row[name], [told]):
            return name
    return "prior_profit" if pd.notna(prior) and not among(prior, [*part["priors"], *reported]) else None


def uncommitted(*paths: Path) -> str:
    return subprocess.run(["git", "status", "--porcelain", "--", *map(str, paths)], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def answers(path: Path) -> dict[int, dict]:
    rows = json.loads(path.read_text("utf-8"))
    numbers = sorted(row["number"] for row in rows)
    if len(set(numbers)) != len(numbers):
        raise SystemExit(f"{path.name} holds a notice twice")
    return {row["number"]: parts_of(row) for row in rows}


def sample(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def both(paths: list[Path], size: int) -> tuple[dict[int, dict], dict[int, dict]]:
    """The two readers' answers, each with every one of the ``size`` notices."""
    one, other = (answers(path) for path in paths)
    if not one.keys() == other.keys() == set(range(1, size + 1)):
        raise SystemExit(f"each of the two readers answers all {size} notices")
    return one, other


def settled_answers(paths: list[Path], size: int) -> tuple[dict[int, dict], dict[str, int]]:
    """What two of the three readers have, notice by notice, and how often they were apart."""
    (one, other), third = both(paths[:2], size), answers(paths[2])
    apart = {number for number in one if disputed(one[number], other[number])}
    if not apart <= third.keys() <= one.keys():
        raise SystemExit(f"the third reader has not read {sorted(apart - third.keys())}, or something else: {sorted(third.keys() - one.keys())}")
    settled = {number: settle(one[number], other[number], third[number] if number in apart else None) for number in one}
    return settled, {"notices_apart": len(apart), "undisputed_read_by_the_third": len(third.keys() - apart),
                     "third_reader_differs_on_undisputed": sum(disputed(settled[number], third[number]) for number in third.keys() - apart)}


def named_answers(paths: list[Path]) -> dict[str, str]:
    """The sha256 of three different answers; each has to stand in the text before anything is counted."""
    text, given = TEXT.read_text("utf-8"), {path.name: hash_file(path) for path in paths}
    unnamed = [name for name, sha256 in given.items() if sha256 not in text]
    if len(set(given.values())) != 3 or len(paths) != 3 or unnamed:
        raise SystemExit(f"three different answers whose sha256 stand in {TEXT.name}; missing there: {unnamed}")
    return given


def write_sheets(notices: list[dict], folder: Path, each: int) -> None:
    folder.mkdir(parents=True)
    (folder / "README.txt").write_text(RULES, "utf-8")
    for n, start in enumerate(range(0, len(notices), each), 1):
        (folder / f"part_{n:02d}.txt").write_text("\n".join(
            f"##### {row['number']} | {row['symbol']} | {row['ann_date']} | {row['title']} | {row['document_url']}\n{row['text']}\n"
            for row in notices[start:start + each]), "utf-8")
    print(json.dumps([[row["number"] for row in notices[start:start + each]] for start in range(0, len(notices), each)]))


def cmd_sheets(args) -> None:
    write_sheets(sample(args.sample), args.out, args.each)


def cmd_third(args) -> None:
    notices = {row["number"]: row for row in sample(args.sample)}
    one, other = both(args.answers, len(notices))
    apart = [number for number in one if disputed(one[number], other[number])]
    draw = random.Random(SEED)
    wanted = [*apart, *draw.sample(sorted(set(one) - set(apart)), min(UNDISPUTED, len(one) - len(apart)))]
    draw.shuffle(wanted)
    write_sheets([notices[number] for number in wanted], args.out, args.each)
    print(f"the two readers differ on {len(apart)} of {len(one)} notices")


def cmd_pages(args) -> None:
    """The originals, checked against the documents the program read; nothing of what it read in them is opened."""
    if not args.allow_network:
        raise SystemExit("--allow-network")
    args.out.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(f"file:{args.store}?mode=ro", uri=True) as store:
        for row in sample(args.sample):
            path = args.out / f"{row['number']}.pdf"
            if path.exists():
                continue
            if (known := refusal(args.refused)) or (known := paused_reason(datetime.now(JST))):
                raise SystemExit(f"no downloads now: {known}")
            sha256, = store.execute("SELECT sha256 FROM filings WHERE announcement_id = ?", (row["document_id"],)).fetchone()
            try:
                content = filing_store._download(row["document_url"])
            except HostRefused as exc:
                record_refusal(args.refused, str(exc))
                raise SystemExit(f"the host refused: {exc}") from exc
            except cninfo_door.NotNow as exc:
                raise SystemExit(f"no downloads now: {exc}") from exc
            if hashlib.sha256(content).hexdigest() != sha256:
                raise SystemExit(f"notice {row['number']} is no longer the document the program read")
            path.with_suffix(".txt").write_text(columns_apart(content), "utf-8")
            path.write_bytes(content)


def columns_apart(content: bytes) -> str:
    """The text of a notice with its tables laid out as printed; the plain text where that fails."""
    if not content[:5].lstrip().startswith(b"%PDF"):
        return filing_store.extract(content, "annual")[0]
    pages = pypdf.PdfReader(io.BytesIO(content)).pages[:filing_store.LEADING_PAGES]
    try:
        return "\n\f".join(page.extract_text(extraction_mode="layout") for page in pages)
    except Exception as exc:  # noqa: BLE001 - whatever a font does to the layout, the reader still gets the words
        return f"(columns not kept apart: {type(exc).__name__})\n" + "\n\f".join(page.extract_text() for page in pages)


def cmd_judge(args) -> None:
    """Everything that can go wrong with the answers is asked before the key is opened: after it nothing may change."""
    out, key_file = args.table / "reading/result.json", args.table / "sample_key.parquet"
    if out.exists():
        raise SystemExit(f"{out} exists: the sample is counted once")
    if uncommitted(TEXT, Path(__file__)):
        raise SystemExit("the rules or this program are not committed")
    given = named_answers(args.answers)
    drawn = json.loads(key_file.with_suffix(".manifest.json").read_text("utf-8"))["extra"]
    if drawn["readers_file_sha256"] != hash_file(args.sample):
        raise SystemExit("the readers' notices are not the sample that was drawn")
    settled, agreement = settled_answers(args.answers, SIZE)
    reported = pd.read_parquet(args.reported, columns=["symbol", "report_period", "available_at", "net_profit_parent"])
    passed_over = pd.read_parquet(args.table / "earnings_notices.parquet", columns=["ann_date", "quality_status"])
    key = pd.read_parquet(key_file).reset_index(drop=True)  # its n-th row is the n-th notice of the sheets
    if [str(name) for name in key["document_id"]] != [str(row["document_id"]) for row in sample(args.sample)]:
        raise SystemExit("the key and the readers' notices are not one sample")
    result = count(key, settled, reported)
    result |= {**agreement, "answers_sha256": given,
               "called_no_result_and_not_sampled": int((passed_over["quality_status"].eq("NOT_A_RESULT") & (passed_over["ann_date"] >= drawn["from"])).sum()),
               "program_sha256": hash_file(Path(__file__)), "sample_key_sha256": hash_file(key_file)}
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps({name: value for name, value in result.items() if name != "wrong"}, ensure_ascii=False, indent=1))
    raise SystemExit(0 if result["passed"] else 4)


def year_before(reported: pd.DataFrame, symbol: str, period: pd.Timestamp, day: pd.Timestamp) -> list[Figure]:
    """The profit of the same period one year earlier as first published, if it was known on ``day``."""
    its = reported[reported["symbol"].eq(symbol) & reported["report_period"].eq(period - pd.DateOffset(years=1)) & reported["available_at"].le(day)]
    its = its.dropna(subset=["net_profit_parent"]).sort_values("available_at", kind="stable")["net_profit_parent"]
    return [Figure(Decimal(str(its.iloc[0])), Decimal(1), "元")] if len(its) else []


def count(key: pd.DataFrame, settled: dict[int, dict], reported: pd.DataFrame) -> dict:
    """The gate: how many notices the program got wrong, each at most once, against what is allowed for as many as it read."""
    wrong, printed, other_parts, only_reported, no_prior = {}, 0, 0, 0, 0
    for number, (_, row) in enumerate(key.iterrows(), 1):
        parts, first = settled[number], year_before(reported, row["symbol"], row["report_period"], row["ann_date"])
        if why := fault(row, parts, first):
            wrong[number] = {"document_id": str(row["document_id"]), "why": why, "status": row["quality_status"]}
        own = parts.get(named(row))
        if own:
            other_parts += sum(kind != "neither" for kind, _ in parts) - (named(row)[0] != "neither")
        if row["quality_status"] not in READ:
            printed += any(isinstance(part[name], Figure) for part in parts.values() for name in CELLS)
        elif own and own["priors"]:
            no_prior += pd.isna(row["prior_profit"])
            only_reported += pd.notna(row["prior_profit"]) and not among(row["prior_profit"], own["priors"]) and among(row["prior_profit"], first)
    read = int(key["quality_status"].isin(READ).sum())
    allowed = next((most for least, most in LIMITS if read >= least), None)
    return {"passed": allowed is not None and len(wrong) <= allowed, "notices": len(key), "read": read, "allowed": allowed,
            "wrong_count": len(wrong), "wrong_among_read": sum(entry["status"] in READ for entry in wrong.values()), "wrong": wrong,
            "status": {str(name): int(n) for name, n in key["quality_status"].value_counts().items()},
            "not_read_though_printed": int(printed), "parts_not_taken": int(other_parts),
            "prior_only_as_first_reported": int(only_reported), "prior_left_empty_though_printed": int(no_prior)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["pages", "sheets", "third", "judge"])
    parser.add_argument("--answers", type=Path, nargs="+", default=[], help="third: of the two readers; judge: of all three, in this order")
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--reported", type=Path, default=REPORTED)
    parser.add_argument("--store", type=Path, default=RAW / "notices_all.sqlite", help="pages: where the documents' sha256 stand")
    parser.add_argument("--refused", type=Path, default=RAW / "HOST_REFUSED.json")
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--out", type=Path, help="pages, sheets, third: the folder to write")
    parser.add_argument("--each", type=int, default=30, help="notices per file")
    args = parser.parse_args()
    if args.command != "judge" and args.out is None:
        parser.error("--out")
    {"pages": cmd_pages, "sheets": cmd_sheets, "third": cmd_third, "judge": cmd_judge}[args.command](args)


if __name__ == "__main__":
    main()
