"""The ten largest shareholders of every company in every first periodic report, read from the stored texts.

  build          holders.parquet and summary.parquet with the gates that need no other source, to <root>/top_holders_<tag>/
  second-source  a random sample against Eastmoney's lists of holders (asks for them only with --allow-network)
  sheet          60 random reports for readers who do not see the table, and the program's answers in another folder;
                 with --against: 20 whose first list differs from that version and 20 with a pledge or freeze near the top
  read           compares what two readers (--answers) and the third (--arbiter) read with the table (gate 5); --sheet-of
                 takes the sheet of an earlier version, whose readers did not see any table either
  differences    every row that differs from an earlier version (--against), by cause

``holders.parquet`` has one row per report, list (``all``: the ten largest holders, ``free``: the ten largest holders of
freely tradable shares) and rank; ``summary.parquet`` one row per first report. Nothing is overwritten, and no price
or return is read anywhere. ``build --rehearse N`` reads N random reports into ``--out`` and proves nothing.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sqlite3
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.u0_fundamentals_build as base
from quantagent.data.ashare import holder_classes, holder_pages, top_holders
from quantagent.data.ashare.datacenter import ENDPOINT, MAX_PAGE_BYTES
from quantagent.data.ashare.holder_classes import CLASSES, HONG_KONG, classify, fold_name, settle_classes
from quantagent.data.ashare.http import HOST_MIN_INTERVAL, HttpClient, utc_now
from quantagent.data.ashare.top_holders import LISTS, Reading, name_key, plain, read_top_holders, without_short_name
from quantagent.data.manifest import hash_file

#: at most this many processes read texts, so that a study on the same machine is not disturbed
WORKERS = 3
KINDS = tuple(CLASSES)

# ---- gates and their limits: written after two random samples of 10,000 reports and before the first full build; they
# are never lowered afterwards
#: G2  complete first lists among companies listed at the period end: of all reports, and of every year x type. The
#: samples have 0.973 overall; annual summaries 0.929 to 0.969, because some tables lie past the stored pages; the other
#: cells 0.938 to 0.994. Every cell under 0.95 is listed with its reasons.
MIN_COMPLETE, MIN_COMPLETE_CELL, MIN_COMPLETE_ANNUAL_CELL = 0.96, 0.93, 0.92
#: G2  complete second lists, first and third quarters only (the summaries of the other reports print none): 0.932 to 0.992
MIN_COMPLETE_FREE_CELL = 0.92
#: G3  shares of the rows or reports that must pass each arithmetic check; the last two compare with other numbers:
#: the second list of the same report (samples 0.989, 0.991) and the register of share capital (0.990, 0.988)
#: v5 added two and wrote them down before its build: a holder may stand once in a complete list, and a holder of the second
#: list with more shares than the tenth of the first must stand in the first (v4: 0.9992 and 0.9989)
ARITHMETIC = {"percent_agrees_with_shares": 1.0, "ten_percent_at_most_100": 1.0, "states_within_the_holding": 0.998,
              "no_holder_twice_in_a_complete_list": 1.0, "no_holder_twice_under_a_garbled_name": 1.0, "no_larger_holder_only_in_the_second_list": 0.998,
              "in_descending_order": 0.99, "holding_less_restricted_is_the_free_holding": 0.98, "total_near_the_registered_shares": 0.97}
#: v6, written down before its build: a state above the holding stays in the table as printed, so no mark excuses it any more and
#: a share of the rows with a number of a state may have one (v5: 301 of 246,000); and no two neighbours of a complete list with the
#: same shares and percentage may have names of which one is a piece of the other (v5: at least three lists)
#: G4  against the second source: rows with equal shares, percentage and name (names only of rows with name_sure).
#: 200 reports of a sample had 1.000, 1.000 and 0.989; 0.998 and 0.997 in the second list
SECOND_SOURCE = {"reports_the_vendor_has": 0.9, "all_shares_equal": 0.995, "all_percent_equal": 0.99, "all_names_equal": 0.98,
                 "free_shares_equal": 0.99, "free_names_equal": 0.98}
MIN_SAMPLE = 500        # with fewer reports the second source has not been asked
#: G5  60 reports x 10 rows read by people who do not see the table: wrong rows allowed
MAX_WRONG_NUMBERS, MAX_WRONG_NAMES, MAX_WRONG_STATES = 2, 6, 6
MAX_UNREADABLE = 12     # rows that the third reader cannot read either: with more of them the reading has not been done
#: G6  the history columns rebuilt from what was public by these days
CUTS = ("2016-08-31", "2019-04-26", "2021-10-29", "2024-04-30")
#: G7  how much more often a first list may be missing in a group than among the other companies (share of reports; samples: up to 0.026)
MAX_MISSING_GAP = 0.04

SAMPLE_SEED, SAMPLE_REPORTS = 20261226, 2000
SHEET_SEED, SHEET_REPORTS = 20261228, 60
#: the sheet drawn against an earlier version: so many reports of each of its two groups, and the limits for its rows
#: (v5's sheet had the seed 20261229; none of its reports is drawn again)
SECOND_SHEET_SEED, SECOND_SHEET_REPORTS = 20261230, 20
SECOND_MAX_WRONG = {"numbers": 1, "names": 4, "states": 4}
#: G8  the largest changes between two reports, read by an auditor in the printed lines: so many of each kind, and how many of
#: them may be faults of the table and not of the company's holders
LARGEST, MAX_FAULTS, LARGEST_YEARS, LARGEST_SEED = 30, 3, (2016, 2025), 20270104
LARGEST_PUBLISHED = "2025-08-31"
INSTITUTIONS = ("mutual_fund", "social_security", "insurer", "foreign_institution")
VENDOR = {"all": "RPT_F10_EH_HOLDERS", "free": "RPT_F10_EH_FREEHOLDERS"}
VENDOR_RATIO = {"all": "HOLD_NUM_RATIO", "free": "FREE_HOLDNUM_RATIO"}


# ------------------------------------------------------------------ reading

def read_report(text: str, cut: bool, fetched: list | None) -> tuple[dict[str, Reading], str]:
    """(both lists, where they were read): the stored text, then with the pages of the same file fetched again.

    ``cut`` says that the stored text ends before the document does.
    """
    read, source = read_top_holders(text), "stored"
    if fetched and read["all"].quality != "complete":
        more = read_top_holders("\n\f".join([text, *(t for t, _ in fetched)]))
        rows = lambda r: sum(x.shares is not None for x in r.rows)  # noqa: E731
        if (more["all"].quality == "complete", rows(more["all"])) > (False, rows(read["all"])):
            read, source = more, "stored_and_fetched"
    if cut:
        for kind in LISTS:
            if read[kind].quality == "not_in_text" and (kind == "all" or read["all"].quality == "not_in_text"):
                read[kind] = replace(read[kind], quality="pages_not_stored")
            elif read[kind].quality in ("fewer_than_ten", "unreadable") and not read[kind].note:
                read[kind].note = "the stored pages end in or near the table"
    return read, source


def share_of(part: float | None, whole: float | None) -> float | None:
    return None if part is None or not whole else round(part / whole * 100, 4)


def held_in(row, state: str) -> float | None:
    """Percent of the holder's own shares in ``state``: empty where the report does not say, 0 where it says none."""
    number = getattr(row, state)
    if number:                                      # more than the holder has: one of the two numbers is a misprint
        return share_of(number, row.shares) if row.shares and number <= row.shares else None
    named = (row.state or "").split("+")
    return 0.0 if state not in named and named[0] in ("none", "pledged", "frozen", "marked", "other") else None


def pledge_says(row) -> str:
    """What a pledged part of 0 or an empty one stands for: "none" is not "frozen", and neither is "not_said"."""
    words = (row.state or "").split("+")
    if row.pledged:
        return "a_number"
    if "pledged" in words:
        return "pledged_without_a_number"
    if "none" in words:
        return "none"
    return "other_state" if {"frozen", "marked", "other"} & set(words) else "not_said"


def frozen_only(row) -> bool:
    """A freeze (冻结, 标记, 司法冻结) and no pledged number: the pledged part is 0 or empty, but this is not "nothing pledged"."""
    return not row.pledged and bool({"frozen", "marked"} & set((row.state or "").split("+")))


def describe(read: dict[str, Reading]) -> tuple[list[dict], dict]:
    """(rows for ``holders``, the columns of ``summary`` that come from this report alone)."""
    rows, out = [], {}
    total = read["all"].implied_total if sum(r.shares is not None for r in read["all"].rows) >= top_holders.MIN_FITTING else None
    for kind in LISTS:
        reading = read[kind]
        have = [r for r in reading.rows if r.shares is not None]
        for r in reading.rows:
            rows.append({"list": kind, "rank": r.rank, "name": r.name, "name_sure": r.name_sure, "nature": r.nature,
                         "holder_class": None, "class_basis": None, "shares": r.shares, "percent": r.percent,
                         "restricted_shares": r.restricted, "change_in_period": r.change, "state": r.state,
                         "pledged_shares": r.pledged, "frozen_shares": r.frozen, "marked_shares": r.marked, "queued_frozen_shares": r.queued,
                         "state_shares": r.state_shares, "state_above_holding": r.above_holding, "share_classes": r.share_classes, "row_quality": r.row_quality,
                         "printed": r.printed if r.shares is None else None})
        out |= {f"{kind}_quality": reading.quality, f"{kind}_note": reading.note, f"{kind}_rows_read": len(have),
                f"{kind}_rows_printed": reading.rows_printed, f"{kind}_lines_repeated": reading.repeated,
                f"{kind}_tie_at_tenth": reading.tie_at_tenth, f"{kind}_order_kept": reading.order_kept,
                f"{kind}_names_unsure": sum(not r.name_sure for r in reading.rows)}
    out["implied_total_shares"] = total
    first = read["all"].rows[0] if read["all"].rows else None
    if first is not None and first.shares is not None:
        out |= {"first_name": first.name, "first_name_sure": first.name_sure,
                "first_shares": first.shares, "first_percent": first.percent, "first_state": first.state,
                "first_pledge_says": pledge_says(first),
                "first_frozen_without_pledged_number": frozen_only(first), "first_pledged_percent_of_stake": held_in(first, "pledged"),
                "first_frozen_percent_of_stake": held_in(first, "frozen")}
        # who holds for clients in Hong Kong is no holder of its own; a row that could not be read may be the real first
        for r in read["all"].rows:
            if r.shares is None:
                break
            if classify(r.name, r.nature)[0] not in HONG_KONG:
                out |= {"first_real_rank": r.rank, "first_real_name": r.name, "first_real_percent": r.percent,
                        "first_real_state": r.state, "first_real_pledge_says": pledge_says(r), "first_real_frozen_without_pledged_number": frozen_only(r),
                        "first_real_pledged_percent_of_stake": held_in(r, "pledged")}
                break
    return rows, out


NUMBERS = ("shares", "restricted_shares", "change_in_period", "pledged_shares", "frozen_shares", "marked_shares", "state_shares", "queued_frozen_shares")


def _job(item: tuple) -> tuple[pd.DataFrame, list[dict]]:
    store, pages_store, part = item
    db = sqlite3.connect(base.read_only(store), uri=True)
    stored = db.execute("SELECT announcement_id, sha256, retrieved_at, pages, text_z FROM filings WHERE announcement_id "
                        f"IN ({','.join('?' * len(part))})", part).fetchall()
    db.close()
    again = sqlite3.connect(base.read_only(pages_store), uri=True) if pages_store.exists() else None
    rows, reports = [], []
    for aid, sha, when, pages, text_z in stored:
        text = zlib.decompress(text_z).decode("utf-8", "replace") if text_z else ""
        fetched = holder_pages.stored_pages(again, aid, sha) if again else None
        cut = bool(pages) and text.count("\f") + 1 < pages      # pages = 0 is an HTML document, stored whole
        read, source = read_report(text, cut, fetched)
        mine, summary = describe(read)
        rows += [{"announcement_id": aid, **row} for row in mine]
        reports.append({"announcement_id": aid, "stored_sha256": sha, "retrieved_at": when, "read_from": source, **summary})
    if again:
        again.close()
    frame = pd.DataFrame(rows)                      # far smaller than its dictionaries
    if len(frame):
        frame = frame.astype({c: "Int64" for c in NUMBERS})
        frame["nature"] = frame["nature"].map({n: n for n in frame["nature"].dropna().unique()}, na_action="ignore")
    return frame, reports


# ------------------------------------------------------------------ tables

COUNTS = [f"{kind}_n_{name}" for kind in LISTS for name in KINDS]
PERCENTS = [f"{kind}_percent_{name}" for kind in LISTS for name in KINDS]
FROM_THE_LIST = [*COUNTS, *PERCENTS, *(f"{kind}_{c}" for kind in LISTS for c in ("ten_percent", "has_account"))]
FIRST = ["first_name", "first_name_sure", "first_class", "first_shares", "first_percent", "first_state", "first_pledge_says", "first_frozen_without_pledged_number",
         "first_pledged_percent_of_stake", "first_frozen_percent_of_stake",
         *(f"first_real_{c}" for c in ("rank", "name", "class", "percent", "state", "pledge_says", "frozen_without_pledged_number", "pledged_percent_of_stake"))]
READ = [f"{kind}_{c}" for kind in LISTS for c in ("quality", "note", "rows_read", "rows_printed", "lines_repeated", "tie_at_tenth",
                                                  "order_kept", "names_unsure")]
HISTORY = [*(f"{kind}_{c}" for kind in LISTS for c in ("previous_period", "days_since_previous", "total_shares_ratio", "names_new", "names_gone")),
           *(f"change_{c}" for c in (*PERCENTS, "all_ten_percent", "free_ten_percent", "first_percent"))]
KEY = ["symbol", "report_period", "report_type", "ann_date", "available_at", "announcement_id"]


CLASS_OF_THE_FIRST = ["first_class", "first_real_class"]


def add_classes(summary: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """``summary`` with what follows from ``holder_class``: number and percentage of each class in the complete lists.

    Of the clearing house in Hong Kong only ``hkscc_unclear`` is known where a line has that class: the percentages of the
    other two are empty then, not 0.
    """
    held = rows["percent"].where(rows["list"].eq("all")).astype(float)
    total = rows["announcement_id"].map(summary.set_index("announcement_id")["implied_total_shares"]).astype(float)
    held = held.where(rows["list"].eq("all"), (rows["shares"].astype(float) / total * 100).round(4))
    rows = pd.DataFrame({"aid": rows["announcement_id"], "list": rows["list"], "rank": rows["rank"], "kind": rows["holder_class"],
                         "read": rows["shares"].notna(), "held": held})
    out = summary.set_index("announcement_id")
    columns = {}
    for kind in LISTS:
        mine = rows[rows["list"].eq(kind)]
        complete = out[f"{kind}_quality"].eq("complete")
        lost = mine[mine["read"] & mine["held"].isna()]["aid"].unique()
        numbers = mine.groupby(["aid", "kind"]).size().unstack(fill_value=0).reindex(index=out.index, columns=KINDS, fill_value=0)
        sums = mine.groupby(["aid", "kind"])["held"].sum().unstack(fill_value=0.0).reindex(index=out.index, columns=KINDS).fillna(0.0).round(4)
        unclear = numbers["hkscc_unclear"].gt(0)
        for name in KINDS:
            columns[f"{kind}_n_{name}"] = numbers[name].where(complete).astype("Int64")
            columns[f"{kind}_percent_{name}"] = sums[name].where(complete & ~out.index.isin(lost) & ~(unclear & (name in HONG_KONG[:2])))
        columns[f"{kind}_ten_percent"] = mine.groupby("aid")["held"].sum().reindex(out.index).round(4).where(complete & ~out.index.isin(lost))
    all_rows = rows[rows["list"].eq("all")]
    accounts = rows[rows["kind"].eq("account")]
    for kind in LISTS:
        columns[f"{kind}_has_account"] = pd.Series(out.index.isin(accounts.loc[accounts["list"].eq(kind), "aid"]), index=out.index, dtype=object).where(
            out[f"{kind}_rows_read"].fillna(0).gt(0), None)
    columns["first_class"] = all_rows[all_rows["rank"].eq(1)].set_index("aid")["kind"].reindex(out.index).where(out["first_shares"].notna())
    real = all_rows.merge(out["first_real_rank"].dropna().astype(int).rename("rank").rename_axis("aid").reset_index(), on=["aid", "rank"])
    columns["first_real_class"] = real.set_index("aid")["kind"].reindex(out.index)
    return summary.drop(columns=[c for c in columns if c in summary]).join(pd.DataFrame(columns), on="announcement_id")


def moved_classes(rows: pd.DataFrame, folded: pd.Series, summary: pd.DataFrame) -> dict:
    """{(report, list): {holder: (place of its class in KINDS, percentage)}} for holders that a company's reports class in two ways."""
    symbol = rows["announcement_id"].map(summary.set_index("announcement_id")["symbol"])
    of = pd.DataFrame({"symbol": symbol, "name": folded, "kind": rows["holder_class"]})
    of = of[symbol.notna() & folded.ne("") & ~of["kind"].isin(HONG_KONG)]
    several = of.drop_duplicates().groupby(["symbol", "name"])["kind"].transform("size")
    several = several[several > 1].index
    keys = set(zip(symbol[several], folded[several]))
    mine = of[[key in keys for key in zip(of["symbol"], of["name"])]].index
    total = summary.set_index("announcement_id")["implied_total_shares"]
    out: dict = {}
    for row, name in zip(rows.loc[mine, ["announcement_id", "list", "holder_class", "shares", "percent"]].itertuples(index=False), folded[mine]):
        percent = row.percent if row.list == "all" else None if pd.isna(row.shares) else share_of(float(row.shares), total.get(row.announcement_id))
        if percent is not None and percent == percent:
            place = out.setdefault((row.announcement_id, row.list), {})
            place[name] = KINDS.index(row.holder_class), percent + place.get(name, (0, 0.0))[1]
    return out


def add_history(summary: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """``summary`` with HISTORY: against the company's last earlier period whose list was complete and public by then.

    "By then" is the row's own ``available_at``; a report published later is never used, whatever its period.
    ``names_new`` counts names absent from the earlier list and ``names_gone`` those of it that are absent now; both are
    empty where the end of a name in either list is not certain. ``days_since_previous`` is the time between the two
    periods, and ``total_shares_ratio`` the total of shares of this list over that of the earlier one: percentages also
    move when new shares are issued. The change of a class is empty where neither list has a holder of it. A holder that is
    in both lists has the class of the earlier one on both sides, so no change is a change of class. The changes of the
    institutions are empty where one of the lists has an account of holders that are not confirmed.
    """
    summary = summary.sort_values(["symbol", "report_period"]).reset_index(drop=True)
    spelling = {name: fold_name(name) for name in rows["name"].dropna().unique()}
    folded = rows["name"].map(spelling).fillna("")
    names = {key: (frozenset(folded.loc[group.index]), bool(group["name_sure"].all()))
             for key, group in rows.groupby(["announcement_id", "list"], sort=False)}
    moved = moved_classes(rows, folded, summary)
    found = {c: np.full(len(summary), np.nan) for c in HISTORY if not c.endswith("previous_period")}
    before = {f"{kind}_previous_period": np.full(len(summary), np.datetime64("NaT"), "datetime64[ns]") for kind in LISTS}
    period, available = summary["report_period"].to_numpy(), summary["available_at"].to_numpy()
    aid = summary["announcement_id"].to_numpy()
    groups = summary.groupby("symbol", sort=False).indices.values()
    for kind in LISTS:
        complete = summary[f"{kind}_quality"].eq("complete").to_numpy()
        columns = [f"{kind}_percent_{name}" for name in KINDS] + [f"{kind}_ten_percent"] + ["first_percent"] * (kind == "all")
        values = summary[columns].to_numpy(dtype=float)
        held = summary[[f"{kind}_n_{name}" for name in KINDS]].fillna(0).to_numpy(dtype=float) > 0
        totals = summary["implied_total_shares"].to_numpy(dtype=float)
        now, then = [], []
        for places in groups:
            places = [i for i in places if complete[i]]
            for n, i in enumerate(places):
                last = next((j for j in reversed(places[:n]) if available[j] <= available[i] and period[j] < period[i]), None)
                if last is not None:
                    now.append(i)
                    then.append(last)
        if not now:
            continue
        before[f"{kind}_previous_period"][now] = period[then]
        found[f"{kind}_days_since_previous"][now] = (period[now] - period[then]) / np.timedelta64(1, "D")
        found[f"{kind}_total_shares_ratio"][now] = np.round(totals[now] / totals[then], 6)
        later = values[now]
        for n, (i, j) in enumerate(zip(now, then)):
            for name, (is_now, percent) in moved.get((aid[i], kind), {}).items():
                was = moved.get((aid[j], kind), {}).get(name, (is_now, 0.0))[0]
                if was != is_now:
                    later[n, is_now] -= percent
                    later[n, was] += percent
        change = np.round(later - values[then], 4)
        accounts = held[:, KINDS.index("account")]
        change[np.ix_(accounts[now] | accounts[then], [KINDS.index(k) for k in INSTITUTIONS])] = np.nan
        change[:, :len(KINDS)][~(held[now] | held[then])] = np.nan
        for k, column in enumerate(columns):
            found[f"change_{column}"][now] = change[:, k]
        for i, j in zip(now, then):
            (mine, sure), (old, old_sure) = names[aid[i], kind], names[aid[j], kind]
            if sure and old_sure:
                found[f"{kind}_names_new"][i], found[f"{kind}_names_gone"][i] = len(mine - old), len(old - mine)
    return pd.concat([summary, pd.DataFrame({**before, **found}, index=summary.index)[HISTORY]], axis=1)


def capital_file() -> Path:
    return base.DATA / "pit" / "share_capital" / "share_capital.parquet"


def capital_table() -> pd.DataFrame:
    """The registered shares with the days on which they were published; read only."""
    capital = pd.read_parquet(capital_file(), columns=["symbol", "effective_date", "notice_date", "total_shares", "h_shares", "b_shares"])
    return capital.astype({"effective_date": "datetime64[ns]", "notice_date": "datetime64[ns]"})


def tables(args) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(rows, summary, the first reports)."""
    pages_store, jobs, firsts = args.root / "_raw" / base.HOLDERS_PAGES, [], []
    documents = base.holder_documents(args)
    if args.rehearse:
        documents = [(store, first.sample(min(len(first), args.rehearse), random_state=args.seed)) for store, first in documents]
    for store, first in documents:
        ids = list(first["announcement_id"])
        jobs += [(store, pages_store, ids[i:i + 600]) for i in range(0, len(ids), 600)]
        firsts.append(first)
    first = pd.concat(firsts, ignore_index=True)
    with ProcessPoolExecutor(min(args.workers, WORKERS)) as pool:
        parts = list(pool.map(_job, jobs))
    rows = pd.concat([part for part, _ in parts if len(part)], ignore_index=True)
    read = pd.DataFrame([row for _, part in parts for row in part])
    del parts
    summary = first.rename(columns={"quality_status": "report_status"}).merge(
        read, on="announcement_id", how="left", validate="one_to_one")
    if absent := summary.loc[summary["stored_sha256"].isna(), "announcement_id"].tolist():
        raise SystemExit(f"{len(absent)} documents named by the report table are not in the text store, e.g. {absent[:3]}")
    if changed := int(summary["stored_sha256"].ne(summary["document_sha256"]).sum()):
        raise SystemExit(f"{changed} stored documents are not the ones the report table names")
    for column in (*COUNTS, *PERCENTS, *FROM_THE_LIST, *FIRST, "implied_total_shares"):
        if column not in summary:
            summary[column] = np.nan
    for quality, wrong in (("other_company", summary["report_status"].eq("OTHER_COMPANY")),
                           ("wrong_document", summary["announcement_id"].isin(base.wrong_documents()))):
        columns = [*FROM_THE_LIST, *FIRST, "implied_total_shares", *READ]
        summary = summary.astype({c: object for c in columns if summary[c].dtype == bool})
        summary.loc[wrong, columns] = None
        summary.loc[wrong, [f"{kind}_quality" for kind in LISTS]] = quality
        rows = rows[~rows["announcement_id"].isin(summary.loc[wrong, "announcement_id"])]
    rows = rows.reset_index(drop=True)
    rows[["holder_class", "class_basis"]] = settle_classes(rows, summary, capital_table())[["holder_class", "class_basis"]]
    summary = add_classes(summary, rows)
    whole = [*COUNTS, "first_shares", "first_real_rank",
             *(f"{kind}_{c}" for kind in LISTS for c in ("rows_read", "rows_printed", "lines_repeated", "names_unsure"))]
    summary = summary.astype({c: "Int64" for c in whole})
    summary["listed_at_period_end"] = base.listed_at_period_end(summary, base.load_master())
    summary = add_history(summary, rows)
    summary["source"], summary["source_endpoint"] = "cninfo", "static finalpage document"
    summary["quality_status"] = np.select(
        [summary["all_quality"].eq("complete"), summary["all_rows_read"].fillna(0).gt(0)], ["OK", "PARTLY"], "NO_VALUE")
    summary = summary[[*KEY, "document_sha256", "listed_at_period_end", *READ, "read_from", *FIRST, "implied_total_shares",
                       "all_ten_percent", "free_ten_percent", "all_has_account", "free_has_account", *COUNTS, *PERCENTS, *HISTORY,
                       "source", "source_endpoint", "retrieved_at", "quality_status"]]
    rows = summary[[*KEY, "retrieved_at"]].merge(rows, on="announcement_id", validate="one_to_many")
    rows["source"], rows["source_endpoint"] = "cninfo", "static finalpage document"
    rows["quality_status"] = np.where(rows["shares"].isna(), "NO_VALUE", np.where(rows["name_sure"], "OK", "NAME_NOT_SURE"))
    order = rows[["symbol", "report_period", "rank"]].assign(list=rows["list"].map(LISTS.index))
    rows = rows.iloc[order.sort_values(["symbol", "report_period", "list", "rank"]).index].reset_index(drop=True)
    return rows, summary, first


# ------------------------------------------------------------------ gates

def judged(found: dict[str, float | None], limits: dict[str, float]) -> str:
    """NOT_RUN where a share could not be measured or has no limit, FAIL where one is below its limit."""
    if not limits or any(found.get(name) is None for name in limits):
        return "NOT_RUN"
    return "PASS" if all(found[name] >= limit for name, limit in limits.items()) else "FAIL"


def _share(mask) -> float | None:
    return round(float(mask.mean()), 5) if len(mask) else None


def gate_complete(summary: pd.DataFrame) -> dict:
    listed, cells = summary[summary["listed_at_period_end"]], {}
    for cell, part in base.by_cell(listed):
        kind = cell.split()[1]
        cells[cell] = {"reports": len(part), "complete": _share(part["all_quality"].eq("complete")),
                       "limit": MIN_COMPLETE_ANNUAL_CELL if kind == "annual" else MIN_COMPLETE_CELL,
                       "first_holder": _share(part["first_percent"].notna()), "quality": part["all_quality"].value_counts().to_dict()}
        if kind in ("q1", "q3"):
            cells[cell] |= {"free_complete": _share(part["free_quality"].eq("complete")), "free_limit": MIN_COMPLETE_FREE_CELL,
                            "free_quality": part["free_quality"].value_counts().to_dict()}
    overall = _share(listed["all_quality"].eq("complete"))
    out = {"listed": len(listed), "not_listed_at_the_period_end": int((~summary["listed_at_period_end"]).sum()),
           "complete_overall": overall, "limit_overall": MIN_COMPLETE, "first_holder_read": _share(listed["first_percent"].notna()), "cells": len(cells),
           "cells_below_0.95": {c: v["complete"] for c, v in cells.items() if v["complete"] < 0.95}, "by_cell": cells}
    if MIN_COMPLETE is None:
        return {**out, "status": "NOT_RUN"}
    out["failed_cells"] = {c: [v["complete"], v.get("free_complete")] for c, v in cells.items()
                           if v["complete"] < v["limit"] or v.get("free_complete", 1) < v.get("free_limit", 0)}
    return {**out, "status": "FAIL" if out["failed_cells"] or overall < MIN_COMPLETE else "PASS"}


#: accounts that companies leave out of the first list and print in the second
_NOT_IN_THE_FIRST = re.compile(r"信用交易|客户信用|回购|购回|转融通")


def twice_in_a_list(rows: pd.DataFrame, summary: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """(share of complete lists that name nobody twice with the same shares and class, the rows that do).

    Allowed, and counted: two rows next to each other, equal in every state, in a table of just ten lines.
    """
    lists = pd.concat([summary[["announcement_id", f"{k}_quality", f"{k}_rows_printed"]].set_axis(["announcement_id", "quality", "lines"], axis=1).assign(
        list=k) for k in LISTS])
    lists = lists[lists["quality"].eq("complete")]
    key = ["announcement_id", "list", "key", "shares", "share_classes"]
    mine = rows[rows["shares"].notna() & rows["name"].fillna("").ne("")].merge(lists, on=["announcement_id", "list"])
    mine = mine[mine.duplicated(["announcement_id", "list", "shares"], keep=False)]
    mine = mine.assign(key=mine["name"].map(name_key), share_classes=mine["share_classes"].fillna(""))
    mine = mine[mine.duplicated(key, keep=False)].sort_values([*key, "rank"])
    state = ["state", "pledged_shares", "frozen_shares", "marked_shares"]
    groups = mine.groupby(key, sort=False)
    allowed = mine["lines"].le(10) & (groups["rank"].transform("max") - groups["rank"].transform("min")).eq(1)
    for column in state:
        allowed &= groups[column].transform(lambda s: s.nunique(dropna=False)).eq(1)
    bad = mine[~allowed]
    found = {"complete_lists": len(lists), "lists_with_two_equal_rows_allowed": len(mine.loc[allowed, ["announcement_id", "list"]].drop_duplicates()),
             "share": round(1 - len(bad[["announcement_id", "list"]].drop_duplicates()) / len(lists), 5) if len(lists) else None}
    return found, bad


def one_under_two_names(rows: pd.DataFrame, summary: pd.DataFrame) -> float | None:
    """Share of complete lists without two neighbours that are one holder under a garbled name ("质徐诚东", "徐诚东").

    They are taken for one where the table has more than ten lines, shares and percentage are the same and one name is a
    piece of the other; what is printed in the cells of the state is not asked. A company and the account of a product that
    it manages ("某某公司", "某某公司－某某1号基金") are two.
    """
    lists = pd.concat([summary.loc[summary[f"{k}_quality"].eq("complete"), ["announcement_id", f"{k}_rows_printed"]].set_axis(
        ["announcement_id", "lines"], axis=1).assign(list=k) for k in LISTS])
    mine = rows[rows["shares"].notna()].merge(lists[lists["lines"].gt(10)], on=["announcement_id", "list"]).sort_values(["announcement_id", "list", "rank"])
    above = mine.shift(1)
    same = mine["announcement_id"].eq(above["announcement_id"]) & mine["list"].eq(above["list"]) & mine["shares"].eq(above["shares"]) & (
        mine["percent"].eq(above["percent"]) | mine["list"].eq("free"))
    pieces = [bool(a and b) and top_holders.one_name(a, b) is not None for a, b in zip(mine.loc[same, "name"].fillna(""), above.loc[same, "name"].fillna(""))]
    bad = mine[same][np.array(pieces, dtype=bool)]
    return round(1 - len(bad[["announcement_id", "list"]].drop_duplicates()) / len(lists), 5) if len(lists) else None


def only_in_the_second(rows: pd.DataFrame, summary: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """(share of reports without one, holders of the second list with more shares than the tenth of the first, and not in it).

    The first list names the ten largest, so such a holder was lost by the company or by the reader. Allowed: margin and
    buy-back accounts, which companies leave out of the first list; a holder with the same shares under another spelling;
    a name that is part of a name of the first list, or the other way round.
    """
    both = summary.loc[summary["all_quality"].eq("complete") & summary["free_quality"].isin(["complete", "fewer_than_ten"]), "announcement_id"]
    mine = rows[rows["announcement_id"].isin(both) & rows["shares"].notna()]
    first, second = mine[mine["list"].eq("all")], mine[mine["list"].eq("free")]
    second = second.merge(first.groupby("announcement_id")["shares"].min().rename("tenth"), on="announcement_id")
    second = second[second["shares"].gt(second["tenth"]) & ~second["name"].fillna("").str.contains(_NOT_IN_THE_FIRST)]
    first = first[first["announcement_id"].isin(second["announcement_id"])]
    held = {aid: (set(part["shares"]), [name_key(n or "") for n in part["name"]]) for aid, part in first.groupby("announcement_id")}

    def lost(row) -> bool:
        shares, names = held[row.announcement_id]
        key = name_key(row.name or "")
        return row.shares not in shares and not any(a and key and (a in key or key in a) for a in names)

    bad = second[[lost(row) for row in second.itertuples()]] if len(second) else second
    return {"reports": len(both), "share": round(1 - bad["announcement_id"].nunique() / len(both), 5) if len(both) else None}, bad


def gate_arithmetic(rows: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Computed again from the finished tables, not taken from the reader."""
    first = rows[rows["list"].eq("all") & rows["shares"].notna()].merge(
        summary[["announcement_id", "implied_total_shares"]], on="announcement_id")
    shares, percent = first["shares"].astype(float), first["percent"].astype(float)
    off = (shares / first["implied_total_shares"].astype(float) * 100 - percent).abs()
    # the reader's rule: at most one unit of the last digit printed (some reports cut instead of rounding)
    step = percent.map(lambda p: 10.0 ** -len(f"{p:.8f}".rstrip("0").partition(".")[2]))
    groups = rows[rows["shares"].notna()].groupby(["announcement_id", "list"], sort=False)
    ranked = groups["shares"].agg(lambda s: bool((s.astype(float).diff().dropna() <= 0).all()))
    both = first[first["restricted_shares"].notna()].assign(key=first["name"].map(name_key)).merge(
        rows[rows["list"].eq("free") & rows["shares"].notna()].assign(key=lambda f: f["name"].map(name_key))[
            ["announcement_id", "key", "shares"]].drop_duplicates(["announcement_id", "key"]), on=["announcement_id", "key"], suffixes=("", "_free"))
    # a state printed above the holding stays as printed: a mark does not excuse it, the limit counts it
    printed = rows[rows["shares"].notna() & rows[["pledged_shares", "frozen_shares", "marked_shares"]].notna().any(axis=1)]
    states = [printed[c].isna() | printed[c].le(printed["shares"]).fillna(True) for c in ("pledged_shares", "frozen_shares", "marked_shares")]
    within = np.logical_and.reduce(states) if len(printed) else np.ones(0, dtype=bool)
    over = int((rows["restricted_shares"].gt(rows["shares"])).fillna(False).sum())
    (once, twice), (kept, lost) = twice_in_a_list(rows, summary), only_in_the_second(rows, summary)
    capital = pd.read_parquet(capital_file(), columns=["symbol", "effective_date", "total_shares"])
    capital = capital.dropna().astype({"effective_date": "datetime64[ns]"}).sort_values("effective_date")
    known = summary[summary["implied_total_shares"].notna() & summary["listed_at_period_end"]].astype({"report_period": "datetime64[ns]"})
    beside = pd.merge_asof(known[["symbol", "report_period", "implied_total_shares"]].sort_values("report_period"), capital,
                           left_on="report_period", right_on="effective_date", by="symbol").dropna(subset=["total_shares"])
    near = (beside["implied_total_shares"].astype(float) / beside["total_shares"].astype(float) - 1).abs() <= 0.03
    found = {"percent_agrees_with_shares": _share(off <= np.maximum(0.0101, 1.01 * step)),
             "ten_percent_at_most_100": _share(summary["all_ten_percent"].dropna() <= 100.05),
             "states_within_the_holding": 0.0 if over else _share(within) if len(within) else 1.0,
             "no_holder_twice_in_a_complete_list": once["share"],
             "no_holder_twice_under_a_garbled_name": one_under_two_names(rows, summary),
             "no_larger_holder_only_in_the_second_list": kept["share"],
             "in_descending_order": _share(ranked),
             "holding_less_restricted_is_the_free_holding": _share(
                 (both["shares"] - both["restricted_shares"]).astype(float) == both["shares_free"].astype(float)),
             "total_near_the_registered_shares": _share(near)}
    return {**found, "limits": ARITHMETIC, "holders_twice": once | {"reports": sorted(set(twice["announcement_id"]))[:50]},
            "holders_only_in_the_second": kept | {"rows": len(lost), "reports_named": sorted(set(lost["announcement_id"]))},
            "rows_with_a_number_of_a_state": len(printed), "rows_with_a_state_above_the_holding": int((~within).sum()),
            "restricted_above_the_holding": over, "rows": len(first), "rows_off_by_more_than_0.0101": int((off > 0.0101).sum()), "rows_in_both_lists": len(both), "reports_beside_registered_shares": len(beside),
            "status": judged(found, ARITHMETIC)}


def gate_lookahead(rows: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """The classes and the history columns again from the reports public by each cut: no row may differ.

    The other columns come from one document each, whatever else is stored.
    """
    capital = capital_table()
    settled = [*FROM_THE_LIST, *CLASS_OF_THE_FIRST]
    plain_columns, out = [c for c in summary if c not in {*HISTORY, *settled}], {}
    for cut in CUTS:
        kept = summary[summary["available_at"] <= cut]
        mine = rows[rows["announcement_id"].isin(kept["announcement_id"])].reset_index(drop=True)
        classes = settle_classes(mine, kept, capital[capital["notice_date"] <= cut])["holder_class"]
        again = add_history(add_classes(kept[plain_columns], mine.assign(holder_class=classes)), mine.assign(holder_class=classes))
        kept = kept.sort_values(["symbol", "report_period"]).reset_index(drop=True)
        other = mine.loc[classes.ne(mine["holder_class"]), "announcement_id"]
        differ = kept["announcement_id"].isin(other).to_numpy(dtype=bool)
        for column in (*HISTORY, *settled):
            a, b = kept[column], again[column]
            differ |= ~(a.eq(b) | (a.isna() & b.isna())).to_numpy(dtype=bool)
        out[cut] = {"rows": len(kept), "rows_that_differ": int(differ.sum())}
    bad = sum(v["rows_that_differ"] for v in out.values())
    return {"cuts": out, "status": "NOT_RUN" if not any(v["rows"] for v in out.values()) else "FAIL" if bad else "PASS"}


def gate_missing(summary: pd.DataFrame) -> dict:
    """Among listed companies: how often the first list is not complete, by what a user could mistake for a signal."""
    master = base.load_master().set_index("symbol")
    listed = summary[summary["listed_at_period_end"]].copy()
    missing = listed["all_quality"].ne("complete")
    start, end = (pd.to_datetime(listed["symbol"].map(master[c])) for c in ("listing_date", "delisting_date"))
    capital = pd.read_parquet(capital_file(), columns=["symbol", "effective_date", "total_shares"])
    capital = capital.dropna().astype({"effective_date": "datetime64[ns]"}).sort_values("effective_date")
    order = listed.reset_index().astype({"report_period": "datetime64[ns]"}).sort_values("report_period")
    shares = pd.merge_asof(order[["index", "symbol", "report_period"]], capital, left_on="report_period", right_on="effective_date",
                           by="symbol").set_index("index")["total_shares"].astype(float).reindex(listed.index)
    rank = shares.groupby(listed["report_period"]).rank(pct=True)
    groups = {"delisted_later": end.notna(), "delisted_within_two_years": (end - listed["report_period"]).dt.days <= 730,
              "listed_for_less_than_a_year": (listed["report_period"] - start).dt.days < 365,
              "fewest_shares_fifth": rank <= 0.2, "most_shares_fifth": rank > 0.8}
    out, gaps = {}, {}
    for name, member in groups.items():
        if member.any() and (~member).any():
            out[name] = {"reports": int(member.sum()), "missing": _share(missing[member]), "missing_among_the_others": _share(missing[~member])}
            gaps[name] = round(out[name]["missing"] - out[name]["missing_among_the_others"], 5)
    out = {"missing_overall": _share(missing), "groups": out, "gaps": gaps, "limit": MAX_MISSING_GAP}
    status = "NOT_RUN" if MAX_MISSING_GAP is None or not gaps else "PASS" if max(gaps.values()) <= MAX_MISSING_GAP else "FAIL"
    return {**out, "status": status}


def gates_of(rows: pd.DataFrame, summary: pd.DataFrame, first: pd.DataFrame) -> dict:
    rows = rows[["announcement_id", "list", "rank", "name", "name_sure", "nature", "holder_class", "shares", "percent", "restricted_shares", "state",
                 "pledged_shares", "frozen_shares", "marked_shares", "state_above_holding", "share_classes"]]        # the whole table several times over would not fit
    key = ["symbol", "report_period"]
    lacking = first[key].merge(summary[key], on=key, how="left", indicator=True)["_merge"].ne("both")
    twice = int(summary.duplicated(key).sum()) + int(rows.duplicated(["announcement_id", "list", "rank"]).sum())
    return {"G1_every_first_report_has_one_row": {
                "first_reports": len(first), "rows": len(summary), "without_a_row": int(lacking.sum()), "rows_twice": twice,
                "status": "PASS" if len(first) == len(summary) and not lacking.any() and not twice else "FAIL"},
            "G2_complete_lists_by_year_and_type": gate_complete(summary),
            "G3_arithmetic": gate_arithmetic(rows, summary),
            "G4_second_source": {"limits": SECOND_SOURCE, "status": "NOT_RUN", "written_by": "second-source"},
            "G5_blind_reading": {"reports": SHEET_REPORTS, "wrong_rows_allowed": {
                "numbers": MAX_WRONG_NUMBERS, "names": MAX_WRONG_NAMES, "states": MAX_WRONG_STATES}, "status": "NOT_RUN", "written_by": "read"},
            "G6_no_look_ahead": gate_lookahead(rows, summary),
            "G7_missing_is_not_concentrated": gate_missing(summary),
            "G8_largest_changes": {"changes_of_each": LARGEST, "faults_allowed_of_each": MAX_FAULTS, "status": "NOT_RUN", "written_by": "largest"}}


# ------------------------------------------------------------------ the largest changes

WHAT_CHANGED = ("institutions", "northbound", "first_pledge")


def largest_changes(rows: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """The LARGEST changes of each kind between two reports, for an auditor: ids, numbers and which lines to look at.

    Only of reports published by LARGEST_PUBLISHED and not of Beijing; equal changes in the order of symbol and period. Of the
    first holder's pledge it is a draw among the moves between nothing and more than half of the stake.
    """
    pairs = summary.merge(summary[["symbol", "report_period", "announcement_id", "first_name", "first_pledged_percent_of_stake", *(
        f"all_percent_{k}" for k in (*INSTITUTIONS, "northbound"))]], left_on=["symbol", "all_previous_period"], right_on=["symbol", "report_period"],
        suffixes=("", "_before"))
    pairs = pairs[pairs["report_period"].dt.year.between(*LARGEST_YEARS) & pairs["ann_date"].le(LARGEST_PUBLISHED) & ~pairs["symbol"].str.endswith(".BJ")]
    pairs = pairs.sort_values(["symbol", "report_period"]).reset_index(drop=True)
    institutions = pairs[[f"change_all_percent_{k}" for k in INSTITUTIONS]].sum(axis=1, min_count=1)
    pledge, before = pairs["first_pledged_percent_of_stake"].astype(float), pairs["first_pledged_percent_of_stake_before"].astype(float)
    moves = pairs[(pledge.eq(0) & before.gt(50)) | (pledge.gt(50) & before.eq(0))]
    largest = lambda change: change.abs().dropna().round(4).sort_values(ascending=False, kind="stable").index[:LARGEST]  # noqa: E731
    chosen = {"institutions": largest(institutions), "northbound": largest(pairs["change_all_percent_northbound"]),
              "first_pledge": moves.sample(min(LARGEST, len(moves)), random_state=LARGEST_SEED).index}
    out = []
    for item in WHAT_CHANGED:
        mine = pairs.loc[chosen[item]]
        change = {"institutions": institutions, "northbound": pairs["change_all_percent_northbound"], "first_pledge": pledge - before}[item]
        out.append(pd.DataFrame({"item": item, "number": np.arange(1, len(mine) + 1), "symbol": mine["symbol"], "report_period_before": mine["all_previous_period"],
                                 "report_period": mine["report_period"], "announcement_id_before": mine["announcement_id_before"],
                                 "announcement_id": mine["announcement_id"], "change": change.loc[mine.index].astype(float).round(4)}))
    out = pd.concat(out, ignore_index=True)
    kinds = {"institutions": INSTITUTIONS, "northbound": HONG_KONG, "first_pledge": ()}
    for column in ("announcement_id_before", "announcement_id"):
        there = rows[rows["announcement_id"].isin(out[column]) & rows["list"].eq("all")]
        of = dict(tuple(there.groupby("announcement_id")))
        out[f"ranks{column.removeprefix('announcement_id')}"] = [
            " ".join(str(r) for r in of[aid].loc[of[aid]["holder_class"].isin(kinds[item]) if kinds[item] else of[aid]["rank"].eq(1), "rank"]) if aid in of else ""
            for item, aid in zip(out["item"], out[column])]
    return out


def as_printed(text: str, numbers: str | None) -> str:
    """The numbers of a line with the text that stands before them, where the name is."""
    found = re.search(r"\s*".join(map(re.escape, (numbers or "").split()[:3])), text) if numbers else None
    line = text[max(0, found.start() - 60):found.start() + len(numbers) + 20] if found else numbers or ""
    return " ".join(line.split())


def with_printed_lines(found: pd.DataFrame, rows: pd.DataFrame, args) -> pd.DataFrame:
    """``largest_changes`` with the lines as printed and as read, and two empty columns for the auditor."""
    wanted, texts = sorted({*found["announcement_id"], *found["announcement_id_before"]}), {}
    pages_store = args.root / "_raw" / base.HOLDERS_PAGES
    again = sqlite3.connect(base.read_only(pages_store), uri=True) if pages_store.exists() else None
    for store, first in base.holder_documents(args):
        ids = [aid for aid in wanted if aid in set(first["announcement_id"])]
        db = sqlite3.connect(base.read_only(store), uri=True)
        for aid, sha, pages, text_z in db.execute(f"SELECT announcement_id, sha256, pages, text_z FROM filings WHERE announcement_id IN ({','.join('?' * len(ids))})", ids):
            text = zlib.decompress(text_z).decode("utf-8", "replace") if text_z else ""
            fetched = holder_pages.stored_pages(again, aid, sha) if again else None
            read = read_report(text, bool(pages) and text.count("\f") + 1 < pages, fetched)[0]["all"]
            text = "\n".join([text, *(t for t, _ in fetched or [])])
            texts[aid] = {r.rank: as_printed(text, r.printed) for r in read.rows}
        db.close()
    if again:
        again.close()
    read = rows[rows["announcement_id"].isin(wanted) & rows["list"].eq("all")].set_index(["announcement_id", "rank"])
    for column in ("announcement_id_before", "announcement_id"):
        end = column.removeprefix("announcement_id")
        printed, as_read = [], []
        for aid, ranks in zip(found[column], found[f"ranks{end}"]):
            ranks = [int(r) for r in ranks.split()]
            printed.append("\n".join(f"{r}: {texts.get(aid, {}).get(r)}" for r in ranks))
            as_read.append("\n".join("{}: {} | {} | {} | {}% | {} {}".format(r, *(read.loc[(aid, r), c] for c in ("name", "holder_class", "shares", "percent", "state", "pledged_shares")))
                                     for r in ranks))
        found[f"printed{end}"], found[f"read{end}"] = printed, as_read
    return found.assign(fault_of_the_table="", note="")


def cmd_largest(args) -> int:
    """Records what the auditor wrote into ``largest_changes.csv``: yes or no in ``fault_of_the_table``."""
    out, *_ = finished(args)
    if not args.answers or len(args.answers) != 1:
        raise SystemExit("--answers takes the one filled file")
    asked = pd.read_csv(out / "largest_changes.csv", dtype=str, encoding="utf-8-sig").set_index(["item", "number"])
    filled = pd.read_csv(args.answers[0], dtype=str, encoding="utf-8-sig").set_index(["item", "number"])
    said = filled["fault_of_the_table"].reindex(asked.index).fillna("").str.strip().str.lower()
    same = filled["announcement_id"].reindex(asked.index).eq(asked["announcement_id"]).all()
    if not same or not said.isin(["yes", "no"]).all():
        raise SystemExit(f"{int((~said.isin(['yes', 'no'])).sum())} changes have no yes or no, or the file belongs to another table")
    faults = said.eq("yes").groupby(level="item").sum().astype(int).to_dict()
    enough = all((asked.index.get_level_values("item") == item).sum() == LARGEST for item in WHAT_CHANGED)
    status = "FAIL" if max(faults.values()) > MAX_FAULTS else "PASS" if enough else "NOT_RUN"
    record(out, "G8_largest_changes", {"faults_of_the_table": faults, "faults_allowed_of_each": MAX_FAULTS, "changes_of_each": LARGEST, "status": status,
                                       "answers_sha256": hash_file(args.answers[0]), "asked_sha256": hash_file(out / "largest_changes.csv")})
    print(json.dumps({"faults_of_the_table": faults, "status": status}))
    return 4 if status == "FAIL" else 0


# ------------------------------------------------------------------ commands

def write_json(path: Path, content: dict) -> None:
    unfinished = path.with_name(f".{path.name}.unfinished")
    unfinished.write_text(json.dumps(content, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(unfinished, path)


def folder_of(args) -> Path:
    return args.out if args.out else args.root / f"top_holders_{args.tag}"


def cmd_build(args) -> int:
    out = folder_of(args)
    if args.rehearse and not args.out:
        raise SystemExit("--rehearse needs --out: a rehearsal is not the table")
    code = {"commit": "rehearsal"} if args.rehearse else base.code_state()
    code |= {"reader_sha256": hash_file(Path(top_holders.__file__)), "classes_sha256": hash_file(Path(holder_classes.__file__))}
    partial = base.unfinished_folder(out, "use a new --tag")
    rows, summary, first = tables(args)
    print(f"{utc_now()} read {len(summary)} reports, {len(rows)} rows", flush=True)
    gates = gates_of(rows, summary, first)
    reports = [args.root / folder / "first_reported_values.parquet" for folder in (args.version, base.ADDENDUM)]
    files = [*reports, base.DATA / "security_master.parquet", capital_file(), base.CORRECTIONS]
    pages_store = args.root / "_raw" / base.HOLDERS_PAGES
    extra = {**code, "built_by": "scripts/u0_top_holders.py",
             "inputs": {"files": {str(path): hash_file(path) for path in files},
                        "text_stores": {str(store): base.store_digest(store, list(part["announcement_id"]))
                                        for store, part in base.holder_documents(args)} if not args.rehearse else None,
                        "page_store": {str(pages_store): base.pages_digest(pages_store)} if pages_store.exists() else None}}
    late = int((summary["available_at"] <= summary["ann_date"]).sum())
    for name, frame, quality in (("holders", rows, "row_quality"), ("summary", summary, "all_quality")):
        base.save(frame, partial / f"{name}.parquet", vendor="cninfo", pit_violations=late, raw=tuple(reports),
                  extra={**extra, "quality": frame[quality].value_counts().to_dict()})
        manifest = partial / f"{name}.manifest.json"
        base.record_gates(manifest, gates)
        manifest.write_text(manifest.read_text(encoding="utf-8").replace(str(partial), str(out)), encoding="utf-8")
    write_json(partial / "checks.json", {"table_sha256": {f"{n}.parquet": hash_file(partial / f"{n}.parquet") for n in ("holders", "summary")}, "gates": gates})
    with_printed_lines(largest_changes(rows, summary), rows, args).to_csv(partial / "largest_changes.csv", index=False, encoding="utf-8-sig")
    partial.rename(out)
    print(f"wrote {out}")
    for name, gate in gates.items():
        print(name, json.dumps({k: v for k, v in gate.items() if k != "by_cell"}, ensure_ascii=False, default=str))
    return 4 if any(gate["status"] == "FAIL" for gate in gates.values()) else 0


def finished(args) -> tuple[Path, dict, pd.DataFrame, pd.DataFrame]:
    """(folder, its checks, rows, summary) of a table that is still the one its checks describe."""
    out = folder_of(args)
    checks = json.loads((out / "checks.json").read_text(encoding="utf-8"))
    for name, sha in checks["table_sha256"].items():
        if hash_file(out / name) != sha:
            raise SystemExit(f"{out / 'checks.json'} belongs to another {name}")
    return out, checks, pd.read_parquet(out / "holders.parquet"), pd.read_parquet(out / "summary.parquet")


def record(out: Path, name: str, gate: dict) -> None:
    checks = json.loads((out / "checks.json").read_text(encoding="utf-8"))      # another gate may have been written meanwhile
    for table in ("holders", "summary"):
        base.record_gates(out / f"{table}.manifest.json", {name: gate})
    checks["gates"][name] = gate
    write_json(out / "checks.json", checks)


def vendor_store(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS answers (report TEXT, symbol TEXT, period TEXT, retrieved_at TEXT, rows INTEGER, "
               "body BLOB, PRIMARY KEY (report, symbol, period))")
    return db


def ask_vendor(db: sqlite3.Connection, wanted: list[tuple[str, str, str]], limit: int | None = None) -> None:
    """One question per report and list, at most one in 0.6 seconds; the first refusal ends the run.

    An answer that did not come in 30 seconds is no refusal: a minute later the next question follows, five times in a run at most.
    """
    HOST_MIN_INTERVAL["datacenter-web.eastmoney.com"] = 0.6
    client = HttpClient(timeout=30, max_attempts=1, follow_redirects=False, max_bytes=MAX_PAGE_BYTES)
    have = set(db.execute("SELECT report, symbol, period FROM answers"))
    todo, late = [w for w in wanted if w not in have][:limit], 0
    for n, (report, symbol, period) in enumerate(todo, 1):
        outcome = client.get_json(ENDPOINT, params={
            "reportName": report, "columns": "ALL", "source": "WEB", "client": "WEB", "sortColumns": "HOLDER_RANK", "sortTypes": "1",
            "filter": f"(SECUCODE=\"{symbol}\")(END_DATE='{period}')", "pageSize": "50", "pageNumber": "1"})
        if not outcome.ok and "ReadTimeout" in str(outcome.error) and late < 5:
            late += 1
            time.sleep(60)
            continue
        payload = outcome.payload or {}
        result = payload.get("result")
        if not outcome.ok or (not result and payload.get("code") != 9201):       # 9201: no data for this question
            raise SystemExit(f"stopped at the first refusal or incomplete answer, will not retry: {symbol} {period} "
                             f"{outcome.retry_class} {outcome.error} {payload.get('message')}")
        rows = result["data"] if result else []
        if result and int(result["count"]) != len(rows):
            raise SystemExit(f"{symbol} {period}: {result['count']} rows declared, {len(rows)} served")
        db.execute("INSERT INTO answers VALUES (?,?,?,?,?,?)", (report, symbol, period, utc_now(), len(rows),
                                                              gzip.compress(json.dumps(rows, ensure_ascii=False).encode())))
        db.commit()
        if n % 200 == 0:
            print(f"{utc_now()} {n} of {len(todo)} questions answered", flush=True)


def vendor_name(name: str) -> str:
    return re.sub(r"\(注\d*\)|注\d+$|\(\d\)$|\(\)|[()\[\]]", "", name_key(name))


def compare_vendor(rows: pd.DataFrame, summary: pd.DataFrame, answers: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """(what agrees, every row that does not). A row of ours is looked for among the vendor's by its shares, then its name."""
    seen, reports = [], []
    ours = {key: part for key, part in rows.groupby(["announcement_id", "list"], sort=False)}
    ids = summary.set_index(["symbol", summary["report_period"].dt.strftime("%Y-%m-%d")])[["announcement_id", "all_quality", "free_quality"]]
    for answer in answers.itertuples():
        kind = next(k for k, v in VENDOR.items() if v == answer.report)
        aid, quality = ids.loc[(answer.symbol, answer.period), ["announcement_id", f"{kind}_quality"]]
        theirs = json.loads(gzip.decompress(answer.body))
        reports.append({"list": kind, "announcement_id": aid, "symbol": answer.symbol, "period": answer.period, "quality": quality,
                        "vendor_rows": len(theirs)})
        if not theirs or (aid, kind) not in ours:
            continue
        left = list(theirs)
        for row in ours[aid, kind].itertuples():
            if pd.isna(row.shares):
                match = next((t for t in left if vendor_name(t["HOLDER_NAME"]) == vendor_name(row.name)), None)
                seen.append({"list": kind, "announcement_id": aid, "rank": row.rank, "name": row.name, "read": False,
                             "vendor_name": match and match["HOLDER_NAME"], "vendor_shares": match and match["HOLD_NUM"]})
                continue
            same = [t for t in left if t["HOLD_NUM"] == row.shares]
            match = next((t for t in same if vendor_name(t["HOLDER_NAME"]) == vendor_name(row.name)), same[0] if same else None) or next(
                (t for t in left if vendor_name(t["HOLDER_NAME"]) == vendor_name(row.name)), None)
            if match:
                left.remove(match)
            ratio = match and match.get(VENDOR_RATIO[kind])
            seen.append({"list": kind, "announcement_id": aid, "symbol": answer.symbol, "period": answer.period, "rank": row.rank, "read": True,
                         "name": row.name, "name_sure": row.name_sure, "shares": int(row.shares), "percent": row.percent,
                         "vendor_name": match and match["HOLDER_NAME"], "vendor_shares": match and match["HOLD_NUM"], "vendor_percent": ratio,
                         "shares_equal": bool(match and match["HOLD_NUM"] == row.shares),
                         "name_equal": bool(match and vendor_name(match["HOLDER_NAME"]) == vendor_name(row.name)),
                         "percent_equal": None if kind == "free" or not match or ratio is None else abs(float(ratio) - row.percent) <= 0.0101})
    seen, reports = pd.DataFrame(seen), pd.DataFrame(reports)
    read = seen[seen["read"].astype(bool)] if len(seen) else seen
    found = {"reports_asked": len(reports), "reports_the_vendor_has": _share(reports["vendor_rows"] > 0) if len(reports) else None,
             "rows_compared": len(read)}
    for kind in LISTS:
        mine = read[read["list"].eq(kind)] if len(read) else read
        if len(mine):
            sure = mine[mine["name_sure"].astype(bool) & mine["shares_equal"].astype(bool)]
            found |= {f"{kind}_rows": len(mine), f"{kind}_shares_equal": _share(mine["shares_equal"].astype(bool)),
                      f"{kind}_names_equal": _share(sure["name_equal"].astype(bool)),
                      f"{kind}_percent_equal": _share(mine["percent_equal"].dropna().astype(bool)) if kind == "all" else None}
    missing = reports[reports["list"].eq("all") & ~reports["quality"].isin(["complete"])]
    found["reports_we_lack_that_the_vendor_has"] = int((missing["vendor_rows"] > 0).sum())
    agrees = [seen[c].map(lambda v: v is True or v is np.True_ or v == 1) for c in ("read", "shares_equal", "name_equal")] if len(read) else []
    bad = seen[~np.logical_and.reduce(agrees) | seen["percent_equal"].map(lambda v: v is False or v is np.False_)] if agrees else seen
    return found, bad


def vendor_sample(summary: pd.DataFrame, count: int, seed: int = SAMPLE_SEED) -> list[tuple[str, str, str]]:
    """The questions for ``count`` random reports of listed companies; the second list where the report should have one."""
    listed = summary[summary["listed_at_period_end"]].sort_values(["symbol", "report_period"])
    picked = listed.sample(min(count, len(listed)), random_state=seed)
    return [(VENDOR[kind], row.symbol, str(row.report_period.date())) for row in picked.itertuples()
            for kind in LISTS if kind == "all" or row.free_rows_read > 0]


def cmd_second_source(args) -> int:
    """The table against Eastmoney, which is compared with and never copied into it."""
    out, checks, rows, summary = finished(args)
    end = "" if args.sample_seed == SAMPLE_SEED else f"_seed_{args.sample_seed}"
    result, differences = out / f"second_source{end}.json", out / f"second_source_differences{end}.csv"
    if result.exists():
        raise SystemExit(f"refusing to overwrite {result}")
    wanted = vendor_sample(summary, args.sample, args.sample_seed)
    store = args.root / "top_holders_second_source" / "answers.sqlite" if not args.out else args.out / "answers.sqlite"
    if not store.exists() and not args.allow_network:
        raise SystemExit(f"{store} is missing: --allow-network asks Eastmoney")
    db = vendor_store(store)
    if args.allow_network:
        ask_vendor(db, wanted)
    answers = pd.read_sql_query("SELECT * FROM answers", db)
    db.close()
    answers = answers[[key in set(wanted) for key in zip(answers["report"], answers["symbol"], answers["period"])]]
    if len(answers) < len(wanted):
        raise SystemExit(f"{len(wanted) - len(answers)} of {len(wanted)} questions are not answered; give --allow-network")
    found, differ = compare_vendor(rows, summary, answers)
    differ.to_csv(differences, index=False, encoding="utf-8-sig")
    asked = sum(kind == VENDOR["all"] for kind, _, _ in wanted)
    gate = {**found, "limits": SECOND_SOURCE, "reports_in_the_sample": asked, "at_least": MIN_SAMPLE,
            "status": judged(found, SECOND_SOURCE) if asked >= MIN_SAMPLE else "NOT_RUN"}
    record(out, "G4_second_source" if not end else f"G4_second_source{end}", gate)
    write_json(result, {"table_sha256": checks["table_sha256"], "sample": args.sample, "seed": args.sample_seed, "store": str(store),
                        "store_sha256": hash_file(store), "differences_sha256": hash_file(differences), **gate})
    print(json.dumps(gate, ensure_ascii=False))
    return 0 if gate["status"] == "PASS" else 4


#: where the readers look: the title of the first list with a table under it, found without the program's reader
_PLACE = re.compile(r"(?:前\s*(?:10|十|1\s*0)\s*名.{0,4}股\s*东|股\s*东\s*名\s*称)(?=[\s\S]{0,400}?(?:持\s*股\s*比\s*例|比\s*例))")


def pages_for_readers(text: str, symbol: str) -> str:
    """The page with the list and the two after it, from the title on; the stock code is masked."""
    ends = [m.start() for m in re.finditer("\f", text)] + [len(text)]
    places = [m.start() for m in _PLACE.finditer(plain(text)) if len(re.findall(r"\d,\d{3}", text[m.start():m.start() + 1500])) >= 6]
    if not places:
        return ""
    start = max(0, places[0] - 100)
    end = next((e for e in ends if e > places[0]), len(text))
    later = [e for e in ends if e > end][:1]
    body = text[start:(later or [end])[0]].replace("\f", "\n----- next page -----\n")
    return body.replace(symbol[:6], "######")[:12000]


READERS = """Each file R##.txt holds the pages of one periodic report of a Chinese listed company on which its ten largest
shareholders are printed (前10名股东持股情况), as text: a table cell may be broken over several lines and over a page end.
Fill answers.csv from these files alone, the first ten rows of each list in their order:
  name      the whole name as printed, its lines joined, without marks of notes such as （注1） or a trailing /. Leave out a
            short name that the report adds for its own use: 兖矿集团有限公司（兖矿集团） and 中国南方航空集团有限公司（以下简称
            “南航集团”） are 兖矿集团有限公司 and 中国南方航空集团有限公司. A bracket that belongs to the name stays:
            （有限合伙）, （集团）, （中国）, （香港）, （LOF）
  shares    the number of shares held at the end of the period, digits only
            (a table in 万股: multiplied by 10,000)
  percent   the percentage as printed
  state     pledged, frozen, marked, several joined with "+", none (无, 不适用 or a dash), unknown (未知),
            other (another word, such as 托管), or blank (nothing at all printed in the cell; or a number above 0 without a word).
            A printed 0 says none, with a word (质押 0) and without one
  pledged   the pledged number, digits only, if one is printed; several pledges of one holder: their sum
  note      anything not clear; write "unreadable" rather than guess
The list of the ten largest holders of freely tradable shares (无限售条件) is another table: do not use it.
Where one holder has two lines for two classes of shares, write the sums in one row; the next holder follows in the next row.
Leave the rows empty for which the table has no holder.
"""


def sheet_folders(out: Path) -> tuple[Path, Path]:
    return out.with_name(f"{out.name}_for_readers"), out.with_name(f"{out.name}_reader_key")


#: causes for which nothing changed that a reader of the report could see
#: two forms that the first sheet did not mention and that the second one is drawn for
READERS_MORE = """Where the same holder is printed again on another line only because of another state (one line for 质押, one for 冻结), it is one
holder: write it in one row, once, with both states joined by "+", and go on with the next holder in the next row.
Where 无 or 不适用 stands with a number that is neither 0 nor the whole holding, write contradictory as the state and leave pledged
empty; with 0 or with the whole holding once more it says none.
Only the number of a pledge goes into pledged, never that of a freeze or a mark; and none where a number stands without a word.
A pledged number larger than the holding is written as it is printed.
Names: the characters as printed (traditional ones stay), Chinese and English parts both, a leading # may stay or go. A single
digit or mark of a note glued to the end or the start of a name (财政部2, 1深圳市…) is no part of it, nor are words of the cells
beside it (境内自然人, 国有法人, a half such as 有法人) or the class of the shares (A股, H股). Leave out a former name that the report
adds: （曾用名：…）, （原名…）, （更名前…）. A name that goes on behind a page end is written whole.
States: where the table has no column for them the state is blank. 司法冻结, 轮候冻结 and 司法再冻结 are frozen, 司法标记 is marked. One
number behind two words (质押、冻结 17,000,000) says both states, and pledged stays empty. A word with a dash or nothing behind it (质押 -) says the state, and pledged stays empty; a
word with a printed 0 (冻结 0) says none, and beside another state nothing. A number that stands alone in a column called only
质押股份数量 is a pledge; in a column 质押或冻结的股份数量 it is blank, for nobody can say which of the two it is.
无, 未知, 增 or 减 in the column of the change (报告期内增减) says nothing about the state.
Numbers: a holder's H shares on a line of their own below the A shares are added to them (958,940,400 A 股 and 2,038,000 H 股:
960,978,400). A blank or a line break inside a number does not divide it (质押 1 14,452,900 is 114,452,900). In a table in 万股 the
pledge may be printed in shares all the same: the reading that is not larger than the holding is the right one.
The table asked for is the company's own at the end of the period: not that of a subsidiary, of the year before, or the one of
holders who lend shares (参与转融通). Of more than ten rows take the first ten.
"""
_NOT_TO_BE_SEEN = r"nature$|class|whether the name is sure"


def second_sheet(out: Path, rows: pd.DataFrame, pool: pd.DataFrame, against: str) -> pd.DataFrame:
    """Reports whose first list this version reads otherwise, and others with a pledge or freeze on one of the first three holders."""
    changes = pd.read_csv(out / f"changes_against_{against}.csv", dtype={"announcement_id": str}, usecols=["announcement_id", "list", "cause"])
    changed = set(changes.loc[changes["list"].eq("all") & ~changes["cause"].str.match(_NOT_TO_BE_SEEN), "announcement_id"])
    near = rows[rows["list"].eq("all") & rows["rank"].le(3) & rows["state"].fillna("").str.contains("pledged|frozen")]
    seen = {aid for key in out.parent.glob("top_holders_*_reader_key/key.csv") for aid in pd.read_csv(key, dtype={"announcement_id": str})["announcement_id"]}
    pool = pool[~pool["announcement_id"].isin(seen)]        # no report is read twice
    groups = {"changed": pool["announcement_id"].isin(changed), "pledged_or_frozen": pool["announcement_id"].isin(set(near["announcement_id"]) - changed)}
    drawn = [pool[mask].sample(min(SECOND_SHEET_REPORTS, int(mask.sum())), random_state=SECOND_SHEET_SEED).assign(group=name) for name, mask in groups.items()]
    return pd.concat(drawn).sample(frac=1, random_state=SECOND_SHEET_SEED)      # the readers do not know which is which


def cmd_sheet(args) -> int:
    """``top_holders_<tag>_for_readers/`` for blind readers; the program's answers go to ``..._reader_key``."""
    out, _, rows, summary = finished(args)
    folder, key = sheet_folders(out)
    partial_folder, partial_key = (base.unfinished_folder(path, "move it aside") for path in (folder, key))
    pool = summary[summary["listed_at_period_end"] & summary["all_rows_read"].gt(0)].sort_values(["symbol", "report_period"])
    picked = second_sheet(out, rows, pool, args.against) if args.against else pool.sample(
        min(SHEET_REPORTS, len(pool)), random_state=SHEET_SEED).assign(group="random")
    picked = picked.assign(row_id=[f"R{n:02d}" for n in range(1, len(picked) + 1)],
                           read_from=["stored" if s == "stored" else "fetched" for s in picked["read_from"]])
    texts = base.holder_read_texts(args.root, picked)
    partial_folder.mkdir(parents=True)
    partial_key.mkdir(parents=True)
    empty = []
    for row in picked.itertuples():
        body = pages_for_readers(texts[row.announcement_id], row.symbol)
        empty += [row.row_id] * (not body)
        (partial_folder / f"{row.row_id}.txt").write_text(f"{row.report_type} {row.report_period.date()}\n\n{body}\n", encoding="utf-8")
    pd.DataFrame([{"row_id": r, "rank": k, "name": "", "shares": "", "percent": "", "state": "", "pledged": "", "note": ""}
                  for r in picked["row_id"] for k in range(1, 11)]).to_csv(partial_folder / "answers.csv", index=False, encoding="utf-8-sig")
    (partial_folder / "README.txt").write_text(READERS + (READERS_MORE if args.against else ""), encoding="utf-8")
    answers = picked[["row_id", "group", "announcement_id", "symbol", "report_period", "report_type"]].merge(
        rows[rows["list"].eq("all")].drop(columns=["symbol", "report_period", "report_type"]), on="announcement_id")
    answers.to_csv(partial_key / "key.csv", index=False, encoding="utf-8-sig")
    write_json(partial_key / "key.json", {"seed": SECOND_SHEET_SEED if args.against else SHEET_SEED, "reports": len(picked),
                                          "drawn": picked["group"].value_counts().to_dict(), "table": str(out), "without_an_excerpt": empty,
                                          "table_sha256": hash_file(out / "holders.parquet"), "key_sha256": hash_file(partial_key / "key.csv")})
    partial_key.rename(key)
    partial_folder.rename(folder)                   # the readers' folder appears last, and complete
    print(json.dumps({"folder": str(folder), "key": str(key), "reports": len(picked), "without_an_excerpt": empty}, ensure_ascii=False))
    return 0


FIELDS = ["name", "shares", "percent", "state", "pledged", "note"]


def _digits(value) -> float | None:
    text = re.sub(r"[^\d.]", "", "" if pd.isna(value) else str(value))
    return float(text) if re.search(r"\d", text) else None


def _states(value, pledged=None) -> frozenset:
    """The words of a state as they are compared; a pledge of 0 and a 0 without a word are no pledge (``READERS``)."""
    named = "blank" if pd.isna(value) or not str(value).strip() else str(value).strip().lower()
    named = {"no_column": "blank", "number_without_a_word": "blank"}.get(named, named)
    words = frozenset(part.strip() for part in named.split("+"))
    if _digits(pledged) == 0:
        words = words - {"pledged", "blank"} or frozenset({"none"})
    return words


def _as_compared(name) -> str:
    """A name as the readers' instructions want it, whichever side it comes from."""
    return name_key(without_short_name(re.sub(r"\s+", " ", str(name)).strip()))


def reading_of(row) -> dict | None:
    """What one answer says, in the spelling in which answers are compared; None where it is marked unreadable."""
    if any("unreadable" in str(getattr(row, field)).lower() for field in FIELDS):
        return None
    return {"numbers": (_digits(row.shares), _digits(row.percent)), "names": "" if pd.isna(row.name) else _as_compared(row.name),
            "states": (_states(row.state, row.pledged), _digits(row.pledged) or None)}


def load_answers(path: Path, wanted: pd.DataFrame) -> dict:
    """{(row_id, rank): answer} of one filled sheet, which must hold every row asked for exactly once."""
    filled = pd.read_csv(path, dtype=str)
    filled.columns = [c.strip() for c in filled.columns]
    if lacking := {"row_id", "rank", *FIELDS} - set(filled.columns):
        raise SystemExit(f"{path} has no column {sorted(lacking)}")
    filled["rank"] = filled["rank"].astype(int)
    asked, got = set(zip(wanted["row_id"], wanted["rank"].astype(int))), list(zip(filled["row_id"], filled["rank"]))
    if len(got) != len(set(got)) or asked - set(got):
        raise SystemExit(f"{path}: {len(asked - set(got))} rows asked for are missing, {len(got) - len(set(got))} stand twice")
    # "name" is a column here and an attribute of every pandas row
    return {(r["row_id"], r["rank"]): argparse.Namespace(**{f: r[f] for f in FIELDS}) for r in filled.to_dict("records") if (r["row_id"], r["rank"]) in asked}


def judge_reading(key: pd.DataFrame, readings: dict) -> tuple[dict, pd.DataFrame]:
    """(how many rows of the table differ from the ``readings``, those rows). A row we did not read is lacking, not wrong."""
    wrong, listed = {"numbers": 0, "names": 0, "states": 0}, []
    counts = {"rows_judged": 0, "rows_we_did_not_read": 0, "names_we_call_unsure": 0}
    ours = {(r["row_id"], int(r["rank"])): r for r in key.to_dict("records")}
    for place, read in readings.items():
        row, there = ours.get(place), read["numbers"] != (None, None) or bool(read["names"])
        if row is None or pd.isna(row["shares"]):
            counts["rows_we_did_not_read"] += there
            continue
        counts["rows_judged"] += 1
        counts["names_we_call_unsure"] += not row["name_sure"]
        mine = {"numbers": (float(row["shares"]), float(row["percent"])), "names": _as_compared(row["name"]),
                "states": (_states(row["state"], row["pledged_shares"]), _digits(row["pledged_shares"]) or None)}
        differs = {k: mine[k] != read[k] and (k != "names" or bool(row["name_sure"])) for k in wrong}
        for k in wrong:
            wrong[k] += differs[k]
        if any(differs.values()):
            listed.append({"row_id": place[0], "rank": place[1], "announcement_id": row["announcement_id"], "wrong": "+".join(k for k in wrong if differs[k]),
                           **{f"table_{k}": row[k] for k in ("name", "shares", "percent", "state", "pledged_shares")},
                           **{f"read_{k}": str(read[k]) for k in wrong}})
    return counts | {"wrong": wrong}, pd.DataFrame(listed)


def cmd_read(args) -> int:
    """Gate 5 from two readers who do not know of each other.

    A row on which both agree is the reading. Where they differ, or one calls the row unreadable, a third reader decides, who
    gets the excerpts and an empty ``arbiter.csv`` (``..._for_arbiter/``), neither the two answers nor the table's values.
    """
    out, _, rows, _ = finished(args)
    drawn_from = out.with_name(f"top_holders_{args.sheet_of}") if args.sheet_of else out
    (folder, key_folder), third = sheet_folders(drawn_from), out.with_name(f"{out.name}_for_arbiter")
    if len(args.answers or []) != 2:
        raise SystemExit("read needs --answers with the files of two readers")
    drawn = json.loads((key_folder / "key.json").read_text(encoding="utf-8"))
    if hash_file(key_folder / "key.csv") != drawn["key_sha256"] or drawn["table_sha256"] != hash_file(drawn_from / "holders.parquet"):
        raise SystemExit("the key is not the one that was drawn from this table")
    key = pd.read_csv(key_folder / "key.csv", dtype={"announcement_id": str})
    if args.sheet_of:                               # the same reports with the values of this version
        key = key[["row_id", "announcement_id"]].drop_duplicates().merge(rows[rows["list"].eq("all")], on="announcement_id")
    chosen = "drawn" in drawn and "random" not in drawn["drawn"]
    sheet = pd.read_csv(folder / "answers.csv", dtype=str)[["row_id", "rank"]]
    one, two = (load_answers(path, sheet) for path in args.answers)
    first, second = ({place: reading_of(row) for place, row in answers.items()} for answers in (one, two))
    open_rows = [place for place in first if first[place] is None or first[place] != second[place]]
    differ = {k: sum(bool(first[p] and second[p]) and first[p][k] != second[p][k] for p in first) for k in ("numbers", "names", "states")}
    limits = SECOND_MAX_WRONG if chosen else {"numbers": MAX_WRONG_NUMBERS, "names": MAX_WRONG_NAMES, "states": MAX_WRONG_STATES}
    gate = {"sheet": str(folder), "rows": len(first), "wrong_rows_allowed": limits, "readers": [{"answers": str(p), "sha256": hash_file(p)} for p in args.answers],
            "rows_for_the_third_reader": len(open_rows), "rows_in_which_the_two_differ": differ,
            "rows_one_of_them_calls_unreadable": sum(first[p] is None or second[p] is None for p in first)}
    readings = {place: read for place, read in first.items() if place not in set(open_rows)}
    if open_rows and not args.arbiter:
        if not third.exists():
            third.mkdir()
            for row_id in sorted({place[0] for place in open_rows}):
                (third / f"{row_id}.txt").write_bytes((folder / f"{row_id}.txt").read_bytes())
            (third / "README.txt").write_text((folder / "README.txt").read_text(encoding="utf-8").replace("answers.csv", "arbiter.csv"), encoding="utf-8")
            pd.DataFrame([{"row_id": a, "rank": b, **dict.fromkeys(FIELDS, "")} for a, b in sorted(open_rows)]).to_csv(
                third / "arbiter.csv", index=False, encoding="utf-8-sig")
        gate |= {"status": "NOT_RUN", "waits_for": str(third / "arbiter.csv")}
    else:
        unreadable = []
        if open_rows:
            asked = pd.DataFrame(open_rows, columns=["row_id", "rank"])
            decided = {place: reading_of(row) for place, row in load_answers(args.arbiter, asked).items()}
            unreadable = sorted(place for place, read in decided.items() if read is None)
            readings |= {place: read for place, read in decided.items() if read is not None}
            gate["third_reader"] = {"answers": str(args.arbiter), "sha256": hash_file(args.arbiter)}
        found, bad = judge_reading(key, readings)
        bad.to_csv(out / f"reader_differences{'_chosen' if chosen else ''}.csv", index=False, encoding="utf-8-sig")
        gate |= found | {"unreadable_for_the_third_too": [f"{a} {b}" for a, b in unreadable], "unreadable_rows_allowed": MAX_UNREADABLE}
        gate["status"] = "NOT_RUN" if len(unreadable) > MAX_UNREADABLE else (
            "FAIL" if any(found["wrong"][k] > limit for k, limit in limits.items()) else "PASS")
    record(out, "G5_blind_reading_of_chosen_lists" if chosen else "G5_blind_reading", gate)
    print(json.dumps(gate, ensure_ascii=False))
    return 4 if gate["status"] == "FAIL" else 0


def why_different(old: pd.DataFrame, new: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """The rows of two versions that differ, one line and one cause each; ``before`` and ``after`` are the summaries."""
    key, columns = ["announcement_id", "list", "rank"], ["name", "name_sure", "nature", "holder_class", "shares", "percent", "restricted_shares",
                                                       "state", "pledged_shares", "frozen_shares", "marked_shares", "state_shares"]
    both = old[key + columns].merge(new[key + columns + ["class_basis"] * ("class_basis" in new)].rename(columns={"class_basis": "class_basis_new"}), on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    differ = {c: ~(both[f"{c}_old"].eq(both[f"{c}_new"]) | (both[f"{c}_old"].isna() & both[f"{c}_new"].isna())).fillna(False).astype(bool)
              for c in columns}
    both = both[np.logical_or.reduce(list(differ.values())) | both["_merge"].ne("both")]
    differ = {c: mask.loc[both.index].to_numpy() for c, mask in differ.items()}
    quality = []
    for summary in (before, after):
        long = pd.concat([summary[["announcement_id", f"{k}_quality"]].set_axis(["announcement_id", "quality"], axis=1).assign(list=k) for k in LISTS])
        quality.append(both[["announcement_id", "list"]].merge(long, on=["announcement_id", "list"], how="left")["quality"].to_numpy())
    more = pd.concat([after[["announcement_id", f"{k}_lines_repeated", "symbol"]].set_axis(["announcement_id", "repeated", "symbol"], axis=1).assign(list=k)
                      for k in LISTS]) if "all_lines_repeated" in after else pd.DataFrame(columns=["announcement_id", "list", "repeated", "symbol"])
    more = both[["announcement_id", "list"]].merge(more, on=["announcement_id", "list"], how="left")
    repeated, beijing = more["repeated"].fillna(0).gt(0).to_numpy(), more["symbol"].fillna("").str.endswith(".BJ").to_numpy()
    numbers = np.logical_or.reduce([differ[c] for c in ("shares", "percent", "restricted_shares")]) | both["_merge"].ne("both").to_numpy()
    states = np.logical_or.reduce([differ[c] for c in columns if c.startswith("state") or c.split("_")[0] in ("pledged", "frozen", "marked")])
    inside = np.array([isinstance(a, str) and isinstance(b, str) and b != "" and b in a for a, b in zip(both["name_old"], both["name_new"])])
    was, now = both["state_old"].fillna("").to_numpy(), both["state_new"].fillna("").to_numpy()
    inside |= np.array([isinstance(a, str) and isinstance(b, str) and b != "" and name_key(b) in name_key(a) for a, b in zip(both["name_old"], both["name_new"])])
    restricted = differ["restricted_shares"] & ~differ["shares"] & ~differ["percent"] & both["_merge"].eq("both").to_numpy()
    basis = both["class_basis_new"].fillna("").to_numpy() if "class_basis_new" in both else np.full(len(both), "")
    house = both["holder_class_new"].isin(HONG_KONG).to_numpy() & both["holder_class_old"].isin(HONG_KONG).to_numpy()
    cause = np.select([quality[0] != quality[1], repeated, numbers & beijing, restricted, numbers, differ["name"] & inside, differ["name"],
                       states & (now == "contradictory"), states & (was == "blank"), states & beijing, states & ~differ["state"], states,
                       differ["name_sure"], differ["nature"], house, basis == "earlier_report"],
                      ["the list is read otherwise: " + pd.Series(quality[0]).astype(str) + " -> " + pd.Series(quality[1]).astype(str),
                       "a holder on several lines counts once", "Beijing: numbers of the start of the period or of the next row",
                       "restricted shares: a word in the column of the change, or the column of the pledge",
                       "other rows or numbers in a list of the same quality", "marks beside the name taken off", "another name",
                       "none printed with a number", "a state behind a mark, or broken in two", "Beijing: the number of the next row was a pledge",
                       "number of the state", "state of the pledge", "whether the name is sure", "nature", "class: the clearing house in Hong Kong",
                       "class: as in the report before"], "class: the name decides")
    return both.drop(columns="_merge").assign(cause=cause)


def cmd_differences(args) -> int:
    out, _, rows, summary = finished(args)
    earlier = args.root / f"top_holders_{args.against}"
    found = why_different(pd.read_parquet(earlier / "holders.parquet"), rows, pd.read_parquet(earlier / "summary.parquet"), summary)
    path = out / f"changes_against_{args.against}.csv"
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    found.to_csv(path, index=False, encoding="utf-8-sig")
    print(json.dumps({"rows_that_differ": len(found), "by_cause": found["cause"].value_counts().to_dict(), "sha256": hash_file(path)},
                     ensure_ascii=False, indent=1))
    return 0


COMMANDS = {"build": cmd_build, "second-source": cmd_second_source, "sheet": cmd_sheet, "read": cmd_read, "differences": cmd_differences,
            "largest": cmd_largest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--root", type=Path, default=base.DEFAULT_ROOT)
    parser.add_argument("--version", default=base.VERSION, help="the report tables that name the first reports")
    parser.add_argument("--tag", required=True, help="names the output, e.g. v1")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--rehearse", type=int, help="build: only this many random reports, to --out")
    parser.add_argument("--seed", type=int, default=0, help="build --rehearse: which random reports")
    parser.add_argument("--out", type=Path, help="write a rehearsal here instead of into the root")
    parser.add_argument("--sample", type=int, default=SAMPLE_REPORTS, help="second-source: reports to compare")
    parser.add_argument("--sample-seed", type=int, default=SAMPLE_SEED, help="second-source: another sample than the gate's")
    parser.add_argument("--allow-network", action="store_true", help="second-source: allow the requests")
    parser.add_argument("--against", help="differences, sheet: the tag of the earlier version")
    parser.add_argument("--sheet-of", help="read: the tag of the earlier version for which the sheet was drawn")
    parser.add_argument("--answers", type=Path, nargs="*", help="read: the filled answers.csv of the two readers; largest: the filled largest_changes.csv")
    parser.add_argument("--arbiter", type=Path, help="read: the filled arbiter.csv of the third reader")
    args = parser.parse_args()
    return COMMANDS[args.command](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
