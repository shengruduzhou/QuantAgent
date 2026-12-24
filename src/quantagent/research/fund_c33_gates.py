"""FUND_C33 section 8: the data gates that look at statements, coverage and readings.

Each function returns ``{"passed": bool, ...}`` with the numbers behind the answer. None
reads a price or a return. Gates 4 and 6 need the audited power study and live in the runner.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare.slow_characteristics import READINGS, item_readings, quarter_number
from quantagent.data.manifest import hash_file
from quantagent.research.fund_c33 import ITEMS, LAST_DAY, Books, Market

# gate 1
CUTS = ("2017-06-30", "2019-04-26", "2021-10-29", "2024-05-10")
PANELS = ("slow_characteristics", "slow_characteristics_restated")
TABLES = ("periodic_reports", "first_reported_values", "pit_statements", *PANELS)
# gate 2
MIN_SCORED_DAY, MIN_SCORED_PART, MIN_YEAR_NAMES = 0.85, 0.70, 200
# gate 3
CORRECTIONS = ("corrected_version", "report_correction", "accounting_error_correction")
LAST_CORRECTION_SIGNAL, WINDOW_MONTHS, MAX_GAP = pd.Timestamp("2023-08-31"), 24, 0.05
# gate 5
VENDOR_FACTOR, NEIGHBOUR_FACTOR, MAX_ILLEGIBLE, RANDOM_NO_VENDOR = 1.5, 5.0, 0.0005, 100
#: the random samples of the whole table: (rows, seed, wrong rows allowed); there is no third
SAMPLES = ((400, 1, 2), (800, 2, 4))
UNITS = {"元": 1.0, "千元": 1e3, "万元": 1e4, "百万元": 1e6, "亿元": 1e8}
LIST_COLUMNS = ["row_id", "symbol", "report_period", "report_type", "field", "announcement_id", "document_url"]
ANSWER_COLUMNS = ["row_id", "filing_value", "printed", "unit", "quote", "note"]
#: what is kept of the whole table when a sample is drawn from it
DRAWN_COLUMNS = ["row_id", "symbol", "report_period", "available_at", "value"]


def gate1_dates(folder: Path, tag: str = "v1") -> dict:
    """Every table the test reads is published, was rebuilt at every cut without a difference, and holds no look-ahead."""
    report_file = folder / f"truncation_report_{tag}.json"
    rebuilt = json.loads(report_file.read_text()).get("tables", {}) if report_file.exists() else {}
    out, problems = {}, []
    for name in TABLES:
        path = folder / f"{name}.parquet"
        manifest = path.with_suffix(".manifest.json")
        recorded = json.loads(manifest.read_text()) if manifest.exists() else {}
        digest, report = hash_file(path) if path.exists() else "", rebuilt.get(name, {})
        cuts = {c: report.get("cuts", {}).get(c, {}) for c in CUTS}
        checks = {"published": bool(digest) and digest in recorded.get("content_hashes", {}).values(),
                  "dates_ok": recorded.get("pit_violation_count") == 0, "rebuild_of_this_file": bool(digest) and report.get("sha256") == digest,
                  "every_cut_compared": all((c.get("rows") or 0) > 0 for c in cuts.values()),
                  "no_difference": all(c.get("differences") == 0 for c in cuts.values())}
        if name in PANELS and digest:
            f = pd.read_parquet(path, columns=["trade_date", "fundamentals_available_at"])
            checks |= {"nothing_after_the_signal": not (f["fundamentals_available_at"] > f["trade_date"]).any(),
                       "nothing_after_the_last_day": not (f["trade_date"] > LAST_DAY).any()}
        problems += [f"{name}: {k}" for k, ok in checks.items() if not ok]
        out[name] = {"sha256": digest, "rows_compared": {c: v.get("rows") for c, v in cuts.items()}}
    return {"passed": not problems, "problems": problems, "tables": out}


def later_delisted(market: Market, master: pd.DataFrame) -> np.ndarray:
    gone = master.drop_duplicates("symbol").set_index("symbol")["delisting_date"].reindex(market.symbols)
    return (pd.to_datetime(gone) <= LAST_DAY).to_numpy()


def gate2_coverage(market: Market, books: Books, items: dict[str, np.ndarray], master: pd.DataFrame) -> dict:
    """Share of the names eligible without a score that have one: by day, size third, industry, later delisted.

    Days include the extension signal; pooled shares use the 115 signals of the sample.
    """
    row, column = np.nonzero(market.eligible)
    cap = market.cap[row, column]
    f = pd.DataFrame({"t": row, "year": market.signals.year[row], "scored": books.use[row, column],
                      "industry": np.array(market.industries, object)[market.industry[row, column]],
                      "gone": later_delisted(market, master)[column]})
    edges = pd.Series(cap).groupby(row).quantile([1 / 3, 2 / 3]).unstack()
    f["third"] = 1 + (cap > edges[1 / 3].to_numpy()[row]).astype(int) + (cap > edges[2 / 3].to_numpy()[row])
    for name in ITEMS:
        f[name] = np.isfinite(items[name][row, column])
    day, third = f.groupby("t")["scored"].mean(), f.groupby(["t", "third"])["scored"].mean()
    f = f[f["t"] < len(market.signals) - 1]
    industry = f.groupby("industry")["scored"].mean()
    gone = f[f["gone"]]
    gone_year = gone.groupby("year")["scored"].agg(["size", "mean"])
    enough = gone_year[gone_year["size"] >= MIN_YEAR_NAMES]["mean"]
    checks = {"every_day": bool((day >= MIN_SCORED_DAY).all()), "every_size_third": bool((third >= MIN_SCORED_PART).all()),
              "every_industry": bool((industry >= MIN_SCORED_PART).all()),
              "later_delisted": bool(len(gone)) and gone["scored"].mean() >= MIN_SCORED_PART and bool((enough >= MIN_SCORED_PART).all())}
    return {"passed": all(checks.values()), "checks": checks, "lowest_day": [str(market.signals[day.idxmin()].date()), float(day.min())],
            "mean_day": float(day.mean()), "lowest_size_third": {int(k): float(v) for k, v in third.groupby(level=1).min().items()},
            "industries": industry.sort_values().round(4).to_dict(),
            "later_delisted": {"names": int(later_delisted(market, master).sum()), "name_months": int(len(gone)),
                               "share": float(gone["scored"].mean()) if len(gone) else None,
                               "by_year": {int(y): [int(r["size"]), round(float(r["mean"]), 4)] for y, r in gone_year.iterrows()}},
            "items_by_year": f.groupby("year")[["scored", *ITEMS]].mean().round(4).to_dict("index")}


def gate3_missingness(market: Market, books: Books, events: pd.DataFrame) -> dict:
    """Does a missing score foretell a later correction? Missing rate of names corrected within 24 months, less the rest."""
    use = np.flatnonzero(market.signals <= LAST_CORRECTION_SIGNAL)
    row, column = np.nonzero(market.eligible[use])
    missing = ~books.use[use][row, column]
    known = events[events["event_kind"].isin(CORRECTIONS) & events["ann_date"].notna() & (events["ann_date"] <= LAST_DAY)]

    def corrected(kinds) -> np.ndarray:
        out = np.zeros((len(use), len(market.symbols)), bool)
        dates = known[known["event_kind"].isin(kinds)].groupby("symbol")["ann_date"]
        for symbol, group in dates:
            j = market.symbols.get_indexer([symbol])[0]
            if j >= 0:
                days = np.sort(group.to_numpy())
                start = market.signals[use]
                out[:, j] = (np.searchsorted(days, (start + pd.DateOffset(months=WINDOW_MONTHS)).to_numpy(), side="right")
                             > np.searchsorted(days, start.to_numpy(), side="right"))
        return out[row, column]

    result = {}
    for name, kinds in (("any", CORRECTIONS), *((k, (k,)) for k in CORRECTIONS)):
        hit = corrected(kinds)
        if not hit.any() or hit.all():
            result[name] = {"name_months": int(hit.sum()), "gap": None}
            continue
        result[name] = {"name_months": int(hit.sum()), "missing": float(missing[hit].mean()),
                        "missing_rest": float(missing[~hit].mean()), "gap": float(missing[hit].mean() - missing[~hit].mean())}
    decisive = [result[k]["gap"] for k in ("any", "accounting_error_correction")]
    return {"passed": all(g is not None and abs(g) <= MAX_GAP for g in decisive), "name_months": int(len(row)), **result}


# -- gate 5 --------------------------------------------------------------------

def readings_used(market: Market, books: Books, items: dict[str, np.ndarray], panel: pd.DataFrame) -> pd.DataFrame:
    """(symbol, field, quarter) of every reading that entered a score of a name in the books."""
    newest = panel[["symbol", "trade_date", "report_period"]].dropna()
    row, column = market.signals.get_indexer(newest["trade_date"]), market.symbols.get_indexer(newest["symbol"])
    ok = (row >= 0) & (column >= 0)
    newest, row, column = newest[ok], row[ok], column[ok]
    keep = books.use[row, column]
    f = pd.DataFrame({"symbol": newest["symbol"].to_numpy(), "quarter": quarter_number(newest["report_period"]).to_numpy(),
                      **{name: np.isfinite(items[name][row, column]) for name in ITEMS}})[keep]
    parts = []
    for quarter, group in f.groupby("quarter"):
        for name, legs in item_readings(int(quarter)).items():
            symbols = group.loc[group[name], "symbol"].unique()
            parts += [pd.DataFrame({"symbol": symbols, "field": field, "quarter": q}) for field, q in legs]
    return pd.concat(parts).drop_duplicates().sort_values(["symbol", "field", "quarter"]).reset_index(drop=True)


def _long(frame: pd.DataFrame, value: str, keep: tuple[str, ...] = ()) -> pd.DataFrame:
    f = frame.assign(quarter=quarter_number(frame["report_period"])).melt(["symbol", "quarter", *keep], list(READINGS), "field", value)
    return f.dropna(subset=[value])


def _far(a: pd.Series, b: pd.Series, factor: float) -> pd.Series:
    """Opposite signs, or more than ``factor`` times apart. A missing side is not a finding here."""
    low, high = np.minimum(a.abs(), b.abs()), np.maximum(a.abs(), b.abs())
    return a.notna() & b.notna() & ((a * b < 0) | (high > factor * low))


def row_id(announcement_id: str, field: str) -> str:
    """Name of one reading; the same after a rebuild of the tables."""
    return hashlib.sha256(f"{announcement_id}|{field}".encode()).hexdigest()[:16]


def readings_table(readings: pd.DataFrame, income: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    """Every first-reported value of a Shanghai or Shenzhen share up to the last day, with the vendor's figure beside it."""
    f = readings[readings["symbol"].str.endswith((".SH", ".SZ")) & (readings["available_at"] <= LAST_DAY)]
    f = f.rename(columns={"announcementId": "announcement_id"}).astype({"announcement_id": str})
    first = _long(f, "value", ("report_period", "report_type", "available_at", "announcement_id", "document_url"))
    vendor = _long(income[["symbol", "report_period", "net_profit_parent"]].merge(
        balance[["symbol", "report_period", "equity_parent", "total_assets"]], how="outer"), "vendor_value")
    keys = ["symbol", "field", "quarter"]
    table = first.merge(vendor, on=keys, how="left", validate="one_to_one").sort_values(keys)
    kind = [table["symbol"], table["field"], table["quarter"] % 4]      # the same type of report of the same company
    before, after = table.groupby(kind)["value"].shift(1), table.groupby(kind)["value"].shift(-1)
    table["neighbour_far"] = (_far(table["value"], before, NEIGHBOUR_FACTOR) | _far(table["value"], after, NEIGHBOUR_FACTOR)
                              | (before.isna() & after.isna()))
    return table.assign(row_id=[row_id(*x) for x in zip(table["announcement_id"], table["field"])],
                        report_period=pd.to_datetime(table["report_period"]).dt.date.astype(str)).reset_index(drop=True)


def draw(table: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """The ``n`` readings with the smallest sha256(seed | announcement id | field)."""
    order = [hashlib.sha256(f"{seed}|{a}|{f}".encode()).hexdigest() for a, f in zip(table["announcement_id"], table["field"])]
    return table.iloc[np.argsort(order, kind="stable")[:n]]


def numbers_to_check(used: pd.DataFrame, table: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    """The suspicious readings behind the scores, 100 at random of those without a vendor figure, and every value of
    the table that was entered by hand, used or not. With our values.
    """
    mine = used.merge(table, on=["symbol", "field", "quarter"], how="left", validate="one_to_one")
    if mine["value"].isna().any():
        raise ValueError("a score rests on a reading that is not in the table of first-reported values")
    without = mine[mine["vendor_value"].isna()]
    parts = {"differs_from_vendor": mine[_far(mine["value"], mine["vendor_value"], VENDOR_FACTOR)],
             "no_vendor_far_from_neighbours": without[without["neighbour_far"]],
             "no_vendor_random": draw(without, RANDOM_NO_VENDOR, SAMPLES[0][1]),
             "entered_by_hand": table[table["row_id"].isin(corrected_values(corrections).dropna().index)]}
    return pd.concat([f.assign(check=name) for name, f in parts.items()], ignore_index=True)


def _plain(text) -> str:
    """One spelling for digits, signs, brackets and blanks; no thousands separators."""
    text = "" if pd.isna(text) else unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", re.sub("[−–—‐‑]", "-", text).replace(",", "")).strip()


def read_answer(row) -> tuple[str, float, float]:
    """(status, value in CNY, size of the last printed digit in CNY) of one answer.

    ``answered`` needs a figure that stands in the quoted line beside its label and that gives
    ``filing_value`` in the named unit. ``illegible``: no value, with a note. Else ``missing`` or ``invalid``.
    """
    value = pd.to_numeric(row["filing_value"], errors="coerce")
    if pd.isna(value):
        blank = _plain(row["filing_value"]) == ""
        return ("illegible" if blank and _plain(row["note"]) else "missing" if blank else "invalid"), np.nan, np.nan
    printed, quote = _plain(row["printed"]), _plain(row["quote"])
    unit = UNITS.get(_plain(row["unit"]).replace("人民币", ""))
    number = re.fullmatch(r"([-(]*)(\d+)(?:\.(\d+))?\)?", printed.replace(" ", ""))
    stands = re.search(rf"(?<![\d.]){re.escape(printed)}(?![\d]|\.\d)", quote) if printed else None
    if number is None or unit is None or not stands or len(re.findall(r"[^\W\d_]", quote)) < 2:
        return "invalid", np.nan, np.nan
    step = unit * 10.0 ** -len(number[3] or "")
    figure = float(f"{number[2]}.{number[3] or 0}") * unit * (-1 if number[1] else 1)
    if abs(figure - value) > 0.5 * step + 1e-9 * abs(value):
        return "invalid", np.nan, np.nan
    return "answered", float(value), step


def corrected_values(corrections: pd.DataFrame) -> pd.Series:
    """The hand corrections by row id; a removed reading is NaN."""
    return pd.Series([float(v) if v else np.nan for v in corrections["value"]], dtype=float,
                     index=[row_id(a, f) for a, f in zip(corrections["announcement_id"], corrections["field"])])


def changed_without_correction(drawn: pd.DataFrame, table: pd.DataFrame, corrections: pd.DataFrame) -> list[str]:
    """Readings that are not what they were when the sample was drawn, and not what a correction row says either."""
    then, now, by_hand = drawn.set_index("row_id"), table.set_index("row_id"), corrected_values(corrections)
    both = then.index.intersection(now.index)
    a, b = then.loc[both], now.loc[both]
    moved = both[(a[DRAWN_COLUMNS[1:-1]] != b[DRAWN_COLUMNS[1:-1]]).any(axis=1)]
    changed = both[a["value"] != b["value"]].union(then.index.symmetric_difference(now.index))
    value, wanted = now["value"].reindex(changed), by_hand.reindex(changed)
    explained = changed.isin(by_hand.index) & (value.eq(wanted) | (value.isna() & wanted.isna())).to_numpy()
    return sorted({*moved, *changed[~explained]})


def gate5_numbers(listed: pd.DataFrame, samples: list[pd.DataFrame], table: pd.DataFrame, answers: pd.DataFrame, ever_listed: set[str],
                  counted: list[dict], drawn: pd.DataFrame, corrections: pd.DataFrame) -> dict:
    """Section 8.5. ``samples`` hold the values of the table each was drawn from, ``drawn`` all readings of the last of these
    tables; ``table`` is the current one. A sample is counted once: what ``counted`` holds for it stands.
    """
    if list(answers.columns) != ANSWER_COLUMNS:
        raise ValueError(f"the answers must have the columns {ANSWER_COLUMNS}")
    if answers["row_id"].duplicated().any() or not set(answers["row_id"]) <= ever_listed:
        raise ValueError("an answer is given twice, or for a row that was never on a list")
    read = pd.DataFrame([read_answer(r) for r in answers.to_dict("records")], columns=["status", "filing", "step"], index=answers["row_id"])
    must = set(listed["row_id"]).union(*(s["row_id"] for s in samples))
    done = set(read.index[read["status"].isin(["answered", "illegible"])])
    removed = corrected_values(corrections[corrections["field"].isin(READINGS)]).isna()
    out = {"passed": False, "listed": listed["check"].value_counts().to_dict(), "removed_by_hand": int(removed.sum()),
           "samples": counted, "not_answered": sorted(must - done)[:20],
           "not_answered_count": len(must - done), "invalid_answers": int(read["status"].eq("invalid").sum()), "readings_in_table": len(table)}
    if must - done:                              # no comparison before all answers are in: nobody learns which ones to change
        return out

    def differs(values: pd.Series) -> pd.Series:
        a = read.reindex(values.index)
        return a["status"].eq("answered") & ~((values - a["filing"]).abs() <= a["step"] + 1e-9 * values.abs())

    unread, counted = read["status"].eq("illegible"), list(counted)
    for number in range(len(counted) + 1, len(samples) + 1):
        value = samples[number - 1].set_index("row_id")["value"]
        wrong = value.index[differs(value) | unread.reindex(value.index)]      # what nobody can read is not known to be right
        counted.append({"number": number, "rows": len(value), "wrong": len(wrong), "allowed": SAMPLES[number - 1][2], "wrong_rows": sorted(wrong)})
    now = table.set_index("row_id")["value"]
    wrong_now, last = differs(now[now.index.isin(read.index)]), counted[-1]
    by_hand = corrected_values(corrections).index
    unsettled = [i for s, c in zip(samples, counted) for i, v in s.set_index("row_id")["value"].reindex(c["wrong_rows"]).items()
                 if now.get(i) == v and i not in by_hand]
    changed = changed_without_correction(drawn, table, corrections)
    checks = {"no_wrong_value_left": not wrong_now.any(), "no_illegible_value_left": not now.index.isin(unread.index[unread]).any(),
              "few_illegible": int(unread.sum()) <= MAX_ILLEGIBLE * len(table),
              "random_sample": last["rows"] >= min(SAMPLES[len(samples) - 1][0], len(table)) and last["wrong"] <= last["allowed"],
              "wrong_sample_rows_settled": not unsettled, "only_corrections_since_the_draw": not changed}
    return {**out, "passed": all(checks.values()), "checks": checks, "samples": counted, "wrong_values_left": wrong_now.index[wrong_now].tolist()[:200],
            "illegible": int(unread.sum()), "unsettled": unsettled, "changed_without_correction": changed[:20], "changed_count": len(changed)}


__all__ = ["changed_without_correction", "gate1_dates", "gate2_coverage", "gate3_missingness", "gate5_numbers", "draw", "later_delisted", "numbers_to_check",
           "read_answer", "readings_table", "readings_used", "row_id"]
