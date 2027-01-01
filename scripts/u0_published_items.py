"""The table of the published trading characteristics (``factors.published_items``) and its checks.

  build   one float32 array for each item, stocks x sessions from 2016-01-04 to 2025-08-29, into <data>/u0/published_items_v2/;
          refused when the names are not those of the item-by-item table (--catalogue)
  check   P0 to P3, the figures of P4, and P6 to checks.json beside them; when P0, P1 and P2 pass, the manifest without which nothing can be loaded; proof.json last
  gates   P0 to P6 to gates.json, which a study reads beside the hash of the table. It passes when somebody has read the extremes: --causes is a json file
          {"checks_sha256": of the checks.json that was read, "items": {name: {"cause": why its values are that far out, "fault": whether one of them is wrong}}};
          without it P4 is null and gates.json waits: it may be written again. With it the comparison with the first table must be there and have passed
          (u0_published_items_compare.py, compared.json)

P0 the inputs are those of ``fields.build`` · P1 the plain program of u0_published_items_plain.py on random stock-days,
with more of them from young stocks and from windows with a halt that has no rows · P2 the same from
files cut on four days, whose values are kept in cut_days.parquet: control 3 of ALPHA_C37 ranks and scores those · P3 coverage in the universe that is scored ·
P4 quantiles and extremes there · P5 three companies by hand · P6 items that say the same.
No return after a signal day is read, nothing is judged. A finished table or proof is never overwritten; what a stopped run left behind is, so do not start two at once.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from quantagent.data.manifest import DataManifest, hash_file, utc_now_iso
from quantagent.factors import fields
from quantagent.factors import published_items as pi
from scripts import u0_cut_days as cut_days
from scripts.u0_cut_days import DATA, LIMIT, PROOF, REBUILT, aside, code_files, unchanged, usage, write_json, write_proof
from scripts.u0_fundamentals_build import code_state
from scripts.u0_published_items_plain import BY_HAND, Everyone, no_flows, same

HISTORY, FIRST_DAY, LAST_DAY = "2012-01-04", "2016-01-04", "2025-08-29"
SHARES, INDUSTRIES = "u0/pit/share_capital/share_capital.parquet", "u0/pit/industry_sw/industry_sw.parquet"
CALENDAR, MASTER = "u0/alpha_c33/trading_calendar.parquet", "u0/security_master.parquet"          # the calendar is a copy: a daily job rewrites the original
INPUTS = {fields.PANELS["2012-01-04"]: "183026a2c512155fe1422b2102179bb49c9a39ec3f07612afb1b5540a0685175",
          fields.PANELS["2016-01-04"]: "ce4510b18b517e993a6e2644756dd0db965ad1f6b0cc1e20d24bb9cf2fa80b30",
          SHARES: "457564722f3f1b5a5b99444eaf604188ab9fc4238b37f5d14e59fbbd4d22f0a3", INDUSTRIES: "8073d05d742393d37a31ce3984e820c41a116aaf4f3cd2e9b6e4cc8beb83b3c9",
          CALENDAR: "eea3e0ef0a541a62d13d997eae28273b94b7f2a0a4e669b94fb843cc32942050", MASTER: "d0bd61a7b4d2f7beda9314cbbd48929c4c32749f794402bcefd8672e96253f12"}
#: the dividend table that both panels were built with; the newer ones from the same source are others
DIVIDENDS = "u0/pit/corporate_actions.parquet"
INPUTS[DIVIDENDS] = "4ddf92bb6b408cf5fcabf796808b2e306d2d9f050a9485f48c65c8b79c5b0c02"
#: the days without a mark that ALPHA_C37 section 12 (A, B) knows to exist. No rule reads them: what is found is held against them, and another one stops the run
NO_MARK = {"moved": {("000033.SZ", "2017-05-24"), ("000553.SZ", "2016-10-17"), ("002018.SZ", "2016-04-15"), ("002652.SZ", "2016-04-21"), ("300331.SZ", "2016-05-31"), ("600120.SH", "2016-06-30")},
           "record only": {("600710.SH", "2017-06-09"), ("689009.SH", "2024-05-24"), ("689009.SH", "2025-06-13")}}
#: sessions between two rows of a stock without a row, by year, and the number of stocks: halted on 2015-12-31, lost where the two panels join (section 12). Another
#: number stops the run, because the last close is kept on these days
NO_ROWS = ({2016: 5653, 2017: 93}, 140)
REASONS = {pi.MARKED: "marked", pi.MOVED: "moved", pi.NOT_ENTERED: "record only", pi.NOT_SEEN: "first row"}
PAIRS, MORE, SEED, WORKERS = 400, 50, 37, 8      # stock-days of P1: of all that are scored, and of each of ``harder``
QUANTILES, EXTREMES, LEAST_COVERAGE, ALIKE, EVERY = (0.001, 0.01, 0.5, 0.99, 0.999), 20, 0.6, 0.99, 5
#: the first table, which left three rows of the item-by-item table unfollowed, and the comparison of the second one with it
OLD, OLD_SHA256, COMPARED = "u0/published_items_v1", "152bc0e64a3c904c9bf2032c20ba548c1ce5c6a7973767473c052738d6acb9a2", "compared.json"
UNCHECKED, STOCKS, SESSIONS, CHECKS, MANIFEST, GATES = "manifest.unchecked.json", "symbols.parquet", "sessions.parquet", "checks.json", "manifest.json", "gates.json"


def pinned(data: Path) -> dict[str, str]:
    found = {name: hash_file(data / name) for name in INPUTS}
    if found != INPUTS:
        raise SystemExit(f"not the pinned inputs: {[name for name in INPUTS if found[name] != INPUTS[name]]}")
    return found


def named_in(catalogue: Path) -> dict[str, dict]:
    """The columns that the item-by-item table takes into this group, with its line, formula and what it changes, word for word."""
    with catalogue.open(encoding="utf-8", newline="") as f:
        return {name: {"line": n, "formula": row["formula"], "changed": row["changed"]}
                for n, row in enumerate(csv.DictReader(f), 2) if row["verdict"] == "in" and row["group"] == "乙" for name in row["columns"].split()}


def name_under(data: Path, folder: Path) -> str:
    """The folder's name under runtime/data, by which a proof names its files."""
    if not folder.resolve().is_relative_to(data.resolve()):
        raise SystemExit(f"{folder} is not under {data}: a proof could not name its files")
    return folder.resolve().relative_to(data.resolve()).as_posix()


def known_memberships(rows: pd.DataFrame, calendar: pd.DatetimeIndex, day: pd.Timestamp) -> pd.DataFrame:
    """The industry of each stock as it was known at 22:00 of ``day``, by the reading of ``industry_codes``.

    One that is followed without a session between stays in force until the next one is known; so its end is known when the next one is, however
    early that was, and until then it has none (or, when one after the next is known, the day before that). An end that nothing adjoins is known
    when it has come.
    """
    rows = rows.sort_values(["symbol", "start_date"], kind="stable")
    known, by = rows["available_at"] <= day + fields.DECISION, rows.groupby("symbol", sort=False)
    after, told = by["start_date"].shift(-1), by["available_at"].shift(-1) <= day + fields.DECISION
    adjoins = after.notna() & (calendar.searchsorted(rows["end_date"], side="right") >= calendar.searchsorted(after))
    rows, keep = rows[known], (told | (rows["end_date"] <= day) & ~adjoins)[known]
    later = rows.groupby("symbol", sort=False)["start_date"].shift(-1) - pd.Timedelta(days=1)
    return rows.assign(end_date=rows["end_date"].where(keep, later))


def until(world: dict, day: pd.Timestamp) -> dict:
    """What was known at 22:00 of a day, by ``available_at`` where a source has it; a dividend by its ex-day, which comes after its notice."""
    panel = world["panel"][world["panel"]["trade_date"] <= day]
    if "available_at" in panel:
        panel = panel[panel["available_at"] <= day + fields.DECISION].drop(columns="available_at")
    return dict(panel=panel, shares=world["shares"][world["shares"]["available_at"] <= day + fields.DECISION],
                membership=known_memberships(world["membership"], world["calendar"], day), listed=world["listed"].where(world["listed"] <= day),
                calendar=world["calendar"][world["calendar"] <= day], dividends=world["dividends"][world["dividends"]["ex_date"] <= day])


def read(data: Path, last: str = LAST_DAY, columns: list[str] = pi.COLUMNS) -> dict:
    """The arguments of ``published_items.trading``, with the rows that were known at 22:00 of the day ``last``.

    The day of a listing and of a session stand for themselves: in the master and in the calendar ``available_at`` is that day.
    """
    master = pd.read_parquet(data / MASTER, columns=["symbol", "listing_date"]).drop_duplicates("symbol")
    days = pd.read_parquet(data / CALENDAR, columns=["trade_date", "is_open"]).query("is_open")["trade_date"]
    world = dict(panel=fields.panel_rows(data, HISTORY, last, [*columns, "available_at"]), shares=pd.read_parquet(data / SHARES), membership=pd.read_parquet(data / INDUSTRIES),
                 listed=pd.to_datetime(master.set_index("symbol")["listing_date"]), calendar=pd.DatetimeIndex(days).sort_values().unique(),
                 dividends=pd.read_parquet(data / DIVIDENDS, columns=["symbol", "ex_date", "cash_dividend_per_share"]))
    return until(world, pd.Timestamp(last))


def first_of(sessions: pd.DatetimeIndex) -> int:
    return int(sessions.searchsorted(pd.Timestamp(FIRST_DAY)))


def cmd_build(args: argparse.Namespace) -> None:
    if other := (told := named_in(args.catalogue)).keys() ^ set(pi.ITEMS):
        raise SystemExit(f"refusing to build: only one of the program and {args.catalogue} has {sorted(other)}")
    if args.out.exists():
        raise SystemExit(f"refusing to write: {args.out} is there")
    name_under(args.data, args.out)
    loaded, before, code, catalogue, started = code_files(), pinned(args.data), code_state(), hash_file(args.catalogue), perf_counter()
    with aside(args.out) as unfinished:
        p = pi.trading(**read(args.data))
        only_what_is_registered(unknown_payments(p))
        only_the_registered_gaps(p)
        first = first_of(p.sessions)

        def make(name: str, shape: tuple[int, int]) -> np.ndarray:
            return np.lib.format.open_memmap(unfinished / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape)

        for array in pi.compute(p, first, make, args.workers).values():
            array.flush()
        p.symbols.to_frame(index=False, name="symbol").to_parquet(unfinished / STOCKS, index=False)
        p.sessions[first:].to_frame(index=False, name="session").to_parquet(unfinished / SESSIONS, index=False)
        hashes = {path.name: hash_file(path) for path in sorted(unfinished.iterdir())}
        loaded = unchanged(before, lambda: pinned(args.data), loaded)
        DataManifest(
            dataset_name="published_items", vendor="derived", fetch_time=utc_now_iso(), start_date=str(p.sessions[first].date()), end_date=str(p.sessions[-1].date()),
            symbols=tuple(p.symbols), universe="Shanghai and Shenzhen A shares of the certified panels, delisted ones included", raw_paths=tuple(INPUTS),
            output_paths=tuple(hashes), row_count=int(np.isfinite(p.close[:, first:]).sum()), column_count=len(pi.ITEMS), content_hashes=hashes,
            warnings=("no_predictive_statistic_was_computed_first_look_must_be_preregistered",),
            extra={**code, "code_sha256": loaded, "catalogue_sha256": catalogue, "file_sha256": hashes, "inputs": before, "gates": {},
                   "items": {k: vars(v) | {"in_the_table": told[k]} for k, v in pi.ITEMS.items()}, "build": usage(started)},
        ).write(unfinished / UNCHECKED)
        os.replace(unfinished, args.out)
    print(f"{args.out}: {len(p.symbols)} stocks x {len(p.sessions) - first} sessions x {len(hashes) - 2} items", usage(started))


def unknown_payments(p: pi.Trading) -> dict[str, list]:
    """By reason, the stocks and days of which it is not known whether they paid cash; of the days up to a first row only that row."""
    out = {}
    for code, reason in REASONS.items():
        there = p.not_known == code
        row, column = np.nonzero(there & ~np.pad(there[:, 1:], ((0, 0), (0, 1))) if code == pi.NOT_SEEN else there)
        out[reason] = [[p.symbols[i], str(p.sessions[j].date())] for i, j in zip(row, column)]
    return out


def only_what_is_registered(found: dict[str, list]) -> None:
    for reason, days in NO_MARK.items():
        if other := {tuple(x) for x in found[reason]} ^ days:
            raise SystemExit(f"stop and ask: ALPHA_C37 section 12 has other days that are '{reason}' than the panels: {sorted(other)}")


def without_a_row(p: pi.Trading) -> np.ndarray:
    """The sessions on which the last close is kept although the panels have no row."""
    return np.isfinite(p.kept_close) & (p.next_row > np.arange(len(p.sessions)))


def only_the_registered_gaps(p: pi.Trading) -> None:
    gaps, year = without_a_row(p), p.sessions.year.to_numpy()
    found = {int(y): int(gaps[:, year == y].sum()) for y in np.unique(year[gaps.any(axis=0)])}, int(gaps.any(axis=1).sum())
    if found != NO_ROWS:
        raise SystemExit(f"stop and ask: ALPHA_C37 section 12 knows sessions without a row between two rows of a stock, and stocks, {NO_ROWS}, and the panels have {found}")


def harder(p: pi.Trading, first: int, scored: np.ndarray) -> dict[str, np.ndarray]:
    """Scored stock-days on which P1 looks beside those drawn from all, because few of these are among them: on the sessions of the table."""
    gaps = np.cumsum(without_a_row(p), axis=1, dtype=np.int32)

    def held(a: int, b: int) -> np.ndarray:
        """Such a session among those from ``a`` - 1 to ``b`` before the signal day."""
        return (pi._shift(gaps.astype(float), b) - np.nan_to_num(pi._shift(gaps.astype(float), a)))[:, first:] > 0
    return {"listed fewer than 250 sessions": scored & (p.listed[:, first:] < pi.YEAR - 1), "a halt without rows in the last 250 sessions": scored & held(pi.YEAR, 0),
            "a halt without rows in the 500 sessions before those": scored & held(pi.THREE_YEARS, pi.YEAR)}


# -- the gates ------------------------------------------------------------------------------------------

def same_inputs(p: pi.Trading, world: dict, at_once: int = 600) -> dict:
    """P0: prices, shares, universe and industries are those of ``fields.build``, for every stock."""
    different, cells, world = {}, 0, {name: x for name, x in world.items() if name != "dividends"}
    for start in range(0, len(p.symbols), at_once):
        some = p.symbols[start:start + at_once]
        panel = world["panel"][world["panel"]["symbol"].isin(some)]
        found = fields.build(**{**world, "panel": panel.assign(open=panel["close"], is_limit_up=False, is_limit_down=False)}, flows=no_flows())
        column = p.sessions.get_indexer(found.sessions)
        if not found.symbols.equals(some) or (column < 0).any():
            raise SystemExit("the fields have another grid")
        ours = {name: getattr(p, name)[start:start + at_once][:, column] for name in ("traded", "universe", "industry", "close", "high", "low", "ret1", "market_cap", "turnover", "amount")}
        cells += int(ours["traded"].sum())
        for name, x in ours.items():
            if name == "traded":
                continue
            there = found.universe if name == "universe" else found.industry if name == "industry" else found.values[name]
            equal = x == there if name in ("universe", "industry") else (x.astype(np.float32) == there) | np.isnan(x) & np.isnan(there)
            if name in ("turnover", "amount"):   # not used on other days
                equal |= ~ours["traded"]
            different[name] = different.get(name, 0) + int((~equal).sum())
    return {"passed": cells > 0 and not any(different.values()), "traded_cells": cells, "different_cells": different}


def against_the_plain_program(items: pi.Items, world: dict, universe: np.ndarray, unknown: dict[str, list], pairs: int = PAIRS, also: Mapping[str, np.ndarray] | None = None, more: int = MORE) -> dict:
    """P1. ``universe`` and the kinds of stock-days ``also`` are on the sessions of the table; of each kind ``more`` are drawn, and fewer fail. Of ``unknown_payments`` every
    one must be found by both programs."""
    everyone, rng = Everyone(**world), np.random.default_rng(SEED)
    first = len(everyone.sessions) - len(items.sessions)
    row, column = np.nonzero(universe)
    pick = np.sort(rng.choice(len(row), min(pairs, len(row)), replace=False))
    drawn, beside = [*zip(row[pick].tolist(), column[pick].tolist())], {}
    for kind, there in (also or {}).items():
        a, b = np.nonzero(there)
        some = np.sort(rng.choice(len(a), min(more, len(a)), replace=False))
        beside[kind] = [*zip(a[some].tolist(), b[some].tolist())]
        drawn += beside[kind]
    out = {name: {"both": 0, "disagree": 0, "largest": 0.0} for name in pi.ITEMS}
    worst = []
    for i, j in drawn:
        for name, x in everyone.items(i, first + j).items():
            ours, said = float(items.values[name][i, j]), out[name]
            if np.isfinite(ours) and np.isfinite(x):
                said["both"] += 1
                said["largest"] = max(said["largest"], abs(ours - x) / max(abs(x), 1e-300))
            if not same(name, ours, x):
                said["disagree"] += 1
                worst.append([name, items.symbols[i], str(items.sessions[j].date()), ours, x])
    again: dict[str, list] = {reason: [] for reason in REASONS.values()}
    for symbol, stock in zip(items.symbols, everyone.stocks):
        for j, reason in stock.unknown_payment.items():
            again[reason].append([symbol, str(everyone.sessions[j].date())])
    late = [x for x in unknown["first row"] if x[1] != str(everyone.sessions[0].date())]            # the panels begin with the others
    return {"passed": all(x["both"] and not x["disagree"] for x in out.values()) and again == unknown and all(len(x) == more for x in beside.values()), "pairs": len(pick), "seed": SEED,
            "beside": {kind: len(x) for kind, x in beside.items()}, "stock_days_beside": {kind: [[items.symbols[i], str(items.sessions[j].date())] for i, j in x] for kind, x in beside.items()}, "items": out, "disagreements": worst[:200],
            "unknown_payments": {"both_programs_agree": again == unknown, "marked": len(unknown["marked"]), "moved": unknown["moved"], "record_only": unknown["record only"],
                                 "stocks_first_seen_after_their_listing": len(late), "first_rows": late}}


def differing(whole: np.ndarray, again: np.ndarray, rows: np.ndarray) -> tuple[int, int]:
    """Cells of ``whole`` that were looked at, and how many are not in ``again`` bit for bit, two missing values being equal. ``rows``: where the stocks of
    ``again`` stand in ``whole``; the others had no row yet, so they must have no value."""
    there, others = whole[rows], np.delete(whole, rows, axis=0)
    wrong = (there.view(np.int32) != again.view(np.int32)) & ~(np.isnan(there) & np.isnan(again))
    return wrong.size + others.size, int(wrong.sum()) + int((~np.isnan(others)).sum())


def from_truncated_files(items: pi.Items, world_until: Callable[[str], dict], cuts: tuple[str, ...], workers: int, folder: Path) -> dict:
    """P2: every session up to each cut, bit for bit. The values of the four days themselves, all stocks and items, are kept in ``folder``; the arrays
    of one cut at a time lie there on disk, and nothing of a cut is in memory when the next one is read."""
    out, days = {}, []
    for cut in cuts:
        p = pi.trading(**world_until(cut))
        first = first_of(p.sessions)
        n, rows = len(p.sessions) - first, items.symbols.get_indexer(p.symbols)
        if p.sessions[-1] != pd.Timestamp(cut) or not p.sessions[first:].equals(items.sessions[:n]) or (rows < 0).any():
            raise SystemExit(f"up to {cut} the files have other sessions or stocks than the table")
        arrays = folder / "arrays"
        arrays.mkdir()
        then = pi.compute(p, first, lambda name, shape: np.lib.format.open_memmap(arrays / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape), workers)
        symbols = p.symbols
        del p
        found = {name: differing(items.values[name][:, :n], x, rows) for name, x in then.items()}
        day = {name: np.array(x[:, -1]) for name, x in then.items()}
        del then
        shutil.rmtree(arrays)
        days.append(pd.DataFrame({"symbol": symbols, "trade_date": pd.Timestamp(cut), **day}))
        out[cut] = {"sessions": n, "stocks": len(rows), "stocks_without_a_row_yet": len(items.symbols) - len(rows), "cells_compared": {name: cells for name, (cells, _) in found.items()},
                    "different_cells": {name: wrong for name, (_, wrong) in found.items() if wrong}, "filled_on_the_day": {name: int(np.isfinite(x).sum()) for name, x in day.items()}}
    pd.concat(days, ignore_index=True).to_parquet(folder / REBUILT, index=False)
    return {"passed": bool(out) and all(not x["different_cells"] and set(x["filled_on_the_day"]) == set(pi.ITEMS) and all(x["filled_on_the_day"].values()) for x in out.values()),
            "columns": list(pi.ITEMS), "rebuilt_values": {"file": REBUILT, "sha256": hash_file(folder / REBUILT), "rows": sum(map(len, days))}, "cuts": out}


def scored(p: pi.Trading, panel: pd.DataFrame, first: int, eligible: Callable[[dict, int], np.ndarray]) -> np.ndarray:
    """The stocks that the studies score each day, by their own rule (``alpha_books.eligible``): the universe without those at their upper limit or
    without a measured amount in twenty sessions. On the sessions of the table."""
    limit_up = np.full(p.close.shape, np.nan, np.float32)
    row, column = p.symbols.get_indexer(panel["symbol"]), p.sessions.get_indexer(panel["trade_date"])
    there = (row >= 0) & (column >= 0)
    limit_up[row[there], column[there]] = panel["is_limit_up"].to_numpy(dtype=float, na_value=np.nan)[there]
    store = {"amount": p.amount, "universe": p.universe, "limit_up": limit_up}
    out = np.zeros((len(p.symbols), len(p.sessions) - first), dtype=bool)
    for j in range(out.shape[1]):
        out[eligible(store, first + j), j] = True
    return out


def described(items: pi.Items, p: pi.Trading, first: int, universe: np.ndarray) -> tuple[dict, dict]:
    """P3: share of the scored stock-days that have the item. P4: quantiles by year, and the stocks with the most extreme values."""
    value, year = p.market_cap[:, first:], items.sessions.year.to_numpy()
    third = np.full(universe.shape, -1, np.int8)
    for j in range(universe.shape[1]):
        inside = universe[:, j] & np.isfinite(value[:, j])
        if inside.any():
            third[inside, j] = np.searchsorted(np.quantile(value[inside, j], [1 / 3, 2 / 3]), value[inside, j])
    coverage, shape = {}, {}
    for name in pi.ITEMS:
        x = np.where(universe, items.values[name], np.nan)
        there = np.isfinite(x)
        years = {int(y): round(float(there[:, year == y].sum() / universe[:, year == y].sum()), 4) for y in np.unique(year) if universe[:, year == y].any()}
        coverage[name] = {"by_year": years, "by_third": {k: round(float(there[third == n].mean()), 4) for n, k in enumerate(("small", "middle", "large")) if (third == n).any()},
                          "enough": min(years.values()) >= LEAST_COVERAGE}
        quantiles = {int(y): [float(f"{q:.5g}") for q in np.quantile(x[:, year == y][there[:, year == y]], QUANTILES)] for y in np.unique(year) if there[:, year == y].any()}
        cells, middle = [], np.median(x[there])
        far = np.nan_to_num(np.abs(x - middle), nan=-1.0)
        for i in np.argsort(-far.max(axis=1), kind="stable")[:EXTREMES]:              # one cell of each stock
            cells.append({"symbol": items.symbols[i], "day": str(items.sessions[int(far[i].argmax())].date()), "value": float(x[i, int(far[i].argmax())]),
                          **inputs_of(p, i, first + int(far[i].argmax()))})
        shape[name] = {"quantiles": quantiles, "extremes": cells}
    return coverage, shape


def inputs_of(p: pi.Trading, i: int, j: int) -> dict:
    year = slice(max(j - pi.YEAR + 1, 0), j + 1)
    ret = np.nan_to_num(np.where(p.traded[i, year], p.ret1[i, year], 0.0))
    top, low = int(ret.argmax()), int(ret.argmin())
    day = p.sessions[year]
    return {"raw_close": p.raw_close[i, j], "adjusted_close": p.close[i, j], "turnover": p.turnover[i, j], "amount": p.amount[i, j], "market_value": p.market_cap[i, j],
            "days_listed": p.age[i, j], "traded_of_20": int(p.traded[i, max(j - 19, 0):j + 1].sum()), "traded_of_250": int(p.traded[i, year].sum()),
            "highest_return": [str(day[top].date()), ret[top]], "lowest_return": [str(day[low].date()), ret[low]], "dividends_of_250": float(np.nansum(p.dividends[i, year]))}


def alike(items: pi.Items, universe: np.ndarray, every: int = EVERY) -> dict:
    """P6: mean over the days of the rank correlation of two items, on the stocks of the universe that have both."""
    names, total, count = list(pi.ITEMS), np.zeros((len(pi.ITEMS),) * 2), np.zeros((len(pi.ITEMS),) * 2)
    for j in range(0, universe.shape[1], every):
        x = pd.DataFrame({name: items.values[name][universe[:, j], j] for name in names}).rank().to_numpy().T
        there = np.isfinite(x).astype(float)
        x = np.nan_to_num(x - np.nanmean(np.where(there.any(1, keepdims=True), x, 0.0), axis=1, keepdims=True))
        n, a, square, cross = there @ there.T, x @ there.T, (x * x) @ there.T, x @ x.T
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (cross - a * a.T / n) / np.sqrt((square - a * a / n) * (square.T - a.T * a.T / n))
        good = np.isfinite(r) & (n >= 30)
        total += np.where(good, r, 0.0)
        count += good
    r = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    found = [[names[a], names[b], round(float(r[a, b]), 4)] for a in range(len(names)) for b in range(a) if abs(r[a, b]) > ALIKE]
    return {"threshold": ALIKE, "every_nth_session": every, "pairs": sorted(found, key=lambda f: -abs(f[2]))}


def cap_binds(p: pi.Trading, first: int) -> dict:
    """How often a stock's illiquidity is cut in the market's average: stocks of the universe x sessions that end a block which some signal day uses."""
    market = pi.market(p, first)
    year = p.sessions.year.to_numpy()
    return {"cut": int(market.capped.sum()), "of": int(market.counted.sum()), "by_year": {int(y): int(market.capped[year == y].sum()) for y in np.unique(year)},
            "size_of_the_market": {str(p.sessions[j].date()): round(float(market.size[j - first, -1]), 3) for j in range(first, len(p.sessions), 250)}}


def cmd_check(args: argparse.Namespace) -> None:
    from quantagent.research.alpha_books import eligible      # it loads torch, which nothing else here needs

    if (args.out / PROOF).exists():              # the last file that a check puts there, whatever it found
        raise SystemExit(f"refusing to overwrite: {args.out / PROOF} is there")
    where, results = name_under(args.data, args.out), (REBUILT, CHECKS, MANIFEST, PROOF)
    loaded, before, code, started = code_files(), pinned(args.data), code_state(), perf_counter()
    about = json.loads((args.out / UNCHECKED).read_text(encoding="utf-8"))
    items = pi.load(args.out, hash_file(args.out / UNCHECKED), UNCHECKED)
    if dict(items.inputs) != before:
        raise SystemExit("the table was built from other files")
    result: dict = {"unchecked_manifest_sha256": hash_file(args.out / UNCHECKED), "inputs": before, "table_sha256": about["extra"]["file_sha256"], **code}

    def said(name: str, gate: dict) -> None:
        result[name] = gate
        print(name, gate["passed"], usage(started), flush=True)

    with aside(args.out / "checks") as unfinished:
        world = read(args.data, LAST_DAY, [*pi.COLUMNS, "is_limit_up"])
        p = pi.trading(**world)
        first = first_of(p.sessions)
        if not (p.symbols.equals(items.symbols) and p.sessions[first:].equals(items.sessions)):
            raise SystemExit("the table has another grid than its inputs")
        planned = dict.fromkeys(pi.ITEMS, len(p.symbols) * sum(int((p.sessions[first:] <= pd.Timestamp(cut)).sum()) for cut in cut_days.CUTS))
        unknown = unknown_payments(p)
        only_what_is_registered(unknown)
        only_the_registered_gaps(p)
        said("P0", same_inputs(p, world))
        universe, small = p.universe[:, first:].copy(), scored(p, world["panel"], first, eligible)
        result["P3"], result["P4"] = described(items, p, first, small)
        result["P6"], result["cost_cap"] = alike(items, small), cap_binds(p, first)
        also = harder(p, first, small)
        result["cells"] = {"study_universe": int(universe.sum()), "scored": int(small.sum())}
        del p                                    # each large thing goes before the next one comes: the last cut needs the room
        said("P1", against_the_plain_program(items, world, universe, unknown, args.pairs, also, args.more))
        del world
        said("P2", from_truncated_files(items, lambda day: read(args.data, day), args.cuts, args.workers, unfinished))
        result["below_least_coverage"] = [name for name, x in result["P3"].items() if not x["enough"]]
        gates, cuts = {name: result[name]["passed"] for name in ("P0", "P1", "P2")}, result["P2"]["cuts"]
        result["code_sha256"] = unchanged(before, lambda: pinned(args.data), loaded)
        result["runtime"], result["limit"] = usage(started), LIMIT
        write_json(unfinished / CHECKS, result)
        cells = {name: sum(x["cells_compared"].get(name, 0) for x in cuts.values()) for name in result["P2"]["columns"]}
        good, stored = all(gates.values()) and cut_days.complete(cells, planned, list(cuts)), args.out / UNCHECKED
        if good:
            about["extra"]["gates"], about["quality_status"], about["pit_violation_count"] = {**gates, "checks_sha256": hash_file(unfinished / CHECKS)}, "passed", 0
            about["warnings"] = [*about["warnings"], *(f"coverage_below_{LEAST_COVERAGE}_in_some_year:{name}" for name in result["below_least_coverage"])]
            write_json(unfinished / MANIFEST, about)
            stored = unfinished / MANIFEST
            print(MANIFEST, hash_file(stored))
        # a study registers the table by its manifest, which holds the sha256 of every array
        proven = write_proof(unfinished, good, cells, planned, list(cuts), before, {f"{where}/{stored.name}": hash_file(stored)}, result["code_sha256"])
        for name in results:                     # a check that was stopped here left no proof, so its other files count for nothing
            (args.out / name).unlink(missing_ok=True)
            if (unfinished / name).exists():
                os.replace(unfinished / name, args.out / name)
    print(json.dumps(gates), result["runtime"], "below the least coverage:", result["below_least_coverage"])
    if not proven:
        raise SystemExit(3)


def by_hand(items: pi.Items) -> dict:
    """P5: the figures of three companies, worked out by hand."""
    wrong, figures = [], 0
    for (symbol, day), values in BY_HAND.items():
        i, j = items.symbols.get_loc(symbol), items.sessions.get_loc(pd.Timestamp(day))
        for name, x in values.items():
            ours, figures = float(items.values[name][i, j]), figures + 1
            if not (np.isnan(x) and np.isnan(ours) or abs(ours - x) <= max(1e-6 * abs(x), 1e-8)):
                wrong.append([name, symbol, day, ours, x])
    return {"passed": figures > 0 and not wrong, "stock_days": len(BY_HAND), "figures": figures, "wrong": wrong}


def causes_of(said: dict, checks_sha256: str) -> dict:
    """P4: somebody has read the extremes of every item, named their cause, and found no value that is wrong."""
    if said["checks_sha256"] != checks_sha256:
        raise SystemExit("the causes belong to other extremes than those of checks.json")
    if lost := sorted(set(said["items"]) ^ set(pi.ITEMS)) or [name for name, x in said["items"].items() if not x["cause"].strip() or not isinstance(x["fault"], bool)]:
        raise SystemExit(f"no cause for the extremes of {lost}")
    faults = [name for name, x in said["items"].items() if x["fault"]]
    return {"passed": not faults, "faults": faults, "causes": {name: x["cause"] for name, x in said["items"].items()}}


def not_of_one_run(args: argparse.Namespace, name: str, checks: dict, proof: dict) -> list[str]:
    """What in the folder does not come from the check of the table that its manifest ``name`` describes."""
    extra = json.loads((args.out / name).read_text(encoding="utf-8"))["extra"]
    rebuilt, about, cuts = hash_file(args.out / REBUILT), checks["P2"]["rebuilt_values"], checks["P2"]["cuts"]
    cells = {item: {"cells": sum(x["cells_compared"].get(item, 0) for x in cuts.values())} for item in pi.ITEMS}
    agree = {
        f"the table of {CHECKS}": extra["file_sha256"] == checks["table_sha256"],
        f"{CHECKS}, by the manifest": name == UNCHECKED or extra["gates"].get("checks_sha256") == hash_file(args.out / CHECKS),
        f"the days of {CHECKS}": tuple(cuts) == cut_days.CUTS, f"the days of {PROOF}": tuple(proof.get("days", ())) == cut_days.CUTS,
        f"the stock-days of P1 in {CHECKS}": checks["P1"]["pairs"] == args.pairs and [*checks["P1"]["beside"].values()] == [args.more] * 3,
        f"the cells of {PROOF}": proof.get("columns") == cells,
        f"the inputs and the code of {PROOF}": proof.get("inputs") == checks["inputs"] == extra["inputs"] and proof.get("code") == checks["code_sha256"],
        f"the table of {PROOF}": proof.get("outputs") == {f"{name_under(args.data, args.out)}/{name}": hash_file(args.out / name)},
        REBUILT: about == {**about, "file": REBUILT, "sha256": rebuilt} and proof.get("values") == {"file": REBUILT, "sha256": rebuilt}}
    return [what for what, good in agree.items() if not good]


def compared_with_the_first(folder: Path, manifest_sha256: str) -> dict[str, str]:
    path = folder / COMPARED
    said = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if said.get("passed") is not True or said.get("new") != manifest_sha256 or said.get("old") != OLD_SHA256:
        raise SystemExit(f"{path} does not say that this table was compared with the first one and passed")
    return {"file": COMPARED, "sha256": hash_file(path)}


def cmd_gates(args: argparse.Namespace) -> None:
    """P0, P1, P2, P4 and P5 can fail the table. An item with too little coverage drops out of a study (P3), and P6 only names what is alike."""
    target = args.out / GATES
    if target.exists() and json.loads(target.read_text(encoding="utf-8"))["gates"]["P4"]["passed"] is not None:
        raise SystemExit(f"refusing to overwrite: {target} is there")
    state = code_state()
    checks, proof = (json.loads((args.out / name).read_text(encoding="utf-8")) for name in (CHECKS, PROOF))
    extremes = {"values": sum(len(x["extremes"]) for x in checks["P4"].values()), "checks_sha256": hash_file(args.out / CHECKS)}
    if args.causes is None:
        read = {"passed": None, "waits": "for somebody who reads the extremes and names their causes", **extremes}
    else:
        read = {**causes_of(json.loads(args.causes.read_text(encoding="utf-8")), extremes["checks_sha256"]), **extremes}
    name = MANIFEST if (args.out / MANIFEST).exists() else UNCHECKED
    items = pi.load(args.out, hash_file(args.out / name), name)
    if other := not_of_one_run(args, name, checks, proof):
        raise SystemExit(f"the files do not belong together: {'; '.join(other)}")
    compared = None if args.causes is None else compared_with_the_first(args.out, hash_file(args.out / name))
    gates = {
        "P0": checks["P0"],
        "P1": {"passed": checks["P1"]["passed"], "stock_days": checks["P1"]["pairs"], "beside": checks["P1"]["beside"], "seed": checks["P1"]["seed"], "values_compared": sum(x["both"] for x in checks["P1"]["items"].values()),
               "disagree": sum(x["disagree"] for x in checks["P1"]["items"].values()), "unknown_payments": checks["P1"]["unknown_payments"]},
        "P2": {"passed": checks["P2"]["passed"] and proof["passed"], "proof_sha256": hash_file(args.out / PROOF),
               "days": {day: {"sessions": x["sessions"], "stocks": x["stocks"], "cells_compared": sum(x["cells_compared"].values()), "different_cells": sum(x["different_cells"].values())}
                        for day, x in checks["P2"]["cuts"].items()}},
        "P3": {"passed": True, "least_coverage_of_each_year": LEAST_COVERAGE, "universe": "the stocks that are scored", "drop_out": checks["below_least_coverage"],
               "by_year": {item: x["by_year"] for item, x in checks["P3"].items()}},
        "P4": read,
        "P5": by_hand(items),
        "P6": {"passed": True, "threshold": checks["P6"]["threshold"], "alike": checks["P6"]["pairs"]}}
    passed = name == MANIFEST and all(gate["passed"] for gate in gates.values())
    write_json(target, {"passed": passed, "table": {"file": name, "sha256": hash_file(args.out / name)}, "compared": compared, "gates": gates, "checked_at_commit": checks["commit"], **state})
    print(GATES, hash_file(target), "passed" if passed else "FAILED", {gate: x["passed"] for gate, x in gates.items()})
    if not passed:
        raise SystemExit(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "check", "gates"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, help=f"under --data; <data>/{pi.FOLDER} without it")
    parser.add_argument("--catalogue", type=Path, help="build: configs/alpha_c37_catalogue.csv, the item-by-item table")
    parser.add_argument("--causes", type=Path, help="gates: why the extremes are what they are, see above")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.set_defaults(cuts=cut_days.CUTS, pairs=PAIRS, more=MORE)
    args = parser.parse_args()
    args.out = args.out or args.data / pi.FOLDER
    if args.command == "build" and args.catalogue is None:
        parser.error("build needs --catalogue")
    {"build": cmd_build, "check": cmd_check, "gates": cmd_gates}[args.command](args)


if __name__ == "__main__":
    main()
