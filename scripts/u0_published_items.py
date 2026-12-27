"""The table of the published trading characteristics (``factors.published_items``) and its checks.

  build   one float32 array for each item, stocks x sessions from 2016-01-04 to 2025-08-29, into <data>/u0/published_items_v1/;
          refused when the names are not those of the item-by-item table (--catalogue)
  check   P0 to P3, the figures of P4, and P6 to checks.json beside them; when P0, P1 and P2 pass, the manifest without which nothing can be loaded; proof.json last
  gates   when somebody has read the extremes: P0 to P6 to gates.json, which a study reads beside the hash of the table. --causes is a json file
          {"checks_sha256": of the checks.json that was read, "items": {name: {"cause": why its values are that far out, "fault": whether one of them is wrong}}}

P0 the inputs are those of ``fields.build`` · P1 the plain program of u0_published_items_plain.py on random stock-days · P2 the same from
files cut on four days, whose values are kept in cut_days.parquet: control 3 of ALPHA_C37 ranks and scores those · P3 coverage in the universe that is scored ·
P4 quantiles and extremes there · P5 three companies by hand · P6 items that say the same.
No return after a signal day is read, nothing is judged. A finished table or proof is never overwritten; what a stopped run left behind is, so do not start two at once.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import shutil
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from quantagent.data.manifest import DataManifest, hash_file, utc_now_iso
from quantagent.factors import fields
from quantagent.factors import published_items as pi
from scripts.u0_fundamentals_build import code_state
from scripts.u0_published_items_plain import BY_HAND, Everyone, no_flows, same

DATA = Path("/home/shanhefu/QuantAgent/runtime/data")
HISTORY, FIRST_DAY, LAST_DAY = "2012-01-04", "2016-01-04", "2025-08-29"
SHARES, INDUSTRIES = "u0/pit/share_capital/share_capital.parquet", "u0/pit/industry_sw/industry_sw.parquet"
CALENDAR, MASTER = "u0/alpha_c33/trading_calendar.parquet", "u0/security_master.parquet"          # the calendar is a copy: a daily job rewrites the original
INPUTS = {fields.PANELS["2012-01-04"]: "183026a2c512155fe1422b2102179bb49c9a39ec3f07612afb1b5540a0685175",
          fields.PANELS["2016-01-04"]: "ce4510b18b517e993a6e2644756dd0db965ad1f6b0cc1e20d24bb9cf2fa80b30",
          SHARES: "457564722f3f1b5a5b99444eaf604188ab9fc4238b37f5d14e59fbbd4d22f0a3", INDUSTRIES: "8073d05d742393d37a31ce3984e820c41a116aaf4f3cd2e9b6e4cc8beb83b3c9",
          CALENDAR: "eea3e0ef0a541a62d13d997eae28273b94b7f2a0a4e669b94fb843cc32942050", MASTER: "d0bd61a7b4d2f7beda9314cbbd48929c4c32749f794402bcefd8672e96253f12"}
CUTS = ("2016-08-31", "2019-04-26", "2021-10-29", "2024-04-30")
PAIRS, SEED, WORKERS = 400, 37, 8
QUANTILES, EXTREMES, LEAST_COVERAGE, ALIKE, EVERY = (0.001, 0.01, 0.5, 0.99, 0.999), 20, 0.6, 0.99, 5
UNCHECKED, STOCKS, SESSIONS, REBUILT, CHECKS, MANIFEST, PROOF, GATES = ("manifest.unchecked.json", "symbols.parquet", "sessions.parquet", "cut_days.parquet", "checks.json", "manifest.json",
                                                                         "proof.json", "gates.json")
LIMIT = "This shows that the builders do not look ahead. It does not show that the rows of panel r33 were never revised."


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


def code_files() -> dict[str, str]:
    """sha256 of every file of this repository that is loaded."""
    repo = Path(__file__).resolve().parents[1]
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    return {str(f.relative_to(repo)): hash_file(f) for f in sorted(files) if f.is_relative_to(repo) and f.suffix == ".py"}


def unchanged(inputs: dict, again: Callable[[], dict], code: dict[str, str]) -> dict[str, str]:
    """At the end of a run: the inputs and the code are those of its start. The code now, with what was imported meanwhile."""
    now = code_files()
    if changed := [name for name, sha in code.items() if now.get(name) != sha]:
        raise SystemExit(f"the code changed during the run, nothing was written: {changed}")
    if inputs != again():
        raise SystemExit("an input changed during the run, nothing was written")
    return now


@contextmanager
def aside(folder: Path) -> Iterator[Path]:
    """A new hidden folder beside ``folder`` for what is not finished. It is gone afterwards; one that a killed run left behind goes first."""
    path = folder.with_name(f".{folder.name}.unfinished")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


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
    """What was known at 22:00 of a day, by ``available_at`` where a source has it."""
    panel = world["panel"][world["panel"]["trade_date"] <= day]
    if "available_at" in panel:
        panel = panel[panel["available_at"] <= day + fields.DECISION].drop(columns="available_at")
    return dict(panel=panel, shares=world["shares"][world["shares"]["available_at"] <= day + fields.DECISION],
                membership=known_memberships(world["membership"], world["calendar"], day), listed=world["listed"].where(world["listed"] <= day),
                calendar=world["calendar"][world["calendar"] <= day])


def read(data: Path, last: str = LAST_DAY, columns: list[str] = pi.COLUMNS) -> dict:
    """The arguments of ``published_items.trading``, with the rows that were known at 22:00 of the day ``last``.

    The day of a listing and of a session stand for themselves: in the master and in the calendar ``available_at`` is that day.
    """
    master = pd.read_parquet(data / MASTER, columns=["symbol", "listing_date"]).drop_duplicates("symbol")
    days = pd.read_parquet(data / CALENDAR, columns=["trade_date", "is_open"]).query("is_open")["trade_date"]
    world = dict(panel=fields.panel_rows(data, HISTORY, last, [*columns, "available_at"]), shares=pd.read_parquet(data / SHARES), membership=pd.read_parquet(data / INDUSTRIES),
                 listed=pd.to_datetime(master.set_index("symbol")["listing_date"]), calendar=pd.DatetimeIndex(days).sort_values().unique())
    return until(world, pd.Timestamp(last))


def first_of(sessions: pd.DatetimeIndex) -> int:
    return int(sessions.searchsorted(pd.Timestamp(FIRST_DAY)))


def usage(started: float) -> dict[str, float]:
    peak = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return {"seconds": round(perf_counter() - started, 1), "peak_gb_of_one_process": round(peak / 1e6, 2)}


def write_json(path: Path, content: object) -> None:
    unfinished = path.with_name(f".{path.name}.unfinished")
    unfinished.write_text(json.dumps(content, ensure_ascii=False, indent=1, default=lambda x: x.item()), encoding="utf-8")
    os.replace(unfinished, path)


def write_proof(folder: Path, identical: bool, cells: dict[str, int], planned: dict[str, int], days: list[str], inputs: dict[str, str], outputs: dict[str, str],
                code: dict[str, str]) -> bool:
    """``proof.json``, the one form in which control 3 of ALPHA_C37 reads a cut-day proof. ``cells``: how many were compared, by column; ``planned``: how
    many there were to compare, counted on the inputs before anything was compared.

    It passes when every planned column was compared on every planned cell of the four days and all of them are identical bit for bit. Ranks are not
    looked at. ``inputs`` and ``outputs`` are named by their path under runtime/data.
    """
    passed = bool(identical and planned and all(planned.values()) and cells == planned and tuple(days) == CUTS and outputs)
    write_json(folder / PROOF, {"passed": passed, "days": list(days), "columns": {name: {"cells": n} for name, n in cells.items()}, "inputs": inputs, "outputs": outputs,
                                "code": code, "values": {"file": REBUILT, "sha256": hash_file(folder / REBUILT)}})
    return passed


def cmd_build(args: argparse.Namespace) -> None:
    if other := (told := named_in(args.catalogue)).keys() ^ set(pi.ITEMS):
        raise SystemExit(f"refusing to build: only one of the program and {args.catalogue} has {sorted(other)}")
    if args.out.exists():
        raise SystemExit(f"refusing to write: {args.out} is there")
    name_under(args.data, args.out)
    loaded, before, code, catalogue, started = code_files(), pinned(args.data), code_state(), hash_file(args.catalogue), perf_counter()
    with aside(args.out) as unfinished:
        p = pi.trading(**read(args.data))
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


# -- the gates ------------------------------------------------------------------------------------------

def same_inputs(p: pi.Trading, world: dict, at_once: int = 600) -> dict:
    """P0: prices, shares, universe and industries are those of ``fields.build``, for every stock."""
    different, cells = {}, 0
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


def against_the_plain_program(items: pi.Items, world: dict, universe: np.ndarray, pairs: int = PAIRS) -> dict:
    """P1. ``universe`` is on the sessions of the table."""
    everyone, rng = Everyone(**world), np.random.default_rng(SEED)
    first = len(everyone.sessions) - len(items.sessions)
    row, column = np.nonzero(universe)
    pick = np.sort(rng.choice(len(row), min(pairs, len(row)), replace=False))
    out = {name: {"both": 0, "disagree": 0, "largest": 0.0} for name in pi.ITEMS}
    worst = []
    for i, j in zip(row[pick].tolist(), column[pick].tolist()):
        for name, x in everyone.items(i, first + j).items():
            ours, said = float(items.values[name][i, j]), out[name]
            if np.isfinite(ours) and np.isfinite(x):
                said["both"] += 1
                said["largest"] = max(said["largest"], abs(ours - x) / max(abs(x), 1e-300))
            if not same(name, ours, x):
                said["disagree"] += 1
                worst.append([name, items.symbols[i], str(items.sessions[j].date()), ours, x])
    return {"passed": all(x["both"] and not x["disagree"] for x in out.values()), "pairs": len(pick), "seed": SEED, "items": out, "disagreements": worst[:200]}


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
    """How often a stock's illiquidity is cut in the market's average: stocks of the universe x sessions that end a block."""
    market = pi.market(p, first)
    year = p.sessions.year.to_numpy()
    return {"cut": int(market.capped.sum()), "of": int(market.counted.sum()), "by_year": {int(y): int(market.capped[year == y].sum()) for y in np.unique(year)},
            "size_of_the_market": {str(p.sessions[j].date()): round(float(market.size[j]), 3) for j in range(first, len(p.sessions), 250)}}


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
        planned = dict.fromkeys(pi.ITEMS, len(p.symbols) * sum(int((p.sessions[first:] <= pd.Timestamp(cut)).sum()) for cut in CUTS))
        said("P0", same_inputs(p, world))
        universe, small = p.universe[:, first:].copy(), scored(p, world["panel"], first, eligible)
        result["P3"], result["P4"] = described(items, p, first, small)
        result["P6"], result["cost_cap"] = alike(items, small), cap_binds(p, first)
        result["cells"] = {"study_universe": int(universe.sum()), "scored": int(small.sum())}
        del p                                    # each large thing goes before the next one comes: the last cut needs the room
        said("P1", against_the_plain_program(items, world, universe, args.pairs))
        del world
        said("P2", from_truncated_files(items, lambda day: read(args.data, day), args.cuts, args.workers, unfinished))
        result["below_least_coverage"] = [name for name, x in result["P3"].items() if not x["enough"]]
        gates, cuts = {name: result[name]["passed"] for name in ("P0", "P1", "P2")}, result["P2"]["cuts"]
        result["code_sha256"] = unchanged(before, lambda: pinned(args.data), loaded)
        result["runtime"], result["limit"] = usage(started), LIMIT
        write_json(unfinished / CHECKS, result)
        proven = write_proof(unfinished, all(gates.values()), {name: sum(x["cells_compared"].get(name, 0) for x in cuts.values()) for name in result["P2"]["columns"]}, planned, list(cuts),
                             before, {f"{where}/{name}": sha for name, sha in result["table_sha256"].items() if name.endswith(".npy")}, result["code_sha256"])
        if proven:
            about["extra"]["gates"], about["quality_status"], about["pit_violation_count"] = {**gates, "checks_sha256": hash_file(unfinished / CHECKS)}, "passed", 0
            about["warnings"] = [*about["warnings"], *(f"coverage_below_{LEAST_COVERAGE}_in_some_year:{name}" for name in result["below_least_coverage"])]
            write_json(unfinished / MANIFEST, about)
            print(MANIFEST, hash_file(unfinished / MANIFEST))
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


def cmd_gates(args: argparse.Namespace) -> None:
    """P0, P1, P2, P4 and P5 can fail the table. An item with too little coverage drops out of a study (P3), and P6 only names what is alike."""
    where, target = name_under(args.data, args.out), args.out / GATES
    if target.exists():
        raise SystemExit(f"refusing to overwrite: {target} is there")
    code_state()
    checks, proof, causes = (json.loads(path.read_text(encoding="utf-8")) for path in (args.out / CHECKS, args.out / PROOF, args.causes))
    if causes["checks_sha256"] != hash_file(args.out / CHECKS):
        raise SystemExit("the causes belong to other extremes than those of checks.json")
    if other := set(causes["items"]) ^ set(pi.ITEMS):
        raise SystemExit(f"no cause for the extremes of {sorted(other)}")
    if unread := [name for name, x in causes["items"].items() if not x["cause"].strip() or not isinstance(x["fault"], bool)]:
        raise SystemExit(f"no cause for the extremes of {unread}")
    name = MANIFEST if (args.out / MANIFEST).exists() else UNCHECKED
    items = pi.load(args.out, hash_file(args.out / name), name)
    if json.loads((args.out / name).read_text(encoding="utf-8"))["extra"]["file_sha256"] != checks["table_sha256"]:
        raise SystemExit("the checks belong to another table")
    faults = [item for item, x in causes["items"].items() if x["fault"]]
    gates = {
        "P0": checks["P0"],
        "P1": {"passed": checks["P1"]["passed"], "stock_days": checks["P1"]["pairs"], "seed": checks["P1"]["seed"], "values_compared": sum(x["both"] for x in checks["P1"]["items"].values()),
               "disagree": sum(x["disagree"] for x in checks["P1"]["items"].values())},
        "P2": {"passed": checks["P2"]["passed"] and proof["passed"], "proof_sha256": hash_file(args.out / PROOF),
               "days": {day: {"sessions": x["sessions"], "stocks": x["stocks"], "cells_compared": sum(x["cells_compared"].values()), "different_cells": sum(x["different_cells"].values())}
                        for day, x in checks["P2"]["cuts"].items()}},
        "P3": {"passed": True, "least_coverage_of_each_year": LEAST_COVERAGE, "universe": "the stocks that are scored", "drop_out": checks["below_least_coverage"],
               "by_year": {item: x["by_year"] for item, x in checks["P3"].items()}},
        "P4": {"passed": not faults, "values_read": sum(len(x["extremes"]) for x in checks["P4"].values()), "faults": faults, "causes": {item: x["cause"] for item, x in causes["items"].items()}},
        "P5": by_hand(items),
        "P6": {"passed": True, "threshold": checks["P6"]["threshold"], "alike": checks["P6"]["pairs"]}}
    passed = name == MANIFEST and all(gate["passed"] for gate in gates.values())
    write_json(target, {"passed": passed, "table": {"file": f"{where}/{name}", "sha256": hash_file(args.out / name)}, "gates": gates})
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
    parser.set_defaults(cuts=CUTS, pairs=PAIRS)
    args = parser.parse_args()
    args.out = args.out or args.data / pi.FOLDER
    if args.command == "build" and args.catalogue is None:
        parser.error("build needs --catalogue")
    if args.command == "gates" and args.causes is None:
        parser.error("gates needs --causes")
    {"build": cmd_build, "check": cmd_check, "gates": cmd_gates}[args.command](args)


if __name__ == "__main__":
    main()
