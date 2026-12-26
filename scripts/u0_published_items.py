"""The table of the published trading characteristics (``factors.published_items``) and its checks.

  build   one float32 array for each item, stocks x sessions from 2016-01-04 to 2025-08-29, into <data>/u0/published_items_v1/;
          refused when the names are not those of the item-by-item table (--catalogue)
  check   P0 to P4 and P6 to checks.json beside them; when P0, P1 and P2 pass, the manifest without which nothing can be loaded

P0 the inputs are those of ``fields.build`` · P1 the plain program of tests/factors/test_published_items.py on random stock-days · P2 the same from
files cut on four days, whose values are kept in cut_days.parquet: control 3 of ALPHA_C37 ranks and scores those · P3 coverage · P4 quantiles and extremes · P5 companies by hand, in the tests · P6 items that say the same.
No return after a signal day is read, nothing is judged. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import sys
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from quantagent.data.manifest import DataManifest, hash_file, utc_now_iso
from quantagent.factors import fields
from quantagent.factors import published_items as pi
from scripts.u0_fundamentals_build import code_state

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
UNCHECKED, STOCKS, SESSIONS, REBUILT, PROOF = "manifest.unchecked.json", "symbols.parquet", "sessions.parquet", "cut_days.parquet", "proof.json"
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


def until(world: dict, day: pd.Timestamp) -> dict:
    """What was known at 22:00 of a day, by ``available_at`` where a source has it. That a membership ended is known when the next one is."""
    known = world["membership"]["available_at"] <= day + fields.DECISION
    members, unknown = world["membership"][known], world["membership"][~known]
    following = members["symbol"].map(unknown.groupby("symbol")["start_date"].min())
    end = members["end_date"].where((members["end_date"] <= day) & (following.isna() | (members["end_date"] >= following)))
    panel = world["panel"][world["panel"]["trade_date"] <= day]
    if "available_at" in panel:
        panel = panel[panel["available_at"] <= day + fields.DECISION].drop(columns="available_at")
    return dict(panel=panel, shares=world["shares"][world["shares"]["available_at"] <= day + fields.DECISION],
                membership=members.assign(end_date=end), listed=world["listed"].where(world["listed"] <= day), calendar=world["calendar"][world["calendar"] <= day])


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


def write_proof(folder: Path, identical: bool, cells: dict[str, int], planned: dict[str, int], days: list[str], inputs: dict[str, str], outputs: dict[str, str]) -> bool:
    """``proof.json``, the one form in which control 3 of ALPHA_C37 reads a cut-day proof. ``cells``: how many were compared, by column.

    It passes when every planned column was compared on every planned cell of the four days and all of them are identical bit for bit. Ranks are not
    looked at. ``inputs`` and ``outputs`` are named by their path under runtime/data.
    """
    passed = bool(identical and planned and all(planned.values()) and cells == planned and tuple(days) == CUTS and outputs)
    write_json(folder / PROOF, {"passed": passed, "days": list(days), "columns": {name: {"cells": n} for name, n in cells.items()}, "inputs": inputs, "outputs": outputs,
                                "code": code_files(), "values": {"file": REBUILT, "sha256": hash_file(folder / REBUILT)}})
    return passed


def cmd_build(args: argparse.Namespace) -> None:
    if other := (told := named_in(args.catalogue)).keys() ^ set(pi.ITEMS):
        raise SystemExit(f"refusing to build: only one of the program and {args.catalogue} has {sorted(other)}")
    before, code, started = pinned(args.data), code_state(), perf_counter()
    unfinished = args.out.with_name(f".{args.out.name}.unfinished")
    if args.out.exists() or unfinished.exists():
        raise SystemExit(f"refusing to write: {args.out} or {unfinished} is there")
    p = pi.trading(**read(args.data))
    first = first_of(p.sessions)
    unfinished.mkdir(parents=True)

    def make(name: str, shape: tuple[int, int]) -> np.ndarray:
        return np.lib.format.open_memmap(unfinished / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape)

    for array in pi.compute(p, first, make, args.workers).values():
        array.flush()
    p.symbols.to_frame(index=False, name="symbol").to_parquet(unfinished / STOCKS, index=False)
    p.sessions[first:].to_frame(index=False, name="session").to_parquet(unfinished / SESSIONS, index=False)
    if before != pinned(args.data):
        raise SystemExit("an input changed during the build; the folder stays unfinished")
    hashes = {path.name: hash_file(path) for path in sorted(unfinished.iterdir())}
    DataManifest(
        dataset_name="published_items", vendor="derived", fetch_time=utc_now_iso(), start_date=str(p.sessions[first].date()), end_date=str(p.sessions[-1].date()),
        symbols=tuple(p.symbols), universe="Shanghai and Shenzhen A shares of the certified panels, delisted ones included", raw_paths=tuple(INPUTS),
        output_paths=tuple(hashes), row_count=int(np.isfinite(p.close[:, first:]).sum()), column_count=len(pi.ITEMS), content_hashes=hashes,
        warnings=("no_predictive_statistic_was_computed_first_look_must_be_preregistered",),
        extra={**code, "code_sha256": code_files(), "catalogue_sha256": hash_file(args.catalogue), "file_sha256": hashes, "inputs": before, "gates": {}, "items": {k: vars(v) | {"in_the_table": told[k]} for k, v in pi.ITEMS.items()}, "build": usage(started)},
    ).write(unfinished / UNCHECKED)
    os.replace(unfinished, args.out)
    print(f"{args.out}: {len(p.symbols)} stocks x {len(p.sessions) - first} sessions x {len(hashes) - 2} items", usage(started))


# -- the gates ------------------------------------------------------------------------------------------

def same_inputs(p: pi.Trading, world: dict, at_once: int = 600) -> dict:
    """P0: prices, shares, universe and industries are those of ``fields.build``, for every stock."""
    from tests.factors.test_published_items import no_flows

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
    from tests.factors.test_published_items import Everyone, same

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


def from_truncated_files(items: pi.Items, world_until: Callable[[str], dict], cuts: tuple[str, ...], workers: int, keep: Path) -> dict:
    """P2: every session up to each cut, bit for bit. The values of the four days themselves, all stocks and items, go into ``keep``."""
    out, days = {}, []
    for cut in cuts:
        p = pi.trading(**world_until(cut))
        first = first_of(p.sessions)
        then, rows, n = pi.compute(p, first, workers=workers), items.symbols.get_indexer(p.symbols), len(p.sessions) - first
        other = np.setdiff1d(np.arange(len(items.symbols)), rows)
        different, filled, cells = {}, {}, {}
        for name, x in then.items():
            whole = items.values[name][:, :n]
            filled[name], cells[name] = int(np.isfinite(x).sum()), whole.size
            if count := int((~((whole[rows] == x) | np.isnan(whole[rows]) & np.isnan(x))).sum()) + int(np.isfinite(whole[other]).sum()):
                different[name] = count
        if p.sessions[-1] != pd.Timestamp(cut):
            raise SystemExit(f"{cut} is no session")
        days.append(pd.DataFrame({"symbol": p.symbols, "trade_date": p.sessions[-1], **{name: x[:, -1] for name, x in then.items()}}))
        out[cut] = {"sessions": n, "stocks": len(rows), "cells_compared": cells, "different_cells": different, "filled": filled}
    pd.concat(days, ignore_index=True).to_parquet(keep, index=False)
    return {"passed": bool(out) and all(not x["different_cells"] and all(x["filled"].values()) for x in out.values()), "columns": list(pi.ITEMS),
            "rebuilt_values": {"file": keep.name, "sha256": hash_file(keep), "rows": sum(map(len, days))}, "cuts": out}


def described(items: pi.Items, p: pi.Trading, first: int) -> tuple[dict, dict]:
    """P3: share of the universe's stock-days that have the item. P4: quantiles by year, and the stocks with the most extreme values."""
    universe, value, year = p.universe[:, first:], p.market_cap[:, first:], items.sessions.year.to_numpy()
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
    out, manifest, rebuilt = (args.out / name for name in ("checks.json", "manifest.json", REBUILT))
    if there := [str(x) for x in (out, manifest, rebuilt, args.out / PROOF) if x.exists()]:
        raise SystemExit(f"refusing to overwrite {there}")
    before, code, started = pinned(args.data), code_state(), perf_counter()
    about = json.loads((args.out / UNCHECKED).read_text(encoding="utf-8"))
    items = pi.load(args.out, hash_file(args.out / UNCHECKED), UNCHECKED)
    world = read(args.data)
    p = pi.trading(**world)
    first = first_of(p.sessions)
    if not (p.symbols.equals(items.symbols) and p.sessions[first:].equals(items.sessions)):
        raise SystemExit("the table has another grid than its inputs")
    result = {"unchecked_manifest_sha256": hash_file(args.out / UNCHECKED), "inputs": before, "table_sha256": about["extra"]["file_sha256"], **code}
    for name, gate in (("P0", lambda: same_inputs(p, world)), ("P1", lambda: against_the_plain_program(items, world, p.universe[:, first:], args.pairs)),
                       ("P2", lambda: from_truncated_files(items, lambda day: read(args.data, day), args.cuts, args.workers, rebuilt))):
        result[name] = gate()
        print(name, result[name]["passed"], usage(started), flush=True)
        if name == "P1":
            del world["panel"]
    result["P3"], result["P4"] = described(items, p, first)
    result["P6"], result["cost_cap"] = alike(items, p.universe[:, first:]), cap_binds(p, first)
    result["below_least_coverage"] = [name for name, x in result["P3"].items() if not x["enough"]]
    result["code_sha256"], result["runtime"], result["limit"] = code_files(), usage(started), LIMIT
    if before != pinned(args.data):
        raise SystemExit("an input changed during the checks; nothing was written")
    write_json(out, result)
    cuts, before_each = result["P2"]["cuts"], [int((items.sessions <= pd.Timestamp(cut)).sum()) for cut in CUTS]
    write_proof(args.out, result["P2"]["passed"], {name: sum(x["cells_compared"].get(name, 0) for x in cuts.values()) for name in result["P2"]["columns"]},
                dict.fromkeys(pi.ITEMS, sum(before_each) * len(items.symbols)), list(cuts), before,
                {f"{pi.FOLDER}/{name}": sha for name, sha in result["table_sha256"].items() if name.endswith(".npy")})
    gates = {name: result[name]["passed"] for name in ("P0", "P1", "P2")}
    if all(gates.values()):
        about["extra"]["gates"], about["quality_status"], about["pit_violation_count"] = {**gates, "checks_sha256": hash_file(out)}, "passed", 0
        about["warnings"] = [*about["warnings"], *(f"coverage_below_{LEAST_COVERAGE}_in_some_year:{name}" for name in result["below_least_coverage"])]
        write_json(manifest, about)
        print("manifest.json", hash_file(manifest))
    print(json.dumps(gates), result["runtime"], "below the least coverage:", result["below_least_coverage"])
    if not all(gates.values()):
        raise SystemExit(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "check"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA / pi.FOLDER)
    parser.add_argument("--catalogue", type=Path, help="build: configs/alpha_c37_catalogue.csv, the item-by-item table")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.set_defaults(cuts=CUTS, pairs=PAIRS)
    args = parser.parse_args()
    if args.command == "build" and args.catalogue is None:
        parser.error("build needs --catalogue")
    {"build": cmd_build, "check": cmd_check}[args.command](args)


if __name__ == "__main__":
    main()
