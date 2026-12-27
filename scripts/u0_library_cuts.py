"""Do the 158 library factors of the certified panel r33 look ahead? The cut-day proof behind control 3 of ALPHA_C37.

For each of four days everything is made again by the builders of the stored files, from inputs that hold only what was known at 22:00 of that day:

  raw bars, second-source turnovers, factors  --build_u0_full_universe_gold-->  scoring rows with the 15 base features
  scoring rows  --build_full_universe_price_factors.write_family-->  83 factors of Alpha101 and 60 of GTJA191 (all of both libraries are computed)

A row is known by its ``available_at``; the later rows do not exist in the files the builders read. The history always starts on the panel's first day:
recursive means and running sums carry every earlier day, so a shorter one need not give the same bits. The builder's ``build`` itself is not called,
because it goes on to compute later returns. States (ST, delisting periods, halts, limits) are none of the 158 factors and enter none: they are left out.

  day      one of the four days, in a process of its own, which gives its memory back; its result waits in <work>/<day>
  collect  the four results, if they come from the same files and the same code, to the result file and proof.json; then they are removed from <work>

The result file and proof.json, which the hybrid's program reads, pass when, on the last 60 sessions up to each day, every factor of every stock equals the stored file bit for bit, missing in the
same places, and the prices and volumes that the libraries read do so over the whole history. The rebuilt values of the four days are kept whatever comes
out: the hybrid's program ranks them within the universe of the day and scores them, and those ranks decide control 3. Nothing finished is overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quantagent.data.manifest import hash_file, utc_now_iso
from quantagent.factors.fields import DECISION
from scripts import build_full_universe_price_factors as library
from scripts import build_u0_full_universe_gold as gold
from scripts import u0_cut_days as cut_days
from scripts.e1_econ_test import ALPHA_FEATURES, BASE_FEATURES, GTJA_FEATURES
from scripts.u0_fundamentals_build import code_state
from scripts.u0_cut_days import DATA, LIMIT, PROOF, REBUILT, aside, code_files, unchanged, usage, write_json, write_proof

FOLDER, RESULT, DAY = "u0/library_cut_days_v1", "result.json", "day.json"
#: the stored files as ALPHA_C33 registered them (section 11), and the factors of the 158 that its first round takes from each
PANEL = "gold/full_universe_r33"
STORED = {"scoring_panel": "5efaeab1e3ce777dc769e731ff8352b5272a228a7601f707e834a44bb7fc3dc9", "factors_alpha101": "a62ff7571f46d5c103e9740d4ff1fba35ed5acfb7f90d71376b2aa881fbc9bf8",
          "factors_gtja191": "d5fb170227df2c2a277c075bf9fe273b80bf46f26f561be33f85378072d9aa4c"}
FACTORS = {"scoring_panel": BASE_FEATURES, "factors_alpha101": ALPHA_FEATURES, "factors_gtja191": GTJA_FEATURES}
START, SESSIONS = "2016-01-01", 60               # the builder's own first day; r33 was built without another
READ_BY_THE_LIBRARIES = [c for c in library.BASE_COLUMNS if c not in ("symbol", "trade_date")]
#: what the values come from; the other inputs of the panel builder give states only
CUT_FILES = ("panel", "security_master", "adjust_factors", "measured_turnover")
EXCHANGES, SHOWN = {".SH": 0, ".SZ": 1, ".BJ": 2}, 5


def pinned(data: Path) -> dict[str, dict]:
    """sha256 of the raw inputs, which the panel builder checks itself, and of the stored files."""
    stored = {name: hash_file(data / PANEL / f"{name}.parquet") for name in STORED}
    if stored != STORED:
        raise SystemExit(f"not the registered files: {[name for name in STORED if stored[name] != STORED[name]]}")
    return {"raw_inputs": gold.registered_inputs(data / "u0"), "stored": stored}


def planned_rows(data: Path, day: pd.Timestamp) -> dict:
    """How many rows there are to compare, counted on the stored scoring rows before anything is rebuilt: of the last sessions up to ``day`` for the
    factors, of the whole history for what the libraries read. ``first``: the first of those sessions and of the history."""
    days = pd.Series(pq.read_table(data / PANEL / "scoring_panel.parquet", columns=["trade_date"])["trade_date"].to_numpy())
    each = days[days <= day].value_counts().sort_index()
    if each.index[-1] != day:
        raise SystemExit(f"{day.date()} is no session of the panel")
    return {"factors": int(each.iloc[-SESSIONS:].sum()), "history": int(each.sum()), "first": [each.index[-min(SESSIONS, len(each))], each.index[0]]}


# -- the inputs of the day ------------------------------------------------------------------------------

def known(column: pa.ChunkedArray | pa.Array, moment: pd.Timestamp) -> np.ndarray:
    """Which rows were available at ``moment``; one without a time was not."""
    each = column.dictionary_encode()
    each = each.combine_chunks() if isinstance(each, pa.ChunkedArray) else each
    times = pd.to_datetime(each.dictionary.to_pandas(), format="ISO8601" if pa.types.is_string(each.dictionary.type) else None).to_numpy(dtype="datetime64[ns]")
    code = each.indices.to_pandas().fillna(-1).to_numpy().astype(int)
    return np.append(times <= moment.to_datetime64(), False)[code]


def cut_file(source: Path, target: Path, moment: pd.Timestamp) -> dict[str, int]:
    """Copy the rows known at ``moment``, a part at a time."""
    file, rows, kept = pq.ParquetFile(source), 0, 0
    with pq.ParquetWriter(target, file.schema_arrow) as writer:
        for batch in file.iter_batches(1 << 20):
            inside = batch.filter(pa.array(known(batch.column("available_at"), moment)))
            rows, kept = rows + len(batch), kept + len(inside)
            writer.write_batch(inside)
    return {"rows": rows, "kept": kept}


def cut_inputs(u0: Path, target: Path, day: pd.Timestamp) -> dict[str, dict]:
    """The folder that the panel builder reads, as it was on ``day``."""
    out = {}
    for name, file in gold.INPUT_FILES.items():
        path = target / file
        path.parent.mkdir(parents=True, exist_ok=True)
        if name in CUT_FILES:
            out[name] = cut_file(u0 / file, path, day + DECISION)
        else:
            path.symlink_to(u0 / file)
    evidence = Path(gold.INPUT_FILES["st_evidence_sse"]).with_name("st_evidence_sse.manifest.json")
    (target / evidence).symlink_to(u0 / evidence)
    path = target / gold.INPUT_FILES["security_master"]
    master = pd.read_parquet(path)               # the row was known, the end of the listing was not
    master["delisting_date"] = master["delisting_date"].where(master["delisting_date"] <= day)
    master.to_parquet(path, index=False)
    return out


def scoring_panel(u0: Path, path: Path) -> None:
    """The scoring rows by the steps of the panel builder, up to where it turns to later returns."""
    inputs = gold.load_inputs(u0, start=START, end="")
    panel, periods = inputs.panel, inputs.delisting_periods.iloc[:0]
    inputs = replace(inputs, panel=pd.DataFrame(), suspension=None, st=None, st_complete=frozenset(), delisting_periods=periods, limit_exceptions=None, unknown_reference=None)
    writer = None
    for bars in gold.symbol_blocks(panel):
        masked = gold.masked_block(bars, inputs)
        masked.attrs = {}
        masked = masked[masked["trade_date"] >= START].drop(columns=["sessions_since_listing", *(f"raw_{c}" for c in gold.gold_bridge.PRICE_COLUMNS)])
        rows = gold.scoring_rows(gold.build_features(masked))[[*library.BASE_COLUMNS, *BASE_FEATURES]]
        table = pa.Table.from_pandas(rows, preserve_index=False)
        writer = writer or pq.ParquetWriter(path, table.schema)
        writer.write_table(table.cast(writer.schema))
    writer.close()


# -- against the stored files ---------------------------------------------------------------------------

def rows_of(path: Path, first: pd.Timestamp, last: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """Place in the file and number (stock and day) of every row between two days, by number."""
    table = pq.read_table(path, columns=["symbol", "trade_date"], read_dictionary=["symbol"]).unify_dictionaries().combine_chunks()
    symbol, day = table["symbol"].chunk(0), table["trade_date"].to_numpy().astype("datetime64[D]")
    stock = np.array([int(s[:-3]) * 10 + EXCHANGES[s[-3:]] for s in symbol.dictionary.to_pylist()], dtype=np.int64)
    place = np.flatnonzero((day >= first.to_datetime64().astype("datetime64[D]")) & (day <= last.to_datetime64().astype("datetime64[D]")))
    number = stock[symbol.indices.to_numpy()[place]] * 100_000 + day[place].astype(np.int64)
    order = np.argsort(number, kind="stable")
    if (np.diff(number[order]) == 0).any():
        raise SystemExit(f"{path}: two rows for one stock and day")
    return place[order], number[order]


def cell_name(number: int) -> list[str]:
    stock, day = divmod(int(number), 100_000)
    return [f"{stock // 10:06d}{next(x for x, n in EXCHANGES.items() if n == stock % 10)}", str(np.datetime64(day, "D"))]


def column(path: Path, name: str, place: np.ndarray) -> np.ndarray:
    values = pq.read_table(path, columns=[name])[name]
    if values.type != pa.float64():
        raise SystemExit(f"{path}: {name} is {values.type}, not a float64")
    return values.to_numpy()[place]


def compared(ours: Path, stored: Path, names: list[str], first: pd.Timestamp, day: pd.Timestamp) -> dict:
    """Bit for bit, two missing values being equal. A row that only one of the files has makes every one of its cells different."""
    (mine, a), (theirs, b) = rows_of(ours, first, day), rows_of(stored, first, day)
    both, in_a, in_b = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    only = {"only_rebuilt": np.setdiff1d(a, b, assume_unique=True), "only_stored": np.setdiff1d(b, a, assume_unique=True)}
    extra = sum(map(len, only.values()))
    today = both % 100_000 == day.to_datetime64().astype("datetime64[D]").astype(np.int64)
    filled, filled_today, different, cells = {}, {}, {}, {}
    for name in names:
        x, y = column(ours, name, mine[in_a]), column(stored, name, theirs[in_b])
        filled[name], filled_today[name], cells[name] = int(np.isfinite(y).sum()), int(np.isfinite(y[today]).sum()), len(x) + extra
        wrong = (x.view(np.int64) != y.view(np.int64)) & ~(np.isnan(x) & np.isnan(y))
        if extra or wrong.any():
            gap = np.abs(x - y)[wrong & np.isfinite(x) & np.isfinite(y)]
            different[name] = {
                "cells": int(wrong.sum()) + extra, "on_the_day": int((wrong & today).sum()), "missing_only_rebuilt": int((wrong & np.isnan(x)).sum()),
                "missing_only_stored": int((wrong & np.isnan(y)).sum()), "largest": float(gap.max(initial=0.0)),
                "first_cells": [[*cell_name(both[k]), float(x[k]), float(y[k])] for k in np.flatnonzero(wrong)[:SHOWN]]}
    return {"from": str(first.date()), "rows": len(both), **{k: {"rows": len(v), "first": [cell_name(n) for n in v[:SHOWN]]} for k, v in only.items()},
            "cells_compared": cells, "filled": filled, "filled_on_the_day": filled_today, "different": different}


def on_the_day(files: dict[str, Path], day: pd.Timestamp) -> pd.DataFrame:
    """The 158 rebuilt values of every stock with a row on ``day``."""
    parts, numbers = {}, None
    for name, path in files.items():
        place, number = rows_of(path, day, day)
        if numbers is not None and not np.array_equal(number, numbers):
            raise SystemExit(f"{path} has other rows than its input")
        numbers = number
        parts |= {factor: column(path, factor, place) for factor in FACTORS[name]}
    return pd.DataFrame({"symbol": [cell_name(n)[0] for n in numbers], "trade_date": day, **parts})


def one_day(data: Path, work: Path, day: pd.Timestamp) -> tuple[dict, pd.DataFrame]:
    started, plan = perf_counter(), planned_rows(data, day)
    first, start = plan.pop("first")
    kept = cut_inputs(data / "u0", work / "u0", day)
    files = {name: work / f"{name}.parquet" for name in STORED}
    stored = {name: data / PANEL / f"{name}.parquet" for name in STORED}
    scoring_panel(work / "u0", files["scoring_panel"])
    shutil.rmtree(work / "u0")
    out = {"planned_rows": plan, "input_rows": kept, "read_by_the_libraries": compared(files["scoring_panel"], stored["scoring_panel"], READ_BY_THE_LIBRARIES, start, day)}
    panel = library._load_panel(files["scoring_panel"], None)
    for family in library.FAMILIES:
        library.write_family(panel, family, files[f"factors_{family}"])
        print(f"{day.date()} {family}", usage(started), flush=True)
    del panel
    out["factors"] = {name: compared(files[name], stored[name], FACTORS[name], first, day) for name in STORED}
    values = on_the_day(files, day)
    for path in files.values():
        path.unlink()
    out["passed"] = (not any(x["different"] or x["only_rebuilt"]["rows"] or x["only_stored"]["rows"] for x in (out["read_by_the_libraries"], *out["factors"].values()))
                     and out["read_by_the_libraries"]["cells_compared"] == dict.fromkeys(READ_BY_THE_LIBRARIES, plan["history"]))
    out["runtime"] = usage(started)
    print(day.date(), "passed" if out["passed"] else "DIFFERENT", {k: v["cells"] for x in out["factors"].values() for k, v in x["different"].items()}, out["runtime"], flush=True)
    return out, values


def cmd_day(args: argparse.Namespace) -> None:
    if (args.work / args.day).exists():
        raise SystemExit(f"refusing to write: {args.work / args.day} is there")
    loaded, before, code = code_files(), pinned(args.data), code_state()
    with aside(args.work / args.day) as unfinished:
        found, values = one_day(args.data, unfinished, pd.Timestamp(args.day))
        now = unchanged(before, lambda: pinned(args.data), loaded)
        values.to_parquet(unfinished / REBUILT, index=False)
        write_json(unfinished / DAY, {"day": args.day, "found": found, "values_sha256": hash_file(unfinished / REBUILT), "inputs": before, "code_sha256": now, **code})
        os.replace(unfinished, args.work / args.day)


def cmd_collect(args: argparse.Namespace) -> None:
    out = args.out or args.data / FOLDER
    if out.exists():
        raise SystemExit(f"refusing to write: {out} is there")
    if absent := [cut for cut in cut_days.CUTS if not (args.work / cut / DAY).exists()]:
        raise SystemExit(f"not finished: {absent}")
    before, state = pinned(args.data), code_state()
    each = {cut: json.loads((args.work / cut / DAY).read_text(encoding="utf-8")) for cut in cut_days.CUTS}
    code = each[cut_days.CUTS[0]]["code_sha256"]
    now = code_files()
    for cut, one in each.items():
        if one["day"] != cut or one["inputs"] != before or hash_file(args.work / cut / REBUILT) != one["values_sha256"]:
            raise SystemExit(f"{cut}: not a result from the registered files")
        if one["code_sha256"] != code or any(code.get(name, sha) != sha for name, sha in now.items()) or any(one[name] != state[name] for name in state):
            raise SystemExit(f"{cut}: another version of the code")
    cuts, names = {cut: one["found"] for cut, one in each.items()}, [name for some in FACTORS.values() for name in some]

    def over_the_days(what: str) -> dict[str, int]:
        return {name: sum(c["factors"][file][what].get(name, 0) for c in cuts.values()) for file, some in FACTORS.items() for name in some}

    empty = [name for name, n in over_the_days("filled_on_the_day").items() if not n]
    values = pd.concat([pd.read_parquet(args.work / cut / REBUILT) for cut in cuts], ignore_index=True)
    with aside(out) as unfinished:
        values.to_parquet(unfinished / REBUILT, index=False)
        passed = write_proof(unfinished, all(c["passed"] for c in cuts.values()) and not empty, over_the_days("cells_compared"),
                                   dict.fromkeys(names, sum(c["planned_rows"]["factors"] for c in cuts.values())), list(cuts),
                                   {x["path"].removeprefix("runtime/data/"): x["sha256"] for x in before["raw_inputs"].values()},
                                   {f"{PANEL}/{name}.parquet": sha for name, sha in before["stored"].items()}, code)
        write_json(unfinished / RESULT, {
            "result": "PASS" if passed else "FAIL", "made_at": utc_now_iso(),
            "rule": f"every one of the {len(names)} factors on the last {SESSIONS} sessions up to each day, and what the libraries read on every session, equal the stored files bit for bit and are "
                    "missing in the same places; each has a value on one of the days. Control 3 of ALPHA_C37 is decided by the ranks of the rebuilt values, which the hybrid's program makes",
            "columns": names, "columns_without_any_value": empty, "cells_compared": sum(over_the_days("cells_compared").values()),
            "different_factors": sorted({n for c in cuts.values() for x in c["factors"].values() for n in x["different"]}), "cuts": cuts,
            "rebuilt_values": {"file": REBUILT, "sha256": hash_file(unfinished / REBUILT), "rows": len(values)}, "inputs": before,
            "settings": {"first_day": START, "adjustment": "hfq", "factors_at_once": library.FACTORS_AT_ONCE, "known_at": "22:00 of the day, by available_at"},
            **state, "code_sha256": code, "limit": LIMIT})
        os.replace(unfinished, out)
    for cut in cuts:
        shutil.rmtree(args.work / cut)
    if not any(args.work.iterdir()):
        args.work.rmdir()
    print("PASS" if passed else "FAIL", hash_file(out / RESULT), "proof.json", hash_file(out / PROOF))
    if not passed:
        raise SystemExit(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("day", "collect"))
    parser.add_argument("--day", choices=cut_days.CUTS, help="day: which one")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, help=f"collect: a new folder; <data>/{FOLDER} without it")
    parser.add_argument("--work", type=Path, required=True, help="the folder of the four results; a day needs about 10 GB in it while it runs")
    args = parser.parse_args()
    if (args.command == "day") != (args.day is not None):
        parser.error("--day goes with day, and only with it")
    {"day": cmd_day, "collect": cmd_collect}[args.command](args)


if __name__ == "__main__":
    main()
