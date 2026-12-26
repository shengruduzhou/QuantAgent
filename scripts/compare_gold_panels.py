#!/usr/bin/env python3
"""Every difference between two versions of the certified panel, with its cause (ENG_PANEL33, section 5).

``versions``  goes through the raw bars some stocks at a time, applies the old rules and then
              each new rule on top of the last, and compares the ends of that chain and all
              columns with the files of the old and the new panel.
``prefix``    compares a table with the same table built from data that end earlier, or built
              from other inputs, column by column.

Rows after the last label exit are only counted and compared for equality; no statistic of a
return is computed anywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from quantagent.data.ashare import gold_bridge, panel_states  # noqa: E402
from quantagent.data.ashare.st_announcements import merge_contiguous  # noqa: E402
from quantagent.market_rules.ashare import half_up_cents  # noqa: E402
from scripts import build_u0_full_universe_gold as builder  # noqa: E402

KEYS = ["symbol", "trade_date"]
LAST = builder.LAST_LABEL_EXIT
TRUE, FALSE, UNKNOWN = gold_bridge.MASK_TRUE, gold_bridge.MASK_FALSE, gold_bridge.MASK_UNKNOWN
#: ST stocks of the main boards trade within 10 % from this day on.
ST_BAND_TEN_PERCENT = pd.Timestamp("2026-07-06")
#: Rounding left over by a division or by a running sum; nothing measured is this small.
SAME = 1e-9


def stages(inputs: builder.Inputs) -> list[tuple[str, builder.Inputs]]:
    """The rules one at a time, from those of r29 on; UNKNOWN ST is closed after the last of them."""
    shenzhen = inputs.st[inputs.st["symbol"].str.endswith(".SZ")]
    late = merge_contiguous(shenzhen.assign(effective_end=shenzhen["effective_end"] + pd.Timedelta(days=1)))
    none = inputs.limit_exceptions.iloc[:0]
    old = replace(inputs, st=late.assign(state=TRUE), delisting_periods=inputs.delisting_periods.iloc[:0],
                  limit_exceptions=none, unknown_reference=inputs.unknown_reference.iloc[:0])
    end_day = replace(old, st=shenzhen)
    shanghai = replace(end_day, st=inputs.st)
    limits = replace(shanghai, limit_exceptions=inputs.limit_exceptions, unknown_reference=inputs.unknown_reference)
    return [("0 old rules", old), ("1 Shenzhen end day", end_day), ("2 Shanghai ST", shanghai),
            ("3 price limits", limits), ("4 delisting periods", inputs)]


def same(a: pd.Series, b: pd.Series, tolerance: float = 0.0) -> np.ndarray:
    """Equal, or both missing."""
    if tolerance:
        x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        return (np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= tolerance * np.maximum(np.abs(x), np.abs(y)))
    both = a.isna().to_numpy() & b.isna().to_numpy()
    return both | (a.to_numpy() == b.to_numpy())


def read(folder: Path, name: str, symbols: list[str], columns: list[str] | None = None) -> pd.DataFrame:
    table = ds.dataset(folder / f"{name}.parquet").to_table(filter=pc.field("symbol").isin(symbols), columns=columns)
    return table.to_pandas()


def within(flag: pd.Series, symbol: pd.Series, rows: int) -> np.ndarray:
    """True on a flagged row and on the ``rows - 1`` rows of the stock after it."""
    return flag.astype(float).groupby(symbol, sort=False).transform(
        lambda s: s.rolling(rows, min_periods=1).max()).to_numpy() > 0


class Report:
    """Counts by exchange, year and part of time; and single rows where each has to be named."""

    def __init__(self) -> None:
        self.counts: Counter = Counter()
        self.rows: dict[str, list] = {}

    def add(self, table: str, rows: pd.DataFrame, what: pd.Series | np.ndarray | str) -> None:
        if len(rows) == 0:
            return
        day = pd.to_datetime(rows["trade_date"])
        keys = pd.DataFrame({
            "what": np.asarray(what, dtype=object) if not isinstance(what, str) else what,
            "exchange": gold_bridge.exchange_suffix(rows["symbol"]).to_numpy(), "year": day.dt.year.to_numpy(),
            "part": np.where(day <= LAST, "to_2025_08", "later")})
        for key, n in keys.value_counts().items():
            self.counts[(table, *key)] += int(n)

    def name(self, table: str, rows: pd.DataFrame) -> None:
        self.rows.setdefault(table, []).extend(rows.astype({"trade_date": str}).to_dict("records"))

    def tables(self) -> dict:
        out: dict = {}
        for (table, what, exchange, year, part), n in sorted(self.counts.items(), key=str):
            cell = out.setdefault(table, {}).setdefault(str(what), {}).setdefault(
                exchange, {"to_2025_08": 0, "later": 0, "by_year": {}})
            cell[part] += n
            cell["by_year"][str(year)] = cell["by_year"].get(str(year), 0) + n
        return {"counts": out, "rows": self.rows}


def chain(bars: pd.DataFrame, inputs: builder.Inputs, report: Report) -> pd.DataFrame:
    """States and kept rows under each rule; returns the block with the first and the last of them."""
    before = None
    for name, stage in [*stages(inputs), ("5 unknown ST closed", inputs)]:
        if not name.startswith("5"):
            masked = builder.masked_block(bars.copy(), stage)
            masked = masked[masked["trade_date"] >= inputs.start].sort_values(KEYS, ignore_index=True)
        closed = name.startswith("5")
        # Until the last step a stock of unknown ST state counts as not ST, as in r29.
        judged = masked if closed else masked.assign(mask_is_st=masked["mask_is_st"].replace(UNKNOWN, FALSE))
        kept, _ = gold_bridge.build_labels(judged[[
            *KEYS, "close", "mask_is_st", "mask_is_suspended", "mask_no_trade", "mask_limit_up",
            "in_delisting_period"]], horizons=(1,), last_exit=LAST)
        now = masked[[*KEYS, "mask_is_st", "mask_limit_up", "mask_limit_down", "mask_no_trade", "in_delisting_period"]].copy()
        now["kept"] = now.index.isin(kept.index)
        if before is None:
            first = now
        else:
            for column in ("mask_is_st", "mask_limit_up", "mask_limit_down"):
                changed = before[column].ne(now[column])
                report.add(f"stage {name}: {column}", now[changed], before[column][changed] + " to " + now[column][changed])
            changed = before["kept"].ne(now["kept"])
            report.add(f"stage {name}: rows of the dataset", now[changed], np.where(now["kept"][changed], "in", "out"))
        before = now
    last = now.join(first.drop(columns=KEYS), rsuffix="_old")
    by_stock = masked.groupby("symbol", sort=False)
    last["adjust_factor"] = masked["adjust_factor"]
    last["close"] = masked["close"] / masked["adjust_factor"]
    last["reference"] = by_stock["close"].shift(1) / masked["adjust_factor"]
    last["ex_date"] = by_stock["adjust_factor"].shift(1).notna() & masked["adjust_factor"].ne(by_stock["adjust_factor"].shift(1))
    last["sessions_since_listing"] = masked["sessions_since_listing"]
    return last


def explain_rows(rows: pd.DataFrame, report: Report) -> None:
    """R: every row that left or entered the dataset, by all of its reasons."""
    following = rows.groupby("symbol", sort=False)
    sealed = following["mask_limit_up"].shift(-1).eq(TRUE) & following["mask_limit_up_old"].shift(-1).ne(TRUE)
    freed = following["mask_limit_up"].shift(-1).ne(TRUE) & following["mask_limit_up_old"].shift(-1).eq(TRUE)
    out = {"ST": rows["mask_is_st"].eq(TRUE) & rows["mask_is_st_old"].ne(TRUE),
           "ST unknown": rows["mask_is_st"].eq(UNKNOWN), "delisting period": rows["in_delisting_period"],
           "limit up at t+1": sealed}
    into = {"no longer ST": rows["mask_is_st"].eq(FALSE) & rows["mask_is_st_old"].eq(TRUE), "no limit up at t+1": freed}
    for side, moved, reasons in (("out", rows["kept_old"] & ~rows["kept"], out), ("in", rows["kept"] & ~rows["kept_old"], into)):
        text = pd.Series("", index=rows.index)
        for reason, flag in reasons.items():
            text = text.where(~flag, text + reason + "; ")
        report.add(f"R rows {side}", rows[moved], text[moved].replace("", "NO REASON"))


def explain_states(rows: pd.DataFrame, errata: set, report: Report) -> None:
    """T1 to T4: states against the old ones; UNKNOWN limits of known ST state, each with its reason."""
    traded = rows["mask_no_trade"].eq(FALSE)
    changed = rows["mask_is_st"].ne(rows["mask_is_st_old"]) & traded
    report.add("T1-T3 ST of traded rows", rows[changed], rows["mask_is_st_old"][changed] + " to " + rows["mask_is_st"][changed])
    # In whole cents, as the builder counts: how far the close lies beyond each limit there is.
    close, reference = half_up_cents(rows["close"]), half_up_cents(rows["reference"])
    ticks = [np.maximum(close - half_up_cents(reference * (1 + band) / 100), half_up_cents(reference * (1 - band) / 100) - close)
             for band in (0.05, 0.10, 0.20)]
    near_limit = np.logical_or.reduce([np.abs(n) <= 1 for n in ticks])
    beyond = np.where(rows["mask_is_st"].eq(TRUE), ticks[0], ticks[1]) > 0
    for side in ("mask_limit_up", "mask_limit_down"):
        report.add(f"T4 {side} of traded rows, old", rows[traded], rows[f"{side}_old"][traded])
        report.add(f"T4 {side} of traded rows, new", rows[traded], rows[side][traded])
        open_ = traded & rows[side].eq(UNKNOWN) & rows["mask_is_st"].ne(UNKNOWN) & ~rows["symbol"].str.endswith(".BJ")
        on_errata = pd.Series([k in errata for k in zip(rows["symbol"], rows["trade_date"])], index=rows.index, dtype=bool)
        reason = np.select(
            [rows["reference"].isna(), on_errata, rows["sessions_since_listing"].isna(), rows["ex_date"] & near_limit, beyond],
            ["no previous close", "wrong ex-date", "days since listing not known", "one tick from the limit on an ex-date",
             "close beyond every limit"], "NO REASON")
        report.add(f"T4 {side} still unknown", rows[open_], reason[open_])
        other = open_ & ~np.isin(reason, ["no previous close", "wrong ex-date"])
        report.name(f"T4 {side} still unknown, listed", rows.assign(reason=reason).loc[
            other, [*KEYS, "mask_is_st", "close", "reference", "reason"]])


def compare_execution(old: pd.DataFrame, new: pd.DataFrame, rows: pd.DataFrame, report: Report) -> None:
    """P: prices, volume, factors, gaps and credits; and the chain's ends against both files."""
    both = old.merge(new, on=KEYS, how="outer", suffixes=("", "_new"), indicator=True)
    one = both[both["_merge"] != "both"]
    b_share = one["symbol"].str.match(r"^(900|200)")
    report.add("P rows of one version only", one, one["_merge"].astype(str) + np.where(b_share, " B share", ""))
    both = both[both["_merge"] == "both"]
    states = ("is_st", "st_status", "is_limit_", "limit_up_", "limit_down_")
    for column in [c for c in old.columns if c not in KEYS and not c.startswith(states)]:
        differ = ~same(both[column], both[f"{column}_new"])
        if column in ("amount", "amount_measured"):  # a turnover may be filled, never replaced
            filled = both["amount"].isna() & both["amount_new"].notna()
            report.add("P turnover filled", both[filled], column)
            differ &= ~filled.to_numpy()
        report.add("P columns that differ", both[differ], column)
    for name, frame, suffix in (("old", old, "_old"), ("new", new, "")):
        # A bar without a trade says NOT_TRADED in the file; there is no limit to compare.
        there = rows[rows["mask_no_trade"].eq(FALSE)].merge(
            frame[[*KEYS, "st_status", "limit_up_status", "limit_down_status"]], on=KEYS)
        report.add(f"chain against the {name} execution panel", there, "rows compared")
        for column, mask in (("st_status", "mask_is_st"), ("limit_up_status", "mask_limit_up"), ("limit_down_status", "mask_limit_down")):
            differ = there[column].ne(there[f"{mask}{suffix}"])
            report.add(f"chain against the {name} execution panel", there[differ], f"{column} differs")


def compare_dataset(old: pd.DataFrame, new: pd.DataFrame, rows: pd.DataFrame, report: Report) -> None:
    """L, W, F1 and the kept rows; ``rows`` carries the days near a filled turnover or a factor change."""
    for name, frame, kept in (("old", old, "kept_old"), ("new", new, "kept")):
        found = rows.merge(frame[KEYS], on=KEYS, how="outer", indicator=True)
        found = found[~found["symbol"].str.match(r"^(900|200)")]
        differ = found["_merge"].ne("both") & (found["_merge"].eq("right_only") | found[kept].eq(True)) | (
            found["_merge"].eq("both") & found[kept].ne(True))
        report.add(f"chain against the {name} dataset", found[~differ & found[kept].eq(True)], "rows compared")
        report.add(f"chain against the {name} dataset", found[differ], "rows that differ")
    both = old.merge(new, on=KEYS, suffixes=("", "_new")).merge(
        rows[[*KEYS, "near_filled_turnover", "near_factor_change"]], on=KEYS, how="left", validate="one_to_one")
    report.add("common rows of the dataset", both, "rows")
    allowed = {"turnover_20d": both["near_filled_turnover"], "amihud_20d": both["near_filled_turnover"],
               "volume_ratio_5_20": both["near_factor_change"]}
    never = pd.Series(False, index=both.index)
    for column in builder.FEATURE_COLUMNS:
        near = allowed.get(column, never).to_numpy(dtype=bool)
        differ = ~same(both[column], both[f"{column}_new"], SAME if column in allowed else 0.0)
        report.add("F1 features that differ where they may", both[differ & near], column)
        report.add("F1 features that differ elsewhere", both[differ & ~near], column)
    for h in builder.HORIZONS:
        ends = both[f"label_end_{h}d"]
        differ = (ends <= LAST).to_numpy() & ~same(both[f"forward_return_{h}d"], both[f"forward_return_{h}d_new"])
        report.add("L labels that differ", both[differ], f"forward_return_{h}d")
        written = new[f"forward_return_{h}d"].notna() & ~(new[f"label_end_{h}d"] <= LAST)
        report.add("W labels after the last exit", new[written], f"forward_return_{h}d")


def outside_band(execution: pd.DataFrame, calendar: pd.DatetimeIndex, exceptions: pd.DataFrame, main_board: set,
                 report: Report) -> None:
    """C1 and C2: highs and lows beyond 5 % on days whose limit is said to be 5 %."""
    rows = execution[execution["volume"] > 0].reset_index(drop=True)
    by_stock = rows.groupby("symbol", sort=False)
    place = pd.Series(calendar.get_indexer(rows["trade_date"]), index=rows.index)
    before = by_stock["close"].shift(1)
    valid = (place - place.groupby(rows["symbol"], sort=False).shift(1) == 1) & rows["ca_basis"].fillna("").eq("") & (
        rows["adjust_factor"] == by_stock["adjust_factor"].shift(1)) & rows["trade_date"].lt(ST_BAND_TEN_PERCENT)
    up, down = np.floor(before * 105 + 0.5 + 1e-7) / 100, np.floor(before * 95 + 0.5 + 1e-7) / 100
    beyond = (rows["high"] > up + 1e-6) | (rows["low"] < down - 1e-6)
    by_a_tick = (rows["high"] > up + 0.01 + 1e-6) | (rows["low"] < down - 0.01 - 1e-6)
    st = valid & rows["st_status"].eq(TRUE) & rows["symbol"].isin(main_board)
    report.add("C1 ST rows", rows[st], "rows")
    report.add("C1 ST rows", rows[st & beyond], "outside 5 %")
    exempt = pd.Series(False, index=rows.index)
    for item in exceptions[exceptions["effective_start"] < ST_BAND_TEN_PERCENT].itertuples():
        exempt |= rows["symbol"].eq(item.symbol) & rows["trade_date"].ge(item.effective_start) & rows["trade_date"].lt(item.effective_end)
    exempt &= valid & rows["st_status"].eq(FALSE)
    report.add("C2 S shares", rows[exempt], "rows")
    report.add("C2 S shares", rows[exempt & by_a_tick], "beyond 5 % and a tick")


def versions(u0: Path, old: Path, new: Path, start: str) -> dict:
    inputs = builder.load_inputs(u0, start=start, end="")
    bars, inputs = inputs.panel, replace(inputs, panel=pd.DataFrame())
    calendar = pd.DatetimeIndex(np.sort(bars["trade_date"].unique()))
    main_board = set(inputs.master.loc[inputs.master["board"].isin(["SH_Main", "SZ_Main"]), "symbol"])
    errata = set(zip(inputs.unknown_reference["symbol"], inputs.unknown_reference["trade_date"]))
    evidence = inputs.st[inputs.st["symbol"].str.endswith(".SH")]
    report = Report()
    features = [*KEYS, *builder.FEATURE_COLUMNS, *[f"forward_return_{h}d" for h in builder.HORIZONS]]
    for block in builder.symbol_blocks(bars):
        symbols = sorted(block["symbol"].unique())
        rows = chain(block, inputs, report)
        kept = block["trade_date"] >= inputs.start
        source = block.loc[kept, [*KEYS, "amount_source", "serving_provider", "close"]].reset_index(drop=True)
        assert rows[KEYS].equals(source[KEYS])
        filled = source["amount_source"].ne("") & source["amount_source"].ne(source["serving_provider"])
        new_execution = read(new, "execution_panel", symbols)
        rows["near_filled_turnover"] = within(filled, rows["symbol"], 20)
        rows["near_factor_change"] = within(rows["ex_date"], rows["symbol"], 20)
        explain_rows(rows, report)
        explain_states(rows, errata, report)
        shanghai = rows[rows["symbol"].str.endswith(".SH")]
        if len(shanghai):  # a block may hold no stock of Shanghai
            dated = gold_bridge.spell_state(shanghai, evidence, complete=())
            report.add("T2 Shanghai's ST against the evidence", shanghai[shanghai["mask_is_st"].ne(dated)], "differs")
        compare_execution(read(old, "execution_panel", symbols), new_execution, rows, report)
        new_dataset = read(new, "dataset", symbols, [*features, *[f"label_end_{h}d" for h in builder.HORIZONS]])
        old_dataset = read(old, "dataset", symbols, features)
        label_ends = new_dataset[[*KEYS, *[f"label_end_{h}d" for h in builder.HORIZONS]]]
        old_dataset = old_dataset.merge(label_ends, on=KEYS, how="left")
        compare_dataset(old_dataset, new_dataset, rows, report)
        outside_band(new_execution, calendar, inputs.limit_exceptions, main_board, report)
        report.add("U rows of the dataset, old", old_dataset, "rows")
        report.add("U rows of the dataset, new", new_dataset, "rows")
    stocks = set(bars["symbol"].unique())
    for name in ("execution_panel", "dataset"):
        gone = ds.dataset(old / f"{name}.parquet").to_table(columns=KEYS, filter=~pc.field("symbol").isin(sorted(stocks))).to_pandas()
        b_share = gone["symbol"].str.match(r"^(900|200)")
        report.add(f"P stocks of the old {name} only", gone, np.where(b_share, "B share", "OTHER"))
    return report.tables()


def prefix(full: Path, cut: Path, last_day: str, columns: list[str]) -> dict:
    """Rows and values of ``cut`` that are not those of ``full`` up to ``last_day``."""
    whole, part = ds.dataset(full), ds.dataset(cut)
    names = columns or [c for c in part.schema.names if c not in KEYS]
    symbols = sorted(set(part.to_table(columns=["symbol"]).column("symbol").unique().to_pylist())
                     | set(whole.to_table(columns=["symbol"]).column("symbol").unique().to_pylist()))
    differ: Counter = Counter()
    compared = 0
    for i in range(0, len(symbols), builder.SYMBOLS_PER_BLOCK):
        chosen = pc.field("symbol").isin(symbols[i:i + builder.SYMBOLS_PER_BLOCK])
        if last_day:
            chosen &= pc.field("trade_date") <= pd.Timestamp(last_day)
        ends = [f"label_end_{h}d" for h in builder.HORIZONS if f"forward_return_{h}d" in names]
        a, b = (d.to_table(filter=chosen, columns=[*KEYS, *dict.fromkeys([*names, *ends])]).to_pandas() for d in (whole, part))
        both = a.merge(b, on=KEYS, how="outer", suffixes=("", "_cut"), indicator=True)
        differ["rows of one table only"] += int((both["_merge"] != "both").sum())
        both = both[both["_merge"] == "both"]
        compared += len(both)
        for name in names:
            unequal = ~same(both[name], both[f"{name}_cut"])
            if last_day and name.startswith("forward_return_"):  # a label may be read only where it had ended
                unequal &= (both[f"label_end_{name.removeprefix('forward_return_')}"] <= last_day).to_numpy()
            differ[name] += int(unequal.sum())
    return {"rows_compared": compared, "columns": len(names), "differ": {k: v for k, v in differ.items() if v}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("versions")
    one.add_argument("--u0-root", type=Path, default=builder.U0)
    one.add_argument("--old", type=Path, required=True)
    one.add_argument("--new", type=Path, required=True)
    one.add_argument("--start-date", default="2016-01-01")
    two = commands.add_parser("prefix")
    two.add_argument("--full", type=Path, required=True)
    two.add_argument("--cut", type=Path, required=True)
    two.add_argument("--last-day", default="", help="compare the rows up to this day only")
    two.add_argument("--columns", default="", help="comma-separated; default: all")
    for command in (one, two):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "versions":
        out = versions(args.u0_root, args.old, args.new, args.start_date)
    else:
        out = prefix(args.full, args.cut, args.last_day, [c for c in args.columns.split(",") if c])
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
