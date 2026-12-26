"""A second computation of the hourly bars, kept apart from the first (ALPHA_C38 section 3, gate 2).

It reads the raw minute files itself and goes through the minutes one by one. It imports nothing of quantagent and nothing
of u0_minute_bars.py, and it takes from the daily table only which stock-days there are and which were accepted.
``u0_minute_bars.py check --hourly`` calls ``compare``.

The bars, by the label of a minute: 09:30-10:30 (with the opening auction), 10:31-11:30, 13:01-14:00, 14:01-15:00. Open is
that of the first minute with a trade, close that of the last, high and low are over the minutes with a trade; volume and
amount are the sums. A day that was not accepted has no value.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BARS = (("09:30", "10:30"), ("10:31", "11:30"), ("13:01", "14:00"), ("14:01", "15:00"))
NAMES = [f"h{number}_{name}" for number in (1, 2, 3, 4) for name in ("open", "high", "low", "close", "volume", "amount")]
TOLERANCE = 1e-6                                 # relative
SEED, PER_YEAR, OF_DELISTED, OF_REJECTED = 38, 40, 8, 4
DRAWING = (f"{PER_YEAR} stock-days of every year at random (seed {SEED}) from those of the daily table: first {OF_DELISTED} of stocks "
           f"delisted later, then {OF_REJECTED} not accepted, then the others from all of the year's; fewer where the year has fewer")


def one_day(minutes: pd.DataFrame) -> dict:
    """The 24 values of one stock-day from its minutes."""
    out = {}
    for number, (first, last) in enumerate(BARS, 1):
        opening = highest = lowest = closing = np.nan
        volume = amount = 0.0
        for minute in minutes.sort_values("timestamp").itertuples(index=False):
            label = minute.timestamp.strftime("%H:%M")
            if label < first or label > last:
                continue
            volume += minute.volume
            amount += minute.turnover
            if minute.volume > 0:
                if np.isnan(opening):
                    opening, highest, lowest = minute.open, minute.high, minute.low
                highest, lowest, closing = max(highest, minute.high), min(lowest, minute.low), minute.close
        out |= {f"h{number}_open": opening, f"h{number}_high": highest, f"h{number}_low": lowest, f"h{number}_close": closing,
                f"h{number}_volume": volume, f"h{number}_amount": amount}
    return out


def draw(days: pd.DataFrame, delisted: set[str]) -> pd.DataFrame:
    """``PER_YEAR`` random stock-days of every year (all of a year that has fewer), among them days of stocks delisted later
    and days that were not accepted, as far as the year has them."""
    g = np.random.default_rng(SEED)
    days = days.sort_values(["symbol", "trade_date"], ignore_index=True)
    later, rejected = days["symbol"].isin(delisted).to_numpy(), days["quality_status"].ne("OK").to_numpy()
    year, chosen = days["trade_date"].dt.year.to_numpy(), []
    for one in np.unique(year):
        taken: list[int] = []
        for pool, number in ((later, OF_DELISTED), (rejected, OF_REJECTED), (np.ones(len(days), bool), None)):
            left = np.setdiff1d(np.flatnonzero((year == one) & pool), taken)
            want = PER_YEAR - len(taken) if number is None else number
            taken += g.choice(left, min(want, len(left)), replace=False).tolist()
        chosen += taken
    return days.iloc[sorted(chosen)].reset_index(drop=True)


def compare(raw: Path, table: Path, daily: Path, master: Path, start: str, end: str) -> dict:
    """The sample recomputed and compared with the table's rows: relative error at most 1e-6, missing in the same places."""
    days = pd.read_parquet(daily, columns=["symbol", "trade_date", "quality_status"],
                           filters=[("trade_date", ">=", pd.Timestamp(start)), ("trade_date", "<=", pd.Timestamp(end))])
    gone = pd.read_parquet(master, columns=["symbol", "delisting_date"])
    delisted = set(gone.loc[gone["delisting_date"].notna(), "symbol"])
    sample = draw(days, delisted)
    held = pd.read_parquet(table, filters=[("symbol", "in", sorted(set(sample["symbol"])))])
    held = held.set_index(["symbol", "trade_date"])
    absent = differ = 0
    worst, examples = 0.0, []
    for row in sample.itertuples(index=False):
        if (row.symbol, row.trade_date) not in held.index:
            absent += 1
            continue
        mine = held.loc[[(row.symbol, row.trade_date)]]
        if row.quality_status == "OK":
            code, exchange = row.symbol.split(".")
            minutes = pd.read_parquet(raw / exchange / f"{code}.parquet", filters=[
                ("timestamp", ">=", row.trade_date), ("timestamp", "<", row.trade_date + pd.Timedelta(days=1))])
            wanted = one_day(minutes)
        else:
            wanted = dict.fromkeys(NAMES, np.nan)
        a, b = mine[NAMES].iloc[0].to_numpy(dtype=float), np.array([wanted[name] for name in NAMES], dtype=float)
        both = np.isfinite(a) & np.isfinite(b)
        error = np.abs(a[both] - b[both]) / np.where(b[both] != 0, np.abs(b[both]), 1.0)
        worst = max(worst, float(error.max(initial=0.0)))
        wrong = (np.isnan(a) != np.isnan(b))
        wrong[both] |= error > TOLERANCE
        if len(mine) != 1 or wrong.any():
            differ += 1
            examples.append([row.symbol, f"{row.trade_date:%Y-%m-%d}", [name for name, bad in zip(NAMES, wrong) if bad]])
    by_year = sample["trade_date"].dt.year.value_counts().sort_index()
    return {"passed": len(sample) > 0 and absent == 0 and differ == 0, "stock-days": len(sample), "values": len(sample) * len(NAMES),
            "seed": SEED, "drawing": DRAWING, "of stocks delisted later": int(sample["symbol"].isin(delisted).sum()),
            "not accepted": int(sample["quality_status"].ne("OK").sum()), "by year": {int(k): int(v) for k, v in by_year.items()},
            "without a row": absent, "rows that differ": differ, "largest relative error": worst, "examples": examples[:20]}
