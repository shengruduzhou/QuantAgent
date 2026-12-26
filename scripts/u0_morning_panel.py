"""An execution panel whose day runs from morning to morning (docs/research/preregistrations/ALPHA_C35_preregistration.md).

``close`` is the average price of the trades between 10:00 and 11:00, ``volume`` and ``amount`` are those of that hour, and the
states say whether one could trade in it. The evaluator takes the table as it takes the certified execution panel.

    build   one row for every row of the certified panels (Shanghai and Shenzhen A shares), from the raw minute bars
    check   the gates of section 4 of the pre-registration on the built table: OUT/checks.json

    nice -n 15 AI_quant_venv/bin/python3 scripts/u0_morning_panel.py build --out runtime/data/u0/morning_execution/v1

No return is computed. Rows of a quarantined window are refused. Exit code 4: a gate did not pass.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from u0_minute_bars import FILE, REVISION, REPO  # noqa: E402

from quantagent.data.ashare import minute_bars  # noqa: E402
from quantagent.data.ashare.contracts import ADJUST_NONE  # noqa: E402
from quantagent.data.ashare.execution_panel import GAP_NO_TRADE, GAP_TRADED, verify_execution_panel  # noqa: E402
from quantagent.data.ashare.flow_checks import A_SHARE, PERIODS  # noqa: E402
from quantagent.data.ashare.gold_bridge import MASK_FALSE, MASK_TRUE, MASK_UNKNOWN, price_limit_masks, sessions_since_listing  # noqa: E402
from quantagent.data.ashare.panel_states import LIMIT_EXCEPTIONS  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame, hash_file  # noqa: E402
from quantagent.factors.fields import panel_hashes, panel_rows  # noqa: E402

DATA = ROOT / "runtime/data"
RAW, OUT, NAME = DATA / "u0/minute_1m/raw", DATA / "u0/morning_execution/v1", "execution_panel.parquet"
MASTER, ERRATA = "u0/security_master.parquet", "u0/second_source/factor_errata.csv"
FIRST, LAST = "2012-01-04", "2025-08-29"
WINDOW = slice(31, 91)                           # places on the grid of 241 minutes: the bars labelled 10:01 to 11:00
CENT = 0.0101                                    # one cent, and what a float adds to it
HALF_CENT = 0.0051
MINUTE = ["timestamp", "high", "low", "close", "volume", "turnover"]
FROM_PANEL = ["symbol", "trade_date", "low", "high", "open", "close", "volume", "adjust_factor", "is_suspended", "is_st", "st_status", "buy_excluded", "gap_classification",
              "ca_cash_per_share", "ca_share_ratio", "ca_basis", "delisting_writeoff"]
#: why a row can or cannot be traded that morning; the first that fits
OK, NOTHING, SEALED_DAY, NO_MINUTES, OUTSIDE, GONE = "OK", "NO_TRADE_IN_THE_HOUR", "NO_TRADE_THAT_DAY", "NO_MINUTES", "OUTSIDE_THE_DAY", "DELISTED"
#: gates, written down (commit 3a4967f4) before anything was built
COVERED = {2012: 0.98, 2016: 0.99, 2019: 0.998}   # from that year on, in every year of an exchange
GATES = {"delisted": 0.995, "same day": 0.998, "inside the day": 0.9999, "volume": 0.9999, "no trade in the hour": 0.01, "limits": 0.999, "limit cases": 1000, "ex-days": 0.01,
         "unknown limits": {2012: 0.015, 2016: 0.005}, "recomputed": 300}


def mornings(bars: pd.DataFrame) -> pd.DataFrame:
    """One row for each session of a stock: what the daily panel is compared with, the hour's trades, and the last price at 11:00."""
    s, high, low = (minute_bars.sessions(bars.assign(close=bars[name])) for name in ("close", "high", "low"))
    traded = s["volume"] > 0
    hour = (slice(None), WINDOW)
    many, money = s["volume"][hour].sum(1), s["turnover"][hour].sum(1)

    def extreme(price: np.ndarray, sign: int, where: np.ndarray) -> np.ndarray:
        found = np.where(where, sign * price, -np.inf).max(1)
        return np.where(np.isfinite(found), sign * found, np.nan)

    closes, until = s["price"], WINDOW.stop - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        average = np.where(many > 0, money / many, np.nan)
    return pd.DataFrame({
        "trade_date": s["day"].astype("datetime64[ns]"), "volume": s["volume"].sum(1), "amount": s["turnover"].sum(1), "low": extreme(closes, -1, traded),
        "high": extreme(closes, 1, traded), "close": closes[:, -1], "complete": s["complete"], "day_low": extreme(low["price"], -1, traded),
        "day_high": extreme(high["price"], 1, traded), "hour_volume": many, "hour_amount": money, "hour_price": average,
        "hour_low": extreme(low["price"][hour], -1, traded[hour]), "hour_high": extreme(high["price"][hour], 1, traded[hour]),
        "last_price": np.where(traded[:, :WINDOW.stop].any(1), closes[:, until], np.nan)})


def one_stock(path: Path, wanted: str, start: str, end: str) -> pd.DataFrame | None:
    if hash_file(path) != wanted:
        raise ValueError(f"{path} is not the file its manifest names")
    bars = pd.read_parquet(path, columns=MINUTE, filters=[("timestamp", ">=", pd.Timestamp(start)), ("timestamp", "<", pd.Timestamp(end) + pd.Timedelta(days=1))])
    if not bars["volume"].gt(0).any():
        return None
    return mornings(bars).assign(symbol=f"{path.stem}.{path.parent.name}")


def listing_age(rows: pd.DataFrame, master: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Sessions with a trade since the listing, exact or missing, and the least number there were."""
    traded = rows["volume"].gt(0)
    known = sessions_since_listing(rows.loc[traded, ["symbol", "trade_date"]], master).reindex(rows.index)
    first = rows["trade_date"].groupby(rows["symbol"]).transform("min")
    listed = pd.to_datetime(rows["symbol"].map(master.drop_duplicates("symbol").set_index("symbol")["listing_date"]))
    before = np.where(listed.lt(first - pd.Timedelta(days=30)), 10, 0)          # a month has more sessions than the first days without a limit
    least = traded.astype(int).groupby(rows["symbol"]).cumsum() - 1 + before
    return known.to_numpy(), known.fillna(least).to_numpy(float)


def at_limit(rows: pd.DataFrame, price: pd.Series, side: int, age: tuple[np.ndarray, np.ndarray], errata: pd.DataFrame) -> np.ndarray:
    """Whether ``price`` stands at the day's upper (``side`` 0) or lower (1) limit: TRUE, FALSE or UNKNOWN by the panel's own rule.

    ``price_limit_masks`` compares a row with the row before it. So each price is put as a row of its own between yesterday's
    close and today's; of the answer only these rows are used.
    """
    n = len(rows)
    both = pd.DataFrame({"symbol": np.tile(rows["symbol"].to_numpy(), 2), "trade_date": np.tile(rows["trade_date"].to_numpy(), 2),
                         "close": np.concatenate([price.to_numpy(float), rows["close"].to_numpy(float)]) * np.tile(rows["adjust_factor"].to_numpy(float), 2),
                         "adjust_factor": np.tile(rows["adjust_factor"].to_numpy(float), 2), "mask_is_st": np.tile(rows["st_status"].to_numpy(), 2)})
    return price_limit_masks(both, sessions_known=np.tile(age[0], 2), sessions_lower_bound=np.tile(age[1], 2), limit_exceptions=LIMIT_EXCEPTIONS,
                             unknown_reference=errata)[side][:n]


def morning_rows(panel: pd.DataFrame, minutes: pd.DataFrame, master: pd.DataFrame, errata: pd.DataFrame) -> pd.DataFrame:
    """Rows of the certified panel (whole histories of some stocks) as they stood between 10:00 and 11:00."""
    panel = panel.sort_values(["symbol", "trade_date"], ignore_index=True)
    keys = ["symbol", "trade_date"]
    minutes = minutes.assign(status=minute_bars.compare(minutes, panel))
    rows = panel.merge(minutes.drop(columns=["volume", "amount", "low", "high", "close"]), on=keys, how="left", validate="one_to_one")
    traded, there = rows["volume"].gt(0), rows["status"].notna()
    fits = (rows["day_low"].ge(rows["low"] - CENT) & rows["day_high"].le(rows["high"] + CENT))
    inside = rows["hour_price"].between(rows["low"] - HALF_CENT, rows["high"] + HALF_CENT) & rows["hour_volume"].le(rows["volume"])
    some = rows["hour_volume"].gt(0)
    rows["morning_status"] = np.select(
        [rows["delisting_writeoff"].astype(bool), ~traded | rows["is_suspended"].astype(bool), ~there, rows["status"].ne("OK"), ~fits, ~some, ~inside],
        [GONE, SEALED_DAY, NO_MINUTES, rows["status"].astype(object).fillna(""), "OTHER_RANGE", NOTHING, OUTSIDE], OK)

    age, out = listing_age(rows, master), {}
    can, last = rows["morning_status"].eq(OK), rows["morning_status"].eq(NOTHING) & rows["last_price"].notna()
    for side, name, hour, day in ((0, "up", "hour_high", "high"), (1, "down", "hour_low", "low")):
        state = np.where(can, at_limit(rows, rows[hour].where(can, rows["close"]), side, age, errata), "NOT_TRADED")
        out[f"limit_{name}_status"], out[f"is_limit_{name}"] = state, np.isin(state, [MASK_TRUE, MASK_UNKNOWN])
        out[f"day_{name}"] = np.where(traded, at_limit(rows, rows[day], side, age, errata), "NOT_TRADED")

    before = (rows["close"] * rows["adjust_factor"]).groupby(rows["symbol"]).shift() / rows["adjust_factor"]
    first = rows["open"].where(traded, rows["close"])                                  # a stock's first row: nobody can hold it yet
    price = np.select([can, last, rows["morning_status"].eq(GONE), before.notna()], [rows["hour_price"], rows["last_price"], rows["close"], before.round(2)], first)
    zero = np.zeros(len(rows))
    return rows[[*keys, "adjust_factor", "is_st", "st_status", "buy_excluded", "ca_cash_per_share", "ca_share_ratio", "ca_basis", "delisting_writeoff"]].assign(
        open=price, high=np.where(can, rows["hour_high"], price), low=np.where(can, rows["hour_low"], price), close=price, volume=np.where(can, rows["hour_volume"], zero),
        amount=np.where(can, rows["hour_amount"], zero), amount_measured=True, available_at=rows["trade_date"] + pd.Timedelta(hours=11), adjustment_method=ADJUST_NONE,
        is_suspended=~can, suspension_status=np.where(can, MASK_FALSE, MASK_TRUE),
        gap_classification=np.select([can, rows["gap_classification"].eq(GAP_TRADED)], [GAP_TRADED, GAP_NO_TRADE], rows["gap_classification"].astype(object)),
        serving_provider=f"{REPO}@{REVISION[:12]}", morning_status=rows["morning_status"],
        panel_volume=rows["volume"], one_price=traded & rows["low"].eq(rows["high"]), **out)


def _part(panel: pd.DataFrame, raw: Path, files: dict, start: str, end: str, master: pd.DataFrame, errata: pd.DataFrame) -> pd.DataFrame:
    found = []
    for symbol in panel["symbol"].unique():
        name = f"data/stock_1m/{symbol[-2:]}/{symbol[:6]}.parquet"
        if name in files and (one := one_stock(raw / f"{symbol[-2:]}/{symbol[:6]}.parquet", files[name]["sha256"], start, end)) is not None:
            found.append(one)
    empty = mornings(pd.DataFrame({name: [1.0] for name in MINUTE[1:]}).assign(timestamp=pd.Timestamp("2000-01-03 09:30"))).assign(symbol="").iloc[:0]
    return morning_rows(panel, pd.concat(found, ignore_index=True) if found else empty, master, errata)


def build(raw: Path, data: Path, out: Path, start: str, end: str, workers: int, only: int = 1) -> int:
    if end > LAST:
        raise SystemExit(f"nothing after {LAST}")
    panel = panel_rows(data, start, end, FROM_PANEL)                                   # refuses first, if it does
    files = json.loads((raw / "manifest.json").read_text())
    if files["revision"] != REVISION:
        raise SystemExit("the raw bars are of another version")
    files = {name: row for name, row in files["files"].items() if re.fullmatch(A_SHARE, FILE.fullmatch(name).expand(r"\2.\1"))}
    master = pd.read_parquet(data / MASTER, columns=["symbol", "listing_date", "board"])
    errata = pd.read_csv(data / ERRATA, usecols=["symbol", "ex_date"]).rename(columns={"ex_date": "trade_date"}).astype({"trade_date": "datetime64[ns]"})
    names = np.sort(panel["symbol"].unique())[::only]
    where, rows = {name: n // 40 for n, name in enumerate(names)}, len(panel)
    parts = [part for _, part in panel[panel["symbol"].isin(names)].groupby(panel["symbol"].map(where))]
    del panel
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(partial(_part, raw=raw, files=files, start=start, end=end, master=master, errata=errata), parts))
    del parts
    table = pd.concat(done, ignore_index=True)
    del done
    if only == 1 and len(table) != rows:
        raise SystemExit(f"{len(table)} rows for {rows} of the panel")
    for name in table.columns[table.dtypes.eq(object)]:
        table[name] = table[name].astype("category")
    out.mkdir(parents=True)                      # refuses a folder that exists
    new = out / f"new_{NAME}"
    table.astype({name: object for name in table.columns[table.dtypes.eq("category")]}).to_parquet(new, index=False, row_group_size=1 << 20)
    counts = table["morning_status"].value_counts().to_dict()
    build_manifest_for_frame(
        dataset_name="morning_execution", vendor=REPO, frame=table, output_paths=[out / NAME], start_date=start, end_date=end, symbols=[str(s) for s in names],
        extra={"file_sha256": hash_file(new), "window": "10:01-11:00", "rows_by_status": counts, "columns": list(table.columns), "revision": REVISION,
               "inputs": {**panel_hashes(data), "raw minute manifest (each file verified against it)": hash_file(raw / "manifest.json"), "security master": hash_file(data / MASTER),
                          "factor errata": hash_file(data / ERRATA), "program": hash_file(Path(__file__))}}).write(out / "execution_panel_manifest.json")
    new.replace(out / NAME)
    print(f"{len(table)} rows of {len(names)} stocks -> {out / NAME}\n{counts}")
    return 0


def limit_of(limits: dict[int, float], year: int) -> float:
    return limits[max(y for y in limits if y <= year)]


def judge(table: pd.DataFrame, gone: set[str]) -> dict[str, dict]:
    """Gates 2 to 10 of section 4; the first and the last need the panel and the raw bars."""
    status, traded = table["morning_status"].astype(str), table["panel_volume"].gt(0)
    year, usable, can = table["trade_date"].dt.year, status.isin([OK, NOTHING]), status.eq(OK)
    exchange = table["symbol"].astype(str).str[-2:]
    gates: dict[str, dict] = {}

    def gate(name: str, passed: bool, **said: object) -> None:
        gates[name] = {"passed": bool(passed), **said}

    covered = usable[traded].groupby([exchange[traded], year[traded]]).mean().unstack()
    gate("2 covered", all(covered[y].ge(limit_of(COVERED, y)).all() for y in covered), **{x: covered.loc[x].round(4).to_dict() for x in covered.index})
    late, periods = traded & table["symbol"].isin(gone), {}
    for name, (one, other) in PERIODS.items():
        if (rows := late & year.between(one, other)).any():
            periods[name] = round(float(usable[rows].mean()), 4)
    gate("3 stocks delisted later", periods and min(periods.values()) >= GATES["delisted"], **periods)
    both = traded & ~status.isin([SEALED_DAY, NO_MINUTES, GONE])
    same = ~status[both].str.startswith(("OTHER", "INCOMPLETE", "NOT_IN"))
    gate("4 minutes and day agree", same.mean() >= GATES["same day"], share=round(float(same.mean()), 5), others=status[both][~same].value_counts().to_dict())
    priced, outside = status.isin([OK, OUTSIDE]), status.eq(OUTSIDE)
    share = 1 - outside.sum() / priced.sum()
    gate("5 and 6 price and volume of the hour inside the day's", share >= GATES["inside the day"], share=round(float(share), 6), outside=int(outside.sum()))
    nothing = status.eq(NOTHING)[usable].groupby(year[usable]).mean()
    gate("7 no trade in the hour", nothing.max() <= GATES["no trade in the hour"], **{str(y): round(float(x), 5) for y, x in nothing.items()})
    for side in ("up", "down"):
        hit = can & table[f"limit_{side}_status"].eq(MASK_TRUE)
        so = table.loc[hit, f"day_{side}"].eq(MASK_TRUE)
        gate(f"8a {side}: at the limit in the hour, so at the limit that day", so.mean() >= GATES["limits"] and len(so) >= GATES["limit cases"], share=round(float(so.mean()), 5), rows=len(so))
        locked = traded & usable & table["one_price"] & table[f"certified_{side}"]
        so = table.loc[locked, f"is_limit_{side}"] | status[locked].eq(NOTHING)
        gate(f"8b {side}: one price all day at the limit, so at the limit in the hour", so.mean() >= GATES["limits"] and len(so) >= GATES["limit cases"], share=round(float(so.mean()), 5), rows=len(so))
    unknown = table["limit_up_status"].eq(MASK_UNKNOWN) | table["limit_down_status"].eq(MASK_UNKNOWN)
    step = table["adjust_factor"] / table["adjust_factor"].groupby(table["symbol"]).shift()
    large = can & (step - 1).abs().gt(0.15)
    gate("9 large ex-days", large.any() and unknown[large].mean() <= GATES["ex-days"], share_unknown=round(float(unknown[large].mean()), 5), rows=int(large.sum()))
    by = unknown[can].groupby(year[can]).mean()
    gate("10 limits unknown", all(x <= limit_of(GATES["unknown limits"], y) for y, x in by.items()), **{str(y): round(float(x), 5) for y, x in by.items()})
    return gates


def again(raw: Path, table: pd.DataFrame, many: int, seed: int = 20261227) -> dict:
    """The hour once more, by the clock and without the code above, for stock-days drawn at random. The source's prices are
    those of float32 (4.1700001); the table has them to a tenth of a cent, as ``minute_bars.sessions`` does."""
    other, drawn = [], table[table["morning_status"].eq(OK)].sample(many, random_state=seed)
    for row in drawn.itertuples():
        day = pd.Timestamp(row.trade_date)
        bars = pd.read_parquet(raw / f"{row.symbol[-2:]}/{row.symbol[:6]}.parquet", filters=[("timestamp", ">", day + pd.Timedelta(hours=10)),
                                                                                         ("timestamp", "<=", day + pd.Timedelta(hours=11))]).query("volume > 0")
        want = [bars["turnover"].sum() / bars["volume"].sum(), bars["volume"].sum(), bars["turnover"].sum(), round(bars["high"].max(), 3), round(bars["low"].min(), 3)]
        if not np.allclose([row.close, row.volume, row.amount, row.high, row.low], want, rtol=1e-9, atol=0):
            other.append(f"{row.symbol} {day.date()}")
    return {"passed": not other and len(drawn) == many, "rows": len(drawn), "other": other[:10]}


def check(raw: Path, data: Path, out: Path, start: str, end: str) -> int:
    path = out / NAME
    table = pd.read_parquet(path, columns=["symbol", "trade_date", "adjust_factor", "high", "low", "close", "volume", "amount", "morning_status", "panel_volume", "one_price", "limit_up_status",
                                           "limit_down_status", "is_limit_up", "is_limit_down", "day_up", "day_down"])
    panel = panel_rows(data, start, end, ["symbol", "trade_date", "limit_up_status", "limit_down_status", "is_suspended"]).sort_values(["symbol", "trade_date"], ignore_index=True)
    same = len(table) == len(panel) and bool((table["symbol"].to_numpy() == panel["symbol"].to_numpy()).all() and (table["trade_date"].to_numpy() == panel["trade_date"].to_numpy()).all())
    price = table["close"].to_numpy()
    rows = {"passed": same and bool((np.isfinite(price) & (price > 0)).all()) and table["trade_date"].max() <= pd.Timestamp(LAST), "rows": len(table), "of the panel": len(panel),
            "last day": str(table["trade_date"].max().date())}
    if not same:
        print("FAIL 1 rows", rows)
        return 4
    for side in ("up", "down"):
        table[f"certified_{side}"] = panel[f"limit_{side}_status"].eq(MASK_TRUE).to_numpy() & ~panel["is_suspended"].to_numpy(bool)
    del panel
    master = pd.read_parquet(data / MASTER, columns=["symbol", "delisting_date"]).dropna()
    gates = {"1 rows": rows, **judge(table, set(master["symbol"])), "11 computed again": again(raw, table, GATES["recomputed"])}
    states = pd.read_parquet(path, columns=["symbol", "trade_date", "adjustment_method", "serving_provider", "gap_classification", "volume", "ca_cash_per_share", "ca_share_ratio"],
                             filters=[("trade_date", ">=", pd.Timestamp("2019-01-01"))])
    verify_execution_panel(states)                                                     # raises
    passed = all(gate["passed"] for gate in gates.values())
    said = {"passed": passed, "tables": {"morning execution": hash_file(path)}, "panels": panel_hashes(data), "gates": gates}
    (out / "checks.json").write_text(json.dumps(said, indent=1, ensure_ascii=False, default=lambda x: x.item()))
    for name, gate in gates.items():
        print("PASS " if gate["passed"] else "FAIL ", name, {k: v for k, v in gate.items() if k != "passed"})
    return 0 if passed else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "check"])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--start", default=FIRST)
    parser.add_argument("--end", default=LAST)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--only", type=int, default=1, metavar="N", help="a trial with every N-th stock")
    options = parser.parse_args(argv)
    if options.command == "build":
        return build(options.raw, options.data, options.out, options.start, options.end, options.workers, options.only)
    return check(options.raw, options.data, options.out, options.start, options.end)


if __name__ == "__main__":
    raise SystemExit(main())
