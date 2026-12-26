"""A made-up market for the rehearsal of ALPHA_C35, and earlier rounds that end in it with a given verdict.

    python tests/research/alpha_c35_world.py DIR --planted 0.0015 --first "CANNOT TELL" --second EFFECTIVE

Every return is drawn here. One column of the library knows something: with ``planted`` it knows what a stock does between eleven
o'clock and the close of the next day, which only who buys in the morning gets; without, it knows the move from the close to the
next morning, which nobody gets on the day of the trade and both hold alike afterwards. The scores and lists of the earlier rounds
are made by their own code on labels at the close, and priced at the close by the evaluator.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(REPO)]

import alpha_c35 as runner  # noqa: E402

from quantagent.data.ashare.execution_panel import CA_BASIS_CORPORATE_ACTION, CA_BASIS_NONE, GAP_NO_TRADE, GAP_TRADED  # noqa: E402
from quantagent.factors.fields import STATES, UNITS, Fields  # noqa: E402
from quantagent.research import alpha_steps as steps  # noqa: E402
from quantagent.research.trial_ledger import FAMILY_ALPHA_DISCOVERY, TrialLedger, TrialRecord  # noqa: E402

first, books, second, keep, keep_json = runner.first, runner.books, runner.second, runner.keep, runner.keep_json
FEATURES, ACCEPTED = 5, ["first_half_hour_ret", "rank(ts_mean(twap / close, 5))"]
SESSIONS = pd.bdate_range("2014-11-03", steps.LAST_DAY)
FAMILY = FAMILY_ALPHA_DISCOVERY + "_rehearsal"


def _ranks(x: np.ndarray) -> np.ndarray:
    return ((x.argsort(0).argsort(0) + 0.5) / len(x) - 0.5).astype(np.float32)


def panels(folder: Path, stocks: int, planted: float, seed: int, slow: float = 0.0006) -> tuple[pd.Index, np.ndarray, dict[str, np.ndarray]]:
    """Both panels, written; the symbols, what the first column of the library knows, and the prices."""
    g, days = np.random.default_rng(seed), len(SESSIONS)
    shape, symbols = (stocks, days), pd.Index([f"{600000 + i}.SH" for i in range(stocks)])
    knows = np.zeros(shape)
    for t in range(1, days):
        knows[:, t] = 0.8 * knows[:, t - 1] + 0.6 * g.normal(size=stocks)
    beta, market = g.uniform(0.8, 1.2, (stocks, 1)), g.normal(0.0002, 0.007, (2, days))
    yesterday = np.c_[np.zeros(stocks), knows[:, :-1]]
    early = beta * market[0] + g.normal(0, 0.011, shape) + (0 if planted else slow) * yesterday                 # from the close to the hour of the next day
    late = beta * market[1] + g.normal(0, 0.011, shape) + planted * yesterday                                   # from the hour to the close
    halted = g.random(shape) < 0.002
    early[halted] = late[halted] = 0.0
    steps_ = np.cumsum(early + late, axis=1)
    close, morning = 20 * np.exp(steps_), 20 * np.exp(steps_ - late)
    bonus = g.integers(200, days - 50, stocks)                                                                  # ten new shares for ten, once for each stock
    factor = np.where(np.arange(days)[None] >= bonus[:, None], 2.0, 1.0)
    volume = np.where(halted, 0.0, np.round(np.exp(g.normal(16.8, 0.4, shape)) / 100) * 100)
    grid = pd.MultiIndex.from_product([symbols, SESSIONS], names=["symbol", "trade_date"]).to_frame(index=False)
    exday = (np.arange(days)[None] == bonus[:, None]).ravel()

    def table(price: np.ndarray, many: np.ndarray, up: np.ndarray, down: np.ndarray, shut: np.ndarray) -> pd.DataFrame:
        raw, shut = np.round(price / factor, 4).ravel(), shut.ravel()
        up, down = up.ravel() & ~shut, down.ravel() & ~shut
        return grid.assign(open=raw, high=raw, low=raw, close=raw, volume=np.where(shut, 0.0, many.ravel()), amount=np.where(shut, 0.0, many.ravel() * raw), amount_measured=True,
                           adjust_factor=factor.ravel(), adjustment_method="none", available_at=grid["trade_date"], is_suspended=shut, is_st=False, st_status="FALSE", is_limit_up=up,
                           is_limit_down=down, limit_up_status=np.where(shut, "NOT_TRADED", np.where(up, "TRUE", "FALSE")), limit_down_status="FALSE",
                           suspension_status=np.where(shut, "TRUE", "FALSE"), buy_excluded=False, gap_classification=np.where(shut, GAP_NO_TRADE, GAP_TRADED),
                           ca_cash_per_share=0.0, ca_share_ratio=np.where(exday, 1.0, 0.0), ca_basis=np.where(exday, CA_BASIS_CORPORATE_ACTION, CA_BASIS_NONE),
                           delisting_writeoff=False, serving_provider="made up")
    at_close = table(close, volume, g.random(shape) < 0.01, g.random(shape) < 0.01, halted)
    in_the_hour = table(morning, np.round(volume * 0.24), g.random(shape) < 0.01, g.random(shape) < 0.01, halted | (g.random(shape) < 0.001))
    folder.mkdir(parents=True, exist_ok=True)
    at_close.to_parquet(folder / "close.parquet", index=False)
    in_the_hour.to_parquet(folder / "morning.parquet", index=False)
    return symbols, knows, {"price": close, "market": market.sum(0), "volume": volume * factor, "raw": np.round(close / factor, 4), "traded": ~halted,
                            "limit_up": at_close["is_limit_up"].to_numpy().reshape(shape)}


def store(folder: Path, world: Path, symbols: pd.Index, knows: np.ndarray, prices: dict, seed: int) -> steps.Store:
    """The first round's store, with its labels at the close."""
    g, shape, out = np.random.default_rng(seed + 1), knows.shape, steps.Store(folder)
    values = {name: g.normal(size=(1, shape[1]) if name in STATES else shape).astype(np.float32) for name in UNITS}
    close = prices["price"]
    amount = np.where(prices["traded"], prices["raw"] * prices["volume"], 0.0)
    values |= {name: x.astype(np.float32) for name, x in {
        "close": close, "ret1": np.c_[np.zeros(len(close)), close[:, 1:] / close[:, :-1] - 1], "market_ret1": prices["market"][None], "limit_up": prices["limit_up"],
        "volume": prices["volume"], "amount": amount, "turnover": np.exp(g.normal(-4, 0.5, shape)), "market_cap": np.exp(g.normal(23, 1, (shape[0], 1)) + np.log(close)),
        "on_margin_list": np.ones(shape)}.items()}
    out.write(Fields(symbols, SESSIONS, values, prices["traded"].copy(), np.tile(np.arange(shape[0])[:, None] % 12, (1, shape[1])).astype(np.int16)))
    library = np.stack([_ranks(knows + g.normal(0, 0.3, shape)), *(_ranks(g.normal(size=shape)) for _ in range(FEATURES - 1))])
    for year in range(2016, 2026):
        np.save(folder / f"library_{year}.npy", library[:, :, SESSIONS.year == year])
    bars = pd.read_parquet(world / "close.parquet")
    bars = bars[bars["trade_date"] >= steps.TRAINING_FROM].reset_index(drop=True)
    for name, grid in runner.label_grids(bars, (bars["is_suspended"] | bars["is_limit_up"]).to_numpy(), out, (5, 20, 60)).items():
        np.save(folder / f"{name}.npy", grid)
    return out


def priced(world: Path, names: Path, target: Path, who: str, bps: int) -> str:
    """Net values of a list at the close, as the earlier rounds price it."""
    import baseline_protocol

    rows, kept = pd.read_parquet(names), {}
    assert books.not_bought(rows, world / "close.parquet") == 0
    baseline_protocol.evaluate(str(names), top_k=None, start=str(rows["trade_date"].min().date()), end=steps.LAST_DAY, slippage_bps=float(bps), variants=[first.VARIANT],
                               panel_path=str(world / "close.parquet"), initial_cash=first.CASH[runner.EVERYONE if who == runner.EVERYONE else "book"], keep_results=kept)
    keep(target, lambda p: kept[first.VARIANT].nav.rename("nav").to_frame().to_parquet(p))
    return runner.hash_file(target)


def first_round(folder: Path, world: Path, market: steps.Store) -> dict:
    sealed, whole = folder / "sealed", []
    for year in steps.TEST_YEARS:
        out = steps.scores(steps.Training(market, year, "cpu"), {"main": ACCEPTED})
        keep(sealed / f"scores/{year}.npz", lambda p, out=out: np.savez(p, **out))
        keep_json(sealed / f"found/{year}.json", {"main": {"accepted": [{"text": text} for text in ACCEPTED]}})
        whole.append(out["main"])
    beta = books.betas(market, "cpu")
    made = {"main_0": books.lists(market, np.concatenate(whole, axis=1), beta, books.signal_days(market, 0)),
            **{f"everyone_{phase}": {int(t): books.eligible(market, t) for t in books.signal_days(market, phase)} for phase in first.PHASES}}
    return _finish(folder, world, market, made, ["main_0_8", "main_0_15", "everyone_0_8", "everyone_0_15"])


def second_round(folder: Path, world: Path, first_folder: Path, design: second.Design) -> dict:
    """The items are noise; everything else is the second round's own code."""
    market, g, whole = second.WithItems(first_folder / "store", folder / "store"), np.random.default_rng(99), []
    shape = market["universe"].shape
    for name in second.ITEMS:
        missing = g.random(shape) < 0.1
        market.add(name, np.where(missing, np.nan, _ranks(g.normal(size=shape))).astype(np.float32))
        market.add(f"missing_{name}", missing.astype(np.float32))
    for year in steps.TEST_YEARS:
        with np.load(first_folder / f"sealed/scores/{year}.npz") as own:
            before = {model: own[model] for model in ("main", "ridge")}
        out, _ = second.year_scores(market, year, ACCEPTED, before, design, "cpu")
        keep(folder / f"sealed/scores/{year}.npz", lambda p, out=out: np.savez(p, **out))
        whole.append(out["main"])
    limits = {"tilts": second.styles(market, "cpu"), "slack": second.STYLE_SLACK} if design.styles else {}
    made = {"main_0": books.lists(market, np.concatenate(whole, axis=1), books.betas(market, "cpu"), books.signal_days(market, 0), **limits)}
    return _finish(folder, world, market, made, ["main_0_8"])


def _finish(folder: Path, world: Path, market: steps.Store, made: dict, names: list[str]) -> dict:
    lists, attempt = {}, folder / "sealed/attempt1"
    for name, book in made.items():
        path = folder / f"sealed/lists/{name}.parquet"
        keep(path, lambda p, book=book: books.as_rows(market, book).to_parquet(p, index=False))
        lists[name] = runner.hash_file(path)
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        jobs = {name: pool.submit(priced, world, folder / f"sealed/lists/{who}_{phase}.parquet", attempt / name / "nav.parquet", who, bps) for name in names for who, phase, bps in [first.BOOKS[name]]}
        values = {name: job.result() for name, job in jobs.items()}
    return {"folder": str(attempt), "lists": lists, "net values": values}


def told(ledger: TrialLedger, run_id: str, made: dict | None, verdict: str, trials: int) -> None:
    """The entries of a finished round."""
    ledger.begin_run(FAMILY, run_id=run_id, command="made up", git_hash="-", config_hash="-", window={}, planned_trials=trials)
    entries = [("books", {k: made[k] for k in ("folder", "lists")}, "started"), ("verdict", {k: made[k] for k in ("folder", "net values")}, verdict)] if made else [("verdict", {"why": "no list"}, verdict)]
    ledger.record_trials([TrialRecord(FAMILY, f"{run_id}:{kind}#1", "made up", "-", "-", {}, metrics, said, trials=0) for kind, metrics, said in entries])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stocks", type=int, default=700)
    parser.add_argument("--planted", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--first", required=True, help="verdict of the first round")
    parser.add_argument("--second", help="verdict of the second round")
    args = parser.parse_args(argv)
    world, one, two = (args.folder.resolve() / name for name in ("world", "first", "second"))
    symbols, knows, prices = panels(world, args.stocks, args.planted, args.seed)
    market = store(one / "store", world, symbols, knows, prices, args.seed)
    print("market made", flush=True)
    ledger = TrialLedger(args.folder.resolve() / "ledger.jsonl")
    told(ledger, first.RUN_ID, first_round(one, world, market), args.first, 5)
    print("first round made", flush=True)
    if args.second:
        told(ledger, runner.earlier.Study.run_id, second_round(two, world, one, second.DESIGNS[args.first]) if args.second != "BLOCKED" else None, args.second, 2)
        print("second round made", flush=True)


if __name__ == "__main__":
    main()
