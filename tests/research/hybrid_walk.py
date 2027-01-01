"""The whole of ALPHA_C37 on made-up tables: both rounds, from ``calibrate`` to ``after``, by the programs themselves and with nothing of them replaced.

    python tests/research/hybrid_walk.py DIR [--commit COMMIT]

DIR/repo becomes a clone of this repository at COMMIT with one commit on top. That commit changes the folder of the data and of the ledger, how many formulas the first round draws (its own number for a
rehearsal), how many epochs a GRU has at most, how many books are priced side by side, and how
strong the planted signals of the calibration are (600 stocks and 550 inputs cannot show the weak ones), and nothing else. DIR/runtime holds the made-up tables. Every price, report and factor is drawn here; only the dates of the
trading calendar and the levels of indexes and futures, which ``after`` sets the made-up books against, are the real ones. The result files of the builders (gates, proofs) are stand-ins.

At the end the sha256 of every score is printed and written to DIR/scores.json: two commits whose scores have the same ones give the same bits on made-up data, which is what
section 11 of the text asks for before a changed program file may stand beside an old calibration. It needs a card of 24 GiB for less than an hour and about 15 GB of disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
REAL = Path("/home/shanhefu/QuantAgent/runtime")
STOCKS, SEED, EPOCHS = 600, 11, 8
YOUNG = 40                                       # stocks that are listed during the study
TEXTS = {name: f"docs/research/preregistrations/{name.upper()}_preregistration.md" for name in ("alpha_c33", "alpha_c37")}
#: file, what stands there, what the commit of the walk puts there
CHANGES = (("scripts/alpha_c33.py", 'DATA = Path("/home/shanhefu/QuantAgent/runtime/data")', 'DATA = Path("{runtime}/data")'), ("scripts/fund_c33.py", 'RUNTIME = Path("/home/shanhefu/QuantAgent/runtime")', 'RUNTIME = Path("{runtime}")'),
           ("scripts/alpha_c33.py", "self.size = steps.Size() if self.real else REHEARSAL", "self.size = REHEARSAL"), ("scripts/alpha_c33.py", "MODELS, (4, 2) ", "MODELS, (2, 1) "), ("src/quantagent/research/hybrid_nets.py", "    epochs: int = 200\n", "    epochs: int = {epochs}\n"),
           ("src/quantagent/research/hybrid_calibration.py", "LEVELS = (0.03, 0.06)", "LEVELS = (0.1, 0.2)"),
           (TEXTS["alpha_c37"], "| path | /home/shanhefu/QuantAgent/runtime/state/trial_ledger.jsonl |", "| path | {runtime}/state/trial_ledger.jsonl |"))


# -- the made-up tables: run by the programs of the clone ------------------------------------------------------------

def written(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)


def market(runner) -> None:
    """Panels, labels, flows, minutes and the factors of the library. The first half hour of a day, and one factor, know a little of the days after."""
    from quantagent.data.ashare.execution_panel import CA_BASIS_CORPORATE_ACTION, CA_BASIS_NONE, GAP_NO_TRADE, GAP_TRADED
    from quantagent.data.ashare.gold_bridge import build_labels
    from quantagent.data.ashare.minute_bars import STATISTICS
    from quantagent.data.label_contract import GOLD_DELAY1, write_labels_parquet
    from quantagent.factors import fields

    first, g = runner.first, np.random.default_rng(SEED)
    data, pit = first.DATA, first.DATA / "u0/pit"
    first.CALENDAR.parent.mkdir(parents=True)
    shutil.copyfile(REAL / "data/u0/alpha_c33/trading_calendar.parquet", first.CALENDAR)
    whole = pd.DatetimeIndex(pd.read_parquet(first.CALENDAR).query("is_open")["trade_date"]).sort_values().unique()
    pit.mkdir(parents=True)
    shutil.copyfile(first.CALENDAR, pit / "trading_calendar.parquet")
    days = whole[(whole >= "2012-01-04") & (whole <= "2025-08-29")]
    names, shape = pd.Index([f"{600000 + n}.SH" if n % 2 else f"{n + 1:06d}.SZ" for n in range(STOCKS)]).sort_values(), (STOCKS, len(days))
    knows, since = np.zeros(shape), np.zeros(STOCKS, int)
    since[g.choice(STOCKS, YOUNG, replace=False)] = g.integers(300, len(days) - 300, YOUNG)
    for t in range(1, shape[1]):
        knows[:, t] = 0.8 * knows[:, t - 1] + 0.6 * g.normal(size=STOCKS)
    ret = g.uniform(0.8, 1.2, (STOCKS, 1)) * g.normal(0.0002, 0.01, shape[1]) + g.normal(0, 0.018, shape) + 0.0008 * np.c_[np.zeros(STOCKS), knows[:, :-1]]
    there, halted = np.arange(shape[1]) >= since[:, None], g.random(shape) < 0.002
    halted[:, 0] = False
    ret[halted] = 0
    price, night = 20 * np.exp(np.cumsum(ret, axis=1)), ret * 0.3
    before = np.c_[price[:, :1], price[:, :-1]]
    bonus = np.maximum(since + 60, g.integers(200, shape[1] - 50, STOCKS))                                             # ten new shares for ten, once for each stock
    bonus = np.minimum(bonus, shape[1] - 30)
    ex, factor = np.arange(shape[1]) == bonus[:, None], np.where(np.arange(shape[1]) >= bonus[:, None], 2.0, 1.0)
    start = before * np.exp(night)
    up, down = (np.maximum(price, start) * (1 + abs(g.normal(0, 0.003, shape))), np.minimum(price, start) * (1 - abs(g.normal(0, 0.003, shape))))
    volume = np.where(halted, 0.0, np.round(np.exp(g.normal(15.5, 0.5, shape)) * factor / 100) * 100)
    raw = {name: np.round(np.where(halted, price, x) / factor, 4) for name, x in (("open", start), ("high", up), ("low", down), ("close", price))}
    st = np.zeros(shape, bool)
    for n in g.choice(STOCKS, 20, replace=False):
        begin = int(g.integers(500, shape[1] - 300))
        st[n, begin:begin + 250] = True
    sealed_up, sealed_down = ((g.random(shape) < 0.01) & ~halted for _ in range(2))
    average = np.round((raw["high"] + raw["low"] + raw["close"]) / 3, 4)
    grid = pd.MultiIndex.from_product([names, days], names=["symbol", "trade_date"]).to_frame(index=False)
    panel = grid.assign(**{name: x.ravel() for name, x in raw.items()}, volume=volume.ravel(), amount=(volume * average).ravel(), amount_measured=True, adjust_factor=factor.ravel(), adjustment_method="none",
                        available_at=grid["trade_date"], is_suspended=halted.ravel(), is_st=st.ravel(), st_status=np.where(st.ravel(), "TRUE", "FALSE"), is_limit_up=sealed_up.ravel(), is_limit_down=sealed_down.ravel(),
                        limit_up_status=np.where(halted, "NOT_TRADED", np.where(sealed_up, "TRUE", "FALSE")).ravel(), limit_down_status=np.where(halted, "NOT_TRADED", np.where(sealed_down, "TRUE", "FALSE")).ravel(),
                        suspension_status=np.where(halted, "TRUE", "FALSE").ravel(), buy_excluded=False, gap_classification=np.where(halted, GAP_NO_TRADE, GAP_TRADED).ravel(), ca_cash_per_share=0.0,
                        ca_share_ratio=np.where(ex, 1.0, 0.0).ravel(), ca_basis=np.where(ex, CA_BASIS_CORPORATE_ACTION, CA_BASIS_NONE).ravel(), delisting_writeoff=False, serving_provider="made up")[there.ravel()]
    split = pd.Timestamp("2016-01-04")
    written(panel[panel["trade_date"] < split].drop(columns="buy_excluded"), data / fields.PANELS["2012-01-04"])
    late = panel[panel["trade_date"] >= split].reset_index(drop=True)
    written(late, first.PANEL)

    rows = late[["symbol", "trade_date"]].assign(close=late["close"] * late["adjust_factor"])
    labels, _ = build_labels(rows, horizons=(5, 20), allow_unmeasured_limit_up=True, last_exit=pd.Timestamp("2025-08-29"))
    may = ~(late["is_suspended"] | late["is_st"]).to_numpy()
    labels = labels.merge(late.loc[may, ["symbol", "trade_date"]].assign(may=True), on=["symbol", "trade_date"], how="left")
    write_labels_parquet(labels.assign(eligible_for_training=labels.pop("may").eq(True)), first.LABELS, convention=GOLD_DELAY1)

    code = g.integers(0, 12, STOCKS)
    written(pd.DataFrame({"symbol": names, "industry": [f"industry {n:02d}" for n in code], "industry_code": [f"{110000 + n * 10000 + 101}" for n in code], "start_date": pd.Timestamp("2008-01-01"), "end_date": pd.NaT,
                          "available_at": pd.Timestamp("2008-01-01")}), pit / "industry_sw/industry_sw.parquet")
    listed = pd.Series(np.where(since > 0, days[since], pd.Timestamp("2005-01-04")), names)
    written(pd.DataFrame({"symbol": names, "listing_date": pd.to_datetime(listed.to_numpy()), "delisting_date": pd.NaT}), data / "u0/security_master.parquet")
    many, begun = np.round(np.exp(g.normal(20.5, 0.8, STOCKS))), pd.Timestamp("2009-01-05")
    shares = pd.concat([pd.DataFrame({"symbol": names, "effective_date": day, "notice_date": day, "available_at": day, "total_shares": many * times, "listed_a_shares": np.round(many * times * 0.8), "quality_status": "OK"})
                        for day, times in ((begun, 1), (days[bonus], 2))], ignore_index=True)
    written(shares, pit / "share_capital/share_capital.parquet")
    written(pd.DataFrame({"symbol": names, "ex_date": days[bonus], "share_ratio": 1.0}), pit / "corporate_actions.parquet")

    def at(t: np.ndarray, hour: int) -> pd.DatetimeIndex:
        return days[t] + pd.Timedelta(hours=hour)

    live = there & ~halted
    row, t = np.nonzero(there & (np.arange(STOCKS) % 3 == 0)[:, None] & (np.arange(shape[1]) < shape[1] - 1))
    n = len(row)
    written(pd.DataFrame({"symbol": names[row], "trade_date": days[t], "available_at": at(t + 1, 9), "quality_status": "OK", "loan_balance": g.lognormal(18, 1, n), "loan_purchases": g.lognormal(15, 1, n), "loan_repayments": g.lognormal(15, 1, n),
                          "short_balance_shares": g.lognormal(12, 1, n), "short_sales_shares": g.lognormal(10, 1, n)}), first.FLOWS / "margin.parquet")
    for table, often in (("block_trades", 0.004), ("unusual", 0.01), ("institutions", 0.005), ("holders", 0.002)):
        row, t = np.nonzero(live & (g.random(shape) < often))
        n, money = len(row), lambda n: g.lognormal(16, 1, n)
        own = pd.DataFrame({"symbol": names[row], "trade_date": days[t], "available_at": at(t, 21), "quality_status": "OK"})
        if table == "block_trades":
            close = raw["close"][row, t]
            own = own.assign(price=close * 0.95, close=close, volume=np.round(g.lognormal(12, 1, n)), buyer=g.choice(["机构专用", "某营业部"], n), seller=g.choice(["机构专用", "某营业部"], n))
            own["amount"] = own["price"] * own["volume"]
        elif table == "holders":
            own = own.rename(columns={"trade_date": "notice_date"}).assign(direction=g.choice(["增持", "减持"], n), shares=np.round(g.lognormal(12, 1, n)))
        else:
            own = own.assign(**dict(zip(("seats_bought", "seats_sold") if table == "unusual" else ("bought", "sold"), (money(n), money(n)))))
        written(own, first.FLOWS / f"{table}.parquet")
    row, t = np.nonzero(live)
    n = len(row)
    minutes = {name: g.lognormal(15, 1, n) if name.endswith("_amount") else average[row, t] if name == "twap" else g.normal(size=n) * 0.01 for name in STATISTICS}
    minutes["first_half_hour_ret"] = 0.01 * (knows[row, t] + g.normal(0, 0.5, n))
    written(pd.DataFrame({"symbol": names[row], "trade_date": days[t], "available_at": at(t, 21), "quality_status": "OK", **minutes}), data / fields.MINUTES)
    for path, tables in first.CHECKS.items():
        given = {name: first.Study.inputs(None)[name] for name in tables}
        first.keep_json(path, {"passed": True, "panels": fields.panel_hashes(data), "tables": {name: first.hash_file(own) for name, own in given.items()}})

    own, known = there & (days >= split), 0
    for path, columns in first.LIBRARY.items():
        x = {name: g.normal(size=int(own.sum())).astype(np.float32) for name in columns}
        if not known:
            x[columns[0]] = (knows[own] + g.normal(0, 1, int(own.sum()))).astype(np.float32)
            known = 1
        written(grid[own.ravel()].assign(**x), path)


def tables(runner) -> None:
    """甲, 乙 and 丁 with their gates, the proofs of control 3 and the file that names all of them. It wants the store of the first round, for what counts as coverage."""
    import alpha_c37_item_gates

    from quantagent.factors import company_items, published_items
    from quantagent.research import hybrid_inputs as inputs
    from tests.research import hybrid_world

    first, g = runner.first, np.random.default_rng(SEED + 1)
    data, store = first.DATA, runner.model.Plain(runner.earlier.FIRST / "store", Path("/nonexistent"))
    runner.keep_json(runner.earlier.STORE, {path.name: first.hash_file(path) for path in sorted(store.folder.iterdir())})
    symbols, days = store.symbols, store.sessions
    calendar = pd.DatetimeIndex(pd.read_parquet(first.CALENDAR).query("is_open")["trade_date"]).sort_values().unique()

    def saved(path: str, content: object) -> dict[str, str]:
        runner.keep_json(data / path, content)
        return {"file": path, "sha256": first.hash_file(data / path)}

    def of(path: str) -> dict[str, str]:
        return {"file": path, "sha256": first.hash_file(data / path)}

    periods = pd.date_range("2009-12-31", days[-1], freq="QE")
    n, q = len(symbols), len(periods)
    last = {3: 30, 6: 62, 9: 31, 12: 120}
    told = periods.to_numpy() + np.stack([g.integers(last[p.month] // 2, last[p.month], n) for p in periods], 1).astype("timedelta64[D]")
    assets = 1e10 * np.exp(g.normal(0, 1, (n, 1)) + np.cumsum(g.normal(0.02, 0.05, (n, q)), 1))
    figures = {"total_assets": assets, "equity_parent": assets * g.uniform(0.2, 0.6, (n, q))}
    for name, level in (("revenue", 0.15), ("net_profit_parent", 0.01), ("operating_cash_flow", 0.01)):
        single, so_far = assets * level * (1 + g.normal(0, 0.4, (n, q))), np.zeros((n, q))
        for k, period in enumerate(periods):
            so_far[:, k] = single[:, k] + (so_far[:, k - 1] if k and period.month != 3 else 0)
        figures[name] = np.where(g.random((n, q)) < 0.01, np.nan, so_far)
    readings = pd.DataFrame({"symbol": np.repeat(symbols, q), "report_period": np.tile(periods, n), "ann_date": told.ravel(), **{name: x.ravel() for name, x in figures.items()}})
    readings["available_at"] = calendar[calendar.searchsorted(readings["ann_date"], side="right")]
    readings = readings[readings["available_at"] <= days[-1]].reset_index(drop=True)
    pit = data / "u0/pit"
    events = company_items.events(readings[["symbol", "report_period", "ann_date", "available_at"]], readings, pd.read_parquet(pit / "share_capital/share_capital.parquet"), company_items.read_splits(data))
    folder = "u0/fundamentals/company_items_v1/walk"
    written(events, data / folder / "company_events.parquet")
    saved(f"{folder}/company_events.manifest.json", {"extra": {"inputs_sha256": {path: first.hash_file(data / path) for path in company_items.READ_AGAIN}}})

    own, table = data / "u0/published_items_walk", inputs.catalogue(runner.CATALOGUE)
    written(symbols.to_frame(name="symbol"), own / "symbols.parquet")
    written(days.to_frame(name="session"), own / "sessions.parquet")
    for k, name in enumerate(published_items.ITEMS):
        x = g.normal(size=(n, len(days))).astype(np.float32)
        x[g.random(x.shape) < (0.6 if k in (3, 50) else 0.05)] = np.nan
        np.save(own / f"{name}.npy", x)
    saved("u0/published_items_walk/manifest.json", {"extra": {"file_sha256": {path.name: first.hash_file(path) for path in sorted(own.iterdir())}, "inputs": {}}})
    written(hybrid_world.reports(symbols, days).assign(same_number_quarters_ago=pd.array([pd.NA] * len(hybrid_world.reports(symbols, days)), "Int64")), data / "u0/made_up/holders.parquet")
    evidence = saved("u0/made_up/evidence.json", {"table": {"sha256": of("u0/made_up/holders.parquet")["sha256"]}, "items": {name: {"passed": True} for name in inputs.HOLDERS}})["file"]
    beside, right = "u0/made_up/notices", {"passes": True, "precision": 1.0, "recall": 1.0}                           # the files of the builder of the notices, and the reading of their classes
    written(hybrid_world.notices(symbols, days, rows=40_000).rename(columns={"symbol": "master_symbol"}), data / f"{beside}/notices.parquet")
    notices, status = of(f"{beside}/notices.parquet"), dict.fromkeys(runner.files.NOTICE_GATES, "PASS")
    saved(f"{beside}/notices.manifest.json", {"content_sha256": notices["sha256"], "partial": False})
    built, vendor = saved(f"{beside}/gates.json", {"gates": {name: {"status": one} for name, one in status.items()}}), saved(f"{beside}/vendor_check.json", {"table_sha256": notices["sha256"]})
    verdict = saved(f"{beside}/verdict.json", {"verdict": "PASS", "status": status, "gates_sha256": built["sha256"], "vendor_check_sha256": vendor["sha256"]})
    classes = saved("u0/made_up/classes.json", {"table_sha256": notices["sha256"], "classes": {name: right for own in runner.files.NOTICE_CLASSES.values() for name in own}})
    alpha_c37_item_gates.main(["notices", "--table", notices["file"], "--classes", classes["file"], "--out", str(data / "u0/made_up/notice_evidence.json")])
    evidence = dict.fromkeys(inputs.HOLDERS, evidence) | dict.fromkeys(inputs.NOTICES, "u0/made_up/notice_evidence.json")
    rows = pd.DataFrame([(symbols[k], days[2000 + 100 * k], 2.0, 1.5, "second") for k in range(12)], columns=list(runner.hybrid_after.STEP_COLUMNS))
    path, manifest = (data / one for one in runner.STEPS_DIFFER.values())
    written(rows, path)
    manifest.write_text(first.hash_file(path))
    (data / "u0/index_futures").symlink_to(REAL / "data/u0/index_futures")

    named = {"company items": of(f"{folder}/company_events.parquet"), "company manifest": of(f"{folder}/company_events.manifest.json"), "published items": of("u0/published_items_walk/manifest.json")}
    start = int(days.searchsorted(runner.TRAINING_FROM))
    read = inputs.read_tables(data, {inputs.COMPANY: (data / named["company items"]["file"], named["company items"]["sha256"]), inputs.PUBLISHED: (data / named["published items"]["file"], named["published items"]["sha256"])},
                              table, symbols, days[start:])
    universe, exchange, years = np.asarray(store["universe"][:, start:]), symbols.str[-2:].to_numpy(), days[start:].year.to_numpy()
    few: dict[str, list[str]] = {inputs.COMPANY: [], inputs.PUBLISHED: []}
    off = dict.fromkeys(inputs.GATED, False)
    for column, x, group in inputs.every_value(store, read, inputs.Sources(pd.Series(pd.Timestamp("2005-01-04"), symbols)), off, start, len(days) - 1):
        if column.group not in few:
            break
        placed = inputs.placed(column, x, group, universe, exchange) != inputs.MISSING
        if min((placed & universe)[:, years == y].sum() / universe[:, years == y].sum() for y in np.unique(years)) < inputs.COVERED:
            few[column.group].append(column.name)
    commit, whole, known = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip(), list(map(pd.Timestamp, runner.KNOWN)), {}
    for which, group in (("company", inputs.COMPANY), ("published", inputs.PUBLISHED)):
        about = named[f"{which} items"]
        saved(f"u0/made_up/gates_{which}.json", {"passed": True, "table": {"file": Path(about["file"]).name, "sha256": about["sha256"]},
                                                 "gates": {name: {"passed": True, **({"drop_out": few[group]} if k == 2 else {})} for k, name in enumerate(runner.files.GATES[which])}})
        parts = []
        for day in whole:                        # of 甲 what its reader gives when the panels end with that day; 乙 looks at nothing here
            t = int(days.get_loc(day))
            cut = inputs.read_tables(data, {inputs.COMPANY: (data / named["company items"]["file"], named["company items"]["sha256"]), inputs.PUBLISHED: (data / named["published items"]["file"], named["published items"]["sha256"])},
                                     table, symbols, days[start:t + 1]).values[group]
            parts.append(pd.DataFrame({"symbol": symbols, "trade_date": day, **{name: np.asarray(cut[name])[:, -1] for name in table[group]}}))
        known[which] = pd.concat(parts, ignore_index=True)
    factors = [pd.read_parquet(path, filters=[("trade_date", "in", whole)]).set_index(["symbol", "trade_date"]) for path in first.LIBRARY]
    known["library"] = pd.concat(factors, axis=1).reset_index()
    proofs = {}
    for which, values in known.items():
        written(values, data / f"u0/made_up/{which}.parquet")
        outputs = [str(path.relative_to(data)) for path in first.LIBRARY] if which == "library" else [named[f"{which} items"]["file"]]
        builder = runner.files.BUILDERS[which]
        saved(f"u0/made_up/proof_{which}.json", {"passed": True, "days": [str(day.date()) for day in whole], "columns": {name: {"cells": n} for name in values.columns[2:]},
                                                 "inputs": {path: first.hash_file(data / path) for path in company_items.READ_AGAIN}, "outputs": {path: first.hash_file(data / path) for path in outputs},
                                                 "code": {builder: runner.file_at(commit, builder)}, "values": {"file": f"{which}.parquet", "sha256": first.hash_file(data / f"u0/made_up/{which}.parquet")}})
        proofs[which] = {"file": f"u0/made_up/proof_{which}.json", "commit": commit}
    items = {name: {"on": name in evidence, "why": "as the study would have it with the notices", "evidence": evidence.get(name)} for name in inputs.GATED}
    runner.keep_json(runner.TAKES_PART, {"tables": named, "gates": {which: of(f"u0/made_up/gates_{which}.json") for which in ("company", "published")} | {"notices": verdict, "notice classes": classes}, "proofs": proofs, "files": {"holders": of("u0/made_up/holders.parquet"), "notices": notices}, "items": items})
    print("left out for their coverage:", few)


def register(module, text: Path, inputs_: dict[str, Path], lines: str = "") -> None:
    """Section 11 for the made-up files, by the names the program asks for."""
    from quantagent.research.trial_ledger import FAMILY_ALPHA_DISCOVERY, TrialLedger, TrialRecord

    ledger = TrialLedger(module.LEDGER)
    if not ledger.read():
        ledger.record_trials([TrialRecord(FAMILY_ALPHA_DISCOVERY + "_before", "made up", "-", "-", "-", {}, {}, "not_used", trials=1)])
    held, whole = ledger.read(), text.read_text()
    table = "\n".join(f"| {name} | {module.hash_file(path)} |" for name, path in inputs_.items())
    own = f"## 11. 登记的输入与台账\n\n{lines}\n\n| 输入 | sha256 |\n|---|---|\n{table}\n\n| 台账 | 登记时 |\n|---|---|\n| path | {module.LEDGER} |\n| entries | {len(held)} |\n| last hash | {held[-1]['record_hash']} |\n\n"
    whole = re.sub(r"^## 11\. .*?(?=^## 12\. )", lambda _: own, whole, flags=re.M | re.S)
    text.write_text(whole if re.search(r"^\*\*状态：REGISTERED\*\*", whole, re.M) else f"**状态：REGISTERED**（made up）\n\n{whole}" if not re.search(r"^\*\*状态：", whole, re.M) else re.sub(r"^\*\*状态：[^*]*\*\*", "**状态：REGISTERED**", whole, count=1, flags=re.M))


def part(name: str) -> None:
    """One part, run by the interpreter of the clone."""
    sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
    import alpha_c37 as runner

    if name == "market":
        market(runner)
    elif name == "register_c33":
        register(runner.first, REPO / TEXTS["alpha_c33"], runner.first.Study.inputs(None))
    elif name == "tables":
        tables(runner)
    else:
        args = argparse.Namespace(command="check", out=REPO.parent / "study", rehearsal=None, ledger=None, first=runner.earlier.FIRST, calibration=runner.CALIBRATION, device="cuda", because=None, name=None, made_from=None)
        text = REPO / TEXTS["alpha_c37"]
        old = "\n".join(f"{round_} 没有裁决：made up" for round_ in runner.BEFORE_THIS)
        register(runner.first, text, runner.Study(args).inputs(), old)


# -- the walk ------------------------------------------------------------------------------------------------------

def scores(folder: Path) -> dict[str, str]:
    """sha256 of the numbers themselves: an npz file holds the time it was written."""
    out = {}
    for path in sorted(folder.glob("**/*.npz")):
        with np.load(path) as own:
            out |= {f"{path.relative_to(folder)}: {name}": hashlib.sha256(str((own[name].dtype, own[name].shape)).encode() + own[name].tobytes()).hexdigest() for name in own.files}
    return out


def walk(folder: Path, commit: str) -> None:
    folder.mkdir(parents=True)
    repo, runtime, began = folder / "repo", folder / "runtime", time.time()

    def git(*command: str) -> str:
        return subprocess.run(["git", *command], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    def committed(why: str) -> None:
        git("add", "-A")
        git("-c", "user.name=walk", "-c", "user.email=walk@invalid", "commit", "-q", "--no-verify", "-m", why)

    def go(*command: object, fine: tuple[int, ...] = (0,)) -> None:
        env = {key: value for key, value in os.environ.items() if key != "QUANTAGENT_HOME"} | {"PYTHONPATH": f"{repo}/src:{repo}", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        print(f"{(time.time() - began) / 60:5.1f} min:", *(str(one).replace(str(folder), "DIR") for one in command), flush=True)
        done = subprocess.run([sys.executable, *map(str, command)], cwd=folder, env=env, check=False)
        if done.returncode not in fine:
            raise SystemExit(f"exit code {done.returncode}")

    subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", str(REPO), str(repo)], check=True)
    git("checkout", "-q", "--detach", commit)
    for path, then, now in CHANGES:
        text = (repo / path).read_text()
        if text.count(then) != 1:
            raise SystemExit(f"{path} does not hold once: {then}")
        (repo / path).write_text(text.replace(then, now.format(runtime=runtime, epochs=EPOCHS)))
    committed("the made-up world of a walk")
    of_itself, one, two = repo / "tests/research/hybrid_walk.py", repo / "scripts/alpha_c33.py", repo / "scripts/alpha_c37.py"
    go(of_itself, folder, "--part", "market")
    go(of_itself, folder, "--part", "register_c33")
    committed("the first round is registered")
    first, rehearsal = runtime / "archives/audits/cycle33/alpha_c33_run", ["--rehearsal", "7", "--ledger", folder / "rehearsal.jsonl"]
    go(one, "run", "--out", first)
    go(one, "run", "--out", folder / "first_rehearsal", *rehearsal)
    go(of_itself, folder, "--part", "tables")
    committed("what takes part")
    go(two, "calibrate", "--out", folder / "calibration")
    go(two, "pin", "--out", folder / "study")
    also = ["--out", folder / "rehearsal", *rehearsal, "--first", folder / "first_rehearsal"]
    go(two, "pin", *also)
    go(two, "run", *also)
    go(two, "twice", *also)
    shutil.copyfile(folder / "rehearsal/twice.json", repo / "configs/alpha_c37_twice.json")
    committed("calibrated, pinned, fitted twice")
    go(of_itself, folder, "--part", "register_c37")
    committed("registered")
    go(two, "check", "--out", folder / "study")
    go(two, "run", "--out", folder / "study")
    go(two, "after", "--out", folder / "study")
    said = {"commit": commit, "scores": {f"{name}/{key}": digest for name in ("rehearsal", "study") for key, digest in scores(folder / name / "sealed").items()}}
    (folder / "scores.json").write_text(json.dumps(said, indent=1))
    print(f"{(time.time() - began) / 60:.0f} minutes; {len(said['scores'])} arrays, together {hashlib.sha256(json.dumps(said['scores'], sort_keys=True).encode()).hexdigest()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--part", choices=["market", "register_c33", "tables", "register_c37"], help="for the child processes")
    args = parser.parse_args()
    if args.part:
        return part(args.part)
    walk(args.folder.resolve(), subprocess.run(["git", "rev-parse", args.commit], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip())


if __name__ == "__main__":
    main()
