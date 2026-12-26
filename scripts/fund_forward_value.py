#!/usr/bin/env python3
"""What the forward books of FUND_F33 are worth (registration, sections 6, 8, 9 and 11).

  value      both books at the last session of one month, from the counted lists in runtime/paper/fund_forward/ledger.jsonl
  reproduce  the same program on the registered lists of FUND_C33 and the certified panel: both NAV series and the published figure
  seam       the days the forward panel shares with the certified one: prices, limits and dividend credits

``value`` computes nothing before the owner has answered ``forward-book-view`` with 同意 in the committed
configs/register.json, except for the two planned looks (months 36 and 60). No option changes that. It also needs the
sha256 of this program in the registration, committed code, and a passed ``reproduce`` with the same evaluator files and
library versions. A gap of the panel in a stock while a book used it stops the program: it names book, stock, day and
field, and shows no figure. Every calculation is in runtime/paper/fund_forward/value.jsonl before anything is shown.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fund_forward as book  # noqa: E402
from fund_forward import Refused, hash_file, write_new  # noqa: E402
from quantagent.data.ashare import delisting_outcomes  # noqa: E402
from quantagent.data.ashare import forward_execution as panels  # noqa: E402
from quantagent.research import fund_c33 as rules  # noqa: E402
from quantagent.research import fund_c33_result as result  # noqa: E402
from quantagent.research import fund_forward as forward  # noqa: E402
from quantagent.research import fund_value as value  # noqa: E402
from quantagent.research.fund_c33_report import shares_after  # noqa: E402
from quantagent.research.trial_ledger import TrialLedger, config_hash  # noqa: E402

CASH = {"strategy": 2e8, "benchmark": 1e9}     # section 6, as FUND_C33 section 4.5
OWN = ("scripts/fund_forward_value.py", "scripts/fund_value_book.py", "src/quantagent/research/fund_value.py")
#: what this program uses beside the evaluator, whose files each book names itself
RESTS_ON = (*OWN, "scripts/fund_forward.py", *(f"src/quantagent/research/{n}.py" for n in ("fund_forward", "fund_c33_result", "fund_c33_report", "trial_ledger")),
            *(f"src/quantagent/data/ashare/{n}.py" for n in ("forward_execution", "delisting_outcomes")))
NOTE = "这是策略书自己的价值，主要反映整个市场的涨跌，不说明选股好坏；与对照的距离约从 {0.year} 年 {0.month} 月底起显示，并总带误差范围。"
ONE_BOOK = "import sys, fund_value_book; fund_value_book.one_book(*sys.argv[1:])"
REGISTER, DECISION = "configs/register.json", "forward-book-view"
NOTICES = REPO / "configs/notice_distributions.json"
EVIDENCE = book.RUNTIME / "archives/audits/cycle33/fund_value"
REGISTERED_BOOKS = book.RUNTIME / "archives/audits/cycle33/fund_c33_run"
PUBLISHED_PP, MONTHS = 4.5203, 115             # FUND_C33, verdict of 2026-12-26
REGISTERED = r"^\*\*估值程序：REGISTERED\*\*"
FAMILY = "fund_forward_value"


def without_git_variables() -> dict[str, str]:
    """GIT_DIR and its like can point git at another repository, with another register in it."""
    return {name: said for name, said in os.environ.items() if not name.startswith("GIT_")}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, env=without_git_variables(), capture_output=True, text=True, check=True).stdout


def uncommitted() -> str:
    return git("status", "--porcelain", "--", "docs/research", "src", "scripts", "configs").rstrip()


def record(ledger: Path, kind: str, name: str, metrics: dict, verdict: str, window: dict) -> dict:
    return TrialLedger(ledger).record_trial(FAMILY, f"{book.RUN_ID}:{kind}:{name}", OWN[0], git("rev-parse", "HEAD").strip(), config_hash(metrics), window,
                                            metrics, verdict, trials=0)


def entries(ledger: Path, kind: str) -> list[dict]:
    return [e for e in TrialLedger(ledger).read(FAMILY) if e["trial_id"].startswith(f"{book.RUN_ID}:{kind}:")]


def value_ledger() -> Path:
    return book.BOOK / "value.jsonl"


# -- one book ------------------------------------------------------------------------------------------------------------
def simulate(work: Path, rows: pd.DataFrame, boundaries: pd.DataFrame, lists: dict[str, dict], last: pd.Timestamp, following: pd.Timestamp,
             reason: str | None) -> dict[str, dict]:
    """Both books one after the other. Returns NAV up to ``last``, orders, credits and what the child says about itself."""
    (work / "panel").mkdir(parents=True)
    rows.to_parquet(work / "panel/execution_panel.parquet", index=False)
    boundaries.to_parquet(work / "panel/source_boundaries.parquet", index=False)
    today, books = rows[rows["trade_date"].eq(last)], {}
    for which in book.BOOKS:
        out = work / which
        out.mkdir()
        given = value.signals(lists[which], last, today)
        given.to_parquet(out / "signals.parquet", index=False)
        code = subprocess.run([sys.executable, "-c", ONE_BOOK, str(work), which, str(CASH[which]), str(given["trade_date"].min().date()),
                               str(following.date()), str(os.getpid()), reason or ""], check=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, env=without_git_variables() | {"PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO / "scripts")])}).returncode
        if code:
            why = json.loads((out / "error.json").read_text())["problems"] if (out / "error.json").exists() else [f"exit code {code}"]
            raise Refused(f"{which} book cannot be priced; nothing was stored or shown:\n  " + "\n  ".join(why))
        nav = pd.read_parquet(out / "nav.parquet")["nav"]
        books[which] = {"nav": nav, "trades": pd.read_parquet(out / "trades.parquet"), "actions": pd.read_parquet(out / "actions.parquet"),
                        "about": json.loads((out / "about.json").read_text())}
    return books


def code_of(about: dict) -> dict[str, str]:
    return about["code"] | {name: hash_file(REPO / name) for name in RESTS_ON}


def returns_of(books: dict[str, dict], first: pd.Timestamp, following: pd.Timestamp) -> pd.DataFrame:
    return result.paired_returns(books["strategy"]["nav"], books["benchmark"]["nav"], tuple(CASH.values()), first, following)


# -- the proof -------------------------------------------------------------------------------------------------------------
def cmd_reproduce(args) -> None:
    """Known numbers only: the lists, the panel and both NAV series are those of the registered run, which ends before the blinded windows."""
    out = args.out.resolve()
    if dirty := uncommitted():
        raise Refused(f"the program that is proven has to be committed first: {dirty}")
    out.mkdir(parents=True)
    given = json.loads((REGISTERED_BOOKS / "lists/lists.json").read_text())["files"]
    g0, lists = json.loads((REGISTERED_BOOKS / "g0.json").read_text()), {}
    for which in book.BOOKS:
        path = REGISTERED_BOOKS / f"lists/main_{which}.parquet"
        if hash_file(path) != given[path.name]:
            raise Refused(f"{path} is not the list of the registered run")
        lists[which] = {pd.Timestamp(d): set(names) for d, names in pd.read_parquet(path).groupby("trade_date")["symbol"]}
    last, following = max(lists["strategy"]), rules.LAST_DAY
    first_signal = min(lists["strategy"])
    rules.guard(first_signal, following)
    names = sorted(set().union(*lists["benchmark"].values(), *lists["strategy"].values()))
    source = book.DATA / rules.MAIN.panel
    rows = pd.read_parquet(source, filters=[("trade_date", ">=", first_signal), ("trade_date", "<=", following), ("symbol", "in", names)])
    # The registered test wrote every stock that left off at zero: no outcome is applied here.
    books = simulate(out / "work", rows, pd.DataFrame(columns=["symbol", "boundary_date", "reason"]), lists, last, following, None)
    compared = {}
    for which in book.BOOKS:
        path = Path(g0["folder"]) / which / "nav.parquet"
        if hash_file(path) != g0["nav_sha256"][which]:
            raise Refused(f"{path} is not the series of the registered run")
        theirs, ours = pd.read_parquet(path)["nav"], books[which]["nav"]
        if not ours.index.equals(theirs.index):
            raise Refused(f"{which}: other sessions than the registered series")
        upto = theirs.index <= last
        compared[which] = {"sessions": int(upto.sum()), "differ": int((ours[upto].to_numpy() != theirs[upto].to_numpy()).sum()),
                           "largest_relative_difference": float((ours[upto] / theirs[upto] - 1).abs().max()), "registered_sha256": g0["nav_sha256"][which],
                           "peak_gb": books[which]["about"]["peak_gb"]}
    d = result.monthly_active(returns_of(books, books["strategy"]["nav"].index[0], following), MONTHS)
    figure = float(d.mean() * 1200)
    exact = not any(c["differ"] for c in compared.values()) and round(figure, 4) == PUBLISHED_PP
    child = books["benchmark"]["about"]
    metrics = {"books": compared, "main_figure_pp_a_year": figure, "published": PUBLISHED_PP, "panel": hash_file(source), "lists": given["main_strategy.parquet"],
               "lists_benchmark": given["main_benchmark.parquet"], "code": code_of(child), "versions": child["versions"]}
    if books["strategy"]["about"]["code"] != child["code"]:
        raise Refused("the code changed while the proof ran")
    shutil.rmtree(out / "work")
    entry = record(EVIDENCE / "proofs.jsonl", "reproduction", str(len(entries(EVIDENCE / "proofs.jsonl", "reproduction")) + 1), metrics,
                   "PASS" if exact else "DIFFERENT", {"start": str(first_signal.date()), "end": str(last.date())})
    write_new(out / "reproduction.json", entry)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("code",)} | {"verdict": entry["verdict"], "record_hash": entry["record_hash"]}, indent=1))
    if not exact:
        raise SystemExit(3)


def proven() -> dict:
    """The newest passed reproduction, if its files are the ones on disk and the libraries the ones installed."""
    passed = [e for e in entries(EVIDENCE / "proofs.jsonl", "reproduction") if e["verdict"] == "PASS"]
    if not passed:
        raise Refused("this program has not reproduced FUND_C33; run `reproduce`")
    was = passed[-1]["metrics"]
    moved = [n for n, digest in was["code"].items() if not (REPO / n).exists() or hash_file(REPO / n) != digest]
    moved += [n for n, v in was["versions"].items() if (platform.python_version() if n == "python" else version(n)) != v]
    if moved:
        raise Refused(f"changed since the last reproduction of FUND_C33: {', '.join(moved)}; run `reproduce`")
    return was | {"record_hash": passed[-1]["record_hash"]}


# -- the forward panel -------------------------------------------------------------------------------------------------------
def panel_folder(given: Path | None) -> Path:
    if given:
        return given.resolve()
    found = sorted((book.U0 / "panel/extended").glob("????-??-??/execution_v*"), key=lambda p: (p.parent.name, int(p.name.removeprefix("execution_v"))))
    if not found:
        raise Refused("there is no forward execution panel; run u0_extend_panel.py execution")
    return found[-1]


def gaps_of(folder: Path, since: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, set[str]]]:
    """(one row per gap: stock, day, field; differences from what was published; every kind with its stocks, as the loader sees them)."""
    manifest = json.loads((folder / panels.MANIFEST_FILE).read_text(encoding="utf-8"))
    missing, differ = (t[t["trade_date"] >= since].reset_index(drop=True) for t in (
        pd.read_parquet(folder / panels.MISSING_FILE), pd.read_parquet(folder / panels.DIFFERENCES_FILE)))
    rows = pd.concat([missing[["symbol", "trade_date", "what"]], differ[["symbol", "trade_date"]].assign(what="published_" + differ["check"])], ignore_index=True)
    kinds = panels.gaps(missing, differ, manifest)
    if kinds.get("bars_status", {"INCOMPLETE"}) != {"INCOMPLETE"}:                 # INCOMPLETE bars: every missing row is named above
        raise Refused(f"the bars of {folder} are {sorted(kinds['bars_status'])}: a preview is no evidence")
    return rows, differ, kinds


def seam(ours: pd.DataFrame, theirs: pd.DataFrame) -> dict:
    """Rows of the same stock and day in two panels: how many differ in what the evaluator reads."""
    both = ours.merge(theirs, on=value.KEYS, suffixes=("", "_certified"))
    out = {"rows": len(both), "days": [str(d.date()) for d in sorted(both["trade_date"].unique())]}
    for column in ("open", "high", "low", "close", "is_suspended", "is_limit_up", "is_limit_down", "ca_cash_per_share", "ca_share_ratio", "delisting_writeoff"):
        a, b = both[column].to_numpy(float), both[f"{column}_certified"].to_numpy(float)
        out[column] = sorted(both.loc[~((np.abs(a - b) <= 1e-9) | (np.isnan(a) & np.isnan(b))), "symbol"])
    return out


def cmd_seam(args) -> None:
    folder = panel_folder(args.panel)
    window = json.loads((folder / panels.MANIFEST_FILE).read_text())["window"]
    kinds = gaps_of(folder, pd.Timestamp(window[0]))[2]
    ours, _ = panels.load_forward_panel(folder, accepted=kinds)
    theirs = pd.read_parquet(book.DATA / "gold/full_universe_r33/execution_panel.parquet", filters=[("trade_date", ">=", pd.Timestamp(window[0]))])
    found = seam(ours, theirs)
    print(json.dumps(found | {"only_in_the_certified_panel": sorted(set(theirs["symbol"]) - set(ours.loc[ours["trade_date"].isin(theirs["trade_date"]), "symbol"]))}, indent=1))


# -- the value ---------------------------------------------------------------------------------------------------------------
def standing() -> dict:
    """The proof this program rests on; refuses while anything about the program itself is open."""
    text = book.DOC.read_text()
    if not re.search(REGISTERED, text, re.M):
        raise Refused("the valuation program is not registered in section 11 of the registration")
    if absent := [n for n in OWN if hash_file(REPO / n) not in text]:
        raise Refused(f"the registration does not give the sha256 of {', '.join(absent)}")
    if dirty := uncommitted():
        raise Refused(f"changes that are not committed: {dirty}")
    return proven()


def decision() -> dict:
    """The owner's decision as committed, not as the file on disk has it."""
    found = [d for d in json.loads(git("show", f"HEAD:{REGISTER}"))["decisions"] if d["id"] == DECISION]
    if len(found) != 1:
        raise Refused(f"{REGISTER} holds {DECISION} {len(found)} times")
    return found[0]


def counted_lists() -> tuple[dict[pd.Timestamp, dict], dict[pd.Timestamp, dict]]:
    """(lists made on time, by signal day; what was entered about their outside time). Every file is checked."""
    lists = {}
    for e in book.entries("list"):
        m, day = e["metrics"], pd.Timestamp(e["window"]["signal"])
        if m["practice"] or e["verdict"] != "MADE ON TIME" or pd.Timestamp(e["recorded_at"]) >= pd.Timestamp(m["deadline"]):
            continue
        folder = book.BOOK / m["folder"]
        if changed := [w for w in book.BOOKS if hash_file(folder / f"{w}.parquet") != m["sha256"][w]]:
            raise Refused(f"{folder}: {changed} is not the list the ledger names")
        lists[day] = {"names": {w: set(pd.read_parquet(folder / f"{w}.parquet")["symbol"]) for w in book.BOOKS}, "sha256": m["sha256"],
                      "record_hash": e["record_hash"]}
    pushed = {pd.Timestamp(e["window"]["signal"]): {"before_the_opening": e["verdict"] == "OUTSIDE TIME BEFORE THE OPENING", "record_hash": e["record_hash"]}
              for e in book.entries("pushed")}
    return lists, {day: said for day, said in pushed.items() if day in lists}


def priced(work: Path, folder: Path, lists: dict[pd.Timestamp, dict], calendar: pd.DatetimeIndex, last: pd.Timestamp, reason: str) -> dict:
    """Both books from ``lists`` up to the close of ``last``; refuses if a gap of the panel touches one of them."""
    first_signal, following = min(lists), forward.next_session(last, calendar)
    evidence, differ, kinds = gaps_of(folder, first_signal)
    panel, manifest = panels.load_forward_panel(folder, accepted=kinds, since=first_signal)     # the holdings decide below which gaps count
    span = calendar[(calendar >= first_signal) & (calendar <= following)]
    if len(lost := span.difference(pd.DatetimeIndex(panel["trade_date"].unique()))):
        raise Refused(f"the panel {folder} has no row on {[str(d.date()) for d in lost[:10]]}; it must hold the session after {last.date()}")
    panel = panel[panel["trade_date"] <= following]
    outcomes = delisting_outcomes.load_delisting_outcomes()
    wanted = {w: {day: one["names"][w] for day, one in lists.items()} for w in book.BOOKS}
    leaving = value.LeavingNames(panel, outcomes)
    try:
        rows = leaving.for_the_books(sorted(set().union(*(names for w in wanted.values() for names in w.values()))))
        dropped = {w: value.flagged(rows, wanted[w]) for w in book.BOOKS}
    except value.Unpriceable as error:
        raise Refused(str(error)) from error
    if many := [f"{w} {day}: {names}" for w in book.BOOKS for day, names in dropped[w].items()
                if len(names) > value.MAX_FLAGGED * len(wanted[w][pd.Timestamp(day)])]:
        raise Refused(f"the panel flags more than {value.MAX_FLAGGED:.0%} of a list on its signal day: {'; '.join(many)}")
    boundaries = panels_boundaries(folder)
    books = simulate(work, rows, leaving.boundaries(boundaries), wanted, last, following, reason)
    problems, touched, symbols = [], [], pd.Index(sorted(rows["symbol"].unique()))
    for w in book.BOOKS:
        trades, actions = books[w]["trades"], books[w]["actions"]
        books[w]["actions"] = actions = actions[actions["trade_date"] <= last] if len(actions) else actions
        problems += [f"{w}: {x}" for x in value.wrong_write_offs(actions, outcomes)]
        after = shares_after(trades, actions, span, symbols) > 0
        before = np.vstack([np.zeros((1, len(symbols)), bool), after[:-1]])
        t, j = np.nonzero(after | before)
        at = [(day, name) for signal, names in wanted[w].items() for day in (signal, forward.next_session(signal, calendar)) for name in names]
        use = value.gaps_in_use(evidence, pd.DataFrame({"symbol": symbols[j], "trade_date": span[t]}),
                                pd.DataFrame(at, columns=["trade_date", "symbol"]), trades[value.KEYS], leaving.treated, last)
        touched.append(use.assign(book=w))
    touched = pd.concat(touched, ignore_index=True)
    small = differ[value.rounding_only(differ, panel)]
    rounding = touched["what"].eq("published_previous_close") & pd.MultiIndex.from_frame(touched[["of", "trade_date"]].set_axis(value.KEYS, axis=1)).isin(
        pd.MultiIndex.from_frame(small[value.KEYS]))
    open_ = touched[~rounding]
    undecided = pd.MultiIndex.from_frame(evidence.loc[evidence["what"].eq("limit_undecided"), value.KEYS])
    problems += [f"{r.book}: {r.symbol} {r.trade_date.date()} {r.what}" + (f" (of {r.of})" if r.of != r.symbol else "") for r in open_.itertuples()]
    if problems:
        raise Refused(f"{len(problems)} gaps touch a book; nothing was stored or shown:\n  " + "\n  ".join(sorted(set(problems))))
    # The loader has the last word: accepted is what touches no book. A kind of gap without a day touches every day.
    names = set(symbols) | {how["acquirer"] for how in leaving.treated.values() if "acquirer" in how}
    accepted = {kind: found - (names - set(evidence.loc[evidence["what"].eq(kind), "symbol"])) for kind, found in kinds.items()}
    try:
        panels.load_forward_panel(folder, accepted=accepted, since=first_signal)
    except ValueError as error:
        raise Refused(str(error)) from error
    at_a_signal = {w: sorted(f"{s} {day.date()}" for day, names in wanted[w].items() for s in names if (s, day) in undecided) for w in book.BOOKS}
    counts = {w: {"orders": len(b["trades"]), "not_filled": int((b["trades"]["filled_quantity"] == 0).sum()), "flagged_on_the_signal_day": dropped[w],
                  "limit_undecided_on_the_signal_day": at_a_signal[w],
                  "write_offs": sorted(b["actions"].loc[b["actions"]["basis"].eq("delisting_writeoff"), "symbol"]) if len(b["actions"]) else []}
              for w, b in books.items()}
    return {"books": books, "first": forward.next_session(first_signal, calendar), "following": following, "facts": {
        "counts": counts, "left_the_market": leaving.treated, "rounded_ex_day_prices": sorted(set(touched.loc[rounding, "symbol"])),
        "sessions_never_compared_with_the_exchange": sum(d in span for d in pd.to_datetime(manifest["not_compared"])),
        "gaps_of_stocks_no_book_used": {k: len(v) for k, v in accepted.items()}}, "code": code_of(books["benchmark"]["about"]),
        "trust_class": books["benchmark"]["about"]["trust_class"]}


def panels_boundaries(folder: Path) -> pd.DataFrame:
    path = folder / "source_boundaries.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["symbol", "boundary_date", "reason"])


def one_result(work: Path, folder: Path, lists: dict, calendar: pd.DatetimeIndex, last: pd.Timestamp, months: pd.PeriodIndex, reason: str,
               counted: dict | None) -> dict:
    """The books of these lists judged by sections 6 and 8; every month end since the first counted list is expected to have one."""
    ends = [d for d in forward.month_ends(calendar) if months[0] <= d.to_period("M") + 1 <= months[-1]]
    failed, before = value.process_failed(ends, set(lists)), {d: one for d, one in lists.items() if d < last}
    if not before:
        run, returns = {"books": {}, "facts": {}, "code": None, "trust_class": None}, None
    else:
        run = priced(work, folder, before, calendar, last, reason)
        returns = returns_of(run["books"], run["first"], run["following"])
    d = value.by_month(returns, months)
    sessions = int(((calendar >= forward.next_session(ends[0], calendar)) & (calendar <= last)).sum())
    return {**run, "d": d, "missed": [str(e.date()) for e in ends if e not in lists], "judged": value.judge(d, sessions, failed, counted)}


def shown_before(month: str, d: dict[str, float]) -> dict:
    """What the newest earlier calculation said about months whose value is another now. Its entry in the ledger stays."""
    for e in reversed(entries(value_ledger(), "value")):
        if old := e["metrics"]["shown"].get("active_return_by_month"):
            changed = {m: {"shown": was, "now": d[m], "change_pp": 100 * (d[m] - was)} for m, was in old.items() if m in d and abs(d[m] - was) > 1e-12}
            return {"compared_with": e["trial_id"], "months": changed}
    return {}


def unfinished() -> list[Path]:
    return sorted((book.BOOK / "value").glob(".*.partial"))


def tidy(left: Path) -> str:
    """The folder of a run that ended early. If its result is in the ledger it is put in its place; otherwise nobody may see it and it goes."""
    stamp, done = left.name[1:].removesuffix(".partial"), left / "done"
    for other in left.iterdir():               # the books themselves go first: the ledger may be unreadable
        if other != done:
            shutil.rmtree(other)
    entered = any(e["trial_id"].endswith(f":{stamp}") for e in entries(value_ledger(), "value"))
    if keep := entered and done.exists():
        done.rename(left.with_name(stamp))
        book.settle(left.with_name(stamp))
    shutil.rmtree(left)
    return f"{left.name}: " + ("its entry is in the ledger, the folder is in its place now" if keep else "its entry is in the ledger and its folder was in its place already"
                               if entered else "without an entry in the ledger, taken away unread")


def cmd_value(args) -> None:
    """Everything is read, computed and written while no other run can change the ledgers."""
    with book.alone():
        for left in unfinished():
            print(f"a run ended early: {tidy(left)}")
        valued(args)


def valued(args) -> None:
    proof, month = standing(), pd.Period(args.month, "M")
    calendar, (lists, pushed) = book.sessions(), counted_lists()
    if not lists:
        raise Refused("there is no counted list")
    first = min(lists).to_period("M") + 1
    months = pd.period_range(first, month, freq="M")
    ends = {d.to_period("M"): d for d in forward.month_ends(calendar)}
    if month not in ends or not len(months):
        raise Refused(f"{month} is not a month of this book, or the calendar ends before it does")
    last, today = ends[month], book.now().tz_localize(None).normalize()
    said = decision()
    reason = value.permission(said, today.date(), len(months))
    if reason is None:
        raise Refused(f"section 9: the owner has not answered {DECISION} with 同意, and month {len(months)} is not a planned look {tuple(value.LOOKS)}")
    if book.now() < pd.Timestamp(forward.next_session(last, calendar) + forward.CLOSE).tz_localize(forward.SHANGHAI):
        raise Refused(f"{month} is over, with the session after it, on {forward.next_session(last, calendar).date()}")
    if silent := [str(day.date()) for day in sorted(lists) if day < last and day not in pushed]:
        raise Refused(f"the outside time of {', '.join(silent)} is not entered; run: fund_forward.py pushed (a push after the opening is entered too)")
    timed = {day for day, said in pushed.items() if said["before_the_opening"]}
    done = entries(value_ledger(), "value")
    looks = entries(value_ledger(), "look")    # a run can die after this entry and before that of the value
    over = {e["window"]["month"]: said for e, said in [*((e, e["metrics"]["ended"]) for e in looks), *((e, e["metrics"]["shown"].get("ended")) for e in done)] if said}
    if over and min(over) < str(month):
        raise Refused(f"the book ended with {min(over)}: {over[min(over)]}")
    looked = {e["metrics"]["look"]["month"]: e["metrics"]["look"] for e in reversed(looks)}          # the first entry counts
    if due := [m for m in value.LOOKS if m < len(months) and m not in looked]:
        raise Refused(f"the look of month {due[0]} ({first + due[0] - 1}) comes first")
    if full := book.crowded():
        raise Refused(full)
    folder = panel_folder(args.panel)
    manifest = json.loads((folder / panels.MANIFEST_FILE).read_text(encoding="utf-8"))
    stamp = f"{month}_{book.now():%Y%m%dT%H%M%S}"
    inputs = {"panel": str(folder), "panel_manifest_sha256": hash_file(folder / panels.MANIFEST_FILE), "panel_sha256": hash_file(folder / panels.PANEL_FILE),
              "delisting_outcomes_sha256": hash_file(delisting_outcomes.TABLE), "notice_distributions_sha256": hash_file(NOTICES),
              "notice_distributions_of_the_panel_sha256": manifest.get("distributions_from_notices", {}).get("table_sha256"),
              "trading_calendar_sha256": hash_file(book.U0 / "pit/trading_calendar.parquet"), "versions": proof["versions"], "proof": proof["record_hash"],
              "pushed": {str(day.date()): said for day, said in pushed.items() if day < last},
              "register_commit": git("log", "-1", "--format=%H", "--", REGISTER).strip(), "register_sha256": hash_file(REPO / REGISTER), "registration_sha256": hash_file(book.DOC),
              "lists": {str(d.date()): {k: one[k] for k in ("sha256", "record_hash")} for d, one in lists.items() if d < last}}
    work = book.BOOK / "value" / f".{stamp}.partial"
    counted = looked.get(len(months)) if value.A_LOOK_IS_JUDGED_ONCE else None
    note = NOTE.format(value.distance_from(forward.next_session(min(lists), calendar), list(ends.values()), calendar))
    if inputs["notice_distributions_sha256"] != inputs["notice_distributions_of_the_panel_sha256"]:
        print(f"{NOTICES.name} is another file now than when this panel was built")
    record(value_ledger(), "begun", stamp, {"reason": reason, "inputs": inputs}, "BEGUN", {"month": str(month)})
    work.mkdir(parents=True)
    try:
        main = one_result(work / "main", folder, lists, calendar, last, months, reason, counted)
        other = main if timed >= {d for d in lists if d < last} else one_result(
            work / "with_outside_time_only", folder, {d: one for d, one in lists.items() if d in timed}, calendar, last, months, reason, counted)
        for one in (main, other):
            if one["code"] and one["code"] != proof["code"]:
                raise Refused("the evaluator loaded other files than in the reproduction of FUND_C33; nothing was stored or shown")
        shown, entry = finish(main, other, months, month, last, looked, counted, inputs, reason, note, stamp, work / "done")
    finally:
        tidy(work)                             # with an entry the result goes to its place, without one nothing stays
    print(json.dumps(shown, indent=1, ensure_ascii=False, default=str))
    print(f"ledger {value_ledger().name}: {entry['trial_id']} {entry['record_hash']}")


def finish(main: dict, other: dict, months: pd.PeriodIndex, month: pd.Period, last: pd.Timestamp, looked: dict, counted: dict | None, inputs: dict,
           reason: str, note: str, stamp: str, out: Path) -> tuple[dict, dict]:
    """(what is shown, its entry). The files are on the disk before the entry, and the entry before anything is shown."""
    counts = value.worse(main["judged"], other["judged"])
    early = main["judged"]["distance"]["too_early"]
    nav = main["books"]["strategy"]["nav"]
    shown = {"month": str(month), "last_session": str(last.date()), "strategy_value_cny": float(nav[last]), "started_with_cny": CASH["strategy"],
             "distance": main["judged"]["distance"], "missed_lists": main["missed"], "facts": main["facts"], "trust_class": main["trust_class"],
             "lists_without_outside_time_taken_as_missed": {"same_lists": other is main, "distance": other["judged"]["distance"], "missed_lists": other["missed"],
                                                            "counts": counts is not main["judged"]}}
    if ended := counts.get("ended"):
        shown["ended"] = ended
    if early:
        shown["note"] = note
    out.mkdir(parents=True)
    keep = {"strategy": nav[nav.index <= last]}
    if not early:                              # before that nothing about the benchmark book is kept: its value is the distance
        by_month = {str(m): float(x) for m, x in main["d"].items()}
        shown |= {"active_return_by_month": by_month, "changed_since_shown": shown_before(str(month), by_month)}
        keep["benchmark"] = main["books"]["benchmark"]["nav"].loc[:last]
    pd.DataFrame(keep).rename_axis("trade_date").to_parquet(out / "nav.parquet")
    look = counts.get("look")
    if look and counted:                       # judged before: today's figures stand beside it and change nothing
        shown["look_recomputed"] = min((one["judged"]["look_recomputed"] for one in (main, other)), key=value.look_rank)
    elif look:
        looked = looked | {len(months): look}
        record(value_ledger(), "look", str(len(months)), {"look": look, "ended": counts.get("ended"), "main": main["judged"]["look"], "with_outside_time_only": other["judged"]["look"],
                                                          "inputs": inputs}, look["verdict"], {"month": str(month)})
    shown["looks"] = {str(m): one for m, one in looked.items() if m <= len(months)}
    write_new(out / "result.json", shown)
    book.settle(out)
    entry = record(value_ledger(), "value", stamp, {"reason": reason, "inputs": inputs, "result_sha256": hash_file(out / "result.json"),
                                                    "nav_sha256": hash_file(out / "nav.parquet"), "folder": f"value/{stamp}", "shown": shown},
                   "TOO EARLY" if early else "VALUED", {"month": str(month)})
    return shown, entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    price = sub.add_parser("value")
    price.add_argument("--month", required=True, help="YYYY-MM, a month that is over")
    price.add_argument("--panel", type=Path, help="an execution_v<n> folder; default: the newest")
    proof = sub.add_parser("reproduce")
    proof.add_argument("--out", type=Path, required=True, help="a new folder for the evidence")
    joint = sub.add_parser("seam")
    joint.add_argument("--panel", type=Path)
    args = parser.parse_args(argv)
    for number in (signal.SIGTERM, signal.SIGHUP):          # so that an ended run takes its books with it
        signal.signal(number, lambda received, frame: sys.exit(128 + received))
    if args.command != "value" and (left := unfinished()):
        print(f"unfinished, or still running: {', '.join(p.name for p in left)}; the next `value` clears it", file=sys.stderr)
    {"value": cmd_value, "reproduce": cmd_reproduce, "seam": cmd_seam}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
