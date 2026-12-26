#!/usr/bin/env python3
"""H-030 Track F2 (Path B): deterministic batch-replay certifier for frozen S4.

S4 (RW1_4state) is not produced by the daily runner. Rather than port the
learner to daily inference (Path A, which risks semantic drift), this proves
the frozen BATCH construction can be replayed deterministically at first read
from archived inputs — the option the freeze manifest already sanctions.

It imports the frozen learner UNMODIFIED (scripts/analysis/regime_weight_meta.py)
— no parameter fitting, no threshold tuning, no state redesign. Only the lines
that turn the learned weights into positions sit in that module's main(), which
is tied to its historical folds; ``positions`` repeats them for any window.

A certificate needs all of these; no return of the blinded period is read:
  1. every input S4 needs exists;
  2. the replayed tau/weights/n_days equal the stored EXP-023 weight_trace at
     the same refit cutoffs, twice (pre-quarantine, by the module's PANEL_CAP);
  3. ``positions`` gives the books of the frozen main() on its own four folds;
  4. on the blinded window's inputs no name is chosen in its delisting period
     (owner's decision, EXPERIMENT_LEDGER.md D-F3), whatever the tilt;
  5. each component has values for as many scored names there as in the folds,
     the company figures are as new, and those of the frozen file unchanged;
  6. every registered second result can be built.
It names the code and the inputs it was made with; the first read takes no others.

Usage:
  AI_quant_venv/bin/python3 scripts/s4_batch_replay.py            # certify
  AI_quant_venv/bin/python3 scripts/s4_batch_replay.py --first-read NEW_FOLDER
      # S4's positions of the blinded window, for the main result and each
      # second one, with the learned weights and what they were made from.
      # Refused until the guard of that period is lifted and fresh_blind_status.py
      # has no objection, and while a daily job runs; none can start meanwhile.
      # Once; only a run that stopped before its positions were there may be
      # repeated, in its folder, with the same code and inputs.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib.metadata
import io
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "analysis"))

import dual_track_d1_integration as components  # noqa: E402
import fresh_blind_daily as daily  # noqa: E402  (the inputs and rules of S1 to S3)
import regime_weight_meta as rw  # noqa: E402  (frozen learner, imported as-is)
import state_before_second_source as second_source  # noqa: E402

from quantagent.data.ashare.quality_features import recorded  # noqa: E402
from quantagent.data.ashare.st_sz_backup import wrong_rows  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402

TRACE = REPO / "runtime/reports/v89_closed_loop/wf_h008/exp023_regime_weight_meta/results.json"
OUT = REPO / "runtime/reports/h030/s4_readiness_certificate.json"
BLIND = REPO / "runtime/paper/fresh_blind"
#: the company figures of the frozen file, carried on to the last session (D-F9)
QUALITY = REPO / "runtime/data/u0/quality/looked_2026-12-26/fin_features.parquet"
OLD_FLAGS = REPO / "runtime/archives/audits/cycle33/limit_flags/changes.csv"    # as stored before D-F5
#: ST state and limit flags from before the second source, with the scores they give (D-F10); there once it is applied
OLD_STATE = second_source.OUT
SUBSTITUTE_ST = REPO / "runtime/data/u0/pit/_st_sz_backup/journal.parquet"      # every row ever published (D-F6)
FLAGS = ["symbol", "trade_date", "is_suspended", "is_st", "is_limit_up", "is_limit_down"]
REPORTS = {"03-31": "04-30", "06-30": "08-31", "09-30": "10-31"}     # end of a quarter -> last day for its reports
MIN_COVERAGE = 0.95              # of the lowest in the folds
NO_TILT = {"tau": 0.0, "weights": {}}
Refits = Callable[[list[pd.Timestamp]], dict[pd.Timestamp, dict]]     # sessions -> tau and weights of each


def archive_inventory() -> dict:
    """Every input the frozen S4 construction consumes, and where it persists."""
    import baseline_protocol as bp
    items = {
        "market_panel": REPO / bp.PANEL,
        "sector_map": REPO / bp.SECTOR,
        "forward_sleeve_scores": BLIND / "daily" / "sleeve_scores.parquet",
        "frozen_sleeve_predictions_short": REPO / "runtime/reports/v89_closed_loop/retrain_plus7_20260620_0300/short_5d/predictions.parquet",
        "frozen_sleeve_predictions_mid": REPO / "runtime/reports/v89_closed_loop/retrain_plus7_20260620_0300/mid_5d_30d/predictions.parquet",
        "frozen_sleeve_predictions_long": REPO / "runtime/reports/v89_closed_loop/retrain_plus7_20260620_0300/long_30d_120d/predictions.parquet",
        "exp023_frozen_trace": TRACE,
        "quality_component": components.FIN,
        "quality_component_to_date": QUALITY,
        "quality_component_record": QUALITY.with_name("manifest.json"),
        "delisting_period_notices": daily.DELISTING_PERIOD_EVENTS,
    }
    out = {}
    for k, p in items.items():
        out[k] = {"path": str(p.relative_to(REPO)), "exists": p.exists(),
                  "size_mb": round(p.stat().st_size / 1e6, 2) if p.exists() else None}
    # component/regime helpers are code, not data — record their provenance
    out["_code_inputs"] = {
        "learner": "scripts/analysis/regime_weight_meta.py (frozen, imported unmodified)",
        "components": list(rw.COMPONENTS),
        "constants": {"TRAIL_START": str(rw.TRAIL_START.date()), "HORIZON": rw.HORIZON,
                      "EMBARGO": rw.EMBARGO, "REFIT_EVERY": rw.REFIT_EVERY,
                      "IC_MIN": rw.IC_MIN, "TAU_CAP": rw.TAU_CAP,
                      "MIN_REGIME_DAYS": rw.MIN_REGIME_DAYS,
                      "PANEL_CAP": str(rw.PANEL_CAP.date())},
    }
    return out


def figures_to_date() -> contextlib.AbstractContextManager:
    """The quality component reads the company figures up to the last session, if there are any."""
    return patch.object(components, "FIN", QUALITY if QUALITY.exists() else components.FIN)


def learner(cap: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Daily ICs, the four market states and all sessions. ``cap`` moves the last session whose prices
    are read past the frozen one: at the first read only."""
    if cap is None:
        ic, regime, sessions = rw.build_ic_and_regimes()
    else:
        with patch.multiple(rw, PANEL_CAP=cap, QUAR=cap + pd.Timedelta(days=1)), figures_to_date():
            ic, regime, sessions = rw.build_ic_and_regimes()
    return ic, regime["crash"].astype(int) * 2 + regime["vol_hi"].astype(int), sessions


def replay(cutoffs: list[pd.Timestamp]) -> dict:
    ic, states, _ = learner()
    return {str(c.date()): rw.learn_state_params(ic, states, c, 4) for c in cutoffs}


def monthly_refits(learned: tuple[pd.DataFrame, pd.Series, np.ndarray]) -> Refits:
    """The frozen schedule: every 21 sessions of the window, from ICs that end 11 sessions earlier."""
    ic, states, all_sessions = learned

    def refits(sessions):
        out = {}
        for first in range(0, len(sessions), rw.REFIT_EVERY):
            at = int(np.searchsorted(all_sessions, np.datetime64(sessions[first])))
            if at < rw.EMBARGO:
                raise ValueError("refit before trailing history exists")
            by_state = rw.learn_state_params(ic, states, pd.Timestamp(all_sessions[at - rw.EMBARGO]), 4)
            # a session without a market state is an error here, not state 0
            out |= {day: by_state[int(states.loc[day])] for day in sessions[first:first + rw.REFIT_EVERY]}
        return out
    return refits


def with_components(carrier: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """``carrier`` (trade_date, symbol, alpha_score) and the three components, from prices with run-up."""
    padded = panel.sort_values(["symbol", "trade_date"])
    parts = padded[["symbol", "trade_date"]].copy()
    for name in rw.COMPONENTS:
        parts[name] = rw.tilt_series(padded, name)["tilt"].to_numpy()
    return carrier.merge(parts, on=["symbol", "trade_date"], how="left")


def coverage(scored: pd.DataFrame) -> dict[str, float]:
    """Share of the scored names with a value of each component, on the thinnest session. ``sector_rs`` has
    one for every name; there it is the share whose sector is known."""
    sectors = pd.read_parquet(REPO / rw.bp.SECTOR, columns=["symbol", "sector_level_1"]).dropna()
    known = scored[list(rw.COMPONENTS)].notna()
    known["sector_rs"] &= scored["symbol"].isin(sectors["symbol"])
    lowest = known.groupby(scored["trade_date"]).mean().min()
    return {name: round(float(lowest[name]), 4) for name in rw.COMPONENTS}


def figures_known(path: Path, scored: pd.DataFrame) -> dict[str, float]:
    """Share of the scored names with each company figure, on the thinnest session, one day late as the component
    reads it. The component needs only one of the three, so its own coverage does not show that one is missing."""
    rows = pd.read_parquet(path, columns=["symbol", "trade_date", *components.QUALITY_COLS])
    rows["trade_date"] = pd.to_datetime(rows["trade_date"])
    rows = rows.sort_values(["symbol", "trade_date"])
    rows[components.QUALITY_COLS] = rows.groupby("symbol", sort=False)[components.QUALITY_COLS].shift(1)
    known = scored[["symbol", "trade_date"]].merge(rows, on=["symbol", "trade_date"], how="left")
    lowest = known[components.QUALITY_COLS].notna().groupby(known["trade_date"]).mean().min()
    return {name: round(float(share), 4) for name, share in lowest.items()}


def new_figures(path: Path, first: pd.Timestamp, last: pd.Timestamp) -> float:
    """After each deadline for company reports from ``first`` to ``last``: the lowest share of new values since
    the quarter ended, figure by figure. Old ones that are only carried on do not look missing."""
    rows = pd.read_parquet(path, columns=["symbol", "trade_date", *components.QUALITY_COLS])
    rows["trade_date"] = pd.to_datetime(rows["trade_date"])
    rows, shares = rows.sort_values("trade_date"), []
    for year in range(first.year, last.year + 1):
        for quarter, deadline in REPORTS.items():
            if not first <= pd.Timestamp(f"{year}-{deadline}") < last:
                continue
            old = rows[rows["trade_date"] <= f"{year}-{quarter}"].drop_duplicates("symbol", keep="last")
            new = rows[(rows["trade_date"] > f"{year}-{deadline}") & (rows["trade_date"] <= last)].drop_duplicates("symbol")
            old, new = (x.set_index("symbol")[components.QUALITY_COLS] for x in (old, new))
            renewed = (new != old.reindex(new.index)).astype(float).where(new.notna())
            shares.append(float(renewed.mean().fillna(0.0).min()))
    return round(min(shares, default=1.0), 4)


def frozen_figures_kept() -> bool:
    """Whether the figures up to date hold exactly the frozen file's rows as far as it goes."""
    columns = ["symbol", "trade_date", *components.QUALITY_COLS]
    frozen, now = (pd.read_parquet(path, columns=columns) for path in (components.FIN, QUALITY))
    now = now[now["trade_date"] <= frozen["trade_date"].max()]
    frozen, now = (x.sort_values(columns[:2]).reset_index(drop=True) for x in (frozen, now))
    return frozen.equals(now)


def unchecked(last: pd.Timestamp) -> str | None:
    """Why the figures up to date may not be relied on: a correction that no one looked for does not show in them."""
    try:
        looked = pd.Timestamp(recorded(QUALITY.parent)["looked_on"])
    except (OSError, ValueError, KeyError) as error:
        return f"the company figures have no sound record of who checked them ({type(error).__name__}: {error})"
    return None if looked > last else f"the company figures were checked for corrections on {looked!s:.10}, not after the last session"


def positions(scored: pd.DataFrame, flags: pd.DataFrame, refits: Refits,
              barred: Callable[[pd.DataFrame], np.ndarray] | None = None) -> pd.DataFrame:
    """S4's target weights per signal session, as the frozen main() builds them.

    ``barred`` marks the rows that may not be chosen; the frozen code had none, its ST flags kept
    names in their delisting period out.
    """
    by_day, day = scored.groupby("trade_date"), scored["trade_date"]
    carrier = by_day["alpha_score"].rank(pct=True)
    learned = refits(sorted(day.unique()))
    tau = day.map({d: p["tau"] for d, p in learned.items()}).to_numpy()
    tilt = np.zeros(len(scored))
    for name in rw.COMPONENTS:
        share = day.map({d: p["weights"].get(name, 0.0) for d, p in learned.items()}).to_numpy()
        # a missing component counts as the carrier's own rank, as in EXP-016..019
        tilt = tilt + share * by_day[name].rank(pct=True).fillna(carrier).to_numpy()
    wanted = scored[["trade_date", "symbol"]].copy()
    wanted["alpha_score"] = (1 - tau) * carrier.to_numpy() + tau * tilt
    wanted = wanted.merge(flags, on=["symbol", "trade_date"], how="left")
    if barred is not None:
        wanted = wanted[~barred(wanted)]
    return rw.build_book(rw.eligible_rank_lists(wanted), "minhold", {"n": 10})


def frozen_books() -> dict[str, pd.DataFrame]:
    """What the frozen main() itself builds on its folds. Its simulator is left out: the module still shifts
    the targets by a day with a helper that #119 deleted, because the simulator does so now."""
    built, build = [], rw.build_book
    result = SimpleNamespace(nav=pd.Series(1.0, index=pd.date_range("2000-01-03", periods=3)),
                             metrics=SimpleNamespace(turnover=0.0))

    def keep(*args):
        built.append(build(*args))
        return built[-1]
    with tempfile.TemporaryDirectory() as out, patch.multiple(
            rw, build_book=keep, OUT=Path(out), run_strict_backtest_v8=lambda *a, **k: result), patch.object(
            rw.bp, "_apply_delay", lambda book, *a: book, create=True), patch.object(
            sys, "argv", ["regime_weight_meta.py", "--folds", ",".join(rw.FOLDS), "--bps", "8,25"]), contextlib.redirect_stdout(io.StringIO()):
        rw.main()
    return dict(zip(rw.FOLDS, built[::2], strict=True))         # RW1_4state, then RW2_2state, per fold


def fold_check() -> tuple[dict[str, bool], dict[str, float]]:
    """Whether ``positions`` gives the frozen books, and the lowest coverage and renewal in the folds."""
    truth, refits, same, seen = frozen_books(), monthly_refits(learner()), {}, []
    for fold, spec in rw.FOLDS.items():
        start, end = map(pd.Timestamp, spec["oos"])
        scores = rw.sleeve_frame(fold)
        panel = pd.read_parquet(REPO / rw.bp.PANEL, columns=[*FLAGS, "open", "high", "low", "close", "volume", "amount"],
                                filters=[("trade_date", ">=", start - pd.Timedelta(days=210)), ("trade_date", "<=", end)])
        panel["trade_date"] = pd.to_datetime(panel["trade_date"])
        scored = with_components(rw.build_candidates(scores[scores["trade_date"] <= end], start)["C3_ema0.7"], panel)
        seen.append(coverage(scored) | figures_known(components.FIN, scored) | {"new figures": new_figures(components.FIN, start, end)})
        same[fold] = positions(scored, panel[FLAGS], refits).equals(truth[fold])
    return same, {name: min(s[name] for s in seen) for name in seen[0]}


def current_scores() -> pd.DataFrame:
    return pd.read_parquet(daily.ROOT / "daily" / "sleeve_scores.parquet")


def kept_scores() -> Path:
    """The scores before D-F7: of several copies the earliest that is complete and carries no id of its inputs."""
    for folder in sorted((daily.ROOT / "daily" / "scores_with_other_inputs").iterdir()):
        try:
            blend, kept = (pd.read_parquet(folder / name) for name in ("composite_forward.parquet", "sleeve_scores.parquet"))
        except (OSError, ValueError):
            continue
        if "inputs" not in blend and "inputs" not in kept:
            return folder / "sleeve_scores.parquet"
    raise ValueError("the scores before D-F7 are not kept")


def scores_before_d_f7() -> pd.DataFrame:
    """The scores in effect on each session: the kept ones as far as they go, then the current ones."""
    kept, now = pd.read_parquet(kept_scores()), current_scores()
    return pd.concat([kept, now[now["trade_date"] > kept["trade_date"].max()]], ignore_index=True)


def flags_before_d_f5(flags: pd.DataFrame) -> pd.DataFrame:
    """``flags`` with the price-limit flags as they were stored before their correction."""
    old = pd.read_csv(OLD_FLAGS, parse_dates=["trade_date"]).pivot(
        index=["symbol", "trade_date"], columns="column", values="before")
    was = old.reindex(pd.MultiIndex.from_frame(flags[["symbol", "trade_date"]]))
    if was.notna().to_numpy().sum() != old.notna().to_numpy().sum():
        raise ValueError("a corrected flag has no row in the panel")
    return flags.assign(**{name: flags[name].where(was[name].isna().to_numpy(), was[name].eq(1).to_numpy()) for name in old})


def second_source_applied() -> bool:
    """Whether the panel holds the bars of the second source, and the state from before it is kept. Never one without the other."""
    rows = pd.read_parquet(daily.PANEL, columns=["source"], filters=[("trade_date", ">=", second_source.START)])
    applied = bool(rows["source"].eq(second_source.ADDED).any())
    if applied != OLD_STATE.exists():
        raise ValueError(f"the panel {'holds' if applied else 'does not hold'} the second source, but {OLD_STATE} "
                         f"{'is missing' if applied else 'is there'} (D-F10, state_before_second_source.py)")
    return applied


def inputs_before_d_f10() -> tuple[pd.DataFrame, pd.DataFrame]:
    """``blinded_inputs`` with the ST state and limit flags as they were, and the scores that belong to them: the kept
    ones on the sessions where the ST state changed, the current ones on all others, where the two must be the same."""
    cells, _ = second_source.kept(OLD_STATE)
    kept, now = pd.read_parquet(OLD_STATE / "sleeve_scores.parquet"), current_scores()
    changed = cells.loc[cells["column"] == "is_st", "trade_date"].unique()
    second_source.same_scores(kept, now[now["trade_date"] <= kept["trade_date"].max()], pd.Series(changed))
    scored, flags = blinded_inputs(pd.concat([now[~now["trade_date"].isin(changed)], kept[kept["trade_date"].isin(changed)]], ignore_index=True))
    return scored, second_source.put_back(flags, cells)


def blinded_inputs(scores: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The scored names with their components, and their tradability, from the runner of S1 to S3."""
    scores = (current_scores() if scores is None else scores).copy()
    scores["trade_date"] = pd.to_datetime(scores["trade_date"])
    scores, panel, _, market, _ = daily.decision_inputs(scores[scores["trade_date"] >= pd.Timestamp("2026-05-19")].copy())
    carrier = scores[["trade_date", "symbol"]].assign(alpha_score=scores["c3_ema"])
    with figures_to_date():
        return with_components(carrier, panel), market[FLAGS]


def delisting_rule(rows: pd.DataFrame) -> np.ndarray:
    """The rows S4 may not choose; none if the rule is off for it."""
    return daily.delisting_period_rows(rows)[0] & ("S4" in daily.EXCLUDE_DELISTING_PERIOD)


def fixed_weights(tau: float, weights: dict[str, float]) -> Refits:
    """The same weights on every session, for books that need no return."""
    return lambda sessions: dict.fromkeys(sessions, {"tau": tau, "weights": weights})


def rule_check(scored: pd.DataFrame, flags: pd.DataFrame) -> dict:
    """The books of the blinded window under fixed weights (no return is read): without a tilt, and with
    the largest one on each component. None may hold a name in its delisting period on a signal session;
    how many of these rows would be chosen without the rule shows that it has something to do."""
    inside, detail = daily.delisting_period_rows(scored)
    closed = scored.loc[inside, ["trade_date", "symbol"]]
    chosen = {"chosen": 0, "chosen_without_the_rule": 0}
    for weights in ({}, *({name: 1.0} for name in rw.COMPONENTS)):
        for kind, rule in (("chosen", delisting_rule), ("chosen_without_the_rule", None)):
            held = positions(scored, flags, fixed_weights(rw.TAU_CAP if weights else 0.0, weights), rule).stack()
            chosen[kind] += len(closed.merge(held[held > 0].rename("w").rename_axis(["trade_date", "symbol"]).reset_index()))
    return {"rows": int(inside.sum()), **chosen, **detail}


def results() -> dict[str, tuple]:
    """Scored names, flags and rule for the main result and for each registered second one, which changes one
    thing (EXPERIMENT_LEDGER.md, D-F3, D-F5, D-F7, D-F10). That of D-F6 leaves out sessions and needs no other
    positions, unless a substitute ST row was wrong: the state decides who can be chosen."""
    if SUBSTITUTE_ST.exists() and len(wrong_rows(pd.read_parquet(SUBSTITUTE_ST))):
        raise ValueError("a substitute ST row was wrong: the second result with the uncorrected rows (D-F6) has to be added here first")
    scored, flags = blinded_inputs()
    before = {"old_st_state": (*inputs_before_d_f10(), delisting_rule)} if second_source_applied() else {}
    return {"main": (scored, flags, delisting_rule),
            "delisting_period_allowed": (scored, flags, None),
            "old_limit_flags": (scored, flags_before_d_f5(flags), delisting_rule),
            "old_scores": (*blinded_inputs(scores_before_d_f7()), delisting_rule), **before}


def made_from(last: pd.Timestamp) -> dict:
    """The code and the inputs of the books: with one of them changed they would be other books. A missing input has an empty hash."""
    def git(*command: str) -> str:
        return subprocess.run(["git", *command], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    inputs = [REPO / item["path"] for name, item in archive_inventory().items() if name != "_code_inputs"]
    kept = [OLD_STATE / name for name in (*second_source.FILES, "manifest.json")] if OLD_STATE.exists() else []
    halts = (folder / f"{name}.parquet" for folder in daily.SUSPENSION_DIRS for name in ("suspension_intervals", "covered_sessions"))
    return {"last_session": f"{last:%Y-%m-%d}", "commit": git("rev-parse", "HEAD"), "uncommitted": git("status", "--porcelain", "-uno"),
            "versions": {"python": sys.version.split()[0]} | {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "pyarrow", "scipy")},
            "sha256": {str(path): hash_file(path) for path in (
                *inputs, OLD_FLAGS, *kept, kept_scores(), daily.CALENDAR, *daily.DELISTINGS, *filter(Path.exists, halts))}}


@contextlib.contextmanager
def no_daily_job():
    """Holds the locks of the daily run and of the morning chain, which write the inputs; refuses while one of them runs."""
    with contextlib.ExitStack() as held:
        for name in (".daily_run.lock", ".catchup_supervisor.lock"):
            lock = held.enter_context(open(BLIND / name, "w"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"REFUSED: a daily job is running ({name})") from None
        yield


@no_daily_job()
def first_read(folder: Path) -> None:
    """S4's positions of the blinded window, one file for each result. The learner needs returns of that period,
    and of the used-up holdout before it, up to 11 sessions before each refit. So this runs once, as a part of
    the registered read, and leaves a record before it reads the first of them."""
    import fresh_blind_status as status
    from quantagent.backtest.quarantine import QuarantineWindow, check_window, log_access, violation_message

    wanted = results()
    end = wanted["main"][0]["trade_date"].max()
    source, window = made_from(end), check_window(status.FRESH_START, end)
    refusals = [violation_message(status.FRESH_START, end, window)] if window else []
    refusals += status.first_read_refusals(date.today().isoformat())
    if source["uncommitted"]:
        refusals.append("the code has changes that are not committed")
    if not all(source["sha256"].values()):
        refusals.append("an input is missing")
    if status._json(status.S4_CERT).get("made_from") != source:
        refusals.append("the code or an input is not the one S4's certificate was made with: certify again")
    tried = any(map(status.s4_learned, status.read_ledger(status.ACCESS_LOG)))
    if tried and ((folder / "positions").exists() or status._json(folder / "made_from.json") != source):
        refusals.append("S4 has learned from this period before; only a run that stopped before its positions were there "
                        "may be repeated, in its folder, with the same code and inputs")
    if refusals:
        raise SystemExit("REFUSED: " + "; ".join(refusals))
    for scored, flags, rule in wanted.values():
        positions(scored, flags, fixed_weights(**NO_TILT), rule)     # whatever can fail without a return fails now
    if not tried:
        folder.mkdir(parents=True)                                   # refuses a folder that exists
        (folder / "made_from.json").write_text(json.dumps(source, indent=1))
    log_access(QuarantineWindow(rw.QUAR, end, "", ""), status.S4_READ, rw.QUAR.date(), end.date(), status.ACCESS_LOG,
               trust_class="registered_first_read")
    refits, partial = monthly_refits(learner(end)), folder / "positions.partial"
    books = {name: positions(scored, flags, refits, rule) for name, (scored, flags, rule) in wanted.items()}
    learned = refits(sorted(wanted["main"][0]["trade_date"].unique()))
    partial.mkdir(exist_ok=True)
    for name, book in books.items():
        book.to_parquet(partial / f"{name}.parquet")
    (partial / "weights.json").write_text(json.dumps({f"{day:%Y-%m-%d}": learned[day] for day in learned}, indent=1, default=float))
    if made_from(end) != source:
        raise SystemExit("STOPPED: the code or an input changed while S4 learned; put it back, then repeat the run in the same folder")
    partial.rename(folder / "positions")
    print(f"positions of S4 to {end:%Y-%m-%d}: {folder / 'positions'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first-read", type=Path, metavar="NEW_FOLDER", help="write S4's positions of the blinded window")
    args = ap.parse_args()
    if args.first_read:
        first_read(args.first_read)
        return 0

    trace = json.loads(TRACE.read_text())["weight_trace"]["RW1_4state"]
    # stored refit cutoffs across every fold (all pre-quarantine)
    stored = {}
    for fold, refits in trace.items():
        for _, rec in refits.items():
            stored[rec["cutoff"]] = rec["states"]
    cutoffs = [pd.Timestamp(c) for c in sorted(stored)]
    print(f"replaying {len(cutoffs)} frozen refit cutoffs "
          f"({min(cutoffs).date()}..{max(cutoffs).date()})", flush=True)

    run1 = replay(cutoffs)
    run2 = replay(cutoffs)
    deterministic = run1 == run2

    mismatches = []
    for c, states in run1.items():
        for st, got in states.items():
            want = stored[c].get(str(st))
            if want is None:
                mismatches.append({"cutoff": c, "state": st, "issue": "missing in stored trace"})
                continue
            if (round(got["tau"], 4) != round(want["tau"], 4)
                    or got["n_days"] != want["n_days"]
                    or {k: round(v, 4) for k, v in got["weights"].items()}
                    != {k: round(v, 4) for k, v in want["weights"].items()}):
                mismatches.append({"cutoff": c, "state": st, "replayed": got, "stored": want})

    inv = archive_inventory()
    archived_ok = all(v["exists"] for k, v in inv.items() if k != "_code_inputs")
    exact = not mismatches
    same_books, in_folds = fold_check()
    try:
        results()
        unbuilt = []
    except (OSError, ValueError) as error:
        unbuilt = [f"a registered result cannot be built: {error}"]
    scored, flags = blinded_inputs()
    first, last = scored["trade_date"].min(), scored["trade_date"].max()
    to_date = QUALITY if QUALITY.exists() else components.FIN
    in_window = coverage(scored) | figures_known(to_date, scored) | {"new figures": new_figures(to_date, first, last)}
    rule = rule_check(scored, flags)
    texts = {"new figures": "after a deadline for reports {:.1%} of the values of a company figure are new in the blinded window, {:.1%} in the folds"}
    thin = [texts.get(name, name + " has values for {:.1%} of the names on the thinnest day of the blinded window, "
                      "{:.1%} in the folds").format(in_window[name], in_folds[name])
            for name in in_folds if not in_window[name] >= MIN_COVERAGE * in_folds[name] > 0]
    excludes = rule["rows"] > 0 == rule["chosen"]
    open_points = [text for text, ok in {
        "the learned weights differ from the frozen trace": exact,
        "two replays differ": deterministic,
        "an input is missing": archived_ok,
        "the company figures of the frozen file are not kept": not QUALITY.exists() or frozen_figures_kept(),
        "the positions differ from the frozen code's": len(same_books) > 0 and all(same_books.values()),
        "a name in its delisting period is chosen, or none was found to try it on": excludes,
    }.items() if not ok] + thin + unbuilt
    open_points += filter(None, [unchecked(last)])
    decision = "S4_NOT_READY" if open_points else "S4_BATCH_REPLAY_READY"

    cert = {
        "generated": datetime.now().isoformat(), "experiment": "H-030 Track F2",
        "path_chosen": "B — batch-at-first-read (freeze-manifest sanctioned)",
        "path_rationale": ("Path A would re-express the learner in a daily loop and risk "
                           "semantic drift in lags/windows/state definitions; Path B replays "
                           "the frozen construction itself, so S4 semantics cannot change."),
        "semantics_changed": False, "parameters_fitted": False, "fresh_access": False,
        "validation_window": f"{min(cutoffs).date()}..{max(cutoffs).date()} (pre-quarantine; "
                             f"frozen PANEL_CAP {rw.PANEL_CAP.date()} asserted inside the learner)",
        "refit_cutoffs_replayed": len(cutoffs),
        "exact_reproduction_vs_frozen_trace": exact,
        "mismatches": mismatches[:10],
        "deterministic_double_run": deterministic,
        "archived_inputs_complete": archived_ok,
        "frozen_books_reproduced": same_books,
        "excludes_delisting_period": excludes,
        "delisting_period": rule,
        "component_coverage": {"folds": in_folds, "blinded_window": in_window,
                               "last_session": f"{last:%Y-%m-%d}"},
        "not_ready_because": open_points,
        "made_from": made_from(last),
        "archive_inventory": inv,
        "replay_command": "scripts/s4_batch_replay.py to certify; at the first read --first-read NEW_FOLDER",
        "known_limitations": [
            "S4 books are constructed in batch at read time, not daily — decisions are "
            "reproducible but not incrementally logged like S1-S3",
            "replay requires the forward sleeve-score archive to remain complete; it is "
            "written every runner pass and covered by the shadow-day gate",
        ],
        "decision": decision,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cert, indent=2))
    print(json.dumps({"decision": decision, "exact": exact, "deterministic": deterministic,
                      "archived_ok": archived_ok, "cutoffs": len(cutoffs),
                      "mismatches": len(mismatches), "not_ready_because": open_points}, indent=2))
    return 0 if decision == "S4_BATCH_REPLAY_READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
