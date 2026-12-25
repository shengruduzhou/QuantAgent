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
  5. each component has values for as many scored names there as in the folds.

Usage:
  AI_quant_venv/bin/python3 scripts/s4_batch_replay.py            # certify
  AI_quant_venv/bin/python3 scripts/s4_batch_replay.py --cutoff 2023-06-14
  AI_quant_venv/bin/python3 scripts/s4_batch_replay.py --first-read OUT.parquet
      # S4's positions of the blinded window: refused until the guard of that
      # period is lifted and fresh_blind_status.py has no objection
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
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

TRACE = REPO / "runtime/reports/v89_closed_loop/wf_h008/exp023_regime_weight_meta/results.json"
OUT = REPO / "runtime/reports/h030/s4_readiness_certificate.json"
BLIND = REPO / "runtime/paper/fresh_blind"
FLAGS = ["symbol", "trade_date", "is_suspended", "is_st", "is_limit_up", "is_limit_down"]
MIN_COVERAGE = 0.95              # of the thinnest day in the folds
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


def learner(cap: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Daily ICs, the four market states and all sessions. ``cap`` moves the last session whose prices
    are read past the frozen one: at the first read only."""
    moved = {"PANEL_CAP": cap, "QUAR": cap + pd.Timedelta(days=1)} if cap is not None else {}
    with patch.multiple(rw, **moved) if moved else contextlib.nullcontext():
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
    """Share of the scored names with a value of each component, on the thinnest session."""
    known = scored[list(rw.COMPONENTS)].notna().groupby(scored["trade_date"]).mean()
    return {name: round(float(known[name].min()), 4) for name in rw.COMPONENTS}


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
    """Whether ``positions`` gives the frozen books, and the components' lowest coverage in the folds."""
    truth, refits, same, seen = frozen_books(), monthly_refits(learner()), {}, []
    for fold, spec in rw.FOLDS.items():
        start, end = map(pd.Timestamp, spec["oos"])
        scores = rw.sleeve_frame(fold)
        panel = pd.read_parquet(REPO / rw.bp.PANEL, columns=[*FLAGS, "open", "high", "low", "close", "volume", "amount"],
                                filters=[("trade_date", ">=", start - pd.Timedelta(days=210)), ("trade_date", "<=", end)])
        panel["trade_date"] = pd.to_datetime(panel["trade_date"])
        scored = with_components(rw.build_candidates(scores[scores["trade_date"] <= end], start)["C3_ema0.7"], panel)
        seen.append(coverage(scored))
        same[fold] = positions(scored, panel[FLAGS], refits).equals(truth[fold])
    return same, {name: min(s[name] for s in seen) for name in rw.COMPONENTS}


def blinded_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The scored names with their components, and their tradability, from the runner of S1 to S3."""
    scores = pd.read_parquet(daily.ROOT / "daily" / "sleeve_scores.parquet")
    scores["trade_date"] = pd.to_datetime(scores["trade_date"])
    scores, panel, _, market, _ = daily.decision_inputs(scores[scores["trade_date"] >= pd.Timestamp("2026-05-19")].copy())
    carrier = scores[["trade_date", "symbol"]].assign(alpha_score=scores["c3_ema"])
    return with_components(carrier, panel), market[FLAGS]


def delisting_rule(rows: pd.DataFrame) -> np.ndarray:
    """The rows S4 may not choose; none if the rule is off for it (the second result, D-F3)."""
    return daily.delisting_period_rows(rows)[0] & ("S4" in daily.EXCLUDE_DELISTING_PERIOD)


def rule_check(scored: pd.DataFrame, flags: pd.DataFrame) -> dict:
    """The books of the blinded window under fixed weights (no return is read): without a tilt, and with
    the largest one on each component. None may hold a name in its delisting period on a signal session."""
    inside, detail = daily.delisting_period_rows(scored)
    closed = scored.loc[inside, ["trade_date", "symbol"]]
    chosen = 0
    for weights in ({}, *({name: 1.0} for name in rw.COMPONENTS)):
        fixed = {"tau": rw.TAU_CAP if weights else 0.0, "weights": weights}
        book = positions(scored, flags, lambda sessions, fixed=fixed: dict.fromkeys(sessions, fixed), delisting_rule)
        held = book.stack()
        chosen += len(closed.merge(held[held > 0].rename("w").rename_axis(["trade_date", "symbol"]).reset_index()))
    return {"rows": int(inside.sum()), "chosen": int(chosen), **detail}


def first_read(out: Path) -> None:
    """S4's positions of the blinded window. The learner needs returns of that period up to 11 sessions
    before each refit, so this runs once, at the registered read."""
    import fresh_blind_status
    from quantagent.backtest.quarantine import check_window, violation_message

    scored, flags = blinded_inputs()
    end = scored["trade_date"].max()
    window = check_window(fresh_blind_status.FRESH_START, end)
    refusals = [violation_message(fresh_blind_status.FRESH_START, end, window)] if window else []
    refusals += fresh_blind_status.first_read_refusals(date.today().isoformat())
    if refusals:
        raise SystemExit("REFUSED: " + "; ".join(refusals))
    if out.exists():
        raise SystemExit(f"{out} exists")
    positions(scored, flags, monthly_refits(learner(end)), delisting_rule).to_parquet(out)
    print(f"positions of S4 to {end:%Y-%m-%d}: {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cutoff", default=None, help="single cutoff to replay (debug)")
    ap.add_argument("--first-read", type=Path, metavar="OUT", help="write S4's positions of the blinded window")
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
    cutoffs = [pd.Timestamp(args.cutoff)] if args.cutoff else \
        [pd.Timestamp(c) for c in sorted(stored)]
    print(f"replaying {len(cutoffs)} frozen refit cutoffs "
          f"({min(cutoffs).date()}..{max(cutoffs).date()})", flush=True)

    run1 = replay(cutoffs)
    run2 = replay(cutoffs)
    deterministic = run1 == run2

    mismatches = []
    for c, states in run1.items():
        exp = stored.get(c)
        if exp is None:
            continue
        for st, got in states.items():
            want = exp.get(str(st))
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
    scored, flags = blinded_inputs()
    in_window, rule = coverage(scored), rule_check(scored, flags)
    thin = [f"{name} has values for {in_window[name]:.1%} of the names on the thinnest day of the blinded window, "
            f"{in_folds[name]:.1%} in the folds" for name in rw.COMPONENTS
            if not in_window[name] >= MIN_COVERAGE * in_folds[name] > 0]
    excludes = rule["rows"] > 0 == rule["chosen"]
    open_points = [text for text, ok in {
        "the learned weights differ from the frozen trace": exact,
        "two replays differ": deterministic,
        "an input is missing": archived_ok,
        "the positions differ from the frozen code's": len(same_books) > 0 and all(same_books.values()),
        "a name in its delisting period is chosen, or none was found to try it on": excludes,
    }.items() if not ok] + thin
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
                               "last_session": f"{scored['trade_date'].max():%Y-%m-%d}"},
        "not_ready_because": open_points,
        "archive_inventory": inv,
        "replay_command": "scripts/s4_batch_replay.py to certify; at the first read --first-read OUT.parquet",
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
