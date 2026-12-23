#!/usr/bin/env python3
"""E1_ECON_C32: after-cost economic test of the E1-class ridge book (ROADMAP P1-1).

Pre-registration: ``docs/research/preregistrations/E1_ECON_C32_preregistration.md``
(committed before this script produced any return). Nothing here is tuned on
results; the constants below are the pre-registered values.

Pipeline
--------
1. Data: certified gold artifacts read by absolute path, never past
   ``LAST_CLEAN_EXIT`` (2025-08-29). Features = the 158 de-duplicated price/volume
   columns of R29 E1 (15 base + 83 Alpha101 + 60 GTJA191). Label =
   ``forward_return_5d`` delay-1 (entry close(t+1), exit close(t+6), hfq).
2. Annual expanding retrain: for test year Y the ridge is fitted on grid dates
   ``<= cutoff_Y`` (``EMBARGO_SESSIONS`` sessions before the first signal of Y)
   whose label exit is also ``<= cutoff_Y`` and whose label window is clean under
   ``quantagent.backtest.quarantine`` (since 2026-12 with the issued label end dates).
3. Score every name on the weekly signal dates of Y; long-only top-50 through
   the canonical evaluator (``scripts/baseline_protocol.py`` variant C).
4. R0 = every eligible name equally weighted, same signal dates, same evaluator.
5. Verdict by the pre-registered rule (a) bootstrap CI of net excess CAGR,
   (b) DSR at family N, (c) >= 4 of 6 full years positive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from quantagent.backtest.quarantine import check_window, exclude_blinded_label, load_windows  # noqa: E402
from quantagent.data.label_contract import read_labelled  # noqa: E402
from quantagent.research.verdict import run_script  # noqa: E402
from quantagent.quant_math.performance import (  # noqa: E402
    _politis_romano_block_length,
    _stationary_bootstrap_indices,
    deflated_sharpe_ratio,
    sharpe_ratio,
)

# ---- pre-registered constants ---------------------------------------------
DATA_ROOT = Path("/home/shanhefu/QuantAgent/runtime/data/gold")
FU = DATA_ROOT / "full_universe"            # features (base + factor files), scoring universe, label
R29 = DATA_ROOT / "full_universe_r29"       # certified training domain + execution panel
EXEC_PANEL = R29 / "execution_panel.parquet"
LAST_CLEAN_EXIT = pd.Timestamp("2025-08-29")
GRID_STEP = 5
HORIZON = 5
ENTRY_DELAY = 1
EMBARGO_SESSIONS = 20
FIRST_TEST_YEAR = 2019
LAST_TEST_YEAR = 2025
TOP_K = 50
RIDGE_ALPHA_PER_ROW = 1e-3
SLIPPAGE_BPS = 8.0
STRATEGY_CASH = 1_000_000.0
R0_CASH = 1_000_000_000.0
#: Binding family N = max(prereg N 135, trial-ledger N at verdict time 147).
#: Deviation D2 (committed before the verdict, after the strategy result and R0 probe): the prereg's
#: baseline 134 was shown to be an undercount (Cycle-32 ledger baseline 146 + 1).
FAMILY_N = 147
#: The prereg's original N, reported for transparency only (not binding).
PREREG_FAMILY_N = 135
N_BOOT = 2000
BOOT_SEED = 0
FULL_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)
VARIANT = "C_flags_eligible_delay1"

BASE_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d", "px_to_ma_5", "px_to_ma_20", "px_to_ma_60",
    "vol_20d", "vol_60d", "turnover_20d", "volume_ratio_5_20", "amihud_20d",
    "high_low_range_20d", "gap_open", "intraday_range",
]
ALPHA_FEATURES = [f"alpha{i:03d}" for i in (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 49,
    50, 51, 52, 53, 54, 55, 57, 60, 61, 62, 64, 65, 66, 68, 70, 71, 72, 73, 74, 75, 77, 78, 81,
    83, 84, 85, 86, 88, 92, 94, 95, 96, 98, 99, 101)]
GTJA_FEATURES = [f"gtja{i:03d}" for i in (
    1, 2, 3, 6, 8, 9, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 24, 25, 28, 29, 31, 32, 34, 36,
    38, 40, 46, 47, 49, 52, 53, 57, 58, 60, 66, 70, 71, 78, 88, 93, 96, 97, 100, 102, 106, 109,
    111, 118, 122, 126, 129, 133, 150, 167, 168, 171, 175, 187, 189, 191)]
FEATURES = BASE_FEATURES + ALPHA_FEATURES + GTJA_FEATURES


def feature_list_sha256() -> str:
    return hashlib.sha256(",".join(FEATURES).encode("utf-8")).hexdigest()


# ---- pure helpers (unit tested) -------------------------------------------
def build_grid(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Every GRID_STEP-th session from the first panel session (R29 E1 offset 0)."""
    return pd.DatetimeIndex(sessions[::GRID_STEP])


def fold_plan(sessions: pd.DatetimeIndex, signals: pd.DatetimeIndex) -> list[dict]:
    """One fold per calendar test year: train cutoff = EMBARGO_SESSIONS before first signal."""
    plan = []
    for year in sorted(set(signals.year)):
        test = signals[signals.year == year]
        pos = int(sessions.get_loc(test[0]))
        if pos - EMBARGO_SESSIONS < 0:
            raise ValueError(f"no training history before {test[0].date()}")
        cutoff = sessions[pos - EMBARGO_SESSIONS]
        plan.append({"year": int(year), "first_signal": test[0], "last_signal": test[-1],
                     "n_signals": int(len(test)), "train_cutoff": cutoff, "test_dates": test})
    return plan


def train_mask(frame: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Series:
    """Rows usable to fit a fold whose training data must end at ``cutoff``."""
    return (
        (frame["trade_date"] <= cutoff)
        & frame["label_exit"].notna()
        & (frame["label_exit"] <= cutoff)
        & frame["label_clean"].astype(bool)
        & frame["in_train_domain"].astype(bool)
        & np.isfinite(frame["forward_return_5d"].to_numpy(dtype=float))
    )


def label_exits(calendar: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    """Later of the calendar exit and the symbol's own (ENTRY_DELAY+HORIZON)-th next row.

    The own exit is the issued ``label_end`` date when the frame carries it. The
    gold files hold no row after a stock turns ST, so their rows cannot show it.
    """
    offset = ENTRY_DELAY + HORIZON
    dates = calendar["trade_date"]
    pos = sessions.searchsorted(dates.to_numpy()) + offset
    cal_exit = pd.Series(pd.NaT, index=calendar.index, dtype="datetime64[ns]")
    inside = pos < len(sessions)
    cal_exit[inside] = sessions[pos[inside]]
    if f"label_end_{HORIZON}d" in calendar.columns:
        own = calendar[f"label_end_{HORIZON}d"]
    else:
        own = (calendar.sort_values(["symbol", "trade_date"]).groupby("symbol", sort=False)["trade_date"]
               .shift(-offset).reindex(calendar.index))
    exit_ = cal_exit.where(own.isna() | (cal_exit >= own), own)
    return exit_.where(own.notna() & cal_exit.notna())


def xs_rank(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Per-date rank to [-0.5, 0.5] ((r - 0.5) / n - 0.5, n = non-missing); NaN -> 0 (median)."""
    x = frame[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    g = x.groupby(frame["trade_date"].to_numpy(), sort=False)
    out = (g.rank(method="average") - 0.5) / g.transform("count") - 0.5
    return np.nan_to_num(out.to_numpy(dtype=np.float64), nan=0.0)


def ridge_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    from quantagent.research.model_comparison import _ridge_fit_predict

    return _ridge_fit_predict(x_train, y_train, x_test, RIDGE_ALPHA_PER_ROW * len(x_train))


def daily_returns(nav: pd.Series, initial_cash: float) -> pd.Series:
    """Same convention as strict_v8: first observation is the return from initial cash."""
    nav = nav.sort_index().astype(float)
    r = nav.pct_change()
    r.iloc[0] = nav.iloc[0] / float(initial_cash) - 1.0
    return r


def elapsed_years(index: pd.DatetimeIndex) -> float:
    return max(int((index[-1] - index[0]).days) + 1, 1) / 365.25


def cagr(r: np.ndarray, years: float) -> float:
    total = float(np.prod(1.0 + r))
    return total ** (1.0 / years) - 1.0 if total > 0 else -1.0


def excess_cagr_bootstrap(r_s: pd.Series, r_0: pd.Series, *, n_boot: int = N_BOOT,
                          seed: int = BOOT_SEED) -> dict:
    """Paired stationary bootstrap (Politis-Romano; Politis-White block on the active series)."""
    idx = r_s.index.intersection(r_0.index)
    a, b = r_s.reindex(idx).to_numpy(float), r_0.reindex(idx).to_numpy(float)
    years = elapsed_years(pd.DatetimeIndex(idx))
    block = _politis_romano_block_length(a - b)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for k in range(n_boot):
        s = _stationary_bootstrap_indices(len(a), block, rng)
        stats[k] = cagr(a[s], years) - cagr(b[s], years)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"point": cagr(a, years) - cagr(b, years), "ci95": [float(lo), float(hi)],
            "block_length": int(block), "n_boot": int(n_boot), "seed": int(seed),
            "sessions": int(len(a)), "elapsed_years": years}


def yearly_excess(r_s: pd.Series, r_0: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"s": r_s, "b": r_0}).dropna()
    g = df.groupby(df.index.year)
    out = pd.DataFrame({
        "strategy": g["s"].apply(lambda x: float(np.prod(1 + x) - 1)),
        "r0": g["b"].apply(lambda x: float(np.prod(1 + x) - 1)),
        "sessions": g.size(),
    })
    out["excess"] = out["strategy"] - out["r0"]
    return out


def dsr_declared(r: pd.Series, n_trials: int = FAMILY_N) -> dict:
    """DSR with the pre-registered null dispersion var_SR = 1 / (T - 1) (per period)."""
    clean = r.dropna()
    t = len(clean)
    sr_pp = sharpe_ratio(clean, periods_per_year=252) / np.sqrt(252)
    value = deflated_sharpe_ratio(clean, np.array([sr_pp]), periods_per_year=252,
                                  n_trials=n_trials, sr_variance=1.0 / (t - 1))
    return {"dsr": float(value), "sharpe_ann_252": float(sr_pp * np.sqrt(252)), "T": int(t),
            "n_trials": int(n_trials), "sr_variance_per_period": 1.0 / (t - 1)}


def daily_cost(trades: pd.DataFrame) -> pd.Series:
    """Explicit fees + impact + slippage (vs reference close) per execution date, CNY."""
    if trades is None or trades.empty:
        return pd.Series(dtype=float)
    f = trades[pd.to_numeric(trades["filled_quantity"], errors="coerce").abs() > 0].copy()
    q = pd.to_numeric(f["filled_quantity"], errors="coerce").abs()
    direction = np.where(f["side"].astype(str).str.lower() == "buy", 1.0, -1.0)
    slip = (pd.to_numeric(f["avg_price"], errors="coerce") - pd.to_numeric(f["reference_price"], errors="coerce")) * direction * q
    f["_cost"] = pd.to_numeric(f["total_cost"], errors="coerce").fillna(0.0) + slip.fillna(0.0)
    f["trade_date"] = pd.to_datetime(f["trade_date"])
    return f.groupby("trade_date")["_cost"].sum()


def peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


# ---- stages ----------------------------------------------------------------
def _read(path: Path, columns: list[str], date_filter) -> pd.DataFrame:
    import pyarrow.dataset as ds

    return ds.dataset(str(path), format="parquet").to_table(columns=columns, filter=date_filter).to_pandas()


def build_predictions(out: Path, log) -> dict:
    import pyarrow as pa
    import pyarrow.dataset as ds

    t0 = time.time()
    windows, _ = load_windows()
    cal = read_labelled(FU / "dataset.parquet", ["symbol", "trade_date", "forward_return_5d"],
                        filters=[("trade_date", "<=", LAST_CLEAN_EXIT)])
    cal["trade_date"] = pd.to_datetime(cal["trade_date"])
    assert cal["trade_date"].max() <= LAST_CLEAN_EXIT
    sessions = pd.DatetimeIndex(sorted(cal["trade_date"].unique()))
    cal["label_exit"] = label_exits(cal, sessions)
    usable = exclude_blinded_label(cal, "forward_return_5d", stage="e1_econ_test", output_dir=out)
    cal["label_clean"] = cal.index.isin(usable.index[usable["forward_return_5d"].notna()])
    grid = build_grid(sessions)
    signals = grid[(grid.year >= FIRST_TEST_YEAR) & (grid < LAST_CLEAN_EXIT)]
    # The last signal must execute on a session <= LAST_CLEAN_EXIT inside the calendar.
    signals = signals[[sessions.get_loc(d) + 1 < len(sessions) for d in signals]]
    plan = fold_plan(sessions, signals)
    log(f"sessions {len(sessions)} {sessions[0].date()}..{sessions[-1].date()} grid {len(grid)} "
        f"signals {len(signals)} {signals[0].date()}..{signals[-1].date()}")
    if check_window(signals[0], LAST_CLEAN_EXIT, windows) is not None:
        raise RuntimeError("evaluation window intersects a quarantined window")

    gfilter = ds.field("trade_date").isin(pa.array(grid.values.astype("datetime64[ns]")))
    base = _read(FU / "dataset.parquet", ["symbol", "trade_date", "forward_return_5d", *BASE_FEATURES], gfilter)
    alpha = _read(FU / "factors_alpha101.parquet", ["symbol", "trade_date", *ALPHA_FEATURES], gfilter)
    gtja = _read(FU / "factors_gtja191.parquet", ["symbol", "trade_date", *GTJA_FEATURES], gfilter)
    dom = _read(R29 / "dataset.parquet", ["symbol", "trade_date", "eligible_for_training", "entry_feasible"], gfilter)
    log(f"loaded base {base.shape} alpha {alpha.shape} gtja {gtja.shape} r29 {dom.shape} "
        f"{time.time() - t0:.0f}s rss {peak_rss_gib():.1f}GiB")
    for f in (base, alpha, gtja, dom):
        f["trade_date"] = pd.to_datetime(f["trade_date"])
    df = (base.merge(alpha, on=["symbol", "trade_date"], how="left", validate="one_to_one")
          .merge(gtja, on=["symbol", "trade_date"], how="left", validate="one_to_one"))
    del alpha, gtja
    dom["in_train_domain"] = dom["eligible_for_training"].astype(bool) & dom["entry_feasible"].astype(bool)
    df = df.merge(dom[["symbol", "trade_date", "in_train_domain"]], on=["symbol", "trade_date"], how="left")
    df["in_train_domain"] = df["in_train_domain"].fillna(False).astype(bool)
    df = df.merge(cal[["symbol", "trade_date", "label_exit", "label_clean"]], on=["symbol", "trade_date"],
                  how="left", validate="one_to_one")
    df = df.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    assert df["trade_date"].max() <= LAST_CLEAN_EXIT
    missing = [c for c in FEATURES if c not in df.columns]
    assert not missing, missing

    # Train side ranks within the training domain of each date; score side within
    # the full scoring universe of each date (no t+1 information).
    tr_all = df[df["in_train_domain"] & np.isfinite(df["forward_return_5d"])].reset_index(drop=True)
    x_tr_all = xs_rank(tr_all, FEATURES)
    y_rank = tr_all.groupby("trade_date")["forward_return_5d"].rank(method="average")
    y_tr_all = ((y_rank - 0.5) / tr_all.groupby("trade_date")["forward_return_5d"].transform("count") - 0.5).to_numpy()
    sc_all = df[df["trade_date"].isin(signals)].reset_index(drop=True)
    x_sc_all = xs_rank(sc_all, FEATURES)
    log(f"ranked train {x_tr_all.shape} score {x_sc_all.shape} {time.time() - t0:.0f}s rss {peak_rss_gib():.1f}GiB")

    preds, folds = [], []
    for fold in plan:
        m = train_mask(tr_all, fold["train_cutoff"]).to_numpy()
        s = sc_all["trade_date"].isin(fold["test_dates"]).to_numpy()
        tr_dates = tr_all.loc[m, "trade_date"]
        assert tr_dates.max() <= fold["train_cutoff"] < fold["first_signal"]
        assert tr_all.loc[m, "label_exit"].max() <= fold["train_cutoff"]
        p = ridge_fit_predict(x_tr_all[m], y_tr_all[m], x_sc_all[s])
        frame = sc_all.loc[s, ["symbol", "trade_date"]].copy()
        frame["alpha_score"] = p
        frame["fold_year"] = fold["year"]
        preds.append(frame)
        folds.append({"year": fold["year"], "train_start": str(tr_dates.min().date()),
                      "train_end": str(tr_dates.max().date()), "train_cutoff": str(fold["train_cutoff"].date()),
                      "max_train_label_exit": str(tr_all.loc[m, "label_exit"].max().date()),
                      "first_signal": str(fold["first_signal"].date()), "last_signal": str(fold["last_signal"].date()),
                      "n_signals": fold["n_signals"], "train_rows": int(m.sum()), "train_dates": int(tr_dates.nunique()),
                      "score_rows": int(s.sum()), "ridge_alpha": RIDGE_ALPHA_PER_ROW * int(m.sum())})
        log(f"fold {fold['year']}: train {m.sum()} rows {tr_dates.min().date()}..{tr_dates.max().date()} "
            f"cutoff {fold['train_cutoff'].date()} | score {s.sum()} rows {fold['n_signals']} dates")
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(out / "predictions_ridge.parquet", index=False)
    r0 = pred[["symbol", "trade_date"]].copy()
    r0["alpha_score"] = 0.0
    r0.to_parquet(out / "predictions_r0.parquet", index=False)

    # Diagnostic only (not in the rule): OOS rank IC on clean-label rows.
    from quantagent.factors.evaluation import information_coefficient

    diag = pred.merge(sc_all[["symbol", "trade_date", "forward_return_5d", "label_clean", "label_exit"]],
                      on=["symbol", "trade_date"])
    diag = diag[diag["label_clean"].astype(bool) & (diag["label_exit"] <= LAST_CLEAN_EXIT)]
    ic = information_coefficient(diag, "alpha_score", "forward_return_5d", horizon_days=HORIZON)
    meta = {
        "feature_count": len(FEATURES), "feature_list_sha256": feature_list_sha256(),
        "sessions": [str(sessions[0].date()), str(sessions[-1].date()), int(len(sessions))],
        "signals": [str(signals[0].date()), str(signals[-1].date()), int(len(signals))],
        "folds": folds, "prediction_rows": int(len(pred)),
        "oos_rank_ic_diagnostic": {"mean_rank_ic": ic.summary.mean_rank_ic, "rank_icir": ic.summary.rank_icir,
                                   "dates": int(ic.rank_ic_by_date.notna().sum()),
                                   "positive_ratio": ic.summary.positive_ratio,
                                   "note": "weekly non-overlapping signal dates; gross, no costs; diagnostic only"},
        "wall_seconds": round(time.time() - t0, 1), "peak_rss_gib": round(peak_rss_gib(), 2),
    }
    ic.rank_ic_by_date.rename("rank_ic").to_csv(out / "oos_rank_ic_by_date.csv")
    (out / "predictions_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def run_book(name: str, preds: Path, out: Path, *, top_k: int | None, cash: float, log) -> dict:
    import baseline_protocol as bp

    signals = pd.read_parquet(preds, columns=["trade_date"])["trade_date"]
    start = str(pd.Timestamp(signals.min()).date())
    t0 = time.time()
    keep: dict = {}
    res_json = bp.evaluate(str(preds), top_k=top_k, start=start, end=str(LAST_CLEAN_EXIT.date()),
                           slippage_bps=SLIPPAGE_BPS, variants=[VARIANT], panel_path=str(EXEC_PANEL),
                           initial_cash=cash, keep_results=keep,
                           save_backtest_dir=str(out / name))
    res = keep[VARIANT]
    res.nav.rename("nav").to_csv(out / name / "nav_full.csv")
    res.trades.to_parquet(out / name / "trades.parquet", index=False)
    res_json["wall_seconds"] = round(time.time() - t0, 1)
    res_json["peak_rss_gib"] = round(peak_rss_gib(), 2)
    (out / name / "evaluator.json").write_text(json.dumps(res_json, indent=2, default=str), encoding="utf-8")
    log(f"{name}: wall {res_json['wall_seconds']}s rss {res_json['peak_rss_gib']}GiB")
    return res_json


def capacity(preds: Path, out: Path) -> dict:
    """10% of 20-session ADV per pick, reverse-solved for book size (descriptive)."""
    import pyarrow.dataset as ds

    p = pd.read_parquet(preds)
    panel = _read(EXEC_PANEL, ["symbol", "trade_date", "amount"],
                  (ds.field("trade_date") <= LAST_CLEAN_EXIT) & (ds.field("trade_date") >= pd.Timestamp("2018-10-01")))
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["symbol", "trade_date"])
    panel["adv20"] = panel.groupby("symbol")["amount"].transform(lambda x: x.rolling(20, min_periods=10).mean())
    top = (p.sort_values(["trade_date", "alpha_score"], ascending=[True, False])
           .groupby("trade_date").head(TOP_K).merge(panel[["symbol", "trade_date", "adv20"]], on=["symbol", "trade_date"], how="left"))
    per_date = top.groupby("trade_date")["adv20"].agg(lambda x: float(np.nanmin(x)) * 0.10 * TOP_K)
    return {"book_capacity_cny_median": float(per_date.median()), "book_capacity_cny_p10": float(per_date.quantile(0.10)),
            "pick_adv20_median_cny": float(top["adv20"].median()),
            "method": "min over the 50 raw top-score picks of 0.10*ADV20 / (1/50); raw ranking before eligibility filter"}


def verdict(out: Path, meta: dict) -> dict:
    s_nav = pd.read_csv(out / "strategy" / "nav_full.csv", index_col=0, parse_dates=True)["nav"]
    b_nav = pd.read_csv(out / "r0" / "nav_full.csv", index_col=0, parse_dates=True)["nav"]
    s_ev = json.loads((out / "strategy" / "evaluator.json").read_text())
    b_ev = json.loads((out / "r0" / "evaluator.json").read_text())
    if not s_nav.index.equals(b_nav.index):
        raise RuntimeError("strategy and R0 NAV sessions differ")
    r_s, r_0 = daily_returns(s_nav, STRATEGY_CASH), daily_returns(b_nav, R0_CASH)
    boot = excess_cagr_bootstrap(r_s, r_0)
    years = yearly_excess(r_s, r_0)
    full = years.loc[[y for y in FULL_YEARS if y in years.index]]
    dsr_abs, dsr_act = dsr_declared(r_s), dsr_declared(r_s - r_0)
    sv, bv = s_ev["variants"][VARIANT], b_ev["variants"][VARIANT]
    crit_a = boot["ci95"][0] > 0
    crit_b = dsr_abs["dsr"] >= 0.95 and dsr_act["dsr"] >= 0.95
    n_pos = int((full["excess"] > 0).sum())
    crit_c = len(full) == 6 and n_pos >= 4
    # Gross (cost added back) vs net, descriptive.
    costs = {}
    for name, nav, cash in (("strategy", s_nav, STRATEGY_CASH), ("r0", b_nav, R0_CASH)):
        c = daily_cost(pd.read_parquet(out / name / "trades.parquet")).reindex(nav.index).fillna(0.0)
        prev = nav.shift(1).fillna(cash)
        r_net = daily_returns(nav, cash)
        r_gross = r_net + c / prev
        yrs = elapsed_years(nav.index)
        costs[name] = {"net_cagr": cagr(r_net.to_numpy(), yrs), "gross_cagr_cost_added_back": cagr(r_gross.to_numpy(), yrs),
                       "cost_drag_cagr": cagr(r_gross.to_numpy(), yrs) - cagr(r_net.to_numpy(), yrs),
                       "total_cost_cny": float(c.sum()), "mean_daily_cost_over_nav": float((c / prev).mean())}
    result = {
        "experiment": "E1_ECON_C32",
        "window": [str(s_nav.index[0].date()), str(s_nav.index[-1].date())],
        "trust_class": s_ev.get("trust_class"),
        "criteria": {
            "a_excess_cagr_ci_lower_gt_0": {"pass": bool(crit_a), **boot,
                                            "evaluator_ann_strategy": sv["ann"], "evaluator_ann_r0": bv["ann"]},
            "b_dsr_ge_095": {"pass": bool(crit_b), "absolute_net": dsr_abs, "active_vs_r0": dsr_act,
                             "not_binding_at_prereg_n_135": {"absolute_net": dsr_declared(r_s, PREREG_FAMILY_N),
                                                             "active_vs_r0": dsr_declared(r_s - r_0, PREREG_FAMILY_N)}},
            "c_ge4_of_6_years_positive": {"pass": bool(crit_c), "positive_years": n_pos,
                                          "full_years_measured": int(len(full))},
        },
        "verdict": "PASS" if (crit_a and crit_b and crit_c) else "FAIL",
        "yearly": {int(y): {k: (float(v) if k != "sessions" else int(v)) for k, v in row.items()}
                   for y, row in years.iterrows()},
        "strategy": sv, "r0": bv,
        "evaluator_frictionless_all_a_bench_ann": s_ev.get("bench_ann"),
        "gross_vs_net": costs,
        "oos_rank_ic_diagnostic": meta.get("oos_rank_ic_diagnostic"),
        "family_n": FAMILY_N,
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True)
    ap.add_argument("--stage", choices=["predict", "strategy", "r0", "verdict", "all"], default="all")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run_log.txt", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    stages = ["predict", "strategy", "r0", "verdict"] if args.stage == "all" else [args.stage]
    meta_path = out / "predictions_meta.json"
    for stage in stages:
        log(f"stage {stage} start")
        if stage == "predict":
            build_predictions(out, log)
        elif stage == "strategy":
            run_book("strategy", out / "predictions_ridge.parquet", out, top_k=TOP_K, cash=STRATEGY_CASH, log=log)
        elif stage == "r0":
            run_book("r0", out / "predictions_r0.parquet", out, top_k=None, cash=R0_CASH, log=log)
        elif stage == "verdict":
            meta = json.loads(meta_path.read_text())
            result = verdict(out, meta)
            try:
                result["capacity"] = capacity(out / "predictions_ridge.parquet", out)
            except Exception as exc:  # descriptive only; never blocks the verdict
                result["capacity"] = {"error": repr(exc)}
            (out / "verdict.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            log(f"VERDICT {result['verdict']}: " + json.dumps({k: v["pass"] for k, v in result["criteria"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_script(main))
