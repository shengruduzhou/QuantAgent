#!/usr/bin/env python3
"""Score panel sessions with the frozen v8.9 sleeves (blinded forward test, H-028).

The checkpoints get exactly the features they were trained on (schemas read from
the artifacts):

  base px features  return_1d / momentum_{5,20}d / volatility_20d /
                    amount_mean_20d / volume_mean_20d / intraday_return
  alphaXXX          quantagent.factors.alpha181 (computed on a trailing
                    warmup slice so rolling windows are exact)
  gtjaXXX           quantagent.factors.gtja191
  synth_* / llm_*   GA/LLM discovered formulas (configs/v89_factor_definitions.json)
  idx_*             index closes and their 5-day log returns, the same for every
                    stock of a session

The sleeves are blended with the run's ensemble weights into ``composite_score``.

``--validate`` scores the golden window the same way, compares every score with the
one the training run stored, and writes the certificate that daily scoring requires.
It reads no session after the window and no returns. The certificate lists the code,
models, formulas and packages it holds for; ``changed_since`` names those that changed.

An input without any value stops the run. A model scored without one of its inputs
looks normal and is wrong: EXP-029 in July 2026, and again until D-F7 in December.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

PANEL = "runtime/data/v7/silver/market_panel/market_panel.parquet"
RUN_DIR = Path("runtime/reports/v89_closed_loop/retrain_plus7_20260620_0300")
ROOT = Path(__file__).resolve().parents[1]
#: Under version control: the copy among the run reports was lost in a clean-up (D-F7).
DEFINITIONS = ROOT / "configs/v89_factor_definitions.json"
#: Daily closes of the CSI 300 from 2010 on; ``csi300_closes`` adds new sessions.
CSI300 = Path("runtime/data/v7/raw/index/csi300_daily.parquet")
SLEEVES = ("short_5d", "mid_5d_30d", "long_30d_120d")

CERTIFICATE = Path("runtime/reports/h028/forward_fidelity_certificate.json")
#: 64 sessions before every blinded window (EXP-029).
GOLDEN = (pd.Timestamp("2025-06-02"), pd.Timestamp("2025-08-29"))
GOLDEN_SESSIONS = 64
#: Median over the days of the rank correlation with the stored scores, for the blend and each sleeve.
MIN_FIDELITY = 0.99


def _sleeve_features(run_dir: Path) -> dict[str, list[str]]:
    out = {}
    for sl in SLEEVES:
        schema = json.loads((run_dir / sl / "ft" / "ft_transformer_feature_schema.json")
                            .read_text(encoding="utf-8"))
        out[sl] = [str(c) for c in schema["feature_columns"]]
    return out


def _base_features(panel: pd.DataFrame) -> pd.DataFrame:
    data = panel.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    group = data.groupby("symbol", sort=False)
    data["return_1d"] = group["close"].pct_change()
    data["momentum_5d"] = group["close"].pct_change(5)
    data["momentum_20d"] = group["close"].pct_change(20)
    data["volatility_20d"] = data.groupby("symbol")["return_1d"].transform(
        lambda s: s.rolling(20, min_periods=5).std())
    data["amount_mean_20d"] = group["amount"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    data["volume_mean_20d"] = group["volume"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    data["intraday_return"] = data["close"] / data["open"].replace(0, np.nan) - 1.0
    return data


def csi300_closes(through: pd.Timestamp) -> pd.Series:
    """Daily closes up to ``through``; missing sessions come from Sina, the source of the training data."""
    closes = pd.read_parquet(CSI300).set_index("trade_date")["close"]
    if closes.index[-1] >= through:
        return closes
    from quantagent.data.ashare.http import HttpClient
    from quantagent.data.ashare.sources import SinaSource
    answer = HttpClient().get_json(SinaSource.KLINE_URL, params={
        "symbol": "sh000300", "scale": "240", "ma": "no", "datalen": str(SinaSource.MAX_SESSIONS)})
    if not answer.ok:
        raise SystemExit(f"no CSI 300 closes after {closes.index[-1].date()}: {answer.error}")
    served = pd.Series({pd.Timestamp(row["day"]): float(row["close"]) for row in answer.payload}).sort_index()
    known = closes[closes.index >= served.index[0]]
    if known.empty or not served.reindex(known.index).equals(known):
        raise SystemExit("Sina's CSI 300 closes differ from the stored ones or do not reach back to them")
    closes = pd.concat([closes, served[(served.index > closes.index[-1]) & (served.index <= through)]])
    _write(CSI300, lambda path: closes.rename_axis("trade_date").rename("close").reset_index().to_parquet(path, index=False))
    return closes


def build_feature_frame(panel: pd.DataFrame, needed: list[str],
                        target_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute the union feature frame for the target dates (warmup included
    in ``panel``; rows outside target_dates are dropped at the end)."""
    need = set(needed)
    alpha_names = sorted(n for n in need if re.fullmatch(r"alpha\d+", n))
    gtja_names = sorted(n for n in need if n.startswith("gtja"))
    synth_names = sorted(n for n in need if n.startswith(("synth_", "llm_")))
    idx_names = sorted(n for n in need if n.startswith("idx_"))

    feats = _base_features(panel)

    if alpha_names:
        from quantagent.factors.alpha181 import compute_alpha181
        a = compute_alpha181(panel, names=alpha_names, wide=True)
        feats = feats.merge(a, on=["symbol", "trade_date"], how="left")
        print(f"  alpha181: {len(alpha_names)} columns", flush=True)
    if gtja_names:
        from quantagent.factors.gtja191 import compute_gtja191_factors
        g = compute_gtja191_factors(panel, names=gtja_names, wide=True)
        feats = feats.merge(g, on=["symbol", "trade_date"], how="left")
        print(f"  gtja191: {len(gtja_names)} columns", flush=True)
    if synth_names:
        from quantagent.factors.factor_synthesis import compute_synthesized_factors
        s_long = compute_synthesized_factors(panel, DEFINITIONS)
        undefined = sorted(set(synth_names) - set(s_long["factor_name"]))
        if undefined:
            raise SystemExit(f"{DEFINITIONS} does not define {', '.join(undefined)}")
        s_wide = s_long[s_long["factor_name"].isin(synth_names)].pivot(
            index=["symbol", "trade_date"], columns="factor_name", values="factor_value").reset_index()
        feats = feats.merge(s_wide, on=["symbol", "trade_date"], how="left")
        print(f"  synthesized: {len(synth_names)} columns", flush=True)
    if idx_names:
        # Within a session an index value is one number for all stocks. Ranking them by it
        # gives the same constant whatever the number is, so only the one that is passed on
        # without ranking has to be real.
        feats[[c for c in idx_names if c not in _NO_CROSS_SECTIONAL_NORM]] = 0.0
        if "idx_csi300_ret5" in idx_names:
            closes = csi300_closes(target_dates.max())
            lost = pd.DatetimeIndex(panel["trade_date"].unique()).difference(closes.index)
            if len(lost):
                raise SystemExit(f"the CSI 300 has no close for {lost.min().date()}")
            feats["idx_csi300_ret5"] = feats["trade_date"].map(np.log(closes / closes.shift(5)))
        print(f"  idx: {len(idx_names)} columns", flush=True)

    feats = feats[feats["trade_date"].isin(target_dates)]
    return feats[["symbol", "trade_date", *needed]].reset_index(drop=True)


# Must mirror cli/v8_deep.py exactly — the checkpoints were trained on
# per-date rank-transformed features (cross_sectional_norm="rank").
_NO_CROSS_SECTIONAL_NORM = {
    "core_policy_score",
    "core_sentiment_score",
    "flow_north_total",
    "flow_margin_sh",
    "idx_csi300_ret5",
}


def rank_normalize(feats: pd.DataFrame, needed: list[str]) -> pd.DataFrame:
    """Per-date percentile rank centred to [-0.5, 0.5]; NaN -> 0 (median).

    A stock may lack a value; an input that no stock has on a session is an error.
    """
    empty = feats.groupby("trade_date")[needed].count().eq(0)
    if empty.to_numpy().any():
        first = empty.index[empty.any(axis=1)][0]
        raise SystemExit(f"no stock has {', '.join(empty.columns[empty.loc[first]])} on {first.date()}")
    normalize_cols = [c for c in needed if c not in _NO_CROSS_SECTIONAL_NORM]
    passthrough = [c for c in needed if c in _NO_CROSS_SECTIONAL_NORM]
    for c in passthrough:
        feats[c] = pd.to_numeric(feats[c], errors="coerce") \
            .replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32")
    ranked = feats.groupby("trade_date", sort=False)[normalize_cols].rank(pct=True) - 0.5
    for c in normalize_cols:
        feats[c] = ranked[c].fillna(0.0).astype("float32")
    return feats


def score(target: pd.DatetimeIndex, run_dir: Path, *, warmup_days: int, device: str) -> tuple[dict, pd.DataFrame]:
    """The sleeves' scores and their blend for the ``target`` sessions."""
    from quantagent.training.ft_transformer_trainer import predict_ft_transformer_artifact
    from quantagent.training.horizon_models import (
        HorizonClass, HorizonEnsembleWeights, ensemble_horizon_predictions)

    sleeve_feats = _sleeve_features(run_dir)
    union_feats = sorted({c for cols in sleeve_feats.values() for c in cols})
    flags = ["is_st", "is_suspended"]
    panel = pd.read_parquet(
        PANEL, columns=["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", *flags],
        filters=[("trade_date", ">=", target.min() - pd.Timedelta(days=warmup_days)),
                 ("trade_date", "<=", target.max())])
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    active = panel.loc[panel["trade_date"].isin(target) & panel["close"].gt(0), "symbol"].unique()
    panel = panel[panel["symbol"].isin(active)].reset_index(drop=True)
    print(f"universe {len(active)} symbols, panel slice {len(panel)} rows", flush=True)

    feats = build_feature_frame(panel.drop(columns=flags), union_feats, target)

    # Replicate the training population (exec dataset drops st(t)|susp(t)
    # rows; the t+1-flag part of that filter is unknowable at signal time)
    # so the per-date rank cross-section matches what the model saw.
    feats = feats.merge(panel[["symbol", "trade_date", *flags]], on=["symbol", "trade_date"], how="left")
    bad = feats["is_st"].fillna(False).astype(bool) \
        | feats["is_suspended"].fillna(False).astype(bool)
    feats = rank_normalize(feats[~bad].drop(columns=flags), union_feats)
    print(f"feature frame: {feats.shape} (rank-normalized, st/susp dropped)", flush=True)

    sleeves: dict[str, pd.DataFrame] = {}
    for sl in SLEEVES:
        res = predict_ft_transformer_artifact(
            run_dir / sl / "ft", feats[["symbol", "trade_date", *sleeve_feats[sl]]], device=device)
        sleeves[sl] = res.predictions[["symbol", "trade_date", "prediction"]].rename(
            columns={"prediction": "alpha_score"})
        print(f"  {sl}: {len(sleeves[sl])} predictions", flush=True)

    weights = json.loads((run_dir / "ensemble_summary.json").read_text(encoding="utf-8"))["weights"]
    blended = ensemble_horizon_predictions(
        {HorizonClass(k): v for k, v in sleeves.items()},
        weights=HorizonEnsembleWeights(**{
            {"short_5d": "short", "mid_5d_30d": "mid", "long_30d_120d": "long"}[k]: float(v)
            for k, v in weights.items()}))
    return sleeves, blended


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scored_with(run_dir: Path) -> dict[str, str]:
    """The hash of every code, model and formula file behind the scores of this process, and the package versions."""
    code = {Path(module.__file__).resolve() for name, module in list(sys.modules.items())
            if name.partition(".")[0] == "quantagent" and getattr(module, "__file__", None)}
    used = {path.relative_to(ROOT).as_posix(): _sha256(path) for path in code | {Path(__file__).resolve(), DEFINITIONS}}
    models = [run_dir / "ensemble_summary.json", *(p for sl in SLEEVES for p in sorted((run_dir / sl / "ft").iterdir()))]
    used |= {path.as_posix(): _sha256(path) for path in models}
    return dict(sorted(used.items())) | {f"package {name}": version(name) for name in ("numpy", "pandas", "torch")}


def changed_since(certificate: dict) -> list[str]:
    """What is no longer as it was when ``certificate`` was issued; empty while the certificate holds."""
    def now(name: str) -> str | None:
        if name.startswith("package "):
            return version(name.removeprefix("package "))
        path = Path(name) if name.startswith("runtime/") else ROOT / name
        return _sha256(path) if path.is_file() else None
    then = certificate.get("holds_for") or {"no list of what it holds for": ""}
    return [name for name, value in then.items() if now(name) != value]


def daily_agreement(scores: pd.DataFrame, stored: pd.DataFrame, column: str) -> pd.Series:
    """Per session, the rank correlation of the stored scores with ``scores``; a stored name without a score is an error."""
    both = stored.merge(scores, on=["symbol", "trade_date"], how="left", suffixes=("_stored", ""))
    if both[column].isna().any():
        lost = both[both[column].isna()]
        raise SystemExit(f"{column}: {len(lost)} stored scores are not reproduced at all, "
                         f"e.g. {lost['symbol'].iloc[0]} on {lost['trade_date'].iloc[0].date()}")
    return both.groupby("trade_date").apply(
        lambda day: day[column].corr(day[f"{column}_stored"], method="spearman"), include_groups=False)


def validate(run_dir: Path, *, warmup_days: int, device: str) -> dict:
    """Score the golden window and compare it with what the training run stored there."""
    window = [("trade_date", ">=", GOLDEN[0]), ("trade_date", "<=", GOLDEN[1])]
    keys = ["symbol", "trade_date"]
    stored = pd.read_parquet(run_dir / "ensemble_composite.parquet", columns=[*keys, "composite_score"], filters=window)
    sessions = pd.DatetimeIndex(sorted(stored["trade_date"].unique()))
    if len(sessions) != GOLDEN_SESSIONS:
        raise SystemExit(f"the stored scores cover {len(sessions)} sessions of the golden window, not {GOLDEN_SESSIONS}")
    sleeves, blended = score(sessions, run_dir, warmup_days=warmup_days, device=device)

    agreement = {"composite": daily_agreement(blended, stored, "composite_score")}
    for sl in SLEEVES:
        own = pd.read_parquet(run_dir / sl / "predictions.parquet", columns=[*keys, "alpha_score"], filters=window)
        agreement[sl] = daily_agreement(sleeves[sl], own, "alpha_score")
    medians = {name: round(float(days.median()), 5) for name, days in agreement.items()}
    return {
        "computed": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "golden_window": f"{GOLDEN[0].date()}..{GOLDEN[1].date()} ({GOLDEN_SESSIONS} sessions)",
        "threshold": MIN_FIDELITY,
        "passes": all(median >= MIN_FIDELITY for median in medians.values()),
        "daily_median_spearman": medians,
        "daily_min_spearman": {name: round(float(days.min()), 5) for name, days in agreement.items()},
        "run_dir": run_dir.as_posix(),
        "device": device,
        "holds_for": scored_with(run_dir),
    }


def _write(path: Path, save) -> None:
    """``save`` the file under another name first: a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.tmp")
    save(partial)
    os.replace(partial, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--start", default=None,
                    help="first date to score (default: after last forward/base prediction)")
    ap.add_argument("--end", default=None, help="last date to score (default: panel max)")
    ap.add_argument("--warmup-days", type=int, default=420)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--validate", action="store_true",
                    help="compare the golden window with the stored scores and write the certificate")
    ap.add_argument("--certificate", type=Path, default=CERTIFICATE)
    ap.add_argument("--output", type=Path, default=None, help="blended scores; new sessions are added to the file")
    ap.add_argument("--sleeve-scores-output", type=Path, default=None,
                    help="also append per-sleeve raw scores (wide parquet) — "
                         "needed by the frozen candidates S2-S4 (H-029)")
    args = ap.parse_args()

    if args.validate:
        certificate = validate(args.run_dir, warmup_days=args.warmup_days, device=args.device)
        if args.certificate.exists():      # days scored under the old one refer to it by its hash
            shutil.copyfile(args.certificate, args.certificate.with_name(
                f"{args.certificate.stem}_{_sha256(args.certificate)[:16]}.json"))
        _write(args.certificate, lambda path: path.write_text(json.dumps(certificate, indent=2), encoding="utf-8"))
        print(json.dumps({k: v for k, v in certificate.items() if k != "holds_for"}, indent=2))
        return 0 if certificate["passes"] else 3
    if args.output is None:
        ap.error("--output is required")

    last_scored = pd.to_datetime(
        pd.read_parquet(args.run_dir / "ensemble_composite.parquet", columns=["trade_date"])["trade_date"]).max()
    if args.output.exists():
        prev = pd.read_parquet(args.output, columns=["trade_date"])
        if len(prev):
            last_scored = max(last_scored, pd.to_datetime(prev["trade_date"]).max())
    panel_dates = pd.DatetimeIndex(sorted(pd.to_datetime(
        pd.read_parquet(PANEL, columns=["trade_date"])["trade_date"]).unique()))
    lo = pd.Timestamp(args.start) if args.start else last_scored + pd.Timedelta(days=1)
    hi = pd.Timestamp(args.end) if args.end else panel_dates.max()
    target = panel_dates[(panel_dates >= lo) & (panel_dates <= hi)]
    if len(target) == 0:
        print("nothing to score (panel has no new dates) — refresh the panel first")
        return 0
    print(f"scoring {len(target)} dates: {target.min().date()}..{target.max().date()}", flush=True)
    sleeves, blended = score(target, args.run_dir, warmup_days=args.warmup_days, device=args.device)

    if args.sleeve_scores_output:
        wide = None
        for sl in SLEEVES:
            p = sleeves[sl].rename(columns={"alpha_score": f"score_{sl}"})
            wide = p if wide is None else wide.merge(p, on=["symbol", "trade_date"], how="outer")
        sp_path = args.sleeve_scores_output
        if sp_path.exists():
            prev = pd.read_parquet(sp_path)
            prev["trade_date"] = pd.to_datetime(prev["trade_date"])
            wide = pd.concat([prev[~prev["trade_date"].isin(wide["trade_date"].unique())], wide],
                             ignore_index=True)
        _write(sp_path, lambda path: wide.to_parquet(path, index=False))
        print(f"sleeve scores -> {sp_path} ({len(wide)} rows total)", flush=True)

    if args.output.exists():
        prev = pd.read_parquet(args.output)
        prev["trade_date"] = pd.to_datetime(prev["trade_date"])
        blended = pd.concat([prev, blended], ignore_index=True).drop_duplicates(
            ["trade_date", "symbol"], keep="last")
    _write(args.output, lambda path: blended.to_parquet(path, index=False))
    print(f"wrote {args.output} ({len(blended)} rows, "
          f"max date {pd.to_datetime(blended['trade_date']).max().date()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
