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

``--validate`` scores the golden window the same way and writes the certificate that daily
scoring requires: every input and every score has to agree with the one that training used
or stored. It reads no session after the window and no returns. The certificate lists the
code, packages and frozen files it holds for; ``changed_since`` names those that changed.

The models, formulas and stored scores are frozen: ``configs/fresh_scoring_inputs.json`` has
their hashes and the owner's decision to score with them. Scores made with other inputs are
never added to: the whole window is scored again (``fresh_blind_daily.py --rescore``).

A lost input stops the run. A model scored without one of its inputs looks normal and is
wrong: EXP-029 in July 2026, and again until D-F7 in December.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PANEL = "runtime/data/v7/silver/market_panel/market_panel.parquet"
RUN_DIR = Path("runtime/reports/v89_closed_loop/retrain_plus7_20260620_0300")
ROOT = Path(__file__).resolve().parents[1]
#: Under version control: the copy among the run reports was lost in a clean-up (D-F7).
DEFINITIONS = ROOT / "configs/v89_factor_definitions.json"
FROZEN = ROOT / "configs/fresh_scoring_inputs.json"
#: Daily closes of the CSI 300. ``csi300_closes`` writes and extends the file.
CSI300 = Path("runtime/data/v7/raw/index/csi300_daily.parquet")
SLEEVES = ("short_5d", "mid_5d_30d", "long_30d_120d")

CERTIFICATE = Path("runtime/reports/h028/forward_fidelity_certificate.json")
#: The scores of the blinded test; nothing is written here without the owner's decision.
BLINDED = Path("runtime/paper/fresh_blind")
#: What the checkpoints were trained on.
TRAINING_DATA = Path("runtime/data/v7/gold/training_dataset/training_dataset_alpha181_exec_v89_plus7clean.parquet")
#: 64 sessions before every blinded window (EXP-029).
GOLDEN = (pd.Timestamp("2025-06-02"), pd.Timestamp("2025-08-29"))
GOLDEN_SESSIONS = 64
#: Median over the days of the rank correlation with the stored scores, for the blend and each sleeve.
MIN_FIDELITY = 0.99
#: The same for each input. The lowest is alpha045 with 0.959: vectorised after the training (EXP-029).
MIN_INPUT_AGREEMENT = 0.95
#: The lowest share, over the sessions, of an input's training values for which the scorer must find a value too.
MIN_INPUT_FOUND = 0.95
#: Share of a session's stocks that must have an input. A lost input has none. The lowest honest shares in the
#: training data are 0.36 (alpha026 and gtja005 on 2024-10-10, undefined for most stocks after a rally) and 0.20
#: (alpha094 in the first days it exists, 2020-12-29).
MIN_INPUT_SHARE = 0.1

STARTED = time.time()


def _sleeve_features(run_dir: Path) -> dict[str, list[str]]:
    out = {}
    for sl in SLEEVES:
        schema = json.loads((run_dir / sl / "ft" / "ft_transformer_feature_schema.json")
                            .read_text(encoding="utf-8"))
        out[sl] = [str(c) for c in schema["feature_columns"]]
    return out


def all_inputs(run_dir: Path) -> list[str]:
    return sorted({c for columns in _sleeve_features(run_dir).values() for c in columns})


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


def _sina_csi300() -> pd.DataFrame:
    """The CSI 300 closes that Sina serves, about the last four years; the training data hold the same ones."""
    from quantagent.data.ashare.http import HttpClient
    from quantagent.data.ashare.sources import SinaSource
    answer = HttpClient().get_json(SinaSource.KLINE_URL, params={
        "symbol": "sh000300", "scale": "240", "ma": "no", "datalen": str(SinaSource.MAX_SESSIONS)})
    if not answer.ok:
        raise SystemExit(f"scoring input missing: Sina did not serve the CSI 300 closes ({answer.error})")
    try:
        served = pd.DataFrame({"trade_date": pd.to_datetime([row["day"] for row in answer.payload]),
                               "close": [float(row["close"] or "nan") for row in answer.payload]})
        if served.empty or served["trade_date"].duplicated().any():
            raise ValueError(f"{len(served)} rows, {served['trade_date'].nunique()} sessions")
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"scoring input missing: Sina's answer for the CSI 300 is not readable ({exc!r})") from exc
    served = served[np.isfinite(served["close"]) & served["close"].gt(0)]
    return served.assign(source="sina", source_endpoint=SinaSource.KLINE_URL, retrieved_at=answer.retrieved_at,
                         available_at=served["trade_date"] + pd.Timedelta(hours=15), quality_status="OK")


def csi300_closes(sessions: pd.DatetimeIndex, *, allow_network: bool) -> pd.Series:
    """The daily closes of the CSI 300 by session: every one of ``sessions``, and what else is stored.

    One that is not stored comes from Sina. An answer that contradicts a stored close, or still
    lacks one of the sessions, changes nothing.
    """
    stored = pd.read_parquet(CSI300) if CSI300.exists() else None
    lost = sessions if stored is None else sessions.difference(pd.DatetimeIndex(stored["trade_date"]))
    if len(lost):
        if not allow_network:
            raise SystemExit(f"scoring input missing: no stored CSI 300 close for {lost[0].date()}; --allow-network fetches it")
        rows = _sina_csi300()
        rows = rows[rows["trade_date"] <= sessions[-1]]
        if stored is not None:
            both = stored.merge(rows, on="trade_date", suffixes=("", "_served"))
            if both.empty or both["close"].ne(both["close_served"]).any():
                raise SystemExit("scoring input refused: Sina's CSI 300 closes differ from the stored ones or do not reach back to them")
            rows = pd.concat([stored, rows[~rows["trade_date"].isin(stored["trade_date"])]])
        lost = sessions.difference(pd.DatetimeIndex(rows["trade_date"]))
        if len(lost):
            raise SystemExit(f"scoring input missing: Sina has no CSI 300 close for {lost[0].date()}")
        stored = rows.sort_values("trade_date", ignore_index=True)
        _write(CSI300, lambda path: stored.to_parquet(path, index=False))
    return stored.set_index("trade_date")["close"]


def build_feature_frame(panel: pd.DataFrame, needed: list[str], target_dates: pd.DatetimeIndex,
                        *, allow_network: bool = False) -> pd.DataFrame:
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
        # the frozen models were trained with the close where the turnover is missing
        a = compute_alpha181(panel, names=alpha_names, wide=True, close_for_missing_average_price=True)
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
            raise SystemExit(f"scoring input missing: {DEFINITIONS} does not define {', '.join(undefined)}")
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
            closes = csi300_closes(pd.DatetimeIndex(panel["trade_date"].unique()).sort_values(), allow_network=allow_network)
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

    A stock may lack a value; an input that nearly every stock of a session lacks is an error.
    """
    share = feats[needed].apply(np.isfinite).groupby(feats["trade_date"]).mean()
    if (few := share < MIN_INPUT_SHARE).to_numpy().any():
        day = few.index[few.any(axis=1)][0]
        raise SystemExit(f"scoring input missing: on {day.date()} fewer than {MIN_INPUT_SHARE:.0%} of the stocks have "
                         f"{', '.join(few.columns[few.loc[day]])}")
    normalize_cols = [c for c in needed if c not in _NO_CROSS_SECTIONAL_NORM]
    passthrough = [c for c in needed if c in _NO_CROSS_SECTIONAL_NORM]
    for c in passthrough:
        feats[c] = pd.to_numeric(feats[c], errors="coerce") \
            .replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32")
    ranked = feats.groupby("trade_date", sort=False)[normalize_cols].rank(pct=True) - 0.5
    for c in normalize_cols:
        feats[c] = ranked[c].fillna(0.0).astype("float32")
    return feats


def features(target: pd.DatetimeIndex, inputs: list[str], *, warmup_days: int, allow_network: bool) -> pd.DataFrame:
    """The ``inputs`` of every stock that can be bought in the ``target`` sessions, as computed (not ranked)."""
    flags = ["is_st", "is_suspended"]
    panel = pd.read_parquet(
        PANEL, columns=["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", *flags],
        filters=[("trade_date", ">=", target.min() - pd.Timedelta(days=warmup_days)),
                 ("trade_date", "<=", target.max())])
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    active = panel.loc[panel["trade_date"].isin(target) & panel["close"].gt(0), "symbol"].unique()
    panel = panel[panel["symbol"].isin(active)].reset_index(drop=True)
    print(f"universe {len(active)} symbols, panel slice {len(panel)} rows", flush=True)

    feats = build_feature_frame(panel.drop(columns=flags), inputs, target, allow_network=allow_network)

    # Replicate the training population (exec dataset drops st(t)|susp(t)
    # rows; the t+1-flag part of that filter is unknowable at signal time)
    # so the per-date rank cross-section matches what the model saw.
    feats = feats.merge(panel[["symbol", "trade_date", *flags]], on=["symbol", "trade_date"], how="left")
    bad = feats["is_st"].fillna(False).astype(bool) \
        | feats["is_suspended"].fillna(False).astype(bool)
    return feats[~bad].drop(columns=flags).reset_index(drop=True)


def predict(feats: pd.DataFrame, run_dir: Path, *, device: str) -> tuple[dict, pd.DataFrame]:
    """The sleeves' scores and their blend for the rows of ``feats``."""
    from quantagent.training.ft_transformer_trainer import predict_ft_transformer_artifact
    from quantagent.training.horizon_models import (
        HorizonClass, HorizonEnsembleWeights, ensemble_horizon_predictions)

    sleeve_feats = _sleeve_features(run_dir)
    feats = rank_normalize(feats.copy(), all_inputs(run_dir))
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


def _installed(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


def frozen_inputs() -> dict[str, str | bool]:
    """Whether the owner has decided to score with the frozen files (``enabled``), and one short ``id`` for all of them.

    A changed file stops."""
    record = json.loads(FROZEN.read_text(encoding="utf-8"))
    for name, registered in record["sha256"].items():
        path = Path(name) if name.startswith("runtime/") else ROOT / name
        found = _sha256(path) if path.is_file() else "missing"
        if found != registered:
            raise SystemExit(f"scoring input changed: {name} is {found[:16]}, {FROZEN.name} says {registered[:16]}")
    everything = json.dumps(record["sha256"], sort_keys=True).encode()
    return {"id": hashlib.sha256(everything).hexdigest()[:16],
            "enabled": record["enabled"] is True and bool(record["decision"])}


def scored_with() -> dict[str, str]:
    """The hash of every code file of this process, the package versions and the frozen inputs."""
    code = {Path(module.__file__).resolve() for name, module in list(sys.modules.items())
            if name.partition(".")[0] == "quantagent" and getattr(module, "__file__", None)} | {Path(__file__).resolve()}
    if changed := [path.name for path in code if path.stat().st_mtime > STARTED]:
        raise SystemExit(f"{changed} changed while the check was running; run it again")
    return (dict(sorted((path.relative_to(ROOT).as_posix(), _sha256(path)) for path in code))
            | {f"package {name}": _installed(name) for name in ("numpy", "pandas", "torch")}
            | {"frozen inputs": frozen_inputs()["id"]})


def changed_since(certificate: dict) -> list[str]:
    """What is no longer as it was when ``certificate`` was issued; empty while the certificate holds."""
    def now(name: str) -> str | None:
        if name == "frozen inputs":
            return frozen_inputs()["id"]
        if name.startswith("package "):
            return _installed(name.removeprefix("package "))
        return _sha256(ROOT / name) if (ROOT / name).is_file() else None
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


def input_agreement(feats: pd.DataFrame, stored: pd.DataFrame, inputs: list[str]) -> pd.DataFrame:
    """Per input, how the values of the scorer compare with those of the training.

    ``agreement`` is the median over the sessions of their rank correlation; for an input that is one number
    for all stocks, the share of stocks for which it is the same number. A correlation leaves out the stocks
    without a value, so ``found`` is the share of the training values that have one, in the worst session.
    """
    both = stored.merge(feats, on=["symbol", "trade_date"], how="left", suffixes=("_stored", ""))
    days = [day for _, day in both.groupby("trade_date")]
    def of(day: pd.DataFrame, name: str) -> tuple[float, float]:
        mine, training = day[name], day[f"{name}_stored"]
        found = np.isfinite(mine[np.isfinite(training)]).mean()
        if name.startswith("idx_"):
            return float(((mine - training).abs() < 1e-9).mean()), found
        return mine.corr(training, method="spearman"), found
    rows = {name: np.array([of(day, name) for day in days]) for name in inputs}
    return pd.DataFrame({name: (np.median(row[:, 0]), row[:, 1].min()) for name, row in rows.items()},
                        index=["agreement", "found"]).T.sort_values("agreement")


def validate(run_dir: Path, *, warmup_days: int, device: str, allow_network: bool) -> dict:
    """Score the golden window and compare inputs and scores with what the training used and stored."""
    window = [("trade_date", ">=", GOLDEN[0]), ("trade_date", "<=", GOLDEN[1])]
    keys = ["symbol", "trade_date"]
    stored = pd.read_parquet(run_dir / "ensemble_composite.parquet", columns=[*keys, "composite_score"], filters=window)
    sessions = pd.DatetimeIndex(sorted(stored["trade_date"].unique()))
    if len(sessions) != GOLDEN_SESSIONS:
        raise SystemExit(f"the stored scores cover {len(sessions)} sessions of the golden window, not {GOLDEN_SESSIONS}")
    feats = features(sessions, all_inputs(run_dir), warmup_days=warmup_days, allow_network=allow_network)
    # the other index inputs are the same for every stock and are ranked: no number in them can matter
    inputs = [c for c in all_inputs(run_dir) if not c.startswith("idx_") or c in _NO_CROSS_SECTIONAL_NORM]
    by_input = input_agreement(feats, pd.read_parquet(TRAINING_DATA, columns=[*keys, *inputs], filters=window), inputs)
    sleeves, blended = predict(feats, run_dir, device=device)

    agreement = {"composite": daily_agreement(blended, stored, "composite_score")}
    for sl in SLEEVES:
        own = pd.read_parquet(run_dir / sl / "predictions.parquet", columns=[*keys, "alpha_score"], filters=window)
        agreement[sl] = daily_agreement(sleeves[sl], own, "alpha_score")
    medians = {name: round(float(days.median()), 5) for name, days in agreement.items()}
    def lowest(values: pd.Series, limit: float) -> dict:
        values = values.sort_values()
        return {name: None if np.isnan(value) else round(value, 5) for name, value in values.items()
                if not value >= limit or name in values.index[:5]}
    return {
        "computed": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "golden_window": f"{GOLDEN[0].date()}..{GOLDEN[1].date()} ({GOLDEN_SESSIONS} sessions)",
        "threshold": MIN_FIDELITY,
        "passes": (all(median >= MIN_FIDELITY for median in medians.values())
                   and bool((by_input["agreement"] >= MIN_INPUT_AGREEMENT).all())
                   and bool((by_input["found"] >= MIN_INPUT_FOUND).all())),
        "daily_median_spearman": medians,
        "daily_min_spearman": {name: round(float(days.min()), 5) for name, days in agreement.items()},
        "input_threshold": MIN_INPUT_AGREEMENT,
        "inputs_compared": len(inputs),
        "lowest_inputs": lowest(by_input["agreement"], MIN_INPUT_AGREEMENT),
        "found_threshold": MIN_INPUT_FOUND,
        "least_found_inputs": lowest(by_input["found"], MIN_INPUT_FOUND),
        # for the record: another value means other prices or index closes in the window, or other code
        "golden_inputs": hashlib.sha256(pd.util.hash_pandas_object(feats, index=False).to_numpy().tobytes()).hexdigest()[:16],
        "run_dir": run_dir.as_posix(),
        "device": device,
        "holds_for": scored_with(),
    }


def inputs_of(path: Path) -> str | None:
    """The ``frozen_inputs`` id of the scores in ``path``; None without a file."""
    if not path.exists():
        return None
    try:
        if "inputs" not in pq.read_schema(path).names:
            return "not recorded"
        return "+".join(sorted(pd.read_parquet(path, columns=["inputs"])["inputs"].unique()))
    except (pa.ArrowException, OSError):
        return "unreadable"


def add_scores(path: Path, scores: pd.DataFrame, inputs: str) -> None:
    """Add ``scores`` to those in ``path``; a session that is there already is replaced."""
    scores = scores.assign(trade_date=pd.to_datetime(scores["trade_date"]), inputs=inputs)
    if path.exists():
        before = pd.read_parquet(path)
        scores = pd.concat([before[~before["trade_date"].isin(scores["trade_date"].unique())], scores], ignore_index=True)
    _write(path, lambda partial: scores.to_parquet(partial, index=False))
    print(f"wrote {path} ({len(scores)} rows, max date {scores['trade_date'].max().date()})", flush=True)


def _write(path: Path, save) -> None:
    """``save`` the file under another name first: a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.tmp")
    save(partial)
    os.replace(partial, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default=None,
                    help="first date to score (default: after last forward/base prediction)")
    ap.add_argument("--end", default=None, help="last date to score (default: panel max)")
    ap.add_argument("--warmup-days", type=int, default=420)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allow-network", action="store_true", help="fetch CSI 300 closes that are not stored yet")
    ap.add_argument("--validate", action="store_true",
                    help="compare the golden window with the stored inputs and scores and write the certificate")
    ap.add_argument("--certificate", type=Path, default=CERTIFICATE)
    ap.add_argument("--output", type=Path, default=None, help="blended scores; new sessions are added to the file")
    ap.add_argument("--sleeve-scores-output", type=Path, default=None,
                    help="also append per-sleeve raw scores (wide parquet) — "
                         "needed by the frozen candidates S2-S4 (H-029)")
    args = ap.parse_args()
    frozen = frozen_inputs()
    inputs = frozen["id"]
    how = {"warmup_days": args.warmup_days, "allow_network": args.allow_network}

    if args.validate:
        certificate = validate(RUN_DIR, device=args.device, **how)
        if args.certificate.exists():      # days scored under the old one refer to it by its hash
            shutil.copyfile(args.certificate, args.certificate.with_name(
                f"{args.certificate.stem}_{_sha256(args.certificate)[:16]}.json"))
        _write(args.certificate, lambda path: path.write_text(json.dumps(certificate, indent=2), encoding="utf-8"))
        print(json.dumps({k: v for k, v in certificate.items() if k != "holds_for"}, indent=2))
        return 0 if certificate["passes"] else 3
    if args.output is None:
        ap.error("--output is required")
    for path in filter(None, (args.output, args.sleeve_scores_output)):
        if not frozen["enabled"] and path.resolve().is_relative_to(BLINDED.resolve()):
            raise SystemExit(f"scoring input not decided: {FROZEN.name} has no decision of the project owner (D-F7)")
        if inputs_of(path) not in (None, inputs):
            raise SystemExit(f"scoring input changed: {path} was made with {inputs_of(path)}, now it is {inputs}; scores of "
                             "two kinds are never mixed, so the whole window is scored again: fresh_blind_daily.py --rescore")

    last_scored = pd.to_datetime(
        pd.read_parquet(RUN_DIR / "ensemble_composite.parquet", columns=["trade_date"])["trade_date"]).max()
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
    sleeves, blended = predict(features(target, all_inputs(RUN_DIR), **how), RUN_DIR, device=args.device)

    if args.sleeve_scores_output:
        wide = None
        for sl in SLEEVES:
            p = sleeves[sl].rename(columns={"alpha_score": f"score_{sl}"})
            wide = p if wide is None else wide.merge(p, on=["symbol", "trade_date"], how="outer")
        add_scores(args.sleeve_scores_output, wide, inputs)
    add_scores(args.output, blended, inputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
