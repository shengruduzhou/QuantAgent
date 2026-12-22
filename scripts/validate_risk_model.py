#!/usr/bin/env python3
"""Pre-registered out-of-sample validation of the factor risk model (ENG_RISK33).

Re-estimates the model and the single-index baseline from the raw inputs, checks that the
model equals the stored artifact (to 1e-5), scores every test portfolio, applies gates
G1-G5 (and, for C2, the paired comparison with C1) and, with ``--stamp``, records the verdict
in the artifact manifest. Stamping needs a committed working tree.

  AI_quant_venv/bin/python3 scripts/validate_risk_model.py --artifact <dir> --report <dir> --stamp
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.risk import factor_validation as val  # noqa: E402
from quantagent.risk.factor_estimation import HORIZONS, all_exposures, estimate  # noqa: E402
from quantagent.risk.factor_inputs import load_inputs, read_industries  # noqa: E402
from quantagent.risk.factor_risk_model import FactorRiskModel, stamp_acceptance  # noqa: E402

START = "2018-01-02"
BIAS_BAND = {1: 0.10, 5: 0.12, 20: 0.20}
MV_BAND = {1: 0.20, 5: 0.20, 20: 0.25}
STYLE_BAND, STYLE_SHARE, MV_VOL_LIMIT = 0.15, 0.80, 1.05
STRESS = {"2018": ("2018-01-02", "2018-12-28", 1.25), "2020": ("2020-01-20", "2020-04-30", 1.40),
          "2024": ("2024-01-02", "2024-02-29", 1.50)}
EXTENSION_STRESS = {"2015": ("2015-06-15", "2016-02-29", None)}
STRESS_FAMILIES = ("RND", "STYLE_LO", "EW", "CW", "ACT")
BOOTSTRAP_SEEDS, START_PHASES = 100, 5
STATE: dict = {}


def _score(task: tuple[int, bool, int]) -> val.HorizonScores:
    horizon, locked, phase = task
    return val.score_horizon(STATE["inputs"], STATE["builder"], STATE["model"], STATE["single"],
                             horizon, STATE["start"], include_locked=locked,
                             optimise=not locked and phase == 0, progress=True, phase=phase,
                             peer=STATE["peer"])


def _seed_bounds(task: tuple[int, int]) -> tuple[int, dict[str, float]]:
    horizon, seed = task
    return horizon, val.upper_bounds(STATE["pooled"][horizon], block_floor(horizon), seed)


def block_floor(horizon: int) -> int:
    return 5 if horizon == 1 else 1


def pooled_loss(s: val.HorizonScores, baseline: str, keep: np.ndarray | None = None) -> np.ndarray:
    """Per date: QLIKE of the model minus the baseline, equal weight on the six families."""
    keep = np.ones(len(s.dates), dtype=bool) if keep is None else keep
    d = val.qlike(s.realised[keep], s.variance["MODEL"][keep]) - val.qlike(
        s.realised[keep], s.variance[baseline][keep])
    return np.mean([d[:, s.columns(f)].mean(axis=1) for f in val.FAMILIES], axis=0)


def summarise(s: val.HorizonScores, boot: val.DateBootstrap, keep: np.ndarray | None = None) -> dict:
    """Bias, QLIKE difference and variance R2 per family for the selected dates."""
    keep = np.ones(len(s.dates), dtype=bool) if keep is None else keep
    block = block_floor(s.horizon)
    r = s.realised[keep]
    v = {m: x[keep] for m, x in s.variance.items()}
    loss = {m: val.qlike(r, v[m]) for m in v}
    out: dict = {"horizon": s.horizon, "dates": int(keep.sum()), "families": {}}
    pooled = {b: [] for b in v if b != "MODEL"}
    for family in val.FAMILIES:
        cols = s.columns(family)
        entry: dict = {}
        for m in v:
            z = r[:, cols] / np.sqrt(v[m][:, cols])
            each = val.bias(z)
            entry[m] = {"bias": float(each.mean()), "bias_ci": boot.interval(
                z, lambda a: float(val.bias(a).mean()), block, (z ** 2).mean(axis=1)),
                "bias_clipped": float(val.bias(np.clip(z, -3, 3)).mean()),
                "bias_min": float(each.min()), "bias_max": float(each.max()),
                "kurtosis": float(((z - z.mean(0)) ** 4).mean(0).mean() / (z.var(0) ** 2).mean()),
                "each": {s.labels[c][1]: float(b) for c, b in zip(cols, each)}
                if family.startswith("STYLE") else None}
        for b in pooled:
            d = (loss["MODEL"] - loss[b])[:, cols].mean(axis=1)
            pooled[b].append(d)
            e2 = r[:, cols] ** 2
            entry[f"qlike_vs_{b}"] = {"mean": float(d.mean()), "ci": boot.interval(d, np.mean, block)}
            entry[f"variance_r2_vs_{b}"] = float(
                1 - ((e2 - v["MODEL"][:, cols]) ** 2).sum() / ((e2 - v[b][:, cols]) ** 2).sum())
        out["families"][family] = entry
    for b, series in pooled.items():
        d = np.mean(series, axis=0)
        out[f"qlike_vs_{b}"] = {"mean": float(d.mean()), "ci": boot.interval(d, np.mean, block)}
    return out


def optimised(s: val.HorizonScores, boot: val.DateBootstrap) -> dict:
    block = block_floor(s.horizon)
    out: dict = {}
    for key, r in s.mv_realised.items():
        z = r / np.sqrt(s.mv_variance[key])
        out[key] = {"bias": float(z.std(ddof=1)), "annual_vol": float(
            r.std(ddof=1) * np.sqrt(252 / s.horizon)),
            "bias_ci": boot.interval(z, lambda a: float(a.std(ddof=1)), block, z ** 2)}
    for kind in ("LO", "LS"):               # amendment A5: is the matrix better than own history?
        r = s.mv_realised[f"{kind}:MODEL"]
        d = val.qlike(r, s.mv_variance[f"{kind}:MODEL"]) - val.qlike(r, s.mv_variance[f"{kind}:MODEL|HS"])
        out[f"{kind}:qlike_vs_HS"] = {"mean": float(d.mean()), "ci": boot.interval(d, np.mean, block)}
    for kind in ("LO", "LS"):
        for b in ("SI", "LW"):
            pair = np.column_stack([s.mv_realised[f"{kind}:MODEL"], s.mv_realised[f"{kind}:{b}"]])

            def ratio(a: np.ndarray) -> float:
                return float(a[:, 0].std(ddof=1) / a[:, 1].std(ddof=1))
            out[f"{kind}:vol_ratio_{b}"] = {"ratio": ratio(pair), "ci": boot.interval(
                pair, ratio, block, (pair ** 2).mean(axis=1))}
    return out


def window(s: val.HorizonScores, start: str, end: str) -> np.ndarray:
    return np.asarray((s.dates >= start) & (s.dates <= end))


def gates(main: dict, mv: dict, r2: dict, stress: dict) -> dict:
    """Section 8 of the pre-registration, one entry per elementary check."""
    checks: dict[str, dict[str, bool]] = {g: {} for g in ("G1", "G2", "G3", "G4", "G5")}
    for h in HORIZONS:
        fam = main[h]["families"]
        for family in val.FAMILIES:
            checks["G1"][f"h{h} {family}"] = abs(fam[family]["MODEL"]["bias"] - 1) <= BIAS_BAND[h]
        for b in ("SI", "LW"):
            pooled = main[h][f"qlike_vs_{b}"]
            checks["G2"][f"h{h} vs {b}"] = pooled["ci"][1] < 0 if h < 20 else pooled["mean"] <= 0
            if h < 20:
                worse = [f for f in val.FAMILIES if fam[f][f"qlike_vs_{b}"]["ci"][0] > 0]
                checks["G2"][f"h{h} no family worse than {b}"] = not worse
        if h < 20:
            for family in ("STYLE_LO", "STYLE_LS"):
                each = np.array(list(fam[family]["MODEL"]["each"].values()))
                checks["G1"][f"h{h} {family} individually"] = (
                    np.mean(np.abs(each - 1) <= STYLE_BAND) >= STYLE_SHARE)
        checks["G4"][f"h{h} MV bias"] = abs(mv[h]["LO:MODEL"]["bias"] - 1) <= MV_BAND[h]
    for b in ("SI", "LW"):
        checks["G4"][f"h1 MV vol vs {b}"] = mv[1][f"LO:vol_ratio_{b}"]["ci"][1] <= MV_VOL_LIMIT
    checks["G3"]["cv R2"] = r2["difference_ci"][0] > 0
    for name, (_, _, limit) in STRESS.items():
        for family in STRESS_FAMILIES:
            checks["G5"][f"{name} {family}"] = (
                stress[name]["families"][family]["MODEL"]["bias"] <= limit)
        for b in ("SI", "LW"):
            checks["G5"][f"{name} vs {b}"] = not stress[name][f"qlike_vs_{b}"]["ci"][0] > 0
    plain = {g: {k: bool(v) for k, v in c.items()} for g, c in checks.items()}
    return {"checks": plain, "gates": {g: all(c.values()) for g, c in plain.items()},
            "passed": all(all(c.values()) for c in plain.values())}


def acceptance(checks: dict, main: dict, seed_bounds: dict, configuration: str) -> dict:
    """Section 9 with amendment A6: C2 also needs stable G2 bounds and a paired win over C1."""
    out = {"checks": checks["checks"], "gates": dict(checks["gates"])}
    if configuration not in ("C1", "C2"):
        raise ValueError(f"no registered acceptance rule for configuration {configuration!r}")
    if configuration == "C2":
        g2 = {f"h{h} vs {b} (median of {BOOTSTRAP_SEEDS} seeds)": bool(seed_bounds[h][b]["median"] < 0)
              for h in (1, 5) for b in ("SI", "LW")}
        out["checks"] = {**out["checks"], "G2": {**out["checks"]["G2"], **g2}}
        out["gates"]["G2"] = all(out["checks"]["G2"].values())
        versus = {f"h{h}": bool(main[h][f"qlike_vs_{val.PEER}"]["ci"][1] < 0) for h in (1, 5)}
        out["checks"]["BETTER_THAN_C1"] = versus
        out["gates"]["BETTER_THAN_C1"] = all(versus.values())
    out["passed"] = all(out["gates"].values())
    return out


def save_scores(target: Path, s: val.HorizonScores) -> None:
    """Every per-date number a gate rests on: test portfolios, minimum variance, membership hash."""
    columns = ["|".join(label) for label in s.labels]
    pd.concat({"realised": pd.DataFrame(s.realised, s.dates, columns),
               **{m: pd.DataFrame(x, s.dates, columns) for m, x in s.variance.items()}},
              axis=1).to_pickle(target / f"scores_h{s.horizon}.pkl")
    pd.DataFrame({
        "trade_date": s.dates, "portfolio_sha256": s.extra["portfolio_sha256"],
        **{f"realised|{k}": x for k, x in s.mv_realised.items()},
        **{f"variance|{k}": x for k, x in s.mv_variance.items()},
    }).to_parquet(target / f"minimum_variance_h{s.horizon}.parquet", index=False)


def tree_state() -> tuple[str, bool]:
    """HEAD and whether the working tree differs from it."""
    def git(*command: str) -> str:
        return subprocess.run(["git", *command], cwd=REPO, capture_output=True, text=True, check=True).stdout
    return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain").strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--extension", action="store_true",
                        help="uncertified 2012-2016 panel: diagnostics only, no gates")
    parser.add_argument("--stamp", action="store_true")
    args = parser.parse_args()
    if args.extension and args.stamp:
        parser.error("the extension run is a diagnostic and cannot stamp a verdict")
    commit, dirty = tree_state()
    if args.stamp and dirty:
        parser.error("refusing to stamp a verdict from an uncommitted working tree")
    if args.report.exists():
        parser.error(f"{args.report} exists")
    started = time.monotonic()
    stored = FactorRiskModel.load(args.artifact, allow_unaccepted=True)
    source = stored.manifest["extra"]["input_sha256"]
    for path, digest in source.items():
        if hash_file(path) != digest:
            raise SystemExit(f"{path} changed since the artifact was built")
    panel, shares, master, *industry = stored.manifest["raw_paths"]
    inputs = load_inputs(panel, shares, master, end=stored.manifest["end_date"])
    builder, daily = all_exposures(inputs)
    configuration = stored.manifest["extra"]["configuration"]
    if bool(industry) != (configuration == "C2"):
        raise SystemExit(f"{args.artifact}: configuration {configuration} does not match its inputs")
    model = estimate(inputs, builder, daily,
                     **(read_industries(industry[0], inputs.dates, inputs.symbols) if industry else {}))
    peer = estimate(inputs, builder, daily) if industry else None
    single = estimate(inputs, builder, daily, name="single_index")
    for name, a, b in (("exposures", model.exposures, stored._x), ("covariance", model.factor_cov, stored._f),
                       ("specific", model.specific_vol, stored._s)):
        # BLAS thread count changes the last digits, so exact equality is only expected per setting.
        if not np.allclose(a, b, rtol=1e-5, atol=1e-12, equal_nan=True):
            raise SystemExit(f"artifact {name} differs from a fresh estimate; refusing to validate it")
    del daily
    start = "2015-01-05" if args.extension else START
    STATE.update(inputs=inputs, builder=builder, model=model, single=single, peer=peer, start=start)
    print(f"models re-estimated and equal to the artifact at {time.monotonic() - started:.0f}s", flush=True)
    tasks = [(1, False, 0), (5, False, 0), (20, False, 0), (1, True, 0), (5, True, 0),
             *((5, False, phase) for phase in range(1, START_PHASES))]
    with mp.get_context("fork").Pool(args.workers) as pool:
        scores = dict(zip(tasks, pool.map(_score, tasks, chunksize=1)))
    print(f"scored at {time.monotonic() - started:.0f}s", flush=True)

    boot = val.DateBootstrap()
    main_ = {h: summarise(scores[h, False, 0], boot) for h in HORIZONS}
    mv = {h: optimised(scores[h, False, 0], boot) for h in HORIZONS}
    baselines = [b for b in scores[1, False, 0].variance if b != "MODEL"]
    STATE["pooled"] = {h: {b: pooled_loss(scores[h, False, 0], b) for b in baselines} for h in (1, 5)}
    with mp.get_context("fork").Pool(2 * args.workers) as pool:
        bounds = pool.map(_seed_bounds, [(h, k) for h in (1, 5) for k in range(BOOTSTRAP_SEEDS)])
    seed_bounds = {h: {b: {"median": float(np.median(u)), "share_not_below_0": float(np.mean(u >= 0)),
                           "min": float(u.min()), "max": float(u.max())}
                       for b in baselines for u in [np.array([x[b] for k, x in bounds if k == h])]}
                   for h in (1, 5)}
    phases = {b: {phase: {"mean": float(d.mean()), "ci": boot.interval(d, np.mean, block_floor(5))}
                  for phase in range(START_PHASES) for d in [pooled_loss(scores[5, False, phase], b)]}
              for b in baselines}
    print(f"seed and phase checks done at {time.monotonic() - started:.0f}s", flush=True)
    daily_scores = scores[1, False, 0]
    stress = {name: summarise(daily_scores, boot, window(daily_scores, a, b))
              for name, (a, b, _) in (EXTENSION_STRESS if args.extension else STRESS).items()}
    fit = val.cross_validated_r2(inputs, model, single, start)
    gain = (fit["MODEL"] - fit["MARKET_BETA"]).to_numpy()
    r2 = {"mean": fit.mean().to_dict(), "difference": float(gain.mean()),
          "difference_ci": boot.interval(gain, np.mean, 5),
          "in_sample_by_year": pd.Series(model.diagnostics["r2"], index=inputs.dates)[start:]
          .groupby(lambda d: d.year).mean().to_dict()}

    z = daily_scores.realised / np.sqrt(daily_scores.variance["MODEL"])
    rolling = pd.DataFrame(z, index=daily_scores.dates).rolling(252).std().sub(1).abs().mean()
    diagnostics = {
        "mean_abs_rolling_bias_error": {f: float(rolling.iloc[daily_scores.columns(f)].mean())
                                        for f in val.FAMILIES},
        "with_locked_names": {h: summarise(scores[h, True, 0], boot) for h in (1, 5)},
        "by_locked_share": {}, "by_year": {}}
    for h in (1, 5):
        s = scores[h, False, 0]
        order = np.argsort(np.argsort(s.extra["locked_share"]))
        diagnostics["by_locked_share"][h] = {
            f"tercile_{k + 1}": {"mean_locked": float(s.extra["locked_share"][part].mean()),
                                 "mean_halted": float(s.extra["halted_share"][part].mean()),
                                 **{f: float(val.bias(s.realised[part][:, s.columns(f)] / np.sqrt(
                                     s.variance["MODEL"][part][:, s.columns(f)])).mean())
                                    for f in ("RND", "EW", "CW", "ACT")}}
            for k in range(3) for part in [order * 3 // len(order) == k]}
    for year in sorted(set(daily_scores.dates.year)):
        part = np.asarray(daily_scores.dates.year == year)
        diagnostics["by_year"][int(year)] = {
            "dates": int(part.sum()), "eligible": float(daily_scores.extra["eligible"][part].mean()),
            **{f"{m}:{f}": float(val.bias(daily_scores.realised[part][:, daily_scores.columns(f)] / np.sqrt(
                daily_scores.variance[m][part][:, daily_scores.columns(f)])).mean())
               for m in ("MODEL", "SI") for f in val.FAMILIES}}
    diagnostics["fewest_eligible_names"] = {
        str(daily_scores.dates[i].date()): int(daily_scores.extra["eligible"][i])
        for i in np.argsort(daily_scores.extra["eligible"], kind="stable")[:5]}
    traded = inputs.traded & inputs.in_estimation_market
    coverage = pd.DataFrame({"covered": (model.estimation & traded).sum(1), "traded": traded.sum(1)},
                            index=inputs.dates)[start:].groupby(lambda d: d.year).sum()
    diagnostics["coverage_by_year"] = (coverage.covered / coverage.traded).to_dict()

    verdict = None if args.extension else acceptance(
        gates(main_, mv, r2, stress), main_, seed_bounds, configuration)
    report = {"artifact": str(args.artifact), "window": [start, str(inputs.dates[-1].date())],
              "configuration": configuration, "validator_commit": commit,
              "validator_tree_dirty": dirty, "trust_class": stored.manifest["extra"]["trust_class"],
              "input_sha256": source, "verdict": verdict, "horizons": main_, "minimum_variance": mv,
              "g2_upper_bound_over_seeds": seed_bounds, "h5_qlike_by_start_phase": phases,
              "r2": r2, "stress": stress, "diagnostics": diagnostics,
              "seconds": round(time.monotonic() - started), "peak_rss_gib": round(
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)}
    args.report.mkdir(parents=True, exist_ok=False)
    for h in HORIZONS:
        save_scores(args.report, scores[h, False, 0])
    report["file_sha256"] = {p.name: hash_file(p) for p in sorted(args.report.iterdir())}
    (args.report / "validation.json").write_text(json.dumps(report, indent=1, default=float))
    if args.stamp:
        stamp_acceptance(args.artifact, passed=verdict["passed"], evidence={
            "report": str(args.report / "validation.json"), "validator_commit": commit,
            "report_sha256": hash_file(args.report / "validation.json"), "gates": verdict["gates"],
            "failed_checks": [f"{g}: {k}" for g, c in verdict["checks"].items()
                              for k, ok in c.items() if not ok]})
    print(json.dumps(verdict, indent=1))
    print(f"report {args.report} in {report['seconds']}s")
    return 0 if verdict is None or verdict["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
