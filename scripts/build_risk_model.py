#!/usr/bin/env python3
"""Fit the factor risk model and write a versioned, UNVALIDATED artifact.

  AI_quant_venv/bin/python3 scripts/build_risk_model.py --data-root runtime/data \\
      --end 2025-08-29 --out runtime/data/gold/risk_model_v1/C1_r29

Definitions are pre-registered (ENG_RISK33); there are no tuning options here on purpose.
``--panel`` selects another execution panel (the uncertified 2012-2016 stress extension).
"""
from __future__ import annotations

import argparse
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
from quantagent.risk.factor_estimation import all_exposures, estimate  # noqa: E402
from quantagent.risk.factor_inputs import (  # noqa: E402
    RiskModelInputError, industry_codes, load_inputs, refuse_quarantined)
from quantagent.risk.factor_risk_model import save_run  # noqa: E402

PANEL = "gold/full_universe_r29/execution_panel.parquet"
MIN_INDUSTRY_COVERAGE = 0.95


def load_industries(path: Path, inputs, daily) -> dict:
    """Dated membership for configuration C2; refuses it below the registered coverage."""
    codes, names = industry_codes(pd.read_parquet(path), inputs.dates, inputs.symbols)
    share = pd.Series([np.nan if d is None else (codes[t][d.estimation] >= 0).mean()
                       for t, d in enumerate(daily)], index=inputs.dates).dropna()
    yearly = share.groupby(share.index.year).mean()
    if (yearly < MIN_INDUSTRY_COVERAGE).any():
        raise RiskModelInputError(f"industry coverage below {MIN_INDUSTRY_COVERAGE}: {yearly.to_dict()}")
    return {"industry": codes, "industry_names": names}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=REPO / "runtime/data")
    parser.add_argument("--panel", default=PANEL, help="relative to --data-root")
    parser.add_argument("--industry", type=Path,
                        help="dated industry membership parquet: builds configuration C2")
    parser.add_argument("--end", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--trust-class", default="research_certified_panel_st_incomplete")
    args = parser.parse_args()
    refuse_quarantined("1990-12-19", args.end)
    paths = [args.data_root / p for p in
             (args.panel, "u0/pit/share_capital/share_capital.parquet", "u0/security_master.parquet")]
    if args.industry:
        paths.append(args.industry)
    started = time.monotonic()
    inputs = load_inputs(*paths[:3], end=args.end)
    print(f"inputs {inputs.price.shape} in {time.monotonic() - started:.0f}s", flush=True)
    builder, daily = all_exposures(inputs)
    print(f"exposures done at {time.monotonic() - started:.0f}s", flush=True)
    extra = load_industries(args.industry, inputs, daily) if args.industry else {}
    run = estimate(inputs, builder, daily, **extra)
    print(f"estimation done at {time.monotonic() - started:.0f}s", flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                            text=True, check=True).stdout.strip()
    root = save_run(run, args.out, inputs={str(p): hash_file(p) for p in paths}, code_commit=commit,
                    configuration="C2" if args.industry else "C1", trust_class=args.trust_class)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    print(f"wrote {root} in {time.monotonic() - started:.0f}s, peak RSS {peak:.1f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
