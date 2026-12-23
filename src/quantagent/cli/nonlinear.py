from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from quantagent.cli._utils import app, default_reports_root
from quantagent.data.label_contract import LabelConventionError, label_horizon, read_labelled
from quantagent.research.governed_model_comparison import run_governed_model_comparison
from quantagent.research.model_comparison import ComparisonConfig, save_comparison_report
from quantagent.research.nonlinear_promotion import NonlinearPromotionConfig
from quantagent.research.model_comparison import planned_trial_count
from quantagent.research.verdict import verdicts_in
from quantagent.research.trial_ledger import (
    FAMILY_NONLINEAR_FUSION,
    TrialLedger,
    TrialRecord,
    config_hash,
    current_git_hash,
    outcome_records,
)

COMMAND_ID = "audit-nonlinear-factors"


def _comparison_trials(
    comparison, *, run_id: str, run_config_hash: str, git_hash: str
) -> list[TrialRecord]:
    """One ledger entry per evaluated arm, failed arms included."""
    windows = comparison.fold_windows
    window = {
        "start": min((str(w["trainStart"]) for w in windows), default=""),
        "end": max((str(w["validEnd"]) for w in windows), default=""),
        "selectionEnd": max(
            (str(w["validEnd"]) for w in windows if w.get("role") == "selection"), default=""
        ),
    }
    records: list[TrialRecord] = []
    for arm in comparison.arms:
        verdict = "champion" if arm.name == comparison.champion else str(arm.status)
        records.append(
            TrialRecord(
                family=FAMILY_NONLINEAR_FUSION,
                trial_id=f"{run_id}:{arm.name}",
                command=COMMAND_ID,
                git_hash=git_hash,
                config_hash=run_config_hash,
                window=window,
                metrics={
                    **dict(arm.selection_metrics),
                    "status": arm.status,
                    "reportVerdict": comparison.verdict,
                    "error": arm.error or None,
                },
                verdict=verdict,
            )
        )
    return records


@app.command("audit-nonlinear-factors")
def audit_nonlinear_factors(
    panel_path: Path = typer.Option(..., exists=True, dir_okay=False),
    factor_names: str = typer.Option(..., help="Comma-separated PIT-safe factor columns."),
    label_column: str = typer.Option("forward_return_5d"),
    horizon_days: Optional[int] = typer.Option(
        None, min=1, max=252,
        help="Label horizon in sessions. Taken from the label column's name; needed only when it has no number.",
    ),
    top_k: int = typer.Option(30, min=1, max=500),
    cost_bps: float = typer.Option(12.0, min=0.0, max=500.0),
    n_folds: int = typer.Option(6, min=4, max=20),
    holdout_folds: int = typer.Option(2, min=1, max=6),
    valid_size_days: int = typer.Option(40, min=10, max=252),
    min_train_days: int = typer.Option(250, min=60),
    embargo_days: int = typer.Option(5, min=0, max=120),
    output_dir: Path = typer.Option(default_reports_root() / "nonlinearity" / "audit"),
    enforce_promotion_gates: bool = typer.Option(
        False,
        help=(
            "Exit non-zero unless the research-only PBO/DSR/SPA statistical gates pass. "
            "Passing this option never grants production eligibility."
        ),
    ),
) -> Path:
    """Research-only nonlinear-vs-linear diagnostic.

    Every evaluated arm is appended to the persistent trial ledger
    (``quantagent.research.trial_ledger``, family ``nonlinear_fusion``) and the
    DSR uses the cumulative family N, not this run's arm count. This
    legacy-compatible command intentionally does not own the Stage-4
    ExperimentLedger or one-shot FinalHoldoutLedger. It can tell researchers
    whether a frozen nonlinear arm clears the PBO/DSR/SPA *statistical* gate,
    but it cannot issue a production/live eligibility verdict. The generated
    ``promotion_gate.json`` therefore remains fail-closed with
    ``productionEligible=false`` until the strict Stage-4 path and executable
    economic backtest are both satisfied.
    """
    names = tuple(name.strip() for name in factor_names.split(",") if name.strip())
    if len(names) < 2:
        raise typer.BadParameter("factor_names must resolve to at least two columns")
    if holdout_folds >= n_folds:
        raise typer.BadParameter("holdout_folds must be smaller than n_folds")

    try:
        horizon_days = label_horizon(label_column, horizon_days)
    except LabelConventionError as exc:
        raise typer.BadParameter(str(exc)) from exc
    panel = read_labelled(panel_path)
    missing = [name for name in ("trade_date", "symbol", label_column, *names) if name not in panel.columns]
    if missing:
        raise typer.BadParameter(f"panel is missing required columns: {missing}")

    comparison_config = ComparisonConfig(
        label_column=label_column,
        horizon_days=horizon_days,
        top_k=top_k,
        cost_bps=cost_bps,
        n_folds=n_folds,
        holdout_folds=holdout_folds,
        valid_size_days=valid_size_days,
        min_train_days=min_train_days,
        embargo_days=embargo_days,
        # The raw comparison retains its internal research threshold. The
        # statistical gate below is deliberately stricter and immutable here.
        max_pbo=0.25,
    )
    promotion_config = NonlinearPromotionConfig(
        max_pbo=0.25,
        min_dsr_probability=0.95,
        max_spa_pvalue=0.05,
    )

    def _progress(stage: str, completed: int, total: int) -> None:
        typer.echo(f"[{completed}/{total}] {stage}")

    run_config_hash = config_hash(
        {
            "command": COMMAND_ID,
            "panel": str(panel_path.resolve()),
            "factors": list(names),
            "comparison": dataclasses.asdict(comparison_config),
            "promotion": dataclasses.asdict(promotion_config),
        }
    )
    git_hash = current_git_hash()
    run_id = f"{run_config_hash[:12]}@{pd.Timestamp.now(tz='UTC').isoformat()}"
    dates = pd.to_datetime(panel["trade_date"], errors="coerce")
    planned = planned_trial_count()
    # Reserve this run's arms and read the prior family N under one lock, before
    # any compute: a crashed run still counts (GOVERNANCE R6), concurrent runs
    # cannot miss each other's reservation, and a damaged ledger fails closed.
    ledger = TrialLedger()
    ledger_summary = ledger.begin_run(
        FAMILY_NONLINEAR_FUSION,
        run_id=run_id,
        command=COMMAND_ID,
        git_hash=git_hash,
        config_hash=run_config_hash,
        window={"panelStart": str(dates.min())[:10], "panelEnd": str(dates.max())[:10]},
        planned_trials=planned,
    )
    prior_family_trials = int(ledger_summary["priorFamilyTrials"])
    try:
        with verdicts_in(output_dir):
            governed = run_governed_model_comparison(
                panel,
                names,
                comparison_config=comparison_config,
                promotion_config=promotion_config,
                progress=_progress,
                prior_family_trials=prior_family_trials,
            )
    except BaseException as exc:
        try:
            ledger.record_trial(
                FAMILY_NONLINEAR_FUSION, f"{run_id}:failed", COMMAND_ID, git_hash, run_config_hash,
                {}, {"error": f"{type(exc).__name__}: {exc}"}, "failed", trials=0,
            )
        except Exception as ledger_exc:  # keep the original failure primary
            exc.add_note(f"trial ledger failure record not written: {ledger_exc!r}")
        raise
    outcomes = _comparison_trials(
        governed.comparison, run_id=run_id, run_config_hash=run_config_hash, git_hash=git_hash
    )
    ledger.record_trials(outcome_records(outcomes, planned_trials=planned, run_id=run_id))
    run_trials = max(planned, len(outcomes))
    ledger_summary.update(
        {
            "runTrials": run_trials,
            "cumulativeTrials": prior_family_trials + run_trials,
            "dsrTrials": int(governed.comparison.dsr_trials),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_comparison_report(governed.comparison, output_dir)
    gate_path = output_dir / "promotion_gate.json"
    gate_payload = governed.to_dict()
    gate_payload["trialLedger"] = ledger_summary
    gate_path.write_text(
        json.dumps(gate_payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    promotion = governed.promotion
    typer.echo(
        "research_promotion=" + ("PASS" if promotion.accepted else "BLOCKED")
        + " production_eligible=" + ("YES" if governed.production_eligible else "NO")
        + f" champion={promotion.champion or 'none'}"
        + f" pbo={promotion.pbo}"
        + f" dsr={promotion.dsr_probability}"
        + f" dsr_trials={governed.comparison.dsr_trials}"
        + f" spa={promotion.spa_pvalue}"
    )
    for reason in promotion.rejection_reasons:
        typer.echo(f"research_promotion_blocker: {reason}")
    for reason in governed.governance.get("productionBlockers", []):
        typer.echo(f"production_blocker: {reason}")
    typer.echo(f"wrote research-only governed nonlinear audit to {output_dir}")

    if enforce_promotion_gates and not promotion.accepted:
        raise typer.Exit(code=2)
    return output_dir


__all__ = ["audit_nonlinear_factors"]
