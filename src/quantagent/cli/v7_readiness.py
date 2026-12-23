"""V7 readiness CLI: live-readiness gate report and pipeline validation."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from quantagent.cli._utils import app, default_reports_root, json_dump


@app.command("v7-live-readiness-report")
def v7_live_readiness_report(
    metrics_path: Path = typer.Option(..., "--metrics"),
    paper_report: Path = typer.Option(..., "--paper-report"),
    output_path: Path = typer.Option(None, "--output"),
) -> None:
    """Evaluate live-readiness gates without enabling live trading."""
    from quantagent.data.v7_quality_gates import evaluate_model_acceptance_gates

    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    report = evaluate_model_acceptance_gates(metrics, paper_report_path=paper_report).to_dict()
    report["safety_defaults"] = {"live_trading_enabled": False, "dry_run": True, "virtual_broker_only": True}
    resolved_output = (
        Path(output_path)
        if output_path is not None
        else default_reports_root() / "live_readiness_report.json"
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(json_dump(report), encoding="utf-8")
    typer.echo(json_dump(report))
