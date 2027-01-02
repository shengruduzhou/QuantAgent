"""A new training or selection entry point cannot appear unnoticed.

This is a register, not a proof. The check is per file: a file that calls one of
``EXCLUSIONS`` anywhere passes, even if another function in it reads blinded
rows, and a fit under a name the scan does not know is not seen. What a run does
with blinded data is tested in tests/test_blinded_data_never_trains.py.

Three lists have to match the code: the CLI commands, the files that fit a model
or measure a rank-IC, and the scripts that read forward returns or performance.
Something new fails here until it is either guarded (it calls one of
``EXCLUSIONS``) or listed with the reason why it needs no guard. When you add a
reason, say where the blinded periods are kept out instead.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

EXCLUSIONS = {
    "exclude_blinded_rows", "exclude_blinded_label", "clip_to_clean_dates", "clean_label_mask", "last_clean_date", "check_window",
    "build_clean_v7_training_dataset", "clean_ev_config", "clean_research_window",
}

# --- CLI commands -------------------------------------------------------------

# command -> the function that has to be reached, from the file that defines it
GUARDED_COMMANDS = {
    "run-full-real-training-v7": "build_clean_v7_training_dataset",
    "train-alpha-v7": "run_v7_training_experiment",
    "train-deep-alpha-v7": "V7DeepAlphaTrainer",
    "train-v8-deep": "exclude_blinded_rows",
    "synthesize-factors-v7": "synthesize_factors",
    "search-factor-fusion": "run_fusion_search",
    "audit-nonlinear-factors": "run_governed_model_comparison",
}

# These build data, move orders or apply something already chosen.
OTHER_COMMANDS = {
    # data and reference tables
    "fetch-fuyao-daily", "fetch-fuyao-capability", "fetch-fuyao-market-dump", "audit-fuyao-coverage",
    "sync-fuyao-all", "check-qlib-v7", "build-market-panel-v7", "build-akshare-v7", "build-akshare-market-panel-v7",
    "build-valuation-v7", "build-fundamentals-v7", "build-labels-v7", "build-training-dataset-v7",
    "build-akshare-macro-v7", "build-akshare-flow-v7", "build-akshare-index-v7", "materialize-alpha181-v7",
    "stream-build-training-dataset-v7", "ingest-policy", "import-sector-source-v7", "build-sector-map-v7",
    "validate-sector-map-v7", "build-st-flags-v7", "validate-st-flags-v7", "run-sector-audit-v7",
    "build-fundamental-ranker-v7", "storage-info-v7", "setup-qlib-v7",
    # governance and paper trading
    "governance-status", "issue-live-model-trust-v2", "v7-live-readiness-report", "paper-run-once",
    "paper-execute-session", "paper-bind-legacy-terminal", "paper-run-loop", "paper-clear-kill-switch",
    # apply a stored model or weights; evaluate-alpha-v7 reads a stored metrics file
    "predict-alpha-v7", "build-target-weights-v7", "evaluate-alpha-v7", "run-strict-a-share-backtest-v8",
    "run-do-t-overlay-v8",
}

# --- files that fit or score --------------------------------------------------

_FITS = re.compile(
    r"\.(fit|learn|backward|corrwith)\(|\b_?\w*rank_ic\w*\(|\w*spearman\w*\(|\btrain_do_t_models\(|\binformation_coefficient\("
    r"|\b(corrcoef|polyfit|pearsonr|lstsq)\("
)
_READS_RETURNS = re.compile(r"forward_ret|fwd_ret|forward_exec|\blabel_|\b(sharpe|cagr|calmar|ic|icir|rankic)\b", re.I)

LIBRARY = "a function of its input; the callers in this list keep blinded rows out"
HARD_CAP = "stops at 2025-08-31 by a constant in the script"
REGISTERED = "a registered study whose steps read nothing after alpha_steps.LAST_DAY"

NO_GUARD_NEEDED = {
    "src/quantagent/backtest/beta_decomposition.py": "splits a finished paper record into beta and alpha, chooses nothing",
    "src/quantagent/fundamental/economic_analyzer.py": "fits revenue on assets of one report date, reads no price",
    "src/quantagent/data/v7_quality_gates.py": LIBRARY,
    "src/quantagent/factors/evaluation.py": LIBRARY,
    "src/quantagent/factors/executable_labels.py": LIBRARY,
    "src/quantagent/factors/experiment.py": LIBRARY,
    "src/quantagent/factors/governance_metrics.py": LIBRARY,
    "src/quantagent/factors/lifecycle.py": LIBRARY,
    "src/quantagent/models/interactions.py": LIBRARY,
    "src/quantagent/portfolio/multi_horizon_blender.py": LIBRARY,
    "src/quantagent/research/hybrid_calibration.py": "fits on made-up labels, with the features of 2016 to 2018",
    "src/quantagent/research/hybrid_nets.py": LIBRARY,
    "src/quantagent/rl/reward_ablation.py": LIBRARY,
    "src/quantagent/training/do_t_models.py": LIBRARY,
    "src/quantagent/training/ft_transformer_trainer.py": LIBRARY,
    "src/quantagent/training/ft_transformer_trainer_impl.py": LIBRARY,
    "scripts/alpha_c34.py": REGISTERED,
    "scripts/alpha_c35.py": REGISTERED,
    "scripts/alpha_c37.py": REGISTERED,
    "scripts/analysis/dual_track_d1_integration.py": HARD_CAP,
    "scripts/analysis/dual_track_eval.py": HARD_CAP,
    "scripts/analysis/exp008_walkforward_eval.py": HARD_CAP,
    "scripts/analysis/exp009_exposure_overlay.py": HARD_CAP,
    "scripts/analysis/exp010_hysteresis_overlay.py": HARD_CAP,
    "scripts/analysis/exp011_book_churn.py": HARD_CAP,
    "scripts/analysis/regime_weight_meta.py": HARD_CAP,
    "scripts/audits/alpha_c37/scores37.py": "holds the four learners' scores against each other; reads no label and no return",
    "scripts/build_executable_labels_dataset.py": "writes labels, chooses nothing",
    "scripts/build_u0_full_universe_gold.py": "writes labels, chooses nothing",
    "scripts/compare_gold_panels.py": "counts the cells in which two panel versions differ, chooses nothing",
    "scripts/fresh_blind_daily.py": "the blinded record itself; performance stays encrypted",
    "scripts/fund_forward_value.py": "values two books whose lists are fixed, after the owner's yes or at a planned look; chooses nothing",
    "scripts/hybrid_evening.py": "fits a year of ALPHA_C37 once more from that study's own files, which end with alpha_steps.LAST_DAY, and chooses nothing; a later day is refused by hybrid_evening.may_read",
    "scripts/hybrid_later_tables.py": "writes raw tables and counts; its comparison of evenings holds the prices of two sources against each other, writes counts alone, and computes no return and no score; a day after the study is refused by may_read",
    "scripts/issue_label_end_dates.py": "writes the dates on which labels end, chooses nothing",
    "scripts/m5_leakage_audit.py": "checks label timing on synthetic panels",
    "scripts/stage10_health_check.py": "live paper monitoring, no fit",
    "scripts/stage10_paper_trade.py": "live paper monitoring, no fit",
    "scripts/stage10_verify_orders.py": "live paper monitoring, no fit",
    "scripts/u0_factor_steps.py": "counts the label windows that hold a price step on which two sources differ, to 2025-08-29; computes no return",
    "scripts/u0_index_futures.py": "tables of published prices, in which IC is a futures contract; chooses nothing",
    "scripts/u0_extend_panel.py": "writes bars and execution states after the certified end; found by the name of its module, computes no return",
}


def _calls(path: Path) -> set[str]:
    return {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
    }


def _files_that_fit_or_score() -> set[str]:
    found = set()
    for folder in ("src/quantagent", "services", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if _FITS.search(text) or (folder == "scripts" and _READS_RETURNS.search(text)):
                found.add(path.relative_to(ROOT).as_posix())
    return found


def _commands() -> dict[str, ast.FunctionDef]:
    """Every ``@app.command(...)`` in the source, also those behind a switch."""
    found = {}
    for path in (ROOT / "src/quantagent/cli").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            for decorator in getattr(node, "decorator_list", []):
                if ast.unparse(decorator).startswith("app.command"):
                    given = decorator.args[0].value if decorator.args else node.name.replace("_", "-")
                    found[given] = node
    return found


def test_every_command_is_listed_and_guarded_commands_reach_the_guard():
    from quantagent.cli import app

    commands = _commands()
    assert {c.name or c.callback.__name__.replace("_", "-") for c in app.registered_commands} <= set(commands)
    unknown = set(commands) - set(GUARDED_COMMANDS) - OTHER_COMMANDS
    assert not unknown, f"does {sorted(unknown)} train, rank or select? List it here and guard it if it does"
    assert set(GUARDED_COMMANDS) | OTHER_COMMANDS == set(commands), "a listed command is gone"
    for name, target in GUARDED_COMMANDS.items():
        assert target in ast.unparse(commands[name]), f"{name} no longer calls {target}"


def test_every_file_that_fits_or_scores_is_guarded_or_has_a_reason():
    found = _files_that_fit_or_score()
    unguarded = {name for name in found if not _calls(ROOT / name) & EXCLUSIONS}
    missing = unguarded - set(NO_GUARD_NEEDED)
    assert not missing, f"{sorted(missing)} must call one of {sorted(EXCLUSIONS)}, or need a reason in this file"
    stale = set(NO_GUARD_NEEDED) - unguarded
    assert not stale, f"no longer needed here: {sorted(stale)}"


@pytest.mark.parametrize("name", ["u0_extend_panel.py", "hybrid_later_tables.py"])
def test_the_forward_panel_is_exempt_for_the_name_of_its_module_only(name):
    text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
    assert not _FITS.search(text) and {m.group(0).lower() for m in _READS_RETURNS.finditer(text)} == {"forward_exec"}


@pytest.mark.parametrize("name", [n for n, reason in NO_GUARD_NEEDED.items() if reason is HARD_CAP])
def test_a_hard_cap_is_still_in_the_script(name):
    assert 'pd.Timestamp("2025-09-01")' in (ROOT / name).read_text(encoding="utf-8")


def test_the_scan_sees_a_new_script(tmp_path):
    new = "frame.groupby('trade_date').apply(lambda g: g.score.rank().corr(g.forward_return_5d.rank()))"
    assert _READS_RETURNS.search(new)
    for call in (
        "model.fit(x, y)", "_rank_ic(a, b)", "np.corrcoef(a, b)", "np.polyfit(x, y, 1)", "pearsonr(a, b)",
        "stats.spearmanr(a, b)", "np.linalg.lstsq(x, y, rcond=None)",
    ):
        assert _FITS.search(call), call
    (tmp_path / "new.py").write_text("exclude_blinded_rows(frame, stage='x')\n# clip_to_clean_dates\n")
    assert _calls(tmp_path / "new.py") & EXCLUSIONS == {"exclude_blinded_rows"}
