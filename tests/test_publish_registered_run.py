"""scripts/publish_registered_run.py: a judged run reaches the backtest page, and nothing else does."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from quantagent.backtest.execution_timing import EXECUTION_TIMING_SEMANTICS
from quantagent.data.manifest import hash_file
from quantagent.research.trial_ledger import TrialLedger, TrialRecord
from services.quant_api.adapters.backtests import BacktestAdapter
from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.config import ApiSettings
from services.quant_api.runtime_indexer import RuntimeIndexer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import publish_registered_run as publish  # noqa: E402

DAYS = pd.to_datetime(["2016-02-01", "2016-02-02", "2016-02-03"])


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "QuantAgent" / "runtime"
    monkeypatch.setenv("QUANTAGENT_HOME", str(home))
    return home


def sealed(home: Path) -> tuple[Path, dict[str, str]]:
    folder = home / "archives" / "run" / "sealed" / "attempt1"
    hashes = {}
    for name, cash, ann in (("strategy", 2e8, 0.0891), ("benchmark", 1e9, 0.0409)):
        (folder / name).mkdir(parents=True)
        names = home / "archives" / "run" / f"{name}.parquet"
        pd.DataFrame({"trade_date": DAYS[[0, 0, 1]], "symbol": ["a", "b", "a"]}).to_parquet(names)
        pd.DataFrame({"nav": [cash, cash * 1.01, cash * 1.02]}, index=DAYS).to_parquet(folder / name / "nav.parquet")
        (folder / name / "result.json").write_text(json.dumps({
            "bench_ann": 0.0974, "predictions": str(names), "weighting": "all_eligible_equal", "initial_cash": cash, "start": "2016-01-29", "end": "2025-08-29",
            "execution_timing_semantics": EXECUTION_TIMING_SEMANTICS,
            "variants": {publish.VARIANT: {"ann": ann, "total": 1.2, "sharpe": 0.5, "maxDD": 0.4, "turnover": 0.02, "total_cost_cny": 9.0, "slippage_cost_cny": 4.0}}}))
        hashes[name] = hash_file(folder / name / "nav.parquet")
    return folder, hashes


def log(kind: str, metrics: dict, outcome: str) -> None:
    window = {"start": "2016-01-29", "end": "2025-08-29"}
    TrialLedger().record_trials([TrialRecord("slow_fundamentals", f"FUND_C33:{kind}#1", "run", "c0ffee", "config", window, metrics, outcome, trials=0)])


def judged(folder: Path, hashes: dict[str, str], outcome: str = "PASS", low: float = 2.2135, ci95: tuple[float, float] = (1.7258, 7.3053)) -> None:
    log("g0", {"folder": str(folder), "nav_sha256": hashes}, "PASS")
    log("verdict", {"estimate": 4.5203, "L": low, "U": 6.852, "ci95": list(ci95), "b": -0.26, "delta": 3.0, "deflated_sharpe": {"N=78": 0.7325, "N=381": 0.5427},
                    "window": {"start": "2016-01-29", "end": "2025-08-29"}, "trust_class": "research_certified_panel_st_incomplete; seen before"}, outcome)


def page(home: Path) -> dict[str, dict]:
    settings = ApiSettings(project_root=home.parent, runtime_root=home, cache_root=home / "cache", jobs_root=home / "jobs").ensure()
    return {row["path"].split("/")[3]: row for row in BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings)).list()}


def test_the_page_shows_the_judged_strategy_beside_its_own_comparison(home: Path, capsys) -> None:
    judged(*sealed(home))
    publish.main(["FUND_C33"])
    rows = page(home)
    strategy, control = rows["strategy"], rows["benchmark"]
    # The evaluator gave both books equal weights; the verdict says which one is the comparison.
    assert (strategy["standing"], strategy["isReference"], control["standing"], control["isReference"]) == ("passed", False, "control", True)
    assert (strategy["annualReturn"], control["annualReturn"], strategy["initialCash"], strategy["benchmark"]["annualizedReturn"]) == (0.0891, 0.0409, 2e8, 0.0974)
    assert strategy["namesPerSignal"] == {"fewest": 1, "most": 2, "average": 2} and strategy["namesHeld"] is None
    assert (strategy["trustClass"], strategy["validationStatus"]) == ("research_certified_panel_st_incomplete", "verified")
    said = strategy["preregistration"]
    assert said["excess"] == {"point": 4.5203, "low": 1.7258, "high": 7.3053} and not said["inconclusive"] and "control" not in said
    assert [(item["passed"], item["measured"]) for item in said["criteria"]] == [(True, "区间下限 2.21"), (True, "区间上限 6.85"), (False, "DSR 0.73（同类试验），0.54（全部试验）")]
    publish.main(["FUND_C33"])  # a second call finds it there
    assert "already published" in capsys.readouterr().out


def test_a_verdict_that_cannot_tell_is_not_shown_as_a_failure(home: Path) -> None:
    judged(*sealed(home), outcome="CANNOT TELL", low=-0.4, ci95=(-0.9, 7.3))
    publish.main(["FUND_C33"])
    row = page(home)["strategy"]
    assert row["standing"] == "failed" and row["preregistration"]["inconclusive"]


def test_nothing_is_published_without_a_verdict_or_from_other_files(home: Path) -> None:
    folder, hashes = sealed(home)
    for prepare in (lambda: None, lambda: judged(folder, {**hashes, "strategy": "0" * 64})):
        prepare()
        with pytest.raises(SystemExit) as stopped:
            publish.main(["FUND_C33"])
        assert stopped.value.code == 3
    assert not (home / "research").exists() or not list((home / "research").iterdir())
