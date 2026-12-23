"""What an earlier run chose or scored steers a new one only if it says which periods it left out."""

from __future__ import annotations

import json

import pytest

from quantagent.backtest.quarantine import excluded_windows_record
from quantagent.factors import expr as E
from quantagent.factors.factor_synthesis import RDAgentFactorLoopConfig, save_definitions, synthesize_factors_rd_agent
from quantagent.research.verdict import ResearchRejection
from tests.blinded_panel import labelled
from tests.test_factor_synthesis import _make_panel_with_momentum_signal, _RecordingProposer

OLD = {
    "expression": "TsMean(expr=Column(name='close'), window=5)", "raw_expression": "old", "status": "selected",
    "validation_rank_ic": 0.42, "structure": "low volatility", "horizon": "short_5d",
}


@pytest.mark.parametrize("recorded", [None, [["2025-09-01", "2026-05-18"]], "current"])
def test_scores_of_an_unrecorded_memory_never_reach_the_prompt(tmp_path, recorded):
    memory = tmp_path / "memory.jsonl"
    row = dict(OLD) if recorded is None else {
        **OLD, "excluded_windows": excluded_windows_record() if recorded == "current" else recorded}
    memory.write_text(json.dumps(row) + "\n")
    proposer = _RecordingProposer()
    config = RDAgentFactorLoopConfig(
        rounds=1, factors_per_round=2, top_k=2, use_llm=True, llm_start_round=0, fitness_sample_dates=0,
        fitness_sample_symbols=0, memory_path=str(memory),
    )
    synthesize_factors_rd_agent(_make_panel_with_momentum_signal(n_symbols=6, n_days=200), config=config, proposer=proposer)

    call = proposer.calls[0]
    assert OLD["expression"] in call["seen_expr_reprs"]
    shown = json.dumps(call["memory_digest"])
    assert ("0.42" in shown) is (recorded == "current")
    assert ("low volatility" in call["memory_digest"]["uncovered_directions"]) is (recorded != "current")
    lines = memory.read_text().splitlines()
    assert json.loads(lines[0]) == row  # the old record stays as it is
    assert all(json.loads(line)["excluded_windows"] == excluded_windows_record() for line in lines[1:]) and lines[1:]


def _definitions(folder):
    folder.mkdir()
    return save_definitions([E.FactorDefinition(name="synth_a", expr=E.Close, description="")], folder / "definitions.json")


def test_a_dataset_is_not_built_from_factors_without_a_window_record(tmp_path):
    from quantagent.factors.alpha181 import compute_alpha181

    path, panel = _definitions(tmp_path / "in"), labelled(spoil=0, symbols=2)
    with pytest.raises(ResearchRejection) as caught:
        compute_alpha181(panel, names=("synth_a",), synthesized_definitions_path=path)
    assert (caught.value.verdict, caught.value.code) == ("blocked", "selection_without_window_record")
    (path.parent / "synthesis_manifest.json").write_text(json.dumps({"excluded_windows": excluded_windows_record()}))
    built = compute_alpha181(panel, names=("synth_a",), synthesized_definitions_path=path)
    assert set(built["factor_name"]) == {"synth_a"}


@pytest.mark.parametrize("name", ["evaluate_discovered_factors", "factor_full_judgment"])
def test_a_factor_script_refuses_definitions_without_a_window_record(name, tmp_path, monkeypatch, capsys):
    from tests.test_factor_selection_quarantine import _dataset, _evaluate

    data = _dataset(False)
    if name == "evaluate_discovered_factors":
        _evaluate(tmp_path, monkeypatch, data)
        assert (tmp_path / "out" / "synthesis_manifest.json").is_file()  # what it accepts can be used
        (tmp_path / "synthesis_manifest.json").unlink()
        from scripts import evaluate_discovered_factors as script
    else:
        from scripts import factor_full_judgment as script

        data.to_parquet(tmp_path / "dataset.parquet")
        monkeypatch.setattr("sys.argv", [
            "x", "--dataset", str(tmp_path / "dataset.parquet"), "--output-dir", str(tmp_path / "out"),
            "--definitions", str(_definitions(tmp_path / "in")),
        ])
    with pytest.raises(SystemExit) as caught:
        script.main()
    assert caught.value.code == 4
    assert json.loads((tmp_path / "out" / "research_verdict.json").read_text())["code"] == "selection_without_window_record"
