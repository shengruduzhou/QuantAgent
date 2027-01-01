"""The two result files of the company characteristics, read by the hybrid model's own functions. Apart from the other tests, because the check of the table
loads those and its proof names them: what the hybrid model asks for may change without a new check."""
import numpy as np
import pandas as pd
import pytest

from quantagent.factors import company_items as ci
from scripts import u0_company_items as script

GATES = ("second program on random stock-days", "twenty most extreme values read", "coverage of the scoring universe by year", "older reports by year", "same as daily_v4", "cut days")


def test_the_hybrid_model_accepts_both_result_files(tmp_path):
    """Its own functions read what this program writes; made-up values, the four days of its control 3."""
    hybrid = pytest.importorskip("quantagent.research.hybrid_sources", reason="the hybrid model is not on this branch")
    table, other = tmp_path / "company_events.parquet", tmp_path / "other.parquet"
    pd.DataFrame({"symbol": ["000001.SZ"]}).to_parquet(table)
    pd.DataFrame({"symbol": ["000002.SZ"]}).to_parquet(other)
    symbols, days = pd.Index(["000001.SZ", "600000.SH"]), ["2016-08-31", "2019-04-26", "2021-10-29", "2024-04-30"]
    pd.concat([pd.DataFrame({"symbol": symbols, "trade_date": pd.Timestamp(day), **{name: np.float32([n, np.nan]) for n, name in enumerate(ci.ITEMS)}}) for day in days]).to_parquet(tmp_path / script.REBUILT, index=False)
    cut = {"planned_cells_of_each_item": 7, "cells_compared": dict.fromkeys(ci.ITEMS, 7), "differences": {}, "filled": dict.fromkeys(ci.ITEMS, 3), "filled_on_the_day": dict.fromkeys(ci.ITEMS, 1)}
    name, digest = f"{ci.FOLDER}/company_events.parquet", ci.hash_file(table)
    code, registered = script.code_files(), {name: digest, script.RESTS: "r", "another/file": "x"}
    assert {"scripts/u0_company_items.py", "src/quantagent/factors/company_items.py"} <= set(code)
    columns = [*(n for n in ci.ITEMS if n != "days_since_report"), "days_since_report"]
    assert len(columns) == 60

    def said(outputs: dict, differences: dict) -> dict:
        script.write_proof(tmp_path, {"cuts": {day: {**cut, "differences": differences} for day in days}}, {script.RESTS: "r"}, outputs, code)
        return ci.json.loads((tmp_path / "proof.json").read_text())

    values = hybrid.proof(said({name: digest}, {}), tmp_path, columns, {name: digest}, registered, days, hybrid.BUILDERS["company"], code.get)
    on = hybrid.grid_on({values: columns}, symbols, pd.Timestamp(days[1]))
    assert on.shape == (60, 2) and on[:, 0].tolist() == [list(ci.ITEMS).index(n) for n in columns] and np.isnan(on[:, 1]).all()
    for outputs, differences, words in (({name: digest}, {"bp": 1}, "has not passed"), ({name: ci.hash_file(other)}, {}, "other files"), ({"not/registered": digest}, {}, "the files the study reads")):
        with pytest.raises(ValueError, match=words):
            hybrid.proof(said(outputs, differences), tmp_path, columns, {name: digest}, registered, days, hybrid.BUILDERS["company"], code.get)

    with pytest.raises(ValueError, match="not those of the commit"):                                      # another program than that of the commit it names
        hybrid.proof(said({name: digest}, {}), tmp_path, columns, {name: digest}, registered, days, hybrid.BUILDERS["company"], (code | {"scripts/u0_company_items.py": "0"}).get)

    judged = {"status": "JUDGED", "shares_at_the_end_of_2011": {}, "years": {str(y): {"passed": True} for y in range(2009, 2014)}}
    checks = {"table_sha256": digest, "C1": {"passed": True}, "C2": {"passed": True, "cuts": dict.fromkeys(days)}, "C3": {"passed": True, "pairs": 400, "kinds": dict.fromkeys("abcde", {"pairs": 50}), "seed": 1, "items": {}, "disagreements": []},
              "C4": {n: {"by_year": {str(y): 0.9 for y in script.YEARS}} for n in ci.ITEMS},
              "C5": {n: {"quantiles": {"2017": [-1.0, 0, 0, 0, 2.0]}, "extremes": [{"symbol": f"{k:06d}.SZ", "trade_date": "2017-03-01", "value": 9.0 + k}]} for k, n in enumerate(ci.ITEMS)}}
    read = script.most_extreme(checks["C5"]).assign(right="yes", cause="a loss").drop(columns="times").astype({"value": str})
    script.write_json(tmp_path / "gates.json", script.gates(checks, ci.json.loads((tmp_path / "proof.json").read_text()) | {"passed": True}, judged, read))
    gates = ci.json.loads((tmp_path / "gates.json").read_text())
    assert hybrid.gates_open(gates, table, GATES) == [] and hybrid.gates_open(gates, other, GATES) and hybrid.gates_open(gates, table, GATES[1:])
    assert hybrid.gates_open(ci.json.loads(ci.json.dumps(script.gates(checks, {"passed": False, "columns": {}}, judged, read), default=str)), table, GATES)
