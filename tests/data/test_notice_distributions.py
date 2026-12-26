"""Dividends read by hand for a stock whose factor page is empty."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import notice_distributions as notices
from quantagent.data.ashare.sources import SinaSource


def test_the_shipped_table_gives_the_factor_steps_of_the_notices():
    rows, searched = notices.load_notice_distributions()
    assert rows.groupby("symbol")["cash_dividend_per_share"].apply(list).to_dict() == {"689009.SH": [0.2835, 1.131, 0.42073, 1.23852]}
    closes = pd.DataFrame({"symbol": "689009.SH", "trade_date": pd.to_datetime(["2026-08-05", "2026-08-06", "2026-08-07"]), "close": [42.26, 42.60, 40.09]})
    page = notices.factor_pages(rows, searched, closes)
    assert page["effective_date"].tolist() == [pd.Timestamp("2026-08-05"), pd.Timestamp("2026-08-07")]     # the older ones lie before the closes
    assert page["hfq_factor"].tolist() == pytest.approx([1.0, 42.60 / (42.60 - 1.22317)])
    assert notices.factor_pages(rows, searched, closes.assign(symbol="600000.SH")).empty


def test_each_step_starts_from_the_level_of_the_one_before():
    rows, searched = notices.load_notice_distributions()
    closes = pd.DataFrame({"symbol": "689009.SH", "trade_date": pd.to_datetime(["2024-05-23", "2025-06-12", "2025-10-30", "2026-08-06"]), "close": [30.0, 60.0, 65.0, 42.60]})
    steps = [30.0 / (30.0 - 0.2798), 60.0 / (60.0 - 1.116), 65.0 / (65.0 - 0.41873), 42.60 / (42.60 - 1.22317)]
    assert notices.factor_pages(rows, searched, closes)["hfq_factor"].tolist() == pytest.approx([1.0, *np.cumprod(steps)])
    with pytest.raises(ValueError, match="two ex-days since the close of 2025-06-12"):              # not a day of trading between them
        notices.factor_pages(rows, searched, closes[closes["trade_date"] != "2025-10-30"])


def test_the_day_of_the_search_is_known_and_the_next_is_not():
    until = notices.searched_until(pd.Series({"A": "2026-12-26T15:59:00+00:00", "B": "2026-12-26T16:00:00+00:00"}, dtype=object))
    assert until.to_dict() == {"A": pd.Timestamp("2026-12-26"), "B": pd.Timestamp("2026-12-27")}


@pytest.mark.parametrize("changes,problem", [
    ({"ex_date": "2026-08-07"}, "listed twice"), ({"ex_date": None}, "no ex-day"), ({"cash_dividend_per_share": 0.0}, "no amount"),
    ({"reference_cash_per_share": 1.2}, "reference amount"), ({"reference_cash_per_share": None}, "reference amount"),
    ({"stock_dividend_ratio": 0.5}, "nothing reads"), ({"ex_date": "2025-06-01"}, "announced after"), ({"source": {}}, "no document"), ({"ex_date": "2027-02-01", "source": {"date": "2027-01-04"}}, "searched before")])
def test_a_doubtful_table_is_refused(tmp_path, changes, problem):
    said = copy.deepcopy(json.loads(notices.TABLE.read_text(encoding="utf-8")))
    row = said["stocks"]["689009.SH"]["distributions"][1]
    row.update({**changes, "source": {**row["source"], **changes["source"]} if changes.get("source") else changes.get("source", row["source"])})
    path = tmp_path / "table.json"
    path.write_text(json.dumps(said))
    with pytest.raises(ValueError, match=problem):
        notices.load_notice_distributions(path)


@pytest.mark.parametrize("text,answer", [
    ('var sh689009hfq={"total":0, "data":[]}\n/* x */', "EMPTY"), ("access denied", "TRANSIENT"), ("", "TRANSIENT"),
    ('{"error": "busy"}', "TRANSIENT"), ('{"total":1,"data":[{"d":"2026-01-05","f":"x"}]}', "PERMANENT")])
def test_only_an_empty_list_of_factors_says_that_there_are_none(text, answer):
    outcome = SimpleNamespace(ok=True, text=text, retrieved_at="2026-12-26T09:30:00+00:00", retry_class="OK", error="", endpoint="u", http_status=200)
    assert SinaSource(SimpleNamespace(get=lambda url: outcome)).adjust_factors("689009.SH").retry_class == answer
