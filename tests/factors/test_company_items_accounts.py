"""Which figures the table of the company measures is built from: the older reports count only in the report years that passed their judgement. In a file of its own,
because the proof of the table names the other tests of its program."""
import json

import numpy as np
import pandas as pd
import pytest

from quantagent.factors import company_items as ci
from scripts import u0_company_items as script
from tests.factors import test_company_items as small

KEYS = ["symbol", "report_period", "ann_date", "available_at"]


def _readings(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    out = pd.DataFrame([{"symbol": "000001.SZ", "report_period": pd.Timestamp(period), "ann_date": pd.Timestamp(period) + pd.Timedelta(days=60), "announcementId": number,
                         **dict.fromkeys(ci.FIGURES, value)} for period, number, value in rows])
    return out.assign(available_at=out["ann_date"] + pd.Timedelta(days=1))


@pytest.fixture
def data(tmp_path):
    def put(path: str, table: pd.DataFrame) -> None:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(tmp_path / path, index=False)

    (wrong, figure, read, _), = script.MISREAD
    later = _readings([("2014-12-31", wrong, read), ("2015-12-31", "later", 5.0)])
    for n, (reports, readings) in enumerate(zip(script.REPORTS, script.READINGS)):
        put(reports, later.iloc[[n]][KEYS])
        put(readings, later.iloc[[n]])
    rests = pd.DataFrame({"announcementId": ["later"], "field": ["revenue"], "printed": [5.0], "value": [55.0]})
    put(script.RESTS, rests)
    older, older_rests, judgement = script.OLDER
    put(older, _readings([("2009-12-31", "o9", 9.0), ("2010-12-31", "o10", 10.0), ("2011-12-31", "o11", 11.0)]))
    put(older_rests, rests.assign(announcementId="o10", printed=10.0, value=100.0))
    put(ci.READ_AGAIN[0], pd.DataFrame(columns=["symbol", "effective_date", "available_at", "notice_date", "total_shares", "listed_a_shares", "quality_status"]).astype({"available_at": "datetime64[ns]"}))

    def judged(*passed: int, status: str = "JUDGED", shares: bool = False) -> None:
        (tmp_path / judgement).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / judgement).write_text(json.dumps({"status": status, "years": {str(y): {"passed": y in passed} for y in (2009, 2010, 2011)}, "shares_at_the_end_of_2011": {"passed": shares}}))

    return tmp_path, judged


def test_the_older_reports_count_only_as_judged(data, monkeypatch):
    folder, judged = data
    monkeypatch.setattr(ci, "read_splits", lambda path: "the ex-days")
    judged()                                                                             # what the real judgement says: no year passed
    none = script.accounts(folder)
    assert set(none["readings"]["announcementId"]) == {script.MISREAD[0][0], "later"} and none["per_share_from"] == script.WITHOUT_2011 and none["splits"] == "the ex-days"
    assert none["readings"].set_index("announcementId").at["later", "revenue"] == 55.0 and len(none["reports"]) == 2
    assert none["readings"].set_index("announcementId").at[script.MISREAD[0][0], script.MISREAD[0][1]] == script.MISREAD[0][3]
    judged(2010, 2011, shares=True)
    two = script.accounts(folder)
    kept = two["readings"].set_index("announcementId")
    assert set(kept.index) == {*none["readings"]["announcementId"], "o10", "o11"} and kept.at["o10", "revenue"] == 100.0 and kept.at["o11", "revenue"] == 11.0
    assert two["per_share_from"] == ci.SPLITS_KNOWN != np.datetime64(script.WITHOUT_2011)
    judged(2010, status="OPEN")
    with pytest.raises(ValueError, match="not judged"):
        script.accounts(folder)


def test_the_additional_stock_days_are_drawn_from_their_own_kind_and_compared(monkeypatch):
    """The second program must see a value that is wrong only on the stock-days of one kind; random ones hardly ever fall there."""
    reports, readings, panel, shares, member, listed = small._world()
    daily = ci.Daily(ci.events(reports, readings, shares, small._splits(panel)), small._prices(panel, shares, member, listed))
    p, frames = daily.prices, {"reports": reports, "readings": readings, "shares": shares}
    kinds = {"one": np.zeros(p.universe.shape, bool), "two": np.zeros(p.universe.shape, bool)}
    row, column = np.nonzero(p.universe & (p.sessions >= "2019-01-01"))
    at = np.random.default_rng(5).choice(len(row), 9, replace=False)
    kinds["one"][row[at[:3]], column[at[:3]]] = kinds["two"][row[at[3:]], column[at[3:]]] = True
    monkeypatch.setattr(script, "share_starts", lambda prices: iter(kinds.items()))
    monkeypatch.setattr(script, "PAIRS", 5)
    monkeypatch.setattr(script, "OF_A_KIND", 4)
    fine = script.against_the_plain_program(daily, frames, member)
    assert fine["disagreements"] == [] and fine["kinds"] == {"one": {"stock_days": 3, "pairs": 3}, "two": {"stock_days": 6, "pairs": 4}}

    class Wrong:
        prices = p

        @staticmethod
        def item(name: str) -> np.ndarray:
            return np.where(kinds["one"] | kinds["two"], -7.0, daily.item(name)) if name == "share_growth_20" else daily.item(name)

    found = script.against_the_plain_program(Wrong, frames, member)
    assert not found["passed"] and found["items"]["share_growth_20"]["disagree"] == 7 and found["items"]["bp"]["disagree"] == 0
