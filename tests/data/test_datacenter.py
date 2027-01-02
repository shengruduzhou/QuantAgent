"""A paged answer of Eastmoney's datacenter is whole or refused."""

from __future__ import annotations

import pytest

from quantagent.data.ashare import datacenter
from quantagent.data.ashare.datacenter import DatacenterError, fetch_rows

ROWS = [{"CODE": f"{i:02d}", "DAY": "d"} for i in range(5)]


class _Vendor:
    """Serves ROWS in pages of two; ``broken`` changes the answer to the question of that number."""

    def __init__(self, broken=lambda number, result: result, no_rows: int | None = None):
        self.broken, self.no_rows, self.asked = broken, no_rows, 0

    def get_json(self, url, params):
        self.asked += 1
        if self.no_rows:
            return type("Outcome", (), {"ok": True, "payload": {"result": None, "code": self.no_rows, "message": "no data"}})()
        rows = ROWS
        if ">" in params["filter"]:
            rows = [r for r in ROWS if r["CODE"] > params["filter"].split('"')[1]]
        first = 2 * (int(params["pageNumber"]) - 1)
        result = self.broken(self.asked, {"count": len(rows), "data": rows[first:first + 2]})
        return type("Outcome", (), {"ok": True, "payload": {"result": result}})()


@pytest.fixture(autouse=True)
def pages_of_two(monkeypatch):
    monkeypatch.setattr(datacenter, "PAGE_SIZE", 2)


@pytest.mark.parametrize("key", [("CODE",), ("CODE", "DAY")])
def test_every_page_is_read(key):
    vendor = _Vendor()
    assert fetch_rows(vendor, "R", ("CODE", "DAY"), "(A=1)", key) == ROWS and vendor.asked == 3


def _on(number: int, **change):
    return lambda asked, result: {**result, **change} if asked == number else result


@pytest.mark.parametrize("key, broken, problem", [
    (("CODE", "DAY"), _on(2, count=6), "declared 5 rows, now 6"),
    (("CODE",), _on(2, count=9), "declared 5 rows, now 11"),
    (("CODE", "DAY"), _on(2, data=[]), "got 2"),
    (("CODE", "DAY"), _on(3, data=ROWS[3:5]), "declared 5 rows, got 6"),
    (("CODE", "DAY"), _on(2, data=ROWS[:2]), "2 duplicate records")])
def test_an_answer_that_is_not_whole_is_refused(key, broken, problem):
    with pytest.raises(DatacenterError, match=problem):
        fetch_rows(_Vendor(broken), "R", ("CODE", "DAY"), "(A=1)", key)


def test_no_rows_count_as_an_answer_only_when_expected_and_said_by_the_vendor():
    assert fetch_rows(_Vendor(no_rows=9201), "R", ("CODE",), "", ("CODE",), empty_ok=True) == []
    for vendor, empty_ok in ((_Vendor(no_rows=9201), False), (_Vendor(no_rows=500), True)):
        with pytest.raises(DatacenterError):
            fetch_rows(vendor, "R", ("CODE",), "", ("CODE",), empty_ok=empty_ok)


@pytest.mark.parametrize("change", [{"count": None}, {"count": "5"}, {"count": 1e9}, {"count": 10 ** 9}, {"count": -1}, {"count": True}, {"data": "rows"},
                                    {"data": [1, 2]}, {"data": [{"CODE": "00"}, {"CODE": "01"}]}])
def test_an_answer_of_another_shape_is_refused_at_once(change):
    vendor = _Vendor(lambda number, result: {**result, **change})
    with pytest.raises(DatacenterError):
        fetch_rows(vendor, "R", ("CODE", "DAY"), "(A=1)", ("CODE", "DAY"))
    assert vendor.asked == 1


@pytest.mark.parametrize("payload", [[1], "text", {"result": [1]}, {"result": "text"}])
def test_an_answer_that_is_no_object_is_refused(payload):
    class Odd:
        def get_json(self, url, params):
            return type("Outcome", (), {"ok": True, "payload": payload})()
    with pytest.raises(DatacenterError):
        fetch_rows(Odd(), "R", ("CODE",), "", ("CODE",), empty_ok=True)
