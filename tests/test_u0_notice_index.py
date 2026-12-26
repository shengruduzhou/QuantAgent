"""The notice-index download: completeness within the site's limits, resume, refusal."""
from __future__ import annotations

import datetime as dt
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JST = dt.timezone(dt.timedelta(hours=9))


@pytest.fixture(scope="module")
def ni():
    spec = importlib.util.spec_from_file_location("u0_notice_index", REPO / "scripts/u0_notice_index.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["u0_notice_index"] = module
    spec.loader.exec_module(module)
    return module


class Answer:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body


class FakeSite:
    """100 pages at most, then page 1 again; a company list above 50 is ignored."""

    def __init__(self, notices, listed=(), status=200):
        self.notices, self.listed, self.status, self.sent = notices, listed, status, []

    def request(self, method, url, data=None, **_):
        self.sent.append(data)
        if self.status != 200:
            return Answer({}, self.status)
        if method == "GET":
            return Answer({"stockList": [{"code": c, "orgId": o} for c, o in self.listed]})
        lo, hi = data["seDate"].split("~")
        rows = [n for n in self.notices if n["plate"] == data["plate"] and lo <= n["day"] <= hi]
        wanted = [s for s in data["stock"].split(";") if s]
        if 0 < len(wanted) <= 50:
            codes = {s.split(",")[0] for s in wanted}
            rows = [n for n in rows if n["secCode"] in codes]
        if data["sortName"]:
            rows = sorted(rows, key=lambda n: n["secCode"], reverse=data["sortType"] == "desc")
        page = int(data["pageNum"])
        page = page if page <= 100 else 1
        return Answer({"totalAnnouncement": len(rows), "announcements": rows[(page - 1) * 30:page * 30] or None})


def notices(day, count, companies, plate="sz"):
    return [{"announcementId": f"{day}-{i}", "secCode": f"{300000 + i % companies:06d}",
             "orgId": f"gssz{i % companies}", "plate": plate, "day": day} for i in range(count)]


def site_of(ni, fake, tmp_path, **how):
    how = {"gate": lambda: None, "sleep": lambda _: None, **how}
    return ni.Site(fake, per_second=2, marker=tmp_path / "HOST_REFUSED.json", **how)


def record(tmp_path, name):
    return json.loads((tmp_path / "raw" / f"{name}.json").read_text())


def test_order_of_windows(ni):
    jobs = ni.windows(dt.date(2012, 1, 1), dt.date(2026, 12, 25))
    assert jobs[0] == ("sh", dt.date(2019, 1, 1), dt.date(2019, 1, 31))
    months = [f"{lo:%Y%m}" for _, lo, _ in jobs[::3]]
    assert months[79:81] == ["202508", "201201"] and months[163:165] == ["201812", "202509"]
    assert jobs[-1] == ("bj", dt.date(2026, 12, 1), dt.date(2026, 12, 25))
    assert len(jobs) == 3 * len(set(months)) == 3 * 180


def test_small_month_is_complete_and_never_asked_again(ni, tmp_path):
    fake = FakeSite(notices("2012-01-05", 70, 4))
    ni.fetch(site_of(ni, fake, tmp_path), tmp_path, dt.date(2012, 1, 1), dt.date(2012, 1, 31), seed=None)
    got = record(tmp_path, "sz_201201")
    assert (got["stated"], got["unique_ids"], got["complete"], got["by"]) == (70, 70, True, "month")
    with gzip.open(tmp_path / "raw/sz_201201.jsonl.gz", "rt") as handle:
        assert sum(len(json.loads(x)["answer"]["announcements"]) for x in handle) == 70
    assert record(tmp_path, "bj_201201")["stated"] == 0
    again = FakeSite([])
    ni.fetch(site_of(ni, again, tmp_path), tmp_path, dt.date(2012, 1, 1), dt.date(2012, 1, 31), seed=None)
    assert again.sent == []


def test_day_beyond_the_page_limit_is_asked_by_company_lists(ni, tmp_path):
    """3,600 notices of 120 companies on one day; the site's own list names only half of them."""
    fake = FakeSite(notices("2019-04-29", 3600, 120), listed=[(f"{300000 + i:06d}", f"gssz{i}") for i in range(60)])
    ni.fetch(site_of(ni, fake, tmp_path), tmp_path, dt.date(2019, 4, 1), dt.date(2019, 4, 30), seed=None)
    got = record(tmp_path, "sz_201904")
    assert (got["stated"], got["unique_ids"], got["complete"], got["by"]) == (3600, 3600, True, "day")
    assert max(len(q["stock"].split(";")) for q in fake.sent if q and q["stock"]) == 50
    logged = (tmp_path / "raw/companies.jsonl").read_text().splitlines()
    assert len(logged) == 60


def test_a_difference_is_recorded_and_not_asked_again(ni, tmp_path):
    rows = notices("2012-01-05", 10, 2)
    rows[1] = dict(rows[0])                                  # the site states one more than it holds
    ni.fetch(site_of(ni, FakeSite(rows), tmp_path), tmp_path, dt.date(2012, 1, 1), dt.date(2012, 1, 31), seed=None)
    got = record(tmp_path, "sz_201201")
    assert (got["complete"], got["short_by"], got["days_short"]) == (False, 1, {"2012-01-05": 1})
    lo, hi = dt.date(2012, 1, 1), dt.date(2012, 1, 31)
    assert ni.finished(tmp_path / "raw/sz_201201.json", lo, hi, retry_short=False)
    assert not ni.finished(tmp_path / "raw/sz_201201.json", lo, hi, retry_short=True)


def test_a_window_still_open_when_fetched_is_asked_again(ni, tmp_path):
    path = tmp_path / "w.json"
    lo, hi = dt.date(2026, 12, 1), dt.date(2026, 12, 25)
    path.write_text(json.dumps({"window": [str(lo), str(hi)], "complete": True,
                                "started_at": "2026-12-25T10:00:00+00:00"}))
    assert not ni.finished(path, lo, hi, retry_short=False)
    path.write_text(json.dumps({"window": [str(lo), str(hi)], "complete": True,
                                "started_at": "2026-12-25T16:30:00+00:00"}))     # 26 December in Beijing
    assert ni.finished(path, lo, hi, retry_short=False)
    assert not ni.finished(path, lo, dt.date(2026, 12, 31), retry_short=False)


@pytest.mark.parametrize("status, sent", [(403, 1), (429, 1), (500, 5)])
def test_refusal_stops_and_leaves_the_marker(ni, tmp_path, status, sent):
    fake = FakeSite([], status=status)
    with pytest.raises(ni.Refused):
        ni.fetch(site_of(ni, fake, tmp_path), tmp_path, dt.date(2012, 1, 1), dt.date(2012, 1, 31), seed=None)
    assert len(fake.sent) == sent and (tmp_path / "HOST_REFUSED.json").exists()
    after = FakeSite([])
    with pytest.raises(ni.Refused):
        ni.fetch(site_of(ni, after, tmp_path), tmp_path, dt.date(2012, 1, 1), dt.date(2012, 1, 31), seed=None)
    assert after.sent == []
    assert not list((tmp_path / "raw").glob("*_201201.json"))


def test_pacing_and_pause(ni, tmp_path):
    now, slept, reasons = [100.0], [], iter(["morning", None, None])

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    site = site_of(ni, FakeSite([], listed=[]), tmp_path, gate=lambda: next(reasons), sleep=sleep,
                   clock=lambda: now[0])
    site.call("GET", "u", "stockList")
    site.call("GET", "u", "stockList")
    assert slept == [60, 0.5]
    with pytest.raises(SystemExit):
        ni.Site(None, per_second=3, marker=tmp_path / "m")


def test_no_requests_on_weekday_mornings(ni, monkeypatch):
    monkeypatch.setattr(ni, "paused_reason", lambda now: None)
    monday = dt.datetime(2026, 12, 28, 6, 0, tzinfo=JST)
    assert ni.quiet_reason(monday)
    assert ni.quiet_reason(monday.replace(hour=5, minute=44)) is None
    assert ni.quiet_reason(monday.replace(hour=8)) is None
    assert ni.quiet_reason(monday - dt.timedelta(days=1)) is None        # Sunday


def test_network_needs_the_flag(ni):
    with pytest.raises(SystemExit, match="allow-network"):
        ni.main(["fetch", "--start", "2012-01-01", "--end", "2012-01-31"])
