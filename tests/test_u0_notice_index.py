"""The notice-index download: completeness within the site's limits, resume, refusal."""
from __future__ import annotations

import datetime as dt
import fcntl
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import requests as ni_requests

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
    """100 pages at most, then page 1 again; a company list above 50 is ignored; of two ids
    of one code in a list only the later one counts."""

    def __init__(self, notices, listed=(), status=200):
        self.notices, self.listed, self.status, self.sent = notices, listed, status, []

    def request(self, method, url, data=None, **_):
        self.sent.append(data)
        if self.status != 200:
            return Answer({}, self.status)
        if method == "GET":
            return Answer({"stockList": [{"code": c, "orgId": o} for c, o in self.listed]})
        lo, hi = data["seDate"].split("~")
        rows = [n for n in self.notices
                if n.get("tab", "fulltext") == data["tabName"] and lo <= n["day"] <= hi
                and (data["plate"] == n["plate"]
                     or (data["tabName"] == "relation" and not data["plate"] and n["plate"] == "sz"))]
        wanted = [s for s in data["stock"].split(";") if s]
        if 0 < len(wanted) <= 50:
            kept = dict(s.split(",") for s in wanted)
            rows = [n for n in rows if kept.get(n["secCode"]) == n["orgId"]]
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
    return ni.Site(fake, per_second=1, marker=tmp_path / "HOST_REFUSED.json", **how)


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


@pytest.mark.parametrize("status, sent", [(403, 1), (429, 1), (555, 1), (500, 5)])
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
    assert slept == [60, 1.0]


def test_at_most_one_request_a_second(ni, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="1 request a second"):
        ni.Site(None, per_second=1.5, marker=tmp_path / "m")
    asked = []

    class Stop(Exception):
        pass

    def site(session, *, per_second, marker):
        asked.append(per_second)
        raise Stop

    monkeypatch.setattr(ni, "Site", site)
    with pytest.raises(Stop):
        ni.main(["fetch", "--allow-network", "--start", "2012-01-01", "--end", "2012-01-31",
                 "--refusal-marker", str(tmp_path / "m")])
    assert asked == [1.0]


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


def test_a_month_with_none_stated_is_asked_once_more(ni, tmp_path):
    lo, hi = dt.date(2012, 1, 1), dt.date(2012, 1, 31)
    fake = FakeSite(notices("2012-01-05", 7, 2))
    ni.fetch(site_of(ni, fake, tmp_path), tmp_path, lo, hi, seed=None)        # sh states 0 twice
    assert sum(q["plate"] == "sh" for q in fake.sent if q) == 2
    assert "zero_asked_again" in record(tmp_path, "sh_201201")
    assert "zero_asked_again" not in record(tmp_path, "bj_201201")
    again = FakeSite([])
    ni.fetch(site_of(ni, again, tmp_path), tmp_path, lo, hi, seed=None)
    assert again.sent == []


def test_a_false_zero_is_fetched_again_and_the_first_answer_kept(ni, tmp_path):
    """A finished window of the earlier program (no note of a second question) that stated 0."""
    lo, hi = dt.date(2012, 1, 1), dt.date(2012, 1, 31)
    ni.fetch(site_of(ni, FakeSite([]), tmp_path), tmp_path, lo, hi, seed=None)
    path = tmp_path / "raw/sz_201201.json"
    old = json.loads(path.read_text())
    del old["zero_asked_again"]
    path.write_text(json.dumps(old))
    ni.fetch(site_of(ni, FakeSite(notices("2012-01-05", 7, 2)), tmp_path), tmp_path, lo, hi, seed=None)
    assert record(tmp_path, "sz_201201")["stated"] == 7
    kept = sorted(p.name.split("_", 1)[1] for p in (tmp_path / "raw/superseded").iterdir())
    assert kept == ["sz_201201.json", "sz_201201.jsonl.gz"]


def test_a_cut_off_line_of_the_company_log_is_left_out(ni, tmp_path):
    log = tmp_path / "companies.jsonl"
    log.write_text('["000001", "a"]\n["0000')
    assert ni.logged_companies(log) == {("000001", "a")}
    ni.add_to_log(log, [("000002", "b")])
    assert ni.logged_companies(log) == {("000001", "a"), ("000002", "b")}
    log.write_text('["000001", "a"]\n["0000["000003", "c"]\n')     # glued by an earlier program
    assert ni.logged_companies(log) == {("000001", "a")}


def test_the_quiet_hours_are_wired_in(ni, tmp_path, monkeypatch):
    reasons, slept = iter(["weekday morning", None]), []
    monkeypatch.setattr(ni, "quiet_reason", lambda now: next(reasons))
    site = ni.Site(FakeSite([]), per_second=1, marker=tmp_path / "m", sleep=slept.append)
    site.call("GET", "u", "stockList")
    assert slept == [60]


def test_retries_wait_longer_each_time_and_success_resets_the_count(ni, tmp_path):
    class Flaky(FakeSite):
        def __init__(self):
            super().__init__([])
            self.statuses = iter([500, 500, 500, 500, 200] * 2)

        def request(self, method, url, data=None, **how):
            self.status = next(self.statuses)
            return super().request(method, url, data, **how)

    now, slept, gates = [0.0], [], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    site = site_of(ni, Flaky(), tmp_path, gate=lambda: gates.append(1), sleep=sleep, clock=lambda: now[0])
    site.call("GET", "u", "stockList")
    site.call("GET", "u", "stockList")
    assert not (tmp_path / "HOST_REFUSED.json").exists()
    assert len(gates) == site.requests == 10                     # every attempt passes the gate and the pacing
    assert slept == [5, 10, 20, 40, 1.0, 5, 10, 20, 40]


def test_a_company_group_beyond_the_page_limit_is_split(ni, tmp_path):
    """5,000 notices on a day, 4,000 of them of the first 50 companies."""
    rows = notices("2019-04-29", 4000, 50)
    rows += [dict(r, announcementId=f"b{i}", secCode=f"{301000 + i % 50:06d}", orgId=f"o{i % 50}")
             for i, r in enumerate(notices("2019-04-29", 1000, 50))]
    fake = FakeSite(rows, listed=sorted({(r["secCode"], r["orgId"]) for r in rows}))
    ni.fetch(site_of(ni, fake, tmp_path), tmp_path, dt.date(2019, 4, 1), dt.date(2019, 4, 30), seed=None)
    assert record(tmp_path, "sz_201904")["unique_ids"] == 5000
    assert 25 in {len(q["stock"].split(";")) for q in fake.sent if q and q["stock"]}


def test_a_crash_within_a_window_leaves_no_window_file(ni, tmp_path):
    rows = notices("2012-01-05", 70, 4)
    del rows[40]["announcementId"]                               # page 2 cannot be read
    with pytest.raises(KeyError):
        ni.fetch(site_of(ni, FakeSite(rows), tmp_path), tmp_path, dt.date(2012, 1, 1), dt.date(2012, 1, 31),
                 seed=None)
    assert not (tmp_path / "raw/sz_201201.jsonl.gz").exists() and not (tmp_path / "raw/sz_201201.json").exists()
    assert (tmp_path / "raw/sz_201201.jsonl.gz.part").exists()


def test_a_second_process_is_locked_out(ni, tmp_path):
    (tmp_path / "raw").mkdir()
    with open(tmp_path / "raw/.fetch.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fake = FakeSite([])
        with pytest.raises(BlockingIOError):
            ni.fetch(site_of(ni, fake, tmp_path), tmp_path, dt.date(2012, 1, 1), dt.date(2012, 1, 31), seed=None)
        assert fake.sent == []


def test_companies_of_the_seed_are_asked(ni, tmp_path):
    import pandas as pd

    seed = tmp_path / "seed.parquet"
    pd.DataFrame({"secCode": ["600000", "T00018"], "orgId": ["gssh0600000", "x"]}).to_parquet(seed)
    (tmp_path / "raw").mkdir()
    got = ni.known_companies(site_of(ni, FakeSite([], listed=[("000001", "a")]), tmp_path), tmp_path / "raw", seed)
    assert got == {("600000", "gssh0600000"), ("000001", "a")}


def test_the_second_tab_has_its_own_folder_and_asks_beijing_by_name(ni, tmp_path):
    """An empty plate returns Shenzhen only there; without a second question Beijing is lost."""
    rows = [dict(r, tab="relation", announcementId="r" + r["announcementId"]) for r in notices("2012-01-05", 5, 2)]
    beijing = [dict(r, tab="relation", announcementId="b" + r["announcementId"])
               for r in notices("2012-01-05", 2, 1, plate="bj")]
    fake = FakeSite(rows + beijing + notices("2012-01-05", 3, 2))
    ni.fetch(site_of(ni, fake, tmp_path), tmp_path, dt.date(2012, 1, 1), dt.date(2012, 1, 31), seed=None,
             tab="relation")
    got = json.loads((tmp_path / "raw_relation/all_201201.json").read_text())
    assert (got["stated"], got["unique_ids"], got["tab"]) == (5, 5, "relation")
    assert json.loads((tmp_path / "raw_relation/bj_201201.json").read_text())["unique_ids"] == 2
    assert not (tmp_path / "raw").exists()
    assert {(q["tabName"], q["plate"]) for q in fake.sent if q} == {("relation", ""), ("relation", "bj")}


def test_a_code_with_two_ids_is_asked_in_two_lists(ni, tmp_path):
    """The stale id sorts after the right one; in one list it would hide the company."""
    listed = [(f"{300000 + i:06d}", f"gssz{i}") for i in range(210)] + [("300105", "gssz9999")]
    fake = FakeSite(notices("2019-04-29", 6300, 210), listed=listed)
    ni.fetch(site_of(ni, fake, tmp_path), tmp_path, dt.date(2019, 4, 1), dt.date(2019, 4, 30), seed=None)
    got = record(tmp_path, "sz_201904")
    assert (got["stated"], got["unique_ids"], got["complete"]) == (6300, 6300, True)
    lists = [dict(x.split(",") for x in q["stock"].split(";")) for q in fake.sent if q and q["stock"]]
    assert all(len(x) == len(q["stock"].split(";")) for x, q in
               zip(lists, [q for q in fake.sent if q and q["stock"]]))
    assert {x["300105"] for x in lists if "300105" in x} == {"gssz105", "gssz9999"}


class Text(Answer):
    def json(self):
        raise ValueError("not json")


class Fails:
    def __init__(self, what):
        self.what, self.sent = what, 0

    def request(self, *_, **__):
        self.sent += 1
        if self.what == "down":
            raise ni_requests.ConnectionError("down")
        return Text(None) if self.what == "page" else Answer({}, self.what)


@pytest.mark.parametrize("what, marked", [(555, True), (403, True), ("page", True), ("down", False)])
def test_the_gap_fetch_stops_at_the_first_refusal(ni, tmp_path, what, marked):
    fake = Fails(what)
    site = ni.OneTry(fake, per_second=1, marker=tmp_path / "HOST_REFUSED.json", gate=lambda: None,
                     sleep=lambda _: None)
    with pytest.raises(ni.Refused):
        site.call("POST", "u", "totalAnnouncement", {})
    assert fake.sent == 1 and (tmp_path / "HOST_REFUSED.json").exists() == marked


@pytest.mark.parametrize("status", [201, 302, 500, 555])
def test_the_gap_fetch_takes_nothing_but_a_200(ni, tmp_path, status):
    """The body looks like an answer; the status is not one."""
    class Looks:
        def request(self, *_, **__):
            return Answer({"totalAnnouncement": 0, "announcements": None}, status)

    site = ni.OneTry(Looks(), per_second=1, marker=tmp_path / "HOST_REFUSED.json", gate=lambda: None,
                     sleep=lambda _: None)
    with pytest.raises(ni.Refused, match=str(status)):
        site.call("POST", "u", "totalAnnouncement", {})
