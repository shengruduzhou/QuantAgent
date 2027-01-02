"""Index of all company notices on cninfo (巨潮资讯网): publishing time, category codes, title.

``fetch`` downloads the index only, no documents. One window is one exchange and one
calendar month; its raw answers are one gzip JSON-lines file with a record beside it.

The site shows at most 100 pages of 30 rows to a query and then repeats page 1
(measured 2026-12-26), so a month above 3000 rows is asked by day and a day above 3000
rows by lists of companies. A list above 50 companies is silently ignored (measured:
50 honoured, 60 not). A window is complete when the distinct notice ids are as many as
the site stated; otherwise the difference is recorded. A Shanghai or Shenzhen month with
none stated is asked once more at the end. Raw files that are replaced are kept in
raw/superseded/.

``--tab relation`` fetches the site's second tab (records of meetings with investors) into
raw_relation/. On that tab the plate values "sh" and "sz" return nothing, and an empty
plate returns Shenzhen only: Beijing has to be asked by name (measured 2026-12-27, when the
first pass turned out to hold no Beijing record). So a month is two windows: "all_YYYYMM"
(plate empty; the name is older than the finding) and "bj_YYYYMM". No Shanghai record was
found under any plate or column. The stamp is the time of publication; the day of a meeting
in a title is not.

``gap-fetch --pairs configs/notice_gap_pairs.csv`` asks again only for the companies and days
that our own company lists hid (``notice_gap``): one list per day, each code once, with one
company that has rows that day as a control. It stops at the first answer that is not one,
writes new files into raw_gap/ and changes nothing that is there.

One process, one connection, every request through ``cninfo_door`` (one pace and one count
a day for all programs). No requests on weekdays 05:45-08:00 Tokyo time or while the morning
job needs cninfo. A 403, 429 or 555, or five failures in a row, writes the shared
HOST_REFUSED.json and stops (exit code 5); a closed door stops too (75).

The site's text is untrusted data: it is stored, never interpreted.
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests

from quantagent.data.ashare import cninfo_door, notice_gap
from quantagent.data.ashare.fetch_window import JST, paused_reason, record_refusal, refusal

DATA = Path("/home/shanhefu/QuantAgent/runtime/data/u0")
ROOT = DATA / "notice_index"
MARKER = DATA / "fundamentals/_raw/HOST_REFUSED.json"
SEED = DATA / "fundamentals/v6_20261226a/announcements.parquet"      # company codes and ids only
QUERY_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
COMPANIES_URL = "https://www.cninfo.com.cn/new/data/szse_stock.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-crawler",
           "Accept": "application/json", "X-Requested-With": "XMLHttpRequest"}
PLATES = ("sh", "sz", "bj")
PREFIXES = {"sh": ("60", "68", "90"), "sz": ("0", "2", "3"), "bj": ("4", "8", "92")}
PREFIXES["all"] = PREFIXES["sh"] + PREFIXES["sz"] + PREFIXES["bj"]
#: tab of the site -> (raw folder, exchanges asked one by one)
TABS = {"fulltext": ("raw", PLATES), "relation": ("raw_relation", ("all", "bj"))}
PAGE_SIZE = 30
MAX_PAGES = 100
REACHABLE = PAGE_SIZE * MAX_PAGES
GROUP = 50
BEIJING = dt.timezone(dt.timedelta(hours=8))
#: download order; a day outside these ranges is never asked for
ORDER = (("2019-01-01", "2025-08-31"), ("2012-01-01", "2018-12-31"), ("2025-09-01", "2099-12-31"))


class Refused(RuntimeError):
    """The host refused us: nothing more is sent."""


def say(message: str) -> None:
    print(f"{dt.datetime.now(JST).isoformat(timespec='seconds')} {message}", flush=True)


def quiet_reason(now: dt.datetime) -> str | None:
    """Why nothing may be sent at ``now``."""
    now = now.astimezone(JST)
    if now.weekday() < 5 and dt.time(5, 45) <= now.time() < dt.time(8, 0):
        return "weekday morning 05:45-08:00 Tokyo"
    return paused_reason(now)


class Site:
    """Paced requests with the pause and refusal rules."""

    def __init__(self, session, *, per_second: float, marker: Path,
                 gate=lambda: quiet_reason(dt.datetime.now(JST)), sleep=time.sleep, clock=time.monotonic):
        if not 0 < per_second <= 1:
            raise SystemExit("this download is limited to 1 request a second")
        self.session, self.marker, self.gate, self.sleep, self.clock = session, marker, gate, sleep, clock
        self.interval = 1.0 / per_second
        self.last = float("-inf")
        self.failures = 0
        self.requests = 0

    def _wait(self) -> None:
        said = None
        while True:
            if known := refusal(self.marker):
                raise Refused(f"{self.marker}: {known.get('reason')} at {known.get('at')}")
            if not (reason := self.gate()):
                break
            if reason != said:
                say(f"PAUSED {reason}")
            said = reason
            self.sleep(60)
        if said:
            say("RESUMED")
        left = self.last + self.interval - self.clock()
        if left > 0:
            self.sleep(left)
        self.last = self.clock()

    def _refuse(self, reason: str) -> None:
        if not refusal(self.marker):
            self.marker.parent.mkdir(parents=True, exist_ok=True)
            record_refusal(self.marker, f"notice-index: {reason}")
        raise Refused(reason)

    def call(self, method: str, url: str, needs: str, data: dict | None = None) -> dict:
        while True:
            self._wait()
            self.requests += 1
            try:
                answer = cninfo_door.ask(self.session.request, method, url, data=data, headers=HEADERS, timeout=40,
                                         allow_redirects=False)
                if answer.status_code != 200:
                    raise ValueError(f"HTTP {answer.status_code}")
                body = answer.json()
                if not isinstance(body, dict) or needs not in body:
                    raise ValueError(f"answer without {needs}")
            except cninfo_door.Refused as exc:
                self._refuse(str(exc))
            except (requests.RequestException, ValueError) as exc:
                self.failures += 1
                say(f"FAILED {self.failures}/5 {type(exc).__name__}: {str(exc)[:120]}")
                if self.failures >= 5:
                    self._refuse(f"five failures in a row, last {type(exc).__name__}: {str(exc)[:120]}")
                self.sleep(5 * 2 ** (self.failures - 1))
                continue
            self.failures = 0
            return body


def pair_of(code, org) -> tuple[str, str] | None:
    """A company as the query takes it; anything of another shape is left out."""
    code, org = str(code or ""), str(org or "")
    if re.fullmatch(r"\d{6}", code) and re.fullmatch(r"[A-Za-z0-9]+", org):
        return code, org
    return None


class Window:
    """One exchange and one span of days, with everything the site answered."""

    def __init__(self, site: Site, plate: str, lo: dt.date, hi: dt.date, companies: set, out, tab: str = "fulltext"):
        self.site, self.plate, self.lo, self.hi, self.companies, self.out = site, plate, lo, hi, companies, out
        self.tab = tab
        self.ids: set[str] = set()
        self.pairs: set[tuple[str, str]] = set()
        self.rows = 0

    def ask(self, span: str, page: int, seen: set, *, sort: str = "", stocks=()) -> dict:
        data = {"pageNum": str(page), "pageSize": str(PAGE_SIZE), "column": "szse", "tabName": self.tab,
                "plate": "" if self.plate == "all" else self.plate, "stock": ";".join(f"{c},{o}" for c, o in stocks), "searchkey": "",
                "secid": "", "category": "", "trade": "", "seDate": span,
                "sortName": "code" if sort else "", "sortType": sort, "isHLtitle": "false"}
        body = self.site.call("POST", QUERY_URL, "totalAnnouncement", data)
        asked = {k: data[k] for k in ("seDate", "pageNum", "sortName", "sortType", "stock")}
        self.out.write(json.dumps({"query": asked, "retrieved_at": utc_now(), "answer": body},
                                  ensure_ascii=False, separators=(",", ":")) + "\n")
        for row in body.get("announcements") or []:
            ident = str(row["announcementId"])
            seen.add(ident)
            self.ids.add(ident)
            self.pairs.add((ident, str(row.get("secCode"))))
            self.rows += 1
            if company := pair_of(row.get("secCode"), row.get("orgId")):
                self.companies.add(company)
        return body

    def pages(self, span: str, first: dict, seen: set, **how) -> None:
        total = int(first.get("totalAnnouncement") or 0)
        for page in range(2, min(MAX_PAGES, -(-total // PAGE_SIZE)) + 1):
            self.ask(span, page, seen, **how)

    def sorted_pass(self, span: str, direction: str, seen: set) -> None:
        self.pages(span, self.ask(span, 1, seen, sort=direction), seen, sort=direction)

    def by_company(self, span: str, total: int, companies: list, seen: set) -> None:
        # the site keeps one id per code in a list, the later one (measured 2026-12-30): a
        # code's further ids are asked in further rounds, never beside each other
        rounds: list[list] = []
        used: dict[str, int] = {}
        for company in companies:
            turn = used[company[0]] = used.get(company[0], -1) + 1
            if turn == len(rounds):
                rounds.append([])
            rounds[turn].append(company)
        for some in rounds:
            for start in range(0, len(some), GROUP):
                self.group(span, total, some[start:start + GROUP], seen)

    def group(self, span: str, total: int, stocks: list, seen: set) -> None:
        first = self.ask(span, 1, seen, stocks=stocks)
        found = int(first.get("totalAnnouncement") or 0)
        if found >= total:
            raise RuntimeError(f"{self.plate} {span}: the site ignored a list of {len(stocks)} companies "
                               f"({found} of {total})")
        if found > REACHABLE and len(stocks) > 1:
            self.group(span, total, stocks[:len(stocks) // 2], seen)
            self.group(span, total, stocks[len(stocks) // 2:], seen)
        else:
            self.pages(span, first, seen, stocks=stocks)

    def of_plate(self, companies: set) -> list:
        return sorted(c for c in companies if c[0].startswith(PREFIXES[self.plate]))

    def day(self, day: dt.date) -> tuple[int, int]:
        """(number stated for the day, how many ids are missing)."""
        span, seen = f"{day}~{day}", set()
        first = self.ask(span, 1, seen)
        total = int(first.get("totalAnnouncement") or 0)
        if total <= REACHABLE:
            self.pages(span, first, seen)
            for direction in ("asc", "desc"):
                if len(seen) < total:
                    self.sorted_pass(span, direction, seen)
        else:
            asked = set(self.companies)
            self.by_company(span, total, self.of_plate(asked), seen)
            for direction in ("asc", "desc"):
                if len(seen) < total:          # finds companies that no list held, and ids lost between pages
                    self.sorted_pass(span, direction, seen)
                    new = self.of_plate(self.companies - asked)
                    asked |= set(new)
                    self.by_company(span, total, new, seen)
        return total, max(0, total - len(seen))

    def run(self) -> dict:
        span = f"{self.lo}~{self.hi}"
        first = self.ask(span, 1, set())
        stated = int(first.get("totalAnnouncement") or 0)
        by_day = stated > REACHABLE
        if not by_day:
            self.pages(span, first, set(self.ids))
            by_day = len(self.ids) < stated
        days_stated, days_short = 0, {}
        if by_day:
            day = self.lo
            while day <= self.hi:
                total, short = self.day(day)
                days_stated += total
                if short:
                    days_short[str(day)] = short
                day += dt.timedelta(days=1)
        short_by = max(stated - len(self.ids), sum(days_short.values()), 0)
        return {"plate": self.plate, "window": [str(self.lo), str(self.hi)], "stated": stated,
                "days_stated": days_stated if by_day else None, "by": "day" if by_day else "month",
                "rows": self.rows, "unique_ids": len(self.ids), "unique_pairs": len(self.pairs),
                "complete": short_by == 0, "short_by": short_by, "days_short": days_short}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def windows(start: dt.date, end: dt.date, plates: tuple = PLATES) -> list[tuple[str, dt.date, dt.date]]:
    """(exchange, first day, last day) in the order of download."""
    out = []
    for first, last in ORDER:
        lo, stop = max(start, dt.date.fromisoformat(first)), min(end, dt.date.fromisoformat(last))
        while lo <= stop:
            month_end = lo.replace(day=calendar.monthrange(lo.year, lo.month)[1])
            out += [(plate, lo, min(month_end, stop)) for plate in plates]
            lo = month_end + dt.timedelta(days=1)
    return out


def finished(record_path: Path, lo: dt.date, hi: dt.date, *, retry_short: bool) -> bool:
    """Fetched after the span had closed, for the same span, and complete (or its difference listed)."""
    if not record_path.exists():
        return False
    record = json.loads(record_path.read_text())
    fetched = dt.datetime.fromisoformat(record["started_at"]).astimezone(BEIJING).date()
    return (record["window"] == [str(lo), str(hi)] and fetched > hi
            and (record["complete"] or not retry_short))


def write_beside(path: Path, data: bytes) -> None:
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def logged_companies(log: Path) -> set:
    """The companies of earlier windows; a line cut off by a stop is left out."""
    found: set = set()
    for line in log.read_text(errors="replace").splitlines() if log.exists() else []:
        try:
            found.add(pair_of(*json.loads(line)))
        except (ValueError, TypeError):
            continue
    return found


def known_companies(site: Site, raw: Path, seed: Path | None) -> set:
    """Companies the site has named: its own list, those of earlier windows and of our filing index."""
    companies: set = set()
    listed = raw / "stocklist.json.gz"
    if not listed.exists():
        body = site.call("GET", COMPANIES_URL, "stockList")
        write_beside(listed, gzip.compress(json.dumps({"retrieved_at": utc_now(), **body},
                                                      ensure_ascii=False).encode()))
    for row in json.loads(gzip.decompress(listed.read_bytes()))["stockList"]:
        companies.add(pair_of(row.get("code"), row.get("orgId")))
    companies |= logged_companies(raw / "companies.jsonl")
    if seed is not None:
        import pandas as pd

        table = pd.read_parquet(seed, columns=["secCode", "orgId"]).drop_duplicates()
        companies.update(pair_of(c, o) for c, o in zip(table["secCode"], table["orgId"]))
    companies.discard(None)
    return companies


def add_to_log(log: Path, companies: list) -> None:
    text = "".join(json.dumps(list(c)) + "\n" for c in companies)
    if text and log.exists() and log.stat().st_size:
        with open(log, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            if handle.read() != b"\n":          # end a cut-off line before writing after it
                text = "\n" + text
    with open(log, "a") as handle:
        handle.write(text)


def keep_old(raw: Path, name: str) -> None:
    """Move an earlier answer of a window aside before the new one takes its place."""
    stamp = f"{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S%fZ}"
    for path in (raw / f"{name}.jsonl.gz", raw / f"{name}.json"):
        if path.exists():
            (raw / "superseded").mkdir(exist_ok=True)
            os.replace(path, raw / "superseded" / f"{stamp}_{path.name}")


def download(site: Site, raw: Path, job: tuple, companies: set, logged: set, number: str,
             tab: str = "fulltext") -> None:
    plate, lo, hi = job
    name, before, began, started = f"{plate}_{lo:%Y%m}", site.requests, time.monotonic(), utc_now()
    part = raw / f"{name}.jsonl.gz.part"
    with gzip.open(part, "wt", encoding="utf-8", compresslevel=6) as out:
        record = Window(site, plate, lo, hi, companies, out, tab).run()
    digest = hashlib.sha256(part.read_bytes()).hexdigest()
    keep_old(raw, name)
    os.replace(part, raw / f"{name}.jsonl.gz")
    new = sorted(companies - logged)
    add_to_log(raw / "companies.jsonl", new)
    logged.update(new)
    record.update(requests=site.requests - before, started_at=started, retrieved_at=utc_now(),
                  endpoint=QUERY_URL, tab=tab, raw_sha256=digest)
    write_beside(raw / f"{name}.json", json.dumps(record).encode())
    took = max(time.monotonic() - began, 1e-9)
    say(f"WINDOW {number} {name} by={record['by']} stated={record['stated']} "
        f"unique={record['unique_ids']} rows={record['rows']} short={record['short_by']} "
        f"requests={record['requests']} seconds={took:.0f} total_requests={site.requests}")


def unconfirmed_zeros(raw: Path, jobs: list) -> list:
    """Finished Shanghai and Shenzhen months with none stated, asked only once so far."""
    out = []
    for plate, lo, hi in jobs:
        path = raw / f"{plate}_{lo:%Y%m}.json"
        if plate == "bj" or not finished(path, lo, hi, retry_short=False):
            continue
        record = json.loads(path.read_text())
        if record["stated"] == 0 and "zero_asked_again" not in record:
            out.append((plate, lo, hi))
    return out


def ask_again(site: Site, raw: Path, job: tuple, companies: set, logged: set, tab: str = "fulltext") -> None:
    """A second 0 is accepted and noted in the record; anything else fetches the window again."""
    plate, lo, hi = job
    name = f"{plate}_{lo:%Y%m}"
    stated = int(Window(site, plate, lo, hi, set(), io.StringIO(), tab).ask(f"{lo}~{hi}", 1, set())
                 .get("totalAnnouncement") or 0)
    if stated:
        say(f"ZERO {name} now states {stated}; fetching it again")
        download(site, raw, job, companies, logged, "again", tab)
        return
    path = raw / f"{name}.json"
    write_beside(path, json.dumps({**json.loads(path.read_text()), "zero_asked_again": utc_now()}).encode())
    say(f"ZERO {name} confirmed")


def fetch(site: Site, root: Path, start: dt.date, end: dt.date, *, seed: Path | None,
          retry_short: bool = False, tab: str = "fulltext") -> None:
    folder, plates = TABS[tab]
    raw = root / folder
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / ".fetch.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)       # one process
        jobs = windows(start, end, plates)
        todo = [(p, lo, hi) for p, lo, hi in jobs
                if not finished(raw / f"{p}_{lo:%Y%m}.json", lo, hi, retry_short=retry_short)]
        say(f"START tab={tab} windows={len(jobs)} to_do={len(todo)}")
        if not todo and not unconfirmed_zeros(raw, jobs):
            return
        companies = known_companies(site, raw, seed)
        logged = set(companies)
        say(f"companies known={len(companies)}")
        for number, job in enumerate(todo, 1):
            download(site, raw, job, companies, logged, f"{number}/{len(todo)}", tab)
        for job in unconfirmed_zeros(raw, jobs):
            ask_again(site, raw, job, companies, logged, tab)
        say(f"DONE requests={site.requests}")


class OneTry(Site):
    """A request is sent once; the first answer that is not one ends the run.

    A status other than 200, or a body that is not the answer, is the host refusing and
    leaves the shared marker; a connection that fails leaves no marker.
    """

    def call(self, method: str, url: str, needs: str, data: dict | None = None) -> dict:
        self._wait()
        self.requests += 1
        try:
            answer = cninfo_door.ask(self.session.request, method, url, data=data, headers=HEADERS, timeout=40,
                                     allow_redirects=False)
        except cninfo_door.Refused as exc:
            self._refuse(str(exc))
        except requests.RequestException as exc:
            raise Refused(f"no answer: {type(exc).__name__}: {str(exc)[:120]}") from exc
        if answer.status_code != 200:
            self._refuse(f"HTTP {answer.status_code}")
        try:
            body = answer.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or needs not in body:
            self._refuse(f"answer without {needs}")
        return body


def gap_day(site: Site, folder: Path, window: str, day: str, group: dict) -> dict:
    """The listed companies of one day, with the control, into new files."""
    stocks = sorted(group["codes"].items()) + [group["control"]]
    if len(stocks) > GROUP or len({c for c, _ in stocks}) != len(stocks):
        raise ValueError(f"{window} {day}: a list holds at most {GROUP} companies, each code once")
    date, started, began = dt.date.fromisoformat(day), utc_now(), site.requests
    stem = f"{window}_{day}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S%fZ}"
    final, part = folder / f"{stem}.jsonl.gz", folder / f"{stem}.jsonl.gz.part"
    span, seen = f"{day}~{day}", set()
    with gzip.open(part, "wt", encoding="utf-8", compresslevel=6) as out:
        asked = Window(site, group["plate"], date, date, set(), out)
        first = asked.ask(span, 1, seen, stocks=stocks)
        found = int(first.get("totalAnnouncement") or 0)
        if found >= group["stated"] or found > REACHABLE:
            raise RuntimeError(f"{window} {day}: the site ignored the list ({found} of {group['stated']})")
        asked.pages(span, first, seen, stocks=stocks)
        for direction in ("asc", "desc"):
            if len(seen) < found:
                asked.pages(span, asked.ask(span, 1, seen, sort=direction, stocks=stocks), seen,
                            sort=direction, stocks=stocks)
    os.replace(part, final)
    control = len({ident for ident, code in asked.pairs if code == group["control"][0]})
    record = {"name": window, "day": day, "plate": group["plate"], "codes": sorted(group["codes"]),
              "pairs_sha256": group["sha256"], "control_code": group["control"][0], "control_rows": control,
              "stated": found, "unique_ids": len(seen), "rows": asked.rows,
              "listed_rows": len({(i, c) for i, c in asked.pairs if c in group["codes"]}),
              "complete": len(seen) >= found and control > 0, "requests": site.requests - began,
              "started_at": started, "retrieved_at": utc_now(), "endpoint": QUERY_URL,
              "raw_sha256": hashlib.sha256(final.read_bytes()).hexdigest()}
    write_beside(folder / f"{stem}.json", json.dumps(record).encode())
    return record


def gap_fetch(site: Site, root: Path, pairs: Path) -> int:
    """Number of listed days still without a complete answer.

    The first day that is not answered in full ends the run, like a refusal: raw_gap/REFUSED.marker
    is written, and while it is there nothing is asked.
    """
    groups = notice_gap.read_pairs(pairs)
    folder = root / "raw_gap"
    folder.mkdir(parents=True, exist_ok=True)
    with open(root / "raw/.fetch.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)       # one process, the download's lock
        done = notice_gap.gap_files(folder, groups)
        say(f"START gap days={len(groups)} to_do={len(set(groups) - set(done))}")
        marker = folder / "REFUSED.marker"          # not *.json: those are the days' records
        by_hand = f"look at it and remove it by hand before asking again: {marker}"
        for key in sorted(set(groups) - set(done)):
            if marker.exists():
                raise Refused(f"an earlier run stopped ({marker.read_text()}); {by_hand}. Nothing asked")
            try:
                record = gap_day(site, folder, *key, groups[key])
                say(f"GAP {key[0]} {key[1]} stated={record['stated']} unique={record['unique_ids']} "
                    f"listed_rows={record['listed_rows']} control={record['control_rows']} "
                    f"complete={record['complete']} requests={record['requests']}")
                if not record["complete"]:
                    raise Refused(f"{key[0]} {key[1]} not answered in full: {record['unique_ids']} of "
                                  f"{record['stated']}, control rows {record['control_rows']}")
            except RuntimeError as exc:             # a refusal, a short day, a list the site ignored
                marker.write_text(json.dumps({"at": utc_now(), "host": urlsplit(QUERY_URL).netloc,
                                              "status": str(exc)}))
                raise Refused(f"{exc}; {by_hand}") from exc
        left = len(set(groups) - set(notice_gap.gap_files(folder, groups)))
        say(f"DONE requests={site.requests} days_without_a_complete_answer={left}")
    return left


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch", help="download the notice index")
    p.add_argument("--allow-network", action="store_true")
    p.add_argument("--start", type=dt.date.fromisoformat, required=True)
    p.add_argument("--end", type=dt.date.fromisoformat, required=True)
    p.add_argument("--per-second", type=float, default=1.0)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--refusal-marker", type=Path, default=MARKER)
    p.add_argument("--seed-companies", type=Path, default=SEED)
    p.add_argument("--tab", choices=sorted(TABS), default="fulltext")
    p.add_argument("--retry-short", action="store_true", help="ask again for windows with a listed difference")
    g = sub.add_parser("gap-fetch", help="ask again for the companies and days of the pairs file")
    g.add_argument("--allow-network", action="store_true")
    g.add_argument("--pairs", type=Path, required=True)
    g.add_argument("--per-second", type=float, default=1.0)
    g.add_argument("--root", type=Path, default=ROOT)
    g.add_argument("--refusal-marker", type=Path, default=MARKER)
    args = parser.parse_args(argv)
    if not args.allow_network:
        raise SystemExit(f"{args.command} uses the network: pass --allow-network")
    kind = OneTry if args.command == "gap-fetch" else Site
    site = kind(requests.Session(), per_second=args.per_second, marker=args.refusal_marker)
    try:
        if known := refusal(site.marker):
            raise Refused(f"{site.marker}: {known.get('reason')} at {known.get('at')}")
        if args.command == "gap-fetch":
            return 4 if gap_fetch(site, args.root, args.pairs) else 0
        fetch(site, args.root, args.start, args.end, retry_short=args.retry_short, tab=args.tab,
              seed=args.seed_companies if args.seed_companies.exists() else None)
    except Refused as exc:
        say(f"HOST_REFUSED {exc}; stopped, will not retry")
        return 5
    except cninfo_door.NotNow as exc:
        say(f"STOPPED {exc}")
        return 75
    return 0


if __name__ == "__main__":
    sys.exit(main())
