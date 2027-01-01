"""Are notices missing? A check of the table against Eastmoney's public notice list.

Listed company-months are drawn with a fixed seed: as many without any notice in the
table as with some, spread over the years of the finished windows. For each the vendor
is asked for that company and month. A private check: nothing of the vendor's enters
the table. The limits below were fixed before the first look-up and have not changed.

The first draw (seed 20261227, trial) failed: 2.5 % and 88.1 %. After it, the scope was
defined by the vendor's own category of an item (``configs/notice_vendor_scope.json``),
the title matcher was repaired and the official site's second tab was added.

The second draw (seed 20270103) failed too: found 2,342 of 2,367 = 98.94 %. All 25 others
were in the table under another writing. Three differences of writing are now undone: the
site's later mark "(已取消)", numbers written in Chinese characters, and the vendor's own
trailing "(n)" when the table holds at least n documents of that name near that day.

The statistician, 2027-01-01, before anything of that draw was asked: where the table holds
only part of a month's days (December 2026, to the 25th), the vendor is asked only for the
days held, and the table's last day counts as the edge of a month does: a notice of that
day the table lacks is not judged, and such notices are counted apart. This holds for every
draw and for the carry-over to a later table; the draw, the seed and the limits stay.

The third draw (seed 20270108, the full table v2, 2027-01-01) failed: 5 of 200 silent
company-months had a notice the table lacks (2.5 %), and 2,076 of 2,120 were found
(97.92 %). By the rule fixed beforehand the source is out of that round and nothing more is
drawn for it. A later use needs its own registration, a corrected matcher, a new seed and
new samples; the drawn company-months serve development only.
"""
from __future__ import annotations

import datetime as dt
import fcntl
import gzip
import hashlib
import json
import os
import re
import time
import unicodedata
import zlib
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests

from quantagent.data.ashare.notice_classes import unmarked

URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-crawler", "Accept": "application/json"}
PAGE_SIZE = 100
MAX_PAGES = 100
MIN_INTERVAL = 1.0

# Limits (fixed before the first look-up).
SAMPLE = 200                       # company-months drawn of each of the two sorts
SEED = 20270108                    # the last draw, made 2027-01-01; like 20261227 and 20270103 it failed
MAX_SILENT_WITH_UNSEEN = 0.01      # silent company-months with a vendor notice the table lacks
MIN_VENDOR_FOUND = 0.99            # vendor notices of the other company-months found in the table
DAYS_APART = 1


class Stopped(RuntimeError):
    """The vendor refused (403/429/555) or five requests failed in a row."""


class Scope:
    """Which vendor items are judged (``configs/notice_vendor_scope.json``)."""

    def __init__(self, path: Path):
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        self.categories = [(c["prefix"], frozenset(c["exchanges"])) for c in doc["out_of_scope_categories"]]
        self.headings = [re.compile(w) for w in doc["out_of_scope_headings"]["words"]]

    def out(self, item: dict, exchange: str) -> bool:
        """``item`` as ``company_month`` returns it; ``exchange``: SH, SZ or BJ of the company."""
        if any(exchange in where and str(code).startswith(prefix)
               for code in item.get("categories", []) for prefix, where in self.categories):
            return True
        title = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(item.get("title") or "")))
        return any(w.search(title) for w in self.headings)


def company_months(table: pd.DataFrame, master: pd.DataFrame, built: set[tuple[str, str]]) -> pd.DataFrame:
    """Every company listed through a finished month of its exchange, with whether the table has a notice."""
    have = set(zip(table["master_symbol"], table["dated"].dt.strftime("%Y%m")))
    exchange = master["symbol"].str[-2:].str.lower()
    out = []
    for plate, month in sorted(built, key=lambda x: (x[1], x[0])):
        first = pd.Timestamp(f"{month}01")
        last = first + pd.offsets.MonthEnd(0)
        listed = master[(exchange == plate) & (master["listing_date"] <= first) & ~(master["delisting_date"] <= last)]
        out += [(s, plate, month, (s, month) not in have) for s in sorted(listed["symbol"])]
    return pd.DataFrame(out, columns=["symbol", "plate", "month", "silent"])


def draw(months: pd.DataFrame, *, count: int = SAMPLE, seed: int = SEED) -> pd.DataFrame:
    """``count`` silent and ``count`` other company-months, the same number from each year where it has them."""
    rng = np.random.default_rng(seed)
    picked = []
    for silent in (True, False):
        pool = months[months["silent"] == silent]
        years = sorted(pool["month"].str[:4].unique())
        chosen: list[int] = []
        for place, year in enumerate(years):
            mine = pool.index[pool["month"].str[:4] == year].to_numpy()
            quota = count // len(years) + (place < count % len(years))
            chosen += list(rng.choice(mine, size=min(quota, len(mine)), replace=False))
        rest = pool.index.difference(chosen).to_numpy()
        if len(chosen) < count and len(rest):
            chosen += list(rng.choice(rest, size=min(count - len(chosen), len(rest)), replace=False))
        picked.append(pool.loc[sorted(chosen)])
    return pd.concat(picked, ignore_index=True)


def draw_sha256(sample: pd.DataFrame) -> str:
    """Of the lines "symbol,month,silent" of a draw, in its order."""
    lines = (f"{s},{m},{bool(q)}" for s, m, q in zip(sample["symbol"], sample["month"], sample["silent"]))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def read_store(path: Path) -> tuple[dict, int]:
    """(answers of the complete gzip members of a store, the bytes those members take)."""
    data = path.read_bytes() if path.exists() else b""
    held, good = {}, 0
    while good < len(data):
        member = zlib.decompressobj(wbits=31)
        try:
            text = member.decompress(data[good:])
        except zlib.error:
            break
        if not member.eof:
            break
        # "\n" only: json leaves U+2028, U+2029 and U+0085 of a title as they are
        for line in filter(None, text.decode("utf-8").split("\n")):
            got = json.loads(line)
            held[got["code"], got["month"]] = got["rows"]
        good = len(data) - len(member.unused_data)
    return held, good


def mend_store(path: Path) -> dict:
    """The answers of a store; a member cut off by a stop is taken out, the file as found is kept."""
    held, good = read_store(path)
    if path.exists() and good < path.stat().st_size:
        data = path.read_bytes()
        path.with_name(f"{path.name}.cut-{time.time_ns()}").write_bytes(data)
        part = path.with_name(path.name + ".part")
        part.write_bytes(data[:good])
        os.replace(part, path)
    return held


def keep_answer(store: Path, code: str, month: str, rows: list[dict]) -> None:
    """One answer, one gzip member, on the disk before the next request."""
    line = json.dumps({"code": code, "month": month, "rows": rows}, ensure_ascii=False) + "\n"
    with open(store, "ab") as handle:
        handle.write(gzip.compress(line.encode()))
        handle.flush()
        os.fsync(handle.fileno())


def name_forms(names) -> list[str]:
    forms = set()
    for name in names:
        text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(name or "")))
        for form in (text, re.sub(r"^(\*ST|ST|S\*ST|SST|N|C|XD|XR|DR)", "", text)):
            forms.update({form, re.sub(r"[AB]$", "", form)})
    return sorted((f for f in forms if len(f) > 1), key=len, reverse=True)


#: a date or a stock code a vendor or a company put after a title
_STAMP = re.compile(r"(\((19|20)\d\d[-/.]?(0[1-9]|1[0-2])[-/.]?(0[1-9]|[12]\d|3[01])\)"
                    r"|(?<!\d)20\d\d(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])|\(\d{6}\))$")
_PREFIX = re.compile(r"^(\d{6}[:_\-]?|[:_\-]+)")
_NUMBERED = re.compile(r"\((\d{1,2})\)$")
_CHINESE = dict(zip("〇零一二三四五六七八九", (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9)))
_CHINESE_RUN = re.compile(r"[〇零一二三四五六七八九十]+")


def _in_digits(run: re.Match) -> str:
    """二〇二〇 -> 2020, 十一 -> 11, 二十三 -> 23; anything else with 十 stays."""
    text = run.group(0)
    if "十" not in text:
        return "".join(str(_CHINESE[c]) for c in text)
    tens = re.fullmatch(r"([一二三四五六七八九]?)十([一二三四五六七八九]?)", text)
    if not tens:
        return text
    return str(10 * _CHINESE.get(tens[1], 1) + _CHINESE.get(tens[2], 0))


def bare_title(title: str, names: list[str]) -> str:
    """The title without blanks, brackets and the company's name.

    NFKC (so either colon is one); a leading code, ``name:`` or ``code:name:``, a trailing
    date or code stamp and the site's "(已取消)" go too; Chinese numerals are read as digits.
    """
    text = re.sub(r"<[^<>]{0,40}>|\s+", "", unicodedata.normalize("NFKC", unmarked(title)))
    text = _PREFIX.sub("", text)
    head, colon, tail = text.partition(":")
    if colon and len(head) <= 20 and "关于" not in head:
        text = tail
    for name in names:
        text = text.replace(name, "")
    while (less := _STAMP.sub("", _PREFIX.sub("", text))) != text:
        text = less
    return _CHINESE_RUN.sub(_in_digits, re.sub(r"[()\[\]{}【】《》〈〉「」『』〔〕]", "", text))


class Vendor:
    def __init__(self, session, *, sleep=time.sleep, clock=time.monotonic):
        self.session, self.sleep, self.clock = session, sleep, clock
        self.last, self.failures, self.requests = float("-inf"), 0, 0

    def page(self, params: dict) -> dict:
        while True:
            left = self.last + MIN_INTERVAL - self.clock()
            if left > 0:
                self.sleep(left)
            self.last = self.clock()
            self.requests += 1
            try:
                answer = self.session.get(URL, params=params, headers=HEADERS, timeout=30, allow_redirects=False)
                if answer.status_code in (403, 429, 555):
                    raise Stopped(f"HTTP {answer.status_code}")
                if answer.status_code != 200:
                    raise ValueError(f"HTTP {answer.status_code}")
                data = answer.json().get("data")
                if not isinstance(data, dict) or "total_hits" not in data or not isinstance(data.get("list"), list):
                    raise ValueError("answer without data.list")
            except (requests.RequestException, ValueError, AttributeError) as exc:
                self.failures += 1
                if self.failures >= 5:
                    raise Stopped(f"five failures in a row, last {type(exc).__name__}: {str(exc)[:100]}") from exc
                self.sleep(5 * self.failures)
                continue
            self.failures = 0
            return data

    def company_month(self, code: str, month: str, held_to: str | None = None) -> list[dict]:
        """The vendor's notices of one company dated in one month: ``date``, ``title``, ``name``, ``codes``.

        ``held_to``: the table's last day of that month; nothing later is asked for.
        """
        first = pd.Timestamp(f"{month}01")
        last = first + pd.offsets.MonthEnd(0)
        if held_to:
            last = min(last, pd.Timestamp(held_to))
        params = {"sr": "-1", "page_size": str(PAGE_SIZE), "page_index": "1", "ann_type": "A",
                  "client_source": "web", "f_node": "0", "s_node": "0", "stock_list": code,
                  "begin_time": f"{first:%Y-%m-%d}", "end_time": f"{last:%Y-%m-%d}"}
        # an answer with fewer items than it states is a failed request, not a short month
        for attempt in range(1, 6):
            rows, received, page = [], 0, 1
            while True:
                params["page_index"] = str(page)
                data = self.page(params)
                total = int(data["total_hits"])
                received += len(data["list"])
                for item in data["list"]:
                    codes = [str(c.get("stock_code")) for c in item.get("codes") or []]
                    name = next((c.get("short_name") for c in item.get("codes") or []
                                 if c.get("stock_code") == code), None)
                    if code in codes:
                        rows.append({"id": item.get("art_code"), "date": str(item.get("notice_date"))[:10],
                                     "title": item.get("title"), "name": name, "codes": len(codes),
                                     "categories": [str(c.get("column_code")) for c in item.get("columns") or []]})
                if received >= total or not data["list"] or page >= MAX_PAGES:
                    break
                page += 1
            if received >= total:
                return rows
            self.sleep(5 * attempt)
        raise Stopped(f"{code} {month}: {received} of {total} stated notices received, five times")


def compare(found: list[dict], mine: pd.DataFrame, month: str, months: set[str], held_to: str | None = None) -> dict:
    """``mine``: the company's rows of both tables (title, name, dated, tab). Notices not found are listed.

    ``months``: those the table holds for the company's exchange; ``held_to``: its last day of
    ``month``. A notice on the first or last day of the month that is not found while the
    month next to it is not held cannot be judged (``edge``). Where the table holds only part
    of the month, its last day is such an edge too (``edge_at_table_end``), and a notice dated
    after it was not asked for and is left aside.
    """
    names = name_forms(list(mine["name"].unique()) + [r["name"] for r in found])
    have: dict[str, list] = {}
    for title, day, tab in zip(mine["title"], mine["dated"], mine["tab"]):
        have.setdefault(bare_title(title, names), []).append((day, tab))
    first = pd.Timestamp(f"{month}01")
    last = first + pd.offsets.MonthEnd(0)
    end = min(last, pd.Timestamp(held_to)) if held_to else last
    if end < last:
        found = [row for row in found if pd.Timestamp(row["date"]) <= end]
    matched, on_relation, unseen, edge, at_end = 0, 0, [], 0, 0
    for row in found:
        day = pd.Timestamp(row["date"])
        same = lambda title: [tab for d, tab in have.get(bare_title(title, names), [])
                              if abs((day - d).days) <= DAYS_APART]
        near = same(row["title"])
        plain = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(row["title"])))
        if not near and (numbered := _NUMBERED.search(plain)):
            held = same(plain[:numbered.start()])          # the vendor numbers documents of one name
            near = held if len(held) >= int(numbered[1]) else []
        if near:
            matched += 1
            on_relation += "notices" not in near
        elif end < last and day == end:
            edge += 1
            at_end += 1
        elif ((day == first and f"{first - pd.Timedelta(days=1):%Y%m}" not in months)
              or (day == last and f"{last + pd.Timedelta(days=1):%Y%m}" not in months)):
            edge += 1
        else:
            unseen.append({"date": row["date"], "title": row["title"], "codes": row["codes"]})
    return {"vendor": len(found), "found": matched, "found_only_on_relation_tab": on_relation, "edge": edge,
            "edge_at_table_end": at_end, "unseen": unseen}


def verdict(results: list[dict]) -> dict:
    silent = [r for r in results if r["silent"]]
    other = [r for r in results if not r["silent"]]
    with_unseen = sum(bool(r["unseen"]) for r in silent)
    judged = sum(r["vendor"] - r["edge"] for r in other)
    found = sum(r["found"] for r in other)
    silent_share = with_unseen / len(silent) if silent else None
    found_share = found / judged if judged else None
    status = ("NOT_RUN" if silent_share is None or found_share is None else
              "PASS" if silent_share <= MAX_SILENT_WITH_UNSEEN and found_share >= MIN_VENDOR_FOUND else "FAIL")
    return {"status": status,
            # how much of the other group the comparison could not see at all
            "other_company_months_vendor_had_nothing": sum(not r["vendor"] + r["out_of_scope"] for r in other),
            "other_company_months_nothing_in_scope": sum(not r["vendor"] for r in other),
            "limits": {"silent_with_unseen_at_most": MAX_SILENT_WITH_UNSEEN, "found_at_least": MIN_VENDOR_FOUND},
            "silent_company_months": len(silent), "silent_with_a_notice_we_lack": with_unseen,
            "silent_share": silent_share,
            "silent_vendor_notices_found_in_neighbouring_day": sum(r["found"] for r in silent),
            "other_company_months": len(other), "vendor_notices_judged": judged, "found": found,
            "found_share": found_share, "at_an_edge": sum(r["edge"] for r in results),
            "of_those_on_the_last_day_of_a_part_month": sum(r["edge_at_table_end"] for r in results),
            "found_only_on_relation_tab": sum(r["found_only_on_relation_tab"] for r in results),
            "out_of_scope": sum(r["out_of_scope"] for r in results),
            "unseen_with_several_companies": sum(u["codes"] > 1 for r in other for u in r["unseen"])}


def run(table: pd.DataFrame, master: pd.DataFrame, built: set[tuple[str, str]], folder: Path, scope: Scope,
        session=None, *, downloaded: dict[tuple[str, str], str], expect_draw: str | None = None, **how) -> dict:
    """Draw, ask, compare; answers are kept in ``folder`` so that a second run asks only what is missing.

    ``table``: rows of both tabs, marked in a column ``tab``. ``built``: the months drawn from.
    ``downloaded``: every (exchange, month) the table holds, which may be more, with the last
    day held of it: a notice next to a month that is held but not drawn from is judged. ``expect_draw``: refuse, before any request, a
    draw with another ``draw_sha256``. One run at a time for all folders beside each other.
    """
    sample = draw(company_months(table, master, built))
    drawn = draw_sha256(sample)
    if expect_draw and drawn != expect_draw:
        raise ValueError(f"the draw is {drawn}, not {expect_draw}: nothing asked")
    with open(folder.parent / ".vendor_check.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Stopped("another comparison is running") from exc
        store = folder / "vendor_answers.jsonl.gz"
        held = mend_store(store)
        vendor = Vendor(session or requests.Session(), **how)
        rows_of = dict(tuple(table.groupby("master_symbol")))
        empty = table.iloc[:0]
        results, marker = [], folder / "vendor_REFUSED.json"
        for row in sample.itertuples():
            key = (row.symbol[:6], row.month)
            held_to = downloaded[row.plate, row.month]
            if key not in held:
                if marker.exists():
                    raise Stopped(f"{marker} records an earlier stop; look at it and remove it by hand. Nothing asked")
                try:
                    held[key] = vendor.company_month(*key, held_to)
                except Stopped as exc:
                    marker.write_text(json.dumps(
                        {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                         "host": urlsplit(URL).netloc, "status": str(exc)}))
                    raise Stopped(f"{exc}. Written to {marker}: look at it and remove it by hand "
                                  "before asking again") from exc
                keep_answer(store, *key, held[key])
            first = pd.Timestamp(f"{row.month}01")
            mine = rows_of.get(row.symbol, empty)
            mine = mine[(mine["dated"] >= first - pd.Timedelta(days=1))
                        & (mine["dated"] <= first + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1))]
            months = {m for p, m in downloaded if p == row.plate}
            judged = [v for v in held[key] if not scope.out(v, row.symbol[-2:])]
            results.append({"symbol": row.symbol, "month": row.month, "silent": bool(row.silent),
                            "out_of_scope": len(held[key]) - len(judged),
                            **compare(judged, mine, row.month, months, held_to)})
    parts = {f"{p} {m}": day for (p, m), day in sorted(downloaded.items())
             if pd.Timestamp(day) < pd.Timestamp(f"{m}01") + pd.offsets.MonthEnd(0)}
    return {**verdict(results), "seed": SEED, "draw_sha256": drawn, "requests": vendor.requests, "source": URL,
            "months_held_in_part": parts, "company_months": results}
