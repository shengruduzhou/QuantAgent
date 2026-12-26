"""Are notices missing? A check of the table against Eastmoney's public notice list.

Listed company-months are drawn with a fixed seed: as many without any notice in the
table as with some, spread over the years of the finished windows. For each the vendor
is asked for that company and month. A private check: nothing of the vendor's enters
the table. The limits below were fixed before the first look-up.
"""
from __future__ import annotations

import gzip
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-crawler", "Accept": "application/json"}
PAGE_SIZE = 100
MIN_INTERVAL = 1.0

# Limits (fixed before the first look-up).
SAMPLE = 200                       # company-months drawn of each of the two sorts
SEED = 20261227
MAX_SILENT_WITH_UNSEEN = 0.01      # silent company-months with a vendor notice the table lacks
MIN_VENDOR_FOUND = 0.99            # vendor notices of the other company-months found in the table
DAYS_APART = 1


class Stopped(RuntimeError):
    """The vendor refused (403/429) or five requests failed in a row."""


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


def name_forms(names) -> list[str]:
    forms = set()
    for name in names:
        text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(name or "")))
        for form in (text, re.sub(r"^(\*ST|ST|S\*ST|SST|N|C|XD|XR|DR)", "", text)):
            forms.update({form, re.sub(r"[AB]$", "", form)})
    return sorted((f for f in forms if len(f) > 1), key=len, reverse=True)


def bare_title(title: str, names: list[str]) -> str:
    """The title without blanks, brackets and the company's name (NFKC; a leading ``name:`` goes too)."""
    text = re.sub(r"<[^<>]{0,40}>|\s+", "", unicodedata.normalize("NFKC", str(title or "")))
    head, colon, tail = text.partition(":")
    if colon and len(head) <= 20 and "关于" not in head:
        text = tail
    for name in names:
        text = text.replace(name, "")
    return re.sub(r"[()\[\]{}【】《》〈〉「」『』〔〕]", "", text)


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
                if answer.status_code in (403, 429):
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

    def company_month(self, code: str, month: str) -> list[dict]:
        """The vendor's notices of one company dated in one month: ``date``, ``title``, ``name``, ``codes``."""
        first = pd.Timestamp(f"{month}01")
        params = {"sr": "-1", "page_size": str(PAGE_SIZE), "page_index": "1", "ann_type": "A",
                  "client_source": "web", "f_node": "0", "s_node": "0", "stock_list": code,
                  "begin_time": f"{first:%Y-%m-%d}", "end_time": f"{first + pd.offsets.MonthEnd(0):%Y-%m-%d}"}
        rows, page = [], 1
        while True:
            params["page_index"] = str(page)
            data = self.page(params)
            for item in data["list"]:
                codes = [str(c.get("stock_code")) for c in item.get("codes") or []]
                name = next((c.get("short_name") for c in item.get("codes") or [] if c.get("stock_code") == code), None)
                if code in codes:
                    rows.append({"id": item.get("art_code"), "date": str(item.get("notice_date"))[:10],
                                 "title": item.get("title"), "name": name, "codes": len(codes)})
            if page * PAGE_SIZE >= int(data["total_hits"]) or not data["list"]:
                return rows
            page += 1


def compare(found: list[dict], mine: pd.DataFrame, month: str, built: set[str]) -> dict:
    """``mine``: the table's rows of the company (title, name, dated). Vendor notices not found are listed.

    A notice on the first or last day of the month that is not found while the month next to
    it is not downloaded cannot be judged (``edge``).
    """
    names = name_forms(list(mine["name"].unique()) + [r["name"] for r in found])
    have: dict[str, list] = {}
    for title, day in zip(mine["title"], mine["dated"]):
        have.setdefault(bare_title(title, names), []).append(day)
    first = pd.Timestamp(f"{month}01")
    last = first + pd.offsets.MonthEnd(0)
    matched, unseen, edge = 0, [], 0
    for row in found:
        day = pd.Timestamp(row["date"])
        if any(abs((day - d).days) <= DAYS_APART for d in have.get(bare_title(row["title"], names), [])):
            matched += 1
        elif ((day == first and f"{first - pd.Timedelta(days=1):%Y%m}" not in built)
              or (day == last and f"{last + pd.Timedelta(days=1):%Y%m}" not in built)):
            edge += 1
        else:
            unseen.append({"date": row["date"], "title": row["title"], "codes": row["codes"]})
    return {"vendor": len(found), "found": matched, "edge": edge, "unseen": unseen}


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
            "limits": {"silent_with_unseen_at_most": MAX_SILENT_WITH_UNSEEN, "found_at_least": MIN_VENDOR_FOUND},
            "silent_company_months": len(silent), "silent_with_a_notice_we_lack": with_unseen,
            "silent_share": silent_share,
            "silent_vendor_notices_found_in_neighbouring_day": sum(r["found"] for r in silent),
            "other_company_months": len(other), "vendor_notices_judged": judged, "found": found,
            "found_share": found_share, "at_an_edge": sum(r["edge"] for r in results),
            "unseen_with_several_companies": sum(u["codes"] > 1 for r in other for u in r["unseen"])}


def run(table: pd.DataFrame, master: pd.DataFrame, built: set[tuple[str, str]], folder: Path,
        session=None, **how) -> dict:
    """Draw, ask, compare; answers are kept in ``folder`` so that a second run asks only what is missing."""
    sample = draw(company_months(table, master, built))
    store = folder / "vendor_answers.jsonl.gz"
    held = {}
    if store.exists():
        with gzip.open(store, "rt", encoding="utf-8") as handle:
            for line in handle:
                got = json.loads(line)
                held[(got["code"], got["month"])] = got["rows"]
    vendor = Vendor(session or requests.Session(), **how)
    rows_of = dict(tuple(table.groupby("master_symbol")))
    empty = table.iloc[:0]
    results = []
    with gzip.open(store, "at", encoding="utf-8") as out:
        for row in sample.itertuples():
            key = (row.symbol[:6], row.month)
            if key not in held:
                held[key] = vendor.company_month(*key)
                out.write(json.dumps({"code": key[0], "month": key[1], "rows": held[key]}, ensure_ascii=False) + "\n")
            first = pd.Timestamp(f"{row.month}01")
            mine = rows_of.get(row.symbol, empty)
            mine = mine[(mine["dated"] >= first - pd.Timedelta(days=1))
                        & (mine["dated"] <= first + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1))]
            months = {m for p, m in built if p == row.plate}
            results.append({"symbol": row.symbol, "month": row.month, "silent": bool(row.silent),
                            **compare(held[key], mine, row.month, months)})
    return {**verdict(results), "seed": SEED, "requests": vendor.requests, "source": URL, "company_months": results}
