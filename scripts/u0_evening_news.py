#!/usr/bin/env python3
"""CCTV's evening news (新闻联播) as text, every day since 2016-02-25: a dated source for what policy talks about.

    fetch   the list of each day and the page of each item from the broadcaster's public archive, two requests a second,
            about nine hours for ten years; goes on where it stopped; needs --allow-network
    build   one row per item and the gates: OUT/items.parquet, OUT/checks.json

    AI_quant_venv/bin/python3 scripts/u0_evening_news.py fetch --allow-network --end 2026-12-25

The programme starts at 19:00 in Beijing. Every page says when it was last changed: an item counts as known from then on,
and never before 21:00 of its day. Two public collections that have copied the same pages since 2022 serve only as a check
(--collections). The texts belong to the broadcaster: for private research, not to be passed on.
Exit codes: 1 days that failed, 2 refused, 4 a gate that did not pass.
"""
from __future__ import annotations

import argparse
import gzip
import html
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantagent.data.ashare.http import RETRY_PERMANENT, HttpClient  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402

INDEX = "https://tv.cctv.com/lm/xwlb/day/{:%Y%m%d}.shtml"
FIRST_DAY = "2016-02-25"                         # the lists of the three weeks before lead to pages that are gone; there are none before
RAW, OUT = (ROOT / "runtime/data/u0/evening_news" / part for part in ("raw", "v1"))
MAX_FAILURES = 5                                 # days in a row: the host has had enough of us
SIDE_BY_SIDE, PATIENCE = 6, 45                   # days; seconds: the host takes 20 to say that a page is gone
KNOWN_FROM = pd.Timedelta(hours=21)
#: the least number of items of a day; the least share, in every year, of items with a text and a time, and of the texts that
#: a collection has word for word
MIN_ITEMS, MIN_USABLE, MIN_SAME = 5, 0.98, 0.98

LINK = re.compile(r'href="https?://(tv\.cctv\.com/\d{4}/\d\d/\d\d/VIDE\w+\.shtml)"')
TITLE = re.compile(r"<title>(.*?)</title>", re.S)
BODIES = (re.compile(r"<!--repaste\.body\.begin-->(.*?)<!--repaste\.body\.end-->", re.S),
          re.compile(r'<div class="(?:content_area|cnt_bd)"[^>]*>(.*?)</div>', re.S))
CHANGED = re.compile(r"var fdate\s*=\s*'(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)'")
LEAD = re.compile(r"^\s*央视网消息\s*[(（]\s*新闻联播\s*[)）]\s*[:：]?\s*")
COPIED = re.compile(r"^### (.*?)\n(.*?)^\[查看原文\]\(https?://([^)]+)\)", re.S | re.M)


def pages(client: HttpClient, day: pd.Timestamp) -> tuple[list[dict], str | None]:
    """The day's pages as the archive gives them, and what went wrong: a day counts only with all of them. A page that the
    archive says it does not have is kept without a text."""
    index = client.get(INDEX.format(day), encoding="utf-8")
    links = list(dict.fromkeys(LINK.findall(index.text or "")))
    if not index.ok or not links:
        return [], index.error or "no item in the list"
    out = []
    for link in links:
        page = client.get(f"https://{link}", encoding="utf-8")
        if not page.ok and page.retry_class != RETRY_PERMANENT:
            return [], f"{link}: {page.error}"
        out.append({"url": f"https://{link}", "retrieved_at": page.retrieved_at, "html": page.text if page.ok else None})
    return out, None


def file_of(raw: Path, day: pd.Timestamp) -> Path:
    return raw / f"{day:%Y}/{day:%Y%m%d}.json.gz"


def fetch(raw: Path, days: pd.DatetimeIndex, client: HttpClient) -> int:
    lock, enough, in_a_row, failed = Lock(), Event(), 0, 0

    def one(day: pd.Timestamp) -> None:
        nonlocal in_a_row, failed
        if enough.is_set():
            return
        found, error = pages(client, day)
        if not error:
            path = file_of(raw, day)
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(gzip.compress(json.dumps({"date": f"{day:%Y-%m-%d}", "items": found}, ensure_ascii=False).encode(), mtime=0))
            part.replace(path)
        with lock:
            failed, in_a_row = failed + bool(error), in_a_row + 1 if error else 0
            if error:
                print(f"{day:%Y-%m-%d} {error}", flush=True)
            if in_a_row >= MAX_FAILURES:
                enough.set()

    with ThreadPoolExecutor(SIDE_BY_SIDE) as pool:
        list(pool.map(one, [day for day in days if not file_of(raw, day).exists()]))
    left = sum(not file_of(raw, day).exists() for day in days)
    print(f"{failed} days failed, {left} of {len(days)} are missing" + (": stopped, the host no longer answers" if enough.is_set() else ""))
    return 1 if left else 0


def plain(body: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</p>|<br\s*/?>", "\n", body)))
    return LEAD.sub("", re.sub(r"[ \t\u3000\xa0]*\n\s*", "\n", text).strip())


def item(page: str) -> dict:
    """Title, text and time of the last change as one page prints them; what it does not print stays empty."""
    title, body, changed = TITLE.search(page), next((m for m in (b.search(page) for b in BODIES) if m), None), CHANGED.search(page)
    return {"title": re.sub(r"^\s*\[视频\]|_CCTV.*$", "", html.unescape(title[1]), flags=re.S).strip() if title else "",
            "text": plain(body[1]) if body else "", "published_at": pd.Timestamp(changed[1]) if changed else pd.NaT}


def table(raw: Path, days: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for day in days:
        path = file_of(raw, day)
        if path.exists():
            for position, one in enumerate(json.loads(gzip.decompress(path.read_bytes()))["items"]):
                rows.append({"date": day, "position": position, **item(one["html"] or ""), "source": "CCTV evening news",
                             "source_endpoint": one["url"], "retrieved_at": one["retrieved_at"], "raw_hash": sha256((one["html"] or "").encode()).hexdigest()})
    rows = pd.DataFrame(rows, columns=["date", "position", "title", "text", "published_at", "source", "source_endpoint", "retrieved_at", "raw_hash"])
    rows = rows.astype({"date": "datetime64[ns]", "published_at": "datetime64[ns]"})
    rows["available_at"] = rows["published_at"].where(rows["published_at"] > rows["date"] + KNOWN_FROM, rows["date"] + KNOWN_FROM)
    rows.loc[rows["published_at"].isna(), "available_at"] = pd.NaT
    rows["quality_status"] = "OK"
    rows.loc[rows["published_at"].isna(), "quality_status"] = "NO_TIME"
    rows.loc[rows["text"].eq(""), "quality_status"] = "NO_TEXT"
    return rows


def bare(text: str) -> str:
    """The characters alone: marks, spaces and the lead-in "央视网消息（新闻联播）" differ from one copy to the next."""
    return re.sub(r"[\W_]", "", text).removeprefix("央视网消息新闻联播")


def copied(folder: Path) -> dict[str, str]:
    """Address and text of every item of a collection: one file a day, "### title", the text, a link to the page."""
    return {link: plain(text) for path in sorted(folder.glob("*.md"))
            for _, text, link in COPIED.findall(path.read_text(encoding="utf-8"))}


def check(rows: pd.DataFrame, days: pd.DatetimeIndex, collections: list[Path]) -> dict:
    """The gates, for the items: ``position`` 0 is the page of the whole programme, often without a text."""
    items = rows[rows["position"] > 0]
    year, count = items["date"].dt.year, items.groupby("date").size().reindex(days, fill_value=0)
    usable = items["quality_status"].eq("OK").groupby(year).mean()
    late = items["available_at"].gt(items["date"] + KNOWN_FROM).groupby(year).mean()
    report = {"days": len(days), "rows": len(rows), "days without the least number of items": [f"{d:%Y-%m-%d}" for d in count.index[count < MIN_ITEMS]],
              "usable by year": usable.round(4).to_dict(), "known later than 21:00 by year": late.round(4).to_dict(), "collections": {}}
    passed = len(rows) > 0 and count.min() >= MIN_ITEMS and usable.min() >= MIN_USABLE
    ours = {url.split("//")[1]: bare(text) for url, text in zip(rows["source_endpoint"], rows["text"])}
    for folder in collections:
        theirs = {link: bare(text) for link, text in copied(folder).items() if link in ours and text}
        same = sum(ours[link] == text for link, text in theirs.items()) / len(theirs) if theirs else 0.0
        report["collections"][folder.as_posix()] = {"items in both": len(theirs), "same text": round(same, 4)}
        passed &= same >= MIN_SAME
    return {"passed": bool(passed), **report}


def build(raw: Path, out: Path, days: pd.DatetimeIndex, collections: list[Path]) -> int:
    rows = table(raw, days)
    report = check(rows, days, collections)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "items.parquet", index=False)
    (out / "checks.json").write_text(json.dumps({**report, "sha256": hash_file(out / "items.parquet")}, indent=1, ensure_ascii=False))
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["passed"] else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fetch", "build"])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--start", default=FIRST_DAY)
    parser.add_argument("--end", required=True, help="last day of broadcast")
    parser.add_argument("--collections", type=Path, nargs="*", default=[], help="build: folders with one .md file a day to compare with")
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args(argv)
    days = pd.date_range(max(args.start, FIRST_DAY), args.end, freq="D")
    if args.command == "build":
        return build(args.raw, args.out, days, args.collections)
    if not args.allow_network:
        print("fetch asks tv.cctv.com: pass --allow-network")
        return 2
    return fetch(args.raw, days, HttpClient(timeout=PATIENCE, max_bytes=4 << 20))


if __name__ == "__main__":
    raise SystemExit(main())
