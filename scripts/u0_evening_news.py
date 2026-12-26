#!/usr/bin/env python3
"""CCTV's evening news (新闻联播) as text, every day since 2016-02-25: a dated source for what policy talks about.

    fetch   the list of each day and the page of each item from the broadcaster's public archive, two requests a second,
            about nine hours for ten years; goes on where it stopped; needs --allow-network
    copies  after it: what the broadcaster has lost, as the Internet Archive kept it, 24 requests a minute, about 90
            minutes; goes on where it stopped; needs --allow-network
    build   one row per item and the gates: OUT/items.parquet with its manifest, OUT/checks.json

    AI_quant_venv/bin/python3 scripts/u0_evening_news.py fetch --allow-network --end 2026-12-25

The programme starts at 19:00 in Beijing. Every page says when it was last changed: an item counts as known from then on,
and never before 21:00 of its day. The archive has lost a part of its pages, mostly of the first items of a day in 2016;
its list still names them: such a row has the text and the time of the first whole copy, and says so in its source, or it is
TITLE_ONLY, with no text and no time. Two public collections that have copied the
same pages since 2022 serve only as a check. The texts belong to the broadcaster: for private research, not to be passed on.
Exit codes: 1 days that failed, 2 refused, 4 a gate that did not pass.
"""
from __future__ import annotations

import argparse
import gzip
import html
import json
import re
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantagent.data.ashare.http import HttpClient  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame  # noqa: E402

INDEX = "https://tv.cctv.com/lm/xwlb/day/{:%Y%m%d}.shtml"
COPIES, COPY = "https://web.archive.org/cdx/search/cdx", "https://web.archive.org/web/{}id_/{}"      # what it holds; one page as it was
FIRST_DAY = "2016-02-25"                         # the lists of the three weeks before lead to pages that are gone; there are none before
RAW, OUT = (ROOT / "runtime/data/u0/evening_news" / part for part in ("raw", "v1"))
MAX_FAILURES = 5                                 # days in a row: the host has had enough of us
SIDE_BY_SIDE, PATIENCE = 6, 45                   # days; seconds: the host takes 20 to say that a page is gone
MAX_COPIES = 5                                   # of one page, the oldest first: some are cut off, or show only that it was gone
NO_COPY, NOT_LOST = "no copy of the list", "the broadcaster still has the list: fetch the day"          # answers, not refusals
NOT_SERVED = (302, 404)                          # the Internet Archive lists a copy that it cannot show, and points to the next one
KNOWN_FROM = pd.Timedelta(hours=21)
SOURCE, OF_COPY = "CCTV evening news", ", copy in web.archive.org of "        # and its time, UTC
#: Every day has this many items, and as many with a text; this share of a year's items has one, and the archive's list and the
#: collections have this share word for word.
MIN_ITEMS, MIN_SHARE = 5, 0.98

LINK = re.compile(r'href="https?://(tv\.cctv\.com/\d{4}/\d\d/\d\d/VIDE\w+\.shtml)"')
CHANGED = re.compile(r"var fdate\s*=\s*'(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)'")
#: Some pages of 2016 have only this line, once. On all 2,702 pages of the first 200 days with both it is the same time, to the minute.
CHANGED_LINE = re.compile(r"更新时间：(?:</em>)?(\d{4})年(\d\d)月(\d\d)日 (\d\d:\d\d)")
LEAD = re.compile(r"^央视网消息\s*[(（]\s*新闻联播\s*[)）]\s*[:：]?\s*")
PROGRAMME = re.compile(r"《新闻联播》\s*\d{8}")
TAG = re.compile(r"</?[A-Za-z!][^<>]*>")          # 《实施<促进科技成果转化法>若干规定》 names a law, not a tag
COLUMNS = ["date", "position", "title", "text", "published_at", "available_at", "quality_status", "confidence", "source", "source_endpoint",
           "retrieved_at", "raw_hash", "listed_title"]


def between(text: str, start: str, end: str) -> str:
    """What stands between two marks; empty unless both are there. No regular expression: a page cannot make it slow."""
    _, _, rest = text.partition(start)
    inside, closed, _ = rest.partition(end)
    return inside if closed else ""


def plain(body: str) -> str:
    text = html.unescape(TAG.sub("", re.sub(r"</p>|<br[^<>]*>", "\n", body)))
    return LEAD.sub("", "\n".join(filter(None, (line.strip() for line in text.split("\n")))))


def bare(text: str) -> str:
    """The characters alone: marks, spaces and the lead-in "央视网消息（新闻联播）" differ from one copy to the next."""
    return re.sub(r"[\W_]", "", text).removeprefix("央视网消息新闻联播")


def title_of(text: str) -> str:
    return plain(text).partition("_CCTV")[0].removeprefix("[视频]").strip()


def listed(page: str) -> dict[str, str]:
    """Address and title of every item in the list of a day, in its order; the list has had three forms since 2016."""
    found: dict[str, str] = {}
    for anchor in page.split("<a ")[1:]:
        anchor = anchor.partition("</a>")[0]
        if link := LINK.search(anchor):
            title = between(anchor, ' title="', '"') or between(anchor, '<div class="title">', "</div>") or anchor.partition(">")[2]
            found[link[1]] = found.get(link[1]) or title_of(title)
    return found


def gone(status: int | None, page: str | None) -> bool:
    """The archive says that it no longer has the page: in the status, or with the error page it sends instead."""
    return status in (404, 410) or bool(page) and len(page) < 1000 and "cntv.cn/error.html" in page


def item(page: str) -> dict:
    """Title, text and time of the last change as one page prints them; what it does not print stays empty."""
    body = between(page, "<!--repaste.body.begin-->", "<!--repaste.body.end-->")
    for old in ("content_area", "cnt_bd"):
        body = body or between(between(page, f'<div class="{old}"', "</div>") + "</div>", ">", "</div>")
    exact, lines = CHANGED.search(page), CHANGED_LINE.findall(page)
    changed = exact[1] if exact else "{}/{}/{} {}:59".format(*lines[0]) if len(lines) == 1 and "fdate" not in page else None
    return {"title": title_of(between(page, "<title>", "</title>")), "text": plain(body),
            "published_at": pd.to_datetime(changed, format="%Y/%m/%d %H:%M:%S", errors="coerce")}


def whole(page: str | None) -> bool:
    """The page came to its end and prints a title and a time."""
    found = item(page) if page and page.rstrip().endswith("</html>") else {"title": ""}
    return bool(found["title"]) and pd.notna(found["published_at"])


def ask(client: HttpClient, day: pd.Timestamp, index: dict | None = None) -> tuple[dict, str | None]:
    """The day as the archive gives it, and what went wrong. It counts only when every page of its list came whole or is gone."""
    if index is None:
        page = client.get(INDEX.format(day), encoding="utf-8")
        if not page.ok:
            return {}, page.error
        index = {"url": INDEX.format(day), "retrieved_at": page.retrieved_at, "html": page.text}
    items = []
    for link in listed(index["html"]):
        page = client.get(f"https://{link}", encoding="utf-8")
        if not gone(page.status_code, page.text) and not (page.ok and whole(page.text)):
            return {}, f"{link}: {page.error or 'neither an item nor a page that is gone'}"
        items.append({"url": f"https://{link}", "status": page.status_code, "retrieved_at": page.retrieved_at, "html": page.text})
    if all(gone(one["status"], one["html"]) for one in items):
        return {}, "every page is gone" if items else "no item in the list"
    return {"date": f"{day:%Y-%m-%d}", "list": index, "items": items}, None


def theirs(page: str | None) -> bool:
    """A page of the broadcaster, whole or not, and not a notice of the Internet Archive."""
    return bool(page) and ("cctv.com" in page or "cntv.cn" in page) and "archive.org" not in page


def copy_of(client: HttpClient, url: str, fits: Callable[[str], bool], since: str = "") -> tuple[dict, str | None]:
    """The oldest copy of a page in the Internet Archive that fits, or else the copies that were tried; and what went wrong."""
    asked = {"url": url, "output": "json", "filter": "statuscode:200", "fl": "timestamp", "from": since or None, "limit": MAX_COPIES}
    known = client.get(COPIES, params=asked, encoding="utf-8")
    times = re.findall(r'\["(\d{14})"\]', known.text or "")
    if not known.ok or not times and known.text.strip() != "[]":
        return {}, known.error or "not a list of copies"
    tried = {}
    for time in [time for time in times if time >= since][:MAX_COPIES]:
        page = client.get(COPY.format(time, url), encoding="utf-8")
        if page.ok and theirs(page.text) and fits(page.text):
            return {"url": COPY.format(time, url), "copied_at": time, "retrieved_at": page.retrieved_at, "html": page.text}, None
        if not (page.ok and theirs(page.text) or page.status_code in NOT_SERVED):
            return {}, page.error or "neither a copy nor a page of the broadcaster"
        tried[time] = page.status_code
    return {"tried": tried}, None


def day_of_copy(client: HttpClient, day: pd.Timestamp) -> tuple[dict, str | None]:
    """A day whose list the broadcaster has lost: the list from a copy made when the day was over, its items from the broadcaster."""
    page = client.get(INDEX.format(day), encoding="utf-8")
    if not gone(page.status_code, page.text):
        return {}, page.error or NOT_LOST
    index, error = copy_of(client, INDEX.format(day), lambda page: bool(listed(page)), since=f"{day:%Y%m%d}160000")      # midnight in Beijing
    return ask(client, day, index) if "html" in index else ({}, error or NO_COPY)


def lost(kept: dict) -> dict[str, str]:
    """Address and listed title of the day's items whose page is gone; the whole programme has no text to lose."""
    titles = listed(kept["list"]["html"])
    named = {one["url"]: titles[one["url"].removeprefix("https://")] for one in kept["items"] if gone(one["status"], one["html"])}
    return {url: title for url, title in named.items() if not PROGRAMME.match(title)}


def copies_of(client: HttpClient, raw: Path, day: pd.Timestamp) -> tuple[dict, str | None]:
    """A copy of every page that the day has lost, or what was tried for it; it counts only when all were asked for."""
    found = {}
    for url, title in lost(read(file_of(raw, day))).items():
        found[url], error = copy_of(client, url, lambda page: whole(page) and bool(item(page)["text"]) and bare(item(page)["title"]) == bare(title))
        if error:
            return {}, f"{url}: {error}"
    return {"date": f"{day:%Y-%m-%d}", "copies": found}, None


def read(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def file_of(raw: Path, day: pd.Timestamp, kind: str = "") -> Path:
    return raw / f"{day:%Y}/{day:%Y%m%d}{kind}.json.gz"


def tried(path: Path) -> float:
    """When a file failed last; 0 for one that never did."""
    mark = path.with_suffix(".failed")
    return mark.stat().st_mtime if mark.exists() else 0.0


def keep(raw: Path, days: pd.DatetimeIndex, ask: Callable[[pd.Timestamp], tuple[dict, str | None]], kind: str = "", enough: Event | None = None) -> int:
    """One file for each day that `ask` brings whole. Days that failed before wait behind all others, the one tried longest ago
    first: they cannot stop the rest again and again."""
    lock, enough, in_a_row, failed = Lock(), enough or Event(), 0, 0

    def one(day: pd.Timestamp) -> None:
        nonlocal in_a_row, failed
        if enough.is_set():
            return
        found, error = ask(day)
        path = file_of(raw, day, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        if error:
            path.with_suffix(".failed").touch()
        else:
            part = path.with_suffix(".part")
            part.write_bytes(gzip.compress(json.dumps(found, ensure_ascii=False).encode(), mtime=0))
            part.replace(path)
            path.with_suffix(".failed").unlink(missing_ok=True)
        with lock:
            failed, in_a_row = failed + bool(error), in_a_row + 1 if error and error not in (NO_COPY, NOT_LOST) else 0
            if error:
                print(f"{day:%Y-%m-%d} {error}", flush=True)
            if in_a_row >= MAX_FAILURES:
                enough.set()

    with ThreadPoolExecutor(SIDE_BY_SIDE) as pool:
        list(pool.map(one, sorted((day for day in days if not file_of(raw, day, kind).exists()), key=lambda day: (tried(file_of(raw, day, kind)), day))))
    left = sum(not file_of(raw, day, kind).exists() for day in days)
    print(f"{failed} days failed, {left} of {len(days)} are missing" + (": stopped, the host no longer answers" if enough.is_set() else ""))
    return 1 if left else 0


def fetch(raw: Path, days: pd.DatetimeIndex, client: HttpClient) -> int:
    return keep(raw, days, lambda day: ask(client, day))


def fetch_copies(raw: Path, days: pd.DatetimeIndex, client: HttpClient) -> int:
    """First the days without a list, then the pages that are gone. A day that the Internet Archive lacks too stays missing."""
    enough = Event()                             # who no longer answers the first question is not asked the second
    left = keep(raw, days, lambda day: day_of_copy(client, day), enough=enough)
    holes = pd.DatetimeIndex([day for day in days if file_of(raw, day).exists() and lost(read(file_of(raw, day)))])
    return max(left, keep(raw, holes, lambda day: copies_of(client, raw, day), ".copies", enough))


def table(raw: Path, days: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for day in days:
        path = file_of(raw, day)
        if not path.exists():
            continue
        kept, copied = read(path), file_of(raw, day, ".copies")
        titles, copies = listed(kept["list"]["html"]), read(copied)["copies"] if copied.exists() else {}
        for position, one in enumerate(kept["items"]):
            name, copy = titles[one["url"].removeprefix("https://")], copies.get(one["url"], {})
            page = copy if "html" in copy else None if gone(one["status"], one["html"]) else one
            found = item(page["html"]) if page else {"title": name, "text": "", "published_at": pd.NaT}
            rows.append({"date": day, "position": position, **found, "listed_title": name, "source_endpoint": one["url"],
                         "source": SOURCE + (OF_COPY + copy["copied_at"] if page is copy else ""), "retrieved_at": (page or one)["retrieved_at"],
                         "raw_hash": sha256(page["html"].encode()).hexdigest() if page else "",
                         "quality_status": "PROGRAMME" if PROGRAMME.match(name) else "TITLE_ONLY" if not page else "OK" if found["text"] else "NO_TEXT"})
    rows = pd.DataFrame(rows, columns=COLUMNS).astype({"date": "datetime64[ns]", "published_at": "datetime64[ns]"})
    rows["available_at"] = rows["published_at"].where(rows["published_at"] > rows["date"] + KNOWN_FROM, rows["date"] + KNOWN_FROM)
    rows.loc[rows["published_at"].isna(), "available_at"] = pd.NaT
    rows["confidence"] = rows["quality_status"].eq("OK").astype(float)       # the broadcaster's own words, or none
    return rows


def copied(folder: Path) -> dict[str, tuple[pd.Timestamp, str]]:
    """Day and text of every item of a collection: one file a day, "### title", the text, a link to the page."""
    found = {}
    for path in sorted(folder.glob("*.md")):
        for part in path.read_text(encoding="utf-8").split("\n### ")[1:]:
            text, _, link = part.partition("\n")[2].partition("[查看原文](")
            found[link.partition(")")[0].split("//")[-1]] = pd.Timestamp(path.stem), plain(text)
    return found


def check(rows: pd.DataFrame, days: pd.DatetimeIndex, collections: list[Path]) -> dict:
    """The gates of every year. Titles: no day is missing, and the list names the items as their pages do. Texts: the items have
    one, and each collection of that year has the same; NOT COMPARED where there is none."""
    items = rows[rows["quality_status"] != "PROGRAMME"]
    ours = {url.removeprefix("https://"): bare(text) for url, text in zip(rows["source_endpoint"], rows["text"])}
    theirs = {folder.parent.name if folder.name == "news" else folder.name: copied(folder) for folder in collections}
    twice = int(rows["source_endpoint"].duplicated().sum())
    report: dict = {"rows": len(rows), "days": len(days), "the same address twice": twice, "years": {}}
    for year in sorted(set(days.year)):
        of_year, mine = days[days.year == year], items[items["date"].dt.year == year]
        count = mine.groupby("date").size().reindex(of_year, fill_value=0)
        text = mine[mine["quality_status"] == "OK"].groupby("date").size().reindex(of_year, fill_value=0)
        page = mine[~mine["quality_status"].eq("TITLE_ONLY")]
        named = [bare(a) == bare(b) for a, b in zip(page["title"], page["listed_title"])]
        shares = {"items with a title": mine["title"].ne("").sum() / max(len(mine), 1), "same title in the list": sum(named) / max(len(named), 1),
                  "items with a text": text.sum() / max(len(mine), 1), "changed after 21:00": mine["available_at"].gt(mine["date"] + KNOWN_FROM).sum() / max(len(mine), 1)}
        same = {}
        for name, copy in theirs.items():
            wanted = {link: bare(words) for link, (day, words) in copy.items() if day in of_year and bare(words)}
            if wanted:
                same[name] = {"items": len(wanted), "same text here": sum(ours.get(link) == words for link, words in wanted.items()) / len(wanted)}
        titles = not twice and count.min() >= MIN_ITEMS and shares["items with a title"] == 1 and shares["same title in the list"] >= MIN_SHARE
        texts = titles and text.min() >= MIN_ITEMS and shares["items with a text"] >= MIN_SHARE and all(c["same text here"] >= MIN_SHARE for c in same.values())
        report["years"][int(year)] = {
            "days": len(of_year), "items": int(count.sum()), "days with too few items": [f"{day:%Y-%m-%d}" for day in of_year[(count < MIN_ITEMS).to_numpy()]],
            "days with too few texts": int((text < MIN_ITEMS).sum()),
            "texts of copies": int((mine["source"].str.contains(OF_COPY, regex=False) & mine["quality_status"].eq("OK")).sum()), **{name: round(float(share), 4) for name, share in shares.items()},
            "collections": same, "titles": "PASS" if titles else "FAIL", "texts": "FAIL" if not texts else "PASS" if same else "NOT COMPARED"}
    return report


def build(raw: Path, out: Path, days: pd.DatetimeIndex, collections: list[Path]) -> int:
    rows = table(raw, days)
    report = check(rows, days, collections)
    path = out / "items.parquet"
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(path, index=False)
    verdicts = {year: (found["titles"], found["texts"]) for year, found in report["years"].items()}
    early = int((rows["available_at"] < rows[["published_at"]].assign(least=rows["date"] + KNOWN_FROM).max(axis=1)).sum())
    manifest = build_manifest_for_frame(
        dataset_name="evening_news", vendor="tv.cctv.com", frame=rows, output_paths=[path], raw_paths=[raw], start_date=f"{days[0]:%Y-%m-%d}",
        end_date=f"{days[-1]:%Y-%m-%d}", required_columns=COLUMNS, pit_violation_count=early, extra=report,
        warnings=[f"{year}: titles {titles}, texts {texts}" for year, (titles, texts) in verdicts.items() if (titles, texts) != ("PASS", "PASS")])
    failed = bool(early) or any("FAIL" in both for both in verdicts.values())
    manifest.quality_status = "failed" if failed else manifest.quality_status
    manifest.write(out / "items.manifest.json")
    (out / "checks.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 4 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fetch", "copies", "build"])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--start", default=FIRST_DAY)
    parser.add_argument("--end", required=True, help="last day of broadcast, yesterday at the latest: a list grows during its evening")
    parser.add_argument("--collections", type=Path, nargs="*", default=[], help="build: folders with one .md file a day to compare with")
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args(argv)
    days = pd.date_range(max(args.start, FIRST_DAY), args.end, freq="D")
    if not len(days) or days[-1] >= pd.Timestamp.now("Asia/Shanghai").tz_localize(None).normalize():
        print("--end has to be a day that is over in Beijing, and not before --start")
        return 2
    if args.command == "build":
        return build(args.raw, args.out, days, args.collections)
    if not args.allow_network:
        print(f"{args.command} asks {'web.archive.org' if args.command == 'copies' else 'tv.cctv.com'}: pass --allow-network")
        return 2
    if args.command == "copies":                 # asked once: who is refused by the Internet Archive has to wait, not to ask again
        return fetch_copies(args.raw, days, HttpClient(timeout=PATIENCE, max_attempts=1, max_bytes=1 << 20, follow_redirects=False))
    return fetch(args.raw, days, HttpClient(timeout=PATIENCE, max_bytes=1 << 20, follow_redirects=False))


if __name__ == "__main__":
    sys.exit(main())
