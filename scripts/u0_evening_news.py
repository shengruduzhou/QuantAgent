#!/usr/bin/env python3
"""CCTV's evening news (新闻联播) as text, every day since 2016-02-25: a dated source for what policy talks about.

    fetch   the list of each day and the page of each item from the broadcaster's public archive, two requests a second,
            about nine hours for ten years; goes on where it stopped; needs --allow-network
    build   one row per item and the gates: OUT/items.parquet with its manifest, OUT/checks.json

    AI_quant_venv/bin/python3 scripts/u0_evening_news.py fetch --allow-network --end 2026-12-25

The programme starts at 19:00 in Beijing. Every page says when it was last changed: an item counts as known from then on,
and never before 21:00 of its day. The archive has lost a part of its pages, mostly of the first items of a day in 2016;
its list still names them: such a row is TITLE_ONLY, with no text and no time. Two public collections that have copied the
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
FIRST_DAY = "2016-02-25"                         # the lists of the three weeks before lead to pages that are gone; there are none before
RAW, OUT = (ROOT / "runtime/data/u0/evening_news" / part for part in ("raw", "v1"))
MAX_FAILURES = 5                                 # days in a row: the host has had enough of us
SIDE_BY_SIDE, PATIENCE = 6, 45                   # days; seconds: the host takes 20 to say that a page is gone
KNOWN_FROM = pd.Timedelta(hours=21)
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


def ask(client: HttpClient, day: pd.Timestamp) -> tuple[dict, str | None]:
    """The day as the archive gives it, and what went wrong. It counts only when every page of its list came whole or is gone."""
    index = client.get(INDEX.format(day), encoding="utf-8")
    links = listed(index.text or "")
    if not index.ok or not links:
        return {}, index.error or "no item in the list"
    items = []
    for link in links:
        page = client.get(f"https://{link}", encoding="utf-8")
        whole = item(page.text) if page.ok and page.text.rstrip().endswith("</html>") else {"title": ""}
        if not gone(page.status_code, page.text) and not (whole["title"] and pd.notna(whole["published_at"])):
            return {}, f"{link}: {page.error or 'neither an item nor a page that is gone'}"
        items.append({"url": f"https://{link}", "status": page.status_code, "retrieved_at": page.retrieved_at, "html": page.text})
    if all(gone(one["status"], one["html"]) for one in items):
        return {}, "every page is gone"
    return {"date": f"{day:%Y-%m-%d}", "list": {"url": INDEX.format(day), "retrieved_at": index.retrieved_at, "html": index.text}, "items": items}, None


def file_of(raw: Path, day: pd.Timestamp) -> Path:
    return raw / f"{day:%Y}/{day:%Y%m%d}.json.gz"


def tried(raw: Path, day: pd.Timestamp) -> float:
    """When the day failed last; 0 for a day that never did."""
    mark = file_of(raw, day).with_suffix(".failed")
    return mark.stat().st_mtime if mark.exists() else 0.0


def fetch(raw: Path, days: pd.DatetimeIndex, client: HttpClient) -> int:
    """Days that failed before wait behind all others, the one tried longest ago first: they cannot stop the rest again and again."""
    lock, enough, in_a_row, failed = Lock(), Event(), 0, 0

    def one(day: pd.Timestamp) -> None:
        nonlocal in_a_row, failed
        if enough.is_set():
            return
        found, error = ask(client, day)
        path = file_of(raw, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        if error:
            path.with_suffix(".failed").touch()
        else:
            part = path.with_suffix(".part")
            part.write_bytes(gzip.compress(json.dumps(found, ensure_ascii=False).encode(), mtime=0))
            part.replace(path)
            path.with_suffix(".failed").unlink(missing_ok=True)
        with lock:
            failed, in_a_row = failed + bool(error), in_a_row + 1 if error else 0
            if error:
                print(f"{day:%Y-%m-%d} {error}", flush=True)
            if in_a_row >= MAX_FAILURES:
                enough.set()

    with ThreadPoolExecutor(SIDE_BY_SIDE) as pool:
        list(pool.map(one, sorted((day for day in days if not file_of(raw, day).exists()), key=lambda day: (tried(raw, day), day))))
    left = sum(not file_of(raw, day).exists() for day in days)
    print(f"{failed} days failed, {left} of {len(days)} are missing" + (": stopped, the host no longer answers" if enough.is_set() else ""))
    return 1 if left else 0


def table(raw: Path, days: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for day in days:
        path = file_of(raw, day)
        if not path.exists():
            continue
        kept = json.loads(gzip.decompress(path.read_bytes()))
        titles = listed(kept["list"]["html"])
        for position, one in enumerate(kept["items"]):
            lost, name = gone(one["status"], one["html"]), titles[one["url"].removeprefix("https://")]
            found = {"title": name, "text": "", "published_at": pd.NaT} if lost else item(one["html"])
            rows.append({"date": day, "position": position, **found, "listed_title": name, "source": "CCTV evening news", "source_endpoint": one["url"],
                         "retrieved_at": one["retrieved_at"], "raw_hash": "" if lost else sha256(one["html"].encode()).hexdigest(),
                         "quality_status": "PROGRAMME" if PROGRAMME.match(name) else "TITLE_ONLY" if lost else "OK" if found["text"] else "NO_TEXT"})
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
            "days with too few texts": int((text < MIN_ITEMS).sum()), **{name: round(float(share), 4) for name, share in shares.items()},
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
    parser.add_argument("command", choices=["fetch", "build"])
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
        print("fetch asks tv.cctv.com: pass --allow-network")
        return 2
    return fetch(args.raw, days, HttpClient(timeout=PATIENCE, max_bytes=1 << 20, follow_redirects=False))


if __name__ == "__main__":
    sys.exit(main())
