"""The evening news: a day counts only with all its pages, an item only from the time its page gives, a lost page only as a title."""
from __future__ import annotations

import gzip
import json
import os
import re
import time
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare.http import HOST_MIN_INTERVAL, RETRY_OK, RETRY_PERMANENT, RETRY_TRANSIENT, FetchOutcome
from scripts import u0_evening_news as news

DAY = pd.Timestamp("2016-03-01")
DAYS = pd.DatetimeIndex([DAY])
OLD = """<html><title>[视频]国务院公布《决定》</title><script src="http://js.player.cntv.cn/creator.js"></script><script>var fdate='{}';</script>
<div class="content_area" id="x"><p><strong>央视网消息</strong>(新闻联播)：国务院公布&ldquo;决定&rdquo;。</p>
<p>　　自公布之日起施行。</p></div><div>其他</div></html>
"""
NEW = """<html><title>[视频]国务院公布《决定》_CCTV节目官网-CCTV-1_央视网(cctv.com)</title><script>var fdate='{}';</script>
<div class="cnt_bd"><!--repaste.body.begin--><p>央视网消息（新闻联播）：国务院公布“决定”。</p><div>自公布之日起施行。</div><!--repaste.body.end--></div></html>"""
#: The three forms the list of a day has had: 2016, 2017 to 2021, since then (each item twice, first as a picture).
LISTED = ['<li><a href="http://{0}" target="_blank">\n[视频]{1}\n</a></li>',
          '<li> <a href="http://{0}" target="_blank"> <div class="imgbox"><img src="x.jpg"></div><div class="text"><div class="title">[视频]{1}</div><div>00:02:15</div></div> </a></li>',
          '<li><a href="https://{0}" target="_blank" alt="[视频]{1}" title="[视频]{1}"> <img src="x.jpg" alt="" title="" /> </a><span>00:30</span><a href="https://{0}" title="[视频]{1}">{1}</a></li>']
AT_SEVEN = "2016/03/01 19:09:13"
LOST = "<html>\r\n<head>\r\n<script>window.location.href='http://www.cntv.cn/error.html';</script>\r\n</head>\r\n</html>\r\n"


class Archive:
    def __init__(self, pages: dict[str, FetchOutcome]):
        self.pages, self.asked = pages, []

    def get(self, url, params=None, encoding=None):
        if params:
            of_a_day = re.search(r"/day/(\d{8})\.shtml$", params["url"])
            assert (params["filter"], params["limit"], params["from"]) == ("statuscode:200", news.MAX_COPIES, of_a_day and of_a_day[1] + "160000")
            url = f"{url}?{params['url']}"
        self.asked.append(url)
        return self.pages[url]


def served(text: str) -> FetchOutcome:
    return FetchOutcome(True, "", RETRY_OK, 200, text=text)


def refused(status: int) -> FetchOutcome:
    return FetchOutcome(False, "", RETRY_PERMANENT, status, error=f"HTTP {status}")


SILENT = FetchOutcome(False, "", RETRY_TRANSIENT, None, error="ReadTimeout")


def link(name: str, day: pd.Timestamp = DAY) -> str:
    return f"tv.cctv.com/{day:%Y/%m/%d}/VIDE{name}{day:%y%m%d}.shtml"


def archive(day: pd.Timestamp = DAY, names: str = "abcdef", **changed: FetchOutcome) -> Archive:
    listed = "".join(LISTED[i % 3].format(link(name, day), "国务院公布《决定》") for i, name in enumerate(names))
    pages = {news.INDEX.format(day): served(listed)}
    pages |= {f"https://{link(name, day)}": served((OLD if i % 2 else NEW).format(f"{day:%Y/%m/%d} 19:09:13")) for i, name in enumerate(names)}
    return Archive(pages | {f"https://{link(name, day)}": answer for name, answer in changed.items()})


NOTICE = served("<html>Please slow down: tv.cctv.com was asked for too often. info@archive.org</html>")


def copied(url: str, *pages: FetchOutcome, first: int = 2) -> dict[str, FetchOutcome]:
    """What the Internet Archive answers for an address of which it holds these pages, one a day from this day of March on."""
    times = [f"201603{i + first:02}110023" for i in range(len(pages))]
    kept = {news.COPY.format(at, url): page for at, page in zip(times, pages)}
    return {f"{news.COPIES}?{url}": served(json.dumps([["timestamp"], *([at] for at in times)] if times else [])), **kept}


def rows_of(folder: Path, source: Archive) -> pd.DataFrame:
    assert news.fetch(folder, DAYS, source) == 0
    return news.table(folder, DAYS)


def test_a_day_is_kept_with_all_its_pages_and_not_asked_for_again(tmp_path):
    source = archive()
    rows = rows_of(tmp_path, source)
    assert rows["source_endpoint"].tolist() == [f"https://{link(name)}" for name in "abcdef"]
    assert set(rows["title"]) == set(rows["listed_title"]) == {"国务院公布《决定》"} and set(rows["quality_status"]) == {"OK"}
    source.asked.clear()
    assert news.fetch(tmp_path, DAYS, source) == 0 and source.asked == []


@pytest.mark.parametrize("answer", [SILENT, refused(418), refused(302), served("<html><title>请输入验证码</title></html>"), served(""),
                                    served(OLD.format(AT_SEVEN)[:-20]), served(OLD.replace("fdate", "other")), served(OLD.format("2016/02/31 19:09:13")),
                                    served(OLD.format(AT_SEVEN).replace("[视频]国务院公布《决定》", "[视频]"))])
def test_a_day_is_not_kept_when_a_page_is_neither_an_item_nor_gone(tmp_path, answer):
    assert news.fetch(tmp_path, DAYS, archive(c=answer)) == 1
    assert not list(tmp_path.rglob("*.gz"))


@pytest.mark.parametrize("line", ["更新时间：2016年03月01日 21:27", "更新时间：</em>2016年03月01日 21:27"])
def test_a_page_without_the_exact_time_is_known_when_the_minute_of_its_line_is_over(tmp_path, line):
    page = OLD.replace("fdate", "other").replace("<div>其他</div>", f"<p><em>{line}</p>")
    assert rows_of(tmp_path / "a", archive(c=served(page))).loc[2, ["published_at", "available_at"]].tolist() == [pd.Timestamp("2016-03-01 21:27:59")] * 2
    twice = page.replace("</html>", line + "</html>")
    unreadable = page.replace("other", "fdate")
    assert "fdate" in unreadable and pd.isna([news.item(one)["published_at"] for one in (twice, unreadable)]).all()
    both = OLD.format(AT_SEVEN).replace("<div>其他</div>", f"<p><em>{line}</p>")
    assert rows_of(tmp_path / "b", archive(c=served(both))).loc[2, "published_at"] == pd.Timestamp("2016-03-01 19:09:13")


@pytest.mark.parametrize("answer", [refused(404), refused(410), served(LOST)])
def test_of_a_page_that_is_gone_the_title_stays_and_it_is_never_known(tmp_path, answer):
    lost = rows_of(tmp_path, archive(c=answer)).loc[2]
    assert (lost["quality_status"], lost["title"], lost["text"], lost["raw_hash"], lost["confidence"]) == ("TITLE_ONLY", "国务院公布《决定》", "", "", 0.0)
    assert pd.isna(lost["published_at"]) and pd.isna(lost["available_at"])


EMPTY = OLD.replace(OLD[OLD.index("<p><strong>"):OLD.index("</div>")], "")


def test_a_lost_page_has_the_text_and_the_time_of_its_oldest_whole_copy(tmp_path):
    source, address = archive(c=refused(404)), f"https://{link('c')}"
    copy, later = OLD.format("2016/03/01 19:12:00"), OLD.format("2016/03/05 10:00:00").replace("自公布之日起施行。", "已经修改。")
    good = FetchOutcome(True, "", RETRY_OK, 200, text=copy, retrieved_at="2026-12-26T12:00:00+00:00")
    source.pages |= copied(address, served(LOST), served(EMPTY.format(AT_SEVEN)), served(OLD.format(AT_SEVEN)[:-20]), good, served(later))
    before = rows_of(tmp_path, source)
    assert news.fetch_copies(tmp_path, DAYS, source) == 0
    rows = news.table(tmp_path, DAYS)
    row = rows.loc[2]
    assert (row["quality_status"], row["title"], row["text"], row["confidence"]) == ("OK", "国务院公布《决定》", "国务院公布“决定”。\n自公布之日起施行。", 1.0)
    assert (row["published_at"], row["available_at"]) == (pd.Timestamp("2016-03-01 19:12:00"), pd.Timestamp("2016-03-01 21:00"))
    assert (row["source"], row["source_endpoint"]) == ("CCTV evening news, copy in web.archive.org of 20160305110023", address)
    assert (row["raw_hash"], row["retrieved_at"]) == (sha256(copy.encode()).hexdigest(), "2026-12-26T12:00:00+00:00")
    pd.testing.assert_frame_equal(rows.drop(index=2), before.drop(index=2))
    assert set(before["source"]) == {"CCTV evening news"}
    assert news.build(tmp_path, tmp_path / "out", DAYS, []) == 0
    assert json.loads((tmp_path / "out/checks.json").read_text())["years"]["2016"]["texts of copies"] == 1


def test_a_copy_that_the_internet_archive_cannot_show_leaves_the_next_one(tmp_path):
    source, address = archive(c=refused(404)), f"https://{link('c')}"
    source.pages |= copied(address, refused(302), refused(404), served(OLD.format(AT_SEVEN)))
    rows_of(tmp_path, source)
    assert news.fetch_copies(tmp_path, DAYS, source) == 0
    assert news.table(tmp_path, DAYS).loc[2, "source"].endswith("20160304110023")


@pytest.mark.parametrize("pages, tried", [([], {}), ([served(LOST)], {"20160302110023": 200}), ([served(EMPTY.format(AT_SEVEN))], {"20160302110023": 200}),
                                          ([served(OLD.format(AT_SEVEN).replace("《决定》", "《办法》"))], {"20160302110023": 200}),
                                          ([refused(302), refused(404)], {"20160302110023": 302, "20160303110023": 404})])
def test_a_page_without_a_copy_that_fits_stays_a_title_and_is_not_asked_for_again(tmp_path, pages, tried):
    source, address = archive(c=refused(404)), f"https://{link('c')}"
    source.pages |= copied(address, *pages)
    before = rows_of(tmp_path, source)
    assert news.fetch_copies(tmp_path, DAYS, source) == 0
    assert news.read(news.file_of(tmp_path, DAY, ".copies"))["copies"] == {address: {"tried": tried}}
    pd.testing.assert_frame_equal(news.table(tmp_path, DAYS), before)
    source.asked.clear()
    assert news.fetch_copies(tmp_path, DAYS, source) == 0 and source.asked == []


def test_of_one_page_only_a_few_copies_are_asked_for(tmp_path):
    source, address = archive(c=refused(404)), f"https://{link('c')}"
    source.pages |= copied(address, *[served(LOST)] * 20)
    rows_of(tmp_path, source)
    source.asked.clear()
    assert news.fetch_copies(tmp_path, DAYS, source) == 0 and len(source.asked) == 1 + news.MAX_COPIES


@pytest.mark.parametrize("answers", [{"list": SILENT}, {"list": refused(429)}, {"list": served("")}, {"list": NOTICE}, {"page": SILENT}, {"page": refused(429)},
                                     {"page": served("")}, {"page": NOTICE}, {"page": served("<html>Too many requests</html>")},
                                     {"page": served(OLD.format(AT_SEVEN).replace("其他", "the frame of web.archive.org"))}])
def test_a_copy_that_did_not_come_is_asked_for_again(tmp_path, answers):
    source, address = archive(c=refused(404)), f"https://{link('c')}"
    good = copied(address, served(OLD.format(AT_SEVEN)))
    source.pages |= {url: answers.get("list" if url.startswith(news.COPIES) else "page", page) for url, page in good.items()}
    rows_of(tmp_path, source)
    assert news.fetch_copies(tmp_path, DAYS, source) == 1
    assert news.table(tmp_path, DAYS).loc[2, "quality_status"] == "TITLE_ONLY"
    assert [path.name for path in tmp_path.rglob("*.failed")] == ["20160301.copies.json.failed"]
    source.pages |= good
    assert news.fetch_copies(tmp_path, DAYS, source) == 0 and not list(tmp_path.rglob("*.failed"))
    assert news.table(tmp_path, DAYS).loc[2, "quality_status"] == "OK"


def test_a_day_whose_copies_did_not_come_waits_behind_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "SIDE_BY_SIDE", 1)
    monkeypatch.setattr(news, "MAX_FAILURES", 1)
    days, source = pd.date_range(DAY, periods=2), Archive({})
    for day in days:
        source.pages |= archive(day, c=refused(404)).pages | copied(f"https://{link('c', day)}", served(OLD.format(f"{day:%Y/%m/%d} 19:09:13")))
    source.pages[f"{news.COPIES}?https://{link('c')}"] = SILENT
    assert news.fetch(tmp_path, days, source) == 0
    assert [news.fetch_copies(tmp_path, days, source) for _ in days] == [1, 1]                               # each start gets as far as the first failure
    assert [news.file_of(tmp_path, day, ".copies").exists() for day in days] == [False, True]


def test_a_day_whose_list_is_lost_has_the_list_of_a_copy_and_the_pages_of_the_broadcaster(tmp_path):
    source, index = archive(b=refused(404)), news.INDEX.format(DAY)
    names, source.pages[index] = source.pages[index], refused(404)
    half = served(names.text[:names.text.index(link("c"))])
    assert news.fetch(tmp_path, DAYS, source) == 1
    for nothing in (copied(index), copied(index, half, first=1)):                                             # none, or one of the same evening
        source.pages |= nothing
        assert news.fetch_copies(tmp_path, DAYS, source) == 1 and not list(tmp_path.rglob("*.gz"))
    source.pages |= copied(index, half, served(LOST), names, first=1) | copied(f"https://{link('b')}", served(OLD.format(AT_SEVEN)))
    assert news.fetch_copies(tmp_path, DAYS, source) == 0
    rows = news.table(tmp_path, DAYS)
    assert rows["quality_status"].tolist() == ["OK"] * 6 and rows["source"].str.contains("web.archive.org").tolist() == [False, True, *[False] * 4]
    assert news.read(news.file_of(tmp_path, DAY))["list"]["url"] == news.COPY.format("20160303110023", index)


@pytest.mark.parametrize("answer", [None, SILENT, refused(429)])
def test_a_list_that_the_broadcaster_still_has_is_not_taken_from_a_copy(tmp_path, answer):
    source, index = archive(), news.INDEX.format(DAY)
    source.pages |= copied(index, source.pages[index])
    source.pages[index] = answer or source.pages[index]
    assert news.fetch_copies(tmp_path, DAYS, source) == 1
    assert source.asked == [index] and not list(tmp_path.rglob("*.gz"))


def test_an_internet_archive_that_refuses_is_asked_nothing_more(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "SIDE_BY_SIDE", 1)
    rows_of(tmp_path, archive(c=refused(404)))
    days = pd.date_range(DAY, periods=20)
    source = Archive({news.INDEX.format(day): refused(404) for day in days} | {f"{news.COPIES}?{news.INDEX.format(day)}": refused(429) for day in days})
    assert news.fetch_copies(tmp_path, days, source) == 1
    assert len(source.asked) == 2 * news.MAX_FAILURES
    address = f"https://{link('c')}"
    source.pages |= copied(address, served(OLD.format(AT_SEVEN)))
    for day in days[1:]:                                                                                      # "there is none" and "it is not lost" are no refusals
        source.pages |= copied(news.INDEX.format(day)) if day.day % 2 else {news.INDEX.format(day): archive(day).pages[news.INDEX.format(day)]}
    assert news.fetch_copies(tmp_path, days, source) == 1 and news.table(tmp_path, DAYS).loc[2, "quality_status"] == "OK"


def test_an_item_that_speaks_of_the_error_page_is_not_gone(tmp_path):
    page = OLD.format(AT_SEVEN).replace("<div>其他</div>", "<!-- http://www.cntv.cn/error.html -->" + " " * 1000)
    assert rows_of(tmp_path, archive(b=served(page))).loc[1, "quality_status"] == "OK"


def test_a_day_of_which_every_page_is_gone_is_not_kept(tmp_path):
    assert news.fetch(tmp_path, DAYS, archive(**{name: served(LOST) for name in "abcdef"})) == 1
    assert not list(tmp_path.rglob("*.gz"))


def test_a_day_that_was_cut_off_while_it_was_written_is_asked_for_again(tmp_path, monkeypatch):
    with monkeypatch.context() as broken:
        broken.setattr(Path, "replace", lambda *_: (_ for _ in ()).throw(OSError("the disk is full")))
        with pytest.raises(OSError):
            news.fetch(tmp_path, DAYS, archive())
    assert not news.file_of(tmp_path, DAY).exists()
    assert len(rows_of(tmp_path, archive())) == 6


def test_the_download_stops_when_the_archive_no_longer_answers(tmp_path):
    days = pd.date_range("2016-03-01", periods=60)
    source = Archive({news.INDEX.format(day): SILENT for day in days})
    assert news.fetch(tmp_path, days, source) == 1
    assert news.MAX_FAILURES <= len(source.asked) < news.MAX_FAILURES + news.SIDE_BY_SIDE


def test_single_days_that_fail_do_not_stop_it(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "SIDE_BY_SIDE", 1)
    days = pd.date_range("2016-03-01", periods=3 * news.MAX_FAILURES)
    source = Archive({news.INDEX.format(day): SILENT for day in days})
    for day in days[:: news.MAX_FAILURES - 1]:
        source.pages |= archive(day).pages
    assert news.fetch(tmp_path, days, source) == 1
    assert all(news.INDEX.format(day) in source.asked for day in days)


def test_days_that_always_fail_do_not_keep_the_others_from_being_asked_for(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "SIDE_BY_SIDE", 1)
    days = pd.date_range("2016-03-01", periods=4 * news.MAX_FAILURES)
    source = Archive({news.INDEX.format(day): SILENT for day in days})
    for day in days[1::2]:
        source.pages |= archive(day).pages
    monkeypatch.setattr(news, "MAX_FAILURES", 1)                                                        # each start gets as far as the first day that fails
    for _ in range(len(days[::2]) + 1):
        assert news.fetch(tmp_path, days, source) == 1
    assert [day for day in days if news.file_of(tmp_path, day).exists()] == list(days[1::2])
    marks = {day: news.file_of(tmp_path, day).with_suffix(".failed") for day in days[::2]}
    for age, mark in enumerate(marks.values()):
        os.utime(mark, (1000 - age, 1000 - age))
    source.asked.clear()
    news.fetch(tmp_path, days, source)
    assert source.asked == [news.INDEX.format(days[-2])]                                                # the one that was tried longest ago
    news.fetch(tmp_path, days[:1], archive(days[0]))
    assert news.file_of(tmp_path, days[0]).exists() and not marks[days[0]].exists()


@pytest.mark.parametrize("form", LISTED)
def test_a_name_in_angle_brackets_is_no_tag(form):
    title = "国务院印发《实施<中华人民共和国促进科技成果转化法>若干规定》"
    assert news.listed(form.format(link("a"), title) + form.format(link("b"), "下一条")) == {link("a"): title, link("b"): "下一条"}
    page = OLD.format(AT_SEVEN).replace("国务院公布《决定》", title).replace("&ldquo;决定&rdquo;", "《实施<b><促进科技成果转化法></b>若干规定》")
    assert news.item(page)["title"] == title and news.item(page)["text"].startswith("国务院公布《实施<促进科技成果转化法>若干规定》。")


@pytest.mark.parametrize("page", [OLD, NEW])
def test_both_kinds_of_page_give_the_same_item(page):
    found = news.item(page.format(AT_SEVEN))
    assert found == {"title": "国务院公布《决定》", "text": "国务院公布“决定”。\n自公布之日起施行。", "published_at": pd.Timestamp("2016-03-01 19:09:13")}


@pytest.mark.parametrize("junk", ["<", "<br", "<a ", " ", "央视网消息 ", "var fdate ", '<a href="http://tv.cctv.com/2016/03/01/VIDE', "</p"])
def test_no_page_makes_the_reader_slow(junk):
    page = junk * ((1 << 20) // len(junk))
    started = time.process_time()
    news.item(page), news.item(NEW.replace("<p>", "<p>" + page)), news.listed(page), news.CHANGED.search(page)
    assert time.process_time() - started < 5


@pytest.mark.parametrize("changed, known", [("2016/03/01 19:09:13", "2016-03-01 21:00"), ("2016/03/01 21:40:00", "2016-03-01 21:40"),
                                            ("2016/03/02 08:12:00", "2016-03-02 08:12")])
def test_an_item_is_known_from_the_last_change_of_its_page_and_never_before_nine(tmp_path, changed, known):
    rows = rows_of(tmp_path, archive(b=served(OLD.format(changed))))
    assert rows.loc[1, "available_at"] == pd.Timestamp(known)
    assert rows.loc[1, "raw_hash"] == sha256(OLD.format(changed).encode()).hexdigest()


TEXT = "<p><strong>央视网消息</strong>（新闻联播）：国务院公布“决定”。</p><p>自公布之日起施行。</p>"


def collection(folder: Path, text: str = TEXT, names: str = "bcdef", day: pd.Timestamp = DAY) -> Path:
    folder.mkdir()
    (folder / f"{day:%Y%m%d}.md").write_text("# 新闻联播\n" + "".join(
        f"### 国务院公布《决定》\n\n{text}\n\n[查看原文](https://{link(name, day)})\n\n---\n\n" for name in names), encoding="utf-8")
    return folder


def verdicts(out: Path) -> dict[str, tuple[str, str]]:
    return {year: (found["titles"], found["texts"]) for year, found in json.loads((out / "checks.json").read_text())["years"].items()}


def test_the_texts_are_compared_with_every_collection(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    news.fetch(raw, DAYS, archive())
    same, starred = collection(tmp_path / "same"), collection(tmp_path / "starred", "**央视网消息**（新闻联播）：国务院公布“决定”。\n\n自公布之日起施行。")
    assert news.build(raw, out, DAYS, [same, starred]) == 0 and verdicts(out) == {"2016": ("PASS", "PASS")}
    assert news.build(raw, out, DAYS, [same, collection(tmp_path / "other", "另一段文字。")]) == 4 and verdicts(out) == {"2016": ("PASS", "FAIL")}
    assert news.build(raw, out, DAYS, [collection(tmp_path / "more", names="bcdefg")]) == 4                 # it has an item that we lack
    (tmp_path / "empty").mkdir()
    for nothing in ([], [tmp_path / "empty"], [collection(tmp_path / "later", day=pd.Timestamp("2017-03-01"))]):
        assert news.build(raw, out, DAYS, nothing) == 0 and verdicts(out) == {"2016": ("PASS", "NOT COMPARED")}
    manifest = json.loads((out / "items.manifest.json").read_text())
    assert (manifest["row_count"], manifest["pit_violation_count"], manifest["quality_status"]) == (6, 0, "warning") and list(manifest["content_hashes"].values()) == [sha256((out / "items.parquet").read_bytes()).hexdigest()]


def test_every_day_needs_its_items_and_every_year_its_texts(tmp_path):
    raw, out, later = tmp_path / "raw", tmp_path / "out", pd.Timestamp("2017-03-01")
    news.fetch(raw, DAYS, archive(b=served(LOST)))
    news.fetch(raw, pd.DatetimeIndex([later]), archive(later))
    assert news.build(raw, out, pd.DatetimeIndex([DAY, later]), []) == 4
    assert verdicts(out) == {"2016": ("PASS", "FAIL"), "2017": ("PASS", "NOT COMPARED")}                 # five texts of six items
    assert news.build(raw, out, pd.date_range(later, periods=2), []) == 4 and verdicts(out) == {"2017": ("FAIL", "FAIL")}        # a day is missing
    assert news.build(tmp_path / "none", out, DAYS, []) == 4 and verdicts(out) == {"2016": ("FAIL", "FAIL")}
    assert json.loads((out / "items.manifest.json").read_text())["quality_status"] == "failed"


def test_one_day_without_its_texts_fails_the_year_however_many_the_others_have(tmp_path):
    raw, next_day = tmp_path / "raw", DAY + pd.Timedelta(days=1)
    news.fetch(raw, DAYS, archive(b=served(LOST), c=served(LOST)))
    news.fetch(raw, pd.DatetimeIndex([next_day]), archive(next_day, names=[f"x{i}" for i in range(300)]))
    assert news.build(raw, tmp_path / "out", pd.DatetimeIndex([DAY, next_day]), []) == 4
    assert json.loads((tmp_path / "out/checks.json").read_text())["years"]["2016"]["items with a text"] > news.MIN_SHARE


def test_a_day_with_few_items_or_the_items_of_another_day_does_not_pass(tmp_path):
    news.fetch(tmp_path / "few", DAYS, archive(names="abcd"))
    assert news.build(tmp_path / "few", tmp_path / "out", DAYS, []) == 4 and verdicts(tmp_path / "out") == {"2016": ("FAIL", "FAIL")}
    twice, next_day = archive(), DAY + pd.Timedelta(days=1)
    twice.pages[news.INDEX.format(next_day)] = twice.pages[news.INDEX.format(DAY)]
    both = pd.DatetimeIndex([DAY, next_day])
    news.fetch(tmp_path / "twice", both, twice)
    assert news.build(tmp_path / "twice", tmp_path / "out", both, []) == 4 and verdicts(tmp_path / "out") == {"2016": ("FAIL", "FAIL")}


def test_the_whole_programme_needs_no_text_and_a_page_has_the_title_of_its_list(tmp_path):
    source, index = archive(), news.INDEX.format(DAY)
    source.pages[index] = served(source.pages[index].text.replace("[视频]国务院公布《决定》", "《新闻联播》 20160301 19:00", 1))
    source.pages[f"https://{link('a')}"] = served(LOST)
    rows = rows_of(tmp_path / "raw", source)
    assert rows["quality_status"].tolist() == ["PROGRAMME", *["OK"] * 5]
    source.asked.clear()
    assert news.fetch_copies(tmp_path / "raw", DAYS, source) == 0 and source.asked == []                    # it has no text to lose
    assert news.build(tmp_path / "raw", tmp_path / "out", DAYS, []) == 0
    source.pages[f"https://{link('b')}"] = served(OLD.format(AT_SEVEN).replace("《决定》", "《办法》"))
    news.fetch(tmp_path / "other", DAYS, source)
    assert news.build(tmp_path / "other", tmp_path / "out", DAYS, []) == 4 and verdicts(tmp_path / "out")["2016"][0] == "FAIL"


def test_the_archive_is_asked_only_on_request_slowly_and_never_for_an_evening_that_is_not_over(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(news, "HttpClient", lambda **options: asked.append(options) or archive())
    command = ["fetch", "--raw", str(tmp_path), "--start", "2016-03-01", "--end"]
    assert news.main([*command, "2016-03-01"]) == 2 and not asked
    today = f"{pd.Timestamp.now('Asia/Shanghai'):%Y-%m-%d}"
    assert news.main([*command, today, "--allow-network"]) == 2 and not asked
    assert news.main([*command, "2016-02-01", "--allow-network"]) == 2 and not asked
    assert news.main([*command, "2016-03-01", "--allow-network"]) == 0
    assert asked == [{"timeout": 45, "max_bytes": 1 << 20, "follow_redirects": False}] and HOST_MIN_INTERVAL["tv.cctv.com"] >= 0.5
    asked.clear()
    copies = ["copies", *command[1:], "2016-03-01"]
    assert news.main(copies) == 2 and not asked
    assert news.main([*copies, "--allow-network"]) == 0
    assert asked == [{"timeout": 45, "max_attempts": 1, "max_bytes": 1 << 20, "follow_redirects": False}] and HOST_MIN_INTERVAL["web.archive.org"] >= 2.5
