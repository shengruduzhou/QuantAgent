"""The evening news: a day counts only with all its pages, and an item only from the time its page gives."""
from __future__ import annotations

import gzip
import json
from hashlib import sha256

import pandas as pd
import pytest

from quantagent.data.ashare.http import RETRY_OK, RETRY_PERMANENT, RETRY_TRANSIENT, FetchOutcome
from scripts import u0_evening_news as news

DAY = pd.Timestamp("2016-03-01")
LINK = "tv.cctv.com/2016/03/01/VIDE{}160301.shtml"
OLD = """<title>[视频]国务院公布《决定》</title><script>var fdate='{}';</script>
<div class="content_area" id="x"><p><strong>央视网消息</strong>(新闻联播)：国务院公布&ldquo;决定&rdquo;。</p>
<p>　　自公布之日起施行。</p></div><div>其他</div>"""
NEW = """<title>[视频]国务院公布《决定》_CCTV节目官网-CCTV-1_央视网(cctv.com)</title><script>var fdate='{}';</script>
<div class="cnt_bd"><!--repaste.body.begin--><p>央视网消息（新闻联播）：国务院公布“决定”。</p><div>自公布之日起施行。</div><!--repaste.body.end--></div>"""


class Archive:
    def __init__(self, pages: dict[str, FetchOutcome]):
        self.pages, self.asked = pages, []

    def get(self, url, encoding=None):
        self.asked.append(url)
        return self.pages[url]


def served(text: str) -> FetchOutcome:
    return FetchOutcome(True, "", RETRY_OK, 200, text=text)


def archive(**changed: FetchOutcome) -> Archive:
    """A day of six items, one address with http and one listed twice."""
    links = [LINK.format(name) for name in "abcdef"]
    listed = "".join(f'<li><a href="http{"s" * (i % 2)}://{link}" target="_blank">' for i, link in enumerate([*links, links[1]]))
    pages = {news.INDEX.format(DAY): served(listed)}
    pages |= {f"https://{link}": served((OLD if i % 2 else NEW).format("2016/03/01 19:09:13")) for i, link in enumerate(links)}
    return Archive(pages | {f"https://{LINK.format(name)}": answer for name, answer in changed.items()})


def test_a_day_is_kept_with_all_its_pages_and_not_asked_for_again(tmp_path):
    source = archive()
    assert news.fetch(tmp_path, pd.DatetimeIndex([DAY]), source) == 0
    kept = json.loads(gzip.decompress((tmp_path / "2016/20160301.json.gz").read_bytes()))
    assert [one["url"] for one in kept["items"]] == [f"https://{LINK.format(name)}" for name in "abcdef"]
    source.asked.clear()
    assert news.fetch(tmp_path, pd.DatetimeIndex([DAY]), source) == 0 and source.asked == []


def test_a_day_with_a_page_that_did_not_answer_is_not_kept(tmp_path):
    source = archive(c=FetchOutcome(False, "", RETRY_TRANSIENT, None, error="ReadTimeout"))
    assert news.fetch(tmp_path, pd.DatetimeIndex([DAY]), source) == 1
    assert not list(tmp_path.rglob("*.gz"))


def test_a_page_the_archive_does_not_have_is_kept_without_a_text(tmp_path):
    news.fetch(tmp_path, pd.DatetimeIndex([DAY]), archive(c=FetchOutcome(False, "", RETRY_PERMANENT, 404, error="HTTP 404")))
    rows = news.table(tmp_path, pd.DatetimeIndex([DAY]))
    assert rows["quality_status"].tolist() == ["OK", "OK", "NO_TEXT", "OK", "OK", "OK"]
    assert pd.isna(rows.loc[2, "available_at"])


def test_the_download_stops_when_the_archive_no_longer_answers(tmp_path):
    days = pd.date_range("2016-03-01", periods=60)
    source = Archive({news.INDEX.format(day): FetchOutcome(False, "", RETRY_TRANSIENT, None, error="ReadTimeout") for day in days})
    assert news.fetch(tmp_path, days, source) == 1
    assert news.MAX_FAILURES <= len(source.asked) < news.MAX_FAILURES + news.SIDE_BY_SIDE


@pytest.mark.parametrize("page", [OLD, NEW])
def test_both_kinds_of_page_give_the_same_item(page):
    found = news.item(page.format("2016/03/01 19:09:13"))
    assert found == {"title": "国务院公布《决定》", "text": "国务院公布“决定”。\n自公布之日起施行。", "published_at": pd.Timestamp("2016-03-01 19:09:13")}


@pytest.mark.parametrize("changed, known", [("2016/03/01 19:09:13", "2016-03-01 21:00"), ("2016/03/01 21:40:00", "2016-03-01 21:40"),
                                            ("2016/03/02 08:12:00", "2016-03-02 08:12")])
def test_an_item_is_known_from_the_last_change_of_its_page_and_never_before_nine(tmp_path, changed, known):
    news.fetch(tmp_path, pd.DatetimeIndex([DAY]), archive(b=served(OLD.format(changed))))
    assert news.table(tmp_path, pd.DatetimeIndex([DAY])).loc[1, "available_at"] == pd.Timestamp(known)


def test_a_page_without_a_time_is_never_known(tmp_path):
    news.fetch(tmp_path, pd.DatetimeIndex([DAY]), archive(b=served(OLD.replace("fdate", "other"))))
    rows = news.table(tmp_path, pd.DatetimeIndex([DAY]))
    assert rows.loc[1, "quality_status"] == "NO_TIME" and pd.isna(rows.loc[1, "available_at"])
    assert rows.loc[1, "raw_hash"] == sha256(OLD.replace("fdate", "other").encode()).hexdigest() != rows.loc[3, "raw_hash"] == rows.loc[5, "raw_hash"]


TEXT = "<p><strong>央视网消息</strong>（新闻联播）：国务院公布“决定”。</p><p>自公布之日起施行。</p>"


def collection(folder, text: str = TEXT):
    folder.mkdir()
    (folder / "20160301.md").write_text("# 新闻联播\n" + "".join(
        f"### 国务院公布《决定》\n\n{text}\n\n[查看原文](https://{LINK.format(name)})\n\n---\n\n" for name in "bcdef"), encoding="utf-8")
    return folder


def test_the_gates(tmp_path):
    days = pd.DatetimeIndex([DAY])
    news.fetch(tmp_path / "raw", days, archive())
    same, starred = collection(tmp_path / "same"), collection(tmp_path / "starred", "**央视网消息**（新闻联播）：国务院公布“决定”。\n\n自公布之日起施行。")
    other = collection(tmp_path / "other", "另一段文字。")
    assert news.build(tmp_path / "raw", tmp_path / "out", days, [same, starred]) == 0
    assert news.build(tmp_path / "raw", tmp_path / "out", days, [same, other]) == 4
    assert news.build(tmp_path / "raw", tmp_path / "out", pd.date_range(DAY, periods=2), []) == 4       # a day is missing
    assert news.build(tmp_path / "raw", tmp_path / "out", pd.DatetimeIndex([DAY + pd.Timedelta(days=1)]), []) == 4
    report = json.loads((tmp_path / "out/checks.json").read_text())
    assert report["passed"] is False and report["rows"] == 0


def test_too_many_pages_without_a_text_do_not_pass(tmp_path):
    days = pd.DatetimeIndex([DAY])
    news.fetch(tmp_path / "whole", days, archive(a=served("<title>x</title>")))                       # the whole programme may lack one
    assert news.build(tmp_path / "whole", tmp_path / "out", days, []) == 0
    news.fetch(tmp_path / "raw", days, archive(b=served("<title>x</title>")))
    assert news.build(tmp_path / "raw", tmp_path / "out", days, []) == 4


def test_the_network_is_asked_only_on_request(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "HttpClient", lambda **_: pytest.fail("asked the network"))
    assert news.main(["fetch", "--raw", str(tmp_path), "--end", "2016-03-01"]) == 2
