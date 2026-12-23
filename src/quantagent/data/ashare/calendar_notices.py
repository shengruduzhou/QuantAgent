"""Extend the trading calendar from official closure notices.

The vendor calendar (Sina) publishes a new year only around its start, so the
calendar used to expire every 31 December. The sessions of a year are fixed
earlier by two dated official documents:

``exchange``       the SSE's yearly "关于上海证券交易所YYYY年部分节假日休市安排的
                   通知" (late December). It lists the closures themselves.
``state_council``  the State Council's "关于YYYY年部分节假日安排的通知"
                   (October-December). It lists public holidays, not exchange
                   closures, so rows derived from it are PROVISIONAL.

Rule: a session is a Monday-Friday that lies in no closure. Weekend make-up
workdays are never sessions. The State Council tier additionally closes Lunar
New Year's Eve, which the 2024 notice only "encouraged" as a rest day while the
exchanges closed on it.

Every date in a notice is printed with its weekday, and every range with its
length; both are checked, so a mis-parse raises instead of moving a session.
"""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Iterable

import pandas as pd

TIER_EXCHANGE = "exchange"
TIER_STATE_COUNCIL = "state_council"
#: Rank of evidence for a calendar row; a higher tier may replace the provenance
#: of a lower one, never its dates.
QUALITY = {TIER_EXCHANGE: "DERIVED_EXCHANGE_NOTICE",
           TIER_STATE_COUNCIL: "PROVISIONAL_STATE_COUNCIL_NOTICE"}
SOURCE = {TIER_EXCHANGE: "sse.closure_notice",
          TIER_STATE_COUNCIL: "gov.cn.state_council_holiday_notice"}

SSE_LIST_URL = "https://www.sse.com.cn/disclosure/dealinstruc/closed/list/"
SSE_BASE = "https://www.sse.com.cn"
GOV_SEARCH_URL = "https://sousuo.www.gov.cn/search-gov/data"

#: First day of the lunar year (astronomical fact, used only for New Year's Eve).
LUNAR_NEW_YEAR = {
    2014: "2014-01-31", 2015: "2015-02-19", 2016: "2016-02-08", 2017: "2017-01-28",
    2018: "2018-02-16", 2019: "2019-02-05", 2020: "2020-01-25", 2021: "2021-02-12",
    2022: "2022-02-01", 2023: "2023-01-22", 2024: "2024-02-10", 2025: "2025-01-29",
    2026: "2026-02-17", 2027: "2027-02-06", 2028: "2028-01-26", 2029: "2029-02-13",
    2030: "2030-02-03", 2031: "2031-01-23", 2032: "2032-02-11", 2033: "2033-01-31",
    2034: "2034-02-19", 2035: "2035-02-08",
}
REQUIRED_FESTIVALS = ("元旦", "春节", "清明", "劳动节", "端午", "中秋", "国庆")
#: 2015-2026 had 242-245 sessions; outside this the parse is not believable.
SESSION_COUNT_RANGE = (236, 250)

_WEEKDAYS = "一二三四五六日"
_PAREN = r"(?:（([^（）]*)）)?"
_DATE_RANGE = re.compile(
    r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})日" + _PAREN
    + r"(?:(?:至|—|-|–)(?:(\d{4})年)?(?:(\d{1,2})月)?(\d{1,2})日" + _PAREN + r")?")
_SESSION_COUNT = re.compile(r"共(\d+)天")


class CalendarNoticeError(ValueError):
    """The notice text cannot be turned into closures with certainty."""


class CalendarConflict(RuntimeError):
    """Two sources disagree about which days are sessions."""


@dataclass(frozen=True)
class Notice:
    """One official notice and the closures read from it."""

    year: int
    tier: str
    url: str
    title: str
    published: str                    # YYYY-MM-DD
    text: str
    raw_sha256: str
    retrieved_at: str
    closures: tuple[date, ...] = field(default=())

    @property
    def text_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def summary(self) -> dict[str, Any]:
        return {"year": self.year, "tier": self.tier, "url": self.url, "title": self.title,
                "published": self.published, "raw_sha256": self.raw_sha256,
                "text_sha256": self.text_sha256, "retrieved_at": self.retrieved_at}


def html_to_text(raw: str) -> str:
    body = re.sub(r"(?s)<(script|style).*?</\1>", "", raw)
    body = re.sub(r"<br[^>]*>|</p>|</div>|</td>|</tr>|</h\d>|</li>", "\n", body)
    body = html.unescape(re.sub(r"<[^>]+>", "", body))
    lines = (re.sub(r"\s+", "", line) for line in body.splitlines())
    return "\n".join(line for line in lines if line).replace("(", "（").replace(")", "）")


def _check_weekday(day: date, note: str | None) -> None:
    match = re.search(r"(?:星期|周)([一二三四五六日天])", note or "")
    if match and _WEEKDAYS[day.weekday()] != match.group(1).replace("天", "日"):
        raise CalendarNoticeError(f"{day} is printed as {match.group(0)}")


def _ranges(clause: str, year: int) -> list[tuple[date, date]]:
    out = []
    for m in _DATE_RANGE.finditer(clause):
        y1 = int(m[1] or year)
        start = date(y1, int(m[2]), int(m[3]))
        _check_weekday(start, m[4])
        end = start
        if m[7]:
            end = date(int(m[5] or y1), int(m[6] or m[2]), int(m[7]))
            _check_weekday(end, m[8])
        if end < start:
            raise CalendarNoticeError(f"range ends before it starts in {clause!r}")
        out.append((start, end))
    return out


def _days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def _festival_lines(text: str, year: int) -> list[str]:
    """The numbered festival paragraphs, once each and all present."""
    lines, seen = [], set()
    pattern = re.compile(r"^(?:（[一二三四五六七八]）|[一二三四五六七八]、)([^：:]{2,12})[：:](.+)$")
    for line in text.splitlines():
        m = pattern.match(line)
        if m and any(f in m[1] for f in REQUIRED_FESTIVALS) and line not in seen:
            seen.add(line)
            lines.append(line)
    names = "".join(re.split(r"[：:]", line)[0] for line in lines)
    missing = [f for f in REQUIRED_FESTIVALS if f not in names]
    if missing:
        raise CalendarNoticeError(f"{year} notice has no paragraph for {missing}")
    for f in REQUIRED_FESTIVALS:
        if names.count(f) > 1:
            raise CalendarNoticeError(f"{year} notice has conflicting paragraphs for {f}")
    return lines


def _require_weekend(days: Iterable[date], what: str) -> None:
    for day in days:
        if day.weekday() < 5:
            raise CalendarNoticeError(f"{what} {day} is not a weekend day")


def parse_exchange_notice(text: str, year: int) -> tuple[date, ...]:
    """Closures listed by an exchange; reopening dates must agree with them."""
    closures: set[date] = set()
    reopenings: list[date] = []
    for line in _festival_lines(text, year):
        body = re.split(r"[：:]", line, maxsplit=1)[1]
        found = False
        for clause in re.split(r"[。；;]", body):
            if "周末休市" in clause:
                _require_weekend((d for r in _ranges(clause, year) for d in _days(*r)),
                                 "weekend closure")
                continue
            for part in clause.split("，"):
                spans = _ranges(part, year)
                if "开市" in part:
                    reopenings += [s for s, _ in spans]
                elif "休市" in part and spans:
                    found = True
                    for span in spans:
                        closures.update(_days(*span))
                elif spans:
                    raise CalendarNoticeError(f"unread dates in {part!r}")
        if not found:
            raise CalendarNoticeError(f"no closure in {line!r}")
    if not reopenings:
        raise CalendarNoticeError("no reopening date to check the closures against")
    for day in reopenings:
        if day in closures or day.weekday() >= 5:
            raise CalendarNoticeError(f"reopening date {day} is not a derived session")
        before = day - timedelta(days=1)
        while before.weekday() >= 5 and before not in closures:
            before -= timedelta(days=1)
        if before not in closures:
            raise CalendarNoticeError(f"{day} is announced as reopening but {before} is open")
    return tuple(sorted(closures))


def parse_state_council_notice(text: str, year: int) -> tuple[date, ...]:
    """Public holidays (incl. days in lieu) plus Lunar New Year's Eve."""
    closures: set[date] = set()
    for line in _festival_lines(text, year):
        body = re.split(r"[：:]", line, maxsplit=1)[1]
        found = False
        for clause in re.split(r"[。；;]", body):
            if clause.startswith("鼓励") or not re.search(r"\d月", clause):
                continue
            if clause.endswith("上班"):
                _require_weekend((d for r in _ranges(clause, year) for d in _days(*r)),
                                 "make-up workday")
                continue
            if not re.search(r"放假|补休|调休", clause):
                raise CalendarNoticeError(f"unread clause {clause!r}")
            days = [d for r in _ranges(clause, year) for d in _days(*r)]
            count = _SESSION_COUNT.search(clause)
            if count and int(count[1]) != len(days):
                raise CalendarNoticeError(f"{clause!r} says {count[1]} days, read {len(days)}")
            closures.update(days)
            found = found or bool(days)
        if not found:
            raise CalendarNoticeError(f"no holiday in {line!r}")
    if year not in LUNAR_NEW_YEAR:
        raise CalendarNoticeError(f"LUNAR_NEW_YEAR has no entry for {year}")
    new_year = date.fromisoformat(LUNAR_NEW_YEAR[year])
    if new_year not in closures:
        raise CalendarNoticeError(f"{year} notice does not close Lunar New Year {new_year}")
    closures.add(new_year - timedelta(days=1))
    return tuple(sorted(closures))


PARSERS = {TIER_EXCHANGE: parse_exchange_notice, TIER_STATE_COUNCIL: parse_state_council_notice}


def derive_sessions(year: int, closures: Iterable[date]) -> list[pd.Timestamp]:
    closed = set(closures)
    days = _days(date(year, 1, 1), date(year, 12, 31))
    sessions = [pd.Timestamp(d) for d in days if d.weekday() < 5 and d not in closed]
    lo, hi = SESSION_COUNT_RANGE
    if not lo <= len(sessions) <= hi:
        raise CalendarNoticeError(f"{year} derives {len(sessions)} sessions, expected {lo}-{hi}")
    return sessions


def sessions_difference(truth: Iterable[Any], derived: Iterable[Any]) -> dict[str, list[str]]:
    a = set(pd.to_datetime(pd.Index(list(truth))).normalize())
    b = set(pd.to_datetime(pd.Index(list(derived))).normalize())
    return {"only_in_truth": [str(d.date()) for d in sorted(a - b)],
            "only_in_derived": [str(d.date()) for d in sorted(b - a)]}


# --- retrieval ---------------------------------------------------------------
def _published(text: str, title: str) -> str:
    """The notice's own date: the last standalone date line after its title."""
    dates = re.findall(r"(?m)^(\d{4})年(\d{1,2})月(\d{1,2})日$", text[max(text.find(title), 0):])
    if not dates:
        raise CalendarNoticeError(f"no publication date in {title!r}")
    y, m, d = map(int, dates[-1])
    return date(y, m, d).isoformat()


def build_notice(raw: str, *, year: int, tier: str, url: str, title: str,
                 retrieved_at: str) -> Notice:
    text = html_to_text(raw)
    if title not in text:
        raise CalendarNoticeError(f"{url} does not contain the title {title!r}")
    return Notice(year=year, tier=tier, url=url, title=title, published=_published(text, title),
                  text=text, raw_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                  retrieved_at=retrieved_at, closures=PARSERS[tier](text, year))


def _fetch(client, url: str, params=None):
    outcome = client.get(url, params=params, encoding="utf-8")
    if not outcome.ok:
        raise ConnectionError(f"{url}: {outcome.retry_class} {outcome.error}")
    return outcome


def fetch_exchange_notice(client, year: int) -> tuple[Notice, str] | None:
    """The SSE's yearly closure notice, or None if it is not on the list page."""
    listing = _fetch(client, SSE_LIST_URL).text or ""
    title = f"关于上海证券交易所{year}年部分节假日休市安排的通知"
    links = {href for href, name in re.findall(r'<a[^>]*href="([^"]+)"[^>]*title="([^"]+)"', listing)
             if re.sub(r"\s+", "", name) == title}
    if not links:
        return None
    if len(links) > 1:
        raise CalendarNoticeError(f"several SSE notices titled {title}: {sorted(links)}")
    href = links.pop()
    url = href if href.startswith("http") else SSE_BASE + href
    page = _fetch(client, url)
    return build_notice(page.text or "", year=year, tier=TIER_EXCHANGE, url=url, title=title,
                        retrieved_at=page.retrieved_at), page.text or ""


def fetch_state_council_notice(client, year: int) -> tuple[Notice, str] | None:
    title = f"国务院办公厅关于{year}年部分节假日安排的通知"
    search = client.get_json(GOV_SEARCH_URL, params={
        "t": "zhengcelibrary_gw", "q": f"{year}年部分节假日安排", "timetype": "timeqb",
        "sort": "score", "sortType": 1, "searchfield": "title", "p": 1, "n": 30,
        "type": "gwyzcwjk"})
    if not search.ok:
        raise ConnectionError(f"{GOV_SEARCH_URL}: {search.retry_class} {search.error}")
    urls: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "title" in node and "url" in node:
                if re.sub(r"<[^>]+>|\s+", "", str(node["title"])) == title:
                    urls.append(str(node["url"]))
                return
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(search.payload)
    urls = sorted(set(u for u in urls if re.match(r"https?://www\.gov\.cn/", u)))
    if not urls:
        return None
    page = _fetch(client, urls[-1])
    return build_notice(page.text or "", year=year, tier=TIER_STATE_COUNCIL, url=urls[-1],
                        title=title, retrieved_at=page.retrieved_at), page.text or ""


# --- merge -------------------------------------------------------------------
CALENDAR_COLUMNS = ["trade_date", "exchange", "is_open", "source", "source_endpoint",
                    "retrieved_at", "available_at", "quality_status"]


def is_derived(calendar: pd.DataFrame) -> pd.Series:
    return calendar["quality_status"].astype(str).isin(QUALITY.values())


def notice_rows(notice: Notice) -> pd.DataFrame:
    sessions = derive_sessions(notice.year, notice.closures)
    return pd.DataFrame({
        "trade_date": sessions, "exchange": "SSE_SZSE", "is_open": True,
        "source": SOURCE[notice.tier], "source_endpoint": notice.url,
        "retrieved_at": notice.retrieved_at,
        # the day the closure plan became public, not the session itself
        "available_at": notice.published, "quality_status": QUALITY[notice.tier],
    })[CALENDAR_COLUMNS]


def _dates(frame: pd.DataFrame) -> set[pd.Timestamp]:
    return set(pd.to_datetime(frame["trade_date"]).dt.normalize())


def _require_equal(old: set, new: set, what: str) -> None:
    if old != new:
        raise CalendarConflict(
            f"{what}: {len(old - new)} sessions only in the table "
            f"{[str(d.date()) for d in sorted(old - new)][:5]}, {len(new - old)} only in the "
            f"new source {[str(d.date()) for d in sorted(new - old)][:5]}")


def merge_calendar(existing: pd.DataFrame, vendor: pd.DataFrame | None,
                   notices: Iterable[Notice]) -> tuple[pd.DataFrame, list[str]]:
    """Extend ``existing``; confirmed rows are carried over byte for byte.

    * Vendor rows must equal the confirmed history exactly, and must equal the
      derived rows on every date the vendor now covers. Then the vendor rows
      replace the derived ones (same dates, confirmed provenance).
    * A notice may add a whole year directly after the table's last session, or
      upgrade the provenance of an already derived year. Its dates must agree
      with what is there.

    Any disagreement raises :class:`CalendarConflict`; nothing is guessed.
    """
    table = existing[CALENDAR_COLUMNS].sort_values("trade_date").reset_index(drop=True)
    actions: list[str] = []
    derived = is_derived(table)
    confirmed_max = pd.Timestamp(table.loc[~derived, "trade_date"].max())
    if vendor is not None:
        vendor_dates = _dates(vendor)
        vendor_max = max(vendor_dates) if vendor_dates else pd.Timestamp.min
        if vendor_max < confirmed_max:
            raise CalendarConflict(f"vendor calendar ends {vendor_max.date()} before the confirmed "
                                   f"history {confirmed_max.date()}")
        _require_equal(_dates(table[~derived]), {d for d in vendor_dates if d <= confirmed_max},
                       "vendor vs confirmed history")
        fresh = vendor[pd.to_datetime(vendor["trade_date"]) > confirmed_max][CALENDAR_COLUMNS]
        if len(fresh):
            overlap = derived & (table["trade_date"] <= vendor_max)
            if derived.any():
                _require_equal(_dates(table[overlap]), _dates(fresh) if vendor_max
                               <= table["trade_date"].max() else
                               {d for d in _dates(fresh) if d <= table["trade_date"].max()},
                               "vendor vs rows derived from official notices")
                actions.append(f"vendor confirmed {int(overlap.sum())} derived sessions")
            actions.append(f"vendor added sessions to {vendor_max.date()}")
            table = pd.concat([table[~overlap], fresh], ignore_index=True)
            table = table.sort_values("trade_date").reset_index(drop=True)
    for notice in sorted(notices, key=lambda n: (n.year, n.tier != TIER_STATE_COUNCIL)):
        rows = notice_rows(notice)
        in_year = pd.to_datetime(table["trade_date"]).dt.year == notice.year
        spill = {pd.Timestamp(d) for d in notice.closures if d.year == notice.year - 1}
        clash = sorted(spill & _dates(table))
        if clash:
            raise CalendarConflict(f"{notice.title} closes {clash[0].date()}, which the table "
                                   "has as a session")
        if in_year.any():
            _require_equal(_dates(table[in_year]), _dates(rows), f"{notice.title} vs table")
            upgrade = (table.loc[in_year, "quality_status"].eq(QUALITY[TIER_STATE_COUNCIL]).all()
                       and notice.tier == TIER_EXCHANGE)
            if upgrade:
                table = pd.concat([table[~in_year], rows], ignore_index=True)
                actions.append(f"{notice.year} upgraded to {QUALITY[notice.tier]}")
        else:
            last = pd.Timestamp(table["trade_date"].max())
            skipped = [d for d in pd.bdate_range(last + pd.Timedelta(days=1),
                                                 f"{notice.year - 1}-12-31") if d not in spill]
            if last.year != notice.year - 1 or skipped:
                raise CalendarConflict(f"cannot append {notice.year}: the table ends {last.date()} "
                                       f"and {len(skipped)} weekdays before it are undecided")
            table = pd.concat([table, rows], ignore_index=True)
            actions.append(f"{notice.year} appended from {QUALITY[notice.tier]} ({len(rows)})")
        table = table.sort_values("trade_date").reset_index(drop=True)
    if table["trade_date"].duplicated().any():
        raise CalendarConflict("duplicate sessions after merge")
    return table, actions


def calendar_horizon(calendar: pd.DataFrame, today: Any) -> dict[str, Any]:
    """How long the calendar still lasts, and how much of that is confirmed."""
    dates = pd.to_datetime(calendar["trade_date"]).dt.normalize()
    today = pd.Timestamp(today).normalize()
    last = dates.max()
    ahead = calendar[dates > today]
    quality = (ahead["quality_status"].astype(str).value_counts().to_dict()
               if "quality_status" in ahead.columns else {})
    return {"last_session": str(last.date()), "days_remaining": int((last - today).days),
            "sessions_remaining": int(len(ahead)),
            "sessions_remaining_by_quality": {str(k): int(v) for k, v in quality.items()}}


class CalendarExpired(RuntimeError):
    """The calendar ends before the day in question: whether it trades is unknown."""


def require_covers(calendar: pd.DataFrame, day: Any) -> pd.DatetimeIndex:
    """The calendar's open sessions, or CalendarExpired if they end before ``day``.

    An ended calendar is not an error to whoever only filters it: "the last session
    up to today" simply stops moving. Every reader that asks about now goes
    through here.
    """
    is_open = calendar["is_open"].astype(bool) if "is_open" in calendar.columns else slice(None)
    sessions = pd.DatetimeIndex(sorted(pd.to_datetime(
        calendar.loc[is_open, "trade_date"]).dt.normalize().unique()))
    day = pd.Timestamp(day).normalize()
    if not len(sessions) or sessions[-1] < day:
        last = sessions[-1].date() if len(sessions) else None
        raise CalendarExpired(
            f"trading calendar ends {last}, before {day.date()}; run "
            "scripts/u0_pit_intervals.py calendar --allow-network")
    return sessions


def published_through(now: Any = None) -> pd.Timestamp:
    """Last calendar day whose close is published: today from 16:00 CST."""
    now = pd.Timestamp.now(tz="Asia/Shanghai") if now is None else pd.Timestamp(now)
    if now.tz is not None:
        now = now.tz_convert("Asia/Shanghai").tz_localize(None)
    return now.normalize() - pd.Timedelta(days=0 if now.hour >= 16 else 1)


def last_published_session(calendar: pd.DataFrame, now: Any = None) -> pd.Timestamp:
    """Newest session whose close is published; raises if the calendar ends before today."""
    now = pd.Timestamp.now(tz="Asia/Shanghai") if now is None else pd.Timestamp(now)
    if now.tz is not None:
        now = now.tz_convert("Asia/Shanghai").tz_localize(None)
    sessions = require_covers(calendar, now)
    return sessions[sessions <= published_through(now)][-1]


#: The chain fills the panel once a day before the close, so one published session
#: may be missing in the evening; two mean a run did not deliver.
MAX_SESSIONS_BEHIND = 1


def sessions_behind(calendar: pd.DataFrame, newest: Any, now: Any = None) -> int:
    """Published sessions after ``newest``. Calendar days would call a panel stale
    in a long closure and current three sessions late in an ordinary week."""
    target = last_published_session(calendar, now)
    sessions = require_covers(calendar, target)
    return int(((sessions > pd.Timestamp(newest)) & (sessions <= target)).sum())
