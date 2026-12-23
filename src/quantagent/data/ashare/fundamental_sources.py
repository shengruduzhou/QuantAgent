"""Adapters for periodic-report disclosures, statements, guidance and analyst reports.

What each source can and cannot prove about time was measured on real payloads
(2026-12-22) and decides how it may be used:

``CninfoDisclosureSource``   the CSRC-designated disclosure platform. Every
    periodic report, correction and guidance notice of listed AND delisted
    companies with its publication date. The only source here that dates a filing.
``SinaStatementSource``      full statements for listed and delisted companies,
    ONE vintage per period: the latest. ``publish_date`` is the LAST publication
    that carried the period (usually next year's report, as its comparative), not
    the first. Joining these values on the first announcement date is look-ahead
    wherever the period was restated.
``EastmoneyDatacenter``      guidance and flash tables. Delisted companies are
    dropped, so on its own it is survivorship-biased.
``EastmoneyReportSource``    analyst reports. The ``predict*Eps`` fields are
    relative to the CURRENT year, not to the report's, and are never returned.

Adapters return raw records plus the :class:`FetchOutcome`; nothing is
synthesised, and an error is never turned into an empty success.
"""

from __future__ import annotations

from typing import Any, Iterator

from quantagent.data.ashare.http import (
    RETRY_EMPTY,
    RETRY_OK,
    RETRY_PERMANENT,
    FetchOutcome,
    HttpClient,
)

CNINFO_CATEGORIES: dict[str, str] = {
    "annual": "category_ndbg_szsh",
    "semiannual": "category_bndbg_szsh",
    "q1": "category_yjdbg_szsh",
    "q3": "category_sjdbg_szsh",
    "guidance": "category_yjygjxz_szsh",
    "correction": "category_bcgz_szsh",
}


class CninfoDisclosureSource:
    """cninfo announcement search and static documents."""

    name = "cninfo"
    QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
    STATIC_URL = "http://static.cninfo.com.cn/"
    PAGE_SIZE = 30          # larger values are ignored by the server
    PLATES = "sz;sh;bj"
    #: Past page 100 the server silently repeats page 100 (measured: a 3,874-row
    #: window yields exactly 3,000 distinct ids), so larger windows must be split.
    MAX_WINDOW_ROWS = 3000

    def __init__(self, client: HttpClient | None = None) -> None:
        self.client = client or HttpClient(timeout=40.0, max_attempts=5)

    def query_page(self, *, category: str = "", keyword: str = "", start: str, end: str,
                   page: int = 1, stock: str = "") -> FetchOutcome:
        """One result page; ``payload`` carries ``totalAnnouncement`` and ``announcements``."""
        data = {"pageNum": str(page), "pageSize": str(self.PAGE_SIZE), "column": "szse",
                "tabName": "fulltext", "plate": self.PLATES, "stock": stock,
                "searchkey": keyword, "secid": "", "category": category, "trade": "",
                "seDate": f"{start}~{end}", "sortName": "", "sortType": "", "isHLtitle": "true"}
        outcome = self.client.post_json(self.QUERY_URL, data,
                                        headers={"X-Requested-With": "XMLHttpRequest",
                                                 "Accept": "application/json"})
        if outcome.ok and "totalAnnouncement" not in (outcome.payload or {}):
            outcome.ok, outcome.retry_class = False, RETRY_PERMANENT
            outcome.error = "payload without totalAnnouncement"
        return outcome

    def query_window(self, *, category: str = "", keyword: str = "",
                     start: str, end: str) -> tuple[list[dict[str, Any]], int]:
        """All pages of one window. Returns (rows unique by id, server total).

        A window above ``MAX_WINDOW_ROWS`` returns after its first page, visibly
        short of ``total``; the caller splits it.
        """
        rows: dict[str, dict[str, Any]] = {}
        page, total = 1, 0
        while True:
            outcome = self.query_page(category=category, keyword=keyword, start=start,
                                      end=end, page=page)
            if not outcome.ok:
                raise RuntimeError(f"cninfo query failed: {outcome.error}")
            total = int(outcome.payload.get("totalAnnouncement") or 0)
            batch = outcome.payload.get("announcements") or []
            for row in batch:
                rows[str(row["announcementId"])] = row
            if page * self.PAGE_SIZE >= total or not batch or total > self.MAX_WINDOW_ROWS:
                return list(rows.values()), total
            page += 1


class SinaStatementSource:
    """Sina ``getFinanceReport2022``: latest-vintage statements, listed and delisted."""

    name = "sina"
    URL = "https://quotes.sina.cn/cn/api/openapi.php/CompanyFinanceService.getFinanceReport2022"
    STATEMENTS = {"income": "lrb", "balance": "fzb", "cashflow": "llb"}
    MAX_PERIODS = 200       # the server returns every period it holds (>100 for the oldest names)

    def __init__(self, client: HttpClient | None = None) -> None:
        self.client = client or HttpClient(timeout=60.0, max_attempts=4)

    @staticmethod
    def paper_code(symbol: str) -> str:
        code, exchange = symbol.split(".")
        return {"SH": "sh", "SZ": "sz", "BJ": "bj"}[exchange] + code

    def fetch(self, symbol: str, statement: str) -> FetchOutcome:
        outcome = self.client.get_json(
            self.URL, params={"paperCode": self.paper_code(symbol),
                              "source": self.STATEMENTS[statement], "type": 0, "page": 1,
                              "num": self.MAX_PERIODS},
            headers={"Referer": "https://finance.sina.com.cn"})
        if not outcome.ok:
            return outcome
        result = (outcome.payload or {}).get("result") or {}
        status = (result.get("status") or {}).get("code")
        if status != 0:
            outcome.ok, outcome.retry_class = False, RETRY_PERMANENT
            outcome.error = f"vendor status {status}"
        elif not ((result.get("data") or {}).get("report_list")):
            outcome.retry_class = RETRY_EMPTY
        else:
            outcome.retry_class = RETRY_OK
        return outcome


class EastmoneyDatacenter:
    """Eastmoney ``datacenter-web`` report tables, paged by a filter."""

    name = "eastmoney_datacenter"
    URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    GUIDANCE = "RPT_PUBLIC_OP_NEWPREDICT"
    FLASH = "RPT_FCI_PERFORMANCEE"
    #: Listed companies only. NOTICE_DATE is the first announcement (an independent
    #: check on cninfo dates), but the values beside it are restated ones.
    SUMMARY = "RPT_LICO_FN_CPD"
    PAGE_SIZE = 500

    def __init__(self, client: HttpClient | None = None) -> None:
        self.client = client or HttpClient(timeout=40.0, max_attempts=5)

    def rows(self, report: str, flt: str, sort: str = "SECURITY_CODE") -> tuple[list[dict[str, Any]], int]:
        rows: list[dict[str, Any]] = []
        page = 1
        while True:
            outcome = self.client.get_json(self.URL, params={
                "reportName": report, "columns": "ALL", "filter": flt,
                "pageSize": self.PAGE_SIZE, "pageNumber": page, "sortColumns": sort,
                "sortTypes": "1", "source": "WEB", "client": "WEB"})
            if not outcome.ok:
                raise RuntimeError(f"eastmoney {report} failed: {outcome.error}")
            result = outcome.payload.get("result")
            if not result:
                if page > 1:
                    raise RuntimeError(f"eastmoney {report} page {page}: {outcome.payload.get('message')}")
                return [], 0
            rows.extend(result["data"])
            if page >= int(result["pages"]):
                return rows, int(result["count"])
            page += 1


#: Fields of an analyst report that are facts about the report itself. The
#: ``predict*`` and ``actualLast*`` fields are re-based to the current year by
#: the vendor and would be look-ahead or blank on historical rows.
REPORT_FIELDS = ("infoCode", "title", "stockCode", "stockName", "orgCode", "orgSName",
                 "publishDate", "emRatingCode", "emRatingName", "lastEmRatingCode",
                 "lastEmRatingName", "ratingChange", "sRatingName", "researcher",
                 "reportType", "indvInduCode", "indvInduName", "market")


class EastmoneyReportSource:
    """Eastmoney individual-stock research-report index."""

    name = "eastmoney_reportapi"
    URL = "https://reportapi.eastmoney.com/report/list"
    PAGE_SIZE = 100

    def __init__(self, client: HttpClient | None = None) -> None:
        self.client = client or HttpClient(timeout=40.0, max_attempts=5)

    def window(self, start: str, end: str, code: str = "*") -> tuple[list[dict[str, Any]], int]:
        rows: list[dict[str, Any]] = []
        page = 1
        while True:
            outcome = self.client.get_json(self.URL, params={
                "industryCode": "*", "pageSize": self.PAGE_SIZE, "industry": "*", "rating": "*",
                "ratingChange": "*", "beginTime": start, "endTime": end, "pageNo": page,
                "fields": "", "qType": 0, "orgCode": "", "code": code, "rcode": "",
                "p": page, "pageNum": page, "pageNumber": page})
            if not outcome.ok:
                raise RuntimeError(f"eastmoney report list failed: {outcome.error}")
            batch = outcome.payload.get("data") or []
            rows.extend({k: r.get(k) for k in REPORT_FIELDS} for r in batch)
            if page >= int(outcome.payload.get("TotalPage") or 0) or not batch:
                return rows, int(outcome.payload.get("hits") or 0)
            page += 1


def month_windows(start: str, end: str) -> Iterator[tuple[str, str]]:
    """Calendar-month windows covering ``start``..``end`` inclusive."""
    import datetime as dt

    cur, stop = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while cur <= stop:
        nxt = (cur.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield cur.isoformat(), min(nxt - dt.timedelta(days=1), stop).isoformat()
        cur = nxt
