"""Paged queries against the Eastmoney datacenter that are complete or refused."""

from __future__ import annotations

from typing import Any, Iterable

from quantagent.data.ashare.http import HttpClient

ENDPOINT = "https://datacenter-web.eastmoney.com/api/data/v1/get"
PAGE_SIZE = 500                        # some tables serve no more, whatever is asked for
MAX_PAGE_BYTES = 8 << 20
MAX_ROWS = 200_000                     # the largest table asked for in one question has 15,000; more is a wrong answer
_NO_ROWS = 9201                        # the vendor's code for "no data for this question"


class DatacenterError(RuntimeError):
    """The vendor's answer is not the whole answer."""


def fetch_rows(client: HttpClient, report: str, columns: Iterable[str], where: str, key: tuple[str, ...], *,
               empty_ok: bool = False) -> list[dict[str, Any]]:
    """Every row of ``report`` for which ``where`` holds, as served.

    ``key`` names the columns that identify a row, and the rows are asked for in its order: a key of several
    columns by page number, a key of one text column by "after the last one", because the vendor takes many
    seconds for the later pages of its large tables. Raises unless the declared number of rows arrived and no
    row came twice: a page that is served twice hides another one that is lost.
    """
    rows: list[dict[str, Any]] = []
    columns = list(columns)
    page, declared = 1, None
    while declared is None or len(rows) < declared:
        after = f'({key[0]}>"{rows[-1][key[0]]}")' if rows and len(key) == 1 else ""
        place = f"{report} {where}{after} page {page}"
        outcome = client.get_json(ENDPOINT, params={
            "reportName": report, "columns": ",".join(columns), "source": "WEB", "client": "WEB",
            "filter": where + after, "sortColumns": ",".join(key), "sortTypes": ",".join("1" for _ in key),
            "pageSize": str(PAGE_SIZE), "pageNumber": str(page)})
        if not outcome.ok:
            raise DatacenterError(f"{place}: {outcome.retry_class} {outcome.error}")
        payload = outcome.payload or {}
        if not isinstance(payload, dict):
            raise DatacenterError(f"{place}: the answer is a {type(payload).__name__}")
        result = payload.get("result")
        if not result:
            if empty_ok and declared is None and payload.get("code") == _NO_ROWS:
                return []
            raise DatacenterError(f"{place}: {payload.get('message')}")
        data, count = (result.get("data"), result.get("count")) if isinstance(result, dict) else (None, None)
        if type(count) is not int or not 0 < count <= MAX_ROWS or not isinstance(data, (list, type(None))):
            raise DatacenterError(f"{place}: not an answer: count {str(count)[:40]}, data of type {type(data).__name__}")
        if lacking := [name for row in data or [] for name in columns if not isinstance(row, dict) or name not in row]:
            raise DatacenterError(f"{place}: a row without {lacking[0]}")
        still = count + (len(rows) if after else 0)
        declared = still if declared is None else declared
        if still != declared or not data:
            raise DatacenterError(f"{place}: vendor declared {declared} rows, now {still}; got {len(rows)}")
        rows.extend(data)
        page += len(key) > 1
    if len(rows) != declared:
        raise DatacenterError(f"{report} {where}: vendor declared {declared} rows, got {len(rows)}")
    if repeated := len(rows) - len({tuple(row[name] for name in key) for row in rows}):
        raise DatacenterError(f"{report} {where}: {repeated} duplicate records")
    return rows


__all__ = ["ENDPOINT", "MAX_PAGE_BYTES", "PAGE_SIZE", "DatacenterError", "fetch_rows"]
