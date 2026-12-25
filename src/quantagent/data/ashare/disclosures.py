"""Dating periodic reports and restatements from cninfo announcement records.

A periodic report's PIT date is the date its FIRST version was published. cninfo
keeps the original after a correction (often retitled ``（已取消）``) and files the
corrected version separately, so the first date is the minimum over every version
of the document. Notices *about* a report are not the report and never date it.

``available_at`` is the next trading session after the announcement date: cninfo
stamps carry no trustworthy intraday time (most are a batch time or midnight), so
nothing is assumed to have been readable during the session of its own date.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

PERIOD_END = {"annual": "12-31", "semiannual": "06-30", "q1": "03-31", "q3": "09-30"}

_CN_DIGITS = {c: "0" for c in "○〇ＯOoОО零0０"} | {
    c: str(i) for i, group in enumerate(("一１", "二２", "三３", "四４", "五５",
                                         "六６", "七７", "八８", "九９"), 1) for c in group}
_YEAR = re.compile(r"((?:20|19)\d{2}|[二2２][○〇ＯOoО零0０][○〇ＯOoО零一二三0-9０-９][○〇ＯOoО零一二三四五六七八九0-9０-９])(?=年|度|半|第|[一三]季|中期)")
_TYPE_PATTERNS = (
    ("semiannual", re.compile(r"半年|半度年|中期报告|中报|半年报")),
    ("q1", re.compile(r"第?[一1１]季|首季")),
    ("q3", re.compile(r"第?[三3３]季")),
    ("annual", re.compile(r"年度报告|年报|年度报|年年度")),
)
_NOTICE = re.compile(r"偿付能力|公告|说明|意见|提示|决议|通知|声明|回复|函|附件|审计报告|专项|制度|补充资料|更正事项|承诺|事项")
# "国际" alone is part of many company names (中国国际航空, 中芯国际), never a language mark
_FOREIGN = re.compile(r"英文|境外|H股|Ｈ股|国际(?:财务报告|会计)?准则|^[^\u4e00-\u9fff]*[A-Za-z]{6,}[^\u4e00-\u9fff]*$")
_REVISED = re.compile(r"更正|修订|修正|更新|修改|调整后|补充|补正|订正|[更修改]后")
_REPORT_BODY = re.compile(r"报告|年报|季报|中报|半年报")


def _clean(title: object) -> str:
    return re.sub(r"\s+|</?em>", "", str(title or ""))


def title_periods(title: object) -> list[tuple[int | None, str]]:
    """Every (year, report type) a title names, in order of appearance.

    The year is ``None`` when the title carries none ("第三季度报告更正公告").
    """
    text = _clean(title)
    years = [(m.end(), int("".join(_CN_DIGITS.get(c, c) for c in m.group(1))))
             for m in _YEAR.finditer(text)]
    out: list[tuple[int | None, str]] = []
    if not years:
        kind = _first_type(text)
        return [(None, kind)] if kind else []
    for i, (end, year) in enumerate(years):
        segment = text[end: years[i + 1][0] - 4 if i + 1 < len(years) else None]
        kind = _first_type(segment) or _first_type("年" + segment)
        if kind and (year, kind) not in out:
            out.append((year, kind))
    return out


def _first_type(text: str) -> str | None:
    hits = [(m.start(), order, name) for order, (name, pattern) in enumerate(_TYPE_PATTERNS)
            if (m := pattern.search(text))]
    return min(hits)[2] if hits else None


def _names_another_company(text: str) -> bool:
    """中国平安：平安银行股份有限公司2022年第一季度报告 is the subsidiary's report, not the filer's."""
    match = re.match(r"([\u4e00-\u9fff]{3,8})[:：]([\u4e00-\u9fff()（）]*有限公司)(?:19|20)\d{2}年", text)
    return bool(match) and match.group(1)[:2] not in match.group(2)


def classify_title(title: object) -> dict[str, object]:
    """``doc_kind`` in {full, abstract, notice, foreign, other}, plus flags."""
    text = re.sub(r"^公告[\d\-—第号]+", "", _clean(title))      # 公告2022-013（…2022年第一季度报告）
    revised, cancelled = bool(_REVISED.search(text)), "取消" in text
    if _FOREIGN.search(text):
        kind = "foreign"
    elif _names_another_company(text):
        kind = "other"
    elif _NOTICE.search(text):
        kind = "notice"
    elif not _REPORT_BODY.search(text):
        kind = "other"
    else:
        kind = "abstract" if "摘要" in text else "full"
    return {"doc_kind": kind, "is_revised": revised, "is_cancelled": cancelled}


_COMPANY = re.compile(r"[\u4e00-\u9fff()]{2,32}?有限(?:责任)?公司")
_NEVER_THE_FILER = ("香港联合交易所", "香港中央结算")  # named in the opening of reports with H shares
_BEFORE_NAME = re.compile(r"^.*(?:报告|摘要|全文|正文|简称|名称|公告|年度|季度|代码|半年)")


def opening_identity(text: str) -> tuple[str, str]:
    """(first company name, stock codes after 代码) on the opening of a report; "" where there is none."""
    opening = re.sub(r"\s+", "", text[:6000]).replace("（", "(").replace("）", ")")[:1500]
    names = (_BEFORE_NAME.sub("", name) for name in _COMPANY.findall(opening))
    own = (n for n in names if len(n) >= 7 and not any(other in n for other in _NEVER_THE_FILER))
    return next(own, ""), " ".join(re.findall(r"代码\D{0,8}(\d{6})(?!\d)", opening))


def of_another_company(documents: pd.DataFrame, codes: dict[str, str], known: int = 10) -> pd.Series:
    """True where the opening of a document (symbol, name, codes) names only another listed company.

    A name belongs to the company under which most documents open with it, if at least ``known``
    do. Without such a name the stock codes of the opening decide. A document that also prints
    its filer's own code is the filer's.
    """
    counts = documents[documents["name"].ne("")].groupby(["name", "symbol"]).size().rename("n").reset_index()
    owner = counts[counts["n"] >= known].sort_values("n").drop_duplicates("name", keep="last").set_index("name")["symbol"]
    printed = documents["codes"].str.split().map(lambda found: {codes.get(c, "") for c in found})
    by_code = printed.map(lambda found: next(iter(found)) if len(found) == 1 else "")
    named = documents["name"].map(owner).fillna(by_code.where(documents["name"].eq(""), ""))
    own = [symbol in found for symbol, found in zip(documents["symbol"], printed)]
    return named.ne("") & named.ne(documents["symbol"]) & ~pd.Series(own, index=documents.index)


def _infer_year(category: str, ann_date: pd.Timestamp) -> int:
    return ann_date.year - 1 if category == "annual" else ann_date.year


def normalise_announcements(records: Iterable[dict], category: str) -> pd.DataFrame:
    """One row per announcement with dates and title classification."""
    frame = pd.DataFrame.from_records(
        list(records), columns=["announcementId", "secCode", "orgId", "secName", "announcementTitle",
                                "announcementTime", "adjunctUrl", "adjunctSize", "adjunctType"])
    frame["category"] = category
    stamp = pd.to_datetime(frame["announcementTime"], unit="ms", utc=True)
    frame["ann_date"] = stamp.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
    frame["title"] = frame["announcementTitle"].map(_clean)
    labels = pd.DataFrame([classify_title(t) for t in frame["title"]], index=frame.index,
                          columns=["doc_kind", "is_revised", "is_cancelled"])
    return pd.concat([frame.drop(columns=["announcementTitle", "announcementTime"]), labels], axis=1)


def map_symbols(frame: pd.DataFrame, master: pd.DataFrame) -> pd.Series:
    """Master symbol of each row: by current code, else through cninfo's ``orgId``.

    ``orgId`` identifies the company, so it carries a filing made under a former
    code (000022 -> 001872, 835305 -> 920305) or under a B/H-share code to the
    A share in the master. An org that maps to two master symbols (a merger of two
    listed companies keeps separate orgs) is left unmapped rather than guessed.
    """
    by_code = dict(zip(master["code"].astype(str), master["symbol"]))
    direct = frame["secCode"].astype(str).map(by_code)
    known = pd.DataFrame({"org": frame["orgId"], "symbol": direct}).dropna().drop_duplicates()
    single = known.groupby("org")["symbol"].agg(["first", "size"])
    by_org = single.loc[single["size"] == 1, "first"]
    return direct.fillna(frame["orgId"].map(by_org))


def next_session(dates: pd.Series, sessions: Iterable) -> pd.Series:
    """First session strictly after each date; NaT beyond the calendar."""
    days = pd.DatetimeIndex(pd.to_datetime(sorted(set(sessions))))
    values = pd.to_datetime(dates)
    position = np.searchsorted(days.values, values.values.astype("datetime64[ns]"), side="right")
    padded = np.append(days.values, np.datetime64("NaT"))
    out = pd.Series(padded[position], index=dates.index)
    return out.where(values.notna())


def report_filings(announcements: pd.DataFrame) -> pd.DataFrame:
    """Rows that ARE a Chinese-language periodic report, with their report period."""
    docs = announcements[announcements["doc_kind"].isin(["full", "abstract"])
                         & announcements["category"].isin(PERIOD_END)].copy()
    years, kinds, basis = [], [], []
    for title, category, day in zip(docs["title"], docs["category"], docs["ann_date"]):
        found = title_periods(title)
        year, kind = found[0] if found else (None, None)
        kinds.append(kind or category)
        basis.append("title" if year and kind else "inferred")
        years.append(year or _infer_year(kind or category, day))
    docs["report_type"], docs["period_basis"] = kinds, basis
    docs["report_period"] = pd.to_datetime(
        [f"{y}-{PERIOD_END[k]}" for y, k in zip(years, kinds)])
    # a report cannot be published before its period ends: the title year is a typo
    bad = docs["ann_date"] <= docs["report_period"]
    docs["period_basis"] = docs["period_basis"].where(~bad, "impossible")
    return docs


def first_publications(filings: pd.DataFrame, sessions: Iterable) -> pd.DataFrame:
    """First publication per (symbol, report_period).

    ``first_doc_is_revised`` marks periods whose earliest surviving document is
    already a corrected version: the true first date may be earlier, so the date
    here is late, never early.
    """
    docs = filings[filings["symbol"].notna() & filings["period_basis"].ne("impossible")]
    # unrevised first, abstract before full (the abstract is the small document)
    docs = docs.assign(_abstract=docs["doc_kind"].ne("abstract"))
    docs = docs.sort_values(["symbol", "report_period", "ann_date", "is_revised", "_abstract",
                             "announcementId"])
    first = docs.drop_duplicates(["symbol", "report_period"]).rename(
        columns={"is_revised": "first_doc_is_revised", "adjunctUrl": "document_url"})
    first = first[["symbol", "report_period", "report_type", "ann_date", "announcementId",
                   "document_url", "adjunctSize", "doc_kind", "title", "first_doc_is_revised",
                   "period_basis", "secCode", "orgId"]].copy()
    first["available_at"] = next_session(first["ann_date"], sessions)
    revised = docs[docs["is_revised"]].groupby(["symbol", "report_period"])["ann_date"]
    first = first.merge(revised.min().rename("first_revised_version_date").reset_index(),
                        on=["symbol", "report_period"], how="left")
    first["n_versions"] = first.merge(
        docs.groupby(["symbol", "report_period"])["announcementId"].nunique().rename("n").reset_index(),
        on=["symbol", "report_period"], how="left")["n"].to_numpy()
    return first.reset_index(drop=True)


_EVENT_KINDS = (
    ("accounting_error_correction", re.compile(r"会计差错|差错更正|追溯调整|追溯重述")),
    ("report_correction", re.compile(r"更正|修正|补正|修订|订正|更新|修改|调整后")),
    ("report_supplement", re.compile(r"补充")),
)
_REPORT_WORD = re.compile(r"年度报告|年报|季度报告|季报|中报|中期报告|财务报表|会计报表|定期报告")


def restatement_events(announcements: pd.DataFrame, filings: pd.DataFrame,
                       sessions: Iterable) -> pd.DataFrame:
    """Dated corrections and restatements, one row per (announcement, named period).

    Corrected versions of a report count as events of that period. A notice whose
    title names no period keeps ``report_period = NaT``: it warns about the company
    from its date on, and is never attributed to a period by guess.
    """
    rows = []
    revised = filings[filings["is_revised"]]
    for r in revised.itertuples():
        kind = "report_supplement" if ("补充" in r.title and not re.search(r"更正|修订|修正", r.title)) \
            else "corrected_version"
        rows.append((r.symbol, r.report_period, r.report_type, kind, r.ann_date,
                     r.announcementId, r.title, r.adjunctUrl))
    notices = announcements[~announcements["announcementId"].isin(revised["announcementId"])
                            & announcements["doc_kind"].ne("foreign")]
    for r in notices.itertuples():
        kind = next((name for name, pattern in _EVENT_KINDS if pattern.search(r.title)), None)
        if kind is None or (kind != "accounting_error_correction" and not _REPORT_WORD.search(r.title)):
            continue
        periods = [(y, k) for y, k in title_periods(r.title) if y]
        for year, report_type in periods or [(None, None)]:
            period = pd.Timestamp(f"{year}-{PERIOD_END[report_type]}") if year else pd.NaT
            rows.append((r.symbol, period, report_type, kind, r.ann_date, r.announcementId,
                         r.title, r.adjunctUrl))
    events = pd.DataFrame(rows, columns=["symbol", "report_period", "report_type", "event_kind",
                                         "ann_date", "announcementId", "title", "document_url"])
    events = events[events["symbol"].notna()].drop_duplicates(["announcementId", "report_period"])
    events["available_at"] = next_session(events["ann_date"], sessions)
    return events.sort_values(["symbol", "ann_date", "announcementId"]).reset_index(drop=True)
