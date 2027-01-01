"""The table of all company notices on cninfo, built from the raw windows, and its gates.

Times. ``published_at`` is the site's stamp in Beijing time. Its day is the day the
site's own date filter and the document's folder use. A stamp in the first minute of the
day (00:00:00 to 00:00:59) carries no time of day: besides 00:00:00, Shanghai filled
111,861 notices of 2012-2018 with 00:00:01, 00:00:02, 00:00:32 and the like. The morning
stamps 06:00-07:00 are batch stamps whose documents were uploaded before (by the order of
the notice numbers); 23:59:59 is a filler. Those three are ``time_known = False`` and
``available_at`` is the end of the dated day. The rule is fixed here, not measured from
the data being built, so a longer download changes no earlier row.

Stamps from 00:01 to 06:00 stay times: 17 in the 7.2 million notices (looked at
2027-01-01 on the table built as v1), no second shared by more than five, and the 15 that
can be judged have a notice number below the first of their own day's session, so a
reader of that time gets nothing that was not yet on the site.

Every row comes from one raw answer and three fixed reference tables (security master,
the site's company list, the filing index for company ids), so the table of a window
never depends on another window.

Company-months. The first limit, "99.5 % of the companies listed a whole month have a
notice in it", was set at 99.5 %; the result on the trial was 87.7 %; the premise was
wrong: the official site itself has none for such a company-month. It was replaced before
the first full build by two gates on what matters, whether notices are missing: no
company-month below the documents already held (here), and a comparison with a second
vendor (``notice_vendor_check``).

Notice numbers do not rise strictly with the time of release (2012: 87 %, 2019: 92 % of
neighbouring timed notices in order), so no time is derived from them.

The site appends "(已取消)" to the title of a document it has withdrawn. When it did so is
unknown, so ``title`` is kept as published and the mark is the column
``marked_cancelled_later``: hindsight, never an input.

``kind``, ``classes``, ``stage`` and ``about_subsidiary`` are read from the title alone by
``notice_classes`` and ``configs/notice_classes.json``.

The limits of the gates are the constants below, written before the first full build.
The site's text is untrusted data: it is stored, never interpreted.
"""
from __future__ import annotations

import calendar
import datetime as dt
import gzip
import hashlib
import html
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from quantagent.data.ashare.notice_classes import SITE_MARK, Rules, unmarked

PLATES = ("sh", "sz", "bj")
#: the second tab's windows of a month: the empty plate (Shenzhen) and Beijing by name
RELATION_PLATES = ("all", "bj")
SPAN = (dt.date(2012, 1, 1), dt.date(2026, 12, 25))
STATIC_URL = "https://static.cninfo.com.cn/"
ENDPOINT = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
END_OF_DAY = pd.Timedelta("23:59:59")

# Limits of the gates (fixed before the first full build).
MAX_MISSING_SHARE = 0.001          # 1: ids the site stated and did not show, all windows together
MIN_KNOWN_FOUND = 0.999            # 2: known notices in the index with the same date
MAX_BELOW_HELD = 0                 # 2b: company-months with fewer notices than documents already held
MIN_DELISTED_COVERED = 0.99        # 3: delisted companies with a notice in their last 31 days
MIN_WITHIN_LISTING = 0.95          # 4: rows of a master company between listing and delisting
MAX_UNEXPLAINED_CODE = 0.005       # 4: rows whose code is neither in the master nor a B share
MAX_DATE_DISAGREEMENT = 0.001      # 5: stamp day differs from the filter day or the document's folder day
HEAP_SHARE, HEAP_ROWS = 0.01, 100  # 5: a time of day this frequent in an exchange-year must be listed above
CODE_NAMED_FROM = 200              # 8: every category code on this many notices has a name

#: limits that were replaced, with their result; written into every manifest
REPLACED = [{"gate": "2b_company_months", "limit": "at least 99.5 % of listed company-months have a notice",
             "result_on_trial": "87.7 %", "why_replaced": "premise wrong: the official site itself has none",
             "replaced_by": ["2b_company_months: none below the documents held", "2c_vendor"]}]

PASS, FAIL, NOT_RUN = "PASS", "FAIL", "NOT_RUN"

SCHEMA = pa.schema([
    ("announcement_id", pa.string()), ("symbol", pa.string()), ("master_symbol", pa.string()),
    ("sec_code", pa.string()), ("name", pa.string()), ("org_id", pa.string()), ("title", pa.string()), ("marked_cancelled_later", pa.bool_()),
    ("kind", pa.string()), ("classes", pa.string()), ("stage", pa.string()), ("about_subsidiary", pa.bool_()),
    ("published_at", pa.timestamp("ms")), ("dated", pa.timestamp("ms")), ("time_known", pa.bool_()),
    ("available_at", pa.timestamp("ms")), ("category_codes", pa.string()), ("column_codes", pa.string()),
    ("page_column", pa.string()), ("url", pa.string()), ("size_kb", pa.int64()), ("plate", pa.string()),
    ("retrieved_at", pa.string()), ("source", pa.string()), ("source_endpoint", pa.string()),
    ("raw_file", pa.string()), ("raw_sha256", pa.string()), ("quality_status", pa.string())])


def expected_windows(start: dt.date = SPAN[0], end: dt.date = SPAN[1], plates: tuple = PLATES) -> list[str]:
    """Window names ``<plate>_<YYYYMM>``, by month."""
    names, day = [], start.replace(day=1)
    while day <= end:
        names += [f"{plate}_{day:%Y%m}" for plate in plates]
        day += dt.timedelta(days=calendar.monthrange(day.year, day.month)[1])
    return names


def finished_windows(raw: Path) -> dict[str, dict]:
    """Records of the windows that have both files and were fetched after their span."""
    out = {}
    for path in sorted(raw.glob("*_??????.json")):
        record = json.loads(path.read_text())
        fetched = dt.datetime.fromisoformat(record["started_at"]).astimezone(
            dt.timezone(dt.timedelta(hours=8))).date()
        if (raw / f"{path.stem}.jsonl.gz").exists() and fetched.isoformat() > record["window"][1]:
            out[path.stem] = record
    return out


def read_window(raw: Path, name: str) -> tuple[pd.DataFrame, int]:
    """(one row per notice and stock code as answered, rows stamped outside the day asked for)."""
    rows, outside = {}, 0
    with gzip.open(raw / f"{name}.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            answer = json.loads(line)
            first, last = answer["query"]["seDate"].split("~")
            for row in answer["answer"].get("announcements") or []:
                key = (str(row["announcementId"]), str(row.get("secCode")))
                if key in rows:
                    continue
                day = dt.datetime.fromtimestamp(row["announcementTime"] / 1000,
                                                dt.timezone(dt.timedelta(hours=8))).date().isoformat()
                outside += not first <= day <= last
                rows[key] = {
                    "announcement_id": key[0], "sec_code": key[1], "name": row.get("secName"),
                    "org_id": row.get("orgId"), "title": row.get("announcementTitle"),
                    "ms": row["announcementTime"], "category_codes": row.get("announcementType"),
                    "column_codes": row.get("columnId"), "page_column": row.get("pageColumn"),
                    "adjunct": row.get("adjunctUrl"), "size_kb": row.get("adjunctSize"),
                    "retrieved_at": answer["retrieved_at"]}
    columns = ["announcement_id", "sec_code", "name", "org_id", "title", "ms", "category_codes", "column_codes",
               "page_column", "adjunct", "size_kb", "retrieved_at"]
    return pd.DataFrame(list(rows.values()), columns=columns), int(outside)


def clean_title(title) -> str:
    """The title without markup tags, with entities resolved and blanks collapsed."""
    text = html.unescape(re.sub(r"<[^<>]{0,40}>", "", str(title or "")))
    return re.sub(r"\s+", " ", text).strip()


def time_known(published: pd.Series) -> pd.Series:
    seconds = (published - published.dt.normalize()).dt.total_seconds()
    filler = (seconds < 60) | seconds.eq(86399) | ((seconds >= 6 * 3600) & (seconds < 7 * 3600))
    return ~filler


def symbol_maps(master: pd.DataFrame, companies: list[tuple[str, str]]) -> tuple[dict, dict]:
    """(code -> master symbol, orgId -> master symbol) from the fixed reference tables.

    ``companies`` are (code, orgId) pairs; an orgId that leads to two master symbols is
    left out rather than guessed.
    """
    by_code = dict(zip(master["code"].astype(str), master["symbol"]))
    if "bse_legacy_code" in master:
        for old, symbol in zip(master["bse_legacy_code"], master["symbol"]):
            if isinstance(old, str) and old:
                by_code.setdefault(old.split(".")[0], symbol)
    orgs: dict[str, set] = {}
    for code, org in companies:
        if code in by_code:
            orgs.setdefault(org, set()).add(by_code[code])
    return by_code, {org: next(iter(s)) for org, s in orgs.items() if len(s) == 1}


def table_of(rows: pd.DataFrame, *, name: str, record: dict, digest: str, by_code: dict, by_org: dict,
             rules: Rules, folder: str = "raw") -> pd.DataFrame:
    """The rows of one window in the table's columns. Row by row: no row depends on another.

    A window of all exchanges ("all_YYYYMM") takes each row's exchange from its code.
    """
    plate = name.split("_")[0]
    if plate == "all":
        plate = plate_of(rows["sec_code"])
    suffix = plate.str.upper() if isinstance(plate, pd.Series) else plate.upper()
    published = (pd.to_datetime(rows["ms"].astype("int64"), unit="ms", utc=True)
                 .dt.tz_convert("Asia/Shanghai").dt.tz_localize(None))
    known = time_known(published)
    master = rows["sec_code"].map(by_code).fillna(rows["org_id"].map(by_org))
    shown = rows["title"].map(clean_title)
    titles = shown.map(unmarked)
    read = [rules.read(t) for t in titles]
    table = pd.DataFrame({
        "announcement_id": rows["announcement_id"], "symbol": rows["sec_code"] + "." + suffix,
        "master_symbol": master, "sec_code": rows["sec_code"], "name": rows["name"], "org_id": rows["org_id"],
        "title": titles, "marked_cancelled_later": [bool(SITE_MARK.search(t)) for t in shown], "kind": [r[0] for r in read], "classes": [r[1] for r in read],
        "stage": [r[2] for r in read], "about_subsidiary": [r[3] for r in read],
        "published_at": published, "dated": published.dt.normalize(),
        "time_known": known, "available_at": published.where(known, published.dt.normalize() + END_OF_DAY),
        "category_codes": rows["category_codes"].fillna(""), "column_codes": rows["column_codes"].fillna(""),
        "page_column": rows["page_column"],
        "url": [STATIC_URL + str(a) if isinstance(a, str) and a else None for a in rows["adjunct"]],
        "size_kb": pd.to_numeric(rows["size_kb"], errors="coerce").astype("Int64"), "plate": plate,
        "retrieved_at": rows["retrieved_at"], "source": "cninfo", "source_endpoint": ENDPOINT,
        "raw_file": f"{folder}/{name}.jsonl.gz", "raw_sha256": digest,
        "quality_status": np.where(not record["complete"], "WINDOW_SHORT",
                                   np.where(master.isna(), "NOT_IN_MASTER", "OK"))}, index=rows.index)
    return table.sort_values(["published_at", "announcement_id", "sec_code"], kind="stable").reset_index(drop=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def write_table(raw: Path, records: dict[str, dict], path: Path, maps: tuple[dict, dict], rules: Rules,
                gap: list[dict] = ()) -> dict:
    """Write the table window by window (by month), to ``path``. Returns what the raw files showed.

    ``gap`` (``notice_gap.gap_parts``): answers fetched later for companies the download's
    lists hid. Their rows of the listed codes and day go after all windows, so the rows of
    the windows stay as they were; each takes the quality of its window.
    """
    stats = {"rows_outside_filter_day": 0, "hash_mismatch": [], "uploaded_before_session": Counter()}
    order = sorted(records, key=lambda n: (n[-6:], n[:2]))
    hidden: dict[str, set] = {answer["window"]: set() for answer in gap}
    if gap:
        stats["gap_rows"] = {}
    part = path.with_name(path.name + ".part")
    with pq.ParquetWriter(part, SCHEMA, compression="zstd") as writer:
        for name in order:
            digest = file_sha256(raw / f"{name}.jsonl.gz")
            if digest != records[name]["raw_sha256"]:
                stats["hash_mismatch"].append(name)
            rows, outside = read_window(raw, name)
            stats["rows_outside_filter_day"] += outside
            if name in hidden:
                hidden[name] = set(zip(rows["announcement_id"], rows["sec_code"]))
            if not len(rows):
                continue
            table = table_of(rows, name=name, record=records[name], digest=digest, by_code=maps[0], by_org=maps[1],
                             rules=rules, folder=raw.name)
            stats["uploaded_before_session"].update(upload_order(table))
            writer.write_table(pa.Table.from_pandas(table, schema=SCHEMA, preserve_index=False))
        for answer in gap:
            table = gap_rows(answer, hidden[answer["window"]], records[answer["window"]], maps, rules)
            stats["gap_rows"][f"{answer['window']} {answer['day']}"] = len(table)
            if len(table):
                writer.write_table(pa.Table.from_pandas(table, schema=SCHEMA, preserve_index=False))
    os.replace(part, path)
    return stats


def gap_rows(answer: dict, have: set, record: dict, maps: tuple[dict, dict], rules: Rules) -> pd.DataFrame:
    """Table rows of one later answer: the listed codes, the listed day, not in the window already."""
    folder, stem = answer["folder"], answer["stem"]
    digest = file_sha256(folder / f"{stem}.jsonl.gz")
    if digest != answer["raw_sha256"]:
        raise ValueError(f"{folder / stem}: the file is not the one its record names")
    rows, _ = read_window(folder, stem)
    day = (pd.to_datetime(rows["ms"].astype("int64"), unit="ms", utc=True)
           .dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d"))
    new = pd.Series([key not in have for key in zip(rows["announcement_id"], rows["sec_code"])], index=rows.index, dtype=bool)
    rows = rows[rows["sec_code"].isin(answer["codes"]) & day.eq(answer["day"]) & new]
    if not len(rows):
        return pd.DataFrame(columns=SCHEMA.names)
    return table_of(rows, name=stem, record=record, digest=digest, by_code=maps[0], by_org=maps[1],
                    rules=rules, folder=folder.name)


def upload_order(table: pd.DataFrame) -> dict[str, int]:
    """Rows stamped 00:00 of a day against the lowest notice number stamped in that day's session.

    Notice numbers rise with upload, so a 00:00 row below that number was on the site
    before the session of its own dated day had its first intraday release.
    """
    number = pd.to_numeric(table["announcement_id"], errors="coerce")
    seconds = (table["published_at"] - table["dated"]).dt.total_seconds()
    session = (seconds >= 9.5 * 3600) & (seconds <= 15 * 3600)
    first = number[session].groupby(table.loc[session, "dated"]).min()
    midnight = seconds.eq(0)
    bound = table.loc[midnight, "dated"].map(first)
    judged = bound.notna()
    return {"judged": int(judged.sum()), "below": int((number[midnight][judged] < bound[judged]).sum())}


# ---------------------------------------------------------------- gates

def gate(status: str, **measured) -> dict:
    return {"status": status, **measured}


def gate_windows(records: dict, expected: list[str], stats: dict) -> dict:
    missing = [n for n in expected if n not in records]
    stated = sum(r["stated"] for r in records.values())
    short = {n: {"short_by": r["short_by"], "days": r["days_short"]} for n, r in records.items() if not r["complete"]}
    share = sum(r["short_by"] for r in records.values()) / max(stated, 1)
    status = (NOT_RUN if missing else
              PASS if share <= MAX_MISSING_SHARE and not stats["hash_mismatch"] else FAIL)
    return gate(status, expected=len(expected), finished=len(records), missing=len(missing),
                first_missing=missing[:6], stated=stated, short_windows=short, missing_share=share,
                raw_hash_mismatch=stats["hash_mismatch"])


def built_months(records: dict) -> set[tuple[str, str]]:
    return {(n.split("_")[0], n.split("_")[1]) for n in records}


def plate_of(code: pd.Series) -> pd.Series:
    return pd.Series(np.select([code.str.startswith(("60", "68", "90")), code.str.startswith(("0", "2", "3")),
                                code.str.startswith(("4", "8", "92"))], ["sh", "sz", "bj"], "?"), index=code.index)


def found_share(known: pd.DataFrame, index: pd.DataFrame) -> dict:
    """``known`` (announcement_id, date) against the index (announcement_id, dated)."""
    dated = index.drop_duplicates("announcement_id").set_index("announcement_id")["dated"]
    got = known["announcement_id"].map(dated)
    same = got.eq(pd.to_datetime(known["date"]).dt.normalize())
    return {"known": int(len(known)), "found": int(got.notna().sum()), "same_date": int(same.sum()),
            "share_same_date": float(same.mean()) if len(known) else None,
            "examples_missing": known.loc[got.isna(), "announcement_id"].head(10).tolist(),
            "examples_other_date": known.loc[got.notna() & ~same, "announcement_id"].head(10).tolist()}


def in_built(frame: pd.DataFrame, records: dict) -> pd.Series:
    """Rows of ``frame`` (sec_code, date) that fall inside a finished window."""
    built = {f"{p}_{m}" for p, m in built_months(records)}
    names = plate_of(frame["sec_code"].astype(str)) + "_" + pd.to_datetime(frame["date"]).dt.strftime("%Y%m")
    inside = names.isin(built)
    ends = {n: pd.Timestamp(r["window"][1]) for n, r in records.items()}
    return inside & (pd.to_datetime(frame["date"]) <= names.map(ends))


def gate_known(index: pd.DataFrame, known: dict[str, pd.DataFrame], records: dict) -> dict:
    """``known``: name -> frame (announcement_id, sec_code, date)."""
    result, shares = {}, []
    for name, frame in known.items():
        frame = frame.dropna(subset=["announcement_id", "sec_code", "date"])
        frame = frame[in_built(frame, records)]
        result[name] = found_share(frame, index)
        if len(frame):
            shares.append(result[name]["share_same_date"])
    status = NOT_RUN if not shares else PASS if min(shares) >= MIN_KNOWN_FOUND else FAIL
    return gate(status, **result)


def month_counts(index: pd.DataFrame, held: pd.DataFrame, vendor: pd.DataFrame, master: pd.DataFrame,
                 records: dict) -> dict:
    """Per finished month: notices per company against the documents already held.

    ``held``: (announcement_id, sec_code, date) of periodic reports and previews;
    ``vendor``: (master_symbol, date) of previews and flash results of another source.
    """
    index = index.assign(month=index["dated"].dt.strftime("%Y%m"))
    held = held.dropna(subset=["sec_code", "date"]).drop_duplicates("announcement_id")
    held = held[in_built(held, records)]
    held = held.assign(month=pd.to_datetime(held["date"]).dt.strftime("%Y%m"))
    per_code = index.groupby(["month", "sec_code"]).size()
    holds = held.groupby(["month", "sec_code"]).size()
    have = per_code.reindex(holds.index, fill_value=0)
    on_day = set(zip(index["master_symbol"], index["dated"]))
    months, listed_total, silent_total = {}, 0, 0
    plates: dict[str, set] = {}
    for plate, month in built_months(records):
        plates.setdefault(month, set()).add(plate)
    with_notice = index.groupby("month")["master_symbol"].agg(set).to_dict()
    exchange = master["symbol"].str[-2:].str.lower()
    for month in sorted(plates):
        first = pd.Timestamp(f"{month}01")
        last = first + pd.offsets.MonthEnd(0)
        listed = master[exchange.isin(plates[month]) & (master["listing_date"] <= first)
                        & ~(master["delisting_date"] <= last)]["symbol"]
        silent = sorted(set(listed) - with_notice.get(month, set()))
        listed_total += len(listed)
        silent_total += len(silent)
        this = holds[holds.index.get_level_values(0) == month]
        fewer = this.index[have.loc[this.index] < this]
        other = vendor[(vendor["date"] >= first) & (vendor["date"] <= last)
                       & vendor["master_symbol"].str[-2:].str.lower().isin(plates[month])]
        months[month] = {
            "plates": sorted(plates[month]), "notices": int(per_code[per_code.index.get_level_values(0) == month].sum()),
            "companies": int(len(with_notice.get(month, set()))), "listed_all_month": int(len(listed)),
            "listed_without_notice": len(silent), "examples_without_notice": silent[:5],
            "companies_holding_documents": int(len(this)), "documents_held": int(this.sum()),
            "companies_with_fewer_notices_than_held": int(len(fewer)),
            "vendor_events": int(len(other)),
            "vendor_events_with_a_notice_that_day": int(sum(k in on_day for k in
                                                            zip(other["master_symbol"], other["date"])))}
    share = 1 - silent_total / listed_total if listed_total else None
    below = sum(m["companies_with_fewer_notices_than_held"] for m in months.values())
    status = NOT_RUN if not len(holds) else PASS if below <= MAX_BELOW_HELD else FAIL
    return gate(status, below_documents_held=below, company_months=listed_total, without_notice=silent_total,
                share_with_notice=share, replaced=REPLACED, months=months)


def delisted_by_code(index: pd.DataFrame, delisted: pd.DataFrame, records: dict) -> dict:
    """Each delisted code by itself, as the gate was first written: kept beside the gate."""
    built = built_months(records)
    last = index.dropna(subset=["master_symbol"]).groupby("master_symbol")["dated"].max()
    judged, missed, not_yet = 0, [], 0
    for symbol, day in zip(delisted["symbol"], delisted["delisting_date"]):
        plate = symbol[-2:].lower()
        needed = {f"{day:%Y%m}", f"{day - pd.Timedelta(days=31):%Y%m}"}
        if not all((plate, m) in built for m in needed):
            not_yet += 1
            continue
        judged += 1
        seen = last.get(symbol)
        if seen is None or seen < day - pd.Timedelta(days=31):
            missed.append({"symbol": symbol, "delisted": str(day.date()),
                           "last_notice": None if seen is None else str(seen.date())})
    share = 1 - len(missed) / judged if judged else None
    return {"delisted": int(len(delisted)), "judged": judged, "months_not_yet_downloaded": not_yet,
            "covered_share": share, "not_covered": missed}


def gate_delisted(index: pd.DataFrame, delisted: pd.DataFrame, records: dict, master: pd.DataFrame) -> dict:
    """Delisted companies with a notice in the 31 days up to their delisting.

    The registered text says companies (ALPHA_C36, the statistician's reading of
    2027-01-01): the codes of one company count once, and a company that changed its code
    or still has a stock listed is not delisted. A company is the site's company id on the
    code's notices (a B share carries its A share's). It has a stock listed when another of
    its stocks is listed on the delisting day, or starts within 31 days after it (a changed
    code); a relisting years later does not undo a delisting. Stocks listed outside the
    mainland are not in our reference tables: 200002, turned into H shares, is left out
    because 000002 goes on.
    """
    ids = index[index["org_id"].notna() & ~index["org_id"].astype(str).str.startswith("cninfo")]
    org_of = ids.groupby("sec_code")["org_id"].agg(lambda s: s.value_counts().index[0]).to_dict()
    stocks = ids.dropna(subset=["master_symbol"]).groupby("org_id")["master_symbol"].agg(set).to_dict()
    dates = master.drop_duplicates("symbol").set_index("symbol")
    companies: dict[str, list] = {}
    for symbol, day in zip(delisted["symbol"], delisted["delisting_date"]):
        companies.setdefault(org_of.get(symbol[:6], symbol), []).append((symbol, day))
    built = built_months(records)
    notices = index.dropna(subset=["dated"])
    judged, missed, not_yet, going_on, relisted = 0, [], 0, [], []
    for org, codes in sorted(companies.items()):
        names = sorted(s for s, _ in codes)
        day = max(d for _, d in codes)
        others = [s for s in stocks.get(org, ()) if s not in names and s in dates.index
                  and not dates.at[s, "delisting_date"] <= day]
        now = [s for s in others if not dates.at[s, "listing_date"] > day + pd.Timedelta(days=31)]
        if now:
            going_on.append({"codes": names, "delisted": str(day.date()), "listed": sorted(now)})
            continue
        if others:
            relisted.append({"codes": names, "delisted": str(day.date()), "listed_later": sorted(others)})
        needed = {(s[-2:].lower(), f"{d:%Y%m}") for s in names for d in (day, day - pd.Timedelta(days=31))}
        if not needed <= built:
            not_yet += 1
            continue
        judged += 1
        seen = notices.loc[(notices["org_id"] == org) | notices["master_symbol"].isin(names), "dated"]
        seen = seen[seen <= day].max()
        if pd.isna(seen) or seen < day - pd.Timedelta(days=31):
            missed.append({"codes": names, "delisted": str(day.date()),
                           "last_notice": None if pd.isna(seen) else str(seen.date())})
    share = 1 - len(missed) / judged if judged else None
    status = (NOT_RUN if share is None or (not_yet and share >= MIN_DELISTED_COVERED) else
              PASS if share >= MIN_DELISTED_COVERED else FAIL)
    return gate(status, companies=len(companies), judged=judged, months_not_yet_downloaded=not_yet,
                covered_share=share, not_covered=missed, not_delisted_as_companies=going_on,
                relisted_later_and_counted=relisted, by_code=delisted_by_code(index, delisted, records))


def gate_listing(index: pd.DataFrame, master: pd.DataFrame) -> dict:
    dates = master.drop_duplicates("symbol").set_index("symbol")
    listed = index["master_symbol"].map(dates["listing_date"])
    gone = index["master_symbol"].map(dates["delisting_date"])
    b_share = index["master_symbol"].isna() & index["sec_code"].str.startswith(("200", "201", "900"))
    cause = pd.Series(np.select(
        [b_share, index["master_symbol"].isna(), listed.isna(), index["dated"] < listed, index["dated"] > gone],
        ["b_share_without_a_share", "code_not_in_master", "listing_date_unknown", "before_listing",
         "after_delisting"], "within"), index=index.index)
    counts = cause.value_counts().to_dict()
    total = max(len(index), 1)
    within = counts.get("within", 0) / total
    unexplained = counts.get("code_not_in_master", 0) / total
    status = (NOT_RUN if not len(index) else
              PASS if within >= MIN_WITHIN_LISTING and unexplained <= MAX_UNEXPLAINED_CODE else FAIL)
    examples = {c: index.loc[cause.eq(c), "sec_code"].value_counts().head(5).to_dict()
                for c in counts if c != "within"}
    return gate(status, rows=int(len(index)), by_cause=counts, within_share=within, unexplained_share=unexplained,
                top_codes_by_cause=examples)


def gate_times(index: pd.DataFrame, stats: dict) -> dict:
    """``index``: plate, published_at, dated, time_known, available_at, url."""
    folder = pd.to_datetime(index["url"].str.extract(r"/finalpage/(\d{4}-\d{2}-\d{2})/")[0], errors="coerce")
    later = int((index["time_known"] & (index["dated"] > folder)).sum())
    other_day = int((folder.notna() & (index["dated"] != folder)).sum())
    early = int((index["available_at"] < index["published_at"]).sum())
    seconds = (index["published_at"] - index["dated"]).dt.total_seconds()
    when = pd.Series(np.select(
        [seconds.eq(0), seconds.eq(86399), (seconds >= 21600) & (seconds < 25200), seconds < 9.5 * 3600,
         seconds <= 15 * 3600], ["stamp_0000", "stamp_2359", "morning_batch", "before_session", "in_session"],
        "after_session"), index=index.index)
    year = index["dated"].dt.year
    by_year = {}
    for (y, plate), group in when.groupby([year, index["plate"]]):
        by_year.setdefault(int(y), {})[plate] = {**group.value_counts().to_dict(), "rows": int(len(group)),
                                                 "known_share": float(index.loc[group.index, "time_known"].mean())}
    heaps = []
    known = index["time_known"]
    totals = index.groupby([year, index["plate"]]).size()
    for (y, plate, second), n in index[known].groupby([year[known], index.loc[known, "plate"],
                                                       seconds[known]]).size().items():
        if n >= HEAP_ROWS and n / totals[(y, plate)] >= HEAP_SHARE:
            heaps.append({"year": int(y), "plate": plate, "time": str(dt.timedelta(seconds=int(second))),
                          "rows": int(n), "share": float(n / totals[(y, plate)])})
    disagree = max(other_day, stats["rows_outside_filter_day"]) / max(len(index), 1)
    status = (NOT_RUN if not len(index) else
              PASS if not later and not early and not heaps and disagree <= MAX_DATE_DISAGREEMENT else FAIL)
    order = dict(stats["uploaded_before_session"])
    return gate(status, known_time_after_own_date=later, available_before_published=early,
                stamp_day_differs_from_folder_day=other_day, rows_outside_filter_day=stats["rows_outside_filter_day"],
                without_folder_date=int(folder.isna().sum()), unlisted_heaps=heaps,
                stamp_0000_uploaded_before_own_session=order, by_year_and_exchange=by_year)


def number_order(index: pd.DataFrame) -> dict:
    """Among notices with a time of day, neighbours by notice number whose times run backwards, by year."""
    timed = index[index["time_known"]].copy()
    timed["number"] = pd.to_numeric(timed["announcement_id"], errors="coerce")
    timed = timed.dropna(subset=["number"]).sort_values("number")
    step = timed["published_at"].diff().dt.total_seconds().iloc[1:]
    year = timed["published_at"].dt.year.iloc[1:]
    return {int(y): {"pairs": int(len(g)), "inversions": int((g < 0).sum()),
                     "in_order_share": float(1 - (g < 0).mean())} for y, g in step.groupby(year)}


def gate_relation(table: pd.DataFrame, notice_ids: pd.Series, records: dict, expected: list[str], stats: dict) -> dict:
    """The second tab's own table, counted apart: windows, ids, times; rows by exchange and year."""
    missing = [n for n in expected if n not in records]
    short = {n: r["short_by"] for n, r in records.items() if r["short_by"]}
    duplicates = int(table.duplicated(["announcement_id", "sec_code"]).sum())
    later = int((table["time_known"] & (table["published_at"].dt.normalize() > table["dated"])).sum())
    year, exchange = table["dated"].dt.year, table["symbol"].str[-2:]
    by_exchange = {f"{y} {x}": {"rows": int(len(g)), "with_time_of_day": float(g["time_known"].mean())}
                   for (y, x), g in table.groupby([year, exchange])}
    bad = short or duplicates or later or stats["hash_mismatch"] or stats["rows_outside_filter_day"]
    return gate(FAIL if bad else NOT_RUN if missing else PASS, windows_expected=len(expected),
                windows_missing=len(missing), short=short, rows=int(len(table)), duplicates=duplicates,
                known_time_after_own_date=later, rows_outside_filter_day=stats["rows_outside_filter_day"],
                hash_mismatch=stats["hash_mismatch"], ids_also_in_notices=int(table["announcement_id"].isin(notice_ids).sum()),
                by_year_and_exchange=by_exchange)


def gate_duplicates(index: pd.DataFrame) -> dict:
    double = int(index.duplicated(["announcement_id", "sec_code"]).sum())
    shared = int(index.drop_duplicates(["announcement_id", "sec_code"])["announcement_id"].duplicated().sum())
    return gate(NOT_RUN if not len(index) else PASS if not double else FAIL,
                duplicate_rows=double, further_stocks_of_one_notice=shared)


def cut_dates(records: dict, count: int = 6) -> list[str]:
    """Days in the middle of evenly spaced finished months."""
    months = sorted({n[-6:] for n in records if records[n]["stated"]})
    picked = months if len(months) <= count else [months[int(i)] for i in np.linspace(0, len(months) - 1, count)]
    return [f"{m[:4]}-{m[4:]}-15" for m in picked]


def gate_cut(raw: Path, records: dict, table: Path, maps: tuple[dict, dict], rules: Rules, cuts: list[str]) -> dict:
    """Building from only what was stamped up to a date must give the same rows up to that date."""
    checked, different = 0, []
    for cut in cuts:
        edge = (pd.Timestamp(cut) + pd.Timedelta(days=1)).value // 10 ** 6 - 8 * 3600 * 1000
        for plate in PLATES:
            name = f"{plate}_{cut[:4]}{cut[5:7]}"
            if name not in records:
                continue
            rows, _ = read_window(raw, name)
            rows = rows[rows["ms"] < edge]
            stored = pq.read_table(table, filters=[("raw_file", "=", f"raw/{name}.jsonl.gz"),
                                                   ("published_at", "<", pd.Timestamp(cut) + pd.Timedelta(days=1))])
            if not len(rows):
                if stored.num_rows:
                    different.append({"cut": cut, "window": name, "rows_stored": stored.num_rows, "rows_rebuilt": 0})
                continue
            again = pa.Table.from_pandas(table_of(rows, name=name, record=records[name], by_code=maps[0],
                                                  by_org=maps[1], digest=records[name]["raw_sha256"], rules=rules),
                                         schema=SCHEMA, preserve_index=False)
            checked += stored.num_rows
            if not again.equals(stored.cast(SCHEMA)):
                different.append({"cut": cut, "window": name, "rows_stored": stored.num_rows,
                                  "rows_rebuilt": again.num_rows})
    status = NOT_RUN if not checked else PASS if not different else FAIL
    return gate(status, cuts=cuts, rows_compared=checked, different=different)


def split_codes(column: pd.Series) -> pd.Series:
    """One entry per (row, category code), indexed like the rows."""
    codes = column.str.split("||", regex=False).explode()
    return codes[codes.notna() & codes.ne("")]


def gate_names(table: Path, names: dict) -> dict:
    column = pq.read_table(table, columns=["category_codes"]).column(0)
    parts = pc.list_flatten(pc.split_pattern(column, "||"))
    counts = {c["values"]: c["counts"] for c in pc.value_counts(parts).to_pylist() if c["values"]}
    unnamed = {c: n for c, n in sorted(counts.items()) if n >= CODE_NAMED_FROM and not names.get(c, {}).get("name")}
    status = NOT_RUN if not counts else PASS if not unnamed else FAIL
    return gate(status, codes=len(counts), codes_named_from=CODE_NAMED_FROM,
                codes_at_or_above=sum(n >= CODE_NAMED_FROM for n in counts.values()), unnamed=unnamed)


def run_gates(raw: Path, table: Path, records: dict, stats: dict, refs: dict, maps: tuple[dict, dict],
              rules: Rules, names: dict, expected: list[str]) -> dict:
    """``refs``: master, delisted, known {name: frame}, held, vendor."""
    def read(*columns):
        return pq.read_table(table, columns=list(columns)).to_pandas(types_mapper={pa.string(): pd.StringDtype("pyarrow")}.get)

    gates = {"1_windows": gate_windows(records, expected, stats), "7_cut": gate_cut(
        raw, records, table, maps, rules, cut_dates(records)), "8_code_names": gate_names(table, names),
        "2c_vendor": gate(NOT_RUN, note="run vendor-check on this table")}
    index = read("announcement_id", "sec_code", "master_symbol", "org_id", "dated")
    index = index.astype({c: object for c in ("announcement_id", "sec_code", "master_symbol", "org_id")})
    gates["2_known_notices"] = gate_known(index, refs["known"], records)
    gates["2b_company_months"] = month_counts(index, refs["held"], refs["vendor"], refs["master"], records)
    gates["3_delisted"] = gate_delisted(index, refs["delisted"], records, refs["master"])
    gates["4_listing"] = gate_listing(index, refs["master"])
    gates["6_duplicates"] = gate_duplicates(index)
    del index
    gates["5_times"] = gate_times(read("plate", "published_at", "dated", "time_known", "available_at", "url"), stats)
    gates["5_times"]["notice_number_order"] = number_order(read("announcement_id", "published_at", "time_known"))
    return dict(sorted(gates.items()))


# ---------------------------------------------------------------- category codes

def title_stem(title: str, name: str) -> str:
    """The title without the company's name and with numbers replaced by ``#``."""
    text = re.sub(r"^[^:：]{2,20}[:：]", "", title.replace(" ", ""))
    for word in (name or "", (name or "").replace("*ST", "").replace("ST", "")):
        if len(word) > 1:
            text = text.replace(word.replace(" ", ""), "")
    text = re.sub(r"[〇零一二三四五六七八九十]{2,}|\d+(\.\d+)?", "#", text)
    return re.sub(r"第[#一二三四五六七八九十]+", "第#", text)


def code_profile(table: Path, *, per_year: int = 2000, seed: int = 20261227) -> dict:
    """Per category code: rows by year, most frequent title forms and words by year, codes it comes with.

    Titles of at most ``per_year`` rows of a code and year are read, drawn with a fixed seed.
    """
    frame = pq.read_table(table, columns=["category_codes", "title", "name", "dated"]).to_pandas(
        types_mapper={pa.string(): pd.StringDtype("pyarrow")}.get)
    frame["year"] = frame["dated"].dt.year
    codes = split_codes(frame["category_codes"].astype(object))
    pairs = pd.DataFrame({"row": codes.index, "code": codes.to_numpy()})
    pairs["year"] = frame["year"].to_numpy()[pairs["row"]]
    pairs = pairs.sample(frac=1.0, random_state=seed)
    out = {}
    for code, group in pairs.groupby("code"):
        years = group["year"].value_counts().sort_index()
        entry = {"rows": int(len(group)), "rows_by_year": {int(y): int(n) for y, n in years.items()}}
        if len(group) >= CODE_NAMED_FROM:
            entry["titles"] = {}
            for year, rows in group.groupby("year")["row"]:
                rows = rows.to_numpy()[:per_year]
                stems = [title_stem(str(t), str(n)) for t, n in
                         zip(frame["title"].iloc[rows], frame["name"].iloc[rows])]
                words = Counter()
                for stem in stems:
                    words.update({stem[i:i + 4] for i in range(len(stem) - 3) if "#" not in stem[i:i + 4]})
                entry["titles"][int(year)] = {
                    "sampled": len(stems), "forms": Counter(stems).most_common(8),
                    "words": [(w, round(n / len(stems), 3)) for w, n in words.most_common(30)]}
            together = codes[codes.index.isin(group["row"])].value_counts()
            entry["with"] = {c: round(float(n / len(group)), 3) for c, n in together.head(8).items() if c != code}
        out[code] = entry
    return out


def year_similarity(titles: dict, *, at_least: int = 20) -> float | None:
    """How alike a code's title words stay over the years: the lowest cosine of one year with the others.

    A low value marks a code whose use may have changed; years with fewer than ``at_least``
    titles are left out.
    """
    vectors = [dict(t["words"]) for t in titles.values() if t["sampled"] >= at_least]
    if len(vectors) < 2:
        return None

    def cosine(a: dict, b: dict) -> float:
        norm = (sum(v * v for v in a.values()) * sum(v * v for v in b.values())) ** 0.5
        return sum(v * b.get(k, 0.0) for k, v in a.items()) / norm if norm else 0.0

    lowest = 1.0
    for i, own in enumerate(vectors):
        others = Counter()
        for other in vectors[:i] + vectors[i + 1:]:
            others.update(other)
        lowest = min(lowest, cosine(own, others))
    return round(lowest, 3)


def stored_answers(folder: Path) -> pd.DataFrame:
    """The stored answers of the site's own categories (periodic reports, previews, corrections), 2007 on.

    One row per notice with ``site_category``; title searches (``kw*``) are not categories.
    """
    rows = {}
    for path in sorted(folder.glob("*.json.gz")):
        kind = path.name.split("_")[0]
        if kind.startswith("kw"):
            continue
        for row in json.loads(gzip.decompress(path.read_bytes()))["announcements"]:
            day = dt.datetime.fromtimestamp(row["announcementTime"] / 1000, dt.timezone(dt.timedelta(hours=8)))
            rows[(kind, str(row["announcementId"]))] = (
                kind, row.get("announcementType") or "", clean_title(row["announcementTitle"]), row.get("secName"),
                pd.Timestamp(day.date()))
    return pd.DataFrame(list(rows.values()), columns=["site_category", "category_codes", "title", "name", "dated"])


def site_category_codes(answers: pd.DataFrame) -> dict[str, dict[str, float]]:
    """code -> {the site's own category: share of its stored answers that carry the code}."""
    out: dict[str, dict[str, float]] = {}
    for kind, group in answers.groupby("site_category"):
        counts = Counter(code for types in group["category_codes"] for code in set(types.split("||")) if code)
        for code, n in counts.items():
            if n / len(group) >= 0.05:
                out.setdefault(code, {})[kind] = round(n / len(group), 3)
    return out


def catalogue(profile: dict, doc: dict, site: dict, stored: dict | None = None) -> dict:
    """The names file: the hand-read names, with what the table says about each code beside them."""
    named = doc["codes"]
    every = set(named) | {c for c, e in profile.items() if e["rows"] >= CODE_NAMED_FROM}
    codes = {}
    for code in sorted(every):
        hand = named.get(code, {})
        entry = {"name": hand.get("name"), "confidence": hand.get("confidence")}
        if hand.get("note"):
            entry["note"] = hand["note"]
        parents = [c for c in every if c != code and code.startswith(c)]
        entry["parent"] = max(parents, key=len) if parents else (code[:4] if code[:4] in doc["families"] else None)
        if seen := profile.get(code):
            entry["rows"], entry["rows_by_year"] = seen["rows"], seen["rows_by_year"]
            entry["title_years"] = sorted(int(y) for y, t in seen.get("titles", {}).items() if t["sampled"] >= 20)
            entry["lowest_year_similarity"] = year_similarity(seen.get("titles", {}))
        if code in site:
            entry["site_categories"] = site[code]
        if (old := (stored or {}).get(code)) and old.get("titles"):
            entry["stored_title_years"] = sorted(int(y) for y, t in old["titles"].items() if t["sampled"] >= 20)
            entry["stored_lowest_year_similarity"] = year_similarity(old["titles"])
        codes[code] = entry
    return {**{k: v for k, v in doc.items() if k != "codes"}, "codes": codes}
