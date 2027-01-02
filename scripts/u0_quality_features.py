#!/usr/bin/env python3
"""The figures behind S4's quality component, carried on past 2026-05-15 (ledger D-F9).

  fetch --allow-network   source A at its pinned revision and Eastmoney's statements, kept as served; two extracts
                          of files already here: opening equity as first reported, other equity instruments
  filings needed|sample --allow-network
                          read the filings a rule asks for (sources differ, opening equity not proven), then those of
                          the two samples; adds the amounts to the table of readings
  check                   every registered rule with its number; exit 3 when one fails
  build --out NEW_FOLDER  runs the check, then writes the daily file with its manifest
  renew --base FOLDER --out NEW_FOLDER [--instead-of FOLDER] --allow-network
                          carries a built file on to the panel's last session: asks cninfo for every notice of every
                          name since the report index was taken and Eastmoney for its tables again. Stops (exit 3) and
                          lists them when a query fails, an answer is empty without a known notice to show that the
                          query works, or something touches a report. Such a hit is read by hand and entered in
                          configs/s4_quality_notices.csv; revised by-laws are only listed. About 80 minutes; not on
                          weekdays 05:45-08:00 JST. A correction dated inside the file: ``build`` again, which takes the
                          entries up to its last day, and renew that with --instead-of the old file

Sina's statements and cninfo's report index are read from ``runtime/data/u0/fundamentals``; figures read from the
filings themselves from ``configs/s4_quality_filings.csv``.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare import cninfo_door, quality_features as qf
from quantagent.data.ashare.datacenter import ENDPOINT, MAX_PAGE_BYTES, fetch_rows
from quantagent.data.ashare.fetch_window import HostRefused
from quantagent.data.ashare.http import HttpClient, utc_now
from quantagent.data.ashare.quality_features import sha256
from quantagent.data.ashare.quality_filings import full_reports, pdf_text, read_statements

REPO = Path(__file__).resolve().parents[1]
DATA = Path("/home/shanhefu/QuantAgent/runtime/data")
RAW = DATA / "u0/quality/_raw"
FROZEN = DATA / "v7/gold/training_dataset/tickflow_fin_features.parquet"
QUARTERLY = DATA / "v7/silver/tickflow_fin_quarterly"
PANEL = DATA / "v7/silver/market_panel/market_panel.parquet"
FILED = DATA / "u0/fundamentals/v4_20261224"
SCORES = DATA.parent / "paper/fresh_blind/daily/sleeve_scores.parquet"
READINGS = REPO / "configs/s4_quality_filings.csv"
#: the 192 filings read before the amendment (as committed in 3236dda): with R3b's list all that a sample leaves out
FIRST_FILINGS = REPO / "configs/s4_quality_first_filings.csv"

#: what was found in each hit of ``renew``: a row with ``period_end`` and amounts counts from ``announce_date``
NOTICES = REPO / "configs/s4_quality_notices.csv"
INDEX_DAY = pd.Timestamp("2026-12-22")            # cninfo's report index was taken on this day
LAST_BUILT = pd.Timestamp("2026-12-24")           # after it no one has asked for corrections: ``build`` ends here
CORRECTION = "correction, filing"                 # origin of a published quarter that was entered by hand
#: of one company in one renewal: its notices, and when there are none, the longer period that shows the known report
QUERIES_EACH = 2
CNINFO_QUERY = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
#: a change of accounting policy, in whichever order its title puts it
POLICY = "会计政策.*变更|变更.*会计政策"
TOUCHES_A_REPORT = re.compile(f"年度报告|季度报告|年报|季报|更正|修订|差错|追溯|{POLICY}")
NO_BYLAW = re.compile(f"报告|报表|年报|季报|差错|更正|追溯|{POLICY}")
#: how the finding of a changed table of Eastmoney begins when its new amounts are rightly not the ones that count
NOT_AS_EASTMONEY = "与东方财富不同："
RENEWED_QUARTERS = ("2025-12-31", "2026-06-30", "2026-09-30")

COMMUNITY_REVISION = "7943d4c4460117f7e6e933384e286b5e52c88afa"
COMMUNITY_URL = ("https://huggingface.co/datasets/CryUshio/ashare-market-base/resolve/"
                 f"{COMMUNITY_REVISION}/base/fundamentals.parquet")
COMMUNITY_SHA256 = "261a3b748c8389afa280300fb77cae6b336c96cace57a7fb5e32b0516c18ca64"
#: reports of companies already delisted: published on NEEQ under a new code, not on cninfo. Copies of the issuer's
#: document in Eastmoney's archive: announcement id and day
AFTER_DELISTING = {("002808", "2026-06-30"): ("AN202608281828643133", "2026-08-28"),        # now 400303
                   ("002231", "2026-06-30"): ("AN202608311828805397", "2026-08-31"),        # now 400288
                   ("300344", "2026-06-30"): ("AN202608281828633850", "2026-08-28"),        # now 400291
                   ("600355", "2026-06-30"): ("AN202608311828805378", "2026-08-31")}        # now 400292
KNOWN_DIFFERENCES = [
    "Where a report and a restated older quarter came on one day the first program sometimes kept the older quarter "
    "(5.5 % of its rows); after 2026-05-15 the newest quarter always counts.",
    "The first vendor added a restated quarter as a later row; the quarters from 2026-06-30 have one row per name, "
    "a corrected one counts from its correction."]
OTHER_EQUITY = "OTHEQUIN"             # Sina's code for perpetual bonds and preferred shares in the balance sheet
SECONDS_BETWEEN_REQUESTS = 1.5        # Eastmoney
KEYS = ("SECUCODE", "REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE", "CURRENCY")
INCOME = ("RPT_F10_FINANCE_GINCOME", (*KEYS, "OPERATE_INCOME", "OPERATE_COST", "NETPROFIT", "PARENT_NETPROFIT"))
#: one balance table each for ordinary companies, banks, brokers and insurers
BALANCES = tuple((f"RPT_F10_FINANCE_{kind}BALANCE", (*KEYS, "TOTAL_PARENT_EQUITY")) for kind in "GBSI")


def unchanged(before: dict[str, str]) -> dict[str, str]:
    """The hashes taken before the inputs were read; raises when an input is no longer that file."""
    if changed := [path for path, digest in before.items() if sha256(Path(path)) != digest]:
        raise SystemExit(f"changed while the program ran, start again: {', '.join(changed)}")
    return before


def source_a() -> Path:
    path = RAW / f"community_{COMMUNITY_REVISION[:8]}.parquet"
    if sha256(path) != COMMUNITY_SHA256:
        raise SystemExit(f"{path} is not the file that was registered as source A")
    return path


def cninfo(call, address: str, **kwargs):
    """One request to cninfo, through its door; none on weekdays from 05:45 to 08:00, when the daily jobs ask it."""
    now = tokyo_time()
    if now.dayofweek < 5 and "05:45" <= f"{now:%H:%M}" < "08:00":
        print("STOPPED: cninfo is left to the daily jobs on weekdays from 05:45 to 08:00 JST; start again later", flush=True)
        raise SystemExit(3)
    try:
        answer = cninfo_door.ask(call, address, allow_redirects=False, **kwargs)
    except (HostRefused, cninfo_door.NotNow) as error:
        print(f"STOPPED: cninfo: {error}", flush=True)
        raise SystemExit(3) from error
    return cninfo_door.served(answer)


def tokyo_time() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Tokyo")


def wanted_tables() -> list[tuple[str, tuple[str, ...], str]]:
    quarters = [str(q.date()) for q in (*qf.KNOWN_QUARTERS, *qf.NEW_QUARTERS)]
    return ([(*INCOME, q) for q in quarters]
            + [(*table, q) for q in ["2024-12-31", *quarters] for table in BALANCES])


class SlowClient(HttpClient):
    def get_json(self, *args, **kwargs):
        time.sleep(SECONDS_BETWEEN_REQUESTS)
        return super().get_json(*args, **kwargs)


def keep(path: Path, content: bytes) -> None:
    """Write a file whole or not at all: one that is there is never asked for again."""
    part = path.with_suffix(".part")
    part.write_bytes(content)
    part.rename(path)


def fetch() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    table = RAW / f"community_{COMMUNITY_REVISION[:8]}.parquet"
    if not table.exists():
        import requests
        content = requests.get(COMMUNITY_URL, timeout=300).content
        if hashlib.sha256(content).hexdigest() != COMMUNITY_SHA256:
            raise SystemExit("what was downloaded is not the file that was registered as source A")
        keep(table, content)
    source_a()
    extracts()
    fetch_tables(wanted_tables(), RAW)
    return 0


def fetch_tables(tables: list[tuple[str, tuple[str, ...], str]], folder: Path) -> None:
    client = SlowClient(timeout=60, max_bytes=MAX_PAGE_BYTES)
    for report, columns, quarter in tables:
        path = folder / f"{report}_{quarter}.json.gz"
        if path.exists():
            continue
        where = f"(REPORT_DATE='{quarter}')(SECURITY_TYPE_CODE=\"058001001\")"       # A shares
        rows = fetch_rows(client, report, columns, where, ("SECUCODE",))
        payload = {"endpoint": ENDPOINT, "report": report, "filter": where, "retrieved_at": utc_now(), "rows": rows}
        keep(path, gzip.compress(json.dumps(payload, ensure_ascii=False).encode(), 6, mtime=0))
        print(f"{utc_now()} {path.name}: {len(rows)} rows", flush=True)


def extracts() -> None:
    """Two small tables from files of ``runtime/data/u0/fundamentals`` that are too large or still growing."""
    names = sorted(pd.read_parquet(FROZEN, columns=["symbol"])["symbol"].unique())
    first = RAW / "first_annual_equity_2025.parquet"
    if not first.exists():
        reports = pd.read_parquet(FILED / "periodic_reports.parquet", columns=["symbol", "report_period", "announcementId"])
        store = sqlite3.connect(f"file:{FILED.parent / '_raw/filings.sqlite'}?mode=ro", uri=True)
        rows = []
        for symbol, number in reports[(reports["report_period"] == "2025-12-31") & reports["symbol"].isin(names)][
                ["symbol", "announcementId"]].astype(str).itertuples(index=False):
            digest, parsed = store.execute("SELECT sha256, parsed FROM filings WHERE announcement_id = ?", (number,)).fetchone()
            cell = json.loads(parsed or "{}").get("equity_parent") or {}
            rows.append((symbol, number, digest, cell.get("blind")))
        store.close()
        pd.DataFrame(rows, columns=["symbol", "announcement_id", "sha256", "equity"]).astype(
            {"equity": float}).to_parquet(first, index=False)
    other = RAW / "other_equity_sina.parquet"
    if not other.exists():
        rows = []
        for symbol in names:
            reports = json.loads(gzip.decompress((FILED.parent / f"_raw/sina/balance/{symbol}.json.gz").read_bytes()))["report_list"]
            for day in ("20251231", "20260630", "20260930"):
                if day in reports:
                    amounts = {code: value for code, _, value in reports[day]["data"]}
                    rows.append((symbol, pd.Timestamp(day), float(amounts.get(OTHER_EQUITY) or 0)))
        pd.DataFrame(rows, columns=["symbol", "period_end", "amount"]).to_parquet(other, index=False)


def _read_filing(path: Path) -> dict:
    return read_statements(pdf_text(path.read_bytes()))


def compare(data: dict) -> tuple[dict, pd.Index]:
    """The sources side by side per quarter, and the names whose opening equity of June is not proven (R3b)."""
    other = data["other_equity"].set_index(["period_end", "symbol"])["amount"]
    tables = {quarter: qf.three_way(data["names"], quarter, data["a"], data["b"], data["s"], None if quarter not in qf.NEW_QUARTERS
                                    else pd.DataFrame({"begin": other[pd.Timestamp("2025-12-31")], "end": other[quarter]}))
              for quarter in (*qf.COMPARED_QUARTERS, *qf.NEW_QUARTERS)}
    march = data["quarterly"][data["quarterly"]["period_end"] == qf.SAME_VERSION_QUARTER].sort_values("announce_date", kind="stable")
    return tables, qf.unproven_openings(tables[qf.JUNE], tables[qf.SAME_VERSION_QUARTER], data["first_annual"],
                                        march.drop_duplicates("symbol").set_index("symbol")["roe"])


def samples(data: dict, tables: dict, openings: pd.Index) -> dict:
    """The registered draw. What has been read since the registration does not change it, whatever it was read for."""
    first = data["first_filings"]
    left_out = {*zip(first["symbol"], first["period_end"]), *((s, qf.JUNE) for s in openings)}
    return qf.draw_samples({q: tables[q] for q in qf.NEW_QUARTERS}, left_out)


def filings(data: dict, which: str, also: list[str]) -> int:
    """Read the first version of each filing that a rule asks for. A row that is there is never replaced."""
    import requests

    tables, openings = compare(data)
    wanted: dict[tuple[str, pd.Timestamp], str] = {}
    if which == "needed":
        for quarter in qf.NEW_QUARTERS:
            t = tables[quarter][tables[quarter][["has_a", "has_b", "has_s"]].any(axis=1)]
            differ = t.index[~t[[f"agreed_{f}" for f in qf.FIGURES]].all(axis=1)]
            wanted.update({(s, quarter): "sources differ" for s in differ})
        wanted.update({(s, qf.JUNE): "opening equity" for s in openings if (s, qf.JUNE) not in wanted})
        wanted.update({(s, qf.JUNE): "opening equity, not required" for s in also})
    else:
        wanted = {(s, q): f"registered sample {group}" for group, drawn in samples(data, tables, openings).items()
                  for q, symbols in drawn.items() for s in symbols}
    table = pd.read_csv(READINGS, dtype={"announcement_id": str}) if READINGS.exists() else pd.DataFrame()
    known = set(zip(table["symbol"], pd.to_datetime(table["period_end"]))) if len(table) else set()
    addresses = {key: (number, "https://static.cninfo.com.cn/" + address)
                 for key, (number, address) in full_reports(FILED.parent / "_raw/announcements").items()}
    addresses |= {key: (number, f"https://pdf.dfcfw.com/pdf/H2_{number}_1.pdf") for key, (number, _) in AFTER_DELISTING.items()}
    folder, jobs = RAW / "filings", []
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{len(wanted)} filings wanted, {len(set(wanted) - known)} not read yet", flush=True)
    for (symbol, quarter), why in sorted(wanted.items()):
        if (symbol, quarter) in known:
            continue
        if (symbol[:6], str(quarter.date())) not in addresses:
            print(f"NOT READ {symbol} {quarter.date()} ({why}): no complete report in the index")
            continue
        number, address = addresses[symbol[:6], str(quarter.date())]
        if not re.fullmatch(r"(AN)?[0-9]+", number):
            raise SystemExit(f"{number!r} is no announcement id")
        path = folder / f"{number}.pdf"
        if not path.exists():
            if number.startswith("AN"):                    # Eastmoney's archive
                time.sleep(SECONDS_BETWEEN_REQUESTS)
                answer = requests.get(address, timeout=90)
                answer.raise_for_status()
            else:
                answer = cninfo(requests.get, address, timeout=90)
            content = answer.content
            if not content.startswith(b"%PDF-"):
                raise SystemExit(f"{address} is not a PDF")
            keep(path, content)
        jobs.append((symbol, quarter, why, number, path))
    print(f"{utc_now()} {len(jobs)} filings on disk", flush=True)
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for (symbol, quarter, why, number, path), found in zip(jobs, pool.map(_read_filing, [j[-1] for j in jobs])):
            # a bank or broker prints no cost of sales; that it is not merely unread is seen by eye
            if missing := [name for name in qf.AMOUNTS if name not in found]:
                print(f"NOT READ {symbol} {quarter.date()} ({why}) {number}: {', '.join(missing)}", flush=True)
                continue
            rows.append({"symbol": symbol, "period_end": str(quarter.date()), "why": why, "announcement_id": number,
                         "sha256": sha256(path), **found, "read_by": "program",
                         "filed": AFTER_DELISTING.get((symbol[:6], str(quarter.date())), ("", ""))[1]})
    if rows:
        pd.concat([table, pd.DataFrame(rows)]).reindex(columns=[
            "symbol", "period_end", "why", "announcement_id", "sha256", *qf.AMOUNTS, "read_by", "filed"]).sort_values(
            ["period_end", "symbol"]).to_csv(READINGS, index=False)
    print(f"{len(rows)} read")
    return 0


def _raw(report: str, quarter: str, folder: Path | None = None) -> pd.DataFrame:
    payload = json.loads(gzip.decompress(((folder or RAW) / f"{report}_{quarter}.json.gz").read_bytes()))
    return pd.DataFrame(payload["rows"], dtype=object)


def load() -> dict:
    """Every input, on the names of the frozen file."""
    frozen = pd.read_parquet(FROZEN, columns=["symbol", "trade_date", *qf.FIGURES])
    names = sorted(frozen["symbol"].unique())
    tables = [(report, quarter) for report, _, quarter in wanted_tables()]
    income = pd.concat([_raw(r, q) for r, q in tables if r == INCOME[0]], ignore_index=True)
    balance = pd.concat([_raw(r, q) for r, q in tables if r != INCOME[0]], ignore_index=True)
    reports = pd.read_parquet(FILED / "periodic_reports.parquet",
                              columns=["symbol", "report_period", "ann_date", "first_revised_version_date"])
    readings = pd.read_csv(READINGS, dtype={"announcement_id": str}) if READINGS.exists() else pd.DataFrame(
        columns=["symbol", "period_end", "why", "filed", *qf.AMOUNTS])
    readings["period_end"], readings["filed"] = pd.to_datetime(readings["period_end"]), pd.to_datetime(readings["filed"])
    readings = pd.concat([readings, qf.figures(readings[list(qf.AMOUNTS)])], axis=1)
    sessions = pd.read_parquet(PANEL, columns=["symbol", "trade_date"], filters=[("trade_date", ">", qf.LAST_FROZEN)])
    sina = [pd.read_parquet(FILED / f"vendor_{kind}_latest_vintage.parquet") for kind in ("income", "balance")]
    sina = [t[t["symbol"].isin(names) & (t["report_period"] >= "2024-12-31")] for t in sina]

    def ours(rows: pd.DataFrame) -> pd.DataFrame:
        return rows[rows["symbol"].isin(names)]

    b = ours(qf.eastmoney_quarters(income[income["SECUCODE"].isin(names)], balance[balance["SECUCODE"].isin(names)]))
    return {"frozen": frozen, "names": names, "quarterly": ours(qf.our_quarters(QUARTERLY)),
            "a": ours(qf.community_quarters(pd.read_parquet(source_a()))),
            "b": b, "s": qf.sina_quarters(*sina), "readings": qf.in_yuan(readings, b),
            "corrections": entries()[1].drop(columns="reference"),
            "first_filings": pd.read_csv(FIRST_FILINGS, parse_dates=["period_end"]),
            "first_annual": pd.read_parquet(RAW / "first_annual_equity_2025.parquet").set_index("symbol")["equity"],
            "other_equity": pd.read_parquet(RAW / "other_equity_sina.parquet"),
            "filed": ours(reports.rename(columns={"ann_date": "filed", "first_revised_version_date": "revised"})),
            "sessions": sessions[sessions["symbol"].isin(names)].drop_duplicates().reset_index(drop=True)}


def _of_quarter(rows: pd.DataFrame, quarter: pd.Timestamp, column: str = "period_end") -> pd.DataFrame:
    return rows[rows[column] == quarter].drop_duplicates("symbol").set_index("symbol")


def check(data: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """(verdict per rule, the published quarters, the daily file)."""
    names, quarterly = data["names"], data["quarterly"]
    a, b, s, filed, readings = (data[k] for k in ("a", "b", "s", "filed", "readings"))
    sessions = data["sessions"][data["sessions"]["trade_date"] <= LAST_BUILT]         # from there on only ``renew`` goes further
    rules: dict[str, dict] = {}

    def rule(name: str, passed: bool, **numbers) -> None:
        rules[name] = {"passed": bool(passed), **numbers}

    # R1: the definitions, on quarters we have ourselves
    first = quarterly.sort_values("announce_date", kind="stable").drop_duplicates(["symbol", "period_end"])
    last = quarterly.sort_values("announce_date", kind="stable").drop_duplicates(["symbol", "period_end"], keep="last")
    cells = {}
    for quarter in qf.KNOWN_QUARTERS:
        known = _of_quarter(first, quarter)
        latest = _of_quarter(last, quarter).reindex(known.index)
        rows = {tag: _of_quarter(source, quarter).reindex(known.index) for tag, source in (("a", a), ("b", b), ("s", s))}
        # 2025-12-31 was printed again by every later report, which is no other version: all names are compared
        same_version = (rows["b"]["version"] <= latest["announce_date"]) | (quarter == qf.COMPARED_QUARTERS[0])
        for f in qf.FIGURES:
            cells[f"a {quarter.date()} {f}"] = qf.agreement(known[f], rows["a"][f])
            for tag in ("b", "s"):
                cell = qf.agreement(latest[f][same_version], rows[tag][f][same_version])
                cells[f"{tag} {quarter.date()} {f}"] = cell | {"same_version": int(same_version.sum())}
    decisive = [c for k, c in cells.items() if k[0] == "a" or any(str(q.date()) in k for q in qf.COMPARED_QUARTERS)]
    enough = all(c.get("same_version", len(names)) >= qf.MIN_SAME_VERSION * len(names) for c in decisive)
    rule("R1", enough and all(c["within"] >= qf.MIN_WITHIN and c["rank_correlation"] >= qf.MIN_RANK_CORRELATION
                              for c in decisive), cells=cells)

    # R2 and R3: the new quarters
    tables, openings = compare(data)
    cells, days = {}, {}
    for quarter in qf.NEW_QUARTERS:
        t = tables[quarter]
        for f in qf.FIGURES:
            for tag in ("a", "s"):
                cells[f"{tag}-b {quarter.date()} {f}"] = qf.agreement(t[f"{f}_{tag}"], t[f"{f}_b"], t[f"empty_{f}"]) | {
                    "empty_by_definition": int(t[f"empty_{f}"].sum())}
        t = t.join(_of_quarter(filed, quarter, "report_period")[["filed"]])
        t = t[t["has_a"] | t["has_b"]]
        listed = t[t["filed"].notna()]
        days[str(quarter.date())] = {"names": len(t), "a_equals_b": float((t["notice_a"] == t["notice_b"]).mean()),
                                     "indexed": len(listed), "b_equals_cninfo": float((listed["notice_b"] == listed["filed"]).mean())}
    rule("R2", all(c["within"] >= qf.MIN_WITHIN for c in cells.values()), cells=cells,
         only_by_the_second_definition={str(q.date()): int((tables[q]["second_only"] & tables[q]["agreed_roe"]).sum())
                                        for q in qf.NEW_QUARTERS})

    # the accepted quarters
    accepted = {}
    for quarter, t in tables.items():
        dates = _of_quarter(filed, quarter, "report_period")[["filed", "revised"]]
        accepted[quarter] = qf.accept(t, quarter, dates, _of_quarter(readings, quarter)[[*qf.FIGURES, "equity_begin"]],
                                      openings if quarter == qf.JUNE else pd.Index([]))
    events, late = [quarterly[["symbol", "period_end", "announce_date", *qf.FIGURES]].assign(origin="closed vendor")], []
    for quarter in qf.COMPARED_QUARTERS:
        rows, own = accepted[quarter], _of_quarter(last, quarter)
        rows = rows.join(own[["announce_date", *qf.FIGURES]].add_suffix("_own"), on="symbol")
        differs = ~pd.concat([qf.close(rows[f], rows[f"{f}_own"]) | (rows[f].isna() & rows[f"{f}_own"].isna())
                              for f in qf.FIGURES], axis=1).all(axis=1)
        missing = rows["announce_date_own"].isna()
        later = ~missing & (rows["version"] > rows["announce_date_own"]) & differs & (quarter == qf.KNOWN_QUARTERS[-1])
        rows.loc[later, "announce_date"] = rows["version"]
        late.append(rows[missing | later])
    events += [r[["symbol", "period_end", "announce_date", *qf.FIGURES, "origin"]] for r in
               (*late, *(accepted[q] for q in qf.NEW_QUARTERS))]
    if (known := data["corrections"]["announce_date"] <= LAST_BUILT).any():
        events.append(data["corrections"][known])
    events = pd.concat(events, ignore_index=True)

    new = pd.concat([accepted[q] for q in qf.NEW_QUARTERS], ignore_index=True)
    held = new.merge(filed.rename(columns={"report_period": "period_end"}), on=["symbol", "period_end"], how="left")
    too_early = int((held["announce_date"] < held["filed"]).sum())
    own = readings.set_index(["symbol", "period_end"])
    absent, unconfirmed = [], []
    for quarter in qf.NEW_QUARTERS:
        rows = accepted[quarter].set_index("symbol")
        for symbol in rows.index[~rows["indexed"]]:
            t, seen = tables[quarter].loc[symbol], (symbol, quarter) in own.index
            day = own.at[(symbol, quarter), "filed"] if seen else pd.NaT
            # without A the filing itself must give the day; otherwise its figures stay empty
            if not t["has_a"] and day != t["notice_b"] and rows.loc[symbol, list(qf.FIGURES)].notna().any():
                unconfirmed.append(symbol)
            absent.append({"name": symbol, "quarter": str(quarter.date()), "counts_from": str(rows.at[symbol, "announce_date"].date()),
                           "by": "A = B = S" if t["has_a"] else "filing" if pd.notna(day) else "B = S, figures empty"})
    rule("R3", too_early == 0 and not unconfirmed
         and all(min(d["a_equals_b"], d["b_equals_cninfo"]) >= qf.MIN_SAME_DAY for d in days.values()),
         days=days, too_early=too_early, not_in_cninfo_index=absent, unconfirmed=unconfirmed,
         counted_from_later_than_the_first_report={
             str(q.date()): {s: str(day.date()) for s, day in held[(held["period_end"] == q) & (held["announce_date"] > held["filed"])][
                 ["symbol", "announce_date"]].itertuples(index=False)} for q in qf.NEW_QUARTERS})

    june, before = tables[qf.JUNE], accepted[qf.JUNE].set_index("symbol")
    openings_read = [{"name": s, "equity_b": float(june.at[s, "equity_begin_b"]),
                      "equity_filing": float(own.at[(s, qf.JUNE), "equity_begin"]) if (s, qf.JUNE) in own.index else None,
                      "roe_b": june.at[s, "roe_b"], "roe_taken": before.at[s, "roe"]} for s in openings]
    rule("R3b", all(x["equity_filing"] is not None or pd.isna(x["roe_taken"]) for x in openings_read),
         names=len(openings_read), unread=[x["name"] for x in openings_read if x["equity_filing"] is None], list=openings_read)

    # R4: the filings of the two samples
    result = {}
    for group, drawn in samples(data, tables, openings).items():
        wrong, read, checked = [], 0, qf.FIGURES if group == "A" else ("roe",)
        for quarter, symbols in drawn.items():
            taken = accepted[quarter].set_index("symbol")
            for symbol in symbols:
                here = (symbol, quarter) in own.index
                for f in checked:
                    x, y = taken.at[symbol, f], own.at[(symbol, quarter), f] if here else np.nan
                    read += here
                    if not here or not (abs(x - y) <= qf.TOLERANCE + 1e-9 or (pd.isna(x) and pd.isna(y))):
                        wrong.append(f"{symbol} {quarter.date()} {f}: taken {x}, filing {y if here else 'not read'}")
        result[group] = {"names": {str(q.date()): x for q, x in drawn.items()}, "figures": read, "wrong": wrong,
                         "asked": sum(map(len, drawn.values())) * len(checked)}
    rule("R4", all(len(x["wrong"]) <= qf.MAX_WRONG for x in result.values())
         and result["A"]["asked"] == 2 * 3 * qf.SAMPLE and result["B"]["asked"] == 2 * qf.SECOND_SAMPLE, **result)

    # R5 to R8: the daily file
    frozen = data["frozen"]
    daily = qf.extend(frozen, sessions, events)
    past = qf.deadline_shares(frozen, events[events["origin"] == "closed vendor"], 2018, 2025)
    now = qf.deadline_shares(daily[daily["trade_date"] >= "2026-01-01"], events, 2026, 2026)
    floor = qf.MIN_TIMELY * past[past["deadline"] >= "2022"]["share"].min()
    due = now[now["deadline"] >= "2026-08"]
    rule("R5", len(due) == 2 and (due["share"] >= floor).all(), floor=float(floor),
         shares={r["deadline"]: round(r["share"], 4) for r in pd.concat([past, now]).to_dict("records")})

    rebuilt = qf.same_cells(qf.as_first_built(frozen, quarterly), frozen, qf.FIGURES)
    kept = daily[daily["trade_date"] <= qf.LAST_FROZEN].reset_index(drop=True)
    changed = qf.same_cells(kept, frozen, qf.FIGURES)
    rule("R6", rebuilt == 0 and changed == 0, rows=len(frozen), cells=len(frozen) * len(qf.FIGURES),
         rebuilt_differently=rebuilt, changed=changed)

    extra = daily[daily["trade_date"] > qf.LAST_FROZEN]
    before, after = (rows.set_index("symbol") for rows in (kept.drop_duplicates("symbol", keep="last"),
                                                           extra.drop_duplicates("symbol")))
    both = before.join(after, how="inner", rsuffix="_new")
    dated = events.merge(both[["trade_date", "trade_date_new"]], left_on="symbol", right_index=True)
    announced = set(dated[(dated["announce_date"] > dated["trade_date"])
                          & (dated["announce_date"] <= dated["trade_date_new"])]["symbol"])
    quiet = both[~both.index.isin(announced)]
    jumped = quiet.index[~pd.concat([(quiet[f] == quiet[f"{f}_new"]) | (quiet[f].isna() & quiet[f"{f}_new"].isna())
                                     for f in qf.FIGURES], axis=1).all(axis=1)]
    rule("R7", len(jumped) <= qf.MAX_UNEXPLAINED_JUMPS * len(quiet), names=len(quiet), jumped=sorted(jumped))

    whole = extra[["symbol", "trade_date"]].merge(sessions, how="outer", indicator=True)
    without = {str(q.date()): sorted(set(names) - set(accepted[q]["symbol"])) for q in qf.NEW_QUARTERS}
    empty = {f"{q.date()} {f}": {"names": int(accepted[q][f].isna().sum()), "by_definition": int(tables[q][f"empty_{f}"].sum()),
                                 "unread": sorted(accepted[q][accepted[q]["origin"].str.contains(f"{f}: none")]["symbol"])}
             for q in qf.NEW_QUARTERS for f in qf.FIGURES}
    rule("R8", (whole["_merge"] == "both").all() and not daily.duplicated(["symbol", "trade_date"]).any(),
         new_rows=len(extra), names=int(extra["symbol"].nunique()), last_session=str(extra["trade_date"].max().date()),
         names_without_session=sorted(set(names) - set(extra["symbol"])), without_report=without, empty_figures=empty)
    return rules, events, daily


def coverage(daily: pd.DataFrame) -> dict:
    """Share of the scored names that have each figure, on the session where it is lowest."""
    scored = pd.read_parquet(SCORES, columns=["symbol", "trade_date"]).drop_duplicates()
    scored["trade_date"] = pd.to_datetime(scored["trade_date"])
    held = scored[scored["trade_date"] > qf.LAST_FROZEN].merge(daily, on=["symbol", "trade_date"], how="left")
    share = held.groupby("trade_date")[list(qf.FIGURES)].agg(lambda x: x.notna().mean())
    return {"sessions": len(share)} | {f: {"lowest": round(float(share[f].min()), 4), "on": str(share[f].idxmin().date()),
                                           "median": round(float(share[f].median()), 4)} for f in qf.FIGURES}


def free(out: Path) -> Path:
    """The folder that is filled before it gets its name ``out``; raises when either is there."""
    part = out.with_name(f"{out.name}.partial")
    for folder in (out, part):
        if folder.exists():
            raise SystemExit(f"{folder} exists; a build never overwrites")
    return part


def build(out: Path) -> int:
    free(out)
    inputs = {str(p): sha256(p) for p in (FROZEN, PANEL, READINGS, FIRST_FILINGS, NOTICES, *(FILED / f"{n}.parquet" for n in (
        "periodic_reports", "vendor_income_latest_vintage", "vendor_balance_latest_vintage")))}
    data = load()
    later = sorted(data["sessions"].loc[data["sessions"]["trade_date"] > LAST_BUILT, "trade_date"].unique())
    print(f"{len(later)} sessions of the panel after {LAST_BUILT.date()} are left out"
          f"{f', to {pd.Timestamp(later[-1]).date()}; renew adds them' if later else ''}")
    rules, events, daily = check(data)
    failed = [name for name, r in rules.items() if not r["passed"]]
    if failed:
        print(json.dumps(rules, ensure_ascii=False, indent=1))
        print(f"NOT BUILT: {', '.join(failed)}")
        return 3
    raw = {p.name: {"sha256": sha256(p)} | (
        {k: json.loads(gzip.decompress(p.read_bytes()))[k] for k in ("endpoint", "filter", "retrieved_at")}
        if p.suffix == ".gz" else {"endpoint": COMMUNITY_URL}) for p in sorted(RAW.glob("*.*")) if p.is_file()}
    write(out, daily, events, {
        "registration": "docs/research/preregistrations/ENG_S4Q35_preregistration.md",
        "differs_from_the_first_file": KNOWN_DIFFERENCES, "rules": rules, "coverage": coverage(daily),
        "inputs": unchanged(inputs),
        "quarterly_files": {"folder": str(QUARTERLY), "sha256_of_sha256s": hashlib.sha256(
            "".join(sha256(p) for p in sorted(QUARTERLY.glob("*.parquet"))).encode()).hexdigest()},
        "raw": raw})
    return 0


def write(out: Path, daily: pd.DataFrame, events: pd.DataFrame, more: dict) -> None:
    """Fill ``out``: it gets its name when all is there, the manifest last."""
    part = free(out)
    part.mkdir(parents=True)
    daily.to_parquet(part / "fin_features.parquet", index=False)
    events.assign(available_at=events["announce_date"]).to_parquet(part / "published_quarters.parquet", index=False)
    if qf.same_cells(pd.read_parquet(part / "fin_features.parquet"), daily, qf.FIGURES):
        raise SystemExit("the file on disk is not the file that was checked")
    manifest = {"dataset": "s4_quality_features", "built_at": utc_now(), "rows": len(daily),
                "names": int(daily["symbol"].nunique()),
                "range": [str(daily["trade_date"].min().date()), str(daily["trade_date"].max().date())],
                "units": "percent, year to date", "quality_status": "OK", **more,
                "files": {p.name: sha256(p) for p in sorted(part.glob("*.parquet"))},
                "code": {p.name: sha256(p) for p in (Path(__file__).resolve(), Path(qf.__file__).resolve())}}
    (part / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    qf.recorded(part)
    part.rename(out)
    print(json.dumps({k: manifest[k] for k in ("rows", "names", "range", "files")}, indent=1))


def notices(symbol: str, org: str, first: pd.Timestamp, last: pd.Timestamp) -> dict[str, list[str]]:
    """Id -> day and title of every notice of a company from one day to another. Raises unless all that are declared arrive."""
    import requests

    found: dict[str, list[str]] = {}
    declared, page = None, 0
    while declared is None or len(found) < declared:
        page += 1
        body = cninfo(requests.post, CNINFO_QUERY, timeout=40, headers={"User-Agent": "Mozilla/5.0"}, data={
            "pageNum": page, "pageSize": 30, "column": "sse" if symbol.endswith("SH") else "szse", "tabName": "fulltext",
            "stock": f"{symbol[:6]},{org}", "seDate": f"{first.date()}~{last.date()}", "isHLtitle": "false"}).json()
        rows, before = body["announcements"] or [], len(found)
        if other := {row["secCode"] for row in rows} - {symbol[:6]}:
            raise ValueError(f"notices of {', '.join(sorted(other))} came for {symbol}")
        found |= {str(row["announcementId"]): [str(pd.Timestamp(row["announcementTime"] + 8 * 3600_000, unit="ms").date()),
                                               row["announcementTitle"]] for row in rows}
        if declared not in (None, body["totalAnnouncement"]) or len(found) == before < body["totalAnnouncement"]:
            raise ValueError(f"{body['totalAnnouncement']} notices declared, {len(found)} received")
        declared = body["totalAnnouncement"]
    return found


def ask_all(companies: pd.DataFrame, day: pd.Timestamp, folder: Path) -> dict[str, dict]:
    """Per company its notices since the report index was taken; ``error`` when that is not known.

    ``companies``: symbol, orgId and the last report we know of. Answers are kept in ``folder``, which belongs to
    ``day``; a run that broke off asks only for the rest. An empty answer counts when the same query, begun on the
    day of the known report, shows that report.
    """
    rest = sum(not (folder / f"{symbol}.json").exists() for symbol in companies["symbol"])
    print(f"{rest} of {len(companies)} companies are still to be asked: {rest} to {QUERIES_EACH * rest} requests to cninfo", flush=True)
    if short := cninfo_door.too_few_for(QUERIES_EACH * rest, "renew of the quality figures for S4"):
        print(f"STOPPED: {short}", flush=True)
        raise SystemExit(3)
    answers, failed = {}, 0
    for company in companies.itertuples(index=False):
        path = folder / f"{company.symbol}.json"
        if not path.exists():
            try:
                found = notices(company.symbol, company.orgId, INDEX_DAY, day)
                if not found and company.announcementId not in notices(company.symbol, company.orgId, company.ann_date, day):
                    raise ValueError(f"no notice, and the known one {company.announcementId} does not show either")
            except Exception as error:  # noqa: BLE001 - whatever it was, the answer is not known
                answers[company.symbol] = {"error": f"{type(error).__name__}: {error}"}
                failed += 1
                if failed == 5:
                    print(f"STOPPED: five queries in a row failed, the last with {error}; nothing is written")
                    raise SystemExit(3) from error
                continue
            keep(path, json.dumps({"retrieved_at": utc_now(), "notices": found}, ensure_ascii=False).encode())
        failed = 0
        answers[company.symbol] = json.loads(path.read_text())
        if len(answers) % 200 == 0:
            print(f"{utc_now()} {len(answers)} of {len(companies)} companies", flush=True)
    return answers


def changed_rows(before: pd.DataFrame, now: pd.DataFrame, names: list[str]) -> dict[str, str]:
    """Per name what is no longer the same in a table of Eastmoney; any column counts."""
    old, new = (rows[rows["SECUCODE"].isin(names)].set_index("SECUCODE") for rows in (before, now))
    out = {}
    for symbol in sorted(set(old.index) | set(new.index)):
        if symbol not in old.index or symbol not in new.index:
            out[symbol] = "new row" if symbol in new.index else "row gone"
            continue
        x, y = old.loc[symbol], new.loc[symbol]
        if parts := [f"{c} {x[c]} -> {y[c]}" for c in old.columns if x[c] != y[c] and not (pd.isna(x[c]) and pd.isna(y[c]))]:
            out[symbol] = "; ".join(parts)
    return out


def is_bylaw(title: str) -> bool:
    """A revised by-law: named as one once the closing book-title mark and one closing bracket are off, nothing of a report in it."""
    name = re.sub(r"[（(][^（）()]*[)）]$", "", title.strip().removesuffix("》").strip()).strip().removesuffix("》").strip()
    return "修订" in title and not NO_BYLAW.search(title) and name.endswith(("制度", "细则", "规则", "办法", "章程"))


def look(day: pd.Timestamp) -> pd.DataFrame:
    """All that came since the report index was taken: symbol, reference, day, what, kind.

    ``kind``: "query" (no answer), "hit" (a title or a change in Eastmoney's tables that may touch a figure),
    "by-law" (a revised one, of a company without a change in those tables) or "other" (any other notice).
    """
    folder = RAW / "renewal" / str(day.date())
    (folder / "answers").mkdir(parents=True, exist_ok=True)
    names = sorted(pd.read_parquet(FROZEN, columns=["symbol"])["symbol"].unique())
    known = pd.read_parquet(FILED / "periodic_reports.parquet", columns=["symbol", "orgId", "announcementId", "ann_date"])
    known = known[known["symbol"].isin(names)].sort_values("ann_date").drop_duplicates("symbol", keep="last")
    if set(known["symbol"]) != set(names):
        raise SystemExit("not every name has a known report")
    answers = ask_all(known.astype({"announcementId": str}).sort_values("symbol"), day, folder / "answers")
    tables = [table for table in wanted_tables() if table[2] in RENEWED_QUARTERS]
    fetch_tables(tables, folder)
    rows = []
    for report, _, quarter in tables:
        for symbol, what in changed_rows(_raw(report, quarter), _raw(report, quarter, folder), names).items():
            rows.append((symbol, f"{report}_{quarter}_{hashlib.sha256(what.encode()).hexdigest()[:8]}", None, what, "hit"))
    changed = {row[0] for row in rows}
    for symbol, answer in answers.items():
        if "error" in answer:
            rows.append((symbol, "query", None, answer["error"], "query"))
        rows += [(symbol, number, when, title, "by-law" if is_bylaw(title) and symbol not in changed else
                  "hit" if TOUCHES_A_REPORT.search(title) else "other")
                 for number, (when, title) in answer.get("notices", {}).items()]
    found = pd.DataFrame(rows, columns=["symbol", "reference", "day", "what", "kind"])
    keep(folder / f"found_{utc_now()[:19].replace(':', '')}.csv", found.to_csv(index=False).encode())
    return found


def entries() -> tuple[pd.DataFrame, pd.DataFrame]:
    """What was entered by hand: all rows, and the corrections among them with their figures."""
    table = pd.read_csv(NOTICES, dtype={"symbol": str, "reference": str, "finding": str})
    for column in ("period_end", "announce_date"):
        table[column] = pd.to_datetime(table[column], format="%Y-%m-%d")
    # a bank has no cost of sales; that an amount is missing by mistake shows in ``carry_on``
    needed = ["period_end", "announce_date", "net_profit_parent", "equity_begin", "equity_end"]
    some, all_of_them = table[["period_end", "announce_date", *qf.AMOUNTS]].notna().any(axis=1), table[needed].notna().all(axis=1)
    keys = ["symbol", "period_end", "announce_date"]
    for problem, rows in {
            "has no finding": table["finding"].fillna("").str.strip() == "",
            "has only a part of quarter, day and amounts": some & ~all_of_them,
            "names no quarter that had ended by its day": some & all_of_them & ~(
                table["period_end"].dt.is_quarter_end & (table["period_end"] < table["announce_date"])),
            "gives one quarter of one day twice": some & table.duplicated(keys, keep=False)}.items():
        if rows.any():
            raise SystemExit(f"{NOTICES.name}: {problem}: {table.loc[rows, ['symbol', 'reference']].to_dict('records')}")
    read = table[some]
    return table, pd.concat([read[[*keys, "reference"]], qf.figures(read[list(qf.AMOUNTS)])], axis=1).assign(origin=CORRECTION)


def not_as_eastmoney(day: pd.Timestamp, found: pd.DataFrame, dealt: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    """The quarters whose amounts changed at Eastmoney while no entry gives the same figures: what is entered beside what it has now.

    A quarter's amounts come from its income table, its balance table and that of the year end before. It is left out
    when the finding of each of these tables that changed begins with ``NOT_AS_EASTMONEY`` and says why.
    """
    names, folder = found.loc[found["kind"] == "hit", "symbol"].unique(), RAW / "renewal" / str(day.date())

    def quarters(folder_of: dict[str, Path]) -> pd.DataFrame:
        rows = {report: pd.concat([_raw(report, q, folder_of.get(q, RAW)) for q in ("2024-12-31", *RENEWED_QUARTERS)
                                   if (report, q) != (INCOME[0], "2024-12-31")], ignore_index=True) for report in (INCOME[0], *(b[0] for b in BALANCES))}
        rows = {report: table[table["SECUCODE"].isin(names)] for report, table in rows.items()}
        return qf.eastmoney_quarters(rows.pop(INCOME[0]), pd.concat(rows.values(), ignore_index=True)).set_index(["symbol", "period_end"])

    def same(x: pd.Series, y: pd.Series) -> pd.Series:
        return (x == y) | (x.isna() & y.isna())

    if not len(names):
        return pd.DataFrame()
    before, now = quarters({}), quarters(dict.fromkeys(RENEWED_QUARTERS, folder))
    both = before.index.union(now.index)
    before, now = before.reindex(both), now.reindex(both)
    changed = ~pd.concat([same(before[a], now[a]) for a in qf.AMOUNTS], axis=1).all(axis=1)
    entered = corrections.sort_values("announce_date").drop_duplicates(["symbol", "period_end"], keep="last").set_index(["symbol", "period_end"])
    is_entered, entered = both.isin(entered.index), entered.reindex(both)
    agrees = is_entered & pd.concat([qf.close(entered[f], now[f]) | (entered[f].isna() & now[f].isna()) for f in qf.FIGURES], axis=1).all(axis=1)
    said = found[found["kind"] == "hit"].merge(dealt[["symbol", "reference", "finding"]].drop_duplicates(["symbol", "reference"]), how="left")
    why = said["finding"].fillna("").str.strip()
    said["excused"] = why.str.startswith(NOT_AS_EASTMONEY) & (why.str.len() > len(NOT_AS_EASTMONEY))
    rows = []
    for symbol, quarter in both[changed & ~agrees]:
        tables = [f"{INCOME[0]}_{quarter.date()}_", *(f"{b[0]}_{q}_" for b in BALANCES for q in (quarter.date(), f"{quarter.year - 1}-12-31"))]
        own = said[(said["symbol"] == symbol) & said["reference"].str.startswith(tuple(tables))]
        if own.empty or not own["excused"].all():
            rows.append({"symbol": symbol, "period_end": str(quarter.date()), "entered": bool(is_entered[both.get_loc((symbol, quarter))]),
                         **{f: entered.at[(symbol, quarter), f] for f in qf.FIGURES},
                         **{f"{f}_eastmoney": now.at[(symbol, quarter), f] for f in qf.FIGURES}})
    return pd.DataFrame(rows)


def carry_on(base: Path, sessions: pd.DataFrame, corrections: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The daily file of ``base`` with every later session, and the published quarters with ``corrections``."""
    keys = ["symbol", "period_end", "announce_date"]
    before, events = (pd.read_parquet(base / f"{name}.parquet") for name in ("fin_features", "published_quarters"))
    last = before["trade_date"].max()
    if sessions["trade_date"].max() < last:
        raise SystemExit(f"the panel ends before the file, which goes to {last.date()}")
    both = corrections.merge(events, on=keys, how="outer", suffixes=("", "_held"), indicator=True)
    both = both[(both["_merge"] != "right_only") | (both["origin_held"] == CORRECTION)]
    same = pd.concat([(both[f] == both[f"{f}_held"]) | (both[f].isna() & both[f"{f}_held"].isna()) for f in qf.FIGURES], axis=1).all(axis=1)
    if len(wrong := both[(both["_merge"] == "right_only") | ((both["_merge"] == "both") & ~same)]):
        raise SystemExit(f"{NOTICES.name} no longer says what the file was made from: {wrong[keys].astype(str).to_dict('records')}")
    new = corrections[corrections.set_index(keys).index.isin(both.loc[both["_merge"] == "left_only"].set_index(keys).index)]
    if (new["announce_date"] <= last).any():
        raise SystemExit("a correction counts from a day that the file already holds. Build again, then renew that with --instead-of "
                         f"this file: {new[keys].astype(str).to_dict('records')}")
    newest = before.drop_duplicates("symbol", keep="last").set_index("symbol")
    if lost := [f"{x.symbol} {f}" for x in new.itertuples() for f in qf.FIGURES
                if pd.isna(getattr(x, f)) and pd.notna(newest.at[x.symbol, f])]:
        raise SystemExit(f"a figure would be lost, an amount is missing or not positive: {', '.join(lost)}")
    if len(new):
        events = pd.concat([events, new.drop(columns="reference")], ignore_index=True)
    daily = qf.extend(before, sessions, events)
    due = sessions[(sessions["trade_date"] > last) & sessions["symbol"].isin(before["symbol"])]
    if (qf.same_cells(daily[daily["trade_date"] <= last].reset_index(drop=True), before, qf.FIGURES)
            or daily.duplicated(["symbol", "trade_date"]).any() or len(daily) != len(before) + len(due)):
        raise SystemExit("an old row changed, or a new session has not exactly one row per name")
    return daily, events


def sessions_before(day: pd.Timestamp) -> pd.DataFrame:
    sessions = pd.read_parquet(PANEL, columns=["symbol", "trade_date"]).drop_duplicates()
    if sessions["trade_date"].max() >= day:
        raise SystemExit("the panel holds the day of the queries itself: a notice may still come")
    return sessions


def only_corrected(old: Path, daily: pd.DataFrame, corrections: pd.DataFrame) -> list[dict]:
    """Each row of the file ``old`` that is different in ``daily``. Only a corrected company may change, from its correction on."""
    qf.recorded(old)
    before = pd.read_parquet(old / "fin_features.parquet")
    now = daily[daily["trade_date"] <= before["trade_date"].max()].reset_index(drop=True)
    qf.same_cells(now, before, qf.FIGURES)                                       # raises when they are not the same rows
    differs = pd.concat([~((now[f] == before[f]) | (now[f].isna() & before[f].isna())) for f in qf.FIGURES], axis=1).any(axis=1)
    rows = now[differs].join(before.loc[differs, list(qf.FIGURES)].add_suffix("_before"))
    if (other := ~(rows["trade_date"] >= rows["symbol"].map(corrections.groupby("symbol")["announce_date"].min()))).any():
        raise SystemExit(f"rows change that no correction touches: {rows.loc[other, ['symbol', 'trade_date']].astype(str).to_dict('records')[:20]}")
    print(f"{len(rows)} rows differ from {old}:\n{rows.to_csv(index=False)}")
    return rows.astype({"trade_date": str}).to_dict("records")


def renew(base: Path, out: Path, day: pd.Timestamp, instead_of: Path | None = None) -> int:
    free(out)
    qf.recorded(base)
    sessions_before(day)
    entries()                                                        # what is wrong with these files is said before the long look
    found = look(day)
    bylaws = found.loc[found["kind"] == "by-law", ["symbol", "reference", "day", "what"]]
    print(f"{len(bylaws)} revised by-laws, not counted as hits:\n{bylaws.to_csv(index=False)}")
    inputs = {str(p): sha256(p) for p in (PANEL, NOTICES, base / "fin_features.parquet", base / "published_quarters.parquet")}
    qf.recorded(base)
    dealt, corrections = entries()
    entered = pd.MultiIndex.from_frame(found[["symbol", "reference"]]).isin(pd.MultiIndex.from_frame(dealt[["symbol", "reference"]]))
    still_open = found[(found["kind"] == "query") | ((found["kind"] == "hit") & ~entered)]
    if len(still_open):
        print(still_open.to_csv(index=False))
        print(f"STOPPED: {len(still_open)} points; nothing is written")
        return 3
    days = pd.to_datetime(found.dropna(subset="day").drop_duplicates(["symbol", "reference"]).set_index(["symbol", "reference"])["day"])
    own = pd.Series([days.get(key, pd.NaT) for key in zip(corrections["symbol"], corrections["reference"])],
                    index=corrections.index, dtype="datetime64[ns]")
    if (wrong := ~((corrections["announce_date"] >= own) & (corrections["announce_date"] <= day))).any():
        raise SystemExit(f"{NOTICES.name}: names no notice that was found, or a day before that notice or after today: "
                         f"{corrections.loc[wrong, ['symbol', 'reference']].to_dict('records')}")
    if len(differ := not_as_eastmoney(day, found, dealt, corrections)):
        print(differ.to_csv(index=False))
        print(f"STOPPED: {len(differ)} quarters changed at Eastmoney and are not entered with its figures; correct {NOTICES.name}, or let the "
              f"finding of each changed table of the quarter begin with {NOT_AS_EASTMONEY} and say why; nothing is written")
        return 3
    daily, events = carry_on(base, sessions_before(day), corrections)
    changes = {"instead_of": str(instead_of), "rows_changed": only_corrected(instead_of, daily, corrections)} if instead_of else {}
    write(out, daily, events, {
        "renewed_from": str(base), "looked_on": str(day.date()), "notices": len(found), "hits_dealt_with": int((found["kind"] == "hit").sum()),
        "bylaws_not_counted": bylaws.to_dict("records"), **changes,
        "coverage": coverage(daily), "inputs": unchanged(inputs)})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("fetch", "filings"):
        sub.add_parser(name).add_argument("--allow-network", action="store_true")
    sub.choices["filings"].add_argument("which", choices=("needed", "sample"))
    sub.choices["filings"].add_argument("--also", nargs="*", default=[], help="further names whose June report is read")
    sub.add_parser("check")
    sub.add_parser("build").add_argument("--out", type=Path, required=True)
    again = sub.add_parser("renew")
    for name in ("--base", "--out"):
        again.add_argument(name, type=Path, required=True)
    again.add_argument("--instead-of", type=Path, help="the file that the new one replaces, when a correction falls inside it")
    again.add_argument("--allow-network", action="store_true")
    args = ap.parse_args()
    if args.command in ("fetch", "filings", "renew"):
        if not args.allow_network:
            ap.error(f"{args.command} reads the network; pass --allow-network")
        if args.command == "renew":
            return renew(args.base, args.out, pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).normalize(), args.instead_of)
        return fetch() if args.command == "fetch" else filings(load(), args.which, args.also)
    if args.command == "build":
        return build(args.out)
    rules, _, daily = check(load())
    print(json.dumps({"rules": rules, "coverage": coverage(daily)}, ensure_ascii=False, indent=1))
    return 0 if all(r["passed"] for r in rules.values()) else 3


if __name__ == "__main__":
    raise SystemExit(main())
