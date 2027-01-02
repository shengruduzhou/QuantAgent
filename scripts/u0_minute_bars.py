"""One-minute bars of the Shanghai and Shenzhen A shares since 2010, delisted ones included.

The source is a public collection on Hugging Face whose providers are not named. So the version is pinned, every file is
verified by its sha256, and a session counts only where its volume and prices are those of the certified daily panel.

    fetch   download the pinned version (about 42 GB); goes on where it stopped; needs --allow-network
    build   one row of statistics per stock and session (quantagent.data.ashare.minute_bars), each compared with the panel
    check   the data gates of ALPHA_C33 section 2 on the built table: OUT/checks.json
    capture the last five sessions of every stock from Tencent, which keeps no more than that, each compared with the
            published closing prices; about 90 minutes; to live/<day of the run> beside RAW; needs --allow-network

    AI_quant_venv/bin/python3 scripts/u0_minute_bars.py build --start 2012-01-04 --end 2025-08-29 --out runtime/data/u0/minute_1m/v1

For the days since, three sources give the same table with the same functions and the same rule of acceptance: --source
collection (RAW), second (the folder of another collection, prices in fen), capture (one or more folders of ``capture``; of a
stock's day the newest counts). The daily rows it is compared with are named by --daily, which may be given again: a panel or
the closing snapshots eod_snapshots/published/<day>/daily_bars.parquet.

    days    the table of --start to --end, or with --evening of the five sessions up to that one, and whether an evening may be
            scored: one missing session is marked, with two it is not scored. OUT/intraday.parquet and its manifest
            (also not scored when the session itself is the missing one)
    sources compares --source with --against, statistic by statistic, on the stock-days that both accepted (docs/DATA.md says what
            passes), and writes counts and differences to --report, no table and no value. When the numbers hold, the verdict
            stays empty (null) until ``gates`` has the causes of the largest differences
    fetch-drawn  the months and stocks that the rules of ALPHA_C37 drew, from the second collection into --raw; compared with
            ``sources --drawn --against second``, once; needs --allow-network
    gates   of a --report of sources whose numbers hold: somebody has read the differences under "farthest" and "one side only" and
            says why. --causes is {"report_sha256": of the report, "differences": [{"statistic", "symbol", "trade_date", "cause",
            "explained": false when no cause was found}]}, one for each. Writes the verdict beside it, to <report>.verdict.json

With --hourly, the four hourly bars of every stock-day of that table (ALPHA_C38 sections 2 and 3), to hourly_v2:

    build   open, high, low, close (raw), volume (shares) and amount (CNY) of each; the days that the daily table did not accept
            have no value, nor have those with an open, high, low or close of a bar more than one fen outside the daily
            panel's low and high (status OTHER_RANGE, listed in OUT/set_aside.csv). Sorted by stock and day, written stock by stock
    check   the data gates: OUT/checks.json and OUT/gates.json, the rows rebuilt for the cut days as OUT/cut_<day>.parquet,
            the extreme values as OUT/extremes.json, and OUT/hourly_manifest.json when the first three gates pass. Gate 4 is
            left unread (null): gates.json and checks.json say not passed, and the manifest's quality_status is unknown (failed
            when another gate failed)
    gates   when somebody has read the extreme values: gate 4 and the verdict of all gates into OUT/gates.json. --causes is
            {"table_sha256": of the table, "extremes_sha256": of extremes.json, "values": [{"list": "price" or "share",
            "symbol", "trade_date", "cause": why the value is that far out, "explained": false when no cause was found}]},
            one for every value of the two lists. One value that is not explained fails gate 4. A check is read once. The same
            verdict is then put into checks.json and the manifest; gates.json is the file that decides

Rows of a quarantined window are not built; days and sources take --allow-quarantined with a reason, written to access_log.jsonl
beside the table or the report before a row is read. It does not go to the project's own log, which counts evaluations of the
blinded period: nothing is evaluated here. Exit codes: 1 files failed, 2 refused, 4 a gate that did not pass, or is not read yet.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantagent.backtest.quarantine import check_window, log_access, violation_message  # noqa: E402
from quantagent.data.ashare import minute_bars  # noqa: E402
from quantagent.data.ashare.flow_checks import A_SHARE, MIN_DELISTED_NAMES, PERIODS  # noqa: E402
from quantagent.data.ashare.http import HttpClient  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame, hash_file  # noqa: E402
from quantagent.factors.fields import MINUTES, PANELS, SEASONING, panel_hashes, panel_rows  # noqa: E402

REPO = "neigezhu/china-a-share-1min-ohlcv"
REVISION = "ba589a11534825044fe5a6b84838f50ba8d8d188"
HOST = "https://huggingface.co"
EXCHANGES = ("SH", "SZ")                         # Beijing: a tenth of the sessions is missing, and no test uses it
FILE = re.compile(r"data/stock_1m/(SH|SZ)/(\d{6})\.parquet")
MINUTE = ["timestamp", "close", "volume", "turnover"]
HOUR_MINUTE = ["timestamp", "open", "high", "low", "close", "volume", "turnover"]
RAW, OUT, DATA = (ROOT / "runtime/data" / part for part in ("u0/minute_1m/raw", "u0/minute_1m/v1", ""))
LIVE = "https://web.ifzq.gtimg.cn/appstock/app/day/query"
MAX_FAILURES = 5                                 # in a row: the host has had enough of us
#: share of the panel's traded stock-days with a usable row, in every year of an exchange and of the stocks delisted later in a period;
#: share of these rows with the panel's turnover, where that was measured
MIN_COVERED, MIN_SAME_TURNOVER = 0.98, 0.999

SOURCES = ("collection", "second", "capture")
STORED = ["symbol", "trade_date", "source", "source_endpoint", "retrieved_at"]
DAILY_BAR = ["symbol", "trade_date", "low", "high", "close", "volume"]
#: Beijing time from which the vendor's day is taken as final: closing auction and trading at the closing price are over
FINAL = pd.Timedelta(hours=15, minutes=35)
LATEST, EVENING = 10, 5                          # largest differences that are traced to minutes; sessions an evening looks at
INPUTS_ONLY, ACCESS = "input_collection_no_evaluation", "access_log.jsonl"   # how an access is marked, and where it is written

#: the sources whose cover counts: the study's collection and the live one. The second collection only joins them
COVER_COUNTS = ("collection", "capture")
SECOND, SECOND_REVISION = "dwjoeikr/cn-ashare-1min", "872912736ee7ff2925d3cb4dc382838877505d9f"
SECOND_COLUMNS = ["symbol", "date", "minute", "close", "shares", "value_fen", "flags"]
#: the draw that ALPHA_C37 section 12 (supplement 2, point 4) fixed before anybody looked: three of these months, then stocks of
#: the scoring universe of the first session of the first of them; and the sha256 of the sorted list, one stock a line
DRAW_SEED, DRAW_MONTHS, DRAWN_MONTHS, DRAWN_STOCKS = 20270103, ("2024-09", "2025-07"), 3, 500
DRAW_SHA256 = "3c2b7d168920cbac43da0124c95b026f9ca02d4c842fbf76989697582438bbc1"
LEFT_FREE = 20e9                                 # bytes of disk that a download leaves

HOURLY_OUT = ROOT / "runtime/data/u0/minute_1m/hourly_v2"
SET_ASIDE, ASIDE_FILE = "OTHER_RANGE", "set_aside.csv"   # status of a day outside the panel's range, and the list of them
#: the two lists of gate 4 that somebody reads, the file that holds them, and the count of bars the source contradicts itself in
LISTS = {"price": "price of a bar to the day's close", "share": "share of a bar in the day's volume, one stock a date"}
LIST_FILE, GATE_FOUR, OWN_RANGE = "extremes.json", "4 extreme values", "bars with open or close outside high and low"
UNREAD, UNEXPLAINED = "gate_4_extreme_values_not_read", "gate_4_extreme_values_not_explained"
#: the days of the cut-day proof and the sessions up to each that must not change (ALPHA_C38 section 3)
CUT_DAYS, CUT_SESSIONS = ("2016-08-31", "2019-04-26", "2021-10-29", "2024-04-30"), 60
STOCKS_PER_GROUP = 100                           # stocks in a row group of the hourly table
#: lowest share of the scoring universe with hourly bars in any year from 2016; tolerance of sums of one source and of prices
MIN_UNIVERSE, SUM_TOL, PRICE_TOL, EXTREMES = 0.60, 1e-9, 1e-6, 20
#: what a row of the hourly table takes from the daily table. Its values are float64: a day's volume passes the 2**24 that
#: single precision counts exactly, so that four bars would not add up, and a price would not be the minute file's
DAILY = ["symbol", "trade_date", "quality_status", "available_at", "source", "source_endpoint", "retrieved_at"]
TEXT = [name for name in DAILY if name not in ("trade_date", "available_at")]
SCHEMA = pa.schema([("symbol", pa.string()), ("trade_date", pa.timestamp("ns")), *[(name, pa.float64()) for name in minute_bars.HOURLY],
                    ("quality_status", pa.string()), ("available_at", pa.timestamp("ns")), *[(name, pa.string()) for name in TEXT[2:]]])


def _open(url: str, timeout: float = 120, **headers: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", **headers}), timeout=timeout)


def listing(exchange: str) -> dict[str, dict]:
    """Size and sha256 of every file, from the repository's own index of the pinned version."""
    url, out = f"{HOST}/api/datasets/{REPO}/tree/{REVISION}/data/stock_1m/{exchange}?limit=1000", {}
    while url:
        with _open(url) as answer:
            rows, link = json.load(answer), answer.headers.get("Link", "")
        for row in rows:
            if FILE.fullmatch(row["path"]):
                out[row["path"]] = {"size": row["size"], "sha256": row["lfs"]["oid"]}
        following = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = following.group(1) if following else None
        if url and not url.startswith(HOST + "/"):
            raise RuntimeError(f"the index continues at another address: {url}")
    return out


def download(path: str, wanted: dict, raw: Path, attempts: int = 5) -> str:
    target = raw / FILE.fullmatch(path).expand(r"\1/\2.parquet")
    if target.exists():                          # only a verified file ever gets this name
        return "there"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    for attempt in range(attempts):
        try:
            digest = hashlib.sha256()
            with _open(f"{HOST}/datasets/{REPO}/resolve/{REVISION}/{path}") as answer, part.open("wb") as out:
                for block in iter(lambda: answer.read(1 << 20), b""):
                    digest.update(block)
                    out.write(block)
            if part.stat().st_size == wanted["size"] and digest.hexdigest() == wanted["sha256"]:
                part.replace(target)
                return "new"
            reason = "another sha256 than the index says"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            reason = f"{type(error).__name__}: {error}"
        time.sleep(5 * 2 ** attempt)
    part.unlink(missing_ok=True)
    return f"FAILED {reason}"


def fetch(raw: Path, workers: int) -> int:
    raw.mkdir(parents=True, exist_ok=True)
    record = raw / "manifest.json"
    if record.exists():
        manifest = json.loads(record.read_text())
        if manifest["revision"] != REVISION:
            raise SystemExit(f"{raw} holds version {manifest['revision']}; use a new folder for {REVISION}")
    else:
        files = {path: row for exchange in EXCHANGES for path, row in listing(exchange).items()}
        manifest = {"source": f"{HOST}/datasets/{REPO}", "revision": REVISION, "license": "Apache-2.0 (as declared by the publisher)",
                    "providers": "not named by the publisher", "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files}
        record.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    files, started, done, failed = manifest["files"], time.time(), 0, []
    print(f"{len(files)} files, {sum(row['size'] for row in files.values()) / 1e9:.1f} GB", flush=True)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        running = {pool.submit(download, path, row, raw): path for path, row in files.items()}
        for job in concurrent.futures.as_completed(running):
            done += 1
            if job.result().startswith("FAILED"):
                failed.append((running[job], job.result()))
                print(running[job], job.result(), flush=True)
            if done % 250 == 0:
                print(f"{done}/{len(files)} after {time.time() - started:.0f} s, {len(failed)} failed", flush=True)
    print(f"done: {done - len(failed)} of {len(files)} files, {len(failed)} failed", flush=True)
    return 1 if failed else 0


def one_stock(path: Path, start: str, end: str) -> tuple[pd.DataFrame, np.ndarray] | None:
    bars = pd.read_parquet(path, columns=MINUTE, filters=[("timestamp", ">=", pd.Timestamp(start)),
                                                          ("timestamp", "<", pd.Timestamp(end) + pd.Timedelta(days=1))])
    if not bars["volume"].gt(0).any():
        return None
    rows, five = minute_bars.stock_days(bars)
    rows.insert(0, "symbol", f"{path.stem}.{path.parent.name}")
    return rows, five.astype(np.float32)


def build(raw: Path, data: Path, out: Path, start: str, end: str, workers: int) -> int:
    held = json.loads((raw / "manifest.json").read_text())
    paths = [raw / FILE.fullmatch(name).expand(r"\1/\2.parquet") for name in held["files"] if re.fullmatch(A_SHARE, FILE.fullmatch(name).expand(r"\2.\1"))]
    panel = panel_rows(data, start, end, ["symbol", "trade_date", "low", "high", "close", "volume"])     # refuses first, if it does
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        parts = [part for part in pool.map(partial(one_stock, start=start, end=end), sorted(paths), chunksize=16) if part]
    rows = judged(parts, panel)[0].assign(source=f"{REPO}@{REVISION[:12]}", source_endpoint=held["source"], retrieved_at=held["retrieved_at"])
    rows = rows.sort_values(["trade_date", "symbol"], ignore_index=True)
    out.mkdir(parents=True)                      # refuses a folder that exists
    target = out / "intraday.parquet"
    rows.to_parquet(target, index=False)
    status = rows["quality_status"].value_counts().to_dict()
    build_manifest_for_frame(
        dataset_name="minute_statistics", vendor=REPO, frame=rows, output_paths=[target], start_date=start, end_date=end,
        symbols=sorted(rows["symbol"].unique()),
        extra={"file_sha256": hash_file(target), "revision": REVISION, "license": held["license"], "providers": held["providers"],
               "rows_by_status": status, "raw_manifest_sha256": hash_file(raw / "manifest.json")}).write(out / "intraday_manifest.json")
    print(f"{len(rows)} rows of {rows['symbol'].nunique()} stocks -> {target}\n{status}")
    return 0


def judged(parts: list[tuple[pd.DataFrame, np.ndarray]], daily: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Every stock's rows put together and compared with the daily ones, and their five-minute returns in the same order."""
    rows, five = pd.concat([part[0] for part in parts], ignore_index=True), np.concatenate([part[1] for part in parts])
    rows["quality_status"] = minute_bars.compare(rows, daily)
    good = rows["quality_status"].eq("OK").to_numpy()
    rows["comovement"] = np.nan
    rows.loc[good, "comovement"] = minute_bars.comovement(rows.loc[good, "trade_date"].to_numpy(), five[good])
    names = list(minute_bars.STATISTICS)
    rows[names] = rows[names].astype(np.float32)
    return rows[["symbol", "trade_date", *names, "volume", "amount", "quality_status"]].assign(
        available_at=rows["trade_date"] + pd.Timedelta(hours=21)), five


def daily_table(paths: list[Path], days: pd.DatetimeIndex) -> pd.DataFrame:
    """The A shares' daily rows of ``days`` from the named tables: unadjusted prices, volume in shares."""
    parts = [pd.read_parquet(path, columns=DAILY_BAR, filters=[("trade_date", ">=", days[0]), ("trade_date", "<=", days[-1])]) for path in paths]
    daily = pd.concat([part.astype({"trade_date": "datetime64[ns]"}) for part in parts], ignore_index=True)
    daily = daily[daily["symbol"].str.fullmatch(A_SHARE).fillna(False) & daily["trade_date"].isin(days)].reset_index(drop=True)
    if daily.duplicated(["symbol", "trade_date"]).any():
        raise SystemExit("the tables of --daily hold a stock-day twice")
    return daily


def second_groups(paths: list[Path], days: pd.DatetimeIndex) -> list[tuple[Path, str, list[int]]]:
    """(file, stock, its row groups that reach ``days``) of the second collection, which keeps one stock in each row group."""
    out = []
    for path in paths:
        found, held = collections.defaultdict(list), pq.ParquetFile(path).metadata
        for group in range(held.num_row_groups):
            said, when = (held.row_group(group).column(place).statistics for place in (0, 1))
            if said is None or when is None or said.min != said.max:
                raise SystemExit(f"{path}: row group {group} holds more than one stock")
            if when.max < days[0].date() or when.min > days[-1].date():
                continue
            found[f"{said.min[2:]}.{said.min[:2]}"].append(group)
        out += [(path, symbol, groups) for symbol, groups in found.items() if re.fullmatch(A_SHARE, symbol)]
    return sorted(out, key=lambda one: (one[1][-2:], one[1], str(one[0])))


def second_stocks(jobs: list[tuple[Path, str, list[int]]], days: pd.DatetimeIndex) -> list[tuple[str, pd.DataFrame, str]]:
    files, out, wanted = {}, [], set(days.date)
    for path, symbol, groups in jobs:
        held = files.setdefault(path, pq.ParquetFile(path))
        rows = held.read_row_groups(groups, columns=["date", "minute", "close", "shares", "value_fen"]).to_pandas()
        out.append((symbol, minute_bars.second_bars(rows[rows["date"].isin(wanted)]), ""))
    return out


def captured_stocks(jobs: list[tuple[str, list[Path]]], days: pd.DatetimeIndex) -> list[tuple[str, pd.DataFrame, dict]]:
    """Of each stock's day the newest answer that was given after the day was final."""
    out, wanted = [], {f"{day:%Y%m%d}" for day in days}
    for symbol, paths in jobs:
        kept, when = {}, {}
        for path in paths:
            answer = json.loads(gzip.decompress(path.read_bytes()))
            at = pd.Timestamp(answer["retrieved_at"]).tz_convert("Asia/Shanghai").tz_localize(None)
            for one in answer["data"]:
                day = pd.Timestamp(one["date"])
                if one["date"] in wanted and at >= day + FINAL and at >= when.get(day, at):
                    kept[day], when[day] = one, at
        bars = minute_bars.live_bars([kept[day] for day in sorted(kept)])
        out.append((symbol, bars, {day: f"{at.tz_localize('Asia/Shanghai').tz_convert('UTC').isoformat()}" for day, at in when.items()}))
    return out


def collection_stocks(jobs: list[tuple[str, Path]], days: pd.DatetimeIndex) -> list[tuple[str, pd.DataFrame, str]]:
    bars = ((symbol, pd.read_parquet(path, columns=MINUTE, filters=[("timestamp", ">=", days[0]), ("timestamp", "<", days[-1] + pd.Timedelta(days=1))]))
            for symbol, path in jobs)
    return [(symbol, one[one["timestamp"].dt.normalize().isin(days)], "") for symbol, one in bars]


def jobs_of(source: str, raw: list[Path], days: pd.DatetimeIndex) -> tuple[list, dict]:
    """What there is to read of a source, sorted by exchange and stock, and where it comes from."""
    if source == "capture":
        found = collections.defaultdict(list)
        for folder in raw:
            for path in sorted(folder.glob("S[HZ]/*.json.gz")):
                found[f"{path.name[:6]}.{path.parent.name}"].append(path)
        jobs = [(symbol, found[symbol]) for symbol in sorted(found, key=lambda name: (name[-2:], name)) if re.fullmatch(A_SHARE, symbol)]
        return jobs, {"source": "tencent", "source_endpoint": LIVE, "retrieved_at": None}
    (folder,) = raw                              # the collections are one folder each
    held = json.loads((folder / "manifest.json").read_text())
    about = {"source": f"{held['source'].removeprefix(HOST + '/datasets/')}@{held['revision'][:12]}", "source_endpoint": held["source"],
             "retrieved_at": held["retrieved_at"]}
    if source == "second":
        return second_groups(sorted(folder.glob("S[HZ]/*.parquet")), days), about
    names = [FILE.fullmatch(name).expand(r"\1/\2.parquet") for name in sorted(held["files"])]
    return [(f"{name[3:9]}.{name[:2]}", folder / name) for name in names if re.fullmatch(A_SHARE, f"{name[3:9]}.{name[:2]}")], about


READERS = {"collection": collection_stocks, "second": second_stocks, "capture": captured_stocks}


def some_stocks(jobs: list, source: str, days: pd.DatetimeIndex) -> list[tuple[pd.DataFrame, np.ndarray]]:
    parts = []
    for symbol, bars, when in READERS[source](jobs, days):
        if not bars["volume"].gt(0).any():
            continue
        rows, five = minute_bars.stock_days(bars)
        rows.insert(0, "symbol", symbol)
        parts.append((rows.assign(retrieved_at=rows["trade_date"].map(when) if when else None), five.astype(np.float32)))
    return parts


def read_source(source: str, raw: list[Path], days: pd.DatetimeIndex, workers: int, only: set[str] | None = None) -> tuple[list, dict]:
    """One part for every stock (of ``only``) that traded on ``days``, as ``one_stock`` gives it, and where they come from."""
    jobs, about = jobs_of(source, raw, days)
    jobs = [job for job in jobs if only is None or job[1 if source == "second" else 0] in only]
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        found = pool.map(partial(some_stocks, source=source, days=days), [jobs[i:i + 32] for i in range(0, len(jobs), 32)])
        parts = [part for some in found for part in some]
    if not parts:
        raise SystemExit(f"{source}: no stock traded from {days[0].date()} to {days[-1].date()} in {', '.join(map(str, raw))}")
    keys = pd.concat([part[0][["symbol", "trade_date"]] for part in parts])
    if keys.duplicated().any():
        raise SystemExit(f"{source}: a stock-day is in two files, e.g. {keys[keys.duplicated()].iloc[0].tolist()}")
    return parts, about


def bars_of(source: str, raw: list[Path], symbols: set[str], days: pd.DatetimeIndex) -> list[tuple[str, pd.DataFrame, object]]:
    return READERS[source]([job for job in jobs_of(source, raw, days)[0] if job[1 if source == "second" else 0] in symbols], days)


def share_table(shares: pd.DataFrame) -> dict:
    return {f"{day.date()}": {name: round(float(value), 5) if value == value else None for name, value in row.items()} for day, row in shares.iterrows()}


def build_days(source: str, raw: list[Path], daily_paths: list[Path], days: pd.DatetimeIndex, out: Path, workers: int, evening: bool, access: dict | None) -> int:
    daily = daily_table(daily_paths, days)
    parts, about = read_source(source, raw, days, workers)
    when = pd.concat([part[0]["retrieved_at"] for part in parts], ignore_index=True)
    rows = judged(parts, daily)[0]
    rows = rows.assign(source=about["source"], source_endpoint=about["source_endpoint"], retrieved_at=about["retrieved_at"] or when.to_numpy())
    rows = rows.sort_values(["trade_date", "symbol"], ignore_index=True)
    shares = minute_bars.covered(rows, daily, days)
    said = minute_bars.look_back(minute_bars.sessions_held(shares, MIN_COVERED))
    if not evening:
        said = {name: said[name] for name in ("sessions", "missing")}
    out.mkdir(parents=True, exist_ok=access is not None)                            # of closed days it holds the record already
    target = out / "intraday.parquet"
    rows.to_parquet(target, index=False)
    extra = {"file_sha256": hash_file(target), "source": source, "raw": [str(path) for path in raw], "daily": {str(path): hash_file(path) for path in daily_paths},
             "rows_by_status": rows["quality_status"].value_counts().to_dict(), "covered": share_table(shares["accepted"]), "lowest_allowed": MIN_COVERED,
             "not_in_the_daily_table": share_table(shares["unlisted"]), "highest_allowed": minute_bars.MAX_UNLISTED,
             "evening" if evening else "range": said, **({"quarantine_access": access} if access else {})}
    build_manifest_for_frame(dataset_name="minute_statistics", vendor=about["source"], frame=rows, output_paths=[target], start_date=f"{days[0].date()}",
                             end_date=f"{days[-1].date()}", symbols=sorted(rows["symbol"].unique()), extra=extra).write(out / "intraday_manifest.json")
    print(f"{len(rows)} rows of {rows['symbol'].nunique()} stocks -> {target}\n{json.dumps(said)}")
    return 0 if (said["score"] if evening else not said["missing"]) else 4


def drawn(data: Path) -> tuple[pd.DatetimeIndex, list[str]]:
    """The sessions and the stocks of the one comparison of the collection with the second source, drawn by the words of the text."""
    rng = np.random.default_rng(DRAW_SEED)
    months = sorted(str(one) for one in rng.choice([str(month) for month in pd.period_range(*DRAW_MONTHS, freq="M")], DRAWN_MONTHS, replace=False))
    calendar = pd.read_parquet(data / "u0/pit/trading_calendar.parquet", columns=["trade_date", "is_open"]).query("is_open")["trade_date"]
    sessions = pd.DatetimeIndex(calendar).sort_values().unique().as_unit("ns")
    days = sessions[sessions.strftime("%Y-%m").isin(months)]
    first = f"{days[0].date()}"
    rows = universe_rows(data, first, first)
    stocks = sorted(str(one) for one in rng.choice(sorted(rows.loc[rows["inside"], "symbol"]), DRAWN_STOCKS, replace=False))
    if (found := hashlib.sha256("\n".join(stocks).encode()).hexdigest()) != DRAW_SHA256:
        raise SystemExit(f"the draw gives another list than the text says: sha256 {found}")
    return days, stocks


class _Remote(io.RawIOBase):
    """A file of the second collection's pinned version, read by byte ranges; the bytes are counted."""

    def __init__(self, path: str, size: int):
        self.url, self.size, self.at, self.loaded = f"{HOST}/datasets/{SECOND}/resolve/{SECOND_REVISION}/{path}", size, 0, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = {0: 0, 1: self.at, 2: self.size}[whence] + offset
        return self.at

    def read(self, count: int = -1) -> bytes:
        count = self.size - self.at if count is None or count < 0 else min(count, self.size - self.at)
        if count <= 0:
            return b""
        for attempt in range(4):
            try:
                with _open(self.url, 60, Range=f"bytes={self.at}-{self.at + count - 1}") as answer:
                    if answer.status != 206:
                        raise SystemExit("the host does not serve parts of a file")
                    found = answer.read()
                if len(found) != count:
                    raise OSError("a short answer")
                break
            except OSError as error:             # urllib's errors among them
                if getattr(error, "code", None) in (401, 403, 429) or attempt == 3:
                    raise SystemExit(f"{self.url}: {error}; stopped") from error
                time.sleep(3 * (attempt + 1))
        self.at, self.loaded = self.at + count, self.loaded + count
        return found


def fetch_drawn(data: Path, raw: Path) -> int:
    """The drawn stocks' drawn months of the second collection, one file a stock; goes on where it stopped. The collection is kept
    stock by stock over all years, so only the row groups that reach the months are asked for."""
    days, stocks = drawn(data)
    months = [(one[0].date(), one[-1].date()) for _, one in days.to_series().groupby(days.to_period("M"))]
    names, files = {f"{symbol[-2:]}{symbol[:6]}": symbol for symbol in stocks}, []
    for exchange in EXCHANGES:
        with _open(f"{HOST}/api/datasets/{SECOND}/tree/{SECOND_REVISION}/data/1m/history/{exchange}?limit=1000") as answer:
            files += [(row["path"], row["size"]) for row in json.load(answer)]

    def footer(file: tuple[str, int]):
        remote = _Remote(*file)
        return file, pq.read_metadata(remote), remote.loaded
    wanted, cost, loaded = collections.defaultdict(list), 0, 0
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for file, held, got in pool.map(footer, files):
            loaded += got
            place = {held.schema.column(n).name: n for n in range(held.num_columns)}
            for group in range(held.num_row_groups):
                row = held.row_group(group)
                who, when = row.column(place["symbol"]).statistics, row.column(place["date"]).statistics
                if who.min != who.max:
                    raise SystemExit(f"{file[0]}: row group {group} holds more than one stock")
                if who.min in names and any(when.max >= first and when.min <= last for first, last in months):
                    wanted[names[who.min]].append((file, held, group))
                    cost += sum(row.column(place[name]).total_compressed_size for name in SECOND_COLUMNS)
    free = shutil.disk_usage(data).free
    print(f"{len(stocks)} stocks, {len(wanted)} of them in the second source, {len(days)} sessions; {cost / 1e9:.2f} GB to load, {free / 1e9:.1f} GB free", flush=True)
    if free - cost < LEFT_FREE:
        raise SystemExit(f"the disk would not keep {LEFT_FREE / 1e9:.0f} GB free; nothing is loaded")

    def one(symbol: str) -> tuple[str, int]:
        target, got, parts = raw / symbol[-2:] / f"{symbol[:6]}.parquet", 0, []
        if target.exists():
            return symbol, 0
        for file, held, group in wanted[symbol]:
            remote = _Remote(*file)
            table = pq.ParquetFile(pa.PythonFile(remote, mode="r"), metadata=held, pre_buffer=True).read_row_groups([group], columns=SECOND_COLUMNS, use_threads=False)
            parts.append(table.filter(pc.is_in(table["date"], value_set=pa.array(list(days.date), type=table.schema.field("date").type))))
            got += remote.loaded
        if not sum(map(len, parts)):             # no trade in these months
            return symbol, got
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(parts), target.with_suffix(".part"), row_group_size=1 << 20)
        target.with_suffix(".part").replace(target)
        return symbol, got
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for done, (_, got) in enumerate(pool.map(one, sorted(wanted)), 1):
            loaded += got
            if done % 100 == 0:
                print(f"{done} of {len(wanted)}, {loaded / 1e6:.0f} MB", flush=True)
    written = {f"{symbol[-2:]}/{symbol[:6]}.parquet": {"sha256": hash_file(raw / symbol[-2:] / f"{symbol[:6]}.parquet")} for symbol in sorted(wanted)
               if (raw / symbol[-2:] / f"{symbol[:6]}.parquet").exists()}
    with (raw / "manifest.json").open("x") as file:
        json.dump({"source": f"{HOST}/datasets/{SECOND}", "revision": SECOND_REVISION, "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "license": "not declared by the publisher: private research only, no redistribution", "providers": "not named by the publisher",
                   "draw": {"seed": DRAW_SEED, "sessions": [f"{day.date()}" for day in days], "stocks": stocks, "sha256": DRAW_SHA256},
                   "stocks_the_source_lacks": [symbol for symbol in stocks if f"{symbol[-2:]}/{symbol[:6]}.parquet" not in written], "bytes_loaded": loaded,
                   "note": "byte ranges of the pinned files over TLS: the sha256 of a whole file cannot be checked", "files": written}, file, indent=1)
    print(f"{len(wanted)} stocks, {loaded / 1e6:.0f} MB loaded -> {raw}")
    return 0


def compare_sources(one: tuple[str, list[Path]], other: tuple[str, list[Path]], daily_paths: list[Path], days: pd.DatetimeIndex, report: Path,
                    workers: int, stocks: list[str] | None, access: dict | None) -> int:
    """The two sources on the stock-days that both accepted; only counts and differences are written.

    ``comovement`` is measured in each source against the average of the stocks that both accepted that day, so that it compares
    prices and arithmetic and not which stocks a source holds (ALPHA_C37 section 12, supplement 2, point 4)."""
    daily = daily_table(daily_paths, days)
    if stocks:
        daily = daily[daily["symbol"].isin(stocks)].reset_index(drop=True)
    tables = {name: judged(read_source(*source, days, workers, set(stocks) if stocks else None)[0], daily) for name, source in (("one", one), ("other", other))}
    shares = {name: minute_bars.covered(table, daily, days) for name, (table, _) in tables.items()}
    found, apart, lone = minute_bars.difference(*minute_bars.among_shared(tables["one"], tables["other"]))
    shared = apart.groupby("trade_date").size().reindex(days, fill_value=0)
    names = list(minute_bars.STATISTICS)
    each = apart.melt(["symbol", "trade_date"], names, "statistic", "spreads").join(lone.melt(["symbol", "trade_date"], names, "statistic", "lone")["lone"])
    each = each[each["spreads"].gt(0) | each["lone"]].sort_values("spreads", ascending=False, kind="stable")
    each = each.drop_duplicates(["symbol", "trade_date", "lone"])                   # of a stock-day its farthest statistic
    farthest = pd.concat([each[~each["lone"]].head(LATEST), each[each["lone"]].head(LATEST)])
    minutes = {name: {symbol: bars for symbol, bars, _ in bars_of(*source, set(farthest["symbol"]), days)} for name, source in (("one", one), ("other", other))}
    causes = {False: [], True: []}
    for row in farthest.itertuples():
        a, b = (minutes[name][row.symbol].pipe(lambda bars: bars[bars["timestamp"].dt.normalize().eq(row.trade_date)]) for name in ("one", "other"))
        causes[row.lone].append({"statistic": row.statistic, "symbol": row.symbol, "trade_date": f"{row.trade_date.date()}",
                                 **({} if row.lone else {"spreads": float(row.spreads)}), **minute_bars.minute_difference(a, b)})
    coverage = {name: {"source": source, "counts": source in COVER_COUNTS, "passed": bool(minute_bars.sessions_held(share, MIN_COVERED).all()), "accepted": share_table(share["accepted"]),
                       "not in the daily table": share_table(share["unlisted"])}
                for (name, share), source in zip(shares.items(), (one[0], other[0]))}
    statuses = {name: table["quality_status"].value_counts().to_dict() for name, (table, _) in tables.items()}
    beyond = {name: int((apart[name] > 1e-3).sum()) for name in names}
    hold = all(each["passed"] for each in [*(each for each in coverage.values() if each["counts"]), *found.values()]) and bool(shared.ge(minute_bars.MIN_SHARED).all())
    said = {"passed": None if hold else False, "numbers hold": hold, "drawn": {"stocks": len(stocks), "sha256": hashlib.sha256("\n".join(stocks).encode()).hexdigest()} if stocks else None,      # None: nobody has read the differences yet
            "sources": {"one": [one[0], *map(str, one[1])], "other": [other[0], *map(str, other[1])]}, "days": [f"{day.date()}" for day in days],
            "daily": {str(path): hash_file(path) for path in daily_paths}, "stocks compared": int(apart["symbol"].nunique()), "stock-days compared": len(apart),
            "rule": {"share within": minute_bars.MIN_WITHIN, "rank correlation of a day": minute_bars.MIN_RANK, "covered": MIN_COVERED,
                     "other limits": {name: {"share within": least, "rank correlation of a day": rank} for name, (least, rank) in minute_bars.OTHER_LIMITS.items()},
                     "not in the daily table": minute_bars.MAX_UNLISTED, "missing on both sides": minute_bars.MAX_MISSING, "stocks a day": minute_bars.MIN_SHARED},
            "stocks a day that both accepted": {f"{day.date()}": int(count) for day, count in shared.items()},
            "covered": coverage, "rows by status": statuses, "statistics": found, "statistics that fail": [name for name in names if not found[name]["passed"]],
            "stock-days farther than a thousandth of the spread": beyond, "farthest": causes[False],
            "one side only": causes[True],
            **({"quarantine_access": access} if access else {})}
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x") as file:
        json.dump(said, file, indent=1, ensure_ascii=False)
    for name, each in found.items():
        print(f"{'PASS' if each['passed'] else 'FAIL'} {name:24s} within {each['within']:.5f}, within 1 % {each['within 1 %']:.5f}, median {each['median relative']:.2g}, "
              f"largest {each['largest relative']:.3g} ({each['largest in spreads']:.3g} spreads), ranks {each['lowest rank correlation of a day']}")
    print(json.dumps({name: said[name] for name in ("passed", "numbers hold", "stock-days compared", "covered", "rows by status", "statistics that fail")}))
    return 4                                     # passed only when ``sign_comparison`` has the causes


def sign_comparison(report: Path, causes: Path) -> int:
    """The verdict of a comparison whose numbers hold, once somebody has written down why its largest differences are there."""
    said, given = json.loads(report.read_text()), json.loads(causes.read_text())
    if said["passed"] is not None:
        raise SystemExit(f"{report}: the numbers do not hold; no cause changes that")
    if given["report_sha256"] != hash_file(report):
        raise SystemExit(f"{causes} is about another report")
    wanted = [(one["statistic"], one["symbol"], one["trade_date"]) for one in [*said["farthest"], *said["one side only"]]]
    causes_of = {(one["statistic"], one["symbol"], one["trade_date"]): one for one in given["differences"]}
    if set(causes_of) != set(wanted) or len(given["differences"]) != len(wanted):
        raise SystemExit(f"{causes}: one entry is needed for each of the {len(wanted)} differences, and no other")
    if empty := [key for key, one in causes_of.items() if not str(one.get("cause") or "").strip() or type(one.get("explained")) is not bool]:
        raise SystemExit(f"{causes}: no cause, or no 'explained', for {empty[0]}")
    passed = all(one["explained"] for one in causes_of.values())
    with report.with_name(f"{report.stem}.verdict.json").open("x") as file:
        json.dump({"passed": passed, **given}, file, indent=1, ensure_ascii=False)
    print("PASS" if passed else "FAIL", f"{len(wanted)} differences read")
    return 0 if passed else 4


def check(data: Path, out: Path, start: str, end: str) -> int:
    """Whether hardly a traded stock-day of the panel lacks a usable row, in no year and not among stocks delisted later."""
    rows = pd.read_parquet(out / "intraday.parquet", columns=["symbol", "trade_date", "amount", "quality_status"])
    panel = panel_rows(data, start, end, ["symbol", "trade_date", "volume", "amount", "amount_measured"]).query("volume > 0")
    both = panel.merge(rows[rows["quality_status"].eq("OK")], on=["symbol", "trade_date"], how="left", suffixes=("", "_minutes"))
    both = both.assign(covered=both["quality_status"].notna(), year=both["trade_date"].dt.year, exchange=both["symbol"].str[-2:])
    covered = both.groupby(["exchange", "year"])["covered"].mean().unstack()
    master = pd.read_parquet(data / "u0/security_master.parquet", columns=["symbol", "delisting_date"])
    gone = both[both["symbol"].isin(master.loc[master["delisting_date"].notna(), "symbol"])]
    delisted = {name: {"names": int(part["symbol"].nunique()), "covered": round(float(part["covered"].mean()), 4)}
                for name, (first, last) in PERIODS.items() if len(part := gone[gone["year"].between(first, last)])}
    known = both[both["covered"] & both["amount_measured"].eq(True)]
    same = (known["amount_minutes"] / known["amount"] - 1).abs().le(0.01).mean()
    gates = {"covered in every year": {"passed": bool((covered >= MIN_COVERED).all(axis=None)), **{x: covered.loc[x].round(4).to_dict() for x in covered.index}},
             "delisted stocks covered": {"passed": all(d["covered"] >= MIN_COVERED and d["names"] >= MIN_DELISTED_NAMES for d in delisted.values())
                                         and len(delisted) == len(PERIODS), **delisted},
             "same turnover as the panel": {"passed": bool(same >= MIN_SAME_TURNOVER), "share": round(float(same), 5), "rows": len(known)}}
    passed = all(gate["passed"] for gate in gates.values())
    (out / "checks.json").write_text(json.dumps({"passed": passed, "tables": {"minute bars": hash_file(out / "intraday.parquet")},
                                                 "panels": panel_hashes(data), "gates": gates}, indent=1))
    for name, gate in gates.items():
        print("PASS " if gate["passed"] else "FAIL ", name, {k: v for k, v in gate.items() if k != "passed"})
    return 0 if passed else 4


def daily_rows(data: Path, raw: Path, start: str, end: str, more: tuple[str, ...] = ()) -> pd.DataFrame:
    """The daily table's rows of the range; refuses a quarantined one and a table that was not built from these minute files."""
    if hit := check_window(start, end):
        raise ValueError(violation_message(start, end, hit))
    path = data / MINUTES
    said = json.loads(path.with_name("intraday_manifest.json").read_text())["extra"]
    if said["file_sha256"] != hash_file(path) or said["raw_manifest_sha256"] != hash_file(raw / "manifest.json"):
        raise SystemExit(f"{path} is not the table its manifest describes, or was not built from the files of {raw}")
    return pq.read_table(path, columns=[*DAILY, *more], read_dictionary=TEXT, filters=[("trade_date", ">=", pd.Timestamp(start)),
                                                                                       ("trade_date", "<=", pd.Timestamp(end))]).to_pandas()


def with_panel_range(daily: pd.DataFrame, data: Path, start, end) -> pd.DataFrame:
    """The daily table's rows with the panel's low and high of the day, by which the range rule sets days aside."""
    panel = panel_rows(data, f"{pd.Timestamp(start):%Y-%m-%d}", f"{pd.Timestamp(end):%Y-%m-%d}", ["symbol", "trade_date", "low", "high"])
    panel = panel.assign(symbol=pd.Categorical(panel["symbol"], categories=daily["symbol"].cat.categories)).dropna(subset=["symbol"])
    return daily.merge(panel.rename(columns={"low": "panel_low", "high": "panel_high"}), on=["symbol", "trade_date"], how="left", validate="one_to_one")


def minutes_of(raw: Path, symbol: str, start, known: pd.Timestamp) -> pd.DataFrame:
    """One stock's minutes from the day ``start`` that were known at ``known``."""
    return pd.read_parquet(raw / symbol[-2:] / f"{symbol[:6]}.parquet", columns=HOUR_MINUTE,
                           filters=[("timestamp", ">=", pd.Timestamp(start)), ("timestamp", "<=", known)])


def one_hourly(job: tuple[str, pd.DataFrame], raw: Path, start, known: pd.Timestamp) -> pd.DataFrame:
    symbol, days = job
    found = minute_bars.hour_bars(minutes_of(raw, symbol, start, known)).set_index("trade_date")
    accepted = days["quality_status"].eq("OK").to_numpy()
    if not days.loc[accepted, "trade_date"].isin(found.index).all():
        raise ValueError(f"{symbol}: an accepted day without a trade in the minutes of {raw}")
    if days.loc[accepted, ["panel_low", "panel_high"]].isna().any(axis=None):
        raise ValueError(f"{symbol}: an accepted day without a low and a high in the panel")
    found = found.reindex(days["trade_date"])[list(minute_bars.HOURLY)]
    aside = accepted & minute_bars.outside_range(found, days["panel_low"].to_numpy(), days["panel_high"].to_numpy())
    values = found.to_numpy(copy=True)
    values[~accepted | aside] = np.nan           # the panel's price never takes the place of one
    rows = days[DAILY].astype(dict.fromkeys(TEXT, str)).reset_index(drop=True)
    rows.loc[aside, "quality_status"] = SET_ASIDE
    return pd.concat([rows, pd.DataFrame(values, columns=list(minute_bars.HOURLY))], axis=1)[SCHEMA.names]


def write_hourly(raw: Path, daily: pd.DataFrame, target: Path, start, end, workers: int) -> None:
    """The hourly rows of ``daily``'s stock-days from the minutes known at 22:00 of ``end``, sorted by stock and day."""
    jobs = sorted(((str(symbol), days.sort_values("trade_date")) for symbol, days in daily.groupby("symbol", observed=True)), key=lambda job: job[0])
    one = partial(one_hourly, raw=raw, start=start, known=pd.Timestamp(end) + pd.Timedelta(hours=22))
    part, held = target.with_suffix(f".{os.getpid()}.part"), []
    with concurrent.futures.ProcessPoolExecutor(workers) as pool, pq.ParquetWriter(part, SCHEMA) as writer:
        for number, frame in enumerate(pool.map(one, jobs), 1):
            held.append(frame)
            if number % STOCKS_PER_GROUP == 0 or number == len(jobs):
                writer.write_table(pa.Table.from_pandas(pd.concat(held, ignore_index=True), schema=SCHEMA, preserve_index=False))
                held = []
    part.replace(target)


def set_aside_days(table: Path) -> pd.DataFrame:
    days = pq.read_table(table, columns=["symbol", "trade_date"], filters=[("quality_status", "=", SET_ASIDE)]).to_pandas()
    return days.sort_values(["trade_date", "symbol"], ignore_index=True)


def build_hourly(raw: Path, data: Path, out: Path, start: str, end: str, workers: int) -> int:
    if out.exists():
        raise SystemExit(f"{out} exists, and a table is never written over. If a stopped build left it (a .part file and no "
                         f"hourly.parquet), delete {out} and start again; otherwise give another --out")
    daily = with_panel_range(daily_rows(data, raw, start, end), data, start, end)
    out.mkdir(parents=True)
    table = out / "hourly.parquet"
    write_hourly(raw, daily, table, start, end, workers)
    set_aside_days(table).to_csv(out / ASIDE_FILE, index=False, date_format="%Y-%m-%d")
    status = pq.read_table(table, columns=["quality_status"]).column("quality_status").to_pandas().value_counts().to_dict()
    print(f"{len(daily)} rows of {daily['symbol'].nunique()} stocks -> {table}\n{status}")
    return 0


def add_up(job: tuple[int, pd.DataFrame, dict], raw: Path, table: Path, start: str, known: pd.Timestamp) -> collections.Counter:
    """Gate 1 for the stocks of one row group, whose days are recomputed from the minutes by grouping them. Each file of
    minutes is compared with the sha256 that the raw manifest gives for it."""
    group, daily, hashes = job
    found = collections.Counter()
    for symbol, mine in pq.ParquetFile(table).read_row_group(group).to_pandas().groupby("symbol"):
        found["raw files hashed"] += 1
        found["raw files that are not the raw manifest's"] += int(hash_file(raw / symbol[-2:] / f"{symbol[:6]}.parquet") != hashes.get(symbol))
        bars = minutes_of(raw, symbol, start, known).sort_values("timestamp", kind="stable")
        bars = bars.assign(day=bars["timestamp"].dt.normalize())
        total, trades = bars.groupby("day")[["volume", "turnover"]].sum(), bars[bars["volume"] > 0].groupby("day")
        minutes = pd.DataFrame({"open": trades.head(1).set_index("day")["open"], "close": trades.tail(1).set_index("day")["close"],
                                "high": trades["high"].max(), "low": trades["low"].min()})
        days, mine = daily[daily["symbol"].eq(symbol)].set_index("trade_date"), mine.set_index("trade_date")
        found["rows"] += len(mine)
        found["rows twice"] += int(mine.index.duplicated().sum())
        found["days of the daily table without a row"] += len(days.index.difference(mine.index))
        found["rows without a day in the daily table"] += len(mine.index.difference(days.index))
        found["days with a trade in the minutes and without a row"] += len(total.index[total["volume"] > 0].difference(mine.index))
        mine = mine[~mine.index.duplicated()]
        both = mine.index.intersection(days.index)
        mine, days = mine.loc[both], days.loc[both]
        aside = (mine["quality_status"].eq(SET_ASIDE) & days["quality_status"].eq("OK")).to_numpy()
        differs = mine[DAILY[2:]].astype(str) != days[DAILY[2:]].astype(str)
        differs.loc[aside, "quality_status"] = False
        found["status or provenance not the daily table's"] += int(differs.any(axis=1).sum())
        found["days set aside"] += int(aside.sum())
        found["values that are infinite"] += int(np.isinf(mine[list(minute_bars.HOURLY)].to_numpy()).sum())
        accepted = mine["quality_status"].eq("OK").to_numpy()
        found["days not accepted"] += int((~accepted).sum())
        found["days not accepted with a value"] += int(mine.loc[~accepted, list(minute_bars.HOURLY)].notna().any(axis=1).sum())
        mine, days = mine[accepted], days[accepted]
        found["accepted days"] += len(mine)
        o, h, low, c, v, a = (mine[[f"h{k}_{name}" for k in (1, 2, 3, 4)]].to_numpy() for name in minute_bars.BAR)
        minutes, total, every = minutes.reindex(mine.index), total.reindex(mine.index), np.arange(len(mine))
        for name, value, wanted, tolerance in (
                ("volume not the minutes'", v.sum(1), total["volume"], 0.0), ("amount not the minutes'", a.sum(1), total["turnover"], SUM_TOL),
                ("volume not the daily table's", v.sum(1), days["volume"], SUM_TOL), ("amount not the daily table's", a.sum(1), days["amount"], SUM_TOL),
                ("first open not the minutes'", o[every, np.isfinite(o).argmax(1)], minutes["open"], PRICE_TOL),
                ("last close not the minutes'", c[every, 3 - np.isfinite(c[:, ::-1]).argmax(1)], minutes["close"], PRICE_TOL),
                ("highest price not the minutes'", np.fmax.reduce(h, axis=1), minutes["high"], PRICE_TOL),
                ("lowest price not the minutes'", np.fmin.reduce(low, axis=1), minutes["low"], PRICE_TOL)):
            found[name] += int((~np.isclose(value, wanted.to_numpy(dtype=float), rtol=tolerance, atol=0.0)).sum())
        found["bars"] += v.size
        found["bars without a trade"] += int((v == 0).sum())
        found["bars whose prices are there without a trade, or missing with one"] += int(((np.stack([o, h, low, c]) > 0) != (v > 0)).any(0).sum())
        found["bars without volume and with amount"] += int(((v == 0) & (a != 0)).sum())
        own = (np.fmin(o, c) < low) | (np.fmax(o, c) > h)
        found[OWN_RANGE] += int(own.sum())
        for year, number in zip(*np.unique(mine.index.year.to_numpy()[np.nonzero(own)[0]], return_counts=True)):
            found[OWN_RANGE, int(year)] += int(number)
    return found


#: counts of gate 1 that say how much was looked at, or what the source holds; every other one must be zero
COUNTED = ("rows", "accepted days", "days not accepted", "days set aside", "raw files hashed", "bars", "bars without a trade",
           OWN_RANGE)


def sum_gate(raw: Path, table: Path, daily: pd.DataFrame, start: str, end: str, workers: int) -> dict:
    groups = [pq.ParquetFile(table).read_row_group(i, columns=["symbol"]).column("symbol").unique().to_pylist()
              for i in range(pq.ParquetFile(table).num_row_groups)]
    files = json.loads((raw / "manifest.json").read_text())["files"]
    hashes = {f"{m[2]}.{m[1]}": entry.get("sha256") for name, entry in files.items() if (m := FILE.fullmatch(name))}
    jobs = [(i, daily[daily["symbol"].isin(names)], {name: hashes.get(name) for name in names}) for i, names in enumerate(groups)]
    one = partial(add_up, raw=raw, table=table, start=start, known=pd.Timestamp(end) + pd.Timedelta(hours=22))
    found = collections.Counter()
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        for counts in pool.map(one, jobs):
            found.update(counts)                 # keeps the counts that are zero
    held = [name for names in groups for name in names]
    found["stocks in two row groups"] = len(held) - len(set(held))
    found["days of the daily table without a row"] += int((~daily["symbol"].isin(held)).sum())
    out = {name: int(found[name]) for name in found if isinstance(name, str)}
    years = {str(name[1]): int(found[name]) for name in sorted(found.keys() - out.keys(), key=str)}
    return {"passed": out.get("accepted days", 0) > 0 and all(value == 0 for name, value in out.items() if name not in COUNTED), **out,
            f"{OWN_RANGE}, by year": years}


def bit_differences(one: pd.DataFrame, other: pd.DataFrame) -> dict:
    """Columns that are not equal bit for bit, with the number of cells."""
    one, other = (x.sort_values(["symbol", "trade_date"], ignore_index=True) for x in (one, other))
    if len(one) != len(other) or list(one.columns) != list(other.columns):
        return {"rows": [len(one), len(other)]}
    out = {}
    for name in one.columns:
        x, y = one[name].to_numpy(), other[name].to_numpy()
        differ = x.view(np.int64) != y.view(np.int64) if x.dtype == np.float64 == y.dtype else x != y
        if differ.any():
            out[name] = int(differ.sum())
    return out


def cut_gate(raw: Path, data: Path, daily: pd.DataFrame, table: Path, out: Path, start: str, end: str, workers: int) -> dict:
    """Gate 3: the sessions up to each cut day, rebuilt from the rows known by 22:00 of that day, are those of the table."""
    sessions, result = pd.DatetimeIndex(daily["trade_date"].unique()).sort_values(), {}
    for day in CUT_DAYS:
        cut = pd.Timestamp(day)
        if not pd.Timestamp(start) <= cut <= pd.Timestamp(end):
            result[day] = {"passed": False, "reason": "not in the built range"}
            continue
        window = sessions[sessions <= cut][-CUT_SESSIONS:]
        known = daily[daily["trade_date"].ge(window[0]) & daily["available_at"].le(cut + pd.Timedelta(hours=22))]
        path = out / f"cut_{day}.parquet"
        write_hourly(raw, with_panel_range(known, data, window[0], cut), path, window[0], cut, workers)
        rebuilt = pd.read_parquet(path)
        differ = bit_differences(rebuilt, pd.read_parquet(table, filters=[("trade_date", ">=", window[0]), ("trade_date", "<=", cut)]))
        result[day] = {"passed": not differ and len(window) == CUT_SESSIONS, "sessions": len(window), "rows": len(rebuilt),
                       "differences": differ, "sha256": hash_file(path)}
    return {"passed": all(one["passed"] for one in result.values()), **result}


def universe_rows(data: Path, start: str, end: str) -> pd.DataFrame:
    """The panel's rows, and which of them are in the scoring universe: the rule of ``factors.fields.build``."""
    flags = ["is_st", "is_suspended", "buy_excluded"]
    panel = panel_rows(data, start, end, ["symbol", "trade_date", "low", "high", "close", "volume", *flags, "delisting_writeoff"])
    master = pd.read_parquet(data / "u0/security_master.parquet", columns=["symbol", "listing_date", "delisting_date"])
    master = master.drop_duplicates("symbol").set_index("symbol").reindex(panel["symbol"])
    days = pd.read_parquet(data / "u0/pit/trading_calendar.parquet", columns=["trade_date", "is_open"]).query("is_open")["trade_date"]
    calendar, listed = pd.DatetimeIndex(days).sort_values().unique(), pd.to_datetime(master["listing_date"]).to_numpy(dtype="datetime64[ns]")
    age = calendar.get_indexer(panel["trade_date"]) - calendar.searchsorted(listed)
    inside = panel["volume"].gt(0).to_numpy() & (age >= SEASONING) & ~np.isnat(listed)
    inside &= ~panel["delisting_writeoff"].fillna(False).astype(bool).to_numpy()
    for name in flags:                           # unknown is not "no"
        inside &= panel[name].astype(float).eq(0).to_numpy()
    return panel[["symbol", "trade_date", "low", "high", "close", "volume"]].assign(age=age, inside=inside, later=master["delisting_date"].notna().to_numpy())


def farthest(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Of accepted rows: each day's bar price farthest from its close, its bar with most of the volume, and the dates of
    the days whose whole volume is in one bar."""
    c, v = (rows[[f"h{k}_{name}" for k in (1, 2, 3, 4)]].to_numpy() for name in ("close", "volume"))
    close = c[np.arange(len(rows)), 3 - np.isfinite(c[:, ::-1]).argmax(1)]
    names = np.array([f"h{k}_{name}" for k in (1, 2, 3, 4) for name in ("open", "high", "low", "close")])
    prices = rows[list(names)].to_numpy()
    ratio = prices / close[:, None] - 1
    most, share = np.nan_to_num(np.abs(ratio), nan=-1.0).argmax(1), v / v.sum(1, keepdims=True)
    every, hour = np.arange(len(rows)), share.argmax(1)
    keys = rows[["symbol", "trade_date"]].reset_index(drop=True)
    price = keys.assign(column=names[most], value=prices[every, most], day_close=close, ratio=ratio[every, most])
    volume = keys.assign(bar=hour + 1, share=share[every, hour], day_volume=v.sum(1))
    return price, volume, keys.loc[share[every, hour] == 1, "trade_date"]


def reason(raw: Path, row: dict, panel: pd.Series | None, bar: int, column: str | None) -> dict:
    """What the minutes of an extreme day say about it."""
    day = minutes_of(raw, row["symbol"], row["trade_date"], row["trade_date"] + pd.Timedelta(hours=22)).sort_values("timestamp", kind="stable")
    place, traded = minute_bars.place(day["timestamp"].to_numpy())[1], day["volume"].to_numpy() > 0
    first, stop = minute_bars.HOURS[bar - 1]
    mine = day[traded & (place >= first) & (place < stop)]
    said = {**row, "trade_date": f"{row['trade_date']:%Y-%m-%d}", "minutes with a trade": int(traded.sum()), "of them in the bar": len(mine)}
    if panel is not None:
        said |= {"panel low": float(panel["low"]), "panel high": float(panel["high"]), "sessions since listing": int(panel["age"])}
    if not len(mine):                            # only a faulty table has a value here
        return said | {"reason": "the table holds a value of a bar in which no minute traded"}
    if column is None:
        largest = mine.loc[mine["volume"].idxmax()]
        said |= {"largest minute": f"{largest['timestamp']:%H:%M}", "its share of the day": float(largest["volume"] / day["volume"].sum())}
        said["reason"] = ("the only hour with a trade" if len(mine) == traded.sum() else
                          "one minute holds half of the day or more" if said["its share of the day"] >= 0.5 else "trading is crowded into this hour")
        return said
    name = column.split("_")[1]
    at = mine.iloc[0] if name == "open" else mine.iloc[-1] if name == "close" else mine.loc[mine[name].idxmax() if name == "high" else mine[name].idxmin()]
    said |= {"minute": f"{at['timestamp']:%H:%M}", "shares in that minute": int(at["volume"])}
    inside = panel is not None and panel["low"] - minute_bars.TICK <= row["value"] <= panel["high"] + minute_bars.TICK
    said["reason"] = ("a price of the day: inside the panel's low and high" if inside else
                      "outside the panel's low and high, or no panel row: this minute price is not confirmed")
    return said


def short_of_the_panel(gaps: pd.DataFrame) -> dict:
    """By exchange and year: on what share of the accepted days the minutes' highest price is below the daily panel's by
    more than a tick, or their lowest above it, and by how much of the close. It describes the source; it is not a gate."""
    out = {}
    for (shenzhen, year), part in gaps.groupby(["shenzhen", "year"]):
        one = {"accepted days": len(part)}
        for side in ("highest", "lowest"):
            hit = part[side].dropna()
            one[side] = {"days": len(hit), "share": round(len(hit) / len(part), 4),
                         "median bp": round(float(hit.median()), 1) if len(hit) else None, "largest bp": round(float(hit.max()), 1) if len(hit) else None}
        out[f"{'SZ' if shenzhen else 'SH'} {year}"] = one
    return out


def required_years(end: str) -> range:
    """The years that gate 5 must find covered."""
    return range(2016, pd.Timestamp(end).year + 1)


def panel_gates(raw: Path, data: Path, table: Path, start: str, end: str) -> tuple[dict, dict, dict, dict]:
    """Gate 4, the most extreme values with what the minutes say; gate 5, the coverage of the scoring universe; gate 6,
    what no row may be; and how the highest and lowest prices of the minutes stand against the daily panel's."""
    panel = universe_rows(data, start, end)
    wanted = panel[panel["inside"] & panel["trade_date"].dt.year.ge(2016)]
    years = [wanted["trade_date"].dt.year, wanted["later"]]
    total, covered = wanted.groupby(years).size(), collections.Counter()
    gaps, price, volume, whole = [], None, None, collections.Counter()
    wrong, aside = collections.Counter(), []
    held = pq.ParquetFile(table)
    for group in range(held.num_row_groups):
        rows = held.read_row_group(group).to_pandas()
        late = (rows["available_at"] < rows["trade_date"] + pd.Timedelta(hours=15)) | (rows["available_at"] > rows["trade_date"] + pd.Timedelta(hours=22))
        wrong["rows not available between the close and 22:00"] += int(late.sum())
        aside.append(rows.loc[rows["quality_status"].eq(SET_ASIDE), ["symbol", "trade_date"]])
        rows = rows[rows["quality_status"].eq("OK")]
        if not len(rows):
            continue
        same = panel[panel["symbol"].isin(rows["symbol"].unique())]
        hit = same[same["inside"] & same["trade_date"].dt.year.ge(2016)].merge(rows[["symbol", "trade_date"]], on=["symbol", "trade_date"])
        covered.update(hit.groupby([hit["trade_date"].dt.year, hit["later"]]).size().to_dict())
        both = rows.merge(same[same["volume"] > 0], on=["symbol", "trade_date"])
        high = np.fmax.reduce(both[[f"h{k}_high" for k in (1, 2, 3, 4)]].to_numpy(), axis=1)
        low = np.fmin.reduce(both[[f"h{k}_low" for k in (1, 2, 3, 4)]].to_numpy(), axis=1)
        prices = both[list(minute_bars.HOURLY_PRICES)].to_numpy()
        wrong["accepted days with a price more than one fen outside the panel's range"] += int(
            ((np.fmax.reduce(prices, axis=1) > both["high"] + minute_bars.RANGE_TOL) | (np.fmin.reduce(prices, axis=1) < both["low"] - minute_bars.RANGE_TOL)).sum())
        wrong["accepted days without a panel row"] += len(rows) - len(both)
        gaps.append(pd.DataFrame({
            "shenzhen": both["symbol"].str.endswith(".SZ"), "year": both["trade_date"].dt.year,
            "highest": np.where(both["high"] - high > minute_bars.TICK, (both["high"] - high) / both["close"] * 1e4, np.nan),
            "lowest": np.where(low - both["low"] > minute_bars.TICK, (low - both["low"]) / both["close"] * 1e4, np.nan)}))
        one, other, dates = farthest(rows)
        whole.update(f"{day:%Y-%m-%d}" for day in dates)
        price = pd.concat([price, one]).sort_values("ratio", key=np.abs, ascending=False, kind="stable").head(EXTREMES)
        volume = pd.concat([volume, other]).sort_values(["share", "day_volume"], ascending=False, kind="stable")
        volume = volume.drop_duplicates("trade_date").head(EXTREMES)     # a halt of the market puts every stock at 1
    listed = [part for part in (price, volume) if part is not None]
    rows_of = panel[panel["symbol"].isin(pd.concat(listed)["symbol"] if listed else [])].set_index(["symbol", "trade_date"])

    def look(row: dict, bar: int, column: str | None) -> dict:
        key = (row["symbol"], row["trade_date"])
        return reason(raw, row, rows_of.loc[key] if key in rows_of.index else None, bar, column)
    price, volume = ([] if part is None else part.to_dict("records") for part in (price, volume))
    extremes = {"price of a bar to the day's close": [look(row, int(row["column"][1]), row["column"]) for row in price],
                "share of a bar in the day's volume, one stock a date": [look(row, int(row["bar"]), None) for row in volume],
                "stock-days with all volume in one bar": {"count": sum(whole.values()), "dates with most": dict(whole.most_common(10))}}
    against = {"by exchange and year": short_of_the_panel(pd.concat(gaps, ignore_index=True)) if gaps else {}}

    def share(chosen) -> dict:
        number, seen = int(total[chosen].sum()), sum(covered[key] for key in total[chosen].index)
        return {"rows": number, "covered": round(seen / number, 4) if number else None}
    by_year = {int(year): share(total.index.get_level_values(0) == year) for year in sorted(total.index.get_level_values(0).unique())}
    later = {year: share((total.index.get_level_values(0) == year) & total.index.get_level_values(1).to_numpy(dtype=bool)) for year in by_year}
    missing = [year for year in required_years(end) if year not in by_year]
    coverage = {"passed": not missing and all(by_year[year]["covered"] >= MIN_UNIVERSE for year in required_years(end)),
                "lowest allowed": MIN_UNIVERSE, "years without a row": missing, "by year": by_year, "stocks delisted later, by year": later,
                "stocks delisted later": share(total.index.get_level_values(1).to_numpy(dtype=bool))}
    aside = pd.concat(aside, ignore_index=True).sort_values(["trade_date", "symbol"], ignore_index=True)
    listed = pd.read_csv(table.with_name(ASIDE_FILE), parse_dates=["trade_date"])
    pairs = [set(zip(part["symbol"], part["trade_date"])) for part in (aside, listed)]
    wrong["set aside in the table and not in the list, or the reverse"] = len(pairs[0] ^ pairs[1]) + abs(len(listed) - len(aside))
    what = {"passed": all(value == 0 for value in wrong.values()), **{name: int(value) for name, value in wrong.items()},
            "days set aside": len(aside), "their dates with most": {f"{day:%Y-%m-%d}": int(n) for day, n in aside["trade_date"].value_counts().head(10).items()}}
    return extremes, coverage, what, against


@contextlib.contextmanager
def locked(out: Path):
    """One check or reading of a table at a time."""
    with (out / "check.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another check of {out} is running") from None
        yield


def check_hourly(raw: Path, data: Path, out: Path, start: str, end: str, workers: int) -> int:
    """What an earlier check said is put aside before anything is read."""
    if not ((out / "hourly.parquet").exists() and (out / ASIDE_FILE).exists()):
        raise SystemExit(f"{out} holds no table of this program (hourly.parquet and {ASIDE_FILE}); nothing is touched")
    with locked(out):
        for name in ("hourly_manifest.json", "gates.json", "checks.json", LIST_FILE):
            if (out / name).exists():            # a check that stops halfway leaves no verdict
                (out / name).replace(out / f"{Path(name).stem}.superseded_{time.time_ns()}.json")
        return run_gates(raw, data, out, start, end, workers)


def put(path: Path, text: str) -> None:
    """The file is either the old one or the new one, never a part."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(text, encoding="utf-8")
    part.replace(path)


def repeat_verdict(out: Path, said: dict) -> None:
    """The verdict of the reading in checks.json and, when the first three gates passed, in the manifest."""
    checks = json.loads((out / "checks.json").read_text())
    checks["gates"][GATE_FOUR], checks["passed"] = said["gates"][GATE_FOUR], said["passed"]
    put(out / "checks.json", json.dumps(checks, indent=1))
    path = out / "hourly_manifest.json"
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    four = said["gates"][GATE_FOUR]["passed"]
    manifest["warnings"] = [w for w in manifest["warnings"] if w != UNREAD] + ([] if four else [UNEXPLAINED])
    manifest["quality_status"] = manifest["extra"]["quality_status_once_read"] if said["passed"] else "failed"
    manifest["extra"]["gates"][GATE_FOUR], manifest["extra"]["checks_sha256"] = four, hash_file(out / "checks.json")
    put(path, json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


def sign_gates(out: Path, causes: Path) -> int:
    """Gate 4, from one written cause for each extreme value of the lists of the last check, and the verdict of all gates."""
    if not ((out / "gates.json").exists() and (out / LIST_FILE).exists()):
        raise SystemExit(f"{out} holds no check of this program (gates.json and {LIST_FILE}); nothing is touched")
    with locked(out):
        said = json.loads((out / "gates.json").read_text())
        four = said["gates"][GATE_FOUR]
        if four["passed"] is not None:
            raise SystemExit(f"gate 4 of {out} has been read; a new reading needs a new check")
        table, listed = hash_file(out / said["table"]["file"]), hash_file(out / LIST_FILE)
        if table != said["table"]["sha256"] or listed != four["list"]["sha256"]:
            raise SystemExit(f"the table or the list of {out} is not the one that gates.json names")
        read = json.loads(causes.read_text(encoding="utf-8"))
        if read.get("table_sha256") != table or read.get("extremes_sha256") != listed:
            raise SystemExit("the causes were written for another table or another list of extreme values")
        lists = json.loads((out / LIST_FILE).read_text())
        wanted = collections.Counter((kind, row["symbol"], row["trade_date"]) for kind, name in LISTS.items() for row in lists[name])
        given = collections.Counter((x.get("list"), x.get("symbol"), x.get("trade_date")) for x in read["values"])
        if wanted != given:
            raise SystemExit(f"one cause for each value: missing {sorted(wanted - given)[:5]}, not in the lists {sorted(given - wanted, key=str)[:5]}")
        if unread := [(x["list"], x["symbol"], x["trade_date"]) for x in read["values"]
                      if not str(x.get("cause") or "").strip() or not isinstance(x.get("explained"), bool)]:
            raise SystemExit(f"a cause and explained true or false are wanted for {unread[:5]}")
        unexplained = [x for x in read["values"] if not x["explained"]]
        said["gates"][GATE_FOUR] = {**{name: value for name, value in four.items() if name != "note"}, "passed": bool(wanted) and not unexplained,
                                    "values_read": sum(given.values()), "unexplained": unexplained, "causes": read["values"],
                                    "causes_sha256": hash_file(causes)}
        said["passed"] = all(gate["passed"] is True for gate in said["gates"].values())
        put(out / "gates.json", json.dumps(said, indent=1))      # first: the others never say more than the file that decides
        repeat_verdict(out, said)
    print("gates.json", "passed" if said["passed"] else "FAILED", {name[0]: gate["passed"] for name, gate in said["gates"].items()})
    return 0 if said["passed"] else 4


def run_gates(raw: Path, data: Path, out: Path, start: str, end: str, workers: int) -> int:
    import u0_hourly_second                       # the second program: it imports nothing of this one

    table = out / "hourly.parquet"
    digest = hash_file(table)                     # of the table that the gates read, taken before the first of them
    daily = daily_rows(data, raw, start, end, more=("volume", "amount"))
    gates = {"1 the bars add up to the minutes": sum_gate(raw, table, daily, start, end, workers),
             "2 a second program": u0_hourly_second.compare(raw, table, data / MINUTES, data / "u0/security_master.parquet", start, end,
                                                            {day: data / path for day, path in PANELS.items()}),
             "3 cut days": cut_gate(raw, data, daily[DAILY], table, out, start, end, workers)}
    del daily
    extremes, coverage, what, against = panel_gates(raw, data, table, start, end)
    if hash_file(table) != digest:
        raise SystemExit(f"{table} changed while the gates ran: no verdict is written")
    listed = out / LIST_FILE
    listed.write_text(json.dumps({name: extremes[name] for name in LISTS.values()}, indent=1, default=str))
    gates |= {GATE_FOUR: {"passed": None, "note": "listed with what the minutes say; the command gates takes what a reader found",
                          "list": {"file": listed.name, "sha256": hash_file(listed)}, **extremes},
              "5 coverage of the scoring universe": coverage,
              "6 no accepted day leaves the panel's range, no row is late": what}
    built = all(gate["passed"] for name, gate in gates.items() if name[0] in "123")
    passed = all(gate["passed"] for name, gate in gates.items() if name[0] in "12356")
    said = {"passed": False, "all gates but the one that is read": passed, "tables": {"hourly bars": digest}, "panels": panel_hashes(data),
            "gates": gates, "minutes against the daily panel": against}
    (out / "checks.json").write_text(json.dumps(said, indent=1, default=str))
    (out / "gates.json").write_text(json.dumps({"passed": False, "table": {"file": table.name, "sha256": digest}, "gates": gates}, indent=1, default=str))
    for name, gate in gates.items():
        print({True: "PASS", False: "FAIL", None: "READ"}[gate["passed"]], name)
    if built:
        write_hourly_manifest(raw, data, table, out / "hourly_manifest.json", start, end, said)
    return 0 if passed else 4


def write_hourly_manifest(raw: Path, data: Path, table: Path, target: Path, start: str, end: str, checks: dict) -> None:
    held = json.loads((raw / "manifest.json").read_text())
    keys = pq.read_table(table, columns=["symbol", "trade_date", "available_at", "quality_status"], read_dictionary=["symbol", "quality_status"]).to_pandas()
    early = keys["available_at"] < keys["trade_date"] + pd.Timedelta(hours=15)
    late = keys["available_at"] > keys["trade_date"] + pd.Timedelta(hours=22)
    gates, daily = checks["gates"], hash_file(data / MINUTES)
    second = gates["2 a second program"]
    warnings = [] if gates["5 coverage of the scoring universe"]["passed"] else ["coverage_of_the_scoring_universe_too_low"]
    aside = gates["6 no accepted day leaves the panel's range, no row is late"]["days set aside"]
    reason = "an open, high, low or close of an hourly bar more than one fen outside the daily panel's low and high (unadjusted); all values missing"
    if aside:
        warnings.append(f"days_set_aside {SET_ASIDE}: {aside} stock-days with {reason}; listed in {ASIDE_FILE}")
    one = gates["1 the bars add up to the minutes"]
    own = {"bars": one.get(OWN_RANGE, 0), "by_year": one[f"{OWN_RANGE}, by year"]}
    if own["bars"]:
        warnings.append(f"{OWN_RANGE.replace(' ', '_')}: {own['bars']} accepted bars, by year {own['by_year']}; the minute file holds them so")
    for key, one in checks["minutes against the daily panel"]["by exchange and year"].items():
        high, low = one["highest"], one["lowest"]
        if high["days"] or low["days"]:
            warnings.append(f"minute_prices_short_of_the_daily_panel {key}, {one['accepted days']} accepted days: " + "; ".join(
                f"{side} on {x['share']:.2%} ({x['days']} days, median {x['median bp']} bp of the close, largest {x['largest bp']} bp)"
                for side, x in (("highest", high), ("lowest", low))))
    manifest = build_manifest_for_frame(
        dataset_name="hourly_bars", vendor=REPO, frame=keys, output_paths=[table], start_date=start, end_date=end,
        symbols=sorted(map(str, keys["symbol"].unique())), pit_violation_count=int((early | late).sum()),
        warnings=warnings,
        extra={"file_sha256": checks["tables"]["hourly bars"], "revision": REVISION, "license": held["license"], "providers": held["providers"],
               "rows_by_status": {str(k): int(v) for k, v in keys["quality_status"].value_counts().items() if v}, "raw_manifest_sha256": hash_file(raw / "manifest.json"),
               "daily_table_sha256": daily, "panels": checks["panels"],
               "second_program": {"stock_days": second["stock-days"], "seed": second["seed"], "drawing": second["drawing"]},
               "bars_outside_own_high_and_low": own,
               "set_aside": {"status": SET_ASIDE, "days": aside, "reason": reason, "file": ASIDE_FILE,
                             "sha256": hash_file(table.with_name(ASIDE_FILE))},
               "cut_days": "rebuilt from the minutes known by 22:00 of the day; which stock-days were accepted is taken from the daily "
                           f"table (sha256 {daily}) and not rebuilt here",
               "gates": {name: gate["passed"] for name, gate in gates.items()}, "checks_sha256": hash_file(target.with_name("checks.json")),
               "cut_sha256": {day: gates["3 cut days"][day]["sha256"] for day in CUT_DAYS}})
    manifest.column_count = len(SCHEMA.names)    # the frame above holds the keys only
    manifest.extra["quality_status_once_read"] = manifest.quality_status
    manifest.quality_status = "unknown" if checks["all gates but the one that is read"] else "failed"
    manifest.warnings = (*manifest.warnings, UNREAD)
    manifest.write(target)


def capture(data: Path, out: Path, client: HttpClient) -> int:
    """Tencent's answer for every stock of the last five published sessions, saved as given, and how many of their
    traded days it repeats. A session in the answers without a published close is named as not compared. Run again, it
    asks only for the stocks without an answer."""
    days = sorted((data / "u0/eod_snapshots/published").glob("*/daily_bars.parquet"))[-5:]
    daily = pd.concat([pd.read_parquet(path, columns=["symbol", "trade_date", "low", "high", "close", "volume", "amount"]) for path in days])
    daily, rows, failed, in_a_row = daily[daily["symbol"].str.fullmatch(A_SHARE) & daily["volume"].gt(0)], [], [], 0
    for name in sorted(daily["symbol"].unique()):
        path, code = out / name[-2:] / f"{name[:6]}.json.gz", name[-2:].lower() + name[:6]
        if not path.exists():
            answer = client.get_json(LIVE, params={"code": code})
            held = ((answer.payload or {}).get("data") or {}).get(code) or {}
            if not held.get("data"):
                print(name, answer.error or "no session in the answer", flush=True)
                failed, in_a_row = [*failed, name], in_a_row + 1
                if in_a_row == MAX_FAILURES:
                    break
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps({"retrieved_at": answer.retrieved_at, "source_endpoint": LIVE, **held}, ensure_ascii=False)
            path.with_suffix(".part").write_bytes(gzip.compress(text.encode(), mtime=0))
            path.with_suffix(".part").replace(path)
        in_a_row = 0
        bars = minute_bars.live_bars(json.loads(gzip.decompress(path.read_bytes()))["data"])
        if len(bars):
            rows.append(minute_bars.stock_days(bars)[0].assign(symbol=name))
    if failed:
        print(f"{len(failed)} stocks without an answer: run it again")
        return 1
    rows = pd.concat(rows, ignore_index=True)
    rows["quality_status"] = minute_bars.compare(rows, daily)
    held = daily.merge(rows[["symbol", "trade_date", "quality_status"]], how="left", on=["symbol", "trade_date"])
    covered = held["quality_status"].eq("OK").groupby(held["trade_date"]).mean()
    report = {"passed": bool((covered >= MIN_COVERED).all()), "covered": {f"{day:%Y-%m-%d}": round(share, 4) for day, share in covered.items()},
              "not_compared": sorted(f"{day:%Y-%m-%d}" for day in set(rows["trade_date"]) - set(daily["trade_date"])),
              "others": held.loc[held["quality_status"].ne("OK"), ["symbol", "trade_date", "quality_status"]].fillna("absent").astype(str).values.tolist()}
    (out / "checks.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({**report, "others": len(report["others"])}))
    return 0 if report["passed"] else 4


def since(parser: argparse.ArgumentParser, options: argparse.Namespace, raws: list[Path]) -> int:
    """The commands days and sources: what they refuse, and the sessions they are about."""
    evening, stocks = options.command == "days" and options.evening is not None, None
    if options.drawn and (options.command != "sources" or options.start or options.end):
        parser.error("--drawn goes with sources alone, and brings its own sessions")
    if not options.daily or (not evening and not options.drawn and None in (options.start, options.end)) or (evening and (options.start or options.end)):
        parser.error(f"{options.command} needs --daily, and --start with --end" + (" or --evening" if options.command == "days" else ""))
    if options.command == "days" and (options.out is None or options.out.exists()):
        parser.error("days needs --out, a folder that does not exist yet")
    if options.command == "sources" and (None in (options.against, options.against_raw, options.report) or options.report.exists()):
        parser.error("sources needs --against, --against-raw and --report, a file that does not exist yet")
    if options.hourly:
        parser.error(f"{options.command} knows no --hourly")
    if options.command == "sources" and {path.resolve() for path in raws} & {path.resolve() for path in options.against_raw}:
        parser.error("sources compares two sources: a folder is on both sides")
    if absent := [str(path) for path in [*options.daily, *raws, *(options.against_raw or [])] if not path.exists()]:
        parser.error(f"not there: {', '.join(absent)}")
    calendar = pd.read_parquet(options.data / "u0/pit/trading_calendar.parquet", columns=["trade_date", "is_open"]).query("is_open")["trade_date"]
    sessions = pd.DatetimeIndex(calendar).sort_values().unique().as_unit("ns")
    if evening:
        if pd.Timestamp(options.evening) not in sessions:
            parser.error(f"{options.evening} is no session")
        here = sessions.get_loc(pd.Timestamp(options.evening))
        days = sessions[here + 1 - EVENING:here + 1]
    elif options.drawn:
        days, stocks = drawn(options.data)
    else:
        days = sessions[(sessions >= options.start) & (sessions <= options.end)]
    if not len(days):
        parser.error("no session in that range")
    start, end, reason = f"{days[0].date()}", f"{days[-1].date()}", (options.allow_quarantined or "").strip()
    hit = check_window(start, end)
    if hit and not reason:
        parser.error(violation_message(start, end, hit))
    access = None
    if hit:
        folder = options.out if options.command == "days" else options.report.parent
        folder.mkdir(parents=True, exist_ok=True)
        access = log_access(hit, reason, start, end, log_path=(folder / ACCESS).resolve(), trust_class=INPUTS_ONLY)
    if options.command == "days":
        return build_days(options.source, raws, options.daily, days, options.out, options.workers, evening, access)
    return compare_sources((options.source, raws), (options.against, options.against_raw), options.daily, days, options.report, options.workers, stocks, access)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fetch", "build", "check", "gates", "capture", "days", "sources", "fetch-drawn"])
    parser.add_argument("--raw", type=Path, action="append", help=f"default: {RAW.relative_to(ROOT)}; days and sources take several of capture")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, help=f"default: v1, or {HOURLY_OUT.name} with --hourly")
    parser.add_argument("--hourly", action="store_true", help="the hourly bars instead of the daily statistics (build, check)")
    parser.add_argument("--start", help="default: 2012-01-04; days and sources need it")
    parser.add_argument("--end", help="default: 2025-08-29; days and sources need it")
    parser.add_argument("--evening", help="days: the session of the list, instead of --start and --end")
    parser.add_argument("--source", choices=SOURCES, default="collection", help="days, sources: where the minutes come from")
    parser.add_argument("--against", choices=SOURCES, help="sources: the other source")
    parser.add_argument("--against-raw", type=Path, action="append", help="sources: its folder")
    parser.add_argument("--daily", type=Path, action="append", help="days, sources: daily rows the minutes have to agree with")
    parser.add_argument("--drawn", action="store_true", help="sources: the sessions and stocks that the rules of ALPHA_C37 drew, no others")
    parser.add_argument("--report", type=Path, help="sources: new file for counts and differences; gates: that file")
    parser.add_argument("--allow-quarantined", metavar="REASON", help="days, sources: days of a quarantined window (configs/quarantined_windows.json); "
                        f"needs a reason, kept in {ACCESS} beside what is written. Inputs only, nothing is evaluated")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--causes", type=Path, help="gates: why the extreme values or the differences are what they are, see above")
    parser.add_argument("--allow-network", action="store_true")
    options = parser.parse_args(argv)
    raws = options.raw or [RAW]
    if options.command in ("days", "sources"):
        return since(parser, options, raws)
    if len(raws) > 1 or options.allow_quarantined is not None:
        parser.error("several --raw, or --allow-quarantined, go with days and sources only")
    if options.command == "fetch-drawn":
        if not options.allow_network or options.raw is None:
            parser.error("fetch-drawn needs --allow-network, and --raw: a folder of its own")
        return fetch_drawn(options.data, raws[0])
    options.raw, options.start, options.end = raws[0], options.start or "2012-01-04", options.end or "2025-08-29"
    options.out = options.out or (HOURLY_OUT if options.hourly else OUT)
    if options.command == "gates" and (options.hourly == (options.report is not None) or options.causes is None):
        parser.error("gates goes with --hourly or with --report, and needs --causes")
    if options.command == "gates" and options.report:
        return sign_comparison(options.report, options.causes)
    if options.hourly:
        if options.command == "gates":
            return sign_gates(options.out, options.causes)
        if options.command not in ("build", "check"):
            parser.error("--hourly goes with build, check and gates")
        hourly = build_hourly if options.command == "build" else check_hourly
        return hourly(options.raw, options.data, options.out, options.start, options.end, options.workers)
    if options.command == "build":
        return build(options.raw, options.data, options.out, options.start, options.end, options.workers)
    if options.command == "check":
        return check(options.data, options.out, options.start, options.end)
    if not options.allow_network:
        parser.error(f"{options.command} uses the network: add --allow-network")
    if options.command == "capture":
        return capture(options.data, options.raw.parent / "live" / time.strftime("%Y-%m-%d"), HttpClient())
    return fetch(options.raw, options.workers)


if __name__ == "__main__":
    raise SystemExit(main())
