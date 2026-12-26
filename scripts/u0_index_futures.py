#!/usr/bin/env python3
"""Index levels and stock-index futures, day by day, from their publishers: what selling the market risk of a stock book costs.

    fetch   China Financial Futures Exchange: one archive a month since April 2010 with a table of every session; China Securities
            Index: price and total-return level of five indexes; about 210 requests, a second apart; needs --allow-network
    build   OUT/futures.parquet (IF, IH, IC, IM by session and contract), OUT/indexes.parquet, their manifests, OUT/checks.json

    AI_quant_venv/bin/python3 scripts/u0_index_futures.py fetch --allow-network --end 2026-12-25

Both publishers allow private use only: the files are not to be passed on. A publisher that refuses is not asked again in the same run.
The exchange answers over plain http only; every contract's last settlement is therefore held against the index company's own level. Its
tables come out after the settlement of the day: a row counts as known from 18:00 in Beijing. Exit codes: 1 files that failed, 2
refused, 4 a gate that did not pass.
"""
from __future__ import annotations

import argparse
from collections.abc import Collection
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantagent.data.ashare.http import RETRY_ENTITLEMENT, RETRY_RATE_LIMITED, RETRY_TRANSIENT, HttpClient  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame  # noqa: E402

U0 = ROOT / "runtime/data/u0"
RAW, OUT = U0 / "index_futures/raw", U0 / "index_futures/v1"
ARCHIVE = "http://www.cffex.com.cn/sj/historysj/{0}/zip/{0}.zip"
LEVELS = "https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode={}&startDate=20100101&endDate={:%Y%m%d}"
#: Yuan a point, the index a contract settles against, and the first session it was traded.
PRODUCTS = {"IF": (300, "000300", "2010-04-16"), "IH": (300, "000016", "2015-04-16"), "IC": (200, "000905", "2015-04-16"), "IM": (200, "000852", "2022-07-22")}
FIRST = pd.Timestamp(PRODUCTS["IF"][2])
#: Its total-return twin has an H for the first digit.
INDEXES = {"000300": "沪深300", "000016": "上证50", "000905": "中证500", "000852": "中证1000", "000985": "中证全指"}
#: The codes under which another vendor's copy, made in May 2026, names them.
COPIED = {"sh000300": "000300", "sh000016": "000016", "sh000905": "000905", "sh000852": "000852"}
FIELDS = {"今开盘": "open", "最高价": "high", "最低价": "low", "今收盘": "close", "今结算": "settle", "前结算": "prev_settle", "成交量": "volume",
          "成交金额": "amount", "持仓量": "open_interest"}
KNOWN_FROM = pd.Timedelta(hours=18)
LARGEST = 20 << 20                                  # bytes of an answer, and of a table inside an archive
#: Dividends of a year as a share of the index: a total-return level that adds less or more is not one.
DIVIDENDS = (0.002, 0.06)
#: The last settlement is the mean level of the index in its last two hours: at most 3.0 % from the close in 533 contracts (June 2015).
FROM_INDEX = 0.05
#: A site that does not answer this often in a row is left alone.
IN_A_ROW = 3


def months(end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(FIRST.replace(day=1), end, freq="MS")


def wanted(end: pd.Timestamp) -> dict[str, tuple[str, pd.Timestamp]]:
    """Every file with its address and the last day it has to hold."""
    archives = {f"cffex/{month:%Y%m}.zip": (ARCHIVE.format(f"{month:%Y%m}"), min(month + pd.offsets.MonthEnd(0), end)) for month in months(end)}
    return archives | {f"csi/{code}.json": (LEVELS.format(code, end), end) for index in INDEXES for code in (index, f"H{index[1:]}")}


def tables(body: bytes, month: str) -> dict[pd.Timestamp, bytes]:
    """The table of every session in an archive; anything else in it makes the archive wrong."""
    found: dict[pd.Timestamp, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        for info in archive.infolist():
            name = re.fullmatch(rf"({month}\d\d)_1\.csv", info.filename)
            if not name or pd.Timestamp(name[1]) in found:
                raise ValueError(f"unexpected file {info.filename!r}")
            with archive.open(info) as file:                    # what the archive says of its size need not be true
                found[pd.Timestamp(name[1])] = content = file.read(LARGEST + 1)
            if len(content) > LARGEST:
                raise ValueError(f"{info.filename} holds more than {LARGEST} bytes")
    return found


def levels(body: bytes, code: str) -> dict[pd.Timestamp, float]:
    answer = json.loads(body)
    if answer.get("code") != "200" or not answer.get("data"):
        raise ValueError(f"the index company answers {answer.get('code')} without levels")
    if other := {row["indexCode"] for row in answer["data"]} - {code}:
        raise ValueError(f"levels of {', '.join(sorted(other))} instead of {code}")
    return {pd.Timestamp(row["tradeDate"]): float(row["close"]) for row in answer["data"]}


def held(name: str, body: bytes) -> dict:
    return (tables if name.startswith("cffex/") else levels)(body, Path(name).stem)


def fetch(raw: Path, end: pd.Timestamp, client: HttpClient, calendar: pd.DatetimeIndex, again: Collection[str] = ()) -> int:
    """Files that are whole are kept; the archive of a month that is not over is asked for again, and so are those named in ``again``."""
    book, failed, in_a_row = raw / "files.json", 0, 0
    kept = json.loads(book.read_text()) if book.exists() else {}
    if unknown := set(again) - set(wanted(end)):
        print(f"no such file: {', '.join(sorted(unknown))}")
        return 2
    for name, (url, through) in wanted(end).items():
        through = calendar[calendar <= through][-1]
        if name in kept and name not in again and pd.Timestamp(kept[name]["through"]) >= through:
            continue
        answer = client.get(url, encoding="latin-1")            # one byte, one character: the body as it came
        if answer.retry_class in (RETRY_ENTITLEMENT, RETRY_RATE_LIMITED):
            print(f"{name}: {answer.error}. The site refuses: nothing more is asked, {len(kept)} files are here")
            return 1
        body, error = (answer.text or "").encode("latin-1"), answer.error
        if answer.ok:
            try:
                last = max(held(name, body))
                error = None if last >= through else f"ends on {last.date()}, not {through.date()}"
            except (ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
                error = f"{type(exc).__name__}: {exc}"
        if error:
            failed, in_a_row = failed + 1, in_a_row + 1 if answer.retry_class == RETRY_TRANSIENT else 0        # it does answer: a file is missing or wrong
            print(f"{name}: {error}", flush=True)
            if in_a_row == IN_A_ROW:
                print(f"no answer to {IN_A_ROW} files in a row: nothing more is asked, {len(kept)} files are here")
                return 1
            continue
        in_a_row = 0
        path = raw / name
        path.parent.mkdir(parents=True, exist_ok=True)
        for target, content in ((path, body), (book, None)):
            if content is None:
                kept[name] = {"url": url, "through": f"{last.date()}", "retrieved_at": answer.retrieved_at, "sha256": sha256(body).hexdigest()}
                content = json.dumps(kept, indent=1, sort_keys=True).encode()
            part = target.with_suffix(".part")
            part.write_bytes(content)
            part.replace(target)
    print(f"{failed} files failed, {len(kept)} are here")
    return 1 if failed else 0


def read(raw: Path) -> dict[str, tuple[dict, dict]]:
    """Every file that was fetched, once it is the one that was fetched."""
    found = {}
    for name, note in json.loads((raw / "files.json").read_text()).items():
        body = (raw / name).read_bytes()
        if sha256(body).hexdigest() != note["sha256"]:
            raise SystemExit(f"{raw / name} is not the file that was fetched")
        found[name] = note, held(name, body)
    return found


def last_day(contract: str, calendar: pd.DatetimeIndex) -> pd.Timestamp:
    """The third Friday of its month, or the first session after it."""
    friday = pd.date_range(f"20{contract[2:4]}-{contract[4:]}-01", periods=3, freq="W-FRI")[2]
    if friday > calendar[-1]:
        raise SystemExit(f"the trading calendar ends on {calendar[-1].date()}, before {contract} does")
    return calendar[calendar >= friday][0]


def futures_of(files: dict[str, tuple[dict, dict]], end: pd.Timestamp, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for name, (note, sessions) in files.items():
        for session, body in sessions.items() if name.startswith("cffex/") else ():
            table = pd.read_csv(io.BytesIO(body), encoding="gb18030", dtype=str, keep_default_na=False)
            table = table.assign(contract=table["合约代码"].str.strip())
            table = table[table["contract"].str.fullmatch(rf"({'|'.join(PRODUCTS)})\d{{4}}")]
            numbers = {new: pd.to_numeric(table[old].str.strip().replace({"": None, "--": None, "null": None})) for old, new in FIELDS.items()}
            rows.append(pd.DataFrame({"trade_date": session, "contract": table["contract"], "product": table["contract"].str[:2], **numbers,
                                      "source_endpoint": note["url"], "retrieved_at": note["retrieved_at"], "raw_hash": note["sha256"]}))
    rows = pd.concat(rows, ignore_index=True).query("trade_date <= @end").sort_values(["trade_date", "contract"], ignore_index=True)
    rows["amount"] *= 1e4                                       # the exchange counts in ten thousand yuan
    rows["multiplier"] = rows["product"].map({product: points for product, (points, *_) in PRODUCTS.items()})
    rows["last_day"] = rows["contract"].map({contract: last_day(contract, calendar) for contract in rows["contract"].unique()})
    rows["sessions_left"] = calendar.searchsorted(rows["last_day"]) - calendar.searchsorted(rows["trade_date"])
    return finished(rows, "China Financial Futures Exchange")


def indexes_of(files: dict[str, tuple[dict, dict]], sessions: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for code, label in INDEXES.items():
        (note, price), (other, total) = files[f"csi/{code}.json"], files[f"csi/H{code[1:]}.json"]
        rows.append(pd.DataFrame({"trade_date": sessions, "index_code": code, "index_name": label, "close": pd.Series(price).reindex(sessions).to_numpy(),
                                  "total_return_close": pd.Series(total).reindex(sessions).to_numpy(), "source_endpoint": note["url"],
                                  "retrieved_at": max(note["retrieved_at"], other["retrieved_at"]), "raw_hash": f"{note['sha256']} {other['sha256']}"}))
    rows = pd.concat(rows, ignore_index=True).dropna(subset=["close", "total_return_close"], how="all")
    return finished(rows.sort_values(["trade_date", "index_code"], ignore_index=True), "China Securities Index")


def finished(rows: pd.DataFrame, source: str) -> pd.DataFrame:
    return rows.assign(source=source, available_at=rows["trade_date"] + KNOWN_FROM, quality_status="OK")


def check_futures(rows: pd.DataFrame, sessions: pd.DatetimeIndex, indexes: pd.DataFrame) -> dict:
    """The gates of every product and year since it was first traded, whether there are rows or not: no session is missing, four contracts
    each day and every figure of them, yesterday's settlement is today's previous one, prices in order with the average price between
    them, and contracts that end on their day, close to the level the index company gives."""
    rows = rows.assign(settled_before=rows.groupby("contract")["settle"].shift(), average=rows["amount"] / rows["volume"].where(rows["volume"] > 0) / rows["multiplier"])
    ended = rows.groupby("contract")["trade_date"].max()
    level = indexes.set_index(["index_code", "trade_date"])["close"]
    report: dict = {}
    for product, year in ((product, year) for product, (*_, first) in PRODUCTS.items() for year in sorted(set(sessions[sessions >= first].year))):
        _, index, first = PRODUCTS[product]
        due, of = sessions[(sessions.year == year) & (sessions >= first)], rows["trade_date"].dt.year
        mine = rows[(rows["product"] == product) & ((of == year) | ((of < year) & (rows["trade_date"] < first)))]
        count = mine.groupby("trade_date").size().reindex(due, fill_value=0)
        traded, known = mine[mine["volume"] > 0], mine[mine["settled_before"].notna()]
        room, prices = 1e-6 * traded["high"], traded[["open", "close", "average"]]
        over = mine[(mine["last_day"].dt.year == year) & (mine["last_day"] <= sessions[-1])].drop_duplicates("contract")
        final = mine[mine["trade_date"] == mine["last_day"]]
        beside = level.reindex(pd.MultiIndex.from_product([[index], final["trade_date"]])).to_numpy()
        wrong = {
            "a figure is missing": mine.loc[mine[["close", "prev_settle", "volume", "amount", "open_interest"]].isna().any(axis=1) | traded[["open", "high", "low"]].isna().any(axis=1).reindex(mine.index, fill_value=False), "contract"],
            "settled away from the index": final.loc[~((final["settle"] / beside - 1).abs() <= FROM_INDEX), "contract"],
            "sessions without a table": due[(count == 0).to_numpy()].strftime("%Y-%m-%d"),
            "tables on days without a session": mine.loc[~mine["trade_date"].isin(due), "trade_date"].dt.strftime("%Y-%m-%d"),
            "sessions without four contracts": due[(count != 4).to_numpy()].strftime("%Y-%m-%d"),
            "traded after their last day": mine.loc[mine["sessions_left"] < 0, "contract"],
            "not traded up to their last day": over.loc[over["contract"].map(ended) != over["last_day"], "contract"],
            "no settlement price": mine.loc[mine["settle"].isna(), "contract"],
            "yesterday's settlement differs": known.loc[(known["settled_before"] - known["prev_settle"]).abs() > 1e-6, "contract"],
            "prices out of order": traded.loc[(prices.min(axis=1) < traded["low"] - room) | (prices.max(axis=1) > traded["high"] + room), "contract"],
        }
        found = {name: sorted(set(which)) for name, which in wrong.items() if len(which)}
        report.setdefault(product, {})[int(year)] = {"rows": len(mine), "sessions": len(due), "wrong": found, "verdict": "FAIL" if found else "PASS"}
    return report


def check_indexes(rows: pd.DataFrame, sessions: pd.DatetimeIndex, copy: pd.DataFrame | None) -> dict:
    """The gates of every index and year: both levels on every session, dividends that only add and in a sensible amount, and the
    price level of another vendor's copy where there is one."""
    report: dict = {}
    for code, mine in rows.groupby("index_code"):
        mine = mine.set_index("trade_date")
        gained = (mine["total_return_close"] / mine["close"]).pct_change()
        theirs = copy.loc[copy["symbol"].map(COPIED) == code].set_index("observation_date")["close"] if copy is not None else pd.Series(dtype=float)
        for year in sorted(set(sessions.year)):
            due = sessions[sessions.year == year]
            here, both = mine.reindex(due), mine["close"].reindex(due.intersection(theirs.index))
            of_year = float((1 + gained.reindex(due).fillna(0)).prod() - 1)
            wrong = {"sessions without a level": due[here[["close", "total_return_close"]].isna().any(axis=1).to_numpy()],
                     "days on which dividends take away": due[(gained.reindex(due) < -2e-5).to_numpy()],
                     "dividends of the year": due[:0] if DIVIDENDS[0] * len(due) / 250 <= of_year <= DIVIDENDS[1] else due[-1:],
                     "days on which the other copy differs": both.index[((both - theirs.reindex(both.index)).abs() > 0.02).to_numpy()]}
            found = {name: list(days.strftime("%Y-%m-%d")) for name, days in wrong.items() if len(days)}
            report.setdefault(code, {})[int(year)] = {"sessions": len(due), "dividends": round(of_year, 5), "compared with a copy": len(both), "wrong": found,
                                                      "verdict": "FAIL" if found else "PASS"}
    return report


def build(raw: Path, out: Path, end: pd.Timestamp, calendar: pd.DatetimeIndex, copy: pd.DataFrame | None) -> int:
    files = read(raw)
    if missing := sorted(set(wanted(end)) - set(files)):
        print(f"not fetched: {', '.join(missing)}")
        return 2
    sessions = calendar[(calendar >= "2010-01-01") & (calendar <= end)]
    futures, indexes = futures_of(files, end, calendar), indexes_of(files, sessions)
    report = {"futures": check_futures(futures, sessions, indexes), "indexes": check_indexes(indexes, sessions, copy)}
    failed = [f"{name} {year}: {', '.join(found['wrong'])}" for part in report.values() for name, years in part.items() for year, found in years.items() if found["wrong"]]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows, gates in (("futures", futures, report["futures"]), ("indexes", indexes, report["indexes"])):
        path = out / f"{name}.parquet"
        rows.to_parquet(path, index=False)
        manifest = build_manifest_for_frame(
            dataset_name=f"index_{name}", vendor=rows["source"].iloc[0], frame=rows, output_paths=[path], raw_paths=[raw / "files.json"], start_date=f"{rows['trade_date'].min():%Y-%m-%d}",
            end_date=f"{rows['trade_date'].max():%Y-%m-%d}", required_columns=["trade_date", "close", "source", "source_endpoint", "retrieved_at", "available_at", "quality_status"],
            pit_violation_count=int((rows["available_at"] < rows["trade_date"] + KNOWN_FROM).sum()), extra={"gates": gates}, warnings=failed)
        manifest.quality_status = "failed" if failed else manifest.quality_status
        manifest.write(out / f"{name}.manifest.json")
    (out / "checks.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for name, years in {**report["futures"], **report["indexes"]}.items():
        print(name, " ".join(f"{year}:{found['verdict']}" for year, found in years.items()))
    print("\n".join(failed) or "every gate passed")
    return 4 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fetch", "build"])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--end", type=pd.Timestamp, required=True, help="last session; one that is over, tables come out in the evening")
    parser.add_argument("--calendar", type=Path, default=U0 / "pit/trading_calendar.parquet")
    parser.add_argument("--copy", type=Path, default=ROOT / "runtime/data/v7/raw/akshare/index/equity_index.parquet", help="build: another vendor's index levels")
    parser.add_argument("--again", nargs="+", default=(), metavar="FILE", help="fetch: ask for these files again although they are here, such as cffex/202508.zip")
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args(argv)
    calendar = pd.read_parquet(args.calendar)
    calendar = pd.DatetimeIndex(calendar.loc[calendar["is_open"], "trade_date"]).sort_values()
    if args.end not in calendar or args.end + KNOWN_FROM > pd.Timestamp.now("Asia/Shanghai").tz_localize(None):
        print("--end has to be a session whose tables are out")
        return 2
    if args.command == "build":
        copy = pd.read_parquet(args.copy, columns=["observation_date", "symbol", "close"]) if args.copy.exists() else None
        return build(args.raw, args.out, args.end, calendar, copy)
    if not args.allow_network:
        print("fetch asks www.cffex.com.cn and www.csindex.com.cn: pass --allow-network")
        return 2
    return fetch(args.raw, args.end, HttpClient(timeout=60, max_bytes=LARGEST, follow_redirects=False), calendar, args.again)


if __name__ == "__main__":
    sys.exit(main())
