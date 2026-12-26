#!/usr/bin/env python3
"""The index of each exchange, open to close, from its publisher: what the owner's chart formulas read as INDEXC/H/L.

    AI_quant_venv/bin/python3 scripts/u0_index_levels.py --allow-network

One command, three requests: 上证指数 and 中证全指 from China Securities Index, 深证成指 from its publisher cnindex.com.cn,
2010 to the last session that is over (or --end). It writes u0/index_levels/<last session held>/: raw/ with what was
answered, indexes.parquet, checks.json and, last, indexes.manifest.json. A folder is complete only with its manifest,
and a complete one is never written again, so every table keeps the answers it was built from. The page reads the newest
complete one. A day that fails a check is marked SUSPECT in its row and nothing reads such a row.

Both publishers allow private use only: the files are not to be passed on. `u0/index_futures/v1` holds closing levels of
five indexes for the hedging study and is not touched. Exit codes: 1 files that failed, 2 refused, 4 a row that did not
pass a gate (the table is written; 000985 on 2011-08-02 never passes).
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import u0_index_futures as futures  # noqa: E402
from quantagent.data.ashare.http import RETRY_ENTITLEMENT, RETRY_RATE_LIMITED, HttpClient  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame  # noqa: E402

ROOT_OF_TABLES = futures.U0 / "index_levels"
MANIFEST = "indexes.manifest.json"
SHENZHEN = "https://hq.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat?indexCode={}&startDate=2010-01-01&endDate={:%Y-%m-%d}&frequency=day"
INDEXES = {"000001": "上证指数", "399001": "深证成指", "000985": "中证全指"}
#: A publisher's close is the close before plus the change it states, to the cent of each.
CHANGE_ROOM = 0.02
AGENT = "research-client/1.0"


def address(code: str, end: pd.Timestamp) -> str:
    return (SHENZHEN if code.startswith("399") else futures.LEVELS).format(code, end)


def levels(body: bytes, code: str) -> pd.DataFrame:
    """One publisher's answer as trade_date, open, high, low, close, change; refuses anything but the index asked for."""
    answer = json.loads(body)
    if code.startswith("399"):
        said = answer.get("data") or {}
        if answer.get("code") != 200 or said.get("indexCode") != code or not said.get("data"):
            raise ValueError(f"the publisher answers {answer.get('code')} without the levels of {code}")
        rows = pd.DataFrame(said["data"], columns=said["item"]).rename(columns={"timestamp": "trade_date", "current": "level", "chg": "change"})
    else:
        if answer.get("code") != "200" or not answer.get("data"):
            raise ValueError(f"the publisher answers {answer.get('code')} without levels")
        rows = pd.DataFrame(answer["data"]).rename(columns={"tradeDate": "trade_date"})
        if other := set(rows["indexCode"]) - {code}:
            raise ValueError(f"levels of {', '.join(sorted(other))} instead of {code}")
    numbers = rows[["open", "high", "low", "close", "change"]].apply(pd.to_numeric)
    return numbers.assign(trade_date=pd.to_datetime(rows["trade_date"])).sort_values("trade_date", ignore_index=True)


def fetch(raw: Path, end: pd.Timestamp, client: HttpClient) -> int:
    book, failed = raw / "files.json", 0
    kept = json.loads(book.read_text()) if book.exists() else {}
    for code in INDEXES:
        name, url = f"{code}.json", address(code, end)
        if name in kept and pd.Timestamp(kept[name]["through"]) >= end:
            continue
        answer = client.get(url, encoding="utf-8")
        if answer.retry_class in (RETRY_ENTITLEMENT, RETRY_RATE_LIMITED):
            print(f"{name}: {answer.error}. The site refuses: nothing more is asked")
            return 1
        try:
            if not answer.ok:
                raise ValueError(answer.error)
            body = answer.text.encode("utf-8")
            last = levels(body, code)["trade_date"].max()
            if last < end:
                raise ValueError(f"ends on {last.date()}, not {end.date()}")
        except (ValueError, KeyError, TypeError) as exc:
            failed += 1
            print(f"{name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        raw.mkdir(parents=True, exist_ok=True)
        kept[name] = {"url": url, "through": f"{last.date()}", "retrieved_at": answer.retrieved_at, "sha256": sha256(body).hexdigest()}
        for target, content in ((raw / name, body), (book, json.dumps(kept, indent=1, sort_keys=True).encode())):
            part = target.with_suffix(".part")
            part.write_bytes(content)
            part.replace(target)
    print(f"{failed} files failed, {len(kept)} are here")
    return 1 if failed else 0


def build(raw: Path, out: Path, end: pd.Timestamp, calendar: pd.DatetimeIndex) -> int:
    if (out / MANIFEST).exists():
        print(f"{out} is finished: a finished table is never written again")
        return 2
    kept = json.loads((raw / "files.json").read_text())
    if missing := [code for code in INDEXES if f"{code}.json" not in kept]:
        print(f"not fetched: {', '.join(missing)}")
        return 2
    sessions = calendar[(calendar >= "2010-01-01") & (calendar <= end)]
    tables, report = [], {}
    for code, label in INDEXES.items():
        note, body = kept[f"{code}.json"], (raw / f"{code}.json").read_bytes()
        if sha256(body).hexdigest() != note["sha256"]:
            raise SystemExit(f"{raw / f'{code}.json'} is not the file that was fetched")
        rows = levels(body, code)
        rows = rows[rows["trade_date"] <= end]
        off = rows.loc[~rows["trade_date"].isin(sessions), "trade_date"]
        rows = rows[rows["trade_date"].isin(sessions)]
        prices = rows[["open", "close"]]
        wrong = {
            "sessions without a level": sessions.difference(rows.loc[rows[["open", "high", "low", "close"]].notna().all(axis=1), "trade_date"]),
            "days given twice": rows.loc[rows["trade_date"].duplicated(), "trade_date"],
            "prices out of order": rows.loc[(prices.min(axis=1) < rows["low"] - 0.005) | (prices.max(axis=1) > rows["high"] + 0.005) | (rows["low"] <= 0), "trade_date"],
            "the close is not the close before plus the change": rows.loc[(rows["close"].shift() + rows["change"] - rows["close"]).abs() > CHANGE_ROOM, "trade_date"],
        }
        found = {name: [f"{day:%Y-%m-%d}" for day in days] for name, days in wrong.items() if len(days)}
        report[code] = {"rows": len(rows), "rows on days without a session, left out": [f"{day:%Y-%m-%d}" for day in off], "wrong": found,
                        "verdict": "FAIL" if found else "PASS"}
        doubted = [day for name, days in wrong.items() if name != "sessions without a level" for day in days]
        rows = rows.assign(quality_status=rows["trade_date"].isin(doubted).map({True: "SUSPECT", False: "OK"}))
        tables.append(rows.drop(columns=["change"]).assign(index_code=code, index_name=label, source_endpoint=note["url"],
                                                          source="cnindex.com.cn" if code.startswith("399") else "China Securities Index",
                                                          retrieved_at=note["retrieved_at"], raw_hash=note["sha256"]))
    table = pd.concat(tables, ignore_index=True).sort_values(["trade_date", "index_code"], ignore_index=True)
    table = table.assign(available_at=table["trade_date"] + futures.KNOWN_FROM)
    failed = [f"{code}: {', '.join(found['wrong'])}" for code, found in report.items() if found["wrong"]]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "indexes.parquet"
    table.to_parquet(path, index=False)
    manifest = build_manifest_for_frame(
        dataset_name="index_levels", vendor="China Securities Index; Shenzhen Securities Information", frame=table, output_paths=[path], raw_paths=[raw / "files.json"],
        start_date=f"{table['trade_date'].min():%Y-%m-%d}", end_date=f"{table['trade_date'].max():%Y-%m-%d}",
        required_columns=["trade_date", "index_code", "open", "high", "low", "close", "source", "source_endpoint", "retrieved_at", "available_at", "quality_status"],
        extra={"gates": report}, warnings=failed)          # available_at is set here, not measured: no count of it
    manifest.quality_status = "failed" if failed else manifest.quality_status
    (out / "checks.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    manifest.write(out / f"{MANIFEST}.part")             # the folder is complete once this has its name
    (out / f"{MANIFEST}.part").replace(out / MANIFEST)
    for code, found in report.items():
        print(code, found["rows"], found["verdict"], len(found["rows on days without a session, left out"]), "left out",
              {name: len(days) for name, days in found["wrong"].items()})
    return 4 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--end", type=pd.Timestamp, help="last session, one that is over; default: the newest such")
    parser.add_argument("--folder", type=Path, help="where to write; default: u0/index_levels/<last session it holds>, with b, c, ... after it for another build of it")
    parser.add_argument("--calendar", type=Path, default=futures.U0 / "pit/trading_calendar.parquet")
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args(argv)
    calendar = pd.read_parquet(args.calendar)
    calendar = pd.DatetimeIndex(calendar.loc[calendar["is_open"], "trade_date"]).sort_values()
    now = pd.Timestamp.now("Asia/Shanghai").tz_localize(None)
    over = calendar[calendar + futures.KNOWN_FROM <= now]
    end = args.end if args.end is not None else over[-1]
    if end not in over:
        print("--end has to be a session that is over")
        return 2
    # named by the last session held, so that a run before the close does not take the evening's place
    folder = args.folder or next(path for path in (ROOT_OF_TABLES / f"{end:%Y-%m-%d}{suffix}" for suffix in ["", *"bcdefghijklmnopqrstuvwxyz"])
                                 if not (path / MANIFEST).exists())
    if (folder / MANIFEST).exists():
        print(f"{folder} is finished: a finished table is never written again (--folder for another)")
        return 2
    book = folder / "raw/files.json"
    have = json.loads(book.read_text()) if book.exists() else {}
    if any(pd.Timestamp(have.get(f"{code}.json", {}).get("through", "1900-01-01")) < end for code in INDEXES):
        if not args.allow_network:
            print("this asks www.csindex.com.cn and hq.cnindex.com.cn: pass --allow-network")
            return 2
        client = HttpClient(timeout=60, max_attempts=1, user_agent=AGENT, max_bytes=futures.LARGEST, follow_redirects=False)
        if failed := fetch(folder / "raw", end, client):
            return failed
    return build(folder / "raw", folder, end, calendar)


if __name__ == "__main__":
    sys.exit(main())
