"""One-minute bars of the Shanghai and Shenzhen A shares since 2010, delisted ones included.

The source is a public collection on Hugging Face whose providers are not named. So the version is pinned, every file is
verified by its sha256, and a session counts only where its volume and prices are those of the certified daily panel.

    fetch   download the pinned version (about 42 GB); goes on where it stopped; needs --allow-network
    build   one row of statistics per stock and session (quantagent.data.ashare.minute_bars), each compared with the panel
    check   the data gates of ALPHA_C33 section 2 on the built table: OUT/checks.json
    capture the last five sessions of every stock from Tencent, which keeps no more than that, each compared with the
            published closing prices; about 90 minutes; to live/<day of the run> beside RAW; needs --allow-network

    AI_quant_venv/bin/python3 scripts/u0_minute_bars.py build --start 2012-01-04 --end 2025-08-29 --out runtime/data/u0/minute_1m/v1

Rows of a quarantined window are not built. Exit codes: 1 files failed, 2 refused, 4 a gate that did not pass.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantagent.data.ashare import minute_bars  # noqa: E402
from quantagent.data.ashare.flow_checks import A_SHARE, MIN_DELISTED_NAMES, PERIODS  # noqa: E402
from quantagent.data.ashare.http import HttpClient  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame, hash_file  # noqa: E402
from quantagent.factors.fields import panel_hashes, panel_rows  # noqa: E402

REPO = "neigezhu/china-a-share-1min-ohlcv"
REVISION = "ba589a11534825044fe5a6b84838f50ba8d8d188"
HOST = "https://huggingface.co"
EXCHANGES = ("SH", "SZ")                         # Beijing: a tenth of the sessions is missing, and no test uses it
FILE = re.compile(r"data/stock_1m/(SH|SZ)/(\d{6})\.parquet")
MINUTE = ["timestamp", "close", "volume", "turnover"]
RAW, OUT, DATA = (ROOT / "runtime/data" / part for part in ("u0/minute_1m/raw", "u0/minute_1m/v1", ""))
LIVE = "https://web.ifzq.gtimg.cn/appstock/app/day/query"
MAX_FAILURES = 5                                 # in a row: the host has had enough of us
#: share of the panel's traded stock-days with a usable row, in every year of an exchange and of the stocks delisted later in a period;
#: share of these rows with the panel's turnover, where that was measured
MIN_COVERED, MIN_SAME_TURNOVER = 0.98, 0.999


def _open(url: str, timeout: float = 120):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout)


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
    rows, five = pd.concat([part[0] for part in parts], ignore_index=True), np.concatenate([part[1] for part in parts])
    rows["quality_status"] = minute_bars.compare(rows, panel)
    good = rows["quality_status"].eq("OK").to_numpy()
    rows["comovement"] = np.nan
    rows.loc[good, "comovement"] = minute_bars.comovement(rows.loc[good, "trade_date"].to_numpy(), five[good])
    names = list(minute_bars.STATISTICS)
    rows[names] = rows[names].astype(np.float32)
    rows = rows[["symbol", "trade_date", *names, "volume", "amount", "quality_status"]].assign(
        available_at=rows["trade_date"] + pd.Timedelta(hours=21), source=f"{REPO}@{REVISION[:12]}",
        source_endpoint=held["source"], retrieved_at=held["retrieved_at"]).sort_values(["trade_date", "symbol"], ignore_index=True)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fetch", "build", "check", "capture"])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--start", default="2012-01-04")
    parser.add_argument("--end", default="2025-08-29")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--allow-network", action="store_true")
    options = parser.parse_args(argv)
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
