"""One-minute bars of the Shanghai and Shenzhen A shares since 2010, delisted ones included.

The source is a public collection on Hugging Face whose providers are not named, so nothing of it is used before
``check`` has compared it with the certified daily panel. The version is pinned; every file is verified by its sha256.

    fetch --allow-network    download the pinned version (about 42 GB); goes on where it stopped
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "neigezhu/china-a-share-1min-ohlcv"
REVISION = "ba589a11534825044fe5a6b84838f50ba8d8d188"
HOST = "https://huggingface.co"
EXCHANGES = ("SH", "SZ")                         # Beijing: a tenth of the sessions is missing, and no test uses it
FILE = re.compile(r"data/stock_1m/(SH|SZ)/(\d{6})\.parquet")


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


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _slow_sha256(handle)


def _slow_sha256(handle) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def download(path: str, wanted: dict, raw: Path, attempts: int = 5) -> str:
    target = raw / FILE.fullmatch(path).expand(r"\1/\2.parquet")
    if target.exists():                          # only a verified file ever gets this name
        return "there"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    for attempt in range(attempts):
        try:
            with _open(f"{HOST}/datasets/{REPO}/resolve/{REVISION}/{path}") as answer, part.open("wb") as out:
                for block in iter(lambda: answer.read(1 << 20), b""):
                    out.write(block)
            if part.stat().st_size == wanted["size"] and _sha256(part) == wanted["sha256"]:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("fetch")
    one.add_argument("--raw", type=Path, required=True)
    one.add_argument("--workers", type=int, default=6)
    one.add_argument("--allow-network", action="store_true")
    options = parser.parse_args(argv)
    if not options.allow_network:
        parser.error("fetch uses the network: add --allow-network")
    return fetch(options.raw, options.workers)


if __name__ == "__main__":
    raise SystemExit(main())
