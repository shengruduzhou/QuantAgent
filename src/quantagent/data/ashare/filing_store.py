"""Resumable download-and-extract store for original periodic-report documents.

One SQLite file holds, per cninfo announcement, the document hash, the extracted
text of its leading pages and the parsed headline table. The PDF itself is not
kept: it is addressable by URL and verifiable by the stored sha256.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Iterable

from quantagent.data.ashare.filing_values import FIELDS, parse_main_table
from quantagent.data.ashare.http import _PACER, utc_now

LEADING_PAGES = 10
MAX_PAGES = 40

_SCHEMA = """CREATE TABLE IF NOT EXISTS filings (
  announcement_id TEXT PRIMARY KEY, url TEXT, report_type TEXT, sha256 TEXT, bytes INTEGER,
  pages INTEGER, text_z BLOB, parsed TEXT, parse_seconds REAL, error TEXT, retrieved_at TEXT)"""


def open_store(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(_SCHEMA)
    return db


def _html_text(content: bytes) -> str:
    head = content[:2048].decode("ascii", "ignore").lower()
    charset = "gb18030" if "gb" in head else "utf-8"
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", content.decode(charset, "replace"))
    html = re.sub(r"(?i)</(tr|p|div)>", "\n", html)
    return re.sub(r"&nbsp;|&#160;", " ", re.sub(r"(?s)<[^>]+>", " ", html))


def extract(content: bytes, report_type: str) -> tuple[str, int, dict]:
    """(text, page count, parsed table); reads on past the leading pages only if needed."""
    if content[:5].lstrip()[:4] != b"%PDF":
        if b"<" not in content[:512]:
            raise ValueError("neither PDF nor HTML")
        text = _html_text(content)
        return text, 0, parse_main_table(text, report_type)
    import pypdf

    reader = pypdf.PdfReader(io.BytesIO(content))
    pages: list[str] = []
    parsed: dict = {}
    for stop in (LEADING_PAGES, MAX_PAGES):
        for page in reader.pages[len(pages): stop]:
            pages.append(page.extract_text() or "")
        parsed = parse_main_table("\n\f".join(pages), report_type)
        if len(parsed) == len(FIELDS):
            break
    return "\n\f".join(pages), len(reader.pages), parsed


def _extract_job(content: bytes, report_type: str):
    started = time.process_time()
    try:
        text, pages, parsed = extract(content, report_type)
        return zlib.compress(text.encode("utf-8", "replace"), 6), pages, json.dumps(parsed, ensure_ascii=False), \
            round(time.process_time() - started, 3), None
    except Exception as exc:  # noqa: BLE001 - stored with the row
        return None, None, None, round(time.process_time() - started, 3), \
            f"extract {type(exc).__name__}: {str(exc)[:160]}"


def _download(url: str) -> bytes:
    import requests

    error: Exception | None = None
    for attempt in range(4):
        _PACER.wait("static.cninfo.com.cn")
        try:
            response = requests.get("http://static.cninfo.com.cn/" + url.strip().lstrip("/"), timeout=90,
                                    headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-crawler"})
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            error = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"download failed: {error}")


def fetch_filings(jobs: Iterable[tuple[str, str, str]], store: str | Path, *, threads: int = 6,
                  workers: int = 4, log_every: int = 200) -> dict[str, int]:
    """Download and parse (announcement_id, url, report_type) not yet stored without error."""
    db = open_store(store)
    done = {r[0] for r in db.execute("SELECT announcement_id FROM filings WHERE error IS NULL")}
    queue = [j for j in jobs if str(j[0]) not in done]
    stats = {"requested": len(queue), "stored": 0, "failed": 0, "bytes": 0}
    started = time.time()
    with ThreadPoolExecutor(threads) as net, ProcessPoolExecutor(workers) as cpu:
        def job(item):
            announcement_id, url, report_type = item
            try:
                content = _download(url)
            except Exception as exc:  # noqa: BLE001
                return announcement_id, url, report_type, None, 0, (None, None, None, 0.0, str(exc)[:200])
            result = cpu.submit(_extract_job, content, report_type).result()
            return announcement_id, url, report_type, hashlib.sha256(content).hexdigest(), len(content), result

        iterator, pending = iter(queue), set()
        while True:
            while len(pending) < threads * 4 and (item := next(iterator, None)) is not None:
                pending.add(net.submit(job, item))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                aid, url, kind, sha, size, (text_z, pages, parsed, seconds, error) = future.result()
                db.execute("INSERT OR REPLACE INTO filings VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (str(aid), url, kind, sha, size, pages, text_z, parsed, seconds, error, utc_now()))
                stats["stored"] += 1
                stats["failed"] += error is not None
                stats["bytes"] += size
                if stats["stored"] % log_every == 0:
                    db.commit()
                    rate = stats["stored"] / (time.time() - started)
                    print(f"{utc_now()} filings {stats['stored']}/{len(queue)} failed={stats['failed']} "
                          f"{rate:.2f}/s MB={stats['bytes'] / 1e6:.0f} "
                          f"eta_h={(len(queue) - stats['stored']) / rate / 3600:.2f}", flush=True)
    db.commit()
    db.close()
    return stats


def load_text(store: str | Path, announcement_id: str) -> str | None:
    row = open_store(store).execute("SELECT text_z FROM filings WHERE announcement_id=?",
                                    (str(announcement_id),)).fetchone()
    return zlib.decompress(row[0]).decode() if row and row[0] else None


def _reparse_job(item: tuple) -> tuple:
    aid, sha, text_z, kind, error, when = item
    cells = parse_main_table(zlib.decompress(text_z).decode(), kind) if text_z else {}
    return aid, sha, cells, error, when


def reparse(store: str | Path, kinds: dict[str, str], workers: int = 4):
    """(id, sha256, parsed table, error, retrieved_at) of each stored document in ``kinds``.

    Parses the stored text again, so every row comes from the current parser no
    matter which version ran when the document was downloaded.
    """
    db = open_store(store)
    known = [r[0] for r in db.execute("SELECT announcement_id FROM filings") if r[0] in kinds]
    with ProcessPoolExecutor(workers) as cpu:
        for start in range(0, len(known), 2000):
            ids = known[start: start + 2000]
            rows = db.execute("SELECT announcement_id, sha256, text_z, error, retrieved_at FROM filings "
                              f"WHERE announcement_id IN ({','.join('?' * len(ids))})", ids).fetchall()
            yield from cpu.map(_reparse_job, [(a, s, t, kinds[a], e, w) for a, s, t, e, w in rows], chunksize=50)
    db.close()
