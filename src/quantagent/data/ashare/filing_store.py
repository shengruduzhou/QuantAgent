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
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path
from typing import Callable, Iterable

from quantagent.data.ashare import cninfo_door
from quantagent.data.ashare.disclosures import opening_identity
from quantagent.data.ashare.fetch_window import HostRefused
from quantagent.data.ashare.filing_values import FIELDS, parse_main_table
from quantagent.data.ashare.http import utc_now

PYPDF_VERSION = version("pypdf")
LEADING_PAGES = 10
MAX_PAGES = 40

_SCHEMA = """CREATE TABLE IF NOT EXISTS filings (
  announcement_id TEXT PRIMARY KEY, url TEXT, report_type TEXT, sha256 TEXT, bytes INTEGER,
  pages INTEGER, text_z BLOB, parsed TEXT, parse_seconds REAL, error TEXT, retrieved_at TEXT)"""
_EXTRACTIONS = "CREATE TABLE IF NOT EXISTS extractions (announcement_id TEXT PRIMARY KEY, pypdf TEXT)"


def open_store(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(_SCHEMA)
    return db


def extractor_versions(path: str | Path, ids: Iterable[str]) -> dict[str, int]:
    """Stored documents per pypdf version; ``not recorded`` for those extracted before 2026-12-24."""
    db = open_store(path)
    has = db.execute("SELECT 1 FROM sqlite_master WHERE name = 'extractions'").fetchone()
    known = dict(db.execute("SELECT announcement_id, pypdf FROM extractions")) if has else {}
    stored = stored_ids(db)
    return dict(sorted(Counter(known.get(i, "not recorded") for i in ids if i in stored).items()))


def _html_text(content: bytes) -> str:
    head = content[:2048].decode("ascii", "ignore").lower()
    charset = "gb18030" if "gb" in head else "utf-8"
    html = content.decode(charset, "replace")

    def cut(pattern: str, closing: str, text: str) -> str:
        # searched only up to the last closing mark: behind it every opening one would be followed to the end
        end = max((m.end() for m in re.finditer(closing, text)), default=0)
        return re.sub(pattern, " ", text[:end]) + text[end:]

    for name in ("script", "style"):
        html = cut(rf"(?is)<{name}[^>]*>.*?</{name}>", rf"(?i)</{name}>", html)
    html = re.sub(r"(?i)</(tr|p|div)>", "\n", html)
    return re.sub(r"&nbsp;|&#160;", " ", cut(r"<[^>]+>", ">", html))


def extract(content: bytes, report_type: str) -> tuple[str, int, dict]:
    """(text, page count, parsed table); reads on past the leading pages while a value is missing."""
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
        if sum(cell["blind"] is not None for cell in parsed.values()) == len(FIELDS):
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
    """One request, no retry: a failed document is asked for again in a later session."""
    import requests

    response = cninfo_door.ask(requests.get, "http://static.cninfo.com.cn/" + url.strip().lstrip("/"), timeout=90, allow_redirects=False,
                               headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-crawler"})
    return cninfo_door.served(response).content


def stored_ids(db: sqlite3.Connection) -> set[str]:
    return {r[0] for r in db.execute("SELECT announcement_id FROM filings WHERE error IS NULL")}


def stored_texts(path: str | Path, ids: Iterable[str]) -> dict[str, str]:
    """Text of each document in ``ids`` that has one."""
    db = open_store(path)
    found = (db.execute("SELECT announcement_id, text_z FROM filings WHERE announcement_id = ?", (i,)).fetchone()
             for i in sorted(set(ids)))
    texts = {row[0]: zlib.decompress(row[1]).decode() for row in found if row and row[1]}
    db.close()
    return texts


def check_store(path: str | Path) -> dict[str, int]:
    """Read back every stored document; raises if one is not whole."""
    db, counts = open_store(path), {"stored": 0, "with_error": 0}
    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise RuntimeError(f"{path} is damaged")
    for aid, sha, size, text_z, parsed, error in db.execute(
            "SELECT announcement_id, sha256, bytes, text_z, parsed, error FROM filings"):
        if error is not None:
            counts["with_error"] += 1
            continue
        if len(sha or "") != 64 or not size:
            raise RuntimeError(f"{aid} has no document hash or size")
        zlib.decompress(text_z)            # raises on a truncated blob
        json.loads(parsed)
        counts["stored"] += 1
    db.close()
    return counts


def fetch_filings(jobs: Iterable[tuple[str, str, str]], store: str | Path, *, threads: int = 1,
                  workers: int = 4, log_every: int = 200, paused: Callable[[], str | None] = lambda: None,
                  max_failures: int = 5) -> dict:
    """Download and parse (announcement_id, url, report_type) not yet stored without error.

    ``paused`` is asked before every request; once it names a reason no further
    request starts and the call returns with ``stopped``. A refusal, or
    ``max_failures`` failed downloads in a row, raises :class:`HostRefused`;
    a closed door raises ``cninfo_door.NotNow``. What has arrived is stored before either.
    """
    db = open_store(store)
    db.execute(_EXTRACTIONS)
    done = stored_ids(db)
    queue = [j for j in jobs if str(j[0]) not in done]
    stats = {"requested": len(queue), "stored": 0, "failed": 0, "bytes": 0, "stopped": None}
    started, in_a_row, refused, closed = time.time(), 0, None, []
    halt = threading.Event()
    with ThreadPoolExecutor(threads) as net, ProcessPoolExecutor(workers) as cpu:
        def job(item):
            announcement_id, url, report_type = item
            if halt.is_set() or paused():
                return None
            try:
                content = _download(url)
            except cninfo_door.NotNow as exc:         # nothing was asked, so there is nothing to record
                closed.append(exc)
                halt.set()
                return None
            except HostRefused as exc:
                halt.set()
                return announcement_id, url, report_type, None, 0, (None, None, None, 0.0, str(exc))
            except Exception as exc:  # noqa: BLE001
                return announcement_id, url, report_type, None, 0, (None, None, None, 0.0, str(exc)[:200])
            result = cpu.submit(_extract_job, content, report_type).result()
            return announcement_id, url, report_type, hashlib.sha256(content).hexdigest(), len(content), result

        iterator, pending = iter(queue), set()
        while True:
            stats["stopped"] = stats["stopped"] or paused()
            while not (stats["stopped"] or halt.is_set()) and len(pending) < threads * 2 \
                    and (item := next(iterator, None)) is not None:
                pending.add(net.submit(job, item))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for row in (future.result() for future in finished):
                if row is None:
                    continue
                aid, url, kind, sha, size, (text_z, pages, parsed, seconds, error) = row
                db.execute("INSERT OR REPLACE INTO filings VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (str(aid), url, kind, sha, size, pages, text_z, parsed, seconds, error, utc_now()))
                db.execute("INSERT OR REPLACE INTO extractions VALUES (?,?)", (str(aid), PYPDF_VERSION))
                stats["stored"] += error is None
                stats["failed"] += error is not None
                stats["bytes"] += size
                in_a_row = in_a_row + 1 if sha is None else 0
                if refused is None and (in_a_row >= max_failures or re.fullmatch(r"HTTP (?:403|429|555)", error or "")):
                    refused = error if in_a_row < max_failures else f"{in_a_row} failures in a row, last: {error}"
                    halt.set()
                if (stats["stored"] + stats["failed"]) % log_every == 0:
                    db.commit()
                    rate = stats["stored"] / (time.time() - started)
                    print(f"{utc_now()} filings {stats['stored']}/{len(queue)} failed={stats['failed']} "
                          f"{rate:.2f}/s MB={stats['bytes'] / 1e6:.0f} "
                          f"eta_h={(len(queue) - stats['stored']) / max(rate, 1e-9) / 3600:.2f}", flush=True)
    db.commit()
    db.close()
    if refused:
        raise HostRefused(refused)
    if closed:
        raise closed[0]
    return stats


def _reparse_job(item: tuple) -> tuple:
    aid, sha, text_z, kind, error, when = item
    text = zlib.decompress(text_z).decode() if text_z else ""
    return aid, sha, parse_main_table(text, kind) if text else {}, opening_identity(text), error, when


def reparse(store: str | Path, kinds: dict[str, str], workers: int = 4):
    """(id, sha256, parsed table, opening identity, error, retrieved_at) of each stored document in ``kinds``.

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
