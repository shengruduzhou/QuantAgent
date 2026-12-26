"""The pages of a periodic report that name the number of shareholders, fetched again from cninfo.

``filing_store`` keeps only the leading pages of a report and one running text of
them. For the reports whose holder count could not be read there, this module asks
for the same PDF once more and keeps, beside that store and never in it, every page
with the words and the page after it, as running text and in pypdf's layout mode
(where the columns of a table stay beside their labels). A file whose sha256 is not
the one of the first download is another document: it is recorded and not read. If it is
not even a PDF it is a page the host put in the file's place: that is a refusal,
like a redirect, a 403 or a 429, and nothing is recorded for the document.
"""

from __future__ import annotations

import hashlib
import io
import re
import sqlite3
import time
import unicodedata
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from quantagent.data.ashare.fetch_window import HostRefused
from quantagent.data.ashare.filing_store import PYPDF_VERSION
from quantagent.data.ashare.holder_counts import WORDS
from quantagent.data.ashare.http import utc_now

URL_ROOT = "http://static.cninfo.com.cn/"
#: one request at a time, and at least this long between the starts of two
SECONDS_PER_REQUEST = 1.0
MAX_FAILURES = 5
#: no report is larger (the largest of the first download has 41 million bytes)
MAX_BYTES = 128 * 1024 * 1024

#: the parser's words, and the heading over the table: a table printed column by column may split its own labels
_PAGE_WORDS = re.compile(WORDS.pattern + "|股东数量")
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS documents (announcement_id TEXT PRIMARY KEY, url TEXT, expected_sha256 TEXT,
       sha256 TEXT, bytes INTEGER, pages INTEGER, pages_kept INTEGER, status TEXT, error TEXT, pypdf TEXT,
       retrieved_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS pages (announcement_id TEXT, sha256 TEXT, page INTEGER, has_words INTEGER,
       text_z BLOB, layout_z BLOB, retrieved_at TEXT, PRIMARY KEY (announcement_id, page))""",
)
#: a document with one of these is not asked for again
SETTLED = ("stored", "words_not_found", "other_document", "extract_failed")


def names_holders(text: str) -> bool:
    """Whether a page's text holds the words, however they are spaced or broken."""
    return bool(_PAGE_WORDS.search(re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))))


def pick_pages(texts: list[str]) -> list[int]:
    """Numbers (from 1) of the pages with the words and of the page after each."""
    hits = [i for i, text in enumerate(texts) if names_holders(text)]
    return sorted({j + 1 for i in hits for j in (i, i + 1) if j < len(texts)})


def open_store(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    for statement in _SCHEMA:
        db.execute(statement)
    return db


def is_pdf(content: bytes) -> bool:
    return content[:5].lstrip()[:4] == b"%PDF"


def download(session, url: str, *, max_bytes: int = MAX_BYTES) -> bytes:
    """One GET of one file: no redirect is followed and no body larger than ``max_bytes`` is taken."""
    response = session.get(URL_ROOT + url.strip().lstrip("/"), timeout=90, allow_redirects=False, stream=True)
    with response:
        status = response.status_code
        if status in (403, 429) or 300 <= status < 400:
            raise HostRefused(f"HTTP {status}")
        response.raise_for_status()
        body = bytearray()
        for block in response.iter_content(1 << 16):
            body += block
            if len(body) > max_bytes:
                raise ValueError(f"more than {max_bytes} bytes")
    return bytes(body)


def read_pages(content: bytes) -> tuple[int, list[tuple[int, int, str, str]]]:
    """(page count, [(page, has the words, text, layout text)]) of the pages worth keeping."""
    import pypdf

    reader = pypdf.PdfReader(io.BytesIO(content))
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - a broken page leaves the others readable
            texts.append("")
    kept = []
    for number in pick_pages(texts):
        try:
            layout = reader.pages[number - 1].extract_text(extraction_mode="layout") or ""
        except Exception:  # noqa: BLE001
            layout = ""
        kept.append((number, int(names_holders(texts[number - 1])), texts[number - 1], layout))
    return len(texts), kept


def _job(content: bytes):
    try:
        return (*read_pages(content), None)
    except Exception as exc:  # noqa: BLE001 - stored with the document
        return 0, [], f"extract {type(exc).__name__}: {str(exc)[:160]}"


def _store(db: sqlite3.Connection, aid: str, url: str, expected: str, sha: str | None, size: int,
           error: str | None, found: tuple | None, when: str) -> str:
    pages, kept = (0, []) if found is None else (found[0], found[1])
    error = error if found is None else found[2]
    if sha is None:
        status = "download_failed"
    elif sha != expected:
        status = "other_document"
    elif error:
        status = "extract_failed"
    else:
        status = "stored" if kept else "words_not_found"
    db.execute("DELETE FROM pages WHERE announcement_id = ?", (aid,))
    packed = [(aid, sha, number, has, zlib.compress(text.encode("utf-8", "replace"), 6),
               zlib.compress(layout.encode("utf-8", "replace"), 6), when) for number, has, text, layout in kept]
    db.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?)", packed)
    db.execute("INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?)",
               (aid, url, expected, sha, size, pages, len(kept), status, error, PYPDF_VERSION, when))
    db.commit()
    return status


def fetch_pages(jobs: Iterable[tuple[str, str, str]], store: str | Path, download: Callable[[str], bytes], *,
                workers: int = 2, paused: Callable[[], str | None] = lambda: None,
                sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print,
                seconds_per_request: float = SECONDS_PER_REQUEST) -> dict[str, int]:
    """Fetch (announcement_id, url, expected sha256) one after another and keep the pages with the words.

    Waits while ``paused`` names a reason. ``HostRefused`` (from ``download``, a
    file that is neither the one asked for nor a PDF, or MAX_FAILURES failed
    downloads in a row) ends the run after what is already downloaded has been
    stored.
    """
    db = open_store(store)
    done = {r[0] for r in db.execute(f"SELECT announcement_id FROM documents WHERE status IN ({','.join('?' * len(SETTLED))})",
                                     SETTLED)}
    queue = [j for j in jobs if str(j[0]) not in done]
    counts: dict[str, int] = {"asked": len(queue), "skipped": len(done)}
    in_a_row, refused, last, pending, started = 0, None, 0.0, [], time.time()

    def settle(wait: bool) -> None:
        while pending and (wait or pending[0][-1].done() or len(pending) > workers * 3):
            aid, url, expected, sha, size, when, future = pending.pop(0)
            status = _store(db, aid, url, expected, sha, size, None, future.result(), when)
            counts[status] = counts.get(status, 0) + 1

    with ProcessPoolExecutor(workers) as cpu:
        for position, (aid, url, expected) in enumerate(queue, 1):
            said = None
            try:
                while reason := paused():
                    if reason != said:
                        log(f"{utc_now()} PAUSED {reason}")
                    said = reason
                    sleep(60)
                sleep(max(0.0, seconds_per_request - (time.monotonic() - last)))
                last = time.monotonic()
                content = download(url)
            except HostRefused as exc:
                refused = str(exc)
                break
            except Exception as exc:  # noqa: BLE001 - asked again in a later run
                _store(db, str(aid), url, expected, None, 0, str(exc)[:200], None, utc_now())
                counts["download_failed"] = counts.get("download_failed", 0) + 1
                in_a_row += 1
                if in_a_row >= MAX_FAILURES:
                    refused = f"{in_a_row} failures in a row, last: {str(exc)[:160]}"
                    break
                continue
            sha = hashlib.sha256(content).hexdigest()
            if sha != expected and not is_pdf(content):
                refused = f"neither the file asked for nor a PDF ({len(content)} bytes): {url}"
                break
            in_a_row = 0
            if sha != expected:
                status = _store(db, str(aid), url, expected, sha, len(content), None, None, utc_now())
                counts[status] = counts.get(status, 0) + 1
            else:
                pending.append((str(aid), url, expected, sha, len(content), utc_now(), cpu.submit(_job, content)))
            settle(False)
            if position % 100 == 0:
                rate = position / (time.time() - started)
                log(f"{utc_now()} holder pages {position}/{len(queue)} {counts} {rate:.2f}/s "
                    f"eta_min={(len(queue) - position) / rate / 60:.0f}")
        settle(True)
    db.close()
    if refused:
        raise HostRefused(refused)
    return counts


def stored_pages(db: sqlite3.Connection, announcement_id: str, sha256: str | None = None
                 ) -> list[tuple[str, str]] | None:
    """[(text, layout text)] in page order of one fetched document.

    None when it was not fetched and read or, with ``sha256``, is not that file.
    """
    found = db.execute("SELECT sha256 FROM documents WHERE announcement_id = ? AND status IN "
                       "('stored', 'words_not_found')", (announcement_id,)).fetchone()
    if not found or (sha256 and found[0] != sha256):
        return None
    return [(zlib.decompress(text_z).decode(), zlib.decompress(layout_z).decode()) for text_z, layout_z in db.execute(
        "SELECT text_z, layout_z FROM pages WHERE announcement_id = ? ORDER BY page", (announcement_id,))]
