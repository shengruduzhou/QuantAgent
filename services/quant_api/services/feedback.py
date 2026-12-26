"""Notes the owner leaves on a page. The agents who improve the workstation read them and answer.

One file per note under ``runtime/ui_feedback``; `scripts/ui_feedback.py` lists the open ones and answers them."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import fcntl
import json
import os
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FOLDER = Path("ui_feedback")
KINDS = ("problem", "wish")
#: open -> planned -> done, or declined with a reason.
STATES = ("open", "planned", "done", "declined")
#: Nobody has finished with these yet.
WAITING = STATES[:2]
MAX_WAITING = 500
MAX_TEXT = 2_000
_ID = re.compile(r"[0-9]{8}T[0-9]{6}-[0-9a-f]{6}")


class FeedbackService:
    def __init__(self, runtime_root: Path) -> None:
        self.folder = runtime_root / FOLDER

    @contextmanager
    def _alone(self) -> Iterator[None]:
        """One change at a time, also against `scripts/ui_feedback.py`, which answers in a process of its own."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / "notes.lock").open("a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _read(path: Path) -> dict[str, Any] | None:
        """The note in a file, or None where the file holds none."""
        try:
            note = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return {**note, "id": path.stem} if isinstance(note, dict) and note.get("state") in STATES else None

    def notes(self) -> list[dict[str, Any]]:
        """Newest first. A file that cannot be read is listed as such, not left out."""
        rows = []
        for path in sorted(self.folder.glob("*.json"), reverse=True):
            note = self._read(path)
            if note or path.exists():  # otherwise it was taken back a moment ago
                rows.append(note or {"id": path.stem, "createdAt": None, "page": None, "kind": "problem", "text": None, "state": "open", "answer": None, "answeredAt": None})
        return rows

    def add(self, *, page: str, kind: str, text: str, language: str, width: int) -> dict[str, Any]:
        text = text.strip()
        if not text or len(text) > MAX_TEXT:
            raise ValueError(f"反馈要写 1 到 {MAX_TEXT} 个字")
        now = datetime.now(UTC)
        note = {"id": f"{now:%Y%m%dT%H%M%S}-{secrets.token_hex(3)}", "createdAt": now.isoformat(timespec="seconds"), "page": page,
                "kind": kind, "text": text, "language": language, "width": width, "state": "open", "answer": None, "answeredAt": None}
        with self._alone():
            if sum(row["state"] in WAITING for row in self.notes()) >= MAX_WAITING:
                raise ValueError(f"还没有处理的反馈已有 {MAX_WAITING} 条，处理掉一些以后才能再写")
            self._write(note)
        return note

    def answer(self, note_id: str, *, state: str, text: str) -> dict[str, Any]:
        if state not in STATES or not _ID.fullmatch(note_id):
            raise ValueError(f"state is one of {STATES}, the id is the one `list` prints")
        with self._alone():
            note = self._read(self.folder / f"{note_id}.json")
            if note is None:
                raise ValueError(f"there is no note {note_id} that can be read; it may have been taken back")
            note.update(state=state, answer=text.strip() or None, answeredAt=datetime.now(UTC).isoformat(timespec="seconds"))
            self._write(note)
        return note

    def withdraw(self, note_id: str) -> None:
        """Takes back a note while it is open. One that was planned or answered stays: somebody decided on it."""
        path = self.folder / f"{note_id}.json"
        if not _ID.fullmatch(note_id) or not path.is_file():
            raise KeyError(note_id)
        with self._alone():
            note = self._read(path)
            if note is None and not path.exists():  # another page was faster
                raise KeyError(note_id)
            if note is None:
                raise ValueError("这条反馈的文件读不出来，不能收回")
            if note["state"] != "open":
                raise ValueError("这条反馈已经有人处理，不能收回")
            path.unlink()

    def _write(self, note: dict[str, Any]) -> None:
        final = self.folder / f"{note['id']}.json"
        draft = final.with_suffix(f".{secrets.token_hex(3)}.tmp")
        draft.write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(draft, final)
