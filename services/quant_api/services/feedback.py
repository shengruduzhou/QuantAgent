"""Notes the owner leaves on a page. The agents who improve the workstation read them and answer.

One file per note under ``runtime/ui_feedback``; `scripts/ui_feedback.py` lists the open ones and answers them."""

from __future__ import annotations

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
MAX_NOTES = 500
MAX_TEXT = 2_000
_ID = re.compile(r"[0-9]{8}T[0-9]{6}-[0-9a-f]{6}")


class FeedbackService:
    def __init__(self, runtime_root: Path) -> None:
        self.folder = runtime_root / FOLDER

    def notes(self) -> list[dict[str, Any]]:
        """Newest first. A file that cannot be read is listed as such, not left out."""
        rows = []
        for path in sorted(self.folder.glob("*.json"), reverse=True):
            try:
                rows.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                rows.append({"id": path.stem, "createdAt": None, "page": None, "kind": "problem", "text": None, "state": "open", "answer": None, "answeredAt": None})
        return rows

    def add(self, *, page: str, kind: str, text: str, language: str, width: int) -> dict[str, Any]:
        text = text.strip()
        if not text or len(text) > MAX_TEXT:
            raise ValueError(f"反馈要写 1 到 {MAX_TEXT} 个字")
        if len(list(self.folder.glob("*.json"))) >= MAX_NOTES:
            raise ValueError("反馈太多了，先处理旧的")
        now = datetime.now(UTC)
        note = {"id": f"{now:%Y%m%dT%H%M%S}-{secrets.token_hex(3)}", "createdAt": now.isoformat(timespec="seconds"), "page": page,
                "kind": kind, "text": text, "language": language, "width": width, "state": "open", "answer": None, "answeredAt": None}
        self._write(note)
        return note

    def answer(self, note_id: str, *, state: str, text: str) -> dict[str, Any]:
        if state not in STATES or not _ID.fullmatch(note_id):
            raise ValueError(f"state is one of {STATES}, the id is the one `list` prints")
        note = json.loads((self.folder / f"{note_id}.json").read_text(encoding="utf-8"))
        note.update(state=state, answer=text.strip() or None, answeredAt=datetime.now(UTC).isoformat(timespec="seconds"))
        self._write(note)
        return note

    def _write(self, note: dict[str, Any]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        final = self.folder / f"{note['id']}.json"
        draft = final.with_suffix(f".{secrets.token_hex(3)}.tmp")
        draft.write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(draft, final)
