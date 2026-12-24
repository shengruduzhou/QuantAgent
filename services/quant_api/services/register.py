"""What waits for the owner, what the owner decided, and what research has registered.

configs/register.json is kept by hand, together with the work it describes. The deviations
of the blinded test come from the experiment ledger itself. A part that cannot be read is
None, never an empty list: "nothing waits for you" has to be known.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from services.quant_api.adapters.utils import read_json
from services.quant_api.config import ApiSettings

REGISTER = Path("configs/register.json")
LEDGER = Path("docs/research/ledgers/EXPERIMENT_LEDGER.md")
#: "- **D-F3 title（note）**" opens the entry of one deviation.
_DEVIATION = re.compile(r"^- \*\*(D-F\d+) (.+?)(?:（(.+)）)?\*\*", re.MULTILINE)


class RegisterService:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings

    def view(self) -> dict[str, Any]:
        record = read_json(self.settings.project_root / REGISTER)
        record = record if isinstance(record, dict) else {}
        decisions = record.get("decisions")
        return {
            "goal": record.get("goal"),
            "decisions": None if decisions is None else {
                "open": sorted((row for row in decisions if not row["answered"]), key=lambda row: row["asked"]),
                "answered": sorted((row for row in decisions if row["answered"]),
                                   key=lambda row: row["answered"], reverse=True)},
            "questions": record.get("questions"),
            "deviations": self._deviations(),
            "sourcePath": REGISTER.as_posix(),
            "deviationsPath": LEDGER.as_posix(),
        }

    def _deviations(self) -> list[dict[str, Any]] | None:
        try:
            text = (self.settings.project_root / LEDGER).read_text(encoding="utf-8")
        except (OSError, ValueError):
            return None
        return [{"id": number, "title": title, "note": note}
                for number, title, note in _DEVIATION.findall(text)] or None
