"""What waits for the owner, what the owner decided, and what research has registered.

configs/register.json is kept by hand, together with the work it describes. Which deviations
of the blinded test exist is read from the experiment ledger; the register says them in plain
words. A part that cannot be read is None, never an empty list: "nothing waits for you" has to be known.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from services.quant_api.adapters.backtests import BacktestAdapter
from services.quant_api.adapters.standing import REGISTER
from services.quant_api.adapters.utils import read_json
from services.quant_api.config import ApiSettings

LEDGER = Path("docs/research/ledgers/EXPERIMENT_LEDGER.md")
#: "- **D-F3 title（note）**" opens the entry of one deviation.
_DEVIATION = re.compile(r"^- \*\*(D-F\d+) (.+?)(?:（(.+)）)?\*\*", re.MULTILINE)


class RegisterService:
    def __init__(self, settings: ApiSettings, backtests: BacktestAdapter) -> None:
        self.settings = settings
        self.backtests = backtests

    def view(self) -> dict[str, Any]:
        record = read_json(self.settings.project_root / REGISTER)
        record = record if isinstance(record, dict) else {}
        decisions, questions = record.get("decisions"), record.get("questions")
        # The list is newest first, so of two runs of one experiment the newer one stays.
        judged = {run["preregistration"]["experiment"]: run["id"] for run in reversed(self.backtests.list()) if run["preregistration"]}
        return {
            "goal": record.get("goal"),
            "decisions": None if decisions is None else {
                # What can be lost by waiting comes first, by its day; the rest in the order it was asked.
                "open": sorted((row for row in decisions if not row["answered"]), key=lambda row: (row.get("neededBy", "9999"), row["asked"])),
                "answered": sorted((row for row in decisions if row["answered"]),
                                   key=lambda row: row["answered"], reverse=True)},
            # "name" is a field the translation leaves as it is (language.py), so the short name of a study goes out as its title.
            "questions": None if questions is None else [{**row, "title": row.get("name"), "backtestId": judged.get(row["id"])} for row in questions],
            "deviations": self._deviations(record.get("deviations") or []),
            "sourcePath": REGISTER.as_posix(),
            "deviationsPath": LEDGER.as_posix(),
        }

    def _deviations(self, plain: list[dict[str, str]]) -> list[dict[str, Any]] | None:
        words = {row["id"]: row for row in plain}
        try:
            text = (self.settings.project_root / LEDGER).read_text(encoding="utf-8")
        except (OSError, ValueError):
            return None
        return [words.get(number, {"id": number, "title": title, "note": note})
                for number, title, note in _DEVIATION.findall(text)] or None
