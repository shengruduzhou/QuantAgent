"""The last digits of a figure that a filing prints on the next line.

``filing_values`` reads "701,436,038." and loses the "82" under it: a line of one to three digits is a page number to it.
Here the rest is joined in the text of the filing and the same reader reads it again. Its answer counts only when it is
the old figure with more decimals; the digits before the dot, and every figure that was not read, stay as they are.

A page number alone on the next line looks the same and would be taken for the decimals: only another source can tell. Of the
2,852 figures completed up to 2025-08-29 the vendor has 2,480 with the same whole yuan, and 2,479 of them with the same cents.
"""
from __future__ import annotations

import re

from quantagent.data.ashare.filing_values import normalise_text, parse_main_table
from quantagent.data.ashare.slow_characteristics import READINGS

_LINE_END = r"[ \t]*\n\s*"
#: one figure ends the line and the next line begins with what it lacks of its two decimals, not with words ("12月31日", "10、")
_RULES = {name: re.compile(first + _LINE_END + rest + r"(?![\d,.]|\s*[%％]|[^\S\n]*[、\u4e00-\u9fff])") for name, first, rest in (
    ("after the dot", r"(^|[^\d,.]|\n)([-(]?\d{1,3}(?:,\d{3})+\.)", r"(\d{2})"),
    ("after the first decimal", r"(^|[^\d,.]|\n)([-(]?\d{1,3}(?:,\d{3})+\.\d)", r"(\d)"),
    ("before the dot", r"(^|[^\d,.]|\n)([-(]?\d{1,3}(?:,\d{3})+)", r"(\.\d{1,2})"))}
LEFT = "left: the rest is not on the next line"


def _read(text: str, report_type: str) -> dict[str, dict]:
    return {f: c for f, c in parse_main_table(text, report_type).items() if f in READINGS and c["blind"] is not None}


def _ends_open(clean: str, cell: dict) -> bool:
    """True when the chosen figure is printed with a dot and nothing after it."""
    printed = f"{abs(cell['blind']) / cell['unit']:,.0f}"
    at = clean.find(cell["snippet"])
    return at >= 0 and re.search(rf"(?<![\d,.]){re.escape(printed)}\.(?!\d)", clean[at: at + 700]) is not None


def completed(text: str, report_type: str) -> dict[str, dict]:
    """field -> {printed: the figure as read now, value: with its rest or None, how}, for figures broken over a line end."""
    text = text.replace("，", ",")
    now, out = _read(text, report_type), {}
    if not now:
        return out
    for how, rule in _RULES.items():
        if not rule.search(text):
            continue
        for field, cell in _read(rule.sub(r"\1\2\3 ", text), report_type).items():
            if field in now and field not in out:
                old, new = now[field]["blind"], cell["blind"]
                if old * new > 0 and 0 < abs(new) - abs(old) < cell["unit"] == now[field]["unit"]:
                    out[field] = {"printed": old, "value": new, "how": how}
    clean = normalise_text(text)
    return out | {f: {"printed": c["blind"], "value": None, "how": LEFT} for f, c in now.items() if f not in out and _ends_open(clean, c)}


__all__ = ["LEFT", "completed"]
