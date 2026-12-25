"""The amounts behind the three quality figures, read from the statements printed in a periodic report.

Only the consolidated statements are read, never the summary table in front, and every amount must be a row of its
own statement. A row that is not found or carries fewer than two numbers yields nothing. The unit does not matter:
all three figures are ratios of amounts printed in one report.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from pathlib import Path

NUMBER = re.compile(r"[-−－(（]?\d{1,3}(?:[,，]\d{3})+(?:\.\d+)?[)）]?|[-−－(（]?\d+\.\d+[)）]?|(?<![\d.])[-−－]?\d{4,}(?![\d.])")
_OWNER = r"归属于?(?:于)?(?:本公司|本行|本集团|母公司|上市公司|公司)?(?:普通股)?(?:所有者|股东|的股东|的所有者)"
_LABELS = {
    "revenue": r"^(?:其中[:：]|[一1][、.．])?营业收入",
    "operating_cost": r"^(?:其中[:：]|减[:：]|[一二2][、.．])?营业成本",
    "net_profit": r"^(?:[一二三四五六七][、.．])?净利润(?!的)",
    "net_profit_parent": r"^(?:[(（]?[一二1-9][)）]?[、.．]?|其中[:：])?" + _OWNER + r"的?净(?:利润|亏损)",
    "equity": r"^" + _OWNER + r"(?:的)?(?:权益|所有者权益|股东权益)(?:[(（][^)）]*[)）])?(?:总额|总计|合计|小计)",
}
_BESIDE = re.compile(r"[(（][^)）]*[)）]|[-－—\d.、,，一二三四五六七八九十附注释元*]")      # note numbers and remarks beside a label
_TITLE = r"(?m)^[ \t\d一二三四五六七八九十、.．()（）]*(?:{names})[ \t]*(?:[(（](?:续|未经审计)[)）])?[ \t]*(?:[(（]续[)）])?[ \t]*$"
_BALANCE = re.compile(_TITLE.format(names="合并资产负债表|合并及(?:母)?公司资产负债表|合并财务状况表"))
_INCOME = re.compile(_TITLE.format(names="合并(?:年初到报告期末)?利润表|合并及(?:母)?公司利润表|合并年初至报告期末利润表"))
_NEXT = re.compile(_TITLE.format(names="母公司资产负债表|公司资产负债表|母公司利润表|公司利润表|合并(?:年初(?:到|至)报告期末)?现金流量表"))


def amount(text: str) -> float:
    negative = text[0] in "-−－(（"
    return (-1 if negative else 1) * float(re.sub(r"[^\d.]", "", text))


def _rows(section: str) -> list[tuple[str, list[float]]]:
    """(label, amounts) per printed row; a label broken over lines is joined up to the line that has the amounts."""
    rows, label = [], ""
    for line in section.splitlines():
        found = NUMBER.findall(line)
        text = re.sub(r"\s", "", line[: line.find(found[0])] if found else line)
        label = label + text if not re.match(r"^(?:[一二三四五六七八九十][、.．]|其中|减|加|[(（][一二三])", text) else text
        if found:
            rows.append((label, [amount(x) for x in found]))
            label = ""
        elif len(label) > 60:
            label = text
    return rows


def _pick(rows: list[tuple[str, list[float]]], name: str) -> list[float] | None:
    pattern = re.compile(_LABELS[name])
    for label, values in rows:
        # what stands before the label on its line belongs to an empty row above it
        for start in {0, *(m.start() for m in re.finditer("归属|营业|净利润|其中|减[:：]", label))}:
            found = pattern.match(label[start:])
            # an empty row (a trust company sells nothing) runs on into the label of the row below it
            if found and name in ("revenue", "operating_cost") and _BESIDE.sub("", label[start:][found.end():]):
                return None
            if found and 2 <= len(values) <= 4:
                # three: a note number stands first; four: group and company side by side
                return values[-2:] if len(values) < 4 else values[:2]
    return None


def read_statements(text: str) -> dict[str, float]:
    """Amounts of the year to date and both equities; a missing key was not readable."""
    out: dict[str, float] = {}
    for title, last_row, wanted in (
            (_BALANCE, r"负债(?:和|及)\s*(?:所\s*有\s*者|股\s*东)", ("equity",)),
            (_INCOME, r"综\s*合\s*收\s*益\s*总\s*额", ("revenue", "operating_cost", "net_profit", "net_profit_parent"))):
        # the statement is the last such title that has every row; one further on is its own continued page
        best: dict[str, list[float]] = {}
        for start in title.finditer(text):
            end = _NEXT.search(text, start.end())
            section = text[start.end(): end.start() if end else start.end() + 12000]
            if re.search(last_row, section):             # else a table that explains changes, not the statement
                rows = _rows(section)
                found = {name: values for name in wanted if (values := _pick(rows, name))}
                best = found if len(found) >= len(best) else best
        for name, values in best.items():
            if name == "equity":
                out["equity_end"], out["equity_begin"] = values
            else:
                out[name] = values[0]
    return out


def pdf_text(content: bytes) -> str:
    import logging

    import pypdf

    logging.getLogger("pypdf").setLevel(logging.ERROR)          # it reports every oddity of every page
    return "\n\f".join(page.extract_text() or "" for page in pypdf.PdfReader(io.BytesIO(content)).pages)


def full_reports(folder: Path) -> dict[tuple[str, str], tuple[str, str]]:
    """(code, quarter end) -> (announcement id, address) of the first complete report of June and September 2026."""
    best: dict[tuple[str, str], tuple] = {}
    for kind, quarter, title in (("semiannual", "2026-06-30", "半年度报告"), ("q3", "2026-09-30", "三季度报告")):
        for path in sorted(folder.glob(f"{kind}_2026-*.json.gz")):
            for row in json.loads(gzip.decompress(path.read_bytes()))["announcements"]:
                name = re.sub(r"\s|<[^>]+>", "", row["announcementTitle"]).replace("第三季度", "三季度")
                if title in name and "2026" in name.replace("二〇二六", "2026") and not re.search("摘要|英文|更正|修订|取消|提示|说明|公告$", name):
                    key, value = (row["secCode"], quarter), (
                        # of two put up at once under one title the smaller is the summary (600119, June 2026)
                        row["announcementTime"], -int(row.get("adjunctSize") or 0), str(row["announcementId"]), row["adjunctUrl"])
                    best[key] = min(best.get(key, value), value)
    return {key: value[2:] for key, value in best.items()}
