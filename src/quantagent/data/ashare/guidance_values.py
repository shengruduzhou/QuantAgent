"""Guided net profit from the text of a cninfo earnings-guidance notice.

Needed because the vendor guidance table lists only companies that still exist
(2 of 40 sampled delisted names) and keeps one row per period, so a revision
replaces the guidance it revised.

``parse_guidance`` returns the guided year-to-date range in CNY, or None where the
notice gives none. Order of preference: an amount range next
to the net-profit label, a single amount, or a stated percentage change applied to
last year's profit (``basis`` says which).
"""

from __future__ import annotations

import re

_UNIT = {"元": 1.0, "千元": 1e3, "万元": 1e4, "万": 1e4, "百万元": 1e6, "亿元": 1e8, "亿": 1e8}
_LABEL = re.compile(r"(?:归属于?|属于)(?:本?(?:上市)?公司|母公司|本行|本集团)?(?:普通股)?(?:的)?(?:股东|所有者|权益持有人)?的?(?:合并)?净利润"
                    r"|归属于母公司的净利润|(?<![扣除后的非])净利润|(?<=年度)亏损金额")
_STOP = re.compile(r"基本每股收益|每股收益|扣除非经常|营业收入|业绩预告[^。]{0,8}审计|三、|四、|业绩变动原因|注[:：]")
_NUMBER = re.compile(r"(?P<word>亏损|盈利|亏|负)?[:：]?(?:人民币)?(?:约为?)?(?P<sign>-)?"
                     r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?P<unit>百万元|千元|万元|亿元|元|万|亿)?(?P<pct>%)?")
_CHANGE = re.compile(r"(?:增加|减少|增长|下降|上升|降低|增亏|减亏)(?:了|额|金额)?(?:约为?|人民币|:)*$")
_JOIN = re.compile(r"^(?:元|万元|亿元|%)?(?:左右)?(?:~|-|至|到|—)+(?:人民币)?(?:约)?$")
_REVISED = re.compile(r"(?:修正|更正|调整)后的?(?:预计)?(?:的)?(?:本期)?(?:业绩|预计|情况|归属|净利润|经营|公司|财务)")


_PERIOD_LINE = re.compile(r"(?:预告|报告|预计)的?(?:期间|时间)[:]?(.{8,60})")
_LAST_DAY = {3: 31, 6: 30, 9: 30, 12: 31}
_MONTHS = re.compile(r"(20\d{2})年(?:度)?\(?(?:0?1月?(?:份)?(?:1日)?[-~至到](?:20\d{2}年)?)(0?3|0?6|0?9|12)月")
_WORDS = ((6, re.compile(r"半年|中期|上半年")), (3, re.compile(r"[一1]季")), (9, re.compile(r"[三3]季")),
          (12, re.compile(r"年度|全年|年业绩|年年")))


def guidance_period(title: str, text: str = "") -> str | None:
    """Report period (ISO date) a guidance or flash notice is about."""
    clean = _normalise(text)
    line = _PERIOD_LINE.search(clean)
    for candidate in (_normalise(title), line[1] if line else "", clean[:600]):
        if hit := _MONTHS.search(candidate):
            month = int(hit[2])
            return f"{hit[1]}-{month:02d}-{_LAST_DAY[month]}"
        if year := re.search(r"(20\d{2})年?", candidate):
            rest = candidate[year.end() - 1: year.end() + 14]
            for month, pattern in _WORDS:
                if pattern.search(rest):
                    return f"{year[1]}-{month:02d}-{_LAST_DAY[month]}"
    return None


def _normalise(text: str) -> str:
    text = re.sub(r"(?<=\d)[ \t\n]+(?=-?\d)", "|", text)      # neighbouring table cells
    text = re.sub(r"\s+", "", text)
    text = text.translate(str.maketrans("－−–﹣，：（）％～〜∼．０１２３４５６７８９", "----,:()%~~~.0123456789"))
    text = re.sub(r"[—-]{2,}|—", "-", text)
    return re.sub(r"(.{4,24}?)\1{2,}", r"\1", text)     # bold text drawn three or more times


def _amounts(segment: str, prior: float | None, row_unit: str | None = None,
             losses: bool = False) -> list[tuple[int, str, list[float]]]:
    """(position, "money" | "percent", values) in reading order; a range is one item.

    An amount equal to last year's profit IS last year's profit: notices print it
    beside the guidance, in either column order, so it is recognised and dropped, except
    as one end of a range (0% to 30% growth starts at last year's profit). An amount
    after 增加/减少 is a change, not a level, and is dropped too.
    """
    def is_prior(token) -> bool:
        unit = token["unit"] or row_unit
        if prior is None or token["pct"] or not unit:
            return False
        scale = _UNIT[unit]
        value = float(token["num"].replace(",", "")) * scale
        return abs(value - abs(prior)) <= max(0.006 * abs(prior), 0.51 * min(scale, 1e4))

    tokens = [m for m in _NUMBER.finditer(segment)
              if segment[m.end(): m.end() + 1] not in tuple("年月日季倍")]
    out, i = [], 0
    while i < len(tokens):
        first = tokens[i]
        group = [first]
        if i + 1 < len(tokens):
            between = segment[first.end(): tokens[i + 1].start("num")]
            # "盈利:221万元亏损:-200": the dash after a new 亏损: is a sign, not a range
            new_cell = re.search(r"(?:亏损|盈利):(?:约为?)?-$", between)
            if "|" not in between and not new_cell and _JOIN.match(re.sub(r"亏损|盈利|亏|负|:|人民币|约", "", between)) \
                    and bool(first["pct"]) <= bool(tokens[i + 1]["pct"]):
                group.append(tokens[i + 1])
        i += len(group)
        if len(group) == 1 and is_prior(first):
            continue
        if not first["pct"] and _CHANGE.search(segment[: first.start()]):
            continue
        if any(g["pct"] for g in group):
            out.append((first.start(), "percent", [float(g["num"].replace(",", "")) / 100 for g in group]))
            continue
        unit = next((g["unit"] for g in reversed(group) if g["unit"]), row_unit)
        if unit is None:
            continue
        loss = losses or first["word"] in ("亏损", "亏", "负") or first["sign"] == "-"
        values = []
        for g in group:
            negative = loss if g is first else (
                g["word"] in ("亏损", "亏", "负") or (loss and g["word"] is None))
            value = float(g["num"].replace(",", "")) * _UNIT[g["unit"] or unit]
            values.append(-value if negative else value)
        out.append((first.start(), "money", values))
    return out


def parse_guidance(text: str, *, prior: float | None, revision: bool = False) -> dict | None:
    """``prior``: the same period's parent net profit one year earlier, as known then."""
    clean = _normalise(text)
    two_columns = re.search(r"修正前(?:的?[^。]{0,6})?修正后", clean)
    if revision and two_columns:
        clean = clean[two_columns.start():]
    elif revision:
        mark = next((m.start() for m in _REVISED.finditer(clean) if m.start() > 60), None)
        if mark is None:
            return None
        clean = clean[mark:]
    labels = []
    for label in _LABEL.finditer(clean):
        if re.search(r"上年同期业绩|去年同期业绩|同期业绩情况", clean[max(0, label.start() - 40): label.start()]):
            break                                    # only last year's figures from here on
        labels.append(label)
    # a row for the parent's shareholders outranks a plain 净利润 row above it
    for label in sorted(labels, key=lambda m: not m.group().startswith(("归属", "属于"))):
        segment = clean[label.end(): label.end() + 170]
        stop = _STOP.search(segment)
        segment = segment[: stop.start()] if stop else segment
        unit = re.match(r"(?:约)?[(:]*(?:单位[:]?)?(百万元|千元|万元|亿元|元)\)?", segment)
        items = _amounts(segment[unit.end():] if unit else segment, prior, unit[1] if unit else None,
                         losses=label.group().startswith("亏损"))
        money = [v for _, kind, v in items if kind == "money"]
        percent = [v for _, kind, v in items if kind == "percent"]
        ranges = [v for v in money if len(v) == 2]
        if money:
            current, basis = (ranges or money)[0], "amount"
            if revision and two_columns:             # 修正前 | 修正后
                if len(money) < 2:
                    continue
                current = money[1]
        elif percent and prior and prior > 0:
            context = clean[max(0, label.start() - 30): label.end() + 60]
            down = re.search(r"下降|减少|降低|下滑", context)
            if not down and not re.search(r"增长|上升|增加|增幅", context):
                continue
            current, basis = [prior * (1 + (-v if down else v)) for v in percent[0]], "percent_of_prior"
        else:
            continue
        return {"profit_lower": min(current), "profit_upper": max(current), "basis": basis,
                "snippet": clean[max(0, label.start() - 30): label.end() + 120]}
    return None
