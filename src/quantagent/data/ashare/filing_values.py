"""First-reported headline values from the text of an original periodic report.

Every A-share periodic report opens with a 主要会计数据 table giving revenue, net
profit attributable to the parent, operating cash flow, total assets and parent
equity. The document published on the first announcement date is the only free
source of those values as first reported: every vendor table measured here keeps
the latest vintage.

``parse_main_table`` returns, per field, every amount printed on that row, plus a
*blind* choice of the current-period figure made from the table layout alone. A
row whose layout is ambiguous yields no blind choice; it is never guessed.
"""

from __future__ import annotations

import re

FIELDS = ("revenue", "net_profit_parent", "operating_cash_flow", "total_assets", "equity_parent")
FLOW_FIELDS = ("revenue", "net_profit_parent", "operating_cash_flow")

_UNITS = {"元": 1.0, "千元": 1e3, "万元": 1e4, "百万元": 1e6, "百万": 1e6, "亿元": 1e8}
_UNIT_LINE = re.compile(r"(?:单位|币种|货币单位|金额单位)[:：]?[^\n]{0,24}?(百万元|百万|千元|万元|亿元|元)")
#: units written outside a 单位 line: "(人民币百万元)", "以人民币千元列示", "(千元)"
_LOOSE_UNIT = re.compile(r"(?:人民币|\()\s*(百万元|百万|千元|万元|亿元)")
#: no listed company reported total assets outside this range (CNY); a reading that
#: does has the wrong unit or the wrong row
_ASSET_RANGE = (1e7, 1e14)
_TWO_DECIMAL_CAP = {"revenue": 5e12, "net_profit_parent": 1e11, "operating_cash_flow": 1e11,
                    "total_assets": 5e12, "equity_parent": 5e12}
_OWNER = r"(?:归属于?|属于|归属)(?:于)?(?:本?(?:上市)?公司|母公司|本行|本集团|本银行|发行人|挂牌公司)?(?:普通股|的)?(?:股东|所有者|权益持有人|股东及其他权益持有者)的?"
_LABELS = {
    "revenue": re.compile(r"(?<![其他业])营业(总)?收入"),
    "net_profit_parent": re.compile(_OWNER + r"净(?:利润|亏损|收益)"),
    "operating_cash_flow": re.compile(r"(?<!每股)(?<!每股的)经营活动(?:所)?(?:产生|使用|\(使用\)/产生|产生/\(使用\)|产生\(使用\))?的?现金(?:流量)?(?:净流量|净额|流量净额|净流入)?(?:净额)?"),
    "total_assets": re.compile(r"(?:资产总额|总资产|资产总计)(?!回报|收益|周转|报酬|贡献|净利|\s*[+/])"),
    "equity_parent": re.compile(_OWNER + r"(?:净资产|所有者权益|股东权益|权益)|所有者权益\(或股东权益\)|(?<!归属于母公司)(?:所有者权益合计|股东权益合计|股东权益|所有者权益|净资产)(?![收回])"),
}
_SECTION = re.compile(r"主要(?:会计|财务)(?:数据|指标)|会计数据(?:和|及)财务指标|主要财务会计数据")
_AMOUNT = re.compile(r"\(?[-－−–]?\d{1,3}(?:[,，]\d{3})+(?:\.\d{1,2})?\)?|\(?[-－−–]?\d+(?:\.\d+)?\)?")
_CJK = r"\u4e00-\u9fff（）()/、：:"


def normalise_text(text: str) -> str:
    """Rejoin labels that PDF extraction broke with spaces or line ends."""
    text = text.replace("（", "(").replace("）", ")").replace("，", ",").replace("\u3000", " ").replace("\xa0", " ")
    # running page headers and page numbers interrupt rows that cross a page
    text = re.sub(r"(?m)^[^\n\d]{0,40}(?:19|20)\d{2} ?年(?:年度|半年度|第?[一三] ?季度)(?:季度)?报告(?:全文|正文|摘要)?[ \t]*$", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:第? ?\d{1,3} ?页? ?(?:/|共) ?\d{1,3} ?页?|\d{1,3}|\f)[ \t]*$", "", text)
    text = text.replace("\f", "\n")
    text = re.sub(r"[\u02c9\u00af](?=\s*\d)", "-", text)       # a macron printed as the minus sign
    text = re.sub(r"(?<=\d)[ \t]+(?=\))", "", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff()/])\s*(?=[\u4e00-\u9fff(/])", "", text)
    # digits split inside a thousands group ("18,936,396,1 55.42", "1,619,957\n,122.63")
    text = re.sub(r"(?<=\d)\s+(?=,\d{3})", "", text)
    text = re.sub(r"(?<=\d,)\s+(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(,\d)\s+(?=\d{2}[,.]\d)", r"\1", text)
    text = re.sub(r"(,\d{2})\s+(?=\d[,.]\d)", r"\1", text)
    text = re.sub(r"(?<![\d,.%])(\d) (?=\d{1,2},\d{3},\d{3})", r"\1", text)
    text = re.sub(r"(?<![\d,.%])(\d{2}) (?=\d,\d{3},\d{3})", r"\1", text)
    return text


def _amounts(segment: str) -> list[tuple[float, bool, int]]:
    """(value, is_money, decimals) of each numeric token before the next label."""
    out = []
    for m in _AMOUNT.finditer(segment):
        tail = segment[m.end(): m.end() + 2].lstrip()
        if tail.startswith(("%", "％")):
            continue
        token = m.group(0)
        negative = bool(re.search(r"[-－−–]", token)) or (token.startswith("(") and token.endswith(")"))
        digits = re.sub(r"[^\d.]", "", token)
        if not digits or digits == ".":
            continue
        value = -float(digits) if negative else float(digits)
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        out.append((value, bool(re.search(r"[,，]", token)) or abs(value) >= 1e5 or value == 0, decimals))
    return out


def _sections(text: str):
    for m in _SECTION.finditer(text):
        window = text[m.start(): m.start() + 4200]
        if _LABELS["total_assets"].search(window) or _LABELS["revenue"].search(window):
            if len(re.findall(r"\d{1,3}(?:,\d{3})+", window)) >= 5:
                yield window


def parse_main_table(text: str, report_type: str) -> dict[str, dict]:
    """field -> {values, blind, label, unit, decimals, snippet}; values are in CNY."""
    clean = normalise_text(text)
    found: dict[str, dict] = {}
    for window in _sections(clean):
        unit_match = _UNIT_LINE.search(window[:600]) or _UNIT_LINE.search(window)
        unit_name = unit_match.group(1) if unit_match else None
        for field in FIELDS:
            if field in found:
                continue
            for label in _LABELS[field].finditer(window):
                rest = window[label.end(): label.end() + 420]
                own = re.match(r"[\s]*\(?(?:人民币)?(百万元|千元|万元|亿元|元)\)?", rest)
                scale = _UNITS[(own.group(1) if own else unit_name) or "元"]
                # the row ends where the next row label starts (3+ consecutive CJK
                # characters that are not a filler such as 不适用 / 个百分点)
                body = rest[own.end():] if own else rest
                body = re.sub(r"\(注\s*\d*\)", " ", body)
                body = re.sub(r"^\s*\(\d{1,2}\)(?=[\s|(]*\d)", " ", body)       # footnote mark: 净额(2) 95,026
                body = re.sub(r"\((?:元|万元|百万元|千元|人民币元|人民币)\)", " ", body)
                body = re.sub(r"不适用|增加|减少|下降|上升|个?百分点|增长|扭亏为盈|注\d*|□|√|-{2,}", " ~ ", body)
                stop = re.search(r"[\u4e00-\u9fff]{2,}", body)
                row = body[: stop.start()] if stop else body
                tokens = _amounts(row)
                unit_known = True
                if scale == 1 and not own and tokens and tokens[0][2] == 0:
                    # whole numbers: yuan only if no larger unit is named around the table
                    loose = [m.group(1) for m in _LOOSE_UNIT.finditer(window[: label.start()])]
                    if loose and not unit_name:
                        scale = _UNITS[loose[-1]]
                        unit_known = len({_UNITS[u] for u in loose}) == 1
                    elif loose:
                        unit_known = False
                if scale > 1 and tokens:       # 千元/百万元 rows: percentages differ in decimals
                    money = [(v, d) for v, _, d in tokens if d == tokens[0][2]]
                else:
                    money = [(v, d) for v, is_money, d in tokens if is_money]
                if not money or not _is_table_row(body[: len(row) + 4], report_type, len(money), window[: label.start()]):
                    continue
                # an unrecognised leading number means the column order is not known
                first_known = unit_known and (scale > 1 or tokens[0][1]) and _signs_and_order_provable(
                    row, field, report_type, [v for v, _ in money], window[: label.start()])
                header = window[: label.start()]
                blind = _blind_choice(field, report_type, [v * scale for v, _ in money], header) \
                    if first_known else None
                stated = bool(own or unit_name or scale > 1)
                if blind is not None and not _believable_print(row, blind / scale, scale, money[0][1], stated):
                    blind = None
                found[field] = {
                    "values": [v * scale for v, _ in money],
                    "decimals": [d for _, d in money],
                    "unit": scale, "unit_stated": stated,
                    "label": label.group(0), "snippet": (label.group(0) + rest)[:160],
                    "blind": blind,
                }
                break
            if field not in found and field in _SPLIT_TAIL:
                split = _split_label_row(window, field)
                if split:
                    scale = _UNITS[unit_name or "元"]
                    found[field] = {
                        "values": [v * scale for v, _ in split[0]], "decimals": [d for _, d in split[0]],
                        "unit": scale, "unit_stated": bool(unit_name), "label": split[1],
                        "snippet": split[2],
                        "blind": _blind_choice(field, report_type, [v * scale for v, _ in split[0]],
                                               window[: window.find(split[2])])}
        if len(found) == len(FIELDS):
            break
    if found.get("revenue", {}).get("blind") is None:
        revenue = _income_statement_revenue(clean, report_type)
        if revenue and (revenue["blind"] is not None or "revenue" not in found):
            found["revenue"] = revenue
    for field, cell in found.items():
        size = abs(cell["blind"] or 0)
        # yuan with two decimals under a 千元/万元 heading reads thousands of times too large
        cap = _TWO_DECIMAL_CAP[field] if cell["unit"] in (1e3, 1e4) and cell["decimals"][0] == 2 else _ASSET_RANGE[1]
        if size > cap or (field == "total_assets" and cell["blind"] is not None and size < _ASSET_RANGE[0]):
            for other in (found.values() if field == "total_assets" else (cell,)):
                other["blind"] = None            # wrong assets: the whole table has the wrong unit
    if "亏损" in found.get("net_profit_parent", {}).get("label", ""):
        found["net_profit_parent"]["blind"] = None      # 净亏损 1,236,592: the sign is in the label
    return found


_SPLIT_TAIL = {"net_profit_parent": re.compile(r"利?润$"), "equity_parent": re.compile(r"(?:资?产|权益)$")}


def _split_label_row(window: str, field: str):
    """A row whose label wraps around its own numbers (归属于上市公司 -61,056.. 股东的净利润)."""
    for m in re.finditer(r"(归属于[\u4e00-\u9fff]{2,14})\s*((?:\(?-?\d[\d,.%]*\)?\s+){1,6})([\u4e00-\u9fff]{0,9}?(?:利润|润|资产|产|权益))", window):
        label = m.group(1) + m.group(3)
        if "扣除" in label or not _SPLIT_TAIL[field].search(label) or not _LABELS[field].match(label):
            continue
        money = [(v, d) for v, is_money, d in _amounts(m.group(2) + " ") if is_money]
        if money:
            return money, label, m.group(0)
    return None


def _income_statement_revenue(clean: str, report_type: str) -> dict | None:
    """Revenue from the consolidated income statement (old SSE Q1/Q3 templates omit it above)."""
    start = re.search(r"合并利润表", clean)
    while start:
        window = clean[start.start(): start.start() + 2500]
        row = re.search(r"营业(?:总)?收入((?:\s*\(?-?\d[\d,.]*\)?){1,4})", window)
        money = [(v, d) for v, ok, d in _amounts(row.group(1) + " ") if ok] if row else []
        if money:
            unit_match = _UNIT_LINE.search(window[: row.start()])
            scale = _UNITS[unit_match.group(1) if unit_match else "元"]
            blind = money[0][0] * scale
            if report_type == "q3":
                # 7-9月 | 上年7-9月 | 1-9月 | 上年1-9月
                head = re.sub(r"\s+", "", window[: row.start()]).replace("－", "-").replace("—", "-")
                ordered = re.search(r"7-9月.*7-9月.*1-9月.*1-9月", head)
                blind = money[2][0] * scale if ordered and len(money) == 4 else None
            return {"values": [v * scale for v, _ in money], "decimals": [d for _, d in money],
                    "unit": scale, "unit_stated": bool(unit_match), "label": row.group(0)[:6],
                    "snippet": row.group(0)[:160],
                    "blind": blind}
        start = re.compile(r"合并利润表").search(clean, start.end())
    return None


def _is_table_row(row: str, report_type: str, amounts: int, header: str) -> bool:
    """False for running text (37,800万元) and for the by-quarter table of an annual report."""
    if re.search(r"\d\s*(?:万元|亿元|百万元)", row):
        return False
    return not (report_type == "annual" and amounts == 4 and "第四季度" in re.sub(r"\s+", "", header)[-400:])


_BROKEN_NUMBER = re.compile(r"\d,\d{4,}|\d,\d{1,2}(?!\d)|\.\d+\.\d|\d,(?!\d)")


def _believable_print(row: str, printed: float, scale: float, decimals: int, unit_stated: bool) -> bool:
    """False when the digits as printed contradict the unit, or the number was cut in extraction."""
    if _BROKEN_NUMBER.search(row):
        return False                   # "1,131573.46", "4,582,459.040.19", "102,865,826,"
    size = abs(printed)
    if decimals == 0 and not unit_stated and size:
        return False                   # whole numbers without any unit: yuan or thousands
    if 1e3 <= scale < 1e8 and size:    # a percentage, a footnote mark or a year instead of an amount
        return not (size < 1000 and decimals == 2 or decimals == 0 and (size < 100 or 1990 <= size <= 2035))
    return True


def _signs_and_order_provable(row: str, field: str, report_type: str, values: list[float], header: str) -> bool:
    """False when a detached minus or the row's own growth rate contradicts the assumed reading."""
    if re.search(r"(?<![\d%])[-－−–]\s+\d", row):
        return False                   # "- 239,330,646": a minus sign, or an empty cell before a figure
    if report_type != "q3" or field not in FLOW_FIELDS or len(values) != 2 or not values[1]:
        return True
    if _blind_choice(field, report_type, values, header) != values[1]:
        return True
    if abs(values[1]) < 1e-3 * abs(values[0]):
        return False                   # the second number is a percentage printed with a separator
    growth = (values[0] / values[1] - 1) * 100 * (1 if values[1] > 0 else -1)
    printed = [float(x) for x in re.findall(r"-?\d+\.\d+(?=\s|%|$)", row.replace(",", ""))]
    return not any(abs(x - growth) < 0.06 for x in printed)       # columns are current | prior year


def _blind_choice(field: str, report_type: str, values: list[float], header: str) -> float | None:
    """Current-period cumulative value from column order alone, or None if unclear.

    Column order is current period first everywhere except Q3 flow rows, where the
    quarter (本报告期 / 7-9月) can precede the year-to-date figure.
    """
    if report_type != "q3" or field not in FLOW_FIELDS:
        return values[0]
    header = re.sub(r"\s+", "", header).replace("－", "-").replace("—", "-").replace("–", "-")
    header = re.sub(r"\d{4}年(?=[17]-9月)", "", header)
    quarter = max(header.rfind("本报告期"), header.rfind("报告期("),
                  header.rfind("报告期比上年同期增减(%)年初至"), header.rfind("7-9月"))
    ytd = max(header.rfind("年初至报告期"), header.rfind("1-9月"), header.rfind("年初到报告期"),
              header.rfind("年初至本报告期"))
    if ytd < 0:
        return None
    heading = header[max(0, min(p for p in (quarter, ytd) if p >= 0) - 120):]
    has_quarter = bool(re.search(r"本报告期(?!末)(?!比)|7-9月|报告期\(7|报告期比上年同期增减\(?%?\)?年初至", heading))
    if not has_quarter:
        return values[0]
    if re.search(r"调整[前后]|上年同期\s*(?!增减)", re.sub(r"[比较]上年同期(?:期末)?(?:增减|变动|增长)?", "", heading)):
        return None                    # prior-period columns interleaved: order not provable
    if field == "operating_cash_flow":
        return values[0] if len(values) == 1 else values[-1] if len(values) == 2 else None
    return values[1] if len(values) == 2 else None


def matches(value: float, printed: float, unit: float, decimals: int) -> bool:
    """True when ``printed`` is ``value`` rounded to the precision the row shows."""
    step = unit * 10.0 ** (-decimals)
    return abs(value - printed) <= max(0.51 * step, 1.0)
