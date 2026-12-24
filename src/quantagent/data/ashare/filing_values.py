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

UNITS = {"元": 1.0, "千元": 1e3, "万元": 1e4, "百万元": 1e6, "百万": 1e6, "亿元": 1e8}
_UNIT_LINE = re.compile(r"(?:单位|币种|货币单位|金额单位)[:：]?[^\n]{0,24}?(百万元|百万|千元|万元|亿元|元)")
#: units written outside a 单位 line: "(人民币百万元)", "以人民币千元列示", "(千元)"
_LOOSE_UNIT = re.compile(r"(?:人民币|\()\s*(百万元|百万|千元|万元|亿元)")
#: a unit alone on its line above the table; normalising joins it to the words before it
_BARE_UNIT = re.compile(r"(?m)(?<=[\u4e00-\u9fff])(百万元|千元|万元|亿元)[ \t]*$")
#: no listed company reported total assets outside this range (CNY); a reading that
#: does has the wrong unit or the wrong row
_ASSET_RANGE = (1e7, 1e14)
_TWO_DECIMAL_CAP = {"revenue": 5e12, "net_profit_parent": 1e11, "operating_cash_flow": 1e11,
                    "total_assets": 5e12, "equity_parent": 5e12}
_OWNER = r"(?:归属于?|属于|归属)(?:于)?(?:本?(?:上市)?公司|母公司|本行|本集团|本?银行|发行人|挂牌公司)?(?:普通股|的)?(?:股东|所有者|权益持有人|股东及其他权益持有者)的?"
_LABELS = {
    "revenue": re.compile(r"(?<![其他业])营业(总)?收入"),
    # "扣除股份支付费用影响后的归属于…净利润" is another measure
    "net_profit_parent": re.compile(r"(?<!后的)(?<!后的归)" + _OWNER + r"净(?:利润|亏损|收益)|(?<![的后])净利润\(归属于母公司(?:普通股)?股东\)"),
    "operating_cash_flow": re.compile(r"(?<!每股)(?<!每股的)经营活动(?:所)?(?:产生|使用|\(使用\)/产生|产生/\(使用\)|产生\(使用\))?的?现金(?:流量)?(?:净流量|净额|流量净额|净流入)?(?:净额)?"),
    "total_assets": re.compile(r"(?<!流动)(?:资产总额|总资产|资产总计)(?!回报|收益|周转|报酬|贡献|净利|\s*[+/])"),
    "equity_parent": re.compile(_OWNER + r"(?:净资产|所有者权益|股东权益|权益)|所有者权益\(或股东权益\)|(?<!归属于母公司)(?<!少数)(?<!负债及)(?<!负债和)(?:所有者权益合计|股东权益合计|股东权益|所有者权益|净资产)(?![收回])"),
}
_GROWTH = (r"(?:20\d\d年)?(?:本?报告期|年初至本?报告期期?末?|7-9月|1-9月)?(?:[比较](?:上年|去年|20\d\d年)(?:同期)?|同比)(?:\(调整后\))?"
           r"(?:增减|变动|增长)?(?:变动)?(?:幅度|比例|率)?(?:\(%(?:/百分点)?\)|%)?")
_QUARTER = r"(?:本?报告期(?![末比])(?:(?:20\d\d年)?7-9月)?|第三季度(?!报)|(?:20\d\d年)?7-9月)"
_YEAR_TO_DATE = r"(?:年初至本?报告期(?:期?末)?(?!比)(?:(?:20\d\d年)?1-9月)?|前三季度|(?:20\d\d年)?1-9月)"
_BEFORE = "上年同期"
_YEAR_BEFORE = "上年初至(?:上年)?报告期期?末"
_ADJUSTED = "(?:调整前调整后|调整后调整前)"
#: headings of third-quarter tables and the columns they name: Q quarter, q the same quarter a
#: year earlier, N nine months, n the same nine months a year earlier, g growth rate
_Q3_HEADINGS = tuple((re.compile(heading), columns) for heading, columns in (
    (r"(?P<this>20\d\d)年7-9月(?P<last>20\d\d)年7-9月" + _GROWTH + r"20\d\d年1-9月20\d\d年1-9月" + _GROWTH, "QqgNng"),
    (_QUARTER + _GROWTH + r"(?P<this>20\d\d)年1-9月(?P<last>20\d\d)年1-9月" + _GROWTH, "QgNng"),
    (r"(?P<this>20\d\d)年1-9月(?P<last>20\d\d)年1-9月(?:" + _GROWTH + r"|增减(?:\(%\)|%)?)", "Nng"),
    (_QUARTER + _GROWTH + _YEAR_TO_DATE + _GROWTH, "QgNg"),
    (_YEAR_TO_DATE + _GROWTH + _QUARTER + _GROWTH, "NgQg"),
    (_QUARTER + _YEAR_TO_DATE + _GROWTH, "QNg"),
    (_QUARTER + _BEFORE + _GROWTH + _YEAR_TO_DATE + _BEFORE + _GROWTH, "QqgNng"),
    (_QUARTER + _BEFORE + _GROWTH + _YEAR_TO_DATE + _BEFORE + _GROWTH + (_ADJUSTED + "调整后") * 2, "QqqgNnng"),
    (_YEAR_TO_DATE + "(?:" + _YEAR_BEFORE + "|" + _BEFORE + ")" + _GROWTH, "Nng"),
    (_YEAR_TO_DATE + _YEAR_BEFORE + _GROWTH + _ADJUSTED, "Nnng"),
    ("年初至本?报告期期?末" + _GROWTH, "Ng"),
))
_ANY_HEADING = re.compile("年初至|上年同期|报告期|[17]-9月|上年度末|调整[前后]")
#: heading words directly in front of a match: it is only the second half of a longer heading
_HALF_HEADING = re.compile(r"(?:报告期(?!末)|季度(?!报)|[17]-9月|增减|变动|同期|调整[前后])\D{0,24}$")
#: a growth rate given in words: "增加 2.71 个百分点", "减少1,852,858.13元", "由正转负"
_WORDS = ("(?:同比|大幅|净额(?=增加|减少)|由正转负|由负转正|由盈转亏|由亏转盈|扭亏为盈|扭亏|转亏|转盈|增加|减少|增长|下降|上升"
          "|增亏|减亏|亏损|盈利)+")
_CELL = re.compile(r"(?P<open>\()?(?P<sign>[-－−–])?(?P<number>(?:\d{1,3}(?:[,，]\d{3})+|\d+)(?:\.\d+)?)"
                   r"(?P<percent>\s*[%％])?(?P<close>\))?(?P<after>\s*[%％])?|(?P<gap>~|—+|/)|(?P<dash>[-－−–])")
_SECTION = re.compile(r"主要(?:会计|财务)(?:数据|指标)|会计数据(?:和|及)财务指标|主要财务会计数据|财务概要")
_AMOUNT = re.compile(r"\(?[-－−–]?\d{1,3}(?:[,，]\d{3})+(?:\.\d{1,2})?\)?|\(?[-－−–]?\d+(?:\.\d+)?\)?")
_CJK = r"\u4e00-\u9fff（）()/、：:"


def normalise_text(text: str) -> str:
    """Rejoin labels that PDF extraction broke with spaces or line ends."""
    text = text.replace("（", "(").replace("）", ")").replace("，", ",").replace("\u3000", " ").replace("\xa0", " ")
    text = text.replace("亍", "于").replace("劢", "动")          # one PDF font prints 归属亍, 经营活劢
    # running page headers and page numbers interrupt rows that cross a page
    text = re.sub(r"(?m)^[^\n\d]{0,40}(?:19|20)\d{2} ?年(?:年度|半年度|第?[一三] ?季度)(?:季度)?报告(?:全文|正文|摘要)?[ \t]*$", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:第? ?\d{1,3} ?页? ?(?:/|共) ?\d{1,3} ?页?|\d{1,3}|\f)[ \t]*$", "", text)
    text = text.replace("\f", "\n")
    text = re.sub(r"[\u02c9\u00af](?=\s*\d)", "-", text)       # a macron printed as the minus sign
    text = re.sub(r"(?<=\d)[ \t]+(?=\))", "", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff()/])\s*(?=[\u4e00-\u9fff(/])", "", text)
    text = re.sub(r"\((?:净?亏损|净?流出|损失)[^()]{0,24}\)", "", text)          # (净亏损以"-"号填列)
    # digits split inside a thousands group ("18,936,396,1 55.42", "1,619,957\n,122.63")
    text = re.sub(r"(?<=\d)\s+(?=,\d{3})", "", text)
    text = re.sub(r"(?<=\d,)\s+(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(,\d)\s+(?=\d{2}[,.]\d)", r"\1", text)
    text = re.sub(r"(,\d{2})\s+(?=\d[,.]\d)", r"\1", text)
    # footnote marks: "注 1 56,868,309.80", and "201.50% 1 69,926,566.16 154.77% 1"
    text = re.sub(r"注 ?\d{1,2}(?=[ \n]+[-(]?\d{1,3},\d{3})|(?<=[\d%)])[ \n]*注 ?\d{1,2}(?=\s)", " ", text)
    text = re.sub(r"(?<=[%％])\s(\d)(?=\s-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\s+-?\d+(?:\.\d+)?[%％]\s\1(?!\S))", " ", text)
    # leading digits torn off a figure ("1 69,926,566.16", "-1 1,928,399.03"). After another
    # figure "-32 1,682,321,922.45" is a rate in whole percent and stays as it is
    # a zero right behind its label is this period's figure: "营业收入 0 19,328,619.60 -100.00%"
    text = re.sub(r"(?<![\d,.%])(?!(?<=[\u4e00-\u9fff)]\s)0)(\d) (?=\d{1,2},\d{3},\d{3})", r"\1", text)
    text = re.sub(r"(?<![\d,.%－−–-])(\d{2}) (?=\d,\d{3},\d{3})", r"\1", text)
    return re.sub(r"(?<=[\u4e00-\u9fff)])(\s*[-－−–]\d{2})\s(?=\d,\d{3},\d{3})", r"\1", text)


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
                yield m.start(), window


def parse_main_table(text: str, report_type: str) -> dict[str, dict]:
    """field -> {values, blind, label, unit, decimals, snippet}; values are in CNY."""
    clean = normalise_text(text)
    found: dict[str, dict] = {}
    for start, window in _sections(clean):
        unit_match = _UNIT_LINE.search(window[:600]) or _UNIT_LINE.search(window)
        unit_name = unit_match.group(1) if unit_match else None
        for field in FIELDS:
            if field in found:
                continue
            split = _split_label_row(window, field, report_type, unit_name)
            for label in sorted(_LABELS[field].finditer(window), key=lambda m: (_equity_rank(m.group(0)), m.start())):
                if split and split["blind"] is not None and label.start() > split["at"]:
                    break                          # the wrapped row stands above every other one
                rest = clean[start + label.end(): start + label.end() + 420]
                if _equity_rank(label.group(0)) == 1 and _NOT_PARENT_EQUITY.match(rest) or re.match(r"\s*为\s*-?\d", rest):
                    continue                       # a sentence, possibly about last year
                own = re.match(r"[\s]*\(?(?:人民币)?(百万元|千元|万元|亿元|元)(?:人民币)?\)?", rest)
                if not own and (unit_match is None or unit_match.start() > label.start()):
                    own = _BARE_UNIT.search(window[: label.start()])    # nearer than a unit line further down
                scale = UNITS[own.group(1) if own else unit_name or "元"]
                # the row ends where the next row label starts (3+ consecutive CJK
                # characters that are not a filler such as 不适用 / 个百分点)
                body = rest[own.end():] if own and own.string is rest else rest
                body = _plain_cells(body)
                stop = re.search(r"[\u4e00-\u9fff]{2,}", body)
                # a row longer than the excerpt ends in half a figure
                row = body[: stop.start()] if stop else body if len(rest) < 420 else re.sub(r"\S*$", "", body)
                tokens = _amounts(row)
                unit_known = True
                if scale == 1 and not own and tokens and tokens[0][2] == 0:
                    # whole numbers: yuan only if no larger unit is named around the table
                    loose = [m.group(1) for m in _LOOSE_UNIT.finditer(window[: label.start()])]
                    if loose and not unit_name:
                        scale = UNITS[loose[-1]]
                        unit_known = len({UNITS[u] for u in loose}) == 1
                    elif loose:
                        unit_known = False
                if scale > 1 and tokens:       # 千元/百万元 rows: percentages differ in decimals
                    money = [(v, d) for v, _, d in tokens if d == tokens[0][2]]
                else:
                    money = [(v, d) for v, is_money, d in tokens if is_money]
                if not money or not _is_table_row(body[: len(row) + 4], report_type, (len(money), len(tokens)), window[: label.start()]):
                    continue
                stated = bool(own or unit_name or scale > 1)
                blind = _choose(row, window[: label.start()], field, report_type, scale) if unit_known else None
                if blind is not None and not _believable_print(row, blind, scale, money[0][1], stated, field):
                    blind = None
                found[field] = {
                    "values": [v * scale for v, _ in money],
                    "decimals": [d for _, d in money],
                    "unit": scale, "unit_stated": stated,
                    "label": label.group(0), "snippet": (label.group(0) + rest)[:160],
                    "blind": None if blind is None else blind * scale,
                }
                break
            if field not in found and split:
                found[field] = split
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
        # whole numbers under "单位：元": 441,236,303 are thousands (601618.SH, 601390.SH, 600221.SH), unless cents are torn off
        whole = cell["unit"] == 1 and size < 1e9 and not any(cell["decimals"]) and not re.search(r"\d\s+\.\d", cell["snippet"])
        if size > cap or (field == "total_assets" and cell["blind"] is not None and (size < _ASSET_RANGE[0] or whole)):
            for other in (found.values() if field == "total_assets" else (cell,)):
                other["blind"] = None            # wrong assets: the whole table has the wrong unit
    assets = found.get("total_assets", {}).get("blind")
    equity = found.get("equity_parent", {}).get("blind")
    if assets and equity and equity > 1.2 * assets:   # one of the two is wrong (negative minorities explain a few percent)
        found["total_assets"]["blind"] = found["equity_parent"]["blind"] = None
    if "亏损" in found.get("net_profit_parent", {}).get("label", ""):
        found["net_profit_parent"]["blind"] = None      # 净亏损 1,236,592: the sign is in the label
    return found


def _equity_rank(label: str) -> int:
    """0 for the parent owners' row, 1 for equity without an owner (it may include minorities), 2 for ordinary shareholders only."""
    return 2 if re.match("归属于?(?:本行)?普通股.*(?:权益|净资产)$", label) else 1 if re.match("(?:所有者|股东)权益|净资产", label) else 0


#: equity without an owner that is not the parent's: a sentence, the balance sheet total, a broker's own risk table
_NOT_PARENT_EQUITY = re.compile(r"为?[^\u4e00-\u9fff]*(?:\d\s*元|负债[及和]|净资本|各项风险)")


def _plain_cells(body: str) -> str:
    """A table row without footnote marks, with empty cells and rates given in words as ``~``."""
    body = re.sub(r"\[注[^\]]{0,6}\]|\((?:注|说明)\s*\d*\)|注(?:\s?\d{1,2}(?![\d,.]))?|□|√", " ", body)
    body = re.sub(r"^\s*\(\d{1,2}\)(?=[\s|(]*\d)", " ", body)           # 净额(2) 95,026
    body = re.sub(r"\((?:元|万元|百万元|千元|人民币元|人民币)\)", " ", body)
    body = re.sub(r"(?:增加|增长|上升)\s*(?=\d[\d,.]*\s*[%％])", " ", body)
    body = re.sub(r"(?:减少|下降)\s*(?=\d[\d,.]*\s*[%％])", " -", body)
    number = r"[-－]?\d[\d,]*(?:\.\d+)?\s*"
    body = re.sub(rf"{_WORDS}\s*(?:{number}(?:万元|亿元|元|个?百分点|倍)|个?百分点)?|{number}个?百分点", " ~ ", body)
    return re.sub(r"不适用|-{2,}", " ~ ", body)


#: 归属于上市公司股 | its figures | possibly the running header and the number of the next page | 东的净利润
_SPLIT_ROW = re.compile(
    r"(归属于[\u4e00-\u9fff]{1,14})\s*((?:(?:\(?-?\d[\d,.%]*\)?(?=\s)|不适用|-{2,})\s*){1,8})"
    r"(?:[\u4e00-\u9fff()A-Z*]{4,40}\s*20\d\d\s*年[\u4e00-\u9fff]{0,8}报告(?:全文|正文|摘要)?\s*(?:\d{1,3}(?:\s*/\s*\d{1,3})?\s+)?)?"
    r"([\u4e00-\u9fff]{0,9}?(?:利润|润|资产|产|权益))")
_SPLIT_TAIL = {"net_profit_parent": re.compile(r"利?润$"), "equity_parent": re.compile(r"(?:资?产|权益)$")}


def _split_label_row(window: str, field: str, report_type: str, unit_name: str | None) -> dict | None:
    """The first row whose label wraps around its own numbers (归属于上市公司 -61,056.. 股东的净利润), as a cell of the
    main table with its place ``at`` in the window."""
    for m in _SPLIT_ROW.finditer(window) if field in _SPLIT_TAIL else ():
        label = m.group(1) + m.group(3)
        if "扣除" in label or not _SPLIT_TAIL[field].search(label) or not _LABELS[field].match(label):
            continue
        row = _plain_cells(m.group(2)) + " "
        tokens = _amounts(row)
        money = [(v, d) for v, is_money, d in tokens if is_money]
        if not money or not _is_table_row(row, report_type, (len(money), len(tokens)), window[: m.start()]):
            continue
        scale = UNITS[unit_name or "元"]
        blind = _choose(row, window[: m.start()], field, report_type, scale)
        if blind is not None and not _believable_print(row, blind, scale, money[0][1], bool(unit_name), field):
            blind = None
        return {"values": [v * scale for v, _ in money], "decimals": [d for _, d in money], "unit": scale,
                "unit_stated": bool(unit_name), "label": label, "snippet": m.group(0), "at": m.start(),
                "blind": None if blind is None else blind * scale}
    return None


def _income_statement_revenue(clean: str, report_type: str) -> dict | None:
    """Revenue from the consolidated income statement (old SSE Q1/Q3 templates omit it above)."""
    start = re.search(r"合并利润表", clean)
    while start:
        window = clean[start.start(): start.start() + 2500]
        row = re.search(r"营业(?:总)?收入((?:\s*\(?-?\d[\d,.]*\)?){1,4})(?![\d,.]|\s*(?:万元|亿元|百万元))", window)
        money = [(v, d) for v, ok, d in _amounts(row.group(1) + " ") if ok] if row else []
        if money and "第四季度" not in window[: row.start()]:
            unit_match = _UNIT_LINE.search(window[: row.start()])
            scale = UNITS[unit_match.group(1) if unit_match else "元"]
            blind = money[0][0] * scale
            if report_type == "q3":
                # 7-9月 | 上年7-9月 | 1-9月 | 上年1-9月
                ordered = re.search(r"7-9月.*7-9月.*1-9月.*1-9月", _squeeze(window[: row.start()]))
                blind = money[2][0] * scale if ordered and len(money) == 4 else None
            if blind is not None and not _believable_print(row.group(1), blind / scale, scale, money[0][1], bool(unit_match)):
                blind = None                 # whole numbers without a unit, or a figure cut in extraction
            return {"values": [v * scale for v, _ in money], "decimals": [d for _, d in money],
                    "unit": scale, "unit_stated": bool(unit_match), "label": row.group(0)[:6],
                    "snippet": row.group(0)[:160],
                    "blind": blind}
        start = re.compile(r"合并利润表").search(clean, start.end())
    return None


def _is_table_row(row: str, report_type: str, amounts: tuple[int, ...], header: str) -> bool:
    """False for running text (37,800万元; 减少净利润1,234.56元), for the by-quarter tables of an annual report and for
    a table that shows the effect of a changed accounting policy."""
    if re.search(r"\d\s*(?:万元|亿元|百万元)", row) or (
            re.search(r"\d\s*元", row) and re.search(r"(?:减少|增加|影响)[^,，。]{0,24}$", header)):
        return False
    last_heading = re.sub(r"\s+", "", header)[-400:].rsplit("比上年", 1)[-1]
    if "政策变更前" in last_heading or report_type == "annual" and "第一季度(调整" in last_heading:
        return False
    return not (report_type == "annual" and 4 in amounts and "第四季度" in last_heading)


_BROKEN_NUMBER = re.compile(r"\d,\d{4,}|(?:,\d{3}){5}|,\d{3}\.\d\d,\d{3}\.|\d,\d{1,2}(?!\d)|\.\d+\.\d|\d,(?!\d)|(?:\d[ ,.]+){8}")


def _believable_print(row: str, printed: float, scale: float, decimals: int, unit_stated: bool,
                      field: str = "revenue") -> bool:
    """False when the digits as printed contradict the unit, or the number was cut in extraction."""
    if _BROKEN_NUMBER.search(row):
        return False                   # "1,131573.46", "4,582,459.040.19", "102,865,826,"
    size = abs(printed)
    if decimals == 0 and not unit_stated and size:
        return False                   # whole numbers without any unit: yuan or thousands
    if 1e3 <= scale < 1e8 and size:    # a percentage, a footnote mark or a year instead of an amount
        return field in FLOW_FIELDS and _growth_fits(row, printed) or not (size < 1000 and decimals == 2 or decimals == 0 and (size < 100 or 1990 <= size <= 2035))
    return True


def _choose(row: str, header: str, field: str, report_type: str, scale: float) -> float | None:
    """The current-period cumulative figure of a row, in printed units, or None if not provable.

    The first figure is the current period everywhere except in third-quarter flow rows, where
    the quarter usually comes first. A row that contradicts its own growth rate is not read.
    """
    if report_type == "q3" and field in FLOW_FIELDS:
        return _nine_months(row, header, field, scale)
    torn = re.match(r"\s*[-－−–]\s+\d", row)
    if torn and field in ("revenue", "total_assets"):
        return None                    # "- 82,041.27": no revenue this year
    # "- 239,330,646": profit, cash flow and equity are never an empty cell, so the dash is a minus sign
    row = re.sub(r"(?<![\d%])[-－−–]\s+(?=\d)", "-", row)
    tokens = _amounts(row)
    if not tokens or not (scale > 1 or tokens[0][1]):
        return None                    # an unrecognised leading number: the column order is not known
    value = tokens[0][0]
    return None if _contradicts(row, value, scale) or torn and _growth_fits(row, -value) else value


def _growth_fits(row: str, value: float) -> bool:
    """True when ``value`` in the first cell reproduces a growth rate printed for one of the next two figures."""
    cells = _tokens(_mend(row))
    return bool(cells) and any(_growth_agrees((value, *cells[0][1:]), prior, rate) for prior in cells[1:3]
                               for rate in cells[2:] if prior[0] and rate is not prior and (rate[1] or rate[3]))


def _contradicts(row: str, value: float, scale: float) -> bool:
    """True when last year's figures and a growth rate are printed and no pair of them fits."""
    row = _mend(row)
    # a figure that lost its last digit to the next one: "3,619.2 525,439,567.19"
    for text in (row, re.sub(r"(,\d{3}\.\d) (\d)(?=\d{1,3}(?:,\d{3})+\.\d\d(?!\d))", r"\1\2 ", row)):
        cells = _tokens(text)
        at = next((i for i, cell in enumerate(cells) if abs(cell[0] - value) < 0.1), len(cells))
        later = cells[at + 1:]
        rates = [c for c in later if c[1] or c[3] and (scale > 1 or not c[2])]
        if not _far_off(value, [c for c in later if not c[1] and (scale > 1 or c[2])], rates):
            return False
    return True


def _squeeze(header: str) -> str:
    """A heading without blanks, with one spelling for the months (7~9月, 三个月 -> 7-9月)."""
    header = re.sub(r"\s+", "", header).replace("％", "%").replace("－", "-").replace("—", "-").replace("–", "-")
    header = header.replace("⾄", "至").replace("⽐", "比").replace("月份", "月")
    header = re.sub(r"(?<=[17])[~～∼至到](?=9月)", "-", header)
    header = re.sub(r"\((?:未经审计|经?已?重述)\)|[\u4e00-\u9fff]{2,24}公司20\d\d年第三季度报告(?:正文|全文)?", "", header)
    header = re.sub(r"[九9]个月", "1-9月", re.sub(r"[三3]个月", "7-9月", header))
    header = re.sub(r"截至(20\d\d年)9月30日止?([17]-9月)(?:期间)?", r"\1\2", header)
    return re.sub(r"\((?:(?:20\d\d年)?[17]-9|-)月\)", "", header)      # repeats what the words say


def _mend(row: str) -> str:
    """Rejoin cents and leading digits that the page layout tore off: "538 .14", "592. 40", "1 10.29%"."""
    row = re.sub(r"\s+", " ", row)
    row = re.sub(r"(\.\d\d)(?=\d{1,3}(?:,\d{3})+\.\d\d)", r"\1 ", row)      # two figures run together
    row = re.sub(r"(?<=,\d{3}) (?=\.\d{1,2}(?!\d))|(?<=,\d{3}\.) (?=\d{2}(?![\d,.%]))|(?<=,\d{3}\.\d) (?=\d(?![\d,.%]))", "", row)
    row = re.sub(r"(?<=\d) (?=\.\d+\)?[%％])|(?<=\d\.\d) (?=\d\)?[%％])", "", row)
    # not after "…,490." or "…,038.4": there the lone digits are cents
    return re.sub(r"(?:(?<=,\d{3} )|(?<=\.\d\d ))([-－−–]?\d{1,2}) (?=\d{1,2}(?:\.\d+)?\)?[%％]|\d{1,2}\.\d\d(?!\d))", r"\1", row)


def _cells(row: str, width: int) -> list[tuple[float | None, bool, bool, int]] | None:
    """The ``width`` cells of a row as (value, is a percentage, looks like money, decimals), or None.

    A dash standing alone is either an empty cell or the sign of the next figure. The number
    of cells decides: with every cell taken by a figure it can only be a sign.
    """
    found = list(_CELL.finditer(row))
    dashes = sum(m["dash"] is not None for m in found)
    if len(found) - dashes == width:
        signs = True
    elif len(found) == width:
        signs = False
    else:
        return None
    out: list[tuple[float | None, bool, bool, int]] = []
    negative = False
    for m in found:
        if m["number"] is None:
            if negative:
                return None                       # a sign with no figure after it
            if m["dash"] and signs:
                negative = True
            else:
                out.append((None, False, False, 0))
            continue
        value, percentage, money, decimals = _number(m)
        if negative and value < 0:
            return None
        out.append((-value if negative else value, percentage, money, decimals))
        negative = False
    return None if negative else out


def _tokens(row: str) -> list[tuple[float, bool, bool, int]]:
    return [_number(m) for m in _CELL.finditer(row) if m["number"]]


def _number(m: re.Match) -> tuple[float, bool, bool, int]:
    """(value, is a percentage, looks like money, decimals) of a printed figure."""
    digits = re.sub(r"[^\d.]", "", m["number"])
    value = float(digits)
    signed = m["sign"] or (m["open"] and m["close"])
    return (-value if signed else value, bool(m["percent"] or m["after"]),
            digits != m["number"] or not value or value >= 1e5 and not re.fullmatch(r"\d{6}", digits),
            len(digits.partition(".")[2]))


def _nine_months(row: str, header: str, field: str, scale: float) -> float | None:
    """Year-to-date figure of a third-quarter row, or None if heading and row do not prove it.

    The row must have the cells its heading names, or at least as many amounts as the heading
    has amount columns (rates may be missing, footnote marks may follow them). A figure that
    contradicts the printed growth, or nine months below the quarter in revenue, is not read.
    """
    header, row = _squeeze(header), _mend(row)
    columns = _named_columns(header)
    cells = _cells(row, 4)
    if field == "operating_cash_flow" and re.search("年初至|1-9月|前三季度", header):
        # the quarter's cash flow is not reported: "-- -- 95,026,000.00 12.5%"
        blank = _cells(row, 3) if cells is None else cells
        if blank and blank[0][0] is None and blank[1][0] is None:
            columns, cells = "QgNg", [*blank, (None, False, False, 0)][:4]
    if columns is None:
        return _proved_choice(row, header, scale)
    if cells is None or len(columns) != 4:
        cells = _cells(row, len(columns))
    rates = [cells[i] for i, n in enumerate(columns) if n == "g" and "N" in columns[:i]][:1] if cells else []
    if cells is None:
        figures = _tokens(row)
        cells = [c for c in figures if _is_amount(c, row, scale)]
        rates = [c for c in figures if c not in cells and (c[1] or c[3])]
        columns = columns.replace("g", "")
        if not cells or cells[0] is not figures[0]:
            return None                # a number of unknown meaning comes first
        if field == "operating_cash_flow" and len(cells) == 1 and columns in ("QN", "NQ"):
            columns = "N"
        elif columns[0] == "N" and len(cells) == len(columns) - 1 and any(
                _growth_agrees(cells[0], c, r) for c in cells[1:] for r in rates if c[0]):
            columns = columns[:-1]     # one adjusted figure less than the heading has
        if len(cells) != len(columns):
            return None
    figures = {name: [c for c, n in zip(cells, columns) if n == name] for name in "QNn"}
    current = figures["N"][0]
    if current[0] is None or current[1] or not (current[2] or scale > 1):
        return None
    if field == "revenue" and any(q[0] is not None and q[0] > current[0] for q in figures["Q"]):
        return None
    priors, rates = [c for c in figures["n"] if c[0]], [c for c in rates if c[0] is not None]
    flipped = (-current[0], *current[1:])
    if _far_off(current[0], priors, rates) or any(_growth_agrees(flipped, p, r) and not _growth_agrees(current, p, r)
                                                  for p in priors for r in rates):
        return None
    return current[0]


def _is_amount(cell: tuple, row: str, scale: float) -> bool:
    """True for a cell that can only be an amount; "-1,002.22" without a percent sign can be a rate."""
    value, percentage, money, _ = cell
    marked = "%" in row or "％" in row
    return not percentage and (money and (marked or scale > 1 or not value or abs(value) >= 1e5) or scale > 1 and marked)


def _named_columns(header: str) -> str | None:
    """The columns that the last heading before the row names, if it is one of the known ones."""
    for heading, columns in _Q3_HEADINGS:
        last = None
        for last in heading.finditer(header):
            pass
        if last is None or _ANY_HEADING.search(header, last.end()):
            continue
        if "this" in heading.groupindex and int(last["this"]) != int(last["last"]) + 1:
            continue
        if "Q" not in columns and _HALF_HEADING.search(header[: last.start()]):
            continue
        return columns
    return None


def _proved_choice(row: str, header: str, scale: float) -> float | None:
    """The same figure under a heading of the company's own making, or None.

    The heading must name the two periods in one order only. With last year's figures in the
    row, both blocks (quarter, nine months) must reproduce their printed growth rate.
    """
    heading = header[-260:]
    quarter = [m.start() for m in re.finditer(r"7-9月|本报告期(?![末比])|第三季度(?!报)", heading)]
    nine = [m.start() for m in re.finditer(r"1-9月|年初至本?报告期期?末(?!比)|前三季度", heading)]
    if not quarter or not nine:
        return None
    if max(quarter) < min(nine):
        nine_first = False
    elif max(nine) < min(quarter):
        nine_first = True
    else:
        return None
    cells = _cells(row, 4)
    if cells:
        current = cells[0 if nine_first else 2]
        rates = (cells[1], cells[3])
        if current[0] is None or current[1] or not (current[2] or scale > 1) or any(r[2] and not r[1] for r in rates):
            return None
        return current[0]
    for width in (6, 8):
        cells, half = _cells(row, width), width // 2
        if cells is None:
            continue
        for block in (cells[:half], cells[half:]):
            current, *priors, growth = block
            if current[0] is None or growth[0] is None or not growth[3] or current[1] \
                    or not any(p[0] and _growth_agrees(current, p, growth) for p in priors):
                return None
        return cells[0 if nine_first else half][0]
    return None


def _growth_agrees(current: tuple, prior: tuple, growth: tuple) -> bool:
    """True when the printed rate (in %) is the change from ``prior``, for either treatment of a loss."""
    value, before, printed = current[0], prior[0], growth[0]
    rounding = 0.5 * (10.0 ** -current[3] / abs(before) + 10.0 ** -prior[3] * abs(value) / before ** 2)
    slack = (0.6 * 10.0 ** -growth[3] if growth[3] else 1.0) + 100 * rounding + 2e-4 * abs(printed)
    change = 100 * (value - before)
    return min(abs(change / before - printed), abs(change / abs(before) - printed)) <= slack


def _far_off(value: float, priors: list[tuple], rates: list[tuple]) -> bool:
    """True when none of the printed rates can belong to the figures: one of them is misread.

    Companies round and use restated bases, so only a gap of more than 10 points (and a tenth
    of the rate) counts. Rates on a loss follow no common convention and prove nothing.
    """
    pairs = [(prior[0], rate[0]) for prior in priors for rate in rates if prior is not rate]
    return bool(pairs) and value > 0 and all(prior > 0 for prior, _ in pairs) and all(
        abs(100 * (value / prior - 1) - rate) > max(10.0, 0.1 * abs(rate)) for prior, rate in pairs)


def matches(value: float, printed: float, unit: float, decimals: int) -> bool:
    """True when ``printed`` is ``value`` rounded to the precision the row shows."""
    step = unit * 10.0 ** (-decimals)
    return abs(value - printed) <= max(0.51 * step, 1.0)
