"""Profit figures of earnings previews (业绩预告) and flash results (业绩快报) as the notice itself prints them.

Vendor tables list only companies that still exist and keep one row per period, so a
revision replaces the figure it revised. The text of each notice is the only source of
what was said on its own day, for delisted and surviving names alike.

``notice_kind`` and ``notice_period`` say what a notice is and which period it is about.

``read_preview`` returns the year-to-date profit range in CNY that the notice states for
the company's own shareholders, the stated growth range, and the words it was read from.
Nothing outside the notice is used except ``prior``, last year's first-reported profit as
known on the day: it tells which table cell is last year's, and turns a stated growth
into an amount when the notice does not print last year's profit itself.

``read_flash`` returns revenue, owners' profit, total assets and owners' equity of the
table of a flash result, and for each whether it reproduces the growth printed beside it.

A figure that cannot be told is missing; it is never guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

UNITS = {"元": 1.0, "千元": 1e3, "万元": 1e4, "万": 1e4, "百万元": 1e6, "百万": 1e6, "亿元": 1e8, "亿": 1e8}
_UNIT = r"百万元|千元|万元|亿元|百万|元|万|亿"

_OWNER = (r"归?属于?(?:本|母|挂牌|上市)*(?:公司|银行|本行|集团)?(?:的)?(?:普通股|全体)?(?:的)?(?:股东|所有者|权益持有[人者])"
          r"(?:的)?(?:未经审计的)?(?:合并)?(?:的)?(?:净利润|净亏损|净利)|归属?于?母公司(?:的)?(?:净利润|净亏损)")
#: the owners' profit, any net profit, and a bare statement that so much is earned or lost
_LABELS = (re.compile(_OWNER),
           re.compile(r"(?<!除后的)(?<!损益的)(?<!损益后)(?<!非经常性)(?:累计)?净(?:利润|亏损)"),
           re.compile(r"(?:亏损|盈利)(?=[^。;,|]{0,10}\d)"),
           re.compile(r"业绩(?=[^。;,]{0,24}(?:增长|增加|上升|下降|减少)[^。;,\d]{0,10}\d)"))
_NOT_OWN = re.compile(r"扣除|扣非|非经常|每股|营业(?:总)?收入|营业利润|利润总额|总资产|净资产|单季度")
#: where the statement about this period ends
_END = re.compile(r"(?:[二三]、|\([二三]\)|\d、)(?:上年|去年)(?:度|\([^)]{0,12}\))?同期|[二三四]、\(?20\d\d年[^。]{0,12}?(?:业绩|净利润)"
                  r"|(?:预)?审计情况|变动(?:的)?原因|(?:本次|本期|上述|本|以上|所|次)(?:所)?(?:预计|业绩|预告)[^。;]{0,16}(?:未经|经过?|注册会计师)"
                  r"|注册会计师|[二三四五]、|\([二三四]\)(?:注册|上年|每股)|原因(?:说明|是|为|:)")
_START = re.compile(r"(?:本期|本次|本报告期)(?:的)?业绩(?:的)?(?:预计|预告|情况)|预计(?:的)?(?:公司)?(?:本期|本报告期|20\d\d年)[^。]{0,10}(?:业绩|情况)"
                    r"|业绩预[告计](?:的)?(?:情况|类型|期间)|预告期间|预计(?:的)?(?:经营)?业绩")
_EARLIER = re.compile(r"(?:前次|前期|上次|原|此前|原先|已披露的?)(?:的)?(?:业绩)?(?:预告|预计|披露|公告|预测|业绩)|修正前|更正前|调整前(?!上年)")
_LATER = re.compile(r"实际(?:经营)?(?:业绩|完成)情况|(?:修正|更正|调整|变更)(?:后|为|如下)|现(?:将|预计|对|更正)|本次(?:业绩)?(?:预计|修正|预告)|(?<!次)(?<!期)业绩预告情况表|预计的(?:本期|本报告期)?(?:经营)?业绩")
_TWO_COLUMNS = re.compile(r"(?:修正|更正|变更|原预告|原业绩预告)(前|后)?(?:的)?[^。;:,\d业项增幅]{0,10}?(?:修正|更正|调整|变更)(前|后)(?!的预计|的业绩)")

# A repeat inside a repeat must read any text in one way only (possessive ``++`` or ``*+``): notices hold
# long runs of digits and dots, and every second way of reading a run doubles the time.
_NUMBER = re.compile(r"(?P<open>\()?(?P<sign>[-－])?(?P<open2>\()?(?P<num>\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+|,\d\d(?!\d))?|\d{1,3}(?:,\d{3})*,(?:\d\d|\d{4,5})(?:\.\d+|(?=万元))|\d{1,3}(?:,\d{3})+(?:\.\d+|,\d\d(?!\d))?|\d+(?:\.\d+)?)(?P<close>\))?"
                     rf"(?P<unit>{_UNIT})?(?P<pct>%)?")
_GLUE = re.compile(r"^(?:\((?:含|不含)\)|人民币|约为?|左右|亏损|盈利|净亏损|同比|增长|下降|上升|减少|增加|下滑|降低|增幅|降幅|:|为|负|亏|增|降|减|之?间)*+$")
_LOSS = re.compile(r"亏损|净亏|负|亏(?!为)")
_GAIN = re.compile(r"盈利|净赚|盈余")
_DOWN = re.compile(r"下降|减少|降低|下滑|降幅|减幅|下跌|下调|降")
_UP = re.compile(r"增长|上升|增加|增幅|提高|上涨|增|升")
_LEAST = re.compile(r"以上|不低于|不少于|不小于|至少|(?<!不)(?<!不会)(?<!未)(?:超过|大于|高于|逾)")
_MOST = re.compile(r"以下|不超过|不会超过|未超过|不高于|不大于|不足|以内|不多于|(?<!不)(?:小于|低于)")
_CN = {c: i for i, c in enumerate("零一二三四五六七八九")} | {c: i for i, c in enumerate("零壹贰叁肆伍陆柒捌玖")} | {"两": 2, "〇": 0}
_CN_NUMBER = re.compile(r"[一二两三四五六七八九壹贰叁肆伍陆柒捌玖][零一二两三四五六七八九十百千壹贰叁肆伍陆柒捌玖拾佰仟]*(?=[万亿]元)")
_CN_TENS = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000}


def _chinese(m: re.Match) -> str:
    total, digit = 0, 0
    for c in m.group():
        if c in _CN_TENS:
            total, digit = total + (digit or 1) * _CN_TENS[c], 0
        else:
            digit = _CN[c]
    return str(total + digit)


def normalise(text: str) -> str:
    """One line without blanks; ``|`` stands between two numbers that were separate cells."""
    text = text.translate(str.maketrans("－−–﹣‐‑﹣，：（）％﹪～〜∼．０１２３４５６７８９ＯO；[]【】﹐",
                                        "-------,:()%%~~~.0123456789〇〇;()()," ))
    text = re.sub(r"(?<=[\d.,%~-])_+|(?<!_)_+(?=[\d.,%~-])", "", text)
    text = re.sub(r"%\s*%+", "%", text)
    text = re.sub(r"(?<=\d)[ \t\xa0]+(?=[.,]\d)|(?<=\d[.,])[ \t\xa0]+(?=\d)", "", text)
    text = re.sub(r"(?<=\d)[ \t\n\r\xa0]+(?=-?\d)", "|", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"([^\d%|.*]{1,24}?)\1{2,}", r"\1", text)          # bold text drawn three or more times
    text = re.sub(r"[—―─－]+|~+", "~", text)
    text = re.sub(r"(?<=[\d%元万亿])--(?=\d)", "~~", text)
    text = re.sub(r"(?<=[至到~约:])-{2,}(?=\d)", "-", text)
    text = re.sub(r"(?<=[\d%元万亿])--(?=约|人民币|盈|亏)", "~", text)
    text = re.sub(r"(?<!\d)2\|?0\|?(\d)\|?(\d)\|?(?=年|\.\d\d\.\d)", r"20\1\2", text)
    text = re.sub(r"(?<!\d)(20\d\d)[./](0?[1-9]|1[0-2])[./](0\|?[1-9]|[12]\d|3[01]|[1-9])(?!\d)[日.]?", r"\1年\2月\3日", text)
    text = re.sub(r"注:(?:上述|表中|本公告)?净利润[均系]?指归属于[^。;:]{2,12}的净利润[。;]?", "注:", text)
    text = re.sub(r"(?<=\d)\|(?=\d[年月日])|(?<=\d\.\d)\|(?=\d(?:万|亿|元|%))", "", text)
    text = re.sub(r"(?<![\d|,.])\d(?:\|\d){2,}(?=万|亿|元)", lambda m: m.group().replace("|", ""), text)
    return _CN_NUMBER.sub(_chinese, text)


@dataclass
class Item:
    """One amount or one range, as printed."""

    start: int
    end: int
    kind: str                                   # money | percent
    values: list[float]
    change: bool = False                        # an increase or decrease, not a level
    signed: bool = False                        # a sign or 亏损/盈利 was printed with it
    loose: bool = False                         # joined by a dash that may be the second one's minus sign
    side: str = ""                              # least | most: an open range
    printed: float = 0.0                        # half a unit of the last printed digit


@dataclass
class Reading:
    lower: float | None = None
    upper: float | None = None
    growth_lower: float | None = None
    growth_upper: float | None = None
    basis: str | None = None                    # amount | change | growth
    prior: float | None = None
    status: str = "TEXT_ONLY"
    quote: str = ""
    notes: list[str] = field(default_factory=list)


def _value(m: re.Match) -> float:
    return float(re.sub(r",(?=\d\d$)", ".", m["num"]).replace(",", ""))


def items_of(text: str, unit: str | None = None) -> list[Item]:
    """Amounts and percentages of ``text`` in reading order; ``unit`` is that of bare numbers."""
    tokens = [m for m in _NUMBER.finditer(text)
              if (m["unit"] or m["pct"] or not re.match(r"[年月日季倍家个股号届次条名项、]", text[m.end(): m.end() + 1]))
              and not (m["unit"] == "元" and text[m.end(): m.end() + 1] == "/")
              and not (m["unit"] in ("万", "亿") and re.match(r"[股吨套台平千瓦只]", text[m.end(): m.end() + 1]))]
    in_yuan = [m for m in tokens if not m["unit"] and not m["pct"] and not unit and re.search(r"\.\d\d$", m["num"]) and _value(m) >= 1e5]
    out: list[Item] = []
    bare = None                                               # a second end whose dash is the joint
    i, last = 0, 0
    while i < len(tokens):
        a, b = tokens[i], None
        if i + 1 < len(tokens):
            n = tokens[i + 1]
            gap = text[a.end(): n.start()]
            dash = n["sign"] and gap == "" and not n["open"]
            worded = re.search(r"(?:亏损|盈利)约?:?约?$", text[max(0, a.start() - 5): a.start()])
            if a["unit"] in ("万", "亿") and gap == "" and not n["sign"] and n["unit"] == a["unit"] + "元":
                gap = "~"                                     # the joint was lost between 万 and the next figure
            if n["sign"] and gap == "|" and not a["unit"] and not a["sign"] and (not unit or worded):
                dash, gap = True, ""
                bare = n
            if (dash and gap == "" and a["unit"] and n["unit"] and not a["pct"] and not a["sign"] and _value(a) > 1.5 * _value(n)
                    and not re.search(r"亏损|盈利|负|约?(?:下降|减少|上升|增长)", text[max(0, a.start() - 8): a.start()])):
                dash, gap = False, "|"                        # a falling pair without a word: two cells, the second a loss
            in_cents = n["unit"] == "元" and a["unit"] not in (None, "元") and _value(n) >= 1e5
            if (n in in_yuan and a["unit"] or in_cents) and dash:
                dash, gap = False, "|"
            joint = re.search(r"~|至|到|-(?=\D*$)", gap) if len(gap) <= 80 else None
            rest = gap if dash else gap[: joint.start()] + gap[joint.end():].lstrip("~") if joint else None
            alike = bool(a["pct"]) <= bool(n["pct"]) and not (a["unit"] and n["pct"]) and (a["pct"] or n["pct"] or (a["unit"] or n["unit"] or unit))
            if rest is not None and alike and _GLUE.match(rest) and not re.search(r"(?:亏损|盈利):(?:约为?)?$", rest if dash else ""):
                b = n
        group = [a, b] if b else [a]
        i += len(group)
        before = text[max(last, a.start() - 26): a.start()]
        last = group[-1].end()
        after = text[last: last + 8]
        cell = re.split(r"[,;。|]", before)[-1]
        if any(g["pct"] for g in group):
            values = []
            down, up = _DOWN.search(cell), _UP.search(cell)
            for g in group:
                v = _value(g) / 100
                own = text[a.end(): g.start()] if g is not a else ""
                if _DOWN.search(own):
                    v = -v
                elif _UP.search(own):
                    pass
                elif g["sign"] and not (g is b and text[a.end(): g.start()] == ""):
                    v = -v
                elif down and not up:
                    v = -v
                values.append(v)
            if down and up:                                  # 增长(下降): the sign or the other cells say which
                values = [abs(v) if not any(g["sign"] for g in group) else v for v in values]
            if re.search(r"(?:是|为|相当于|达到)(?:公司)?(?:上年|去年)(?:度)?同期(?:净利润)?的$", cell):
                values = [v - 1 for v in values]              # so many percent of last year's, not more than last year's
            out.append(Item(a.start(), last, "percent", values, signed=bool(down) != bool(up) or a["sign"] is not None,
                            side="least" if _LEAST.search(before[-6:] + after[:2]) else "most" if _MOST.search(before[-6:] + after[:2]) else ""))
            continue
        name = next((g["unit"] for g in reversed(group) if g["unit"]), None) or unit or ("元" if a in in_yuan and out else None)
        if name is None and a["sign"] and i < len(tokens) and tokens[i]["sign"] and text[a.end(): tokens[i].start()] == "|":
            name = tokens[i]["unit"]                          # -3000 | -3378万元: the unit stands in the second cell only
        if name is None:
            continue
        units = [g["unit"] or name for g in group]
        if b and "元" in units and units[0] != units[1] and 0.1 < _value(a) / max(_value(b), 1e-9) < 10:
            units = [next(u for u in units if u != "元")] * 2  # 元 printed where 万元 is meant
        values, loss = [], False
        for g, own_unit in zip(group, units):
            words = cell if g is a else text[a.end(): g.start()]
            lost, gained = [m.start() for m in _LOSS.finditer(words)], [m.start() for m in _GAIN.finditer(words)]
            minus = bool(g["sign"]) and g is not bare and not (g is b and text[a.end(): g.start()] == "" and not text[g.start():].startswith("--"))
            if lost and (not gained or lost[-1] > gained[-1]):
                negative = True
            elif gained:
                negative = minus
            elif g is a:
                negative = minus or bool((g["open"] or g["open2"]) and g["close"])
            else:
                negative = minus or loss
            own_unit = own_unit if g["unit"] or not (b and b["unit"]) else b["unit"]
            values.append((-1 if negative else 1) * _value(g) * UNITS[own_unit])
            if len(group) == 1 and re.match(r"(?:左右|以上)?的(?:净)?亏损", text[g.end():]):
                values[-1] = -abs(values[-1])                 # 有1.8亿元左右的亏损
            if g is a:                                        # a minus sign carries over a dash, a word over any joint
                spans = bool(gained and b and _value(b) > _value(g))       # 盈利:-300万元-700万元 reaches from loss to profit
                loss = bool(lost and negative) or bool(minus and b and not spans and re.search(r"~~|^$", text[a.end(): b.start()]))
                signed = bool(lost or gained or minus)
        change = bool(re.search(r"(?:增加|减少|增长|下降|上升|降低|增亏|减亏|增利|减利|变动)(?:了|额|金额|盈利|利润|范围|幅度|区间)*(?:约为?|为|人民币|:|额|在)*+$", cell))
        if change and _DOWN.search(cell[-10:]) and not re.search("减亏", cell[-10:]) or change and "增亏" in cell[-10:]:
            values = [-abs(v) for v in values]
        elif change:
            values = [abs(v) if not (a["sign"]) else v for v in values]
        digits = len(a["num"].split(".")[1]) if "." in a["num"] else 0
        loose = bool(b) and text[a.end(): b.start()] == "" and bool(a["unit"] and b["unit"])
        out.append(Item(a.start(), last, "money", values, change=change, signed=signed, loose=loose,
                        side="least" if _LEAST.search(before[-6:] + after[:2]) else "most" if _MOST.search(before[-6:] + after[:2]) else "",
                        printed=0.5 * 10.0 ** -digits * UNITS[a["unit"] or name]))
    return out


def _same(a: float, b: float, step: float) -> bool:
    return abs(a - b) <= max(0.004 * abs(b), min(1.02 * step, 0.03 * abs(b)))


_SPLIT_LABEL = re.compile(r"(归?属于(?:上市|本|母)?公司(?:普通股)?(?:股东|所有者)?)(?!的?(?:股东|所有者)?的?净利润)((?:比|较|盈|亏|与|约|-?\d)[^。]{0,90}?)(的?(?:股东|所有者)?的?净利润)")
#: a single quarter beside the year to date: the profit wanted is that since January
_QUARTER = re.compile(r"(?<!\d)0?(?:4|7|10)月?(?:份)?(?:0?1日?)?(?:~|-|至|到)+(?:20\d\d年)?(?:0?6|0?9|12)月")
_QUARTER_WORD = re.compile(r"第[二三四234]季度(?!报|业绩预|末|累计)|单季度?")
_SINCE_JANUARY = re.compile(r"(?:(?<![\d月])|(?<=月)(?=1-9月(?!3)))0?1月?(?:份)?(?:0?1日?)?(?:~|-|至|到)+(?:20\d\d年)?(?:0?6|0?9|12)月|前[三3]季度|年初至|全年|上半年")
_INLINE_PRIOR = re.compile(rf"(?:上年|去年)同期(?:的|为|\((?:20\d\d年[^)\d]{{0,30}}?)?为?)?(?:亏损|盈利)?-?[\d,.]+(?:{_UNIT})\)?(?=相比|\)|,)")
_TABLE = re.compile(r"项目(?:\([^)]*\))?本报告期|本报告期上年同期|项目本期报告?上年同期")
_STATED_PRIOR = re.compile(r"(?:上年|去年)(?:度|\([^)]{0,12}\))?\(?同期\)?(?:\([^)]{0,24}\))?(?:的)?(?:公司)?(?:已?披露)?(?:经营|财务)?(?:业绩|情况|数据|净利润情况)"
                           r"|[二三四]、(?:公司)?\(?20\d\d年[^。]{0,12}?(?:业绩|净利润)(?:情况|数据)?(?=1|\(|[^,。]{0,6}(?:归|净))")


def _region(clean: str, revision: bool) -> str:
    """The words about this period: after the headings, before last year's figures and the reasons."""
    start = next((m.start() for m in _START.finditer(clean)), 0)
    region = ""
    for end in [m.start() for m in _END.finditer(clean, start + 12)] + [len(clean)]:
        region = clean[start: min(end, start + 1500)]
        if re.search(r"\d(?:%|元|万|亿|千元|百万)|\((?:人民币)?(?:万|百万|千|亿)?元\)", region):
            break
    if not revision and not re.search("修正|更正|前次|原预告", region):
        return region
    whole = clean[start:]
    if why := re.search(r"(?:修正|更正|差异|变动|变化|亏损|盈利)[^。;\d]{0,8}原因", whole[60:]):
        whole = whole[: 60 + why.start()]
    if (table := _TWO_COLUMNS.search(whole)) and re.search(r"\d", whole[table.end(): table.end() + 160]):
        return whole[table.start(): table.start() + 700]
    earlier = _EARLIER.search(region)
    later = [m for m in _LATER.finditer(whole[:1500], earlier.end() if earlier else 0)]
    later = [m for m in later if not re.match("的?(?:上年|去年)", whole[m.end():])]
    final = [m for m in later if re.match("(?:修正|更正|变更)后|实际", m.group())] or (later if earlier else [])
    told = [m for m in final if re.search(r"^[^。]{0,160}?(?:\d(?:%|元|万|亿)|元\)[^。]{0,9}\d)", whole[m.end(): m.end() + 260])]
    if not earlier and not told:
        return region
    # without words on the new figure there is none here; the old one is not it
    return whole[told[-1].start(): told[-1].start() + 700] if told else ""


def _earlier_told(clean: str) -> bool:
    return bool(re.search("修正|更正|前次|原预告", clean))


def _columns(region: str) -> int | None:
    """Which column holds the revised figures in a table that prints both; None without such a table."""
    m = _TWO_COLUMNS.search(region)
    if not m or m[1] == m[2]:
        return None
    return 1 if m[2] == "后" else 0


def _unit_near(region: str, label_end: int) -> tuple[str | None, int]:
    m = re.match(rf"[^\d。]{{0,14}}?[(:](?:单位:?)?(?:人民币)?({_UNIT})\)?", region[label_end: label_end + 26])
    if m and not re.search(r"盈利|亏损", m.group()):
        return m[1], m.end()
    m = re.search(rf"单位:?(?:人民币)?:?({_UNIT})|\(({_UNIT})\)", region)
    return ((m[1] or m[2]) if m else None), 0


def _grown(prior: float, g: float) -> float:
    return prior + abs(prior) * g


def _loss_grown(now: Item, before: Item, growth: Item) -> bool:
    """Is the growth that of the loss itself, whatever its sign?"""
    a, b = now.values[0], before.values[0]
    return a < 0 and b < 0 and len(growth.values) == 1 and abs(abs(a / b - 1) - abs(growth.values[0])) <= 0.02 * max(1, abs(a / b))


def _fits(level: Item, growth: Item, prior: float, loose: float = 1.0) -> bool:
    """Does the amount follow from last year's profit and the stated growth?"""
    want = sorted(_grown(prior, g) for g in growth.values)
    have = sorted(level.values)
    if len(want) != len(have):
        want, have = [want[0], want[-1]], [have[0], have[-1]]
    slack = max(0.012 * abs(prior), level.printed * 2.1) * loose
    return all(abs(a - b) <= max(slack, 0.02 * loose * abs(a)) for a, b in zip(want, have))


def stated_prior(clean: str) -> float | None:
    """Last year's profit of the owners as the notice prints it in a section of its own."""
    for section in _STATED_PRIOR.finditer(clean):
        part = re.split(r"[三四五]、", clean[section.end(): section.end() + 260])[0]
        for label in _LABELS[:2]:
            for m in label.finditer(part):
                unit, skip = _unit_near(part, m.end())
                for item in items_of(part[m.end() + skip: m.end() + 60], unit)[:1]:
                    if item.kind == "money" and len(item.values) == 1 and not item.change:
                        return item.values[0]
    return None


#: "2008年度公司实现" straight before the label, in a text on a later year
_LAST_YEARS = re.compile(r"(20\d\d)年度?(?:本?公司)?(?:累计)?实现(?:的)?$")
_LAST_YEARS_SECTION = re.compile(r"[二三四]、(?:上年|去年)(?:度|\([^)]{0,12}\))?同期(.*)$")
_LAST_DAY = {3: "03-31", 6: "06-30", 9: "09-30", 12: "12-31"}
_DAY = r"[年./-]?(?:0?1月?(?:份)?(?:[./-]?0?1日?)?(?:起)?[-~至到]+(?:20\d\d[年./-])?)"
_MONTHS = re.compile(rf"(20\d\d)(?:年度?)?\(?{_DAY}(0?3|0?6|0?9|12)(?:月|[./-]3[01])")
_PERIOD_WORDS = ((6, re.compile(r"半年|中期|1-6月")), (3, re.compile(r"[一1]季|首季|1-3月")),
                 (9, re.compile(r"(?:前|[1一][-~至])?[三3](?:个)?季|1-9月")), (12, re.compile(r"年度(?!\(?(?:上半年|半年|中期|1?[-~至]?[前第一1二三3四][^度]{0,2}季))|全年|年业绩|年年|年报|年净利|年经营|年盈|年预|年的?业绩|年归|1-12月")))
_PERIOD_LINE = re.compile(r"(?:预告|报告|预计|预测)的?(?:会计)?(?:期间|时间|期限|期)(?:为)?:?(.{8,60})")


def possible_period(period: str, ann_date: object, kind: str) -> bool:
    """Can a notice of this kind and day be about this report period? A flash result is about one that has ended."""
    days = (date.fromisoformat(str(period)[:10]) - date.fromisoformat(str(ann_date)[:10])).days
    return -300 <= days <= (0 if kind == "flash" else 190)


def notice_period(title: str, text: str = "", ann_date: object = None) -> str | None:
    """Report period (ISO date) a preview or flash notice is about: from the title, else from the text.

    A period that cannot be the one of a notice of ``ann_date`` (a wrong year in the title) is passed over;
    a flash result is about a period that has ended.
    """
    title = title_on_the_day(title)
    kind = notice_kind(title)[0]
    clean = normalise(text)
    line = _PERIOD_LINE.search(clean)
    body = clean[: 6000]
    for candidate in (normalise(title), line[1] if line else "", clean[:600], body):
        found = [(m.start(), f"{m[1]}-{_LAST_DAY[int(m[2])]}") for m in _MONTHS.finditer(candidate)]
        for year in re.finditer(r"(20\d\d)年?", candidate):
            rest = candidate[year.end() - 1: year.end() + 12]
            hits = [(m.start(), month) for month, words in _PERIOD_WORDS if (m := words.search(rest))]
            if hits:
                found.append((year.start(), f"{year[1]}-{_LAST_DAY[min(hits)[1]]}"))
        for _, period in sorted(found):
            if ann_date is None or possible_period(period, ann_date, kind):
                return period
    return None


#: cninfo writes these behind a title when a later document replaces the notice; the document itself does not say them
_LATER_MARK = re.compile(r"[(（](已取消|取消|更新后|更新前)[)）]")


def title_mark(title: str) -> str:
    """What cninfo wrote behind a title afterwards: ``cancelled``, ``updated`` or ``replaced``; nobody saw it on the day."""
    mark = _LATER_MARK.search(title)
    return {"更新后": "updated", "更新前": "replaced"}.get(mark[1], "cancelled") if mark else ""


def title_on_the_day(title: str) -> str:
    """The title without what cninfo added to it later."""
    return _LATER_MARK.sub("", title)


def notice_kind(title: str) -> tuple[str, bool]:
    """(preview | flash | unnamed | other, does it call itself a revision or withdrawal of an earlier notice?)"""
    name = re.sub(r"\s+", "", title_on_the_day(title))
    revision = bool(re.search(r"修正|更正|补充|更新|变更|撤回|撤销|差异", name))
    if re.search(r"说明会|问询函|关注函|工作函|监管函|审核报告|审计报告|专项说明|鉴证|核查|意见|报表$|产销", name) or (
            "业绩" not in name and re.search("简报|经营数据|运营数据|销售情况|收入公告", name)):
        return "other", revision
    if re.search(r"快报|快告", name):
        return "flash", revision
    if not re.search(r"业绩|盈利|亏损|预[增减亏盈]|扭亏|利润|经营", name):
        return "unnamed", revision                             # a risk warning, say: a preview only if the text holds one
    return "preview", revision


def read_preview(text: str, title: str = "", prior: float | None = None) -> Reading:
    """What the notice says of the owners' profit for its period; see the module text for ``prior``."""
    clean = re.sub(r"[+＋](?=\d)", "", normalise(text))
    clean = re.sub(r"本报告期\((?:调整|修正|更正)(前|后)\)", r"修正\1", clean)
    region = _region(clean, notice_kind(title)[1])
    region = _SPLIT_LABEL.sub(lambda m: m[1] + m[3] + m[2], region)
    printed_prior = stated_prior(clean)
    priors = [p for p in (printed_prior, prior) if p is not None]
    loss_only = bool(re.search("预亏|亏损", title)) or bool(
        re.search(r"(?:将|预计|出现|为|业绩|类型|:|√|■)(?:持续|大幅|继续|较大|较大幅度)?亏损(?![□、扭及/])", region)
        and not re.search(r"亏损[□√■]?(?:扭亏|、扭亏)|扭亏为盈", region))
    found = _read(region, title, priors, printed_prior, loss_only)
    if found is None or found.status in ("TEXT_ONLY", "GROWTH_ONLY", "QUARTER_ONLY") or found.basis != "amount" or not _TABLE.search(region) and not _earlier_told(clean):
        tables = [m.end() for m in _TABLE.finditer(clean)] + [m.start() for m in _TWO_COLUMNS.finditer(clean)]
        for start in tables:
            again = _read(clean[start: start + 600], title, priors, printed_prior, loss_only)
            if again is not None and again.status in ("OK", "ONE_SIDED") and (again.basis == "amount" or found is None or found.lower is found.upper is None):
                return again
    if found is not None and re.search("修正|更正", title) and not re.search("(?:修正|更正|调整|变更|修改)[前后]|前次|原预告", clean):
        ranges = {tuple(i.values) for i in items_of(found.quote[found.quote.find("净利润"):], _unit_near(region, 0)[0]) if i.kind == "money" and len(i.values) == 2}
        if len(ranges) > 1:                                    # an old and a new range, and nothing says which is which
            return Reading(status="AMBIGUOUS", quote=found.quote)
    return found or Reading(quote=region[:160])


def _cues(region: str) -> list[tuple[int, str]]:
    """Where the text speaks of a single quarter and where of the year to date; the heading's own period is no cue."""
    found = [(m.start(), "quarter") for m in _QUARTER.finditer(region)] + [(m.start(), "year") for m in _SINCE_JANUARY.finditer(region)]
    found = [(at, kind) for at, kind in found if not re.search(r"期间(?:为)?:?(?:自)?(?:20\d\d年)?(?:度?\(?(?:20\d\d年)?)?$", region[max(0, at - 24): at])]
    if any(kind == "year" for _, kind in found):               # "the third quarter" alone is often the year to date
        found += [(m.start(), "quarter") for m in _QUARTER_WORD.finditer(region)]
    return sorted(found)


def _agree(a: Reading, b: Reading) -> bool:
    """Two readings of one statement: the amounts printed beside the growth they were computed from."""
    pairs = [(a.lower, b.lower), (a.upper, b.upper)]
    return all(x is not None and y is not None and abs(x - y) <= 0.05 * max(abs(x), abs(y)) + 1e4 for x, y in pairs)


def _read(region: str, title: str, priors: list[float], printed_prior: float | None, loss_only: bool) -> Reading | None:
    found: Reading | None = None
    quarter_only = False
    prior = priors[-1] if priors else None                     # the first-reported one when it is known
    region = _INLINE_PRIOR.sub("上年同期", region)
    cues = _cues(region)
    for pattern in _LABELS:
        labels = list(pattern.finditer(region))

        def alone(k: int) -> bool:                             # both periods heading one table are columns, not tables
            since = max(labels[k - 1].end() if k else 0, labels[k].start() - 110)
            here = {c for at, c in cues if since <= at < labels[k].start()}
            if k and not any(labels[k - 1].end() <= at < labels[k].start() for at, _ in cues):
                return alone(k - 1)                            # nothing new was said about the period
            return here == {"quarter"}
        since_january = [m for k, m in enumerate(labels) if not alone(k)]
        if labels and not since_january:
            quarter_only = True
            if any(_QUARTER.match(region, at) for at, _ in cues):
                break                                          # only the single quarter is told
        labels = since_january
        readings = []
        for label in labels:
            if re.match(r"[,:]?(?:上年|去年)同期(?:为|:|-|~|盈利|亏损)", region[label.end():]):
                continue
            if re.match(r"(?:盈利)?\(?(?:或)?(?:者)?(?:亏损)?\)?:?不确定", region[label.end():]):
                return Reading(quote=region[max(0, label.start() - 30): label.end() + 40])
            headed = _LAST_YEARS_SECTION.search(region[max(0, label.start() - 160): label.start()])
            if headed and not _TABLE.search(headed[1]):
                continue
            if _LAST_YEARS.search(region[max(0, label.start() - 24): label.start()]) and any(
                    int(y) > int(_LAST_YEARS.search(region[max(0, label.start() - 24): label.start()])[1]) for y in re.findall(r"(20\d\d)年", region)):
                continue
            stop = _NOT_OWN.search(region, label.end())
            again = pattern.search(region, label.end() + 1)
            full = re.compile(rf"\d(?:{_UNIT}|%)[^。;\d]{{0,12}}。(?!盈利|亏损|约|-?\d+(?:,\d|\.\d|万))").search(region, label.end())
            ends = [m.start() for m in (stop, again) if m] + ([full.end()] if full else []) + [label.end() + 420]
            unit, skip = _unit_near(region, label.end())
            segment = region[label.end() + skip: min(ends)]
            lead = label.group()[-2:] if re.search("亏损", label.group()) else ""
            offset = len(lead)
            items = items_of(lead + segment, unit)
            first = next((i.start for i in items if i.kind == "money"), 0)
            heading = region[: label.start()] + region[label.end() + skip: label.end() + skip + max(0, first - offset)]
            got = _choose(items, priors, printed_prior, heading, region, loss_only)
            if got is None:
                continue
            got.quote = region[max(0, label.start() - 30): label.end() + skip + max((i.end for i in items), default=0) - offset + 6]
            if got.lower is None and got.upper is None:
                found = found or got
                continue
            known = prior is not None and any(i.kind == "money" and len(i.values) == 1 and _same(abs(i.values[0]), abs(prior), i.printed) for i in items)
            known = known and not (readings and re.search("注:|调整为|准则|原因|主要|由于", region[max(0, label.start() - 80): label.end() + 60]))
            if got.basis == "amount" and (known or prior is None or _columns(region) is not None):
                if not readings or known or _agree(got, readings[0]):
                    return got
            readings.append(got)                               # another table may be the one with last year's known profit
        if readings:
            return next((r for r in readings[1:] if r.basis == "amount" != readings[0].basis and _agree(r, readings[0])), readings[0])
    if quarter_only and found is None:
        return Reading(status="QUARTER_ONLY", quote=region[:160])
    return found


def _apart(item: Item) -> list[Item]:
    """The two cells of a pair that only a minus sign joined."""
    a, b = item.values
    return [Item(item.start, item.end, item.kind, [a], signed=True, printed=item.printed),
            Item(item.start, item.end, item.kind, [-abs(b)], signed=True, printed=item.printed)]


def _since_january(header: str, levels: list[Item]) -> int:
    """Which amount of the row belongs to the year to date, when columns for the single quarter stand first; 0: no such table."""
    cluster: list[tuple[int, str]] = []
    for at, kind in reversed(_cues(header[max(0, header.rfind("每股收益")):])):
        if cluster and cluster[0][0] - at > 45:
            break
        cluster.insert(0, (at, kind))
    row = max(0, header.rfind("每股收益"))
    dated = [(at, kind) for at, kind in cluster if header[row + at].isdigit()]
    if len(dated) < 4:                                         # "前三季度" counts with the dates, "第三季度" does not
        dated = [(at, kind) for at, kind in cluster if not _QUARTER_WORD.match(header, row + at)]
    cluster = dated if any(kind == "quarter" for _, kind in dated) else cluster
    if cluster[-4:][:1] and cluster[-4:][0][1] == "quarter" or len(cluster) == 4:
        cluster = cluster[-4:]
    else:
        cluster = cluster[:4]
    kinds = [kind for _, kind in cluster]
    if len(set(kinds)) == 2 and len(levels) < len(kinds):
        parts = [part for i in levels for part in (_apart(i) if i.loose else [i])]
        if len(parts) == len(kinds):
            levels[:] = parts
    if kinds[:1] != ["quarter"] or "year" not in kinds or len(levels) < 2:
        return 0
    since = kinds.index("year")
    at = header.rfind("每股收益") if "每股收益" in header else 0
    if kinds == ["quarter", "year"] and len(levels) >= 4 and re.search("(?:上年|去年)同期", header[at + cluster[0][0]: at + cluster[1][0]]):
        since = 2
    return since


def _choose(items: list[Item], priors: list[float], printed_prior: float | None, header: str, region: str,
            loss_only: bool) -> Reading | None:
    levels = [i for i in items if i.kind == "money" and not i.change]
    changes = [i for i in items if i.kind == "money" and i.change]
    growth = [i for i in items if i.kind == "percent"]
    if not items:
        return None
    if loss_only:
        for level in levels:
            if not level.signed and not any(_same(abs(level.values[0]), abs(p), level.printed) for p in priors):
                level.values = [-abs(v) for v in level.values]
    column = _columns(region)
    since = _since_january(header, levels) if column is None else 0
    second = 0 < since < len(levels)
    if levels and levels[-1].loose and (column is not None or len(levels) == 1):
        now, before = _apart(levels[-1])                       # "A-B": a range, or this year's cell and last year's loss
        table = not priors and re.search(r"上年同期[^。]{0,60}$", header)
        third = column is not None and len(levels) == 2 and "上年同期" in header[-160:]
        if (third or any(_same(before.values[0], p, before.printed) for p in priors) or any(_fits(now, g, before.values[0]) for g in growth)
                or table and (not growth or any(_loss_grown(now, before, g) for g in growth))):
            levels = [*levels[:-1], now, before]
            priors = priors or [before.values[0]]
    own = [i for i in levels if not (len(i.values) == 1 and any(_same(i.values[0], p, i.printed) or not i.signed and _same(-i.values[0], p, i.printed)
                                                               for p in priors))]
    if not own and len(levels) == 1 and not growth and not changes and not any(
            abs(abs(levels[0].values[0]) - abs(p)) <= 0.001 * abs(p) for p in priors) and not re.search(r"上年同期[^。]{0,40}$", header):
        own = levels                                           # the only amount told, though close to last year's
    if column is None and len(own) > 1 and not priors:         # a range beside a single amount: that is last year's
        singles = [i for i in own if len(i.values) == 1]
        if len(singles) == 1 and len(own) == 2:
            own = [i for i in own if len(i.values) == 2]
            priors = [singles[0].values[0]]
        elif len(own) == 2 and growth:                         # two single amounts: the growth says which is which
            fits = [_fits(own[k], growth[0], own[1 - k].values[0]) for k in (0, 1)]
            if fits[0] != fits[1]:
                priors = [own[fits[0]].values[0]]
                own = [own[fits[1]]]
    if column is None and (not second or len(growth) == 2) and growth and len(own) > 1 and not any(_fits(i, g, p) for i in own for g in growth for p in priors):
        for loose in (1.0, 2.5):
            pairs = {(id(i), id(j)): (i, j) for i in own for j in own if i is not j and len(j.values) == 1
                     for g in (growth[1:] if second else growth) if len(g.values) == len(i.values) and _fits(i, g, j.values[0], loose)}
            if len(pairs) > 1 and not second:                  # columns for the single quarter fit their own growth
                pairs = {k: (i, j) for k, (i, j) in pairs.items() if _fits(i, growth[0], j.values[0], loose)}
            if pairs:
                break
        if len({k for k, _ in pairs}) == 1:                    # last year's profit restated: the growth tells the two apart
            level, before = next(iter(pairs.values()))
            own, priors, second = [level], [before.values[0]], False
    if (column is None and len(own) == 1 and len(levels) == 1 and len(own[0].values) == 1 and growth and growth[0].end <= own[0].start
            and len(growth[0].values) == 2 and abs(growth[0].values[0] - growth[0].values[1]) > 0.01 and "上年同期" in header[-120:]
            and own[0].values[0] > 0 and not any(_fits(own[0], growth[0], p) for p in priors)):
        priors, own = [own[0].values[0]], []                   # a growth range, then one amount: this is last year's cell
        printed_prior = priors[0]
    pick = None
    if own:
        pool = own
        if column is not None:
            pool = [own[column]] if len(own) > column else []
            if not pool:
                return None
        elif growth and priors:
            fitting = [i for i in own for g in growth for p in priors if _fits(i, g, p)]
            if len({id(i) for i in fitting}) == 1:
                pool = fitting[:1]
            elif second:
                pool = [levels[since]]
        elif second:
            pool = [levels[since]]
        if len(pool) > 1:
            ranges = [i for i in pool if len(i.values) == 2]
            pool = ranges or pool
        pick = pool[0]
        if loss_only and column is None and min(pick.values) > 0:
            pick = next((i for i in own if max(i.values) < 0), pick)       # a loss is announced: the profit is last year's
    out = Reading(prior=printed_prior if printed_prior is not None else priors[0] if priors else None)
    if growth:
        g = growth[1] if second and len(growth) > 1 else growth[0]
        if pick is not None and priors:
            g = next((x for x in growth for p in priors if _fits(pick, x, p)), g)
        out.growth_lower, out.growth_upper = min(g.values), max(g.values)
        if g.side:
            out.growth_lower, out.growth_upper = (g.values[0], None) if (g.side == "least") == (g.values[0] >= 0) else (None, g.values[0])
    values, side = None, ""
    if pick is not None:
        values, side, out.basis = pick.values, pick.side if len(pick.values) == 1 else "", "amount"
    elif changes and priors:
        c = changes[1] if second and len(changes) > 1 else changes[0]
        values, side, out.basis = [priors[0] + v for v in c.values], c.side if len(c.values) == 1 else "", "change"
    elif growth and priors and priors[0] > 0:
        g = growth[1] if second and len(growth) > 1 else growth[0]
        values, side, out.basis = [_grown(priors[0], v) for v in g.values], g.side if len(g.values) == 1 else "", "growth"
    elif growth and priors and (more := re.search(r"亏损[^。,;]{0,40}?(?:(增加|扩大|上升|增长)|减少|下降|收窄|缩小)", header[-4:] + region[len(header):][:90])):
        g = [abs(v) for v in growth[0].values]                 # the loss itself grows or shrinks by so much
        values, side, out.basis = [priors[0] * (1 + v if more[1] else 1 - v) for v in g], growth[0].side if len(g) == 1 else "", "growth"
    if values is None:
        out.status = "GROWTH_ONLY" if growth or changes else "TEXT_ONLY"
        return out if growth or changes else None
    out.lower, out.upper, out.status = min(values), max(values), "OK"
    if side:
        low = (side == "least") == (values[0] >= 0 if out.basis == "amount" else (growth or changes)[0].values[0] >= 0)
        out.lower, out.upper, out.status = (values[0], None, "ONE_SIDED") if low else (None, values[0], "ONE_SIDED")
    return out


# --- flash results ------------------------------------------------------------------------------------------------

FLASH_FIELDS = ("revenue", "net_profit_parent", "total_assets", "equity_parent")
_HOLDERS = r"(?:归?属于?(?:于)?(?:上市(?=股东)|本?(?:上市)?公司|母公司|本行|本集团|本?银行|发行人)?(?:普通股)?(?:的)?(?:股东|所有者|权益持有人)?(?:的)?)"
_FLASH_ROWS = {
    "revenue": (re.compile(r"营业总收入"), re.compile(r"(?<!主)营业收入|主营业务收入")),
    "net_profit_parent": (re.compile(rf"(?<!后的)(?<!后)(?<!损益的){_HOLDERS}(?:合并)?净(?:利润|亏损)(?!率)"),
                          re.compile(r"归属于上市公司股东的利润"),
                          re.compile(r"(?<![后的常益])净利润(?!率|增)")),
    "total_assets": (re.compile(r"(?<!流动)(?:总资产|资产总[额计])(?!收益|报酬|周转)"),),
    "equity_parent": (re.compile(rf"(?<!每股){_HOLDERS}(?:所有者权益|股东权益|净资产|权益)(?!收益)"),
                      re.compile(r"(?<!每股)(?<!益\()(?:所有者权益|股东权益|净资产)(?:合计|总额)?(?:\([^)]{0,8}权益\))?(?!收益|率)")),
}
_FLASH_CELL = re.compile(r"(?P<word>(?:增加|增长|上升|提高|减少|下降|下滑|降低|盈利|亏损|增亏|减亏)?)(?P<open>\()?(?P<sign>[+-])?"
                         r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?P<pct>%)?(?P<close>\))?(?P<unit>百万元|万元|千元|亿元|元)?(?:个?百分点)?"
                         r"|(?P<gap>不适用|扭亏(?:为盈)?|~|/|-(?!\d))")
_CELL_GLUE = re.compile(r"(?:\||:|个?百分点|%|\(注\d?\)|注\d?|□|√)*")
_SPLIT_ROW = re.compile(rf"(归?属于(?:上市公司|母公司|本公司|公司|本行)(?:普通股)?(?:股东|所有者|股)?(?:的)?)((?:-?[\d,.]++%?\|?){{1,7}})"
                        r"((?:普通股)?(?:股东|东|所有者)?的?(?:净利润|所有者权益|股东权益|净资产))")
_REVISED_COLUMN = re.compile(r"(?:修正|更正|变更|修改)(前|后)(?!与|同比|的?增减|的?变动|较|比|的?幅度|后|前|财务|的主要|的?差异)")


@dataclass
class Flash:
    """The figures of a flash result in CNY. ``checks`` says for each: does it reproduce the growth printed beside it?"""

    values: dict[str, float] = field(default_factory=dict)
    prior: dict[str, float] = field(default_factory=dict)
    checks: dict[str, str] = field(default_factory=dict)      # FITS | NO_GROWTH | DIFFERS
    quotes: dict[str, str] = field(default_factory=dict)
    status: str = "NO_TABLE"                                  # OK | UNCHECKED | NO_TABLE


def _flash_cells(row: str) -> list[tuple[float | None, bool, str | None]]:
    """(value, is a percentage, own unit) of the cells of a row, in reading order; None for an empty cell."""
    out: list[tuple[float | None, bool, str | None]] = []
    at = _CELL_GLUE.match(row).end()
    while m := _FLASH_CELL.match(row, at):
        if m["gap"]:
            out.append((None, False, None))
        else:
            value = float(m["num"].replace(",", ""))
            negative = m["sign"] == "-" or m["open"] and m["close"] or re.match("减少|下降|下滑|降低|亏损", m["word"] or "")
            out.append((-value if negative else value, bool(m["pct"]), m["unit"]))
        at = _CELL_GLUE.match(row, m.end()).end()
    return out


def _growth_check(value: float, later: list[tuple[float | None, bool, str | None]]) -> tuple[str, float | None]:
    """(does ``value`` reproduce a growth rate over one of the next figures?, that figure)"""
    seen = False
    for k, (before, pct, _) in enumerate(later[:-1]):
        if pct or not before:
            continue
        for rate, _, _ in later[k + 1:]:
            if rate is None:
                continue
            # over a loss some print the growth with the other sign, and some print the change itself
            grown = abs(value - before) / abs(before)
            if (abs(100 * grown - abs(rate)) <= max(0.06, 0.006 * abs(rate), 0.51 * (rate == int(rate))) and (before < 0 or (value >= before) == (rate >= 0) or rate == 0)
                    or abs(grown - abs(rate)) <= 0.0006 or abs(abs(value - before) - abs(rate)) < 0.02):
                return "FITS", before
            seen = True
    return "DIFFERS" if seen else "NO_GROWTH", next((v for v, pct, _ in later[:1] if not pct), None)


def _joined(row: str) -> list[str]:
    """The row, and the row with one figure rejoined that a blank had cut in two (1,61|2,523,788.64)."""
    out = [row]
    for bar in re.finditer(r"\|", row[:120]):
        whole = re.search(r"[\d,]+$", row[: bar.start()]), re.match(r"[\d,.]+", row[bar.end():])
        if all(whole) and re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", whole[0][0] + whole[1][0]):
            out.append(row[: bar.start()] + row[bar.end():])
    return out


def _best_cell(row: str, column: int, revision: bool) -> tuple[tuple[float, str | None], str, float | None] | None:
    """The figure of ``column``; another way to read the row counts only if it alone reproduces the printed growth."""
    first = None
    for text in _joined(row):
        cells = _flash_cells(text)
        if sum(v is not None and not pct for v, pct, _ in cells) < 2:
            continue
        amounts = sum(v is not None and not pct for v, pct, _ in cells[:3])
        for at in (column, *((1 - column,) if revision and amounts == 3 else ())):
            if at >= len(cells) or cells[at][0] is None or cells[at][1]:
                continue
            check, before = _growth_check(cells[at][0], cells[at + 1:])
            got = (cells[at][0], cells[at][2]), check, before
            if check == "FITS":
                return got
            first = first or got
    return first


def read_flash(text: str, title: str = "") -> Flash:
    """Revenue, owners' profit, total assets and owners' equity from the table of a flash result."""
    clean = _SPLIT_ROW.sub(lambda m: m[1] + m[3] + m[2], normalise(text))
    out = Flash()
    column = 0
    for name in FLASH_FIELDS:
        best: tuple[int, float, float | None, str, str] | None = None
        for tier, pattern in enumerate(_FLASH_ROWS[name]):
            for m in pattern.finditer(clean):
                lead = re.match(r"(?:\((?!-?\d)[^)]{0,16}\)|:|\)|注\d?)*", clean[m.end():])
                header = clean[max(0, m.start() - 900): m.start()]
                order = [w[1] for w in _REVISED_COLUMN.finditer(header[max(header.rfind(w) for w in ("单位", "主要财务数据", "项目", "指标", "本报告期")) :])]
                column = order.index("后") if "后" in order[:2] and "前" in order[:2] else 0
                got = _best_cell(clean[m.end() + lead.end(): m.end() + lead.end() + 220], column, bool(order) or notice_kind(title)[1])
                if got is None:
                    continue
                (value, printed_unit), check, before = got
                own = re.search(rf"\((?:人民币)?({_UNIT})\)", lead.group())
                stated = re.findall(rf"(?:单位|币种)[^。\d]{{0,14}}?({_UNIT})|(?<=[期末初度标据目年月日])\((?:人民币)?({_UNIT})\)|(?:人民币)({_UNIT})(?=项目|本|20)", header)
                unit = printed_unit or (own[1] if own else next(filter(None, stated[-1])) if stated else None)
                if unit is None and abs(value) < 1e5 and (other := re.findall(r"\((?:人民币)?(百万元|万元|千元|亿元)\)", header[-400:])):
                    unit = other[-1]                           # the rows above say 万元 each, this one forgot to
                if unit is None:
                    if abs(value) < 1e5:
                        continue
                    unit = "元"
                if "亏损" in m.group() and value > 0:
                    value = -value
                rank = {"FITS": 0, "NO_GROWTH": 1, "DIFFERS": 1}[check] + 10 * tier
                found = (rank, value * UNITS[unit], None if before is None else before * UNITS[unit], check,
                         clean[max(0, m.start() - 4): m.end() + lead.end() + 90])
                if best is None or found[0] < best[0]:
                    best = found
            if best:
                break
        if best:
            _, out.values[name], prior, out.checks[name], out.quotes[name] = best
            if prior is not None:
                out.prior[name] = prior
    if out.values:
        out.status = "OK" if out.checks.get("net_profit_parent") == "FITS" else "UNCHECKED"
    return out
