"""The ten largest shareholders as printed in the text of a periodic report.

Two lists are read: ``all`` (ten largest holders) and ``free`` (ten largest holders of freely tradable
shares). The text comes cell by cell, with names, labels and headings broken over lines and over pages, and
the order of the columns differs by year, exchange and report type. What holds in every form is used to
find the rows: in ``all`` a number of shares stands beside its percentage, and all rows imply the same total
of shares; in ``free`` a number of shares is followed by the class of the shares and the same number again.
Everything between two such places is the rest of the row before and the name of the next one.

Forms seen in the reports of 2013 to 2026 (columns behind the name, in the order of the text):

* Shenzhen, all periods: nature, percentage with ``%``, shares, restricted shares, state and number, the last two
  repeated for a second state. A blank cell leaves nothing in the text. Since 2023 "不适用 0" and "1,234.00".
* Shanghai, half-years and annual summaries: nature, percentage, shares, restricted, state, number.
* Shanghai, annual reports since 2015 and quarters to 2021: change, shares, percentage, restricted, state,
  number, nature; Shanghai quarters since 2022: nature, shares, percentage, restricted, state, number.
* Beijing: row number, nature, shares at the start, change, shares at the end, percentage, restricted,
  unrestricted, sometimes pledged and frozen shares; names one character or a few to a line.
* Banks and other companies with shares in Hong Kong: the class of the shares beside the numbers, one holder on two
  lines, one for each class. A few reports count in units of 10,000 shares, some without saying so.
* A holder with several states (质押, 标记, 冻结): the states below each other in one row, or the whole row again for each
  state, next to it or further down. The table then has more than ten lines for ten holders.
* The list of freely tradable shares: name, shares, class, the same shares again; in quarterly reports only.
* A page end may stand inside a table, a cell and a number; the header may be printed again behind it.

A row whose shares and percentage do not fit the total of its table gives no numbers (``row_quality``), also
where the misprint is the company's. Nothing is taken from any other document. What is joined: numbers broken
over lines, when the joined number fits the total; two lines of one holder for two classes of shares; the rest
of a name behind a page end (``name_sure`` is false where the place of the cut is not certain).

Version six failed its last permitted blind reading, version seven has not been read blind: no table of this program
is for research before a registration of its own.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from math import log2

LISTS = ("all", "free")
LIST_QUALITY = (
    "complete",       # ten rows, each has a name and fits its own arithmetic
    "fewer_than_ten", # every printed row fits, the table ends before the tenth
    "partly",         # some rows are missing or do not fit
    "unreadable",     # the table is there, no row could be read
    "not_in_text",    # the text has no such table
    "no_text",        # the document gave no text
)
ROW_QUALITY = (
    "read",                # the numbers fit
    "read_by_order_only",  # second list: no class of shares beside the number, and the first list does not settle it
    "arithmetic_fails",    # printed, but the shares and the percentage (or the classes and their sum) do not agree
    "no_numbers",          # the text names the holder without numbers
)
#: "other": 托管 or 临时保管, which is no pledge; "none" is printed as 无 or 不适用; "blank": the table has the column and nothing stands in the cell; several states
#: of one row are joined with "+"; "contradictory": 无 or 不适用 with a number that is neither 0 nor the whole holding
STATES = ("pledged", "frozen", "marked", "none", "unknown", "blank", "no_column", "number_without_a_word", "other", "contradictory")

_KANGXI = re.compile("[\u2e80-\u2fdf\uf900-\ufaff]")


#: radicals that some documents print for the character and that no normal form maps
_RADICALS = {"\u2ea0": "民", "\u2ec4": "西", "\u2ee9": "黄", "\u2ed3": "长", "\u2ec5": "见", "\u2ec9": "贝", "\u2ecb": "车", "\u2ed4": "长",
             "\u2ed7": "长", "\u2edb": "风", "\u2edd": "食", "\u2ee2": "马", "\u2ee5": "鱼", "\u2ee6": "鸟", "\u2ee8": "麦", "\u2eec": "齐", "\u2eef": "龙"}


def _one(char: str) -> str:
    plain = unicodedata.normalize("NFKC", char)
    return _RADICALS.get(char, plain if len(plain) == 1 else char)


class _Map(dict):
    def __missing__(self, code: int) -> str:
        self[code] = value = _one(chr(code))
        return value


_PLAIN = _Map({0x2013: "-", 0x2014: "-", 0x2212: "-", 0x2010: "-", 0x2011: "-", 0x2015: "-", 0x00ad: "-",
               0x200b: " ", 0xfeff: " ", 0xb7: "·"})


def plain(text: str) -> str:
    """The text with full-width forms made plain, every character at its place."""
    return text.translate(_PLAIN)


# ------------------------------------------------------------------ pages

_PAGE_NUMBER = re.compile(r"(?!0$)[-–—]?\d{1,3}[-–—]?|\d{1,3}/\d{1,3}|第?\d{1,3}页?(?:[/,，]?共?\d{1,3}页?)?|Page\d+(?:of\d+)?")
_RUNNING_TITLE = re.compile(r".{0,60}(?:20\d\d|二[〇○Ο零0]..)年?.{0,12}报告(?:全文|正文|摘要|\(?全文\)?)?.{0,12}")


def without_running_lines(text: str) -> str:
    """The text without the running titles and page numbers at the edges of its pages; ``\\f`` stays."""
    pages = [page.split("\n") for page in text.split("\f")]
    keys, seen = [], {}
    for lines in pages:
        key = [re.sub(r"\d+", "#", re.sub(r"\s+", "", plain(line))) for line in lines]
        keys.append(key)
        full = [k for k in key if k]
        for k in set(full[:4] + full[-3:]):
            seen[k] = seen.get(k, 0) + 1

    # what stands at the edge of most pages; in a short text only titles and page numbers are known as such
    often = max(3, len(pages) // 2)

    def running(line: str, key: str) -> bool:
        flat = re.sub(r"\s+", "", plain(line))
        if re.search(r"\d,\d{3}", flat):
            return False
        return not flat or bool(_PAGE_NUMBER.fullmatch(flat)) or (seen.get(key, 0) >= often and len(key) >= 6) or (
            bool(_RUNNING_TITLE.fullmatch(flat)))

    out = []
    for lines, key in zip(pages, keys):
        start, stop = 0, len(lines)
        while start < stop and start < 8 and running(lines[start], key[start]):
            start += 1
        while stop > start and stop > len(lines) - 6 and running(lines[stop - 1], key[stop - 1]):
            stop -= 1
        out.append("\n".join(lines[start:stop]))
    return "\n\f\n".join(out)


# ------------------------------------------------------------------ tables

@dataclass(frozen=True)
class Table:
    """One table of holders: its text from the header on, and what the header says."""
    kind: str
    raw: str          # as printed
    text: str         # the same, plain
    start: int
    columns: tuple[str, ...] = ()
    scale: int = 1    # 10,000 where the title or the header says that the shares are in 万股


_NAME_HEAD = re.compile(r"股东(?:名称|姓名)|(?<=[^\w])名称(?=.{0,8}性质)|(?<=情况)名称")
_TEN = r"前(?:10|十|1O)(?:名|大)"
_FREE_TITLE = re.compile(_TEN + r"(?:普通股)?(?:无限售|流通|非限售|无限制)|前(?:10|十)名(?:普通股)?股东中.{0,6}无限售|无限售(?:流通)?条件(?:的)?(?:流通)?股东?(?:持股)?情况")
_FREE_HEAD = re.compile(r"无限售|无限制|流通股|非限售")
_OTHER_TITLE = re.compile(r"优先股股东(?:持股)?情况|转融通业务|限售股东持股数量及限售条件|限售股份变动|可转|可交换|债券持有人|回售")
#: a list of another company or of another day
_OTHER_LIST = re.compile(r"(?:子公司|上年度?末?|上年同期|上期末?|上一?(?:报告期|年度)末?|去年末?|年初|期初)的?" + _TEN + "|" + _TEN
                         + r"(?:普通股|无限售(?:流通股|条件(?:流通股)?)?)?股东(?:持股)?(?:情况)?\(?(?:子公司|上年|上期|去年|年初|期初)"
                         + r"|子公司[\u4e00-\u9fffA-Z()]{0,24}(?:公司|集团|企业)的?(?:报告期末?)?的?" + _TEN)
_END = re.compile(
    r"上述(?:股东|无限售|前(?:10|十))|战略投资者|" + _TEN + r"(?:普通股)?(?:股东|无限售|流通|优先|限售|有限售)|前(?:10|十)名(?:股东)?中|股东(?:之)?间(?:的)?关联|"
    r"关联关系|一致行动(?!人增持|人?计划)|持股5%(?:\(含\))?以上|(?<![(])注\d?[:、.]|注释|备注|□|√|(?<!\()(?<!\(部分)参与融资融券|回购专户|的说明|以方框图|控股股东(?:、|及(?!其(?:关联|一致行动|控制|下属))|和|或|报告|变更)|合计(?!划)|总计|"
    r"特别(?:说明|表决)|报告期(?:末)?普通股股东总数|第[三四五六]节|[二三四五六七八]、")
#: words of the header that no name holds; what follows the last of them before the first numbers is a name
_HEADER_WORDS = ("股东名称", "股东姓名", "全称", "增减", "变动", "期末", "期初", "持股", "数量", "总数", "比例", "百分比", "限售", "条件", "质押",
                 "标记", "冻结", "情况", "股东性质", "性质", "状态", "种类", "类别", "单位", "流通股", "普通股", "股本", "序号", "高管锁定股", "报告期内", "出借股份")
_HEADER_LAST = re.compile("(?:" + "|".join((r"(?<!法人)(?<!法\s人)" if w == "持股" else "") + r"\s*".join(w) for w in _HEADER_WORDS)
                          + r"|股\s*份(?!\s*有|\s*公|\s*合|\s*\(|\s*[国境]\s*[有内外])|股\s*数)(?:\s*(?:\(\s*(?:%|股|全称|户|如有)\s*\)|%|\)|:\s*股))*")
_NATURES = ("境内非国有法人", "境内国有法人", "境内自然人", "境外自然人", "境外法人", "国有法人", "境内法人", "境内一般法人", "一般法人", "非国有法人", "国有股东", "外资股东",
            "基金、理财产品等", "基金理财产品等", "基金、理财产品", "国家股", "国有股", "国家", "其他法人", "其他", "其它", "未知", "自然人", "境内非国有", "境外非国有法人",
            "境内合伙企业", "社会法人", "法人", "外资", "境外机构", "境内机构", "有限合伙", "投资基金", "社团法人", "境外企业",
            "民营法人", "国内自然人", "国内法人", "其他内资", "内资股", "外资股",
            "境内国有法人股", "境内非国有法人股", "国有法人股", "境外法人股", "境内法人股", "非国有法人股")
_NATURE = "(?:" + "|".join(r"\s*".join(re.escape(c) for c in word) for word in sorted(_NATURES, key=len, reverse=True)) + ")"
_NATURE_END = re.compile(rf"(?:^|(?<=[\s\)]))\s*(?P<n>{_NATURE})(?:\s*[ABH]\s*股)?\s*$|(?P<m>[境国]\s*[内外]\s*(?:自\s*然\s*人|非\s*国\s*有\s*法\s*人|法\s*人)|国\s*有\s*法\s*人)(?:\s*[ABH]\s*股)?\s*$")
#: the beginning of a nature whose end stands on the next page
_NATURE_CUT = re.compile(r"(?<=\s)(?P<n>境(?:\s*[内外](?:\s*(?:非(?:\s*国(?:\s*有(?:\s*法)?)?)?|自(?:\s*然)?|法))?)?|国(?:\s*有(?:\s*法)?)?)\s*$")
#: a nature in the middle of a name: the row it belongs to has no numbers
_NATURE_INSIDE = re.compile(r"\s(?P<n>境\s*[内外]\s*(?:自\s*然\s*人|非\s*国\s*有\s*法\s*人|法\s*人)|国\s*有\s*法\s*人)\s*\n(?=\s*\S)")
#: the same at the start of what follows the numbers, for tables that print the nature last
_NATURE_CUT_LAST = re.compile(r"\s*(?P<n>境\s*内\s*非\s*国\s*有(?:\s*法)?|境(?:\s*[内外](?:\s*(?:非(?:\s*国)?|自(?:\s*然)?|法))?)?|国(?:\s*有(?:\s*法)?)?)\s*(?=\f)")
_NATURE_START = re.compile(rf"\s*(?P<n>{_NATURE})(?=\s|$|(?:冻\s*结|质\s*押)\s*\d)")
#: digits in groups of three; a broken line or a stray blank may stand inside a group
_GROUPED = r"\d{1,3}(?:\s?,\s?\d\s?\d\s?\d)+(?:\.0 ?\n0(?!\d)| ?\n\.00(?!\d)|\. ?\n00(?!\d)|\.\d{1,2}(?!\d))?"
_SHARES = rf"(?:{_GROUPED}|\d{{3,11}}(?:\.00)?(?![\d,.%]))"
_PERCENT = r"(?:100(?:\.0{1,4})?|\d{1,2}(?:\s?\.\s?\d{1,8})?)"
#: what may stand between the two numbers: the class of the shares or the unit
_BETWEEN = r"\s*(?:\(\s*[AHB]\s*股?\s*\)|[AHB]\s*股|注\s?\d?(?=\s)|股)?\s*"
_STATE_WORDS = (("质押", "pledged"), ("冻结", "frozen"), ("标记", "marked"), ("托管", "other"), ("保管", "other"), ("信托", "other"))
_ANY_STATE = r"(?:质\s*押|冻\s*结|标\s*记|托\s*管|临\s*时\s*保\s*管|设\s*定\s*信\s*托)"
_STATE = re.compile(rf"\s*[(并及和、,;]?\s*(?P<w>(?:司\s*法|轮\s*候|被)?\s*再?{_ANY_STATE}(?:\s*[/、及和,或]?\s*(?:司\s*法|轮\s*候|被)?\s*再?{_ANY_STATE})*)(?:\s*状\s*态)?"
                    r"\s*(?:\([^()]{1,60}\)|\))?\s*:?")
#: "无", "不适用", "无质押和冻结", "不存在质押或冻结情况", "未质押或冻结": the holder has none
_NO_STATE = re.compile(rf"\s*(?P<w>(?:不\s*存\s*在|没\s*有|无|未\s*(?:被\s*)?(?=质|冻|标))(?:任\s*何)?(?:(?:\s*(?:[、,;或/和及与的]|无|被|司\s*法|轮\s*候))*\s*{_ANY_STATE})+"
                       r"(?:\s*的?\s*(?:情\s*况|情\s*形|股\s*份(?!有|\s*数)))?|不\s*适\s*用|未\s*知|无(?!\s*锡|\s*限)|不\s*存\s*在|没有|N/?A(?=\s)|正常|否(?=\s|$))")
#: "有 60,333,880" in one cell for pledges and freezes: a number, and nobody can say of which
_SOME_STATE = re.compile(rf"\s*有(?=\s+{_GROUPED})")
_NUMBER = re.compile(rf"\s*(?P<v>[-+]?{_GROUPED}|\(\s*{_GROUPED}\s*\)|[-+]?\d+(?:\.\d+)?(?![\d,.]))(?P<unit>\s*(?:%|股(?!份|\s*东)))?")
_WAN_NUMBER = re.compile(r"\s*(?P<v>[-+]?\d{1,3}(?:,\d{3})*(?:\.\d{1,6})?(?![\d,.]))(?P<unit>\s*%)?")
_NOTE_MARK = re.compile(r"\s*(?:\(?\s*注\s?\d{0,2}\s*\)?|\(\s*(?:\d|[ABH]\s*股)\s*\)|(?:部\s*分\s*)?[未已]\s*流\s*通[,、]?|部\s*分\s*流\s*通[,、]?|非\s*公\s*开\s*发\s*行\s*认\s*购\s*股\s*份)(?=\s|$|\d|-|部)")
#: marks, the class of the shares and words of time between the numbers and a state with its number: "0 *质押 555,172,414"
_BEFORE_STATE = re.compile(rf"(?:\s|[*_.,;:-]|[ABH]\s*股|[\[(【]\s*注?\s*\d*\s*[\])】]|报\s*告\s*期\s*内|截\s*至[^\d\n]{{1,12}}日)+"
                           rf"(?=(?:司\s*法|轮\s*候|被)?\s*{_ANY_STATE}[^\d\n]{{0,16}}\s*{_GROUPED})")
#: a state broken around its number: "质 22,340,000 境 / 押 内"; the character between them begins the nature
_SPLIT_STATE = re.compile(rf"\s*(?:(?P<p>质)|(?P<f>冻)|标)\s+(?P<v>{_GROUPED})\s+(?P<n>[境国其]?)\s*(?(p)押|(?(f)结|记))")
#: "无 2,038,000 注1 H股": the number is a second class of shares
_CLASS_BEHIND = re.compile(r"\s*(?:注\s*\d?\s*)?[ABH]\s*股")
#: the first digit or two of a number, left on the line above the rest of it
_BROKEN_NUMBER = re.compile(rf"\s*(?P<a>[1-9]\d?)\s+(?P<b>{_GROUPED})")
_DASH = re.compile(r"\s*(?P<w>-{1,6}|/)(?=[\s-]|$)")
#: a number that a page end cut inside its last group: "51,440,00"
_CUT_NUMBER = re.compile(r"\s*\d{1,3}(?:,\d{3})*,\d{0,2}(?!\d)")
_CLASS_BEFORE = re.compile(r"\s*\(?\s*(?P<c>(?:[无有]\s*限\s*售\s*(?:条\s*件\s*)?(?:流\s*通\s*)?)?[ABH]\s*股(?:\s*[+、和/]\s*[ABH]\s*股)?|人民币普通股|境[内外]上市外资股)(?!东)\s*\)?(?=\s|\d)")


def _flat(text: str) -> tuple[str, list[int]]:
    places = [i for i, c in enumerate(text) if not c.isspace()]
    return "".join([text[i] for i in places]), places


#: a title right above rows whose header is split into single characters and holds no "股东名称"
_BARE_TITLE = re.compile(r"股东或前(?:10|十)名股东情况|前(?:10|十)名(?:普通股)?股东持股情况(?!表)|前(?:10|十)名(?:普通股)?股东情况")


#: "前十名普通股股东和前十名(无限售条件…)", "前十名普通股股东(前十名(无限售条件…)"
_BOTH_LISTS = re.compile(_TEN + r"(?:普通股)?股东(?:持股情况)?(?:和|与|及|\(即?|、)" + _TEN)


def _kind(flat: str, start: int, stop: int) -> tuple[str | None, str, bool]:
    """(kind of the table whose header begins at ``start``, its header, whether a title stands above it)."""
    after = flat[stop:stop + 200]
    first = re.search(r"\d,\d{3}", after)
    header, before = after[:first.start()] if first else after[:110], flat[max(0, start - 70):start]
    titles = list(re.finditer(_TEN, before))
    title = before[titles[-1].start():] if titles else ""
    preferred = re.search(r"优先股股东持股(?!.*(?:不适用|无优先股|股东总数))", before[-60:])
    if _OTHER_TITLE.search(re.sub(r"优先股股东(?:持股)?情况.*(?:不适用|无优先股|股东总数)", "", before[-40:] if preferred else before[-70:])[-40:]) or preferred or re.search(r"新增/?退出|尚未归还", header):
        return None, header, True
    if titles and _OTHER_LIST.search(before[max(0, titles[-1].start() - 40):]):
        return None, header, True
    ratio = re.search(r"比例|占比|占总股本|\(%\)|持股比", header)
    free = bool(_FREE_TITLE.search(title))
    if free and ratio and "性质" in header and len(titles) > 1 and _BOTH_LISTS.fullmatch(before[titles[-2].start():titles[-1].end()]):
        free = False                                # one table for both lists
    if not free and not ratio:
        free = bool(_FREE_HEAD.search(header[:30]))
    if free or (ratio and (titles or re.search(r"性质|质押|冻结|限售", header))):
        return "free" if free else "all", header, bool(titles) and titles[-1].start() > len(before) - 40
    return None, header, bool(titles)


def find_tables(body: str) -> list[Table]:
    """Every table of holders of ordinary shares in the text, in the order of the document."""
    text = plain(body)
    flat, at = _flat(text)
    heads = [(m.start(), m.end()) for m in _NAME_HEAD.finditer(flat)]
    for m in _BARE_TITLE.finditer(flat):
        if not any(m.end() <= start <= m.end() + 60 for start, _ in heads) and "股本结构" not in flat[m.end():m.end() + 30]:
            heads.append((m.end() - 1, m.end()))
    heads.sort()
    kinds, found = [_kind(flat, *head) for head in heads], []
    for k, ((start, stop), (kind, header, _)) in enumerate(zip(heads, kinds)):
        if kind is None:
            continue
        # the header is printed again on the next page: no title above it and the same columns
        limit = next((heads[j][0] for j in range(k + 1, len(heads)) if kinds[j][2] or kinds[j][0] != kind), len(flat))
        end = _table_end(flat, stop, min(limit, stop + 4500))
        a, b = at[start], at[end - 1] + 1 if end - 1 < len(at) else len(text)
        in_wan = re.search(r"单位[:为]?万股|\(万股\)", flat[max(0, start - 90):stop + len(header)])
        if (re.search(r"境[内外]优先股", flat[stop:min(end, stop + 600)]) or len(re.findall(r"[\d%]优先股(?!股东)", flat[stop:end])) > 2
                or re.search(r"代码:?36\d{4}|(?<!\d)360\d{3}:|" + _TEN + r"优先股(?!.*(?:前(?:10|十)|适用|普通股))", flat[max(0, start - 60):start])):
            continue                                # holders of preferred shares under a title of another table
        found.append(Table(kind, body[a:b], text[a:b], a, _columns(header), 10_000 if in_wan else 1))
    return found


def _table_end(flat: str, start: int, limit: int) -> int:
    """The first place behind the header where the table is over."""
    first = re.compile(r"\d,\d{3}|\d\d%").search(flat, start, limit)
    for end in _END.finditer(flat, first.start() if first else start, limit):
        return end.start()
    return limit


_COLUMN_WORDS = (("change", r"增减|变动"), ("restricted", r"有限售|持有有限(?!公司|责任)|非流通|受限|限售条件|限售股"), ("unrestricted", r"无限售|非限售"),
                 ("state", r"质押|冻结|标记"), ("nature", r"性质"), ("percent", r"比例|占比|占总股本|\(%\)|持股比"),
                 ("start", r"期初|年初"))


def _columns(header: str) -> tuple[str, ...]:
    """The columns of the table in the order in which the header names them."""
    masked = re.sub(r"无限售条?件?", lambda m: "U" * len(m.group()), header)
    places = {}
    for name, pattern in _COLUMN_WORDS:
        body = header if name == "unrestricted" else masked
        if m := re.search(pattern, body):
            places[name] = m.start()
    if m := re.search(r"持股总?数量?|持普通股数量|持有股份数量|持有数量|期末(?:持股|数量|持有)|持股(?=持股|比例)|持股$|股份数量|数量", masked):
        places["shares"] = m.start()
    return tuple(sorted(places, key=places.get))


# ------------------------------------------------------------------ rows

@dataclass
class Holder:
    rank: int
    name: str
    nature: str | None = None
    shares: int | None = None
    percent: float | None = None
    restricted: int | None = None
    change: int | None = None
    state: str | None = None
    pledged: int | None = None
    frozen: int | None = None
    marked: int | None = None
    state_shares: int | None = None
    queued: int | None = None        # 轮候冻结: courts that wait for the freeze before them; their sum may exceed the holding
    share_classes: str | None = None
    row_quality: str = "read"
    name_sure: bool = True
    printed: str = ""
    above_holding: bool = False      # a state is printed with more shares than the holder has


@dataclass
class Reading:
    kind: str
    quality: str = "not_in_text"
    rows: list[Holder] = field(default_factory=list)
    rows_printed: int = 0
    implied_total: float | None = None
    order_kept: bool | None = None
    note: str | None = None
    scale: int = 1
    repeated: int = 0                # lines that print a holder of the list again
    tie_at_tenth: bool | None = None # the eleventh holder has as many shares as the tenth: only the print order parts them


@dataclass(frozen=True)
class _Pair:
    start: int
    end: int
    shares: int
    percent: float
    decimals: int
    order: str            # "ps" percent first, "sp" shares first
    broken: bool = False  # its first digits stand on another line than the rest
    piece: bool = False   # its percentage may be a footnote or the first digit of a broken number: it has no vote on the total


#: a number whose first digits, or a percentage whose first or last digit, stand on another line
_WAN = r"\d{1,3}(?:,\d{3})*(?:\.\d{1,6})?"
_WIDE_SHARES = rf"(?:[1-9]\d?\s+)?{_GROUPED}"
_WIDE_PERCENT = r"(?:[1-9]\s+\d\.\d{1,2}|\d{1,2}\.\d\s+\d(?=\s*%|\s)|\d{1,2}(?:\.\d{1,4})?)"


def _broken_pairs(text: str) -> list[_Pair]:
    """Pairs in which a number may be broken after its first digits; taken only where the arithmetic says so."""
    found = []
    first = re.compile(rf"(?<![\d.,])(?P<p>{_WIDE_PERCENT})\s*%?{_BETWEEN}(?P<s>{_WIDE_SHARES})")
    second = re.compile(rf"(?<![\d.,])(?P<s>{_WIDE_SHARES}){_BETWEEN}(?P<p>{_WIDE_PERCENT})(?![\d,])\s*%?")
    for order, pattern in (("ps", first), ("sp", second)):
        for start in {m.start() for m in re.finditer(r"(?<![\d.,])\d", text)}:
            if m := pattern.match(text, start):
                digits, shares = re.sub(r"\s", "", m["p"]), _int(m["s"])
                if shares and 0 < float(digits) <= 100 and (re.search(r"^\d+\s", m["s"]) or re.search(r"\d\s+\d", m["p"])):
                    found.append(_Pair(m.start(), m.end(), shares, float(digits), len(digits.partition(".")[2]), order, True))
    return found


def _pairs(text: str) -> list[_Pair]:
    found = []
    first = re.compile(rf"(?<![\d.,])(?P<p>{_PERCENT})\s*(?P<pc>%?){_BETWEEN}(?P<s>{_SHARES})")
    second = re.compile(rf"(?<![\d.,])(?P<s>{_SHARES}){_BETWEEN}(?P<p>{_PERCENT})(?![\d,])\s*(?P<pc>%?)")
    for order, pattern in (("ps", first), ("sp", second)):
        place = 0
        while m := pattern.search(text, place):
            place = m.end()
            digits, shares = re.sub(r"\s", "", m["p"]), _int(m["s"])
            tight = not re.search(r"\s", text[m.start():m.end()])
            if order == "sp" and "," not in m["s"] and tight:
                place = m.start() + 1               # "1234567" is one number
                place = re.compile(r"[\d.]+").match(text, m.start()).end()
                continue
            if order == "ps" and tight and not m["pc"] and "." not in digits:
                place = re.compile(r"[\d.,]+").match(text, m.start()).end()
                continue
            value = float(digits)
            if not shares or shares < 100 or value == 0 or value > 100:
                place = m.start("s") if order == "ps" else m.end("s")
                continue
            decimals = len(digits.partition(".")[2])
            if not m["pc"] and decimals == 0 and "," not in m["s"]:
                place = m.start("s") if order == "ps" else m.end("s")
                continue                            # two bare whole numbers
            piece = not m["pc"] and decimals == 0 and (
                m.start("s") == m.end("p") or m.start("p") == m.end("s")                # "45,42 / 1,070" is no 4 and 5,421,070
                or order == "ps" and bool(re.search(r"\d\s*%\s*$", text[max(0, m.start() - 8):m.start()])))   # "1.23% 1 1,724,800"
            found.append(_Pair(m.start(), m.end(), shares, value, decimals, order, piece=piece))
            if order == "sp":
                place = m.start("p")
    return found


def _fits(pair: _Pair, total: float, unit: float) -> bool:
    """Whether the percentage is the shares over the total, rounded or cut at its last digit.

    ``unit`` is the last digit most rows of the table print. A row
    with fewer has lost its zeros ("2%" for 2.00%) or is printed coarser, which still says something about
    the number when the step is small against the percentage.
    """
    digits = len(repr(pair.percent).partition(".")[2].rstrip("0"))      # "1.780" among 1.6237 has two
    off, own = abs(pair.shares / total * 100 - pair.percent), 10.0 ** -digits
    return off <= unit * 1.0005 or (own > unit and own <= 0.1 * pair.percent and off <= own * 0.5005)


def _near(pair: _Pair, total: float) -> bool:
    return abs(pair.shares / total * 100 / pair.percent - 1) < 0.005


def _total(pairs: list[_Pair], unit: float) -> tuple[float | None, float]:
    """(the total of shares that most pairs imply, how much of what they print fits it).

    A percentage may be rounded or cut, so a pair fits within one unit of its last digit. A fit says more the
    more digits the percentage has (24.44 against 0.06), so the digits are counted, not the rows; among totals
    with as many, the one that more pairs round to is taken.
    """
    tries = set()
    for width in (unit, unit / 2):
        for p in pairs:
            for edge in (p.percent + width, p.percent - width):
                if edge > 0:
                    tries.add(p.shares * 100 / edge)
    tries |= {p.shares * 100 / p.percent for p in pairs}
    if not tries:
        return None, 0
    shares, percent = [p.shares for p in pairs], [p.percent for p in pairs]

    says = [log2(1 + q / unit) for q in percent]

    def score(total: float) -> tuple:
        off = [abs(s / total * 100 - q) for s, q in zip(shares, percent)]
        return (round(sum(w for w, o in zip(says, off) if o <= unit * 1.0005), 6), sum(o <= unit * 0.5005 for o in off),
                -sum(min(o, 1) for o in off))

    best = max(sorted(tries), key=score)
    return best, score(best)[0]


def _wan_pairs(text: str) -> list[_Pair]:
    """Pairs of a table in units of 10,000 shares: "8,906.8 31.81"."""
    found = []
    for order, pattern in (("ps", rf"(?P<p>\d{{1,2}}\.\d{{1,4}})\s*%?\s+(?P<s>{_WAN})"),
                           ("sp", rf"(?P<s>{_WAN})\s+(?P<p>\d{{1,2}}\.\d{{1,4}})(?![\d,])")):
        for m in re.finditer(rf"(?<![\d.,]){pattern}", text):
            shares, percent = round(float(m["s"].replace(",", "")) * 10_000), float(m["p"])
            if shares and percent:
                found.append(_Pair(m.start(), m.end(), shares, percent, len(m["p"].partition(".")[2]), order))
    return found


def _choose_pairs(table: Table) -> tuple[list[_Pair], float | None, float]:
    pairs, options = _wan_pairs(table.text) if table.scale > 1 else _pairs(table.text), []
    for order in ("ps", "sp"):
        mine = [p for p in pairs if p.order == order]
        if not mine:
            continue
        voters = [p for p in mine if not p.piece] or mine
        steps = sorted(p.decimals for p in voters)
        unit = 10.0 ** -max(2 if steps[-1] >= 2 else steps[-1], steps[len(steps) // 2])
        total, votes = _total(voters, unit)
        header = table.columns.index("percent") < table.columns.index("shares") if {"percent", "shares"} <= set(
            table.columns) else None
        options.append((votes, header == (order == "ps"), order, mine, total, unit))
    if not options:
        return [], None, 0.01
    if "start" in table.columns:                    # "4,507,008 3.577% [blank] 4,507,008": the shares stand on both sides
        options = [o for o in options if o[1] and sum(_fits(p, o[4], o[5]) for p in o[3]) >= MIN_FITTING] or options
    votes, _, order, mine, total, unit = max(options, key=lambda o: (o[0], o[1]))
    fitting = [p for p in mine if _fits(p, total, unit)]
    if len(fitting) < len(mine) or len(mine) < 10:
        # numbers with a break inside: they take the place of what was read of their parts
        for wide in sorted(_broken_pairs(table.text), key=lambda p: p.start):
            if wide.order == order and _fits(wide, total, unit) and not any(
                    p.start < wide.end and wide.start < p.end for p in fitting):
                fitting.append(wide)
            elif wide.order == order and _near(wide, total) and not any(p.start < wide.end and wide.start < p.end for p in fitting):
                # small holders leave the total open; one that they and this large one agree on is the better one
                other = _total([*fitting, wide], unit)[0]
                if other and all(_fits(p, other, unit) for p in (*fitting, wide)):
                    total = other
                    fitting.append(wide)
        broken = [p for p in fitting if p.broken]
        mine = sorted([p for p in mine if not any(p.start < w.end and w.start < p.end for w in broken)] + broken,
                      key=lambda p: p.start)
    if len(fitting) >= 10:                          # what does not fit before and behind the rows is another table
        low, high = min(p.start for p in fitting), max(p.start for p in fitting)
        mine = [p for p in mine if low <= p.start <= high]
    whole = [_with_last_digit(p, table.text) for p in mine] if order == "sp" and unit == 0.01 else mine
    if whole != mine:                               # 33.3 for 33.34 has moved the total as well
        other = _total([p for p in whole if not p.piece] or whole, unit)[0]
        whole = [new if _fits(new, other, unit) else old for new, old in zip(whole, mine)]
        if sum(_fits(p, other, unit) for p in whole) >= sum(_fits(p, total, unit) for p in mine):
            return whole, other, unit
    return mine, total, unit


def _with_last_digit(pair: _Pair, text: str) -> _Pair:
    """The pair with the last digit of its percentage, which stands alone on the next line: "7.5 / 4 5,495,850" is 7.54.

    Otherwise that digit is taken for the restricted shares, a 0 among them. Where a table leaves out a zero at the end and
    the next column is 0, both readings give the same restricted shares.
    """
    printed = pair.start + len(text[pair.start:pair.end].rstrip())      # a pair may end behind the end of its line
    m = re.match(r"[^\S\n]*\n\s*(\d)(?=\s)(?=(\s+[\d-])?)", text[printed:]) if pair.decimals == 1 and not pair.broken else None
    if not m or m[1] == "0" and not m[2]:
        return pair
    return replace(pair, end=printed + m.end(1), percent=round(pair.percent + int(m[1]) / 100, 2), decimals=2)


@dataclass
class _Tail:
    """What stands behind the two numbers of a row and belongs to it."""
    numbers: list = field(default_factory=list)   # numbers and dashes before the first word of a state
    states: list = field(default_factory=list)    # [word, number or None]
    nature: str | None = None
    end: int = 0
    cut: bool = False                             # the last of the numbers is there, but not all of its digits


def _int(printed: str) -> int | None:
    digits = re.sub(r"[\s,()+]", "", printed)
    value = float(f"-{digits}" if "(" in printed else digits)
    return int(value) if value == int(value) else None


def _scaled(printed: str, scale: int) -> int | None:
    return _int(printed) if scale == 1 else round(float(re.sub(r"[\s,]", "", printed)) * scale)


#: what companies write into the column of the change
_WORD_FOR_A_NUMBER = re.compile(r"\s*(?:(?P<no>无|不\s*适\s*用|未\s*知)|[增减](?:\s*[加少持])?|新\s*[增进])(?=\s)")


def _read_tail(text: str, start: int, nature_last: bool, most: int, pair: _Pair | None = None,
               numbered: bool = False, scale: int = 1, cells: int = 0) -> _Tail:
    """The numbers, states and (where the header puts it last) the nature that follow the pair of a row.

    ``cells`` is the number of columns between the pair and the state where one of them is the change, in which companies
    write 无, 未知 or 减 instead of a number.
    """
    tail, place = _Tail(), start
    if m := _CLASS_BEFORE.match(text[start:]):      # the class of the shares stands behind the pair
        place += m.end()
    number = _NUMBER if scale == 1 else _WAN_NUMBER
    while place < len(text):
        rest = text[place:]
        if m := _NOTE_MARK.match(rest):
            pass
        elif nature_last and tail.nature is None and (tail.numbers or tail.states) and (m := _NATURE_START.match(rest)) and not (
                re.sub(r"\s", "", m["n"]) == "未知" and nature_follows(rest[m.end():])):
            tail.nature = re.sub(r"\s+", "", m["n"])
        elif not tail.states and len(tail.numbers) < cells and (m := _WORD_FOR_A_NUMBER.match(rest)) and (
                re.match(rf"\s*(?:-?{_GROUPED}|0\s+{_GROUPED})", rest[m.end():]) or not m["no"] or m["no"] and re.match(
                    r"(?:\s*(?:无|不\s*适\s*用|未\s*知|-)(?=\s|$)){%d}" % (cells - len(tail.numbers)), rest[m.end():])):
            tail.numbers.append(None)
        elif m := _STATE.match(rest):
            tail.states.append([re.sub(r"\s+", "", m["w"]), None])
        elif m := _SPLIT_STATE.match(rest):
            tail.states.append(["质押" if m["p"] else "冻结" if m["f"] else "标记", _int(m["v"])])
            if nature_last and (rest_of := _NATURE_START.match(m["n"] + rest[m.end():])):
                tail.nature = re.sub(r"\s+", "", rest_of["n"])
                place += rest_of.end() - len(m["n"])
        elif not tail.states and tail.numbers and (m := _SOME_STATE.match(rest)):
            tail.states.append(["有", None])
        elif not tail.states and (m := re.match(r"\s*不\s*变(?=\s)", rest)):
            tail.numbers.append(0)                  # in the column of the change
        elif tail.nature is None and (m := _NO_STATE.match(rest)):
            tail.states.append([re.sub(r"\s+", "", m["w"]), None])
        elif tail.nature is None and (m := _DASH.match(rest)):
            if not tail.states:
                tail.numbers.append(None)
        elif m := number.match(rest):
            value = _scaled(m["v"], scale)
            if numbered and value and value <= 11 and "," not in m["v"] and re.match(r"\s*\d+[\s.、]*[^\s\d.,%-]", rest):
                break                               # the number in front of the next row
            short = _CUT_NUMBER.match(rest) if scale == 1 else None
            if short and short.end() > m.end():
                m, value = short, None
            if scale == 1 and pair and (whole := _BROKEN_NUMBER.match(rest)):
                together = _int(whole["a"] + whole["b"])
                if len(whole["a"]) + len(whole["b"].split(",")[0].strip()) <= 3 and together <= pair.shares:
                    # "质押 1 14,452,900": no state and no column has a holder's 1 to 99 shares
                    m, value = whole, together
            if scale > 1 and pair and value and value > pair.shares and re.match(r"\s*\d{1,3}(?:,\d{3})+(?!\.\d*[1-9])", m.group()) and (
                    whole_shares := _int(m["v"])) and whole_shares <= pair.shares:
                value = whole_shares                # "1,700,000" pledged of "270" 万股
            glued = m.end() < len(rest) and not rest[m.end()].isspace() and "," not in m.group() and value != 0
            if glued and rest[m.end()] not in "质冻标托设无未不境国其(":
                break                               # the number opens a name
            waiting = bool(tail.states) and tail.states[-1][1] is None
            if not waiting and value and re.match(r"\s*[ABH]\s*股\s*(?:\d|$)", rest[m.end():]) and "\n" in m.group():
                break                               # the change of the next line, which has the other class of shares
            if waiting and tail.states[-1][0][0] in "无不没未" and _CLASS_BEHIND.match(rest[m.end():]):
                value = 0                           # "无 -316,704,584 H 股 24.15": the change of the line, before the next class
            if waiting:
                if m is short and tail.states[-1][0][0] not in "无不没未":
                    value = _behind_the_page_end(rest, m, pair)
                tail.states[-1][1] = value
            elif tail.nature is not None:
                break
            elif tail.states:
                if "," not in m.group() and value != 0:
                    break
                tail.states.append([None, value])
            elif len(tail.numbers) >= most:
                break
            else:
                tail.numbers.append(value)
                tail.cut = m is short
        elif m := _BEFORE_STATE.match(rest):
            pass
        else:
            break
        place += m.end()
    if nature_last and tail.nature is None and (m := _NATURE_START.match(text[place:])):
        tail.nature = re.sub(r"\s+", "", m["n"])
        place += m.end()
    if nature_last and (m := _CLASS_BEFORE.match(text[place:])):
        place += m.end()
        if tail.nature is None:                     # "无 - A 股 国家": the class stands before the nature
            behind = _NATURE_START.match(text[place:])
            tail.nature = re.sub(r"\s+", "", behind["n"] if behind else m["c"])
            place += behind.end() if behind else 0
    tail.end = place
    return tail


def _behind_the_page_end(rest: str, cut: re.Match, pair: _Pair | None) -> int | None:
    """The number whose last digits stand alone on a line behind the page end: "79,239,99" and "0"."""
    missing = 3 - len(cut.group().rpartition(",")[2])
    page = re.compile(r"[^\f\d]*\f").match(rest, cut.end())
    if not page or not missing:
        return None
    line = re.compile(rf"\n\s*(\d+)[^\S\n]*(?=\n|$)").search(rest, page.end(), page.end() + 200)
    if not line or len(line[1]) != missing or re.search(r"\d,\d", rest[page.end():line.start()]):
        return None
    value = _int(cut.group() + line[1])
    return value if pair and value and value <= pair.shares else None


def nature_follows(rest: str) -> bool:
    return bool(_NATURE_START.match(rest) or re.match(rf"\s*(?:{_GROUPED}|0\s|[-/]+\s)", rest))


_LEAD_NOTE = re.compile(r"\s*(?:\(\s*\d\s*\)|注\s?\d?)\s*$")
_LEAD_NUMBER = re.compile(rf"(?:^|(?<=\s))(?P<v>[-+]?{_GROUPED}|\(\s*{_GROUPED}\s*\)|[-+]?\d+(?:\.00)?|-{{1,2}}|/|不适用|未知|无)\s*$")
#: a change that no name can end with, whatever the header says
_SURE_LEAD = re.compile(rf"(?:^|(?<=\s))(?P<v>[-+]?{_GROUPED}|\(\s*{_GROUPED}\s*\))\s*$")


def _strip_lead(text: str, limit: int, shares_first: bool) -> tuple[int, list]:
    """(where the name side ends, the numbers that stand between it and the pair), at most ``limit`` of them.

    Where the shares come first, a grouped number in front of them is the change even if the header, broken over
    lines, does not show that column.
    """
    end, numbers = len(text), []
    if limit and (note := _LEAD_NOTE.search(text)) and _SURE_LEAD.search(text[:note.start()]):
        end = note.start()
    while len(numbers) < limit and (m := _LEAD_NUMBER.search(text[:end])):
        numbers.insert(0, _int(m["v"]) if m["v"][-1] in "0123456789)" else None)
        end = m.start()
    if not numbers and shares_first and (m := _SURE_LEAD.search(text)):
        return m.start(), [_int(m["v"])]
    return end, numbers


def join_name(raw: str) -> str:
    """A name as printed, its lines joined: no blank beside a Chinese character, one between Latin words."""
    raw = _KANGXI.sub(lambda m: _one(m.group()), raw.replace("\f", " "))
    raw = re.sub(r"^\s*\d{1,2}\s*[、.．](?!\d)\s*", "", raw)       # "1、" before the name
    raw = re.sub(r"^\s*(?:(?:股\s*份\s*)?数\s*量|[数量态股例])\s*\n\s*(?=\S)", "", raw)    # the last line of the table's header
    raw = re.sub(r"^\s*(?:未\s*质\s*押\s*或\s*冻\s*结|(?:质\s*押)?\s*或\s*冻\s*结\s*[-－\d]?)\s*\n?\s*(?=\S{2})", "", raw)
    parts = raw.split()
    out = ""
    for part in parts:
        if out and out[-1].isascii() and part[0].isascii() and (out[-1].isalnum() or out[-1] in ".,)&'") and (
                part[0].isalnum() or part[0] in "(&"):
            out += " "
        out += part
    out = re.sub(r"0?[(（][ABH]股[)）]$", "", out)
    out = re.sub(r"^[ABH](?=[\u4e00-\u9fff]{4})(?!股)", "", out)               # "A中央汇金…": the class of the shares
    # the number of a footnote, or the 0 of the next cell; "林汝捷1" and "林汝捷2" are two persons and stay
    return re.sub(r"(?<=[\u4e00-\u9fff])0$|(?<=[\u4e00-\u9fff)）])\d(?:、\d)+$|(?<=公司)(?:注?\s*\d{1,2})$|(?<=公司[)）])(?:注?\s*\d{1,2})$|(?<=有限合伙[)）])(?:法人|\d)$", "", out)


def name_key(name: str) -> str:
    """One spelling for comparisons: plain characters, no blanks, dashes or marks in front."""
    text = re.sub(r"\s+", "", plain(name)).upper()
    return re.sub(r"[-_~·•●.,'\"“”‘’、#*]", "", text)


def _header_end(text: str) -> int:
    """Where the last word of the table's header in ``text`` ends; 0 when it has none."""
    last = None
    for last in _HEADER_LAST.finditer(text):
        pass
    return last.end() if last else 0


_ENDS = re.compile(r"(?:公司|集团|厂|局|会|部|院|所|中心|大学|学校|计划|产品|基金|组合|账户|专户|信托|合伙\)|\(LOF\)|\(QDII\)|沪|深|号|期|基金会|企业|合作社|银行|LTD\.?|LIMITED|"
                   r"INC\.?|PLC|CO\.?|FUND|AG|\.|\)|[A-Z\d]|金|社|资金|分红|户|投资|支行|分行|办公室)$", re.I)
_CONTINUES = re.compile(r"^(?:号|[-－—–\)）、,，.。&]|有限公司|份有限|限公司|公司|责任公司|股份有限|基金$|资基金|券投资|投资基金$|型证券|证券投资基金$|合伙\)|伙\)|划$|金$|计划$|理计划|司)")
_BROKEN = re.compile(r"(?:有限|股份|有限责任|责任|股份有|证券投|证券投资|投资基|资基|混合型|指数|公|司-|[-－(（、]|有|有限合|(?<!组)合|限|证|开放式|交易型|配置|灵活|管理有限|资产管理|管理计|集合资|资产管)$")


def _unfinished(name: str) -> bool:
    text = plain(name)
    return bool(_BROKEN.search(text)) or text.count("(") > text.count(")")


def _width(line: str) -> float:
    """The width of a printed line: one for a Chinese character, half for a Latin one."""
    return sum(0.5 if c.isascii() else 1.0 for c in line.strip())


def _lines(piece: str) -> list[str]:
    return [line.strip() for line in re.split(r"[\n\f]+", piece) if line.strip()]


def _split_name(piece: str, before: list[str], full: float, known: set[str]) -> tuple[list[str], list[str], bool]:
    """Divide the lines between two rows with a page end in them: (rest of the name ``before``, next name, sure).

    ``full`` is the width of the column. A cell goes on behind the page end only if its last line was full, and
    every line of a cell but the last is about full. ``known`` holds the names of the other list.
    """
    lines = _lines(piece)
    if not lines or not before:
        return [], lines, True
    options = []
    for k in range(len(lines)):
        whole, following = join_name("\n".join(before + lines[:k])), join_name("\n".join(lines[k:]))
        score = 0.0
        for cell in (before + lines[:k], lines[k:]):
            score -= sum(1.5 for line in cell[:-1] if _width(line) < full - 1.6)
        score -= 2 * _unfinished(whole)
        score -= 3 * bool(_CONTINUES.search(plain(following)))
        score -= 2 * (plain(following).count(")") > plain(following).count("("))
        score += bool(_ENDS.search(plain(whole)))
        score += bool(_ENDS.search(plain(following)) or len(following) <= 4)
        score += 4 * (name_key(whole) in known) + 4 * (name_key(following) in known)
        score -= 2 * bool(_TWO_NAMES.search(plain(following))) + 2 * bool(_TWO_NAMES.search(plain(whole)))
        options.append((score, -k, k))
    options.sort(reverse=True)
    best = options[0]
    sure = best[0] >= 0 and (len(options) == 1 or best[0] - options[1][0] >= 1.5)
    return lines[:best[2]], lines[best[2]:], sure


#: the end of one name with the start of another right behind it
_TWO_NAMES = re.compile(r"(?:基金|计划|组合|有限公司|合伙\)|产品|专户|账户)(?:中国(?!证券)|全国社|基本养老|香港中央|招商银行|交通银行|兴业银行|中信银行|平安银行|上海浦东|"
                        r"华夏银行|光大银行|民生银行|广发银行|北京银行|宁波银行|浙商银行|中央汇金)")


def _assign(holder: Holder, tail: _Tail, columns: tuple[str, ...], lead: list) -> None:
    """Give the numbers around the pair the meaning the header names."""
    pair_at = max((columns.index(c) for c in ("percent", "shares") if c in columns), default=0)
    after_pair = [c for c in columns if c in ("change", "restricted", "unrestricted") and columns.index(c) > pair_at]
    if lead and "start" in columns:
        if len(lead) == 2 and None not in lead and sum(lead) == holder.shares:
            holder.change = lead[1]
    elif lead and ("change" not in columns or columns.index("change") < pair_at):
        holder.change = lead[-1]
    numbers = tail.numbers
    if after_pair[:2] == ["restricted", "unrestricted"] and numbers and numbers[0] == -(holder.shares or 0):
        numbers = [None, holder.shares, *numbers[1:]]       # "-  3,095,205": none restricted, all free
    if after_pair[:1] == ["restricted"] and numbers and numbers[0] in range(1, 10):     # the mark of a footnote, or a misprint
        numbers = numbers[1:] if len(numbers) > 1 else [None]
    got, rest = {}, []                              # fewer numbers than columns: which cell is blank is not known
    if len(numbers) >= len(after_pair):
        got, rest = dict(zip(after_pair, numbers)), numbers[len(after_pair):]
    holder.change = got.get("change", holder.change)
    value, free = got.get("restricted"), got.get("unrestricted")
    if free is not None and value is not None and value + free != holder.shares:
        value = None                                # a blank cell has moved the numbers of the row
    if value is not None and holder.shares is not None and 0 <= value <= holder.shares:
        holder.restricted = value
    # states
    words = [s for s in tail.states if s[0]]
    found = []
    change_behind = "change" in columns and "state" in columns and columns.index("change") > columns.index("state")
    for place, (word, number) in enumerate(tail.states):
        if word is None:
            continue
        second = next(iter(tail.states[place + 1:]), ["", None])
        if word in ("质押冻结", "冻结质押") and number and second[0] is None and second[1] and max(number, second[1]) <= (holder.shares or 0):
            # the words below each other in one cell and the numbers in the next: the first belongs to the first
            for state, value in zip((word[:2], word[2:]), (number, second[1])):
                found.append(dict(_STATE_WORDS)[state])
                setattr(holder, found[-1], value)
            continue
        hits = [state for chinese, state in _STATE_WORDS if chinese in word]
        if word == "有":
            found.append("number_without_a_word")
            holder.state_shares = number
        elif word[0] in "无不没否" and number and change_behind:
            found.append("none")                    # the number is the change of the holding, the column behind the state
        elif word[0] in "无不没否" and number and number >= 1000 and number != holder.shares or hits and word[0] == "未" and number:
            found.append("contradictory")           # "无 47,982,376"; the whole holding again is a form of some companies
            holder.state_shares = number
        elif hits and word[0] in "无不没未":
            found.append("none")
        elif hits and number == 0:                  # "质押 0": the form names the state and the number denies it
            found.append("none")
        elif hits:
            if len(hits) > 1:
                found += hits
                holder.state_shares = number
            elif hits[0] == "other":
                found.append("other")
                holder.state_shares = (holder.state_shares or 0) + number if number is not None else holder.state_shares
            elif word.startswith("轮候"):
                found.append("frozen")
                holder.queued = _together(holder.queued, number, None) if number is not None else holder.queued
            else:
                found.append(hits[0])
                old = getattr(holder, hits[0])
                if number is not None:
                    setattr(holder, hits[0], number if old is None else old + number if old + number <= (holder.shares or 0) else max(old, number))
        else:
            found.append("unknown" if word == "未知" else "none")
    real = [s for s in dict.fromkeys(found) if s in ("pledged", "frozen", "marked", "other")]
    if real:
        holder.state = "+".join(real)
    elif words:
        holder.state = "contradictory" if "contradictory" in found else found[0]
    elif "start" in columns:                        # Beijing: one column for each state, without a word
        if len(rest) == 2 and "state" in columns and all(n is None or n == 0 or n >= 100 for n in rest):
            holder.pledged, holder.frozen = (n or None for n in rest)       # "1 0" is the number of the tenth row
            holder.state = "+".join(w for w, n in zip(("pledged", "frozen"), rest) if n) or "none"
        else:
            holder.state = "blank" if "state" in columns else "no_column"
    else:
        rest = [n for n in rest if not n or n >= 1000]      # "2": the number in front of the next row
        if rest and tail.cut:                       # "874,241,62": a number, and nobody can say which
            holder.state = "number_without_a_word"
        elif rest and not rest[-1] and ("state" in columns or rest[-1] == 0):
            holder.state = "none"                   # a dash or 0 in the column of the state
        elif numbers_left := [n for n in rest if n]:
            holder.state, holder.state_shares = "number_without_a_word", numbers_left[0]
        else:
            holder.state = "blank" if "state" in columns else "no_column"
    for name in ("pledged", "frozen", "marked", "state_shares"):
        if (value := getattr(holder, name)) and holder.shares and value > holder.shares:
            holder.above_holding = True             # kept as printed: "8,000,000 … 质押 80,000,000"


def _pledge_without_a_word(holder: Holder, tail: _Tail, cells: str) -> None:
    """The columns are the restricted shares and "质押股份数量": a number in the second is a pledge, whatever stands in the first."""
    if tail.states or tail.cut:
        return
    if len(tail.numbers) == 1 and tail.numbers[0] and re.match(r"[^\S\n]{2,}\S", cells):       # the first cell is blank
        holder.restricted, holder.state = None, "pledged"
        holder.pledged = tail.numbers[0]
    elif len(tail.numbers) == 2 and tail.numbers[1]:
        holder.state, holder.pledged, holder.state_shares = "pledged", tail.numbers[1], None
    holder.above_holding = bool(holder.pledged and holder.pledged > holder.shares)


def _together(old: int | None, number: int, held: int | None) -> int:
    """The shares of a state printed on two lines, one for each contract; the same number again or a sum above ``held`` is no sum."""
    both = (old or 0) + number
    return number if old is None else both if (held is None or both <= held) and old != number else max(old, number)


def _add_states(row: Holder, again: Holder) -> None:
    """Give ``row`` what a second line of the same holder says."""
    real = [w for r in (row, again) for w in (r.state or "").split("+") if w in ("pledged", "frozen", "marked", "other")]
    if real:
        row.state = "+".join(dict.fromkeys(real))
    elif row.state in (None, "blank", "no_column") or again.state == "contradictory":
        row.state = again.state or row.state
    for name in ("pledged", "frozen", "marked", "state_shares"):
        if (number := getattr(again, name)) is not None:
            setattr(row, name, _together(getattr(row, name), number, row.shares))
    if again.queued is not None:
        row.queued = _together(row.queued, again.queued, None)
    for name in ("nature", "restricted", "change"):
        if getattr(row, name) is None:
            setattr(row, name, getattr(again, name))
    row.above_holding |= again.above_holding
    row.printed = f"{row.printed} + {again.printed}"[:160]


def _join_repeats(rows: list[Holder]) -> int:
    """How many lines were joined to an earlier line of the same holder.

    The same name with the same shares is the same holder, wherever its second line stands: companies print the whole
    row once for each state, or a row twice, and the table then has more than ten lines. So are two neighbours with the same
    shares and percentage and another state of which one name is a piece of the other. Two rows stay two holders where
    their shares differ (two accounts, two classes of shares), or where the table has just ten lines, the two stand side
    by side and nothing in them differs: then the company counts them as two of the ten.
    """
    kept: list[Holder] = []
    places: dict[tuple, int] = {}
    for n, row in enumerate(rows):
        key = (name_key(row.name or ""), row.shares, row.share_classes)
        at = places.get(key) if row.shares and key[0] else None
        if at is not None and not (len(rows) <= 10 and rows[n - 1] is kept[at] and row.state == kept[at].state and (
                row.pledged, row.frozen, row.marked) == (kept[at].pledged, kept[at].frozen, kept[at].marked)):
            _add_states(kept[at], row)
            continue
        places.setdefault(key, len(kept))
        kept.append(row)
    if len(rows) > 10:
        for at in range(len(kept) - 1, 0, -1):
            above, row = kept[at - 1], kept[at]
            if above.shares and (above.shares, above.percent, above.share_classes) == (row.shares, row.percent, row.share_classes) and (
                    above.state != row.state and (name := one_name(above.name or "", row.name or "")) is not None):
                above.name, junk = name
                if m := re.search(_ANY_STATE, plain(junk)):         # "控股集团 有限公司 有法人 冻结" between the two
                    word = dict(_STATE_WORDS)[re.sub(r"\s+", "", m.group())[-2:]]
                    above.state = "+".join(dict.fromkeys([*(w for w in (above.state or "").split("+") if w in dict(_STATE_WORDS).values()), word]))
                _add_states(above, row)
                del kept[at]
    joined = len(rows) - len(kept)
    rows[:] = kept
    return joined


def one_name(one: str, two: str) -> tuple[str, str] | None:
    """(name, what stands before it) where one of two names is a piece of the other: "质徐诚东" and "徐诚东".

    What stands in front of the piece belongs to the cells between the two lines, what stands behind it ends the name.
    """
    long, short = (one, two) if len(one) >= len(two) else (two, one)
    if len(name_key(short)) < 2 or long == short or (at := plain(long).find(plain(short))) < 0:
        return None
    if re.match(r"\s*[-－—–]", long[at + len(short):]):      # a manager, and the account of a product it manages
        return None
    return long[at:], long[:at]


#: what may stand between a row and a second state of it that has a line of its own
_STATE_AGAIN = re.compile(rf"(?:\s|[\[(]\s*注\s*\d?\s*[\])])*(?P<n>{_NATURE})?(?:\s*[\u4e00-\u9fff]{{2,6}}$)?(?:[\[\]]|注|并|部\s*分|人民币|\s|\d|[;,、/()+.-]|及|或|被|司\s*法|轮\s*候|累\s*计|股\s*份|[ABH]\s*股|无限售条件|质\s*押|冻\s*结|标\s*记|托\s*管|保\s*管)*")
_ZERO_STATE = re.compile(rf"{_ANY_STATE}\s+[0-](?=\s)")
_LONE = re.compile(rf"(?<![\d.,]){_GROUPED}(?![\d%])")


def _finish_nature(row: Holder, cell: list[str], begun: str, piece: str) -> str:
    """Complete the nature of ``row`` that a page end cut after ``begun``; returns the name of the next row.

    The nature stands behind the name, so what the new page prints before the rest of the nature is the rest
    of the name of the same row.
    """
    text = plain(piece)
    for word in ("境内自然人", "境外自然人", "境内非国有法人", "境外法人", "国有法人", "国家"):
        if word.startswith(begun) and len(word) > len(begun):
            rest = r"\s*".join(word[len(begun):])
            if m := re.search(rf"(?<=\s){rest}(?=\s|$)", text[(at := text.index("\f")):]):
                row.nature = word
                cell += _lines(piece[:at + m.start()])
                row.name = join_name("\n".join(cell))
                return re.sub(r"^\s*0{1,2}(?=\s)", "", piece[at + m.end():])   # the last zeros of a number cut there
    return piece


_BEGUN = ("境内非国有法", "境内非国", "境内非", "境内自然", "境内自", "境外自然", "境外自", "境外法", "国有法")


def _woven_nature(piece: str) -> tuple[str, str, bool] | None:
    """(nature, the name without it, whether all of it is there), where name and nature share their lines.

    "深圳市一体正润资 境内非国 / 产管理有限公司 有法人": the last words of lines that follow each other make up a nature.
    """
    lines = piece.split("\n")
    words = [re.search(r"(?<=\S)\s+([\u4e00-\u9fff]{1,7})\s*$", plain(line)) for line in lines]
    for i, first in enumerate(words):
        if not first:
            continue
        joined, best = "", None
        for j in range(i, min(i + 5, len(lines))):
            if not words[j]:
                break
            joined += words[j][1]
            if joined in _NATURES or (j == len(lines) - 1 and joined in _BEGUN):
                best = (joined, j)
        if best:
            nature, j = best
            name = [line[:words[k].start()] if i <= k <= j else line for k, line in enumerate(lines)]
            return nature, "\n".join(name), nature in _NATURES
    return None


#: with fewer rows that agree on a total, or with a total no listed company has, nothing has been checked
MIN_FITTING, MIN_TOTAL, MAX_TOTAL = 3, 10_000_000, 600_000_000_000
_LETTER_BY_LETTER = re.compile(r"(?<=\s)[\d,.](?=\s)")


def in_ten_thousands(table: Table) -> Table | None:
    """The table as one of 万股 where it prints fractions of shares without naming the unit."""
    numbers = re.findall(r"(?<![\d.,])\d{1,3}(?:,\d{3})*\.\d{1,6}(?![\d%])", table.text)
    parts = [n for n in numbers if float(n.replace(",", "")) > 100 or len(n.partition(".")[2]) > 2]
    broken = [n for n in parts if float(n.replace(",", "")) % 1]
    return replace(table, scale=10_000) if table.scale == 1 and len(broken) >= 5 and len(broken) > len(parts) / 2 else None


_CHANGE_BETWEEN = re.compile(rf"((?<![\d.,])\d{{1,2}}\.\d{{1,2}}%?\s+)([-+]?{_GROUPED}|-{{1,2}}|0|不变)(?=\s)(\s+{_GROUPED})")


def change_left_out(table: Table) -> Table | None:
    """The table without the changes that stand between the percentage and the shares: the two are then side by side."""
    if not {"percent", "change"} <= set(table.columns) or table.columns.index("percent") > table.columns.index("change"):
        return None
    text, found = _CHANGE_BETWEEN.subn(lambda m: m[1] + " " * len(m[2]) + m[3], table.text)
    return replace(table, text=text, columns=tuple(c for c in table.columns if c != "change")) if found >= MIN_FITTING else None


def read_all(table: Table, known: frozenset[str] | set[str] = frozenset()) -> Reading:
    reading = Reading("all", "unreadable")
    if len(_LETTER_BY_LETTER.findall(table.text)) > 60:
        reading.note = "digits apart"               # which digits make up one number is not certain
        return reading
    if "start" in table.columns:                    # "7,214,523 - / 455,000 6,759,523": the sign on the line above
        table = replace(table, text=re.sub(r"(?<=\s)0\s+0\.0{2,4}%(?=\s)", lambda m: " " * len(m.group()), re.sub(
            r"-(\s+)(?=\d{1,3},\d{3})", r"\1-", table.text)))
    pairs, total, unit = _choose_pairs(table)
    if "start" in table.columns:                    # "7,027,026 5": the last number of a row and the number of the next row
        pairs = [p for n, p in enumerate(pairs) if p.decimals or "%" in table.text[p.start:p.end + 1] or not any(
            q.shares == p.shares and (q.decimals or "%" in table.text[q.start:q.end + 1]) for q in pairs[max(0, n - 2):n])]
        if sum(p.decimals > 0 for p in pairs) > len(pairs) / 2:     # "1,836,000 / 3 / 武汉": no percentage, and a name follows
            pairs = [p for p in pairs if p.decimals or p.order == "ps" or "%" in table.text[p.start:p.end + 1]
                     or not re.match(r"\s*[\u4e00-\u9fffA-Z#(]", table.text[p.end:])]
    if sum(_fits(p, total, unit) for p in pairs) < MIN_FITTING or not MIN_TOTAL <= total <= MAX_TOTAL:
        reading.note = "no total" if pairs else None
        return reading
    text, raw, columns = table.text, table.raw, table.columns
    nature_last = "nature" in columns and ("shares" not in columns or columns.index("nature") > columns.index("shares"))
    if "nature" not in columns and len(pairs) >= 4:
        # a header broken by a page end may hide the column: most rows then end with a nature
        ends = [_read_tail(text, p.end, True, 4, p).nature for p in pairs]
        nature_last = sum(n is not None for n in ends) > len(pairs) // 2 and not any(
            _NATURE_END.search(text[a.end:b.start]) for a, b in zip(pairs, pairs[1:]))
    if nature_last and len(pairs) >= MIN_FITTING:   # a header with its lines in disorder: the rows say where the nature stands
        front = text[:pairs[0].start]
        nature_last = not (_NATURE_END.search(front[:_strip_lead(front, 1, True)[0]]) and _read_tail(text, pairs[-1].end, True, 4, pairs[-1]).nature is None)
    before_pair = [c for c in columns if c in ("change", "start") and "percent" in columns
                   and columns.index(c) < columns.index("percent")]
    after_pair = [c for c in columns if c in ("change", "restricted", "unrestricted") and c not in before_pair]
    # the cells behind the pair in which a word may stand for a number, see _read_tail
    words_too = len(after_pair) if "change" in after_pair and "state" in columns and columns.index("change") < columns.index("state") else 0
    header = re.sub(r"\s", "", text[:pairs[0].start])
    only_pledges = bool(re.search(r"质押的?股份", header)) and after_pair == ["restricted"] and not re.search(r"状态|冻结|标记", header)
    rows: list[Holder] = []
    cells: list[list[str]] = []                     # the lines of each name
    tail, waiting_nature, cut, last_pair, last_class = _Tail(end=_header_end(text[:pairs[0].start])), None, "", None, ""
    fitting = [p for p in pairs if _fits(p, total, unit)]
    for pair in pairs:
        if pair.start < tail.end:                   # a number already used by the row before
            continue
        behind = next((p.start for p in fitting if p.start >= pair.end), len(text))
        gap = text[tail.end:pair.start]
        of_class = _CLASS_BEFORE.match(text[pair.end:pair.end + 20])
        if m := re.search(r"(?<=\s)[ABH]\s*股\s*$", plain(gap)):
            gap, of_class = gap[:m.start()], m      # the class of the shares, in a cell before the number
        class_above, last_class = last_class, re.sub(r"\s", "", of_class.group())[:1] if of_class else ""
        end, lead = _strip_lead(gap, len(before_pair), pair.order == "sp")
        nature = None
        if not nature_last and (m := _NATURE_END.search(gap[:end])):
            nature = re.sub(r"\s+", "", m["n"] or m["m"])
            end = m.start("n") if m["n"] else m.start("m")
        elif not nature_last and (m := _NATURE_CUT.search(gap[:end])):
            nature, end = "", m.start("n")
            cut = re.sub(r"\s+", "", m["n"])
        if nature == "境内非国有":
            cut = nature
        skip = _header_end(gap[:end]) if re.search(r"股\s*东\s*名\s*称", gap[:end]) else 0
        if m := re.match(r"\s*\d{1,2}[\s.、](?=\s*\S)", gap[skip:end]) if "start" in columns else None:
            skip += m.end()
        piece = raw[tail.end + skip:tail.end + end]
        name_sure = True
        if not nature_last and nature is None and "nature" in columns and (woven := _woven_nature(piece)):
            nature, piece, whole = woven
            nature, cut = (nature, "") if whole and nature != "境内非国有" else ("", nature)
        if waiting_nature and "\f" in piece:
            piece = _finish_nature(rows[-1], cells[-1], waiting_nature, piece)
        waiting_nature, cut = cut or None, ""
        while not nature_last and rows and (m := _NATURE_INSIDE.search(plain(piece))):
            words = _lines(piece[:m.start("n")])
            if not words or _LONE.search(plain(piece[:m.start("n")])):
                break
            rows.append(Holder(len(rows) + 1, join_name("\n".join(words)), re.sub(r"\s+", "", m["n"]), row_quality="no_numbers"))
            cells.append(words)
            piece = piece[m.end():]
        # "冻结 0" behind a page end, after the rest of the name of the row above
        if rows and rows[-1].shares and "\f" in piece and (m := _ZERO_STATE.search(plain(piece))) and piece[m.end():].strip():
            cells[-1] = cells[-1] + _lines(piece[:m.start()])
            rows[-1].name = join_name("\n".join(cells[-1]))
            piece = piece[m.end():]
        # numbers that no percentage goes with: a row of its own that cannot be read
        while lone := _LONE.search(plain(piece)):
            word = re.search(rf"(?P<w>{_ANY_STATE})(?:\s*\([^()]{{1,60}}\))?\s*$", plain(piece)[:lone.start()])
            between = _STATE_AGAIN.fullmatch(plain(piece)[:word.start()]) if word else None
            if word and rows and rows[-1].shares and rows[-1].state and (between or "\f" in piece[:lone.start()]):
                # another state of the row above, printed under its nature or behind a page end with the rest of its name
                if between:
                    rows[-1].nature = rows[-1].nature or re.sub(r"\s+", "", between["n"] or "") or None
                else:
                    cells[-1] = cells[-1] + _lines(piece[:word.start()])
                    rows[-1].name = join_name("\n".join(cells[-1]))
                kind = dict(_STATE_WORDS)[re.sub(r"\s+", "", word["w"])[-2:]]
                states = [w for w in rows[-1].state.split("+") if w in dict(_STATE_WORDS).values()]
                rows[-1].state = "+".join(dict.fromkeys([*states, kind]))
                place = "state_shares" if kind == "other" else "queued" if re.search(r"轮\s*候\s*$", plain(piece)[:word.start("w")]) else kind
                if number := _int(lone.group()):
                    setattr(rows[-1], place, _together(getattr(rows[-1], place), number, None if place == "queued" else rows[-1].shares))
                    rows[-1].above_holding |= place != "queued" and getattr(rows[-1], place) > rows[-1].shares
                piece = piece[lone.end():]
                continue
            before_lone, _ = _strip_lead(plain(piece)[:lone.start()], len(before_pair), False)
            words = _lines(piece[:before_lone])
            missed = Holder(len(rows) + 1, join_name("\n".join(words)), row_quality="arithmetic_fails",
                            printed=" ".join(piece.split())[:120])
            if m := _NATURE_END.search(plain(missed.name)):
                missed.name = missed.name[:m.start()]
            rows.append(missed)
            cells.append(words)
            rest_at = _read_tail(plain(piece), lone.end(), nature_last, len(after_pair) + 2)
            missed.nature = rest_at.nature
            piece = piece[max(rest_at.end, lone.end()):]
        lines = _lines(piece)
        if rows and "\f" in piece:
            full = max((_width(line) for cell in [*cells, lines] for line in cell), default=0)
            rest, lines, sure = _split_name(piece, cells[-1], full, known)
            cells[-1] = cells[-1] + rest
            rows[-1].name = join_name("\n".join(cells[-1]))
            if not sure:
                rows[-1].name_sure = name_sure = False
        fits = total is not None and _fits(pair, total, unit)
        if not lines and rows and last_pair and fits and "start" in columns and not text[last_pair.end:pair.start].strip():
            # the shares and the percentage at the start of the period, then those at its end
            row, tail = rows[-1], _read_tail(text[:behind], pair.end, nature_last, len(after_pair) + 2, pair, True, table.scale, words_too)
            rows[-1] = row = Holder(row.rank, row.name, row.nature, pair.shares, pair.percent, name_sure=row.name_sure)
            _assign(row, tail, columns, [])
            row.change = pair.shares - last_pair.shares
            row.printed, last_pair = " ".join(text[pair.start:tail.end].split())[:120], None
            continue
        last_pair = pair
        if not lines and rows and rows[-1].shares == pair.shares and rows[-1].percent == pair.percent and fits:
            # the same holder with another state, its name not printed again
            again = Holder(0, "", nature or None, pair.shares, pair.percent)
            tail = _read_tail(text[:behind], pair.end, nature_last, len(after_pair) + 2, pair, "start" in columns, table.scale, words_too)
            _assign(again, tail, columns, lead)
            again.nature, again.printed = again.nature or tail.nature, " ".join(text[pair.start:tail.end].split())[:120]
            _add_states(rows[-1], again)
            reading.repeated += 1
            continue
        if not lines and rows and rows[-1].shares and fits and ("\f" not in piece or class_above == "A" and last_class == "H") and (
                nature in (None, "") and "start" not in columns):
            # a second class of shares of the same holder, whose name is not printed again
            above, tail = rows[-1], _read_tail(text[:behind], pair.end, nature_last, len(after_pair) + 2, pair, False, table.scale, words_too)
            above.shares, above.percent = above.shares + pair.shares, round(above.percent + pair.percent, 8)
            above.restricted = above.change = None  # printed for each class
            above.nature = above.nature or tail.nature
            above.printed = (above.printed + " + " + " ".join(text[pair.start:tail.end].split()))[:120]
            continue
        cells.append(lines)
        name = join_name("\n".join(lines))
        if table.scale > 1 and "change" in columns: # "艾利 322.224": the change, in 万股 with decimals
            name = re.sub(r"[-+]?\d[\d,]*\.\d+$", "", name)
        holder = Holder(len(rows) + 1, name, nature or None, name_sure=name_sure)
        tail = _read_tail(text[:behind], pair.end, nature_last, len(after_pair) + 2, pair, "start" in columns, table.scale, words_too)
        if fits:
            holder.shares, holder.percent = pair.shares, pair.percent
            _assign(holder, tail, columns, lead)
            if only_pledges:
                _pledge_without_a_word(holder, tail, text[pair.end:tail.end])
        else:
            holder.row_quality = "arithmetic_fails"
        if nature_last:
            holder.nature = tail.nature
            if tail.nature is None and (m := _NATURE_CUT_LAST.match(text[tail.end:])):
                tail.end += m.end()
                waiting_nature = re.sub(r"\s+", "", m["n"])
        holder.printed = " ".join(text[pair.start:tail.end].split())[:120]
        rows.append(holder)
        if len(rows) == 30:
            break
    if rows:
        rest = raw[tail.end:]
        if "\f" in rest and rest.strip():           # the last name may go on behind a page end
            lines = [x for x in re.split(r"[\n\f]+", rest) if x.strip()]
            if lines and _unfinished(rows[-1].name):
                rows[-1].name = join_name("\n".join(cells[-1] + lines[:4]))
                rows[-1].name_sure = False
    reading.rows_printed, reading.implied_total, reading.scale = len(rows), total, table.scale
    _drop_index(rows, "start" in columns)
    _grade(reading, rows)
    return reading


_BAD_NAME = re.compile(r"^(?:[/]|0+[\u4e00-\u9fff]|\(?[ABH]股|其他|其它|未知|无(?![锡限棣为])|LIMITED|\d{1,2}(?=[\s\u4e00-\u9fff]))|不适用|人民币普通股|上市外资股|\d,\d{3}|人民币普|(?:境内|境外)(?:自然人|法人|非国有)|国有法人|股份状态|持股比例|\d\.\d\d%?")


#: names that end inside a word: "中国工商银行股", "…－中欧潜力价值灵", "…集合资金信"
_CUT_COMPANY = re.compile(r"有限责$|私募基$|(?:中证|沪深|上证|深证|国证|指数)\d{2,4}$|(?:银行|保险|公司|集团|证券|科技)股$|(?:基金|资产|投资|企业)管$|资金信$|[\u4e00-\u9fff]{6}[的及与和]$")
_CUT_PRODUCT = re.compile(r"(?:股票型|中证金|[自有客户]资|(?:计划|项目).*单|^(?:汇添|中融|前海|平安|浦发|浦银|中邮|工商|工银|鹏华|南方|嘉实|建设|国投|民生|华安|光大|富国|华泰|摩根|大成|北信|景顺|金鹰|交银|"
                          r"国泰|华润|中欧|万家|易方|招商|广发|博时|华夏|银华|兴全|诺安|长信|长城|中银|建信|宁波|农银|中国|华宝|上投|天弘|国寿|社保|华鑫|云南|粤财)[\u4e00-\u9fff]?|"
                          r"[\u4e00-\u9fff]资产|型证券|证券|[灵混开指定集发起联增优]|(?<!组)合)$")
#: the names of two holders: "贵州黎阳航空发动机有限公司上海高毅资产管理合伙企业"
_TWO_COMPANIES = re.compile(r"有限(?:责任)?公司[\u4e00-\u9fff]{4,}(?<!分)(?:有限公司|合伙企业(?:\(有限合伙\))?)$")


#: what the cells beside a name leave in front of it: a state broken in two ("质/押"), a line, a class of shares
_FRONT = re.compile(r"^(?:[\[(（【]\s*注\s*\d*\s*[\])）】](?=.)|[\d.]*[%％][\d\s.%％]*(?:无|未知|不适用)*[\d\s]*(?:其他|境[内外](?:自然人|(?:非国有)?法人)|国有法人)?(?=[\u4e00-\u9fffA-Z]{2})(?!质押)|"
                    r"(?:及|或)?(?:司法|轮候)*(?:冻结|质押)[\d\s]*(?=[\u4e00-\u9fff]{2})(?!数量|[专与]户)|"
                    r"\d(?![号期组年季月])(?=[\u4e00-\u9fff]{2})|[-－—](?=[\u4e00-\u9fff]{2})|合格境外机构投资者(?=.{4})|国家机关(?=.{4})|(?:境[内外])?(?:非?国有)?法人股(?=.{4})|量量(?=[\u4e00-\u9fff]{4})|"
                    r"[.,][\d.,\s]*(?:不适用[\d.,\s]*)?(?=[\u4e00-\u9fff]{2})|0(?:\s+0)*\s+(?=[\u4e00-\u9fff]{2})|无(?=香港中央|中国|中央汇金|全国社保|[A-Z]{3})|[(（][ABH、]+或其他[)）]|[。，；：:]+(?=.)|股(?!份)(?=[\u4e00-\u9fff]{4,}公司$)|[有无]限售条件的?[ABH]股-*\d{0,2}(?=\S{3})|(?:国内|境内)非国有法人(?=.{4})|[─—=\\¬|+*]+(?=[^─—=\\¬|+*])|[质押类](?=[\u4e00-\u9fffA-Z]{4})(?!押)|(?:不详)+(?=.)|注\s*\d+(?=\S{4})|情形(?=.{4})|法人股(?=.{4})|"
                    r"A\+H股(?=.)|人民币普通股(?=.{2})|国家(?=[A-Z]{4})|0(?=[\u4e00-\u9fff]))")
#: and what follows it: the marks of notes, a class of shares, a nature printed without a blank
_BACK = re.compile(r"(?:\s*[(（\[【]\s*注?\s*\d{0,2}\s*[)）\]】]|(?<=.{4})注\s*\d{0,2}|[⑴-⒇①-⑳]|(?<=[a-zA-Z\u4e00-\u9fff)）])\+|(?<=[A-Z]{3})0|(?<=[公司组合基金）)划])(?:国有)?0?[ABH]股|[\ue000-\uf8ff]+|"
                   r"(?<=[\u4e00-\u9fff)）])[.,]\s?\d[\d.,\s]*(?:不适用[\d.,\s]*)?|(?<=[\u4e00-\u9fff)）])\d+\.\d\d|"
                   r"[(（](?:以下)?(?:简称|曾用名)[^()（）]{2,40}[)）]\d?|[(（][“”\"][^()（）]{2,20}[“”\"][)）]\d?|"
                   r"(?<=^[\u4e00-\u9fff]{2})(?P<p>境[内外]自然人)|(?<=^[\u4e00-\u9fff]{3})(?P<q>境[内外]自然人)|"
                   r"[(（]附注\s?\d*[)）]|(?<=[公司合伙金）)资])境内?一般(?:有?法人)?(?:0 0)?|(?<=[公司合伙金）)])有法人|(?<=[A-Z])境内?外法人|(?<=\S{4})合格境外机构投资者|(?<=[公司合伙金）)])\d+[%％]\d*|"
                   r"(?<=[委理][员事]会)\d(?:[，,、]\d)*|(?<=[\u4e00-\u9fff]公司)\d(?:[，,、]\d)+|(?<=公司)(?:国有法人)?[ABH]股[、,，和][ABH]股|(?<=.{2})(?:质押|冻结)|(?<=财政部)\d|(?<=国家电网|长江电力)\d|(?<=集团)\d|"
                   r"(?<=[公司合伙金）)])[股无]|(?<=组合)\d|(?<=LIMITED)\d|新进|(?<=[公司合伙金划）)部])(?P<n>其他|未知|(?:境内|境外)?(?:一般|非?国有)?法人|社会法人股|基金、?理财产品等?(?:其他)?)(?:\(\d+\)|（\d+）|00)?)$")
_TWICE = re.compile(r"(证券投资基金|有限公司|资产管理计划|基金)\1$")
#: the end of another name in front of this one
_TAIL_FIRST = re.compile(r"^(?:(?:交易型开放式指数|[票混合]*型)?证券投资基金|(?:年|期)?(?:员工持股)?计划|权?投资合伙企业|(?:企业)?\((?:有限合伙|LOF|QDII)\))(?=[^\s()-])")


#: "…有限责任公司国有法人-H股"
_NATURE_AND_CLASS = re.compile(r"(?<=[公司合伙金）)])(?P<n>国有法人|境外法人|境内法人|其他)?\s*[-－]\s*[ABH]\s*股$|(?<=[公司合伙金）)])(?P<o>[国境][有内外]法人)股$|(?<=.{4})/$|(?<=[司会])\d?,\d{1,2}$|(?<=^[\u4e00-\u9fff]{2})[ABH]股$|(?<=^[\u4e00-\u9fff]{3})[ABH]股$")


_SHORT_NAME = re.compile(r"[(（](?P<said>(?:以?下)?(?:简称|称)[:：]?)?[“”\"‘’']*(?P<n>[^()（）“”\"‘’']{2,40})[“”\"‘’']*[)）]\d?$")
#: a former name, or a short one with brackets inside, up to the end: "（曾用名：某某企业（有限合伙））", "【以下简称“某某”】"
_FORMER_NAME = re.compile(r"(?<=\S{2})[(（【\[]\s*(?:以下简称|简称|曾用名|原名称?为?|原称|前身为|更名前)")
#: the class of the shares behind a name, and the mark of a note
_CLASS_LAST = re.compile(r"(?<=[a-zA-Z\u4e00-\u9fff\d)）])(?<!中国)(?<!神州)\s*[0-9]?\s*(?:(?:国家|国有)\s*-?\s*)?(?:A\s*股\s*[、,+和]?\s*)?(?<![A-Z])[ABH]\s*股$|(?<=.{2})\s*[(（【\[]?\s*[*＊]?\s*附?注\s*\d{1,2}\s*[)）】\]]?$")
_NO_SHORT_NAME = re.compile(r"合伙|有限(?:公司|伙)|险$|型$|[户期]$|融资融券|LOF|QDII|FOF|\d$")


def without_short_name(name: str) -> str:
    """The name without the short name that the report adds behind it for its own use: "兖矿集团有限公司（兖矿集团）".

    It is one where the report says so (以下简称), or where its characters stand in the name in the same order. A bracket that belongs
    to the name stays: （有限合伙）, （集团）, （香港）, （LOF）.
    """
    if bracket := _FORMER_NAME.search(name):
        end, depth = len(name), 0
        for place in range(bracket.start(), len(name)):
            depth += (name[place] in "(（【[") - (name[place] in ")）】]")
            if depth == 0:
                end = place + 1
                break
        name = name[:bracket.start()].rstrip() + (name[end:] if name[end:end + 1] in ("-", "－", "—") else "")
    found = _SHORT_NAME.search(name)
    if not found or not name[:found.start()]:
        return name
    rest = iter(name[:found.start()])
    short = re.fullmatch(r"[\u4e00-\u9fff]{3,14}", found["n"]) and not _NO_SHORT_NAME.search(plain(found["n"])) and all(c in rest for c in found["n"])
    return name[:found.start()].rstrip() if found["said"] or short else name


_DIGITS_OF_A_CELL = re.compile(r"(?<=[\u4e00-\u9fff)）]),\d{1,3}\.?(?=[\u4e00-\u9fff])")


#: the end of a name at the start of the next one, with the end of the nature that stood beside it: "股有限公司 人" + "汕头市…"
_END_FIRST = re.compile(r"(?P<end>[\u4e00-\u9fff]{0,4}?有\s*限\s*(?:责\s*任\s*)?公\s*司|限\s*公\s*司|合\s*伙\s*企\s*业\s*[(（]\s*有\s*限\s*合\s*伙\s*[)）])\s*"
                        r"(?P<nature>境内|境外|非?国有法人|有?法人|人(?!民币))?\s*\d?\s*(?:(?:冻结|质押)\s*)?(?=[\u4e00-\u9fff#*]{2}|[A-Z]{2})(?!约定购回|客户|转融通|回购|未确认|未明确|破产|第[一二三四五]|员工)")
_BRACKET_FIRST = re.compile(r"(?P<end>[(（](?:有限合伙|LOF|QDII)[)）])\s*\d{0,2}\s*(?=[\u4e00-\u9fff#*]{2}|[A-Z]{2})")
#: the start of a name in Latin letters behind the end of a Chinese one: "某某集团有限公司HKSCC NOMINEES" + "LIMITED"
_LATIN_AFTER = re.compile(r"(?:公司|基金|计划|银行|[(（](?:有限合伙|LOF|集团)[)）])(?P<latin>\s*[A-Z][A-Za-z.,&\s-]{2,})$")


def move_ends(rows: list[Holder]) -> None:
    """Give the pieces of names that a page end or two crossing columns put into the neighbouring row back to their own."""
    for above, row in zip(rows, rows[1:]):
        a, b = above.name or "", row.name or ""
        if a and b and not _ENDS.search(plain(re.sub(r"(?:投资)$", "", a))) and (m := _END_FIRST.match(b)) and len(a) >= 4:
            rest = b[m.end():]
            if (cell := re.search(r"\d?未{1,2}$", a)) and rest.startswith("知"):
                a, rest = a[:cell.start()], rest[1:]
            elif m["nature"]:
                a = re.sub(r"(?:境[内外](?:非(?:国有法?)?|自然)?|非?国有法?)$", "", a)
            elif cell := re.search(r"\d未{1,2}知$", a):
                a = a[:cell.start()]
            if re.search(r"(?<![金数智测自温主])控$", a) and re.match(r"有限|集团", m["end"]):
                a += "股"                            # the 股 of 控股 went with the cell of the class of shares
            above.name, row.name = a + m["end"], rest
            above.name_sure = row.name_sure = True          # name_doubt looks at both once more
        elif (m := _BRACKET_FIRST.match(b)) and re.search(r"(?:企业|中心|基金|计划|投资|合伙)$", a):
            above.name, row.name, row.name_sure = a + m["end"], b[m.end():], True
        elif (m := _LATIN_AFTER.search(a)) and re.match(r"[A-Z]", b):
            above.name, row.name = a[:m.start("latin")], f"{m['latin'].strip()} {b}"
            above.name_sure = row.name_sure = True


_PRINTED_NATURE = r"境内非国有法人|境内一般法人|境[内外]自然人|境外法人|(?<!非)国有法人|国家法人"
#: the nature and what follows it, joined to the end of a name; the nature at its start; the cells of the state inside it
_NATURE_LAST = re.compile(rf"(?<=[\u4e00-\u9fffA-Za-z)）.]{{2}})(?P<n>{_PRINTED_NATURE})(?:股东|持股|股)?\s*(?:A\s*股?\s*[、,+和]?\s*H\s*股|[\d.,%\s]+)?$")
_NATURE_FIRST = re.compile(rf"^(?:股东|无)?(?P<n>{_PRINTED_NATURE})(?=[\u4e00-\u9fff]{{2}}|[A-Z]{{2}})(?!股|持股)")
_STATE_INSIDE = re.compile(r"(?<=[\u4e00-\u9fff])\.\s?[\d,.]*\s*(?:不适用|质押|冻结|标记|无)\s?[\d,.]+\s?(?=[\u4e00-\u9fff])")
_STATE_LAST = re.compile(r"(?<=公司)(?:质押|冻结|标记)\s*\d[\d,]{4,}$")


#: "中国基工商银行…证券投资基金金、理财产品7": the nature 基金、理财产品 in the column beside the name, and the next row's number
_WOVEN_FUND = re.compile(r"(?<=基金)金、理财产品等?\d{0,2}$")


def clean_name(row: Holder) -> None:
    """Take off a name what the cells beside it left; a nature found there is the row's if it has none."""
    if m := _DIGITS_OF_A_CELL.search(row.name or ""):       # "投资管理有限,3公司": the end of a number broken over two lines
        row.name, row.name_sure = row.name[:m.start()] + row.name[m.end():], False
    if m := _WOVEN_FUND.search(row.name or ""):
        row.nature, row.name_sure = row.nature or "基金、理财产品", False
        row.name = re.sub(r"基(?!金)", "", row.name[:m.start()], count=1)
    before = None
    while before != row.name and row.name:
        before = row.name
        row.name = _STATE_LAST.sub("", _STATE_INSIDE.sub("", row.name))
        if m := _NATURE_LAST.search(row.name):
            row.name, row.nature = re.sub(r"^无(?=[\u4e00-\u9fff]{2,3}$)", "", row.name[:m.start()]), row.nature or m["n"]
        if m := _NATURE_FIRST.match(row.name):
            row.name, row.nature = row.name[m.end():], row.nature or m["n"]
        if (m := _FRONT.match(row.name)) and len(row.name) > m.end():
            row.name = row.name[m.end():]
        if (m := _NATURE_AND_CLASS.search(row.name) or _BACK.search(row.name)) and m.start() >= 2:
            row.nature = row.nature or m["n"] or next((m.groupdict().get(k) for k in "opq" if m.groupdict().get(k)), None)
            row.name = row.name[:m.start()]
        row.name = re.sub(r"(?<=.{4})[,，]?\s*其中[:：]?\s*[-－]?$", "", _CLASS_LAST.sub("", row.name)).rstrip()
        row.name = _TWICE.sub(r"\1", without_short_name(row.name))


#: words and signs of other cells and of the text around the table; a pledge is part of the name of some accounts only
_OF_THE_TABLE = re.compile(r"[%％①-⑳]|(?<!金)控有限|^民币|^[否是]\s?\d|^通股$|^\W*(?:CO\.?,?\s?)?(?:LIMITED|LTD)\W*$|(?:公司|基金|计划|[(（](?:有限合伙|LOF)[)）])[A-Z][A-Za-z]{3,}(?![^(（]*[)）])|(?:本|上年?度?|年?初?至|系|^)报告期|(?<!资)本集团|较(?:上年|年?期)初|同比|上年同期|\d年\d+月\d+日(?!已?更名)|[（(](?:千|万)元|未经审计|销售费用|主要系|季度报告|"
                           r"自自?然?人人?$|自然人(?!民)|境[内外]?一般|境内非?[公国]?有?法|非国有法?人?|国有法|有法人|(?<!公司)(?<!非)法人[\u4e00-\u9fff\d]|境外上市|不适用|"
                           r"(?:质押|冻结|标记)(?!专?用?[户宝证]|与户|集合|股票|式|专项|融资|担保|资产|回购)|^[\W\d_]*$")


def table_text(name: str) -> bool:
    """Whether what stands in the place of a name is, at least in part, text of the table and no name."""
    return bool(_OF_THE_TABLE.search(name)) or len(name.strip()) == 1


def name_doubt(name: str) -> bool:
    text = plain(name)
    if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", text) and not re.match(r"公司|基金|计划|限公司|有限", text):
        return False                                # a person: "李国有"
    last = re.split(r"[-－—]", text)[-1]
    if last != text and (len(last) == 1 or re.search(r"银行|基金|资产|证券", text[:-len(last)]) and _CUT_PRODUCT.search(last)):
        return True
    if table_text(name) or re.search(r",\s?\d|普通股", text) or re.fullmatch(rf"[\d\s.,]+|\W*注\W*|{_ANY_STATE}", text) or text.startswith("其中") or _TAIL_FIRST.match(text) or _CUT_COMPANY.search(text) or _TWO_COMPANIES.search(text):
        return True
    return not name_key(name) or bool(_CONTINUES.search(text) or _unfinished(name) or _BAD_NAME.search(text) or _OTHER_TABLE.search(text)
                                      or text.count(")") > text.count("(")) or len(text) > 90 or (
        len(name_key(name)) < 2)


def _drop_index(rows: list[Holder], always: bool = False) -> None:
    """Take the number of the row off the names where the table numbers its rows and no blank stands behind."""
    for r in rows if always else ():                # "1 0王玉琴": the digits below each other
        r.name = re.sub(r"^1\s0(?=[^\d\s])", "10", r.name) if r.rank == 10 else r.name
    numbered = [r for r in rows if re.match(rf"{r.rank}(?=[\u4e00-\u9fff#*\s])", r.name)]
    if always or [r.rank for r in numbered] == [1] or len(numbered) >= max(3, len(rows) // 2):
        for r in numbered:
            r.name = r.name[len(str(r.rank)):].strip()


#: words of the tables that may stand beside this one on a page; no holder is called so
_OTHER_TABLE = re.compile(r"金额|科目|流动资产|流动负债|应[收付](?:票据|账款|利息|款项)|预[收付]款|应交税费|税金及附加|投资收益|税[后前]|变动原因|变动比例|所致|现金流|收到的|支付的|财务费用|营业(?:收入|外|成本)|减值损失|增减比例|资产负债表|利润表|本期|货币资金")


#: a cell of the class of shares alone, which is no name
_ONLY_A_CLASS = re.compile(r"\W*(?:注\d?)?\W*(?:人民币(?:普(?:通股?)?)?|境[内外]上市外资股?|[ABH](?:[、和及+/][ABH])?股)(?:无|未知)?\W*")
#: the class and the state that belong to the row above: "A股 无 重庆市水利投资(集团)有限公司"
_CLASS_FIRST = re.compile(r"^[ABH]股[\s-]*(?P<w>无(?![锡限棣为])|未知)?(?=[^\s股、+/)）-]{3})")


def _join_classes(rows: list[Holder]) -> int:
    """How many rows were joined to the one above, in a list that prints the A and the H shares of a holder one below the other.

    A class that stands behind the percentage begins the name of the next row and is taken off.
    """
    kept: list[Holder] = []
    for row in rows:
        above = kept[-1] if kept else None
        if above and _ONLY_A_CLASS.fullmatch(row.name or "") and row.shares and above.shares and (
                row.percent is not None and above.percent is not None and not re.search(r"[ABH]股", above.name or "")):
            above.shares, above.percent = above.shares + row.shares, round(above.percent + row.percent, 8)
            above.restricted = above.change = None  # printed for each class
            above.printed = f"{above.printed} + {row.printed}"[:120]
            continue
        if m := _CLASS_FIRST.match(row.name or ""):
            row.name = row.name[m.end():]
            if m["w"] and above and above.state == "blank":
                above.state = "none" if m["w"] == "无" else "unknown"
        kept.append(row)
    joined = len(rows) - len(kept)
    rows[:] = kept
    return joined


def _count_once(reading: Reading, rows: list[Holder]) -> None:
    reading.repeated += _join_repeats(rows)
    for rank, row in enumerate(rows, 1):
        row.rank = rank
    reading.tie_at_tenth = len(rows) > 10 and rows[9].shares is not None and rows[9].shares == rows[10].shares


def _grade(reading: Reading, rows: list[Holder]) -> None:
    # a class of shares or 有 in the place of a name, and no number: a cell of the row above, which takes no rank
    cells = [r for r in rows if r.shares is None and (r.name == "有" or r.name and _ONLY_A_CLASS.fullmatch(r.name))]
    rows[:] = [r for r in rows if r not in cells]
    if any(r.shares is None and _OTHER_TABLE.search(r.name) for r in rows):
        rows[:] = [r for r in rows if r.shares is not None or r.name and not _OTHER_TABLE.search(r.name)]
        reading.rows_printed = len(rows)
        for rank, row in enumerate(rows, 1):
            row.rank = rank
    _drop_index(rows)
    joined, reading.rows_printed = _join_classes(rows), len(rows) + reading.repeated
    move_ends(rows)
    for row in rows:
        row.nature = re.sub(r"(?<=法人)股$", "", row.nature or "") or None
        clean_name(row)
        if left := re.search(r"(?:或司法|^不适用)$", row.name or ""):     # "未质押或司法 / 冻结", a state broken over lines
            row.name = row.name[:left.start()]
            row.name_sure = row.name_sure and bool(row.name)
        if name_doubt(row.name):
            row.name_sure = False
    _count_once(reading, rows)
    good = [r for r in rows if r.shares is not None]
    order = [r.shares for r in good]
    reading.order_kept = all(a >= b for a, b in zip(order, order[1:])) if order else None
    reading.rows = rows[:10]
    first = rows[:10]
    if not good:
        reading.quality = "unreadable"
    elif any(r.shares is None or not r.name for r in first):
        reading.quality = "partly"
    elif sum(r.percent or 0 for r in first) > 100.05:
        reading.quality, reading.note = "partly", "percentages add up to more than 100"
    elif len(rows) + joined >= 10:
        reading.quality = "complete"
        reading.note = "one holder fills two of the ten rows" if len(rows) < 10 else None
    else:                                           # with a line left out, nobody can say that the table ends before the tenth
        reading.quality = "partly" if cells else "fewer_than_ten"


# ------------------------------------------------------------------ the list of freely tradable shares

_CLASS_CELL = re.compile(r"\s*(?:\(\s*[ABH]\s*股\s*\)\s*)?(?P<c>" + r"(?:" + "|".join(
    r"\s*".join(w) for w in ("人民币普通股", "境内上市外资股", "境外上市外资股", "境内上市外资", "境外上市外资", "境外上市股", "人民币普通", "人民币股", "普通股",
                             "流通股", "其他", "其它", "未知", "A股", "B股", "H股")) + r")(?:\s*(?:\(\s*[ABH]\s*股?\s*\)|[,、/和及]|股))?(?:\s*[ABH]\s*股(?!东))?)")


def read_free(table: Table, listed: Reading | None = None) -> Reading:
    """The rows of the second list; ``listed`` is what was read of the first, with which rows without a class agree."""
    reading = Reading("free", "unreadable")
    text, raw = table.text, table.raw
    rows: list[tuple] = []
    amount = _WAN if table.scale > 1 else _SHARES
    number = re.compile(rf"(?<![\d.,-])(?P<s>{amount})(?![\d%])")
    in_class = re.compile(rf"\s*(?P<s>{amount}|\d+(?:\.\d+)?)(?![\d%])(?!\s*[、.])")
    first = re.search(r"\d,\d{3}|(?<!\d)\d{6,}|(?:人\s*民\s*币\s*普\s*通\s*股|境\s*内\s*上\s*市\s*外\s*资\s*股)\s*\d", text)
    name_from = search_from = _header_end(text[:first.start()]) if first else 0
    while len(rows) < 30 and (m := number.search(text, search_from)):
        start, end, parts, classes = m.start(), m.end(), [], []
        shares = _scaled(m["s"], table.scale)
        # both numbers of the row broken after the same first digits: "1 1,370,695 人民币普通股 1 1,370,695"
        ahead = re.search(r"\s([1-9]\d?)\s+$", text[name_from:start])
        broken = ahead and re.compile(rf"\s*{_CLASS_CELL.pattern}\s*{ahead[1]}\s+{re.escape(m['s'])}(?!\d)").match(text, end)
        if broken:
            start, end = name_from + ahead.start(1), broken.end()
            shares = _int(ahead[1] + m["s"])
            parts, classes = [shares], [re.sub(r"\s+", "", broken["c"])]
        # a digit of the text beside the table between the number and its class: "4,502,098\n1 \n人民币普通股 4,502,098"
        if note := re.compile(rf"\s*\n\s*\d{{1,2}}\s*\n(?=\s*{_CLASS_CELL.pattern.replace('?P<c>', '?:')}\s*{re.escape(m['s'])}(?!\d))").match(text, end):
            end = note.end()
        while not broken and (cell := _CLASS_CELL.match(text, end)):
            n = in_class.match(text, cell.end())
            classes.append(re.sub(r"\s+", "", cell["c"]))
            end = cell.end()
            if not n:
                break
            parts.append(_scaled(n["s"], table.scale))
            end = n.end()
        if not any(parts):                          # "人民币普通股 0": the column was left blank
            parts = []
        if not parts and (same := re.compile(rf"\s*{re.escape(m['s'])}(?!\d)").match(text, end)):
            parts, end = [shares], same.end()       # the class column is blank or came elsewhere
        if not classes and not parts and "," not in m["s"] and (table.scale == 1 or "." not in m["s"]):
            search_from = m.end()                   # a bare number inside a name ("沪深300")
            continue
        if rows and not text[name_from:start].strip() and shares and parts and (sum(p or 0 for p in parts) == shares or shares in parts):
            # a second class of shares of the holder above, its name not printed again
            a, b, _, held, old_parts, old_classes = rows[-1]
            if old_parts and (sum(p or 0 for p in old_parts) == held or held in old_parts):
                rows[-1] = (a, b, end, held + shares, [held, shares], old_classes + classes)
                name_from = search_from = end
                continue
        rows.append((name_from, start, end, shares, parts, classes))
        name_from = search_from = end
    holders: list[Holder] = []
    cells: list[list[str]] = []
    known = {name_key(r.name): r for r in (listed.rows if listed else []) if r.name_sure and r.shares is not None}
    for row in rows:
        a, b, end, shares, parts, classes = row
        piece, name_sure = raw[a:b], True
        # a class cell left open by the row before ("人民币普通" + "股")
        skip = re.match(r"\s*股?\s*(?=\S)", text[a:b])
        if holders and re.match(r"\s*股\s", text[a:b]):
            piece = raw[a + skip.end():b]
        if m := re.match(r"\s*(?:不\s*适\s*用\s*0?(?=\s))+", plain(piece)):
            piece = piece[m.end():]                 # cells of the pledges, printed in this list too
        if "股东名称" in re.sub(r"\s", "", piece):
            piece = piece[_header_end(plain(piece)):]
        lines = _lines(piece)
        if holders and "\f" in piece:
            full = max((_width(line) for cell in [*cells, lines] for line in cell), default=0)
            rest, lines, sure = _split_name(piece, cells[-1], full, set(known))
            cells[-1] = cells[-1] + rest
            holders[-1].name = join_name("\n".join(cells[-1]))
            if not sure:
                holders[-1].name_sure = name_sure = False
        cells.append(lines)
        name = join_name("\n".join(lines))
        if m := _NATURE_END.search(plain(name)):
            if m["m"]:
                name = name[:m.start("m")]
        if parts and (sum(p or 0 for p in parts) == shares or shares in parts):
            quality = "read"
        else:
            mate = known.get(name_key(name))
            quality = "read" if mate and shares and shares <= mate.shares and (
                mate.restricted is None or mate.shares - mate.restricted == shares) else (
                "arithmetic_fails" if parts else "read_by_order_only")
        ok = quality != "arithmetic_fails"
        holders.append(Holder(len(holders) + 1, name, shares=shares if ok else None, row_quality=quality,
                              share_classes="+".join(classes) or None, name_sure=name_sure,
                              printed=" ".join(text[b:end].split())[:120]))
    if not holders:
        return reading
    reading.rows_printed = len(holders)
    _grade_free(reading, holders, listed)
    return reading


#: words of the statements of a company, which stand behind a table that the page end cut
_MONEY_WORDS = re.compile(r"。|万元|万吨|产量|销量|同比|借款|募集资金|到账|应收|应付|现金|较上年|上年同期|较年初|科目|余额|资产处置|债券|所致|报告期|备付金|拆出资金|金融资产|公开发行|关联关系|披露|《|\d月\d")


def _without_other_rows(rows: list[Holder], listed: Reading | None) -> list[Holder]:
    """The rows of holders: neither a class cell with the number of the row above, nor lines of the company's accounts.

    A complete first list says how large the largest holding is; no holder can have more unrestricted shares than that.
    """
    kept: list[Holder] = []
    for row in rows:
        if kept and row.row_quality == "read_by_order_only" and row.shares == kept[-1].shares and _ONLY_A_CLASS.fullmatch(row.name):
            kept[-1].row_quality = "read"
        elif not (kept and re.fullmatch(rf"{_ANY_STATE}", row.name or "")):     # "质押 37,110,000": the state of the row above
            kept.append(row)
    known = {name_key(r.name) for r in (listed.rows if listed else []) if r.name}
    largest = float("inf")
    if listed and listed.quality == "complete":
        held: dict[str, int] = {}                   # the A and the H shares of one holder may stand in two rows
        for r in listed.rows:
            key = name_key(r.name) if r.name and not _ONLY_A_CLASS.fullmatch(r.name) else next(reversed(held), "")
            held[key] = held.get(key, 0) + r.shares
        largest = max(held.values()) * 1.0001
    loose = [(not r.share_classes or "，" in r.name) and name_key(r.name) not in known for r in kept]
    strange = lambda r: _MONEY_WORDS.search(r.name) and not re.search(r"基金|资管|计划|公司$", r.name)  # noqa: E731
    if any(is_loose and ((r.shares or 0) > largest or strange(r)) for r, is_loose in zip(kept, loose)):
        kept = [r for r, is_loose in zip(kept, loose) if not is_loose or (
            r.name and not strange(r) and not re.match(r"[-\d.,]", r.name) and (r.shares or 0) <= largest)]
    if all(not r.name and not r.share_classes for r in kept):
        return []
    for row in kept:
        if row.shares and (row.shares > largest or re.fullmatch(r"[\d\s.,]+", row.name)):     # "4 5 2,285,280": digits apart
            row.shares, row.row_quality = None, "arithmetic_fails"
    return kept


def _as_in_the_first(reading: Reading, listed: Reading) -> int:
    """How many holders have the shares that the first list gives them, or its unrestricted part."""
    held = {name_key(r.name): (r.shares, r.shares - (r.restricted or 0)) for r in listed.rows if r.name and r.shares}
    return sum(any(abs(r.shares - n) <= n / 1000 for n in held.get(name_key(r.name), ())) for r in reading.rows if r.shares)


def _grade_free(reading: Reading, rows: list[Holder], listed: Reading | None = None) -> None:
    for row in rows:                                # the percentage of the row above, where this list prints one
        row.name = re.sub(r"^\s*(?:占比\s*[(（]?%[)）]?\s*|\d{1,2}\.\d{1,4}\s*%?\s*(?:人民币普通股)?\s*)(?=[\u4e00-\u9fff]{2}|[A-Z]{2})", "", row.name)
    for row in rows:                                # the first holder below such lines: "…贷款增加" + "河南交通投资集团有限公司"
        if (_OTHER_TABLE.search(row.name) or _MONEY_WORDS.search(row.name)) and row.shares:
            mate = next((r for r in (listed.rows if listed else []) if r.name_sure and r.shares and r.shares >= row.shares
                         and len(r.name) < len(row.name) and name_key(row.name).endswith(name_key(r.name))), None)
            row.name = mate.name if mate else row.name
    if any(_OTHER_TABLE.search(r.name) for r in rows):
        # another table stands between the header and the rows
        rows[:] = [r for r in rows if not _OTHER_TABLE.search(r.name) and (r.name or r.shares is not None) and "." not in r.printed.replace(".00", "")]
        reading.rows_printed = len(rows)
    _drop_index(rows)
    rows[:] = _without_other_rows(rows, listed)
    reading.rows_printed = len(rows)
    move_ends(rows)
    for row in rows:
        clean_name(row)
        if name_doubt(row.name):
            row.name_sure = False
    _count_once(reading, rows)
    order = [r.shares for r in rows[:10] if r.shares is not None]
    reading.order_kept = all(a >= b for a, b in zip(order, order[1:])) if order else None
    first = reading.rows = rows[:10]
    if not order:
        reading.quality = "unreadable"
    elif any(r.shares is None or not r.name for r in first):
        reading.quality = "partly"
    elif not reading.order_kept and any(r.row_quality == "read_by_order_only" for r in first):
        reading.quality = "partly"
    else:
        reading.quality = "complete" if len(rows) >= 10 else "fewer_than_ten"


# ------------------------------------------------------------------ the report

_RANKING = {q: i for i, q in enumerate(("complete", "fewer_than_ten", "partly", "unreadable", "not_in_text", "no_text"))}


_TWO_CLASSES = re.compile(rf"(?P<front>(?<![\d.,])\d{{1,2}}\.\d{{1,2}}\s*%?\s+)(?P<a>{_GROUPED})(?P<between>\s*A\s*股[^%]{{0,80}}?(?<![\d.,]))(?P<b>{_GROUPED})"
                          r"(?P<behind>\s*(?:注\s*\d\s*)?H\s*股(?:\s*-(?!\d))*(?:\s*(?:无|未知|不适用)(?=\s))?(?:\s*-(?!\d))*)(?=\s*(?:\d{1,2}\s*[、.]|[\u4e00-\u9fff]{2}))")


def classes_as_one(table: Table) -> Table | None:
    """The table with the H shares of a holder, on a line of their own without a percentage, added to its A shares.

    The percentage is that of both: "20.09% 958,940,400 A 股 - 无 / 2,038,000 注1 H 股".
    """
    raw, text = table.raw, table.text
    for m in _TWO_CLASSES.finditer(table.text):
        both = f"{_int(m['a']) + _int(m['b']):,}"
        if len(both) == len(m["a"]) and len(raw) == len(text):      # every place stays where it was
            low, high = m.start("b"), m.end("behind")
            raw, text = (t[:m.start("a")] + both + t[m.end("a"):low] + " " * (high - low) + t[high:] for t in (raw, text))
    return replace(table, raw=raw, text=text) if text != table.text else None


#: Beijing's interim reports have no column for pledges; they answer below the list: "是否存在质押、司法冻结股份 √是 □否"
_ANSWER_BELOW = re.compile(r"质\s*押\s*、?\s*(?:或\s*)?司\s*法\s*冻\s*结\s*(?:的\s*)?股\s*份\s*(?P<yes>[√□])\s*(?:是|适\s*用)\s*(?P<no>[√□])\s*(?:否|不\s*适\s*用)")
_TABLE_BELOW = re.compile(r"质\s*押\s*股\s*份\s*数\s*量\s*期\s*末\s*持\s*有\s*的\s*司\s*法\s*冻\s*结\s*股\s*份\s*数\s*量(?P<rows>[\s\S]{0,1500}?)合\s*计(?P<total>[^\n]*)")


def pledges_below(text: str, rows: list[Holder]) -> None:
    """Fill the states that a list without their column leaves open from the answer and the small table printed below it.

    Who is not in that table has none, but only where the numbers found add up to its last line. One number in a row of
    two columns is not known to be a pledge.
    """
    answer = _ANSWER_BELOW.search(text)
    if not answer or answer["yes"] == answer["no"] or any(r.state != "no_column" for r in rows if r.shares):
        return
    if answer["no"] == "√":
        for row in rows:
            row.state = "none" if row.shares else row.state
        return
    table = _TABLE_BELOW.search(text, answer.end(), answer.end() + 2000)
    if not table:
        return
    cell, sums, found = rf"({_GROUPED}|0|-)(?![\d,])", [0, 0], {}
    for row in rows:
        name = r"\s*".join(re.escape(c) for c in re.sub(r"\s", "", plain(row.name or "")))
        if row.shares and len(name) > 1 and (m := re.search(rf"(?<=\s){name}\s+{cell}(?:[^\S\n]+{cell})?", table["rows"])):
            found[row.rank] = numbers = [None if n is None else _int(n) if n != "-" else 0 for n in m.groups()]
            sums = [a + (b or 0) for a, b in zip(sums, numbers)]
    totals = [_int(n) for n in re.findall(rf"{_GROUPED}|(?<!\S)0(?!\S)", table["total"])]
    for row in rows:
        pledged, frozen = found.get(row.rank, (0, 0))
        if row.rank in found and frozen is None and pledged:
            row.state, row.state_shares = "number_without_a_word", pledged
        elif row.shares and (row.rank in found or totals == sums and all(None not in n for n in found.values())):
            row.pledged, row.frozen = pledged or None, frozen or None
            row.state = "+".join(w for w, n in (("pledged", pledged), ("frozen", frozen)) if n) or "none"
        row.above_holding |= bool(row.shares) and max(row.pledged or 0, row.frozen or 0, row.state_shares or 0) > row.shares


def _better(a: Reading, b: Reading) -> Reading:
    key = lambda r: (_RANKING[r.quality], -sum(x.shares is not None for x in r.rows))
    return b if key(b) < key(a) else a


def read_top_holders(text: str | None) -> dict[str, Reading]:
    """Both lists as the text of one report prints them."""
    if not text or not text.strip():
        return {kind: Reading(kind, "no_text") for kind in LISTS}
    body = without_running_lines(re.sub(r"(?<=\d)[①-⑳⑴-⒇]|(?<=\d\.\d\d)\.(?=%)", " ", text))  # the number of a note behind a number, "23.36.%"
    result = {kind: Reading(kind) for kind in LISTS}
    tables = find_tables(body)
    for kind in LISTS:
        mine = [t for t in tables if t.kind == kind]
        # one list may be printed as two tables, each under the title, where a page ends inside it
        mine += [Table(kind, f"{a.raw}\n\f\n{b.raw}", f"{a.text}\n\f\n{b.text}", a.start, a.columns, a.scale)
                 for a, b in zip(mine, mine[1:])]
        for table in mine:
            if result[kind].quality != "complete":
                apart = in_ten_thousands(table) if kind == "all" or result["all"].scale > 1 else None
                if kind == "free" and apart:
                    table = apart                   # the first list is one of 万股, and this one has the same fractions
                for one in (table, apart, *((change_left_out(table), classes_as_one(table)) if kind == "all" else ())):
                    if one is not None and result[kind].quality != "complete":
                        read = read_all(one) if kind == "all" else read_free(one, result["all"])
                        if kind == "free" and one.scale == 1:       # 万股, and nothing says so
                            other = read_free(replace(one, scale=10_000), result["all"])
                            if _as_in_the_first(other, result["all"]) > _as_in_the_first(read, result["all"]):
                                read = other
                        result[kind] = _better(result[kind], read)
    if any(not row.name_sure for row in result["all"].rows) and result["free"].rows:
        known = {name_key(row.name) for row in result["free"].rows if row.name_sure}
        for table in tables:
            if table.kind == "all":
                again = read_all(in_ten_thousands(table) or table, known)
                if again.quality == result["all"].quality and sum(r.name_sure for r in again.rows) > sum(
                        r.name_sure for r in result["all"].rows):
                    result["all"] = again
    agree_names(result["all"], result["free"])
    pledges_below(plain(body), result["all"].rows)
    return result


def agree_names(one: Reading, two: Reading) -> None:
    """The same holder has the same name in both lists: a name cut by a page end is completed from the other."""
    for a, b in ((one, two), (two, one)):
        theirs, mine = {r.name for r in b.rows}, [r.name for r in a.rows]
        for row in a.rows:                          # "姚金龙1" and "姚金龙": the number of a footnote
            bare = re.sub(r"(?<=[\u4e00-\u9fff])\d$|^\d(?=[\u4e00-\u9fff]{2,3}$)", "", row.name or "")
            if bare != row.name and bare in theirs and row.name not in theirs and sum(n.startswith(bare) for n in mine) == 1:
                row.name = bare
        for row in a.rows:
            if row.name_sure:
                continue
            key = name_key(row.name)
            for other in b.rows:
                if other.name_sure and len(key) >= 2 and name_key(other.name) == key:
                    row.name_sure = True
                elif other.name_sure and len(key) >= 4 and row.shares and other.shares and (
                        name_key(other.name).startswith(key) or key.startswith(name_key(other.name))
                        or name_key(other.name).endswith(key) or key.endswith(name_key(other.name))) and row.shares == other.shares:
                    row.name, row.name_sure = other.name, True


__all__ = ["LISTS", "LIST_QUALITY", "ROW_QUALITY", "STATES", "Holder", "Reading", "Table", "agree_names", "find_tables",
           "join_name", "name_doubt", "name_key", "plain", "read_all", "one_name", "read_free", "read_top_holders", "table_text",
           "without_running_lines", "without_short_name"]
