"""Number of shareholders as printed in the text of a periodic report.

A report states the number of holders of record at its period end; an annual report
(and some others) also states it at a later date shortly before publication. Both are
read from the extracted text of the document, nothing else. A number is taken only
when it stands directly behind the words that name it and its digits are delimited,
or in one of two fixed tables of the exchanges whose labels wrap around their values
(``split_label``); every other case stays empty with a reason (``QUALITY``). Nothing is
repaired.
"""
from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date

#: values of ``quality``; only the first two come with a number
QUALITY = (
    "read",              # the printed number
    "read_sum",          # sum of the numbers printed for A, B and H shares; no total is printed
    "no_words",          # the text never names a number of shareholders
    "no_number",         # it is named, but no number stands behind the words (column-wise tables, headings)
    "uncertain_digits",  # the digits behind the words are not delimited, or are not a whole count
    "several_columns",   # a second number stands beside it and the text does not say what the columns are
    "implausible",       # outside PLAUSIBLE
    "conflict",          # several different numbers that the rule cannot separate
    "one_class_only",    # only the holders of one share class are stated, and the company has another
    "no_text",           # the document gave no text
    "pages_not_stored",  # the words are not in the stored pages and the document has more (set by the builder)
    "other_company",     # the document is another company's report (set by the builder)
    "before_listing",    # the period ended before the company was listed (set by the builder)
    "one_class",         # the printed cell counts one share class, another is given beside it (set by the builder)
    "wrong_document",    # the document is not the report of this period (set by the builder)
)
LATER_KINDS = ("month_end_before_publication", "fifth_session_before_publication", "stated_date",
               "other_before_publication")
PLAUSIBLE = (1_000, 3_000_000)

#: the last two forms are sentences: "公司共有普通股股东23,456户"
WORDS = re.compile(r"股东(?:总(?:人|户)?数(?:量)?|人数|户数)|共有(?:登记)?(?:普通股)?股东(?=\d[\d,]*(?:户|名|家))"
                   r"|股东(?:总)?共有(?=\d[\d,]*(?:户|名|家))")
_SPACE = re.compile(r"\S+")
#: what may stand between the words and the number: a unit in brackets, a footnote mark, "为", a colon
_BETWEEN = re.compile(r"(?:\((?!其中|A股|H股|B股)[^()]{0,20}\)|合并(?:融资融券)?信用账户|【注?\d?】|注\d?(?=\()|˄户˅|总户数|总人数|总数|[()]|约为|大约|共计|总计|合计|共有"
                      r"|为|约|是|达|计|共|有|:|=|注\d(?=\s)|\[注?\d?\]|[*※])*")
#: a cell ends here: the words before belong to something else
_BOUNDARY = re.compile(r"\d|。|;|单位:?(?:股|户|人)|情况表?|□|√|不适用|适用|如下|说明|[!?]")
#: digits that are part of a label, not values
_LABEL_DIGITS = re.compile(r"第[\d一二三四五六七八九十]{1,3}个?(?:交易|工作)日|[前上](?:[\d一二三四五六七八九十]{1,2})个?(?=交易日|工作日|名|月)")
_DATE = re.compile(r"(?:(?P<y>20\d\d)[年./-])?(?P<m>1[0-2]|0?[1-9])[月./-](?P<d>3[01]|[12]\d|0?[1-9])日"
                   r"|(?P<y2>20\d\d)[./-](?P<m2>1[0-2]|0?[1-9])[./-](?P<d2>3[01]|[12]\d|0?[1-9])(?!\d)"
                   r"|(?P<y3>20\d\d)年(?P<m3>1[0-2]|0?[1-9])月(?:末|底)"
                   r"|(?P<y4>20\d\d)年(?:度)?(?:末|底)"
                   r"|(?P<y5>20\d\d)年(?P<m5>1[0-2]|0?[1-9])月初")
#: labels of other numbers: preferred and special-voting shares, meetings, plans, legal thresholds
_OTHER_NUMBER = re.compile(
    r"优先股|特别表决|表决权恢复|恢复表决权|表决权差异|出席|参加|参会|与会|列席|投票|机构|限售|激励|持股计划|员工|超过|超出|不超|上市前|发行前|"
    r"认购|发行对象|获配|网上发行|存托凭证|可转|转债|债券|子公司|控股股东|新增|增加|减少|变动|变化|前次|法人股东|自然人股东|个人股东|中小")
_PREVIOUS = re.compile(r"上(?:一)?(?:个)?(?:年度?|期|季度?|报告期)(?:末|底)|期初|年初")
_LATER = re.compile(r"披露|公告|公布|刊登|发布|报出|报送|批准|签署|出具|目前|董事会|报告日|月末|月底|日末|交易日|工作日|最新")
#: behind a word of a later date these name the period end again: "...披露公司与实际控制人...报告期末股东总数"
_END_AGAIN = re.compile(r"报告期末|本期末|期末(?:普通股)?股东")
_PERIOD_END = re.compile(r"期末|报告期|季末|年末|半年度末|中期末")
#: a label that names the end of one quarter or half year, with the month it ends in
_QUARTER_END = ((3, re.compile(r"(?<![十0-9])(?:第?一季度?末)")), (6, re.compile(r"半年(?:度)?末|中期末|第?二季度?末")),
                (9, re.compile(r"第?三季度?末")))
#: a count on another basis than the one of the report's table (margin accounts merged or taken apart)
_OTHER_BASIS = re.compile(r"信用账户|融资融券|分拆|未合并|穿透")
#: the class a label or a part of it names
_CLASS = re.compile(r"(?<![A-Za-z])([ABH])股|(内资股|境内上市外资股|境外上市外资股)")
_ITEM = re.compile(
    r"[,、;/和及\s]*(?:其中:?)?[,:]?(?P<class>A股|H股|B股|内资股|境内上市外资股|境外上市外资股)(?:普通股|流通股)?(?:的)?"
    r"(?:记名|登记|登记在册)?(?:股东|持有人)?(?:总?[户人]?数)?(?:\([^()]{0,16}\))?(?:为|有|:)*(?P<n>\d{1,3}(?:,\d{3})+|\d+)(?:户|名|人|位|家)?")
_TOTAL = re.compile(r"[,、;)]*(?:合计|总计|共计|总数|总户数|共)(?:为|有|:)*(?P<n>\d{1,3}(?:,\d{3})+|\d+)(?=户|名|人|家)")
_GROUPED = re.compile(r"\d{1,3}(?:\s*,\s*\d(?:\s*\d){2})+")
_PLAIN = re.compile(r"\d+")
#: what stands beside a number on the same row: a further grouped number, a count below a thousand, or a dash
_BESIDE = re.compile(r"[^\S\f]*(?:户|人|名)?[^\S\f]+(\d{1,3}(?:,\d{3})+|\d{1,3}|-)(?![\d,.%、年月日])")
#: the header of a table with one column for each share class
_CLASS_COLUMNS = re.compile(r"A股(?:股东)?[HB]股(?:股东)?")
#: a footnote mark between the words and a grouped number: "注1 630,879"
_FOOTNOTE = re.compile(r"\(?(?<![备附])注\s?\d\)?(?=\s+\d{1,3},\d{3})")


_NUM = r"\d{1,3}(?:,\d{3})+|\d+"
#: a preferred share's code in a table headed "股东人数": "360003浦发优1"
_SHARE_CODE = re.compile(r"(?:360|140)\d{3}(?=[\u4e00-\u9fff]{0,4}优)")
#: the annual-report summary table, four labelled columns whose labels wrap around the values: flat, the first
#: part of each label, the values, then the rest of the labels. ``(其中A`` is an annotation left open
_NOTE = r"(?:户|名)?(?:\([^()\d]{0,12})?"
_FOUR = re.compile(rf"(?:报告期末?|期末普通股)[^\d。]{{0,16}}?(?P<n>{_NUM}){_NOTE}(?:本?年度|年)报[^\d。]{{0,24}}?"
                   rf"(?P<m>{_NUM}){_NOTE}(?:报告期末?|持有特别)[^\d。]{{0,16}}?(?:{_NUM}|-|—|无|不适用|/)(?:本?年度|年)报")
#: the same in a quarterly report: period end and restored preferred shares
_TWO = re.compile(rf"报告期末普通[^\d。]{{0,12}}?(?P<n>{_NUM}){_NOTE}报告期末表决权")
#: where the sentence about a number ends, and what it says of the A shares within it
_A_CUT = re.compile(r"。(?!其中)|披露|公告|月末|月底|前10名|前十名|优先股|交易日|年报")
_A_BEFORE = re.compile(rf"(?<![\d,])(?P<n>{_NUM})(?:户|名|家)?(?:为)?A股(?:普通股)?(?:股东|持有人)")
_A_AFTER = re.compile(r"(?<![A-Za-z])(?:A股|内资股)(?:普通股)?"
                      r"(?P<who>(?:记名|登记(?:在册)?)?(?:股东|持有人)?(?:总?[户人]?(?:总?数)?)?(?:\([^()]{0,16}\))?)"
                      rf"(?:为|有|:)*(?P<n>{_NUM})(?P<unit>户|名|家|人)?")
_OTHER_CLASS = re.compile(r"[HB]股|外资股")
#: a count of one share class anywhere in the report, the class before or behind it; never an amount of shares
_CLASS_NAMES = r"A股|H股|B股|内资股|境内上市外资股|境外上市外资股"
_CLASS_COUNTS = (
    re.compile(rf"(?<![A-Za-z])(?P<c>{_CLASS_NAMES})(?:普通股)?(?:记名|登记(?:在册)?)?(?:股东|持有人)?(?:总?[户人]?(?:总?数)?量?)?"
               rf"(?:\([^()]{{0,16}}\))?(?:为|有|:)*(?P<n>{_NUM})(?![\d,]*股|[\d.,]*%|年|月)"),
    re.compile(rf"(?<![\d,.])(?P<n>{_NUM})(?:户|名|家)?(?:为)?(?P<c>{_CLASS_NAMES})(?:普通股)?(?:股东|持有人)"),
)


#: the count of another share class that stands with the A count (text without white space): directly behind
#: it ("179,149(A股);33(H股)"), a little further on, or in a note that says the company also has them
_PAIR = re.compile(rf"(?:户|名)?\(A股\)\)?[、,;:]*(?P<n>{_NUM})(?:户|名)?\((?P<c>[HB])股\)")
_PAIR_ON = re.compile(rf"(?:户|名)?\)?[、,;:]*(?P<n>{_NUM})(?:户|名)?\((?P<c>[HB])股\)")
_BEHIND = (
    # never an amount of shares ("151,055万股")
    re.compile(rf"(?<![A-Za-z])(?P<c>[HB])股(?:登记)?(?:股东)?(?:户数|人数|总数|数)?(?:为|:)?(?P<n>{_NUM})(?![\d,]*(?:[股万亿]|\.\d)|[\d.,]*%|年|月)"),
    # the number before the class, unless the class has its own behind it ("100,033户H股股东33户")
    re.compile(rf"(?P<n>{_NUM})(?:户|名)(?P<c>[HB])股(?:登记)?股东(?!(?:户数|人数|总数|数)?(?:为|:)?\d)"))
#: a label of preferred holders that runs straight into the class
_PREFERRED = re.compile(r"优先股(?:股东)?总?[户人]?总?数?量?(?:\([^()]{0,8}\))?[:为,]?$")
_BESIDES = re.compile(rf"另有(?P<c>[HB])股(?:股东)?(?P<n>{_NUM})户")
#: how far behind the A count its companion may stand, in characters without white space
_CLASS_REACH = 60


def _as_printed(number: int) -> str:
    return rf"(?<![\d,.])(?:{number:,}|{number})(?!\d|,\d)"


def _says_later(stretch: str) -> bool:
    """Whether the last date named in ``stretch`` is a later one than the period end."""
    said = list(_LATER.finditer(stretch))
    return bool(said) and not any(m.start() >= said[-1].end() for m in _END_AGAIN.finditer(stretch))


def _sentence_before(flat: str, at: int, reach: int) -> str:
    return flat[max(0, at - reach):at].rsplit("。", 1)[-1]


def _next_class(flat: str, at: int, seen: set[str]) -> tuple[re.Match, int] | None:
    """(the next count of a class not yet seen behind ``at``, where it ends), if it surely belongs there."""
    if (pair := (_PAIR_ON if seen else _PAIR).match(flat, at)) and pair["c"] not in seen:
        return pair, pair.end()
    tail = flat[at:at + _CLASS_REACH]
    hits = sorted((m for pattern in _BEHIND for m in pattern.finditer(tail) if m["c"] not in seen), key=re.Match.start)
    if not hits:
        return None
    first, between = hits[0], tail[:hits[0].start()]
    if (_says_later(between) or (seen and "A股" in between)
            or _PREFERRED.search(flat[max(0, at + first.start() - 30):at + first.start()])):
        return None
    return first, at + first.end()


def second_classes(text: str, a: int) -> tuple[dict[str, int], str] | None:
    """({"H" or "B": holders}, where they were read) for a report that prints ``a`` A-share holders.

    None when the report gives no other class, or gives one class two different numbers. A count of a
    later date or of preferred shares is not taken.
    """
    flat, found, where = _Text(text).flat, {}, []

    def note(match: re.Match, start: int, end: int) -> None:
        number, values = int(match["n"].replace(",", "")), found.setdefault(match["c"], set())
        if number not in values:
            values.add(number)
            where.append(flat[max(0, start - 30):end + 3])

    for here in re.finditer(_as_printed(a), flat):
        if _says_later(_sentence_before(flat, here.start(), 40)):
            continue
        at, seen = here.end(), set()
        while step := _next_class(flat, at, seen):
            match, at = step
            note(match, here.start(), at)
            seen.add(match["c"])
    for match in _BESIDES.finditer(flat):
        before = _sentence_before(flat, match.start(), _CLASS_REACH)
        if not _says_later(before) and not _PREFERRED.search(before):
            note(match, match.start(), match.end())
    if not found or any(len(values) != 1 for values in found.values()):
        return None
    return {name: values.pop() for name, values in found.items()}, " | ".join(where)


def breakdown_adds_up(text: str, total: int) -> bool:
    """Whether the report prints ``total`` followed by an A count and another class that add up to it."""
    pattern = (rf"{_as_printed(total)}(?:户)?[,;(]*其中:?A股(?:股东)?(?:户数|数)?(?:为|:)?(?P<a>{_NUM})(?:户)?[;,、]+"
               rf"[HB]股(?:股东)?(?:户数|数)?(?:为|:)?(?P<n>{_NUM})")
    return any(int(m["a"].replace(",", "")) + int(m["n"].replace(",", "")) == total
               for m in re.finditer(pattern, _Text(text).flat))


@dataclass(frozen=True)
class HolderReading:
    holders: int | None = None              # at the period end
    holders_later: int | None = None        # at the later date the report also gives
    later_date_kind: str | None = None      # one of LATER_KINDS
    other_values: tuple[int, ...] = ()      # further different numbers printed for the period end
    label: str | None = None                # the words in front of the number that was taken
    snippet: str | None = None
    quality: str = "no_words"
    holders_a: int | None = None            # holders of A shares, where the report prints them by class
    split_label: bool = False               # taken from a table whose labels wrap around its values


@dataclass(frozen=True)
class Mention:
    """One place where the words stand with something behind them."""
    when: str                   # "end" or a later kind
    value: int | None
    reason: str | None          # why there is no value
    share_class: str | None     # "A", "B", "H" when the label names one class
    rank: int                   # how clearly the label names the period end: 2, 1 or 0; -1 on another basis
    label: str
    snippet: str
    place: int
    summed: bool = False
    a: int | None = None        # the number printed for A shares beside or inside this one


class _Text:
    """The normalised text, the same without white space, and the way back."""

    def __init__(self, text: str):
        self.full = _FOOTNOTE.sub("", unicodedata.normalize("NFKC", text))
        self.starts, self.flat_starts, parts, length = [], [], [], 0
        for run in _SPACE.finditer(self.full):
            self.starts.append(run.start())
            self.flat_starts.append(length)
            parts.append(run.group())
            length += len(run.group())
        self.flat = "".join(parts)

    def full_index(self, flat_index: int) -> int:
        run = bisect_right(self.flat_starts, flat_index) - 1
        return self.starts[run] + flat_index - self.flat_starts[run]


def read_number(text: str) -> tuple[int | None, str | None, int]:
    """(number, why not, characters used) of the digits at the start of ``text``, white space kept.

    Grouped digits end after the third digit behind the last comma: what follows does not belong to them.
    Digits without a comma must be followed by a unit of persons, by white space, by punctuation or by the end.
    """
    grouped = _GROUPED.match(text)
    match = grouped or _PLAIN.match(text)
    if not match:
        return None, "no_number", 0
    value = int(re.sub(r"[\s,]", "", match.group()))
    used = match.end()
    rest = text[used:]
    tight = rest.lstrip()
    if not grouped and re.match(r"20\d\d\s*年\s*(?:\d{1,2}\s*月|末|底)", text):
        return None, "no_number", used              # a date, not a count
    if re.match(r"股(?!东)|\s+股(?!\s*[\u4e00-\u9fff])", rest):
        return None, "uncertain_digits", used       # "2,500,000股" is an amount of shares
    if tight[:1] in ("%", "万", "亿") and tight[:2] not in ("万元", "亿元"):
        return None, "uncertain_digits", used
    if grouped and re.match(r",\s*\d", tight):
        return None, "uncertain_digits", used       # a further group that is not complete: the grouping is broken
    if decimals := re.match(r"\.(\d+)", rest):
        # "9,769.00" is 9769; any other fraction is not a whole count
        return (value, None, used + decimals.end()) if decimals[1] == "00" else (None, "uncertain_digits", used)
    if grouped:
        return value, None, used
    if not rest or tight[:1] in ("户", "人", "名", "位", "家") or rest[0] in "。;,、()[]:/|":
        if rest[:1] == "," and rest[1:2].isdigit():
            return None, "uncertain_digits", used
        return value, None, used
    if rest[0].isspace():
        # digits that go on after the space may be the rest of a broken number ("1\n1,284"), unless they open a
        # heading ("2.4", "2、"), a date or a short phrase ("2 前10名")
        after = re.match(r"\s+(\d+)", rest)
        if after and not re.match(r"\s+(?:\d{1,2}\s*(?:[.、]|(?![户人名位家])[\u4e00-\u9fff])|\d+\s*(?:年|月))", rest):
            return None, "uncertain_digits", used
        return value, None, used
    return None, "uncertain_digits", used


def _date_of(match: re.Match, period: date) -> tuple[int, int, int]:
    g = match.groupdict()
    if g["y4"]:
        return int(g["y4"]), 12, 31
    if g["y3"]:
        month = int(g["m3"])
        return int(g["y3"]), month, 31 if month in (1, 3, 5, 7, 8, 10, 12) else 30 if month != 2 else 28
    if g["y5"]:
        return int(g["y5"]), int(g["m5"]), 1
    if g["y2"]:
        return int(g["y2"]), int(g["m2"]), int(g["d2"])
    month, day = int(g["m"]), int(g["d"])
    if g["y"]:
        return int(g["y"]), month, day
    return period.year + ((month, day) < (period.month, period.day)), month, day


def _when(label: str, period: date) -> str | None:
    """"end", a later kind, or None when the label names another number or another date."""
    if _OTHER_NUMBER.search(label[-30:]) or _PREVIOUS.search(label):
        return None
    if any(month != period.month and pattern.search(label) for month, pattern in _QUARTER_END):
        return None                             # "三季度末股东总数" in a report of another quarter
    dates = [_date_of(m, period) for m in _DATE.finditer(label)]
    end = (period.year, period.month, period.day)
    month_end = bool(re.search(r"月末|月底|月的?最后", label))
    fifth = bool(re.search(r"(?:第|前)[五5]个?(?:交易|工作)日", label))
    if dates:
        last = dates[-1]
        if last == end or (last[:2] == end[:2] and last[2] >= 28):
            return "end"
        if last < end:
            return None
        return "month_end_before_publication" if month_end else \
            "fifth_session_before_publication" if fifth else "stated_date"
    said = list(_LATER.finditer(label))
    if not said or ("非报告期" not in label and any(m.start() >= said[-1].end() for m in _END_AGAIN.finditer(label))):
        return "end"
    if month_end:
        return "month_end_before_publication"
    return "fifth_session_before_publication" if fifth else "other_before_publication"


def _cell_start(flat: str, word_start: int) -> int:
    """Where the label of the words at ``word_start`` begins."""
    lead = flat[max(0, word_start - 60):word_start]
    masked = _DATE.sub(lambda m: "@" * len(m.group()), lead)
    masked = _LABEL_DIGITS.sub(lambda m: "@" * len(m.group()), masked)
    cut = 0
    for boundary in _BOUNDARY.finditer(masked):
        cut = boundary.end()
    return word_start - len(lead) + cut


def _classes(doc: _Text, at: int) -> tuple[dict[str, int], int | None, int] | None:
    """({class: number}, stated total, end) of a list such as "A股股东#户,H股股东#户" at ``at`` in the flat text."""
    flat, parts, place = doc.flat, {}, at
    if flat[place:place + 1] == "(":
        place += 1
    while item := _ITEM.match(flat, place):
        name = {"内资股": "A", "境内上市外资股": "B", "境外上市外资股": "H"}.get(item["class"], item["class"][0])
        if name in parts:
            break
        number, place = int(item["n"].replace(",", "")), item.end()
        # the flat text glues the next item to a number without commas: check the digits where they stand
        start = doc.full_index(item.start("n"))
        if "," not in item["n"] and read_number(doc.full[start:start + 40])[0] != number:
            return None
        parts[name] = number
    if not parts:
        return None
    total = _TOTAL.match(flat, place)
    return parts, int(total["n"].replace(",", "")) if total else None, total.end() if total else place


#: a report that reprints the corrected section of an EARLIER report ("...2016年年度报告...更正补充如下:")
_REPRINT = re.compile(r"(?:年度|季度)报告[^。]{0,120}?(?:更正|修订)(?:及|和|、)?(?:补充)?如下[::]?")
#: how far behind such a sentence the reprinted rows reach, in characters without whitespace
_REPRINTED = 400


def _a_behind(flat: str, at: int) -> int | None:
    """The number of A-share holders stated just behind the number that starts at ``at``."""
    number = re.compile(_NUM).match(flat, at)
    if not number:
        return None
    tail = flat[number.end():number.end() + 140]
    tail = tail[:cut.start()] if (cut := _A_CUT.search(tail)) else tail
    if (found := _A_BEFORE.search(tail)) and found.start() <= 40:
        return int(found["n"].replace(",", ""))
    for found in _A_AFTER.finditer(tail):
        if found.start() <= 40 and (found["who"] or found["unit"]):
            return int(found["n"].replace(",", ""))
    return None


def _a_by_sum(flat: str, holders: int, lowest: int) -> int | None:
    """An A-share count of the report that, with a printed H- or B-share count, makes exactly ``holders``."""
    if not _OTHER_CLASS.search(flat):
        return None                             # most companies have A shares only: nothing to add up
    a_counts, others = set(), set()
    for pattern in _CLASS_COUNTS:
        for found in pattern.finditer(flat):
            (a_counts if found["c"] in ("A股", "内资股") else others).add(int(found["n"].replace(",", "")))
    fitting = {a for a in a_counts if a >= lowest and holders - a in others}
    return fitting.pop() if len(fitting) == 1 else None


def split_mentions(text: str) -> list[Mention]:
    """Numbers in the two tables whose labels wrap around their values."""
    doc, found = _Text(text), []
    for pattern in (_FOUR, _TWO):
        for match in pattern.finditer(doc.flat):
            # the labels wrap, and a page can end inside them: the table's title or the rest of its labels must
            # name holders, and the words before the first value must not name a capital
            last = "m" if "m" in match.groupdict() else "n"
            if not re.search(r"股东|东总数", doc.flat[max(0, match.start() - 120):match.end() + 400]) or re.search(
                    r"股本|股份|优先", doc.flat[match.start():match.start(last)]):
                continue
            window = doc.flat[match.start():match.end() + 200]
            later = "fifth_session_before_publication" if re.search(r"第[五5]个?交易日", window) else \
                "month_end_before_publication" if re.search(r"月末|月底", window) else "other_before_publication"
            start = doc.full_index(match.start())
            snippet = " ".join(doc.full[start:doc.full_index(match.end() - 1) + 1].split())[:120]
            for group, when in (("n", "end"), ("m", later)):
                if group not in match.groupdict():
                    continue
                position = doc.full_index(match.start(group))
                value, _, _ = read_number(doc.full[position:position + 60])
                if value == int(match[group].replace(",", "")):
                    found.append(Mention(when, value, None, None, 2, doc.flat[match.start():match.start("n")][-60:],
                                         snippet, start))
        if found:
            break
    return found


def mentions(text: str, period: date) -> tuple[list[Mention], bool]:
    """(every number behind the words that belongs to the period end or to a later date, words found at all)."""
    doc = _Text(text)
    flat, found, words, pending, pending_when = doc.flat, [], False, -1, None
    reprints = list(_REPRINT.finditer(flat))
    for word in WORDS.finditer(flat):
        words = True
        if any(m.end() <= word.start() < m.end() + _REPRINTED for m in reprints):
            continue
        start = _cell_start(flat, word.start())
        between = _BETWEEN.match(flat, word.end())
        at = between.end()
        label = flat[start:at]
        classes = _classes(doc, at)
        head = flat[start:word.start()]
        number_here = at < len(flat) and flat[at].isdigit()
        if number_here and _SHARE_CODE.match(flat, at):
            continue
        if not number_here and not classes:
            # a label without a value: a heading, or the first column of a table that prints the values later
            if (kind := _when(label, period)) and not re.match(r"和|及|、|,", flat[at:at + 1]):
                pending, pending_when = at, kind
            continue
        named = head + word.group() + between.group()
        # a note that counts margin accounts another way names its date once for the whole sentence
        around = flat[max(0, word.start() - 90):at]
        sentence = around[around.rfind("。") + 1:]
        other_basis = bool(_OTHER_BASIS.search(sentence[-60:]))
        when = _when(sentence if other_basis and _DATE.search(sentence) and not _DATE.search(named) else named, period)
        if when is None:
            continue
        # labels of two dates in front of one number: which of them it belongs to cannot be said
        columnwise = pending >= start and pending_when != when and bool(WORDS.search(flat, start, word.start()))
        class_named = _CLASS.findall(head)
        share_class = None
        if len(class_named) == 1:
            share_class = class_named[0][0] or {"内资股": "A", "境内上市外资股": "B"}.get(class_named[0][1], "H")
        if not class_named and word.group().startswith("股东") and head[-1:] in ("A", "B", "H"):
            share_class = head[-1]                  # "H股东户数": the class without its "股"
        rank = -1 if other_basis else 2 if _PERIOD_END.search(head) else 1 if "普通股" in head or _DATE.search(head) else 0
        where = doc.full_index(start)
        value = reason = a_shares = None
        summed = False
        if number_here:
            position = doc.full_index(at)
            value, reason, used = read_number(doc.full[position:position + 60])
            stop = position + used
            if "\f" in doc.full[doc.full_index(word.end() - 1):position]:
                value, reason = None, "uncertain_digits"
            beside = _BESIDE.match(doc.full, stop) if value is not None else None
            # "A股 H股 / 报告期末股东总数 341,380 1,041": one number for each class, or the other is missing.
            # The header stands over the next row as well ("截至本报告披露日前一月末股东总数 150,883 804")
            header = _CLASS_COLUMNS.search(flat[max(0, start - 20):word.start()]) or (
                beside and _CLASS_COLUMNS.search(flat[max(0, start - 120):word.start()]))
            if header:
                share_class = None
                a_shares = value
                if beside and beside[1] != "-":
                    value, summed, stop = value + int(beside[1].replace(",", "")), True, beside.end()
                elif value is not None:
                    share_class = "A"
            elif beside and "," in beside[1] and int(beside[1].replace(",", "")) <= PLAUSIBLE[1]:
                value, reason = None, "several_columns"
            if not header and value is not None:
                a_shares = value if share_class == "A" else None if share_class else _a_behind(flat, at)
        else:
            parts, total, end = classes
            a_shares = parts.get("A")
            stop = doc.full_index(end - 1) + 1
            if "\f" in doc.full[doc.full_index(word.end() - 1):stop]:
                continue
            if total is not None:
                value = total
            elif len(parts) > 1:
                value, summed = sum(parts.values()), True
            else:
                (share_class, value), = parts.items()
        if columnwise:
            value, reason = None, "no_number"
        snippet = " ".join(doc.full[where:stop + 20].split())[:120]
        found.append(Mention(when, value, reason, share_class, rank, label[-60:], snippet, where, summed, a_shares))
    return found, words


def _combine_classes(group: list[Mention]) -> list[Mention]:
    """Add up labels of single share classes ("A股股东总数" and "H股股东总数") when no total is printed."""
    totals = [m for m in group if m.share_class is None]
    single = [m for m in group if m.share_class]
    if totals or not single:
        return totals
    by_class: dict[str, list[Mention]] = {}
    for mention in single:
        by_class.setdefault(mention.share_class, []).append(mention)
    if any(len({m.value for m in ms}) != 1 or ms[0].value is None for ms in by_class.values()):
        return []
    if len(by_class) == 1:
        return []
    firsts = sorted((ms[0] for ms in by_class.values()), key=lambda m: m.place)
    return [Mention(firsts[0].when, sum(m.value for m in firsts), None, None, max(m.rank for m in firsts),
                    "+".join(m.label for m in firsts)[:80], " | ".join(m.snippet for m in firsts)[:160],
                    firsts[0].place, True, next((m.value for m in firsts if m.share_class == "A"), None))]


def _plausible(value: int | None, lowest: int = PLAUSIBLE[0]) -> bool:
    return value is not None and lowest <= value <= PLAUSIBLE[1]


def _choose(found: list[Mention], has_other_class: bool, lowest: int = PLAUSIBLE[0]) -> tuple[Mention | None, tuple[int, ...], str]:
    """(the mention that is taken, further values, quality) among the mentions of one date.

    The clearest labels come first ("报告期末...", then "普通股股东..." or a date, then the bare words).
    Among equally clear ones the number printed most often is taken; a tie is a conflict.
    """
    if not found:
        return None, (), "no_number"
    group = _combine_classes(found)
    if not group:
        only = [m for m in found if m.share_class]
        classes = {m.share_class for m in only}
        if len(classes) == 1 and len({m.value for m in only}) == 1 and _plausible(only[0].value, lowest):
            # "A股股东总数" alone is the total of a company that has no other class
            if classes == {"A"} and not has_other_class:
                return only[0], (), "read"
            return None, (), "one_class_only"
        return None, (), "one_class_only" if classes else "no_number"
    good = [m for m in group if _plausible(m.value, lowest)]
    if not good:
        if any(m.value is not None for m in group):
            return None, (), "implausible"
        reasons = [m.reason for m in group]
        return None, (), next((r for r in ("several_columns", "uncertain_digits") if r in reasons), "no_number")
    best = max(m.rank for m in good)
    top = [m for m in good if m.rank == best]
    counts: dict[int, int] = {}
    for mention in top:
        counts[mention.value] = counts.get(mention.value, 0) + 1
    most = max(counts.values())
    winners = [v for v, n in counts.items() if n == most]
    if len(winners) > 1:
        # printed equally often: let every label, clear or not, decide
        everywhere = {v: sum(m.value == v for m in good) for v in winners}
        most = max(everywhere.values())
        winners = [v for v, n in everywhere.items() if n == most]
    values = tuple(dict.fromkeys(m.value for m in good))
    if len(winners) > 1:
        return None, values, "conflict"
    taken = next(m for m in top if m.value == winners[0])
    return taken, tuple(v for v in values if v != taken.value), "read_sum" if taken.summed else "read"


def _a_of(found: list[Mention], holders: int | None, lowest: int) -> int | None:
    """The A-share count that goes with ``holders``: printed with that number, or labelled as A shares."""
    if holders is None:
        return None
    mine = [m for m in found if m.a is not None and lowest <= m.a <= holders
            and (m.value == holders or m.share_class == "A")]
    mine = [m for m in mine if m.rank >= 0] or mine
    if not mine:
        return None
    counts: dict[int, tuple[int, int]] = {}
    for m in mine:
        times, rank = counts.get(m.a, (0, m.rank))
        counts[m.a] = (times + 1, max(rank, m.rank))
    return max(counts, key=counts.get)


def read_holders(text: str | None, period: date, lowest: int = PLAUSIBLE[0],
                 context: str | None = None) -> HolderReading:
    """What the text of a report of ``period`` states about the number of its shareholders.

    ``lowest`` is the smallest number taken as a count (an unlisted company may have a handful
    of holders). ``context`` is where to look for a second share class when ``text`` is only
    some pages of the report.
    """
    if not text or not text.strip():
        return HolderReading(quality="no_text")
    found, words = mentions(text, period)
    has_other_class = bool(re.search(r"H股股东|B股股东|[HB]股代码|股票代码[^\n]{0,20}[HB]股|A\s*股\s+[HB]\s*股",
                                     f"{text}\n{context or ''}"))
    at_end = [m for m in found if m.when == "end"]
    taken, others, quality = _choose(at_end, has_other_class, lowest) if words else (None, (), "no_words")
    later, _, _ = _choose([m for m in found if m.when != "end"], has_other_class, lowest)
    split = False
    if taken is None and quality in ("no_number", "no_words"):
        table = split_mentions(text)
        in_table, table_others, table_quality = _choose([m for m in table if m.when == "end"], has_other_class, lowest)
        if in_table:
            taken, others, quality, split, at_end = in_table, table_others, table_quality, True, table
            later = later or _choose([m for m in table if m.when != "end"], has_other_class, lowest)[0]
    holders = taken.value if taken else None
    return HolderReading(
        holders=holders,
        holders_later=later.value if later else None,
        later_date_kind=later.when if later else None,
        other_values=others,
        label=taken.label if taken else None,
        snippet=taken.snippet if taken else next((m.snippet for m in at_end), None),
        quality=quality,
        holders_a=(holders and _a_by_sum(_Text(text).flat, holders, lowest)) or _a_of(at_end, holders, lowest),
        split_label=split)


__all__ = ["LATER_KINDS", "PLAUSIBLE", "QUALITY", "HolderReading", "Mention", "breakdown_adds_up", "mentions", "read_holders",
           "read_number", "second_classes", "split_mentions"]
