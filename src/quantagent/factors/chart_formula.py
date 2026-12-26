"""The owner's chart formulas (``metric/``), in the daily dialect of 通达信 / 同花顺, computed from the files as they are.

``parse`` reads a file and refuses, with the line and a reason, everything it cannot compute honestly: a function that
sees later bars, an unknown function or name, the minute dialect. ``Formula.evaluate`` computes one stock. Nothing is
ever executed: the text becomes a small tree that the functions below walk.

Definitions: the function list of 通达信's help, https://help.tdx.com.cn/gspt/docs/markdown/redword/functionlist.html
(MA, EMA, SMA, REF, HHV, LLV, SUM, COUNT, CROSS, BARSLAST, UPNDAY, STD, SLOPE, MAX, MIN, ABS, IF, NOT, CEILING,
ISLASTBAR, WINNER, COST, CAPITAL, INDEXC/H/L, VOL, AMOUNT, STICKLINE, DRAWICON, DRAWTEXT, DRAWNULL, NODRAW,
LINETHICK, POINTDOT, VOLSTICK), and for 同花顺 the manual of the broker edition 长城证券同花顺版,
https://www.cgws.com/fintech-oss-monthnews/cczqths_help.pdf (the same recursions for SMA and EMA; SLOPE, STD as the
sample deviation; WINNER and COST only on daily bars).

What the help does not say, chosen here:

* No value (NaN) and unknown conditions: arithmetic and comparisons with no value have none; AND, OR and NOT are
  three-valued (``true OR unknown`` is true, ``false AND unknown`` is false); IF of an unknown condition has no value;
  nothing is drawn where a condition is not known to hold; a division by zero has no value. ``Result.unknown`` says for
  every output and mark on which bars it is unknown for lack of which input.
* A window of N bars has no value until it holds N known values (the programs may use the shorter window).
* What runs from the start (EMA, SMA, and HHV, LLV, SUM, COUNT with N = 0, as the help defines it) starts with the first
  known value of its input. A bar without input has no value, and it goes on from the last one without that bar.
* BARSLAST has no value until the condition has held once, nor after a bar where it is unknown until it holds again.
* CROSS(A,B): A at or below B on the bar before, above it now.
* AND binds more tightly than OR (no file mixes them without brackets).
* Periods are constants. A negative one looks into the future and is refused.
* CAPITAL is the float that was known on each day, not today's float on every day as in 通达信 ("当前流通股本"). A day
  without a figure has the last one published before it; only the days before the first figure have none.
* Names are read without regard to case.

WINNER and COST are an approximation: the programs do not publish their model. Here each day the day's turnover share of
the float changes hands, spread over the day's range as a triangle with its peak at the day's average price; the rest
keeps its cost; on the first bar all of the float is bought at that day's prices. So the history has to reach back to the
listing (``Result.chips_from`` says where the model begins). The prices are kept in steps of 0.1 % counted from the first
day's average price, which makes the result independent of the scale of the prices and, to 1e-12, of later days (the
grid ends where the data end, so a sum may round differently in the 16th digit).

A file is read within limits (size, statements, nesting, periods, finite numbers), each refused with its line.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from quantagent.data.ashare.contracts import ADJUST_QFQ
from quantagent.data.ashare.gold_bridge import apply_adjustment

#: What a formula can read. VOL and CAPITAL are in lots of 100 shares, AMOUNT in yuan, as in the programs.
DATA = {"OPEN": "open", "O": "open", "HIGH": "high", "H": "high", "LOW": "low", "L": "low", "CLOSE": "close", "C": "close",
        "VOL": "volume", "V": "volume", "AMOUNT": "amount", "AMO": "amount", "CAPITAL": "float_shares",
        "INDEXC": "index_close", "INDEXH": "index_high", "INDEXL": "index_low"}
_IN_LOTS = {"volume", "float_shares"}
_KEYWORDS = {"DRAWNULL", "ISLASTBAR"}
#: The width of one price step of the chip model, in natural logarithm.
CHIP_STEP = 0.001
#: Far above what a chart formula needs (the owner's largest file is under 10,000 characters, its longest period 250
#: bars), and low enough that no file can exhaust the machine.
MOST_CHARACTERS = 100_000
MOST_STATEMENTS = 1000
MOST_NESTED = 40                             # brackets, minus signs and calls inside one another
MOST_DEEP = 150                              # operations in one expression, a long chain of OR counts
LONGEST_PERIOD = 5000
#: Different arguments of COST and WINNER in one file: each one is a walk over the whole history.
MOST_CHIPS = 40
#: The inputs that can be missing, by the name a gap is reported under.
INPUTS = {"index": ("index_close", "index_high", "index_low"), "float": ("float_shares",), "amount": ("amount",)}

#: name -> the arguments: x = a series, n = a constant period (the number is the smallest allowed), p = a constant percent.
_FUNCTIONS: dict[str, tuple[object, ...]] = {
    "MA": ("x", 1), "EMA": ("x", 1), "SMA": ("x", 1, 1), "REF": ("x", 0), "HHV": ("x", 0), "LLV": ("x", 0),
    "SUM": ("x", 0), "COUNT": ("x", 0), "UPNDAY": ("x", 1), "STD": ("x", 2), "SLOPE": ("x", 2), "CROSS": ("x", "x"),
    "BARSLAST": ("x",), "MAX": ("x", "x"), "MIN": ("x", "x"), "ABS": ("x",), "IF": ("x", "x", "x"), "NOT": ("x",),
    "CEILING": ("x",), "WINNER": ("x",), "COST": ("p",),
}
_DRAWINGS = {"STICKLINE": ("x", "x", "x", "width", "hollow"), "DRAWICON": ("x", "x", "icon"), "DRAWTEXT": ("x", "x", "text")}
#: Functions of the programs whose value on a bar depends on bars after it, or on where the data ends.
_SEES_LATER = {
    "ZIG", "ZIGA", "ZIGZAG", "PEAK", "PEAKA", "PEAKBARS", "TROUGH", "TROUGHA", "TROUGHBARS", "BACKSET", "REFX", "REFXV",
    "FFILL", "DRAWLINE", "BARSNEXT", "XMA", "CONST", "REFDATE", "FILTERX", "CURRBARSCOUNT", "DYNAINFO", "FINANCE",
    "FINVALUE",
}
#: Marks of the minute dialect (one day's minute prices).
_MINUTE = re.compile(r"\b(SUBSAMEDAY|FORMATTIME|RANGE_AVG_PRICE)\b", re.IGNORECASE)
_STYLES = {"NODRAW", "POINTDOT", "DOTLINE", "VOLSTICK", "COLORSTICK", "STICK", "LINESTICK", "DRAWABOVE"}
_COLOR = re.compile(r"COLOR([0-9A-F]{6}|[A-Z]+)$")
_TOKEN = re.compile(
    r"(?P<space>\s+)|(?P<comment>/\*.*?\*/|\{.*?\}|//[^\n]*)|(?P<open>/\*|\{)|(?P<string>'[^'\n]*')|(?P<number>\d+(?:\.\d*)?|\.\d+)"
    r"|(?P<name>[^\W\d]\w*)|(?P<op>:=|<>|!=|<=|>=|[-+*/=<>(),;:])|(?P<bad>.)", re.DOTALL)
_COMMENT = re.compile(r"/\*(.*?)\*/|\{(.*?)\}", re.DOTALL)


class FormulaRefused(ValueError):
    """The file is not computed; ``line`` and ``reason`` say where and why."""

    def __init__(self, reason: str, line: int | None = None) -> None:
        self.reason, self.line = reason, line
        super().__init__(reason if line is None else f"第 {line} 行：{reason}")


class MinuteFormula(FormulaRefused):
    """The file reads the day's minutes: the whole of it is not for daily bars, not one of its lines."""


@dataclass(frozen=True)
class Node:
    op: str                                  # "number", "text", "name", "call", or an operator
    value: object = None
    args: tuple["Node", ...] = ()
    line: int = 0
    depth: int = 1


@dataclass(frozen=True)
class Statement:
    name: str | None                         # None for an unnamed output line or a drawing
    output: bool                             # ":" and unnamed lines are drawn and reported, ":=" is not
    expr: Node
    styles: tuple[str, ...] = ()
    line: int = 0


@dataclass(frozen=True)
class Line:
    """One output of a file, by the name it has there (None for an unnamed one)."""

    name: str | None
    values: np.ndarray
    color: str | None = None                 # as written, e.g. "COLORRED" or "COLOR0000FF"
    width: int = 1
    styles: tuple[str, ...] = ()

    @property
    def drawn(self) -> bool:
        return "NODRAW" not in self.styles


@dataclass(frozen=True)
class Drawing:
    """STICKLINE, DRAWICON or DRAWTEXT: ``at`` is true on the bars where something is drawn."""

    kind: str                                # "stick", "icon", "text"
    at: np.ndarray
    price: np.ndarray
    line: int                                # of the file
    price2: np.ndarray | None = None
    text: str | None = None
    icon: int | None = None
    width: float | None = None
    hollow: float | None = None
    color: str | None = None
    #: The condition is ISLASTBAR: a caption, not a mark of that bar.
    caption: bool = False
    #: The names in the condition, so that a page can give an icon its word.
    condition: tuple[str, ...] = ()


@dataclass(frozen=True)
class Gap:
    """An output or a mark that is unknown on some bars only because an input is missing."""

    name: str                                # of the output; of a mark its word, else the names in its condition
    spans: tuple[tuple[int, int], ...]       # first and last bar of each run
    inputs: tuple[str, ...]                  # keys of ``INPUTS``


@dataclass(frozen=True)
class Result:
    lines: tuple[Line, ...]
    drawings: tuple[Drawing, ...]
    #: Every name the file defines, also with ":=".
    values: dict[str, np.ndarray] = field(default_factory=dict)
    unknown: tuple[Gap, ...] = ()
    #: The first bar of the chip model; None where the file needs none or no bar has a float.
    chips_from: int | None = None


# -- reading -----------------------------------------------------------------

def _tokens(text: str) -> tuple[list[tuple[str, str, int]], FormulaRefused | None]:
    """The words of a file, and the first symbol nobody knows: a minute formula is named as such before it."""
    found, unknown, line = [], None, 1
    for match in _TOKEN.finditer(text):
        kind, value = match.lastgroup, match.group()
        if kind == "open":                       # looked for its end once, all the way: not once for every further one
            raise FormulaRefused(f"从这里开始的注释 {value} 没有结束", line)
        if kind == "bad":
            unknown = unknown or FormulaRefused(f"不认识的符号 {value}", line)
        elif kind == "number" and not math.isfinite(float(value)):
            raise FormulaRefused("这个数字太大了", line)
        elif kind not in ("space", "comment"):
            found.append((kind, value, line))
        line += value.count("\n")
    return found, unknown


class _Reader:
    def __init__(self, tokens: list[tuple[str, str, int]]) -> None:
        self.tokens, self.at, self.nested = tokens, 0, 0

    def peek(self) -> str:
        if self.at >= len(self.tokens):
            return ""
        kind, value, _ = self.tokens[self.at]
        return value.upper() if kind in ("op", "name") else ""

    @property
    def line(self) -> int:
        return self.tokens[min(self.at, len(self.tokens) - 1)][2]

    def take(self, expected: str | None = None) -> tuple[str, str, int]:
        if self.at >= len(self.tokens):
            raise FormulaRefused("公式在这里中断了", self.line)
        token = self.tokens[self.at]
        if expected is not None and token[1].upper() != expected:
            raise FormulaRefused(f"这里应当是 {expected}，写的是 {token[1]}", token[2])
        self.at += 1
        return token

    def node(self, op: str, value: object = None, args: tuple[Node, ...] = (), line: int = 0) -> Node:
        depth = 1 + max((arg.depth for arg in args), default=0)
        if depth > MOST_DEEP:
            raise FormulaRefused(f"一个式子里连起来的运算超过 {MOST_DEEP} 层", line)
        return Node(op, value, args, line, depth)

    def inside(self, line: int, read) -> Node:
        """``read`` one level further in."""
        self.nested += 1
        if self.nested > MOST_NESTED:
            raise FormulaRefused(f"括号、负号和函数套了超过 {MOST_NESTED} 层", line)
        node = read()
        self.nested -= 1
        return node

    def expression(self, level: int = 0) -> Node:
        levels = (("OR",), ("AND",), ("=", "<>", "!=", "<", "<=", ">", ">="), ("+", "-"), ("*", "/"))
        if level == len(levels):
            return self.unary()
        node = self.expression(level + 1)
        while self.peek() in levels[level]:
            _, op, line = self.take()
            op = "<>" if op == "!=" else op.upper()
            node = self.node(op, args=(node, self.expression(level + 1)), line=line)
        return node

    def unary(self) -> Node:
        if self.peek() in ("-", "+"):
            _, op, line = self.take()
            inner = self.inside(line, self.unary)
            return inner if op == "+" else self.node("negate", args=(inner,), line=line)
        kind, value, line = self.take()
        if kind == "number":
            return Node("number", float(value), line=line)
        if kind == "string":
            return Node("text", value[1:-1], line=line)
        if value == "(":
            node = self.inside(line, self.expression)
            self.take(")")
            return node
        if kind != "name" or value.upper() in ("AND", "OR"):
            raise FormulaRefused(f"这里不应当出现 {value}", line)
        if self.peek() != "(":
            return Node("name", value, line=line)
        self.take("(")
        args = [self.inside(line, self.expression)]
        while self.peek() == ",":
            self.take()
            args.append(self.inside(line, self.expression))
        self.take(")")
        return self.node("call", value.upper(), tuple(args), line)

    def statement(self) -> Statement:
        line, name, output = self.line, None, True
        if (self.tokens[self.at][0] == "name" and self.at + 1 < len(self.tokens)
                and self.tokens[self.at + 1][1] in (":", ":=")):
            name = self.take()[1]
            output = self.take()[1] == ":"
        expr = self.expression()
        styles = []
        while self.peek() == ",":
            self.take()
            kind, style, at = self.take()
            word = style.upper()
            if kind != "name" or not (word in _STYLES or _COLOR.match(word) or re.fullmatch(r"LINETHICK[1-9]", word)):
                raise FormulaRefused(f"不认识的画线写法 {style}", at)
            styles.append(word)
        if self.at < len(self.tokens):
            self.take(";")
        return Statement(name, output, expr, tuple(styles), line)


@dataclass(frozen=True)
class Formula:
    statements: tuple[Statement, ...]
    #: The file's first comment.
    title: str
    #: The values of the names that are constants, e.g. ``N:=34``.
    constants: dict[str, float] = field(default_factory=dict)

    @property
    def on_price(self) -> bool:
        """Whether the file says it belongs on the price chart (主图)."""
        return "主图" in self.title

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.statements if s.output and s.name)

    def needs(self, name: str | None = None) -> frozenset[str]:
        """The data and the chip functions that one name, or the whole file, rests on."""
        found: dict[str, frozenset[str]] = {}
        total: set[str] = set()
        for used, statement in zip(self._needs(), self.statements):
            total |= used
            if statement.name:
                found[statement.name.upper()] = used
        return found[name.upper()] if name else frozenset(total)

    def _needs(self) -> list[frozenset[str]]:
        """The same for each statement in turn."""
        found: dict[str, frozenset[str]] = {}
        each = []
        for statement in self.statements:
            used: set[str] = set()
            stack = [statement.expr]
            while stack:
                node = stack.pop()
                stack.extend(node.args)
                if node.op == "name":
                    key = node.value.upper()
                    used |= found[key] if key in found else {DATA[key]} if key in DATA else set()
                elif node.op == "call" and node.value in ("WINNER", "COST"):
                    used |= {"chips", "high", "low", "volume", "amount", "float_shares"}
            each.append(frozenset(used))
            if statement.name:
                found[statement.name.upper()] = each[-1]
        return each

    def evaluate(self, bars: pd.DataFrame) -> Result:
        """``bars``: one stock, oldest first, one row for a day it traded, on one scale (``one_scale``); columns open,
        high, low, close, volume (shares), amount (yuan), and where known float_shares and index_close/high/low.
        A column that is missing has no value anywhere."""
        kept: dict = {}
        run = _Run(self, bars, kept)
        result, shown = run.result()
        return replace(result, unknown=self._gaps(bars, run.data, shown, kept), chips_from=run.chips_from())

    def _gaps(self, bars: pd.DataFrame, data: dict[str, np.ndarray], shown: dict, kept: dict) -> tuple[Gap, ...]:
        """What is unknown only for lack of an input. The file is computed once more with stand-ins where inputs are
        missing, to see what would then be known; with several inputs missing, once more for each with all but that one.
        The numbers of those runs are thrown away."""
        needs = self._needs()
        used = frozenset().union(*needs)
        missing = [group for group, columns in INPUTS.items()
                   if any(column in used and np.isnan(data[column]).any() for column in columns)]
        if not missing:
            return ()
        close, volume = data["close"], data["volume"] * 100
        floats = data["float_shares"] * 100
        stand_in = {"index_close": close, "index_high": close * 1.01, "index_low": close * 0.99, "amount": volume * close,
                    "float_shares": np.full(len(close), floats[~np.isnan(floats)][0] if (~np.isnan(floats)).any()
                                            else 20 * np.nanmax(volume, initial=1.0))}
        runs: dict[frozenset[str], dict] = {}

        def known_with(filled: frozenset[str]) -> dict:
            if filled not in runs:
                columns = {column: bars[column].to_numpy(dtype=float, na_value=np.nan) if column in bars
                           else np.full(len(bars), np.nan) for group in filled for column in INPUTS[group]}
                full = bars.assign(**{column: np.where(np.isnan(values), stand_in[column], values) for column, values in columns.items()})
                runs[filled] = _Run(self, full, kept).result()[1]
            return runs[filled]

        everything = frozenset(missing)
        complete = known_with(everything)
        found: dict[tuple, Gap] = {}
        for key, (name, at, values) in shown.items():
            lost = np.isnan(values) & ~np.isnan(complete[key][2])
            if not lost.any():
                continue
            causes = [group for group in missing if needs[at] & set(INPUTS[group])]
            if len(causes) > 1:
                causes = [group for group in causes if (lost & np.isnan(known_with(everything - {group})[key][2])).any()] or causes
            edges = np.flatnonzero(np.diff(np.r_[False, lost, False].astype(np.int8)))
            spans = tuple((int(first), int(end) - 1) for first, end in zip(edges[::2], edges[1::2]))
            found.setdefault((name, spans, tuple(causes)), Gap(name, spans, tuple(causes)))
        return tuple(found.values())


def parse(text: str) -> Formula:
    """Read a daily formula file, or refuse it with the line and the reason."""
    text = text.lstrip("\ufeff")
    if len(text) > MOST_CHARACTERS:
        raise FormulaRefused(f"文件超过 {MOST_CHARACTERS} 个字符", text.count("\n", 0, MOST_CHARACTERS) + 1)
    tokens, unknown = _tokens(text)
    bare = _COMMENT.sub(lambda found: "\n" * found.group().count("\n"), text)
    if minute := _MINUTE.search(bare):
        raise MinuteFormula(f"这是分时公式（用到 {minute.group().upper()}），需要当天的分钟行情，这里不计算",
                             bare.count("\n", 0, minute.start()) + 1)
    if unknown:
        raise unknown
    reader, statements = _Reader(tokens), []
    while reader.at < len(reader.tokens):
        if reader.peek() == ";":
            reader.take()
            continue
        if len(statements) == MOST_STATEMENTS:
            raise FormulaRefused(f"语句超过 {MOST_STATEMENTS} 句", reader.line)
        statements.append(reader.statement())
    if not statements:
        raise FormulaRefused("文件里没有公式")
    comment = _COMMENT.search(text)
    title = (comment.group(1) or comment.group(2)).strip() if comment else ""
    return Formula(tuple(statements), title, _check(statements))


def _check(statements: list[Statement]) -> dict[str, float]:
    """Everything that can be refused is refused here, before any number is computed."""
    defined: set[str] = set()
    constants: dict[str, float] = {}
    chips: set[tuple] = set()

    def shape(node: Node) -> tuple:
        return (node.op, node.value, tuple(shape(arg) for arg in node.args))

    def walk(node: Node, drawing: bool) -> None:
        if node.op == "text":
            raise FormulaRefused("文字只能写在 DRAWTEXT 里", node.line)
        if node.op == "name":
            key = node.value.upper()
            if key == "ISLASTBAR" and not drawing:
                raise FormulaRefused("ISLASTBAR 只能用来画图上的说明：用它算出的数，来了新的一天就会改变", node.line)
            if key not in defined and key not in DATA and key not in _KEYWORDS:
                raise FormulaRefused(f"不认识的名称 {node.value}", node.line)
            return
        if node.op == "call":
            name = node.value
            if name in _SEES_LATER:
                raise FormulaRefused(f"{name} 用到了以后的数据（未来函数），不计算", node.line)
            if name in _DRAWINGS:
                raise FormulaRefused(f"{name} 只能单独成句", node.line)
            if name not in _FUNCTIONS:
                raise FormulaRefused(f"不认识的函数 {name}，不猜它的算法", node.line)
            kinds = _FUNCTIONS[name]
            if len(node.args) != len(kinds):
                raise FormulaRefused(f"{name} 要 {len(kinds)} 个参数，写了 {len(node.args)} 个", node.line)
            for kind, arg in zip(kinds, node.args):
                if kind == "x":
                    walk(arg, False)
                    continue
                number = _constant(arg, constants)
                if number is None:
                    raise FormulaRefused(f"{name} 的周期必须是常数", node.line)
                if not math.isfinite(number):
                    raise FormulaRefused(f"{name} 的参数不是一个有限的数", node.line)
                if kind == "p":
                    if not 0 <= number <= 100:
                        raise FormulaRefused(f"{name} 的参数应当在 0 到 100 之间", node.line)
                elif number < 0:
                    raise FormulaRefused(f"{name} 的周期是负数，会用到以后的数据", node.line)
                elif number != int(number) or number < kind:
                    raise FormulaRefused(f"{name} 的周期应当是不小于 {kind} 的整数", node.line)
                elif number > LONGEST_PERIOD:
                    raise FormulaRefused(f"{name} 的周期超过 {LONGEST_PERIOD}", node.line)
            if name == "SMA" and _constant(node.args[2], constants) > _constant(node.args[1], constants):
                raise FormulaRefused("SMA 的权重不能大于周期", node.line)
            if name in ("COST", "WINNER"):
                chips.add((name, _constant(node.args[0], constants) if name == "COST" else shape(node.args[0])))
                if len(chips) > MOST_CHIPS:
                    raise FormulaRefused(f"一个文件里不同的 COST、WINNER 参数超过 {MOST_CHIPS} 个", node.line)
            return
        for arg in node.args:
            walk(arg, drawing)

    for statement in statements:
        expr, name = statement.expr, statement.name
        if expr.op == "call" and expr.value in _DRAWINGS:
            kinds = _DRAWINGS[expr.value]
            if name is not None:
                raise FormulaRefused(f"{expr.value} 不能起名", statement.line)
            if len(expr.args) != len(kinds):
                raise FormulaRefused(f"{expr.value} 要 {len(kinds)} 个参数，写了 {len(expr.args)} 个", statement.line)
            for kind, arg in zip(kinds, expr.args):
                if kind == "x":
                    walk(arg, True)
                elif kind == "text":
                    if arg.op != "text":
                        raise FormulaRefused("DRAWTEXT 的第三个参数应当是引号里的文字", statement.line)
                elif (number := _constant(arg, constants)) is None or not math.isfinite(number):
                    raise FormulaRefused(f"{expr.value} 的宽度、空心和图标号必须是常数", statement.line)
            continue
        walk(expr, False)
        if name is None:
            continue
        key = name.upper()
        if key in DATA or key in _KEYWORDS or key in _FUNCTIONS or key in _DRAWINGS or key in _SEES_LATER:
            raise FormulaRefused(f"{name} 是内置名称，不能再定义", statement.line)
        if key in defined:
            raise FormulaRefused(f"{name} 定义了两次", statement.line)
        defined.add(key)
        if (number := _constant(expr, constants)) is not None:
            constants[key] = number
    return constants


def _constant(node: Node, constants: dict[str, float]) -> float | None:
    if node.op == "number":
        return node.value
    if node.op == "name":
        return constants.get(node.value.upper())
    if node.op in ("negate", "+", "-", "*", "/"):
        parts = [_constant(arg, constants) for arg in node.args]
        if any(part is None for part in parts) or (node.op == "/" and parts[1] == 0):
            return None
        if node.op == "negate":
            return -parts[0]
        a, b = parts
        return a + b if node.op == "+" else a - b if node.op == "-" else a * b if node.op == "*" else a / b
    return None


# -- the functions -----------------------------------------------------------
# A series is a float64 array, oldest first, with NaN for no value. A condition is 1, 0 or NaN.

def _flag(condition: np.ndarray, *inputs: np.ndarray) -> np.ndarray:
    out = condition.astype(float)
    for x in inputs:
        out[np.isnan(x)] = np.nan
    return out


def _and(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = _flag((a != 0) & (b != 0), a, b)
    out[(a == 0) | (b == 0)] = 0.0
    return out


def _or(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = _flag((a != 0) | (b != 0), a, b)
    out[((a != 0) & ~np.isnan(a)) | ((b != 0) & ~np.isnan(b))] = 1.0
    return out


def ref(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[n:] = x[:len(x) - n] if n < len(x) else []
    return out


def _window(x: np.ndarray, n: int, of) -> np.ndarray:
    """``of`` over the last n bars, row by row; no value until n known ones."""
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = of(np.lib.stride_tricks.sliding_window_view(x, n))
    return out


def _running(x: np.ndarray, accumulate: np.ufunc, nothing: float) -> np.ndarray:
    """From the start: a bar without input has no value and takes no part."""
    known = ~np.isnan(x)
    out = accumulate.accumulate(np.where(known, x, nothing))
    out[~known] = np.nan
    return out


def ma(x: np.ndarray, n: int) -> np.ndarray:
    return _window(x, n, lambda rows: rows.sum(axis=1) / n)


def total(x: np.ndarray, n: int) -> np.ndarray:
    return _running(x, np.add, 0.0) if n == 0 else _window(x, n, lambda rows: rows.sum(axis=1))


def hhv(x: np.ndarray, n: int) -> np.ndarray:
    return _running(x, np.maximum, -np.inf) if n == 0 else _window(x, n, lambda rows: rows.max(axis=1))


def llv(x: np.ndarray, n: int) -> np.ndarray:
    return _running(x, np.minimum, np.inf) if n == 0 else _window(x, n, lambda rows: rows.min(axis=1))


def count(x: np.ndarray, n: int) -> np.ndarray:
    return total(_flag(x != 0, x), n)


def std(x: np.ndarray, n: int) -> np.ndarray:
    return _window(x, n, lambda rows: rows.std(axis=1, ddof=1))


def slope(x: np.ndarray, n: int) -> np.ndarray:
    steps = np.arange(n) - (n - 1) / 2
    return _window(x, n, lambda rows: rows @ steps / (steps @ steps))


def sma(x: np.ndarray, n: int, m: int) -> np.ndarray:
    """``Y = (M*X + (N-M)*Y') / N``; EMA(X,N) is SMA(X,N+1,2)."""
    out, held, weight = np.full(len(x), np.nan), None, m / n
    for t, value in enumerate(x.tolist()):
        if value == value:
            held = value if held is None else weight * value + (1.0 - weight) * held
            out[t] = held
    return out


def ema(x: np.ndarray, n: int) -> np.ndarray:
    return sma(x, n + 1, 2)


def bars_last(x: np.ndarray) -> np.ndarray:
    out, last = np.full(len(x), np.nan), None
    for t, value in enumerate(x.tolist()):
        if value != value:
            last = None
        elif value != 0:
            last = t
        if last is not None:
            out[t] = t - last
    return out


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    before_a, before_b = ref(a, 1), ref(b, 1)
    return _and(_flag(before_a <= before_b, before_a, before_b), _flag(a > b, a, b))


def up_n_days(x: np.ndarray, n: int) -> np.ndarray:
    """``A > REF(A,1)`` on each of the last n bars: false if one of them did not rise, else unknown if one is."""
    rose = _flag(x > ref(x, 1), x, ref(x, 1))

    def of_the_last_n(holds: np.ndarray) -> np.ndarray:
        before = np.r_[0, np.cumsum(holds)]
        return before[1:] - before[np.maximum(np.arange(len(holds)) + 1 - n, 0)]

    out = np.ones(len(x))
    out[(of_the_last_n(np.isnan(rose)) > 0) | (np.arange(len(x)) < n - 1)] = np.nan
    out[of_the_last_n(rose == 0) > 0] = 0.0
    return out


class Chips:
    """Who holds at which price: see the module's docstring. An approximation."""

    def __init__(self, high: np.ndarray, low: np.ndarray, average: np.ndarray, turnover: np.ndarray) -> None:
        self.high, self.low = high, low
        inside = np.where(np.isnan(average), (high + low) / 2, average)
        self.peak = np.minimum(np.maximum(inside, low), high)
        self.turnover = np.minimum(turnover, 1.0)
        known = (low > 0) & (high >= low) & (self.turnover >= 0) & ~np.isnan(self.peak)
        self.first = int(known.argmax()) if known.any() else len(high)
        # One unknown day breaks the chain: nobody knows afterwards who still holds what.
        broken = np.flatnonzero(~known[self.first:])
        self.end = self.first + int(broken[0]) if len(broken) else len(high)
        if self.first < self.end:
            span = slice(self.first, self.end)
            self.base = float(self.peak[self.first])
            self.offset = math.floor(math.log(float(low[span].min()) / self.base) / CHIP_STEP) - 1
            size = math.floor(math.log(float(high[span].max()) / self.base) / CHIP_STEP) + 3 - self.offset
            #: The lower edge of each price step, and the upper edge of the last one.
            self.edges = self.base * np.exp((np.arange(size + 1) + self.offset - 0.5) * CHIP_STEP)

    def _step(self, price: float) -> int:
        return math.floor(math.log(price / self.base) / CHIP_STEP + 0.5) - self.offset

    def days(self):
        """Each day with the share of the float held in each price step after its close."""
        if self.first >= self.end:
            return
        held = np.zeros(len(self.edges) - 1)
        for t in range(self.first, self.end):
            low, high, peak = float(self.low[t]), float(self.high[t]), float(self.peak[t])
            share = 1.0 if t == self.first else float(self.turnover[t])
            held *= 1.0 - share
            first, last = self._step(low), self._step(high)
            if first == last or high <= low:
                held[first] += share
            else:
                x = np.clip(self.edges[first:last + 2], low, high)
                left = (x - low) ** 2 / ((high - low) * (peak - low)) if peak > low else np.zeros(len(x))
                right = 1.0 - (high - x) ** 2 / ((high - low) * (high - peak)) if high > peak else np.ones(len(x))
                below = np.where(x <= peak, left, right)
                below[0], below[-1] = 0.0, 1.0
                held[first:last + 1] += share * np.diff(below)
            yield t, held

    def winner(self, price: np.ndarray) -> np.ndarray:
        """The share of the float bought at or below that price (获利盘比例), 0 to 1."""
        out = np.full(len(self.high), np.nan)
        for t, held in self.days():
            value = float(price[t])
            if value != value:
                continue
            step = self._step(value) if value > 0 else -1
            if step < 0:
                out[t] = 0.0
            elif step >= len(held):
                out[t] = 1.0
            else:
                lower, upper = self.edges[step], self.edges[step + 1]
                part = min(max((value - lower) / (upper - lower), 0.0), 1.0)
                out[t] = min((held[:step].sum() + held[step] * part) / held.sum(), 1.0)
        return out

    def cost(self, percent: float) -> np.ndarray:
        """The price at or below which that percent of the float was bought (成本分布)."""
        out = np.full(len(self.high), np.nan)
        for t, held in self.days():
            below = np.cumsum(held)
            target = percent / 100 * below[-1]
            step = min(int(np.searchsorted(below, target, side="left" if target > 0 else "right")), len(held) - 1)
            part = (target - (below[step - 1] if step else 0.0)) / held[step] if held[step] > 0 else 1.0
            lower, upper = self.edges[step], self.edges[step + 1]
            out[t] = lower + min(max(part, 0.0), 1.0) * (upper - lower)
        return out


# -- computing ---------------------------------------------------------------

class _Run:
    def __init__(self, formula: Formula, bars: pd.DataFrame, kept: dict) -> None:
        self.formula, self.size = formula, len(bars)
        self.data = {}
        for column in set(DATA.values()):
            values = bars[column].to_numpy(dtype=float, na_value=np.nan) if column in bars else np.full(self.size, np.nan)
            if column == "float_shares":         # the last figure published before the day
                values = pd.Series(values).ffill().to_numpy()
            self.data[column] = values / 100 if column in _IN_LOTS else values
        self.values: dict[str, np.ndarray] = {}
        self._chips: Chips | None = None
        #: Chip results, shared between runs whose chip inputs are the same.
        self._kept = kept
        self._chip_inputs = self.data["amount"].tobytes() + self.data["float_shares"].tobytes()

    def chips_from(self) -> int | None:
        return self._chips.first if self._chips is not None and self._chips.first < self._chips.end else None

    def chips(self) -> Chips:
        if self._chips is None:
            volume, amount = self.data["volume"], self.data["amount"]
            float_lots = self.data["float_shares"]
            with np.errstate(divide="ignore", invalid="ignore"):
                average = np.where(volume > 0, amount / volume / 100, np.nan)
                turnover = np.where(float_lots > 0, volume / float_lots, np.nan)
            self._chips = Chips(self.data["high"], self.data["low"], average, turnover)
        return self._chips

    def value(self, node: Node) -> np.ndarray:
        op = node.op
        if op == "number":
            return np.full(self.size, node.value)
        if op == "name":
            key = node.value.upper()
            if key == "DRAWNULL":
                return np.full(self.size, np.nan)
            if key == "ISLASTBAR":
                out = np.zeros(self.size)
                out[-1:] = 1.0
                return out
            return self.values[key] if key in self.values else self.data[DATA[key]]
        if op == "call":
            return self.call(node)
        args = [self.value(arg) for arg in node.args]
        if op == "negate":
            return -args[0]
        a, b = args
        if op == "AND":
            return _and(a, b)
        if op == "OR":
            return _or(a, b)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if op in ("+", "-", "*", "/"):
                out = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b
                out[~np.isfinite(out)] = np.nan
                return out
            compare = {"=": np.equal, "<>": np.not_equal, "<": np.less, "<=": np.less_equal,
                       ">": np.greater, ">=": np.greater_equal}[op]
            return _flag(compare(a, b), a, b)

    def call(self, node: Node) -> np.ndarray:
        name = node.value
        numbers = [_constant(arg, self.formula.constants) for arg in node.args]
        if name in ("WINNER", "COST"):
            self.chips()                         # also when the result is another run's: the model's start is read off it
        if name == "COST":
            key = (name, numbers[0], self._chip_inputs)
            if key not in self._kept:
                self._kept[key] = self.chips().cost(numbers[0])
            return self._kept[key]
        x = self.value(node.args[0])
        if name == "WINNER":
            key = (name, x.tobytes(), self._chip_inputs)
            if key not in self._kept:
                self._kept[key] = self.chips().winner(x)
            return self._kept[key]
        if name in ("CROSS", "MAX", "MIN"):
            y = self.value(node.args[1])
            return cross(x, y) if name == "CROSS" else (np.maximum if name == "MAX" else np.minimum)(x, y)
        if name == "IF":
            out = np.where(x != 0, self.value(node.args[1]), self.value(node.args[2]))
            out[np.isnan(x)] = np.nan
            return out
        if name == "NOT":
            return _flag(x == 0, x)
        if name == "ABS":
            return np.abs(x)
        if name == "CEILING":
            return np.ceil(x)
        if name == "BARSLAST":
            return bars_last(x)
        if name == "SMA":
            return sma(x, int(numbers[1]), int(numbers[2]))
        function = {"MA": ma, "EMA": ema, "REF": ref, "HHV": hhv, "LLV": llv, "SUM": total, "COUNT": count,
                    "UPNDAY": up_n_days, "STD": std, "SLOPE": slope}[name]
        return function(x, int(numbers[1]))

    def result(self) -> tuple[Result, dict[int, tuple[str, int, np.ndarray]]]:
        """The result, and for each statement that shows something its name, its place and where it is unknown."""
        lines, drawings, shown = [], [], {}
        for at, statement in enumerate(self.formula.statements):
            expr = statement.expr
            color = next((style for style in statement.styles if _COLOR.match(style) and style != "COLORSTICK"), None)
            if expr.op == "call" and expr.value in _DRAWINGS:
                drawings.append(drawn := self.draw(statement, color))
                if not drawn.caption:
                    condition = self.value(expr.args[0])
                    shown[at] = drawn.text or " ".join(dict.fromkeys(drawn.condition)), at, condition
                continue
            values = self.value(expr)
            if statement.name:
                self.values[statement.name.upper()] = values
            if statement.output:
                width = next((int(style[-1]) for style in statement.styles if style.startswith("LINETHICK")), 1)
                lines.append(Line(statement.name, values, color, width,
                                  tuple(s for s in statement.styles if s in _STYLES)))
                if statement.name:
                    # IF(condition, price, DRAWNULL) is empty without a signal too: unknown where its condition is.
                    empty = (expr.value == "IF" and expr.args[2].op == "name"
                             and str(expr.args[2].value).upper() == "DRAWNULL") if expr.op == "call" else False
                    shown[at] = statement.name, at, self.value(expr.args[0]) if empty else values
        named = {s.name: self.values[s.name.upper()] for s in self.formula.statements if s.name}
        return Result(tuple(lines), tuple(drawings), named), shown

    def draw(self, statement: Statement, color: str | None) -> Drawing:
        expr, constants = statement.expr, self.formula.constants
        condition, price = self.value(expr.args[0]), self.value(expr.args[1])
        at = ~np.isnan(condition) & (condition != 0) & ~np.isnan(price)
        names, stack = [], [expr.args[0]]
        while stack:
            node = stack.pop()
            stack.extend(reversed(node.args))
            if node.op == "name":
                names.append(node.value)
        shared = {"at": at, "price": price, "line": statement.line, "color": color,
                  "caption": "ISLASTBAR" in (name.upper() for name in names), "condition": tuple(names)}
        if expr.value == "STICKLINE":
            price2 = self.value(expr.args[2])
            shared["at"] = at & ~np.isnan(price2)
            return Drawing("stick", price2=price2, width=_constant(expr.args[3], constants),
                           hollow=_constant(expr.args[4], constants), **shared)
        if expr.value == "DRAWICON":
            return Drawing("icon", icon=int(_constant(expr.args[2], constants)), **shared)
        return Drawing("text", text=expr.args[2].value, **shared)


# -- one scale ---------------------------------------------------------------

def one_scale(bars: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """One stock's raw daily bars on the scale of its last bar: the prices adjusted forward (前复权), volume and float
    shares the other way, amount as traded. So amount / volume is the adjusted average price, comparable with the
    prices, and volume / float_shares is still the day's turnover. The programs adjust the prices only.

    ``bars``: symbol, trade_date, open, high, low, close (raw), volume (shares), amount (yuan), optionally float_shares.
    ``factors``: the cumulative factors of the stock (symbol, effective_date, hfq_factor), read after its last bar."""
    if bars.empty:
        return bars.copy()
    if bars["symbol"].nunique() != 1 or not factors["symbol"].eq(bars["symbol"].iloc[0]).any():
        raise ValueError("one stock with its adjustment factors is needed")
    out = apply_adjustment(bars, factors[factors["symbol"] == bars["symbol"].iloc[0]], method=ADJUST_QFQ)
    out = out.sort_values("trade_date", ignore_index=True).drop(columns=["hfq_factor"])
    for column in ("volume", "float_shares"):
        if column in out:
            out[column] = out[column] / out["adjust_factor"]
    return out


__all__ = ["CHIP_STEP", "DATA", "INPUTS", "Chips", "Drawing", "Formula", "FormulaRefused", "MinuteFormula", "Gap", "Line", "Result",
           "one_scale", "parse"]
