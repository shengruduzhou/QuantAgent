"""The owner's chart formulas (``metric/``) computed for one stock, for its page. Only what the formula itself draws and
names; no return and no hit rate of any signal (that needs a registered test first). A file is chosen by its name among
those of the folder: nothing in a request is ever opened as a path."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from quantagent.data.ashare.share_capital import shares_asof
from quantagent.factors import chart_formula as cf

from services.quant_api.services.stock_history import History, StockHistories

#: What the numbers of these two are: an estimate from daily bars, whatever their names say.
ESTIMATES = frozenset({"主力资金流入", "主力吸筹"})
ESTIMATE = "由日K线的价和量估算的 0–100 指数，不是真实的资金流"
NO_BACKTEST = "名字里带“回测”的是公式自己的输出（它记着自己的持仓）：这里没有运行过任何回测"

FOLDER = "metric"
#: Tables of index levels: the newest complete folder of a last session (a letter after it: a later build), else the first one.
INDEX_ROOT = Path("data/u0/index_levels")
INDEX_TABLE = INDEX_ROOT / "v1/indexes.parquet"
#: The index a formula means by INDEXC/H/L: of the stock's exchange; Beijing has none of its own here.
INDEX_OF = {"SH": ("000001", "上证指数"), "SZ": ("399001", "深证成指"), "BJ": ("000985", "中证全指")}
SHARES = "data/u0/pit_*_fund_forward/shares/share_capital.parquet"
INPUT_WORDS = {"index": "指数点位", "float": "流通股本", "amount": "成交额"}
#: A history that begins this many days after the listing does not reach it.
LISTING_ROOM = 10
#: Said of a file as long as it is the one that was measured (its sha256).
MEASURED = {
    # 主力吸筹: 300 stocks drawn at random, 957,733 bars to 2026-12-25; the conditions of 低位吸筹 held on 1,766 of them.
    "主力吸筹": ("8b40bd5d", "“吸筹信号”几乎从不出现：它要求涨跌线当天上穿风险线，而低位吸筹多出现在价格创新低时，涨跌线通常还在风险线下方"
                          "（抽查 300 只股票的 95.8 万根日线：低位吸筹成立 1766 天，其中涨跌线上穿风险线的只有 1 天）。"),
}


class ChartFormulas:
    def __init__(self, project_root: Path, runtime_root: Path, histories: StockHistories, securities: Any) -> None:
        self.folder, self.root = project_root / FOLDER, runtime_root
        self.histories, self.securities = histories, securities
        self._lock = threading.Lock()
        self._files: dict[Path, tuple[tuple[int, int], Any]] = {}

    def _once(self, path: Path, read) -> Any:
        try:
            seen = path.stat()
        except OSError:
            return None
        version = seen.st_mtime_ns, seen.st_size
        with self._lock:
            if path not in self._files or self._files[path][0] != version:
                self._files[path] = version, read(path)
            return self._files[path][1]

    def _formulas(self) -> dict[str, tuple[cf.Formula | None, str | None, str]]:
        """Name to (formula, why it is not computed, the file's hash) of every file of the folder."""
        def read(path: Path):
            try:
                data = path.read_bytes()
            except OSError:
                return None, "文件读不出来", "", []
            digest = hashlib.sha256(data).hexdigest()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                return None, "文件不是 UTF-8 文本", digest, []
            try:
                return cf.parse(text), None, digest, _leading(text.lstrip("\ufeff"))
            except cf.FormulaRefused as exc:
                return None, exc.reason if isinstance(exc, cf.MinuteFormula) else str(exc), digest, []

        found = {path.stem: self._once(path, read) for path in sorted(self.folder.glob("*.txt")) if path.is_file()}
        return {name: known for name, known in found.items() if known}

    def catalogue(self) -> list[dict[str, Any]]:
        return [{"name": name, "computable": formula is not None, "reason": reason,
                 "ownerTitle": formula.title if formula else None, "onPrice": bool(formula and formula.on_price),
                 "ownerOutputs": list(formula.outputs) if formula else [], "needs": sorted(formula.needs()) if formula else []}
                for name, (formula, reason, _, _) in self._formulas().items()]

    # -- the inputs beside the bars -------------------------------------------
    def _index_table(self) -> Path:
        finished = sorted((path for pattern in ("????-??-??", "????-??-??[a-z]") for path in (self.root / INDEX_ROOT).glob(f"{pattern}/indexes.manifest.json")),
                          key=lambda path: path.parent.name)
        return finished[-1].with_name("indexes.parquet") if finished else self.root / INDEX_TABLE

    def _index(self, symbol: str, days: pd.Series) -> tuple[pd.DataFrame | None, list[str]]:
        """The index's high, low and close on the stock's days, and what to say of it."""
        code, label = INDEX_OF.get(symbol.rsplit(".", 1)[-1], INDEX_OF["BJ"])
        table = self._once(self._index_table(), pd.read_parquet)
        if table is None:
            return None, [f"本机没有{label}的点位：用到大盘的数值是空的"]
        mine = table[(table["index_code"] == code) & (table["quality_status"] == "OK")].set_index("trade_date")
        said = [f"大盘指数用的是{label}（{code}），点位从 {mine.index.min():%Y-%m-%d} 到 {mine.index.max():%Y-%m-%d}"]
        if (late := int((days > mine.index.max()).sum())):
            said.append(f"大盘指数只到 {mine.index.max():%Y-%m-%d}，之后的 {late} 天用到大盘的评分算不出来")
        mine = mine[["close", "high", "low"]].reindex(days)
        mine.columns = ["index_close", "index_high", "index_low"]
        return mine.reset_index(drop=True), said

    def _float_shares(self, symbol: str, days: pd.Series) -> tuple[np.ndarray | None, str]:
        for path in sorted(self.root.glob(SHARES), reverse=True):
            said = self._once(path.with_name("manifest.json"), lambda p: json.loads(p.read_text(encoding="utf-8")))
            table = self._once(path, pd.read_parquet)
            if table is None or not said:
                continue
            mine = table[table["symbol"] == symbol]
            values = shares_asof(mine, pd.DatetimeIndex(days), pd.Index([symbol]), "listed_a_shares")[:, 0]
            if not np.isnan(values).all():
                return values, f"流通股本按当天已经公布的数（股本表读取于 {said['retrieved_at'][:10]}）"
        return None, "没有这只股票的流通股本：用到换手和筹码的数值是空的"

    # -- one stock ------------------------------------------------------------
    def of(self, symbol: str, name: str) -> dict[str, Any] | None:
        """None without a history of the stock. Raises KeyError for a name that is no file of the folder."""
        formula, reason, digest, comments = self._formulas()[name]
        if formula is None:
            return {"name": name, "symbol": symbol, "computable": False, "reason": reason}
        try:
            history = self.histories.of(symbol)
            if history is None:
                return None
            bars, notes = self._inputs(formula, history)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return {"name": name, "symbol": symbol, "computable": False, "reason": f"这次计算要读的数据表读不出来（{type(exc).__name__}）"}
        result = formula.evaluate(bars)
        dates = [day.date().isoformat() for day in bars["trade_date"]]
        if result.chips_from is not None:
            notes += self._chip_notes(symbol, dates, result.chips_from)
        if name in MEASURED and digest.startswith(MEASURED[name][0]):
            notes.append(MEASURED[name][1])
        close = bars["close"].to_numpy()
        marks, sticks, captions = self._drawings(result, close)
        signals = sorted({(mark["index"], mark["ownerWord"], mark["icon"]) for mark in marks}, key=lambda s: (-s[0], s[1], s[2] or 0))
        return {
            "name": name, "symbol": symbol, "computable": True, "reason": None, "ownerTitle": formula.title,
            "ownerComments": comments, "about": _about(name, formula),
            "estimate": name in ESTIMATES,
            "onPrice": formula.on_price, "lastDay": dates[-1], "dates": dates,
            # a named output that is not drawn still has its value on the day the reader points at
            "lines": [{"name": line.name, "values": _numbers(line.values), "color": line.color, "width": line.width,
                       "styles": list(line.styles), "drawn": line.drawn} for line in result.lines if line.drawn or line.name],
            "sticks": sticks, "marks": marks, "ownerCaptions": captions,
            "outputs": [{"name": key, "value": _number(result.values[key][-1])} for key in formula.outputs],
            "signals": [{"date": dates[at], "ownerWord": word, "icon": icon, "close": _number(close[at])} for at, word, icon in signals],
            "unknown": [{"name": gap.name, "inputs": [INPUT_WORDS[key] for key in gap.inputs],
                         "count": sum(end - first + 1 for first, end in gap.spans),
                         "from": dates[gap.spans[0][0]], "to": dates[gap.spans[-1][1]]} for gap in result.unknown],
            "notes": notes,
        }

    def _inputs(self, formula: cf.Formula, history: History) -> tuple[pd.DataFrame, list[str]]:
        """The bars on one scale with what else the formula reads, and what is to be said of them."""
        needs, raw, notes = formula.needs(), history.raw, []
        more: dict[str, Any] = {}
        if "float_shares" in needs:
            values, said = self._float_shares(history.symbol, raw["trade_date"])
            notes.append(said)
            if values is not None:
                more["float_shares"] = values
        if needs & {"index_close", "index_high", "index_low"}:
            table, said = self._index(history.symbol, raw["trade_date"])
            notes += said
            if table is not None:
                more.update({column: table[column].to_numpy() for column in table})
        raw = raw.assign(**more)
        bars = raw if history.factors is None else cf.one_scale(raw, history.factors)
        if history.factors is not None and needs & {"volume", "amount", "float_shares"}:
            notes.append("价格、成交量和流通股本一起复权，均价（成交额 ÷ 成交量）和价格在同一尺度；只复权价格的软件，两者的比较结果可能不同")
        return bars.reset_index(drop=True), notes  # what the history says of its prices stands under the chart already

    def _chip_notes(self, symbol: str, dates: list[str], first: int) -> list[str]:
        notes = ["筹码分布（WINNER、COST）是近似：看盘软件没有公开算法，这里假定每天换手的部分按当天价格区间重新分配"]
        if first:
            notes.append(f"筹码从 {dates[first]} 开始算，更早的日子没有流通股本")
        listed = (self.securities.listings().get(symbol) or {}).get("listed")
        if listed and (pd.Timestamp(dates[0]) - pd.Timestamp(listed)).days > LISTING_ROOM:
            notes.append(f"这只股票的日线从 {dates[0]} 开始，晚于上市日 {listed}，筹码分布因此不完整")
        return notes

    @staticmethod
    def _drawings(result: cf.Result, close: np.ndarray) -> tuple[list[dict], list[dict], list[str]]:
        """What the formula draws, as it draws it. A mark's word is the text it writes; an icon's, the names in its
        condition, unless a text with the same condition stands on the bar already."""
        sticks, captions, marks = [], [], []
        written = {(drawing.condition, int(at)) for drawing in result.drawings if drawing.kind == "text"
                   for at in np.flatnonzero(drawing.at)}
        # A text takes the number of the icon drawn under the same condition: it says which side the formula means.
        icons = {(drawing.condition, drawing.at.tobytes()): drawing.icon for drawing in result.drawings if drawing.kind == "icon"}
        for drawing in result.drawings:
            if drawing.caption:
                captions += [drawing.text] if drawing.text else []
                continue
            found = np.flatnonzero(drawing.at)
            if drawing.kind == "stick":
                if len(found):
                    sticks.append({"color": drawing.color, "width": drawing.width, "hollow": bool(drawing.hollow),
                                   "at": found.tolist(), "from": _numbers(drawing.price[found]), "to": _numbers(drawing.price2[found])})
                continue
            word = drawing.text if drawing.kind == "text" else "·".join(dict.fromkeys(drawing.condition))
            icon = drawing.icon if drawing.kind == "icon" else icons.get((drawing.condition, drawing.at.tobytes()))
            marks += [{"index": int(at), "price": _number(drawing.price[at]), "ownerWord": word, "kind": drawing.kind,
                       "icon": icon, "color": drawing.color, "above": bool(drawing.price[at] >= close[at])}
                      for at in found if drawing.kind == "text" or (drawing.condition, int(at)) not in written]
        return marks, sticks, captions


#: A comment before the first statement of a file.
_LEADING = re.compile(r"\A\s*(?:/\*(.*?)\*/|\{(.*?)\})", re.DOTALL)


def _leading(text: str) -> list[str]:
    """The comments the file begins with, as the owner wrote them."""
    said = []
    while found := _LEADING.match(text):
        said.append((found[1] or found[2] or "").strip())
        text = text[found.end():]
    return [line for line in said if line]


def _about(name: str, formula: cf.Formula) -> list[str]:
    """What we say of what the numbers are, under the owner's own words."""
    said = [ESTIMATE] if name in ESTIMATES else []
    if any("回测" in (statement.name or "") for statement in formula.statements):
        said.append(NO_BACKTEST)
    return said


def _number(value: float) -> float | None:
    return None if value != value else round(float(value), 4)


def _numbers(values: np.ndarray) -> list[float | None]:
    return [None if value != value else value for value in np.round(values, 4).tolist()]
