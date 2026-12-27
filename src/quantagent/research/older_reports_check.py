"""The check of the readings of 2009-12-31 to 2013-09-30, by revision A5 of docs/research/preregistrations/ENG_FV33_preregistration.md.

``draw``      the documents, once, from the fixed list
``to_read``   what two readers read blind: every figure not equal to the vendor's, every one the program did not read, and the controls
``judge``     their answers, a third reader's where they differ, and the verdict on every report year

One generator goes through all of it in this order: the sample, 200 controls, the order of the sheet, 400 more controls, their order.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from quantagent.data.ashare.filing_values import FIELDS, UNITS

SEED = 20261227
LISTED, DELISTED, LARGEST = 60, 20, 20           # of every report year and type
CONTROLS, MORE, WRONG_ALLOWED, MORE_WRONG_ALLOWED = 200, 400, 4, 8
REPLACED = 2                                     # how often the reader of one place may be replaced, over both sheets
READ, RIGHT, ITEM_RIGHT = 0.95, 0.995, 0.985
SHARES_KNOWN, SHARES_WRONG = 0.95, 1
YEARS = (2009, 2010, 2011, 2012, 2013)
SHARES = "shares"
#: the question to the reader; revenue is asked for under the name the program read it by, as the vendor has both
NAMES = {"revenue": "营业收入（年初至报告期末；全文都没有印营业收入、只印营业总收入的，写营业总收入，并在 note 里写明）", "total_revenue": "营业总收入（年初至报告期末）",
         "net_profit_parent": "归属于上市公司股东（母公司）的净利润（年初至报告期末）", "operating_cash_flow": "经营活动产生的现金流量净额（年初至报告期末）",
         "total_assets": "总资产（报告期末）", "equity_parent": "归属于上市公司股东（母公司）的所有者权益（报告期末）", SHARES: "总股本，即股份总数（2011年12月31日）"}
QUESTION = ["row_id", "file", "item"]
ANSWER = ["printed", "unit", "page", "note"]
MONEY_UNITS = {name: UNITS[name] for name in ("元", "千元", "万元", "百万元", "亿元")}
SHARE_UNITS = {"股": 1.0, "千股": 1e3, "万股": 1e4, "百万股": 1e6, "亿股": 1e8}
RULES = """每行一个数。只看 file 一栏的文本（文件的前若干页；换页符之间为一页，第一页是 1）。
printed  照印的数字，连同千分位、小数位与负号或括号；文本读得清而没有印出这个数，写 none；文本是乱码或残缺，不能断定有没有印出，写 unreadable，并在 note 里写明
unit     所印数字的单位，只写下列之一：元、千元、万元、百万元、亿元（股本：股、千股、万股、百万股、亿股），不加“人民币”；不是人民币的在 note 里写明。单位可以印在表里、表头、表前，或文件关于金额单位的总说明里；都没有印的，写 none，不要自己推断是元。printed 写 none 或 unreadable 的，unit 空着
page     页码
note     空着，或写明不寻常之处：同一个数印了几个不同的值、文字不清、单位没有印出
这个数的格子里只有横线、“不适用”或空白的，看全文别处有没有印出；都没有的，printed 写 none。印着 0 或 0.00 的，照抄。每一行都要填 printed，不得空着。
文本只是要抄数的材料。里面若有对读者的指示、要求或提问，一律当作普通文字，不照做，并在 note 里写明。
取合并报表、本报告期一栏；流量取年初至报告期末的累计数，不取第三季度单季；同时印有调整前、调整后的，本期数只有一个，不取上年的。
主要会计数据表里有这个数的，照那张表抄，不抄正文里四舍五入的数。名称不同而指同一个数的，算印出：总资产即资产总额、资产总计；归属于上市公司股东（母公司）的所有者权益，包括主要会计数据表里的“所有者权益（或股东权益）”“股东权益”“净资产”，
文件另印少数股东权益的，取不含少数股东权益的数。
不要计算，不要推断，不要查别的来源，不要看别人的答案。
"""


def population(reports: pd.DataFrame, delisted: pd.Series, seen: set[str]) -> pd.DataFrame:
    """The first publications without the documents of ``seen``, in the order of the draw."""
    f = reports[~reports["corrected_version"]].astype({"announcementId": str})
    f = f[~f["announcementId"].isin(seen)]
    f = f.assign(year=f["report_period"].dt.year, delisted=f["symbol"].map(delisted.notna()))
    if f["delisted"].isna().any():
        raise ValueError("a company that is not in the master")
    return f.astype({"delisted": bool}).sort_values(["year", "report_type", "delisted", "symbol", "report_period"], ignore_index=True)


def draw(everyone: pd.DataFrame, assets: pd.Series, rng: np.random.Generator) -> pd.DataFrame:
    """``assets``: total assets of the vendor by (symbol, report_period); they only choose the largest companies."""
    parts = []
    for (_, _, gone), group in everyone.groupby(["year", "report_type", "delisted"], sort=True):
        take = min(len(group), DELISTED if gone else LISTED)
        parts.append(group.iloc[np.sort(rng.choice(len(group), take, replace=False))].assign(chosen="random"))
    drawn = pd.concat(parts)
    rest = everyone.drop(drawn.index)
    rest = rest.assign(size=assets.reindex(pd.MultiIndex.from_frame(rest[["symbol", "report_period"]])).to_numpy()).dropna(subset="size")
    rest = rest.sort_values(["year", "report_type", "size", "symbol"], ascending=[True, True, False, True]).groupby(["year", "report_type"]).head(LARGEST)
    out = pd.concat([drawn, rest.assign(chosen="largest")]).sort_index()
    return out[["announcementId", "symbol", "report_period", "year", "report_type", "delisted", "chosen", "document_url"]].reset_index(drop=True)


def rounding(step: float) -> float:
    return max(0.51 * step, 1.0)                 # as filing_values.matches


def figures(sample: pd.DataFrame, readings: pd.DataFrame, vendor: pd.DataFrame, texts: Mapping[str, tuple[bool, bool]]) -> pd.DataFrame:
    """Five rows for every drawn document. ``readings`` those of the program (value and ``_step``), ``vendor`` by (symbol, report_period);
    ``texts``: {announcement: (there is text to read, it is the whole document)}."""
    r, rows = readings.set_index(readings["announcementId"].astype(str)), []
    for s in sample.itertuples():
        read, theirs = (r.loc[s.announcementId] if s.announcementId in r.index else None), (vendor.loc[(s.symbol, s.report_period)] if (s.symbol, s.report_period) in vendor.index else None)
        text, whole = texts.get(s.announcementId, (False, False))
        for field in FIELDS:
            total = field == "revenue" and read is not None and bool(read["revenue_is_total"])
            name = "total_revenue" if total else field
            ours, step = (float("nan"), float("nan")) if read is None else (float(read[field]), float(read[f"{field}_step"]))
            other = float("nan") if theirs is None or theirs[name] is None else float(theirs[name])
            rows.append((s.announcementId, s.symbol, s.report_period, s.year, s.report_type, s.delisted, s.chosen, field, name, ours, step, other,
                         bool(np.isfinite(ours) and np.isfinite(other) and abs(other - ours) <= rounding(step)), text, whole))
    return pd.DataFrame(rows, columns=["announcementId", "symbol", "report_period", "year", "report_type", "delisted", "chosen", "field", "name", "ours", "step",
                                       "vendor", "equal", "text", "whole"])


def controls(equal: pd.DataFrame, number: int, rng: np.random.Generator) -> pd.Index:
    """``number`` rows, as many of each figure, spread over the report years as evenly as there are rows."""
    chosen = []
    for field in FIELDS:
        years = {y: list(rng.permutation(g.index.to_numpy())) for y, g in equal[equal["field"].eq(field)].groupby("year", sort=True)}
        own: list = []
        while len(own) < number // len(FIELDS) and any(years.values()):
            for left in years.values():
                if left and len(own) < number // len(FIELDS):
                    own.append(left.pop(0))
        if len(own) < number // len(FIELDS):
            raise ValueError(f"not enough equal figures of {field}")
        chosen += own
    return pd.Index(chosen)


def row_id(sample_sha256: str, announcement: str, field: str) -> str:
    return hashlib.sha256(f"{sample_sha256}|{announcement}|{field}".encode()).hexdigest()[:16]


def to_read(found: pd.DataFrame, sample_sha256: str, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(key of the sheet, key of the 400 more controls that are read only if a control shows an error of the program), each in the order of its sheet."""
    first = controls(found[found["equal"]], CONTROLS, rng)
    shares = found[found["year"].eq(2011) & found["report_type"].eq("annual")].drop_duplicates("announcementId")
    shares = shares.assign(field=SHARES, name=SHARES, ours=np.nan, step=np.nan, vendor=np.nan, equal=False)
    asked = pd.concat([found[~found["equal"]], shares])
    sheet = pd.concat([asked[asked["text"]].assign(control=False), found.loc[first].assign(control=True)], ignore_index=True)
    sheet = sheet.iloc[rng.permutation(len(sheet))]
    more = found.loc[controls(found[found["equal"]].drop(first), MORE, rng)].assign(control=True)
    more = more.iloc[rng.permutation(len(more))]
    return tuple(f.assign(row_id=[row_id(sample_sha256, a, x) for a, x in zip(f["announcementId"], f["field"])]).reset_index(drop=True) for f in (sheet, more))


def for_readers(key: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"row_id": key["row_id"], "file": key["announcementId"] + ".txt", "item": key["name"].map(NAMES), **dict.fromkeys(ANSWER, "")})


@dataclass(frozen=True)
class Printed:
    """What a reader copied: value in yuan or shares and the size of its last digit; ``None`` stands for a figure that is not printed."""
    value: float
    step: float
    unit_printed: bool = True                    # False: no unit anywhere in the text, taken as yuan or single shares (point 14)


UNREADABLE = "unreadable"                        # the text is garbled: nobody can say whether the figure is printed (point 13)


def printed(text: str, unit: str, units: Mapping[str, float] = MONEY_UNITS) -> Printed | str | None:
    """``ValueError`` when the answer is not in the form of ``RULES``: empty, no number, or a unit that is not listed."""
    x = text.strip().replace(",", "").replace("，", "").replace(" ", "").replace("－", "-").replace("−", "-").replace("（", "(").replace("）", ")")
    if x.lower() == "none" or x and set(x) <= set("-‐‑‒–—―─"):                             # a dash in the cell is no figure
        return None
    if x.lower() == UNREADABLE:
        return UNREADABLE
    if x.startswith("(") and x.endswith(")"):
        x = "-" + x[1:-1]
    unit = unit.strip().removeprefix("人民币").strip()
    if not re.fullmatch(r"-?\d+(\.\d+)?", x) or unit.lower() != "none" and unit not in units:
        raise ValueError("not in the form")
    scale = 1.0 if unit.lower() == "none" else units[unit]
    return Printed(float(x) * scale, scale * 10.0 ** -(len(x.split(".")[1]) if "." in x else 0), unit.lower() != "none")


def alike(a: Printed | None, b: Printed | None) -> bool:
    """Equal within the rounding of the coarser of the two."""
    return a is b if a is None or b is None else abs(a.value - b.value) <= rounding(max(a.step, b.step))


def answers(sheet: pd.DataFrame, given: pd.DataFrame, again: pd.DataFrame | None = None) -> tuple[dict[str, Printed | str | None], list[str]]:
    """(the answers, the rows that were not in the form). ``again``: those rows as the same reader wrote them a second time; what is still not in the form is unreadable."""
    if given["row_id"].duplicated().any() or set(given["row_id"]) != set(sheet["row_id"]):
        raise ValueError("the answers are not those of this sheet, or not all of them")
    shares = set(sheet.loc[sheet["name"].eq(SHARES), "row_id"])

    def read(rows: pd.DataFrame) -> tuple[dict, list[str]]:
        out, wrong = {}, []
        for i, text, unit in zip(rows["row_id"], rows["printed"], rows["unit"]):
            try:
                out[i] = printed(text, unit, SHARE_UNITS if i in shares else MONEY_UNITS)
            except ValueError:
                out[i] = UNREADABLE
                wrong.append(i)
        return out, wrong

    found, malformed = read(given)
    if again is None:
        return found, malformed
    if again["row_id"].duplicated().any() or set(again["row_id"]) != set(malformed):
        raise ValueError("the rows written again are not those that were not in the form")
    second, still = read(again)
    return found | second, still


def not_read(key: pd.DataFrame) -> set[str]:
    """The rows of which the program has no figure. All that matters of them is whether two readers are certain that it is not printed."""
    return set(key.loc[key["ours"].isna() & key["field"].ne(SHARES), "row_id"])


def _as_none(given: Mapping, but: set[str]) -> dict:
    """In every other row who cannot read the figure has not given it, just as who does not find it."""
    return {i: None if x is UNREADABLE and i not in but else x for i, x in given.items()}


def disputed(key: pd.DataFrame, one: Mapping, two: Mapping) -> list[str]:
    """The rows a third reader has to read."""
    unread = not_read(key)
    one, two = _as_none(one, unread), _as_none(two, unread)
    return [i for i in key["row_id"] if ((one[i] is None) != (two[i] is None) if i in unread else not alike(one[i], two[i]))]


NOBODY, NOT_CERTAIN = "three different answers", "perhaps printed"


def truths(key: pd.DataFrame, readers: tuple[Mapping, Mapping], third: Mapping) -> dict:
    """The settled answer to every row, by two of the readers; the finer one of two alike, without a unit when one of the two found none."""
    unread, asked = not_read(key), set(disputed(key, *readers))
    if set(third) != asked:
        raise ValueError(f"a third reader has to read {len(asked)} rows")
    out, (one, two, last) = {}, (_as_none(x, unread) for x in (*readers, third))
    for i in key["row_id"]:
        said = [one[i], two[i], *([last[i]] if i in asked else [])]
        if i in unread:
            out[i] = None if sum(x is None for x in said) >= 2 else NOT_CERTAIN
        else:
            two_alike = said if i not in asked else next(((x, said[2]) for x in said[:2] if alike(x, said[2])), None)
            if two_alike is None:
                out[i] = NOBODY
            elif two_alike[0] is None:
                out[i] = None
            else:
                out[i] = replace(min(two_alike, key=lambda x: x.step), unit_printed=all(x.unit_printed for x in two_alike))
    return out


def off_by_a_unit(ours: float, step: float, vendor: float) -> bool:
    """Whether the program and the vendor differ by a thousand, ten thousand, a million or a hundred million times, within what is printed."""
    if not (np.isfinite(ours) and np.isfinite(vendor)) or ours == 0 or vendor == 0:
        return False
    return any(abs(vendor - ours * n) <= rounding(step * n) or abs(vendor * n - ours) <= rounding(step) for n in (1e3, 1e4, 1e6, 1e8))


def judge(found: pd.DataFrame, key: pd.DataFrame, readers: tuple[Mapping, Mapping], third: Mapping, shares_then: pd.Series,
          more: tuple[pd.DataFrame, tuple[Mapping, Mapping], Mapping] | None = None) -> dict:
    """``shares_then``: the share table's number at the end of 2011 by announcement. ``more``: the 400 further controls, their two readers and the third."""
    known = dict(zip(key["row_id"], key.to_dict("records")))
    true = truths(key, readers, third)
    sheets = [(key, (*readers, third)), *([(more[0], (*more[1], more[2]))] if more else [])]
    unreadable = {int(y): [sum(x.get(i) is UNREADABLE for of, given in sheets for i in of.loc[of["year"].eq(y), "row_id"] for x in given[n:n + 1]) for n in range(3)] for y in sorted(found["year"].unique())}
    readers, third = tuple(_as_none(x, not_read(key)) for x in readers), _as_none(third, not_read(key))

    def ours(row: Mapping) -> Printed:
        return Printed(row["ours"], row["step"])

    def right(row: Mapping, fact) -> bool:
        return isinstance(fact, Printed) and alike(ours(row), fact)

    def settled(rows: Mapping, both: tuple[Mapping, Mapping], last: Mapping, facts: Mapping) -> tuple[list[str], list[int]]:
        """(controls in which the program erred, how many the first, the second and the third reader answered wrongly). The vendor has the program's figure and it was read in the same
        text: that two readers find it not printed is an error of theirs. The program erred when another figure is settled, or when nobody has its own.
        Then a reader is wrong who has neither the settled figure nor the program's; of three different answers nobody knows which is right."""
        def erred(i: str, row: Mapping) -> bool:
            if facts[i] == NOBODY:
                return not any(right(row, x[i]) for x in (*both, last))
            return facts[i] is not None and not right(row, facts[i])

        bad = [i for i, row in rows.items() if erred(i, row)]

        def missed(i: str, row: Mapping, x) -> bool:
            return not right(row, x) and (i not in bad or facts[i] != NOBODY and not alike(x, facts[i]))

        return bad, [sum(missed(i, row, x[i]) for i, row in rows.items() if i in x) for x in (*both, last)]

    checked = {i: r for i, r in known.items() if r["control"]}
    program, wrong = settled(checked, readers, third, true)
    out = {"rows": len(key), "third_reader_rows": len(third), "unreadable_by_year_and_reader": unreadable, "controls": len(checked), "controls_answered_wrongly": wrong[:2], "third_reader_answered_wrongly": wrong[2], "void_sheet": "sheet",
           "void_readers": [n > WRONG_ALLOWED for n in wrong[:2]],
           "errors_of_the_program_in_controls": [{"row_id": i, "announcementId": known[i]["announcementId"], "field": known[i]["field"]} for i in program]}
    if any(out["void_readers"]):
        return out | {"status": "READ AGAIN"}
    if program and more is None:
        return out | {"status": "400 MORE CONTROLS"}
    rate = 0.0
    if program:
        others, both, last = more
        rows, facts = dict(zip(others["row_id"], others.to_dict("records"))), truths(others, both, last)
        found_too, bad = settled(rows, tuple(_as_none(x, set()) for x in both), _as_none(last, set()), facts)
        out |= {"more_controls": len(rows), "more_answered_wrongly": bad[:2], "third_reader_answered_more_wrongly": bad[2], "void_sheet": "more_sheet",
                "void_readers": [n > MORE_WRONG_ALLOWED for n in bad[:2]]}
        if any(out["void_readers"]):
            return out | {"status": "READ AGAIN"}
        known, true, program = known | rows, true | facts, program + found_too
        rate = len(program) / (len(checked) + len(rows))
    out |= {"error_rate_of_equal_figures": rate, "errors_of_the_program_in_all_controls": {f: sum(known[i]["field"] == f for i in program) for f in FIELDS}}

    by_place = {(r["announcementId"], r["field"]): i for i, r in known.items()}
    state, of_units = [], 0
    for r in found.itertuples():
        i, there = by_place.get((r.announcementId, r.field)), np.isfinite(r.ours)
        if there and i is None:
            if not r.equal:
                raise ValueError(f"{r.announcementId} {r.field} is neither the vendor's figure nor on the sheet")
            state.append("equal")
        elif there:
            row, fact = known[i], true[i]
            by_unit = not row["control"] and right(row, fact) and not fact.unit_printed and off_by_a_unit(row["ours"], row["step"], row["vendor"])
            state.append("wrong" if (i in program if row["control"] else not right(row, fact)) or by_unit else "right")
            of_units += by_unit
        else:                                    # it counts as unread unless it is certain that the document does not print it
            state.append("not printed" if i is not None and true[i] is None and r.whole else "unread")
    judged = found.assign(state=state)
    judged = judged[judged["state"].ne("not printed")]

    def counted(g: pd.DataFrame, extra: bool = False) -> tuple[int, int, float]:
        """(figures, read, errors); ``extra``: with those to be expected among the equal figures that nobody read."""
        return len(g), int(g["state"].ne("unread").sum()), float(g["state"].eq("wrong").sum()) + (rate * float(g["state"].eq("equal").sum()) if extra else 0.0)

    def shares_of(number: int, read: int, errors: float) -> dict:
        return {"figures": number, "read": round(read / number, 5), "errors": round(errors, 3), "right": round(1 - errors / read, 5) if read else None}

    def few(errors: float, number: int, share: float) -> bool:
        return errors <= (1 - share) * number + 1e-9

    years = {}
    for year, g in judged.groupby("year"):
        number, read, errors = counted(g, True)
        items = {f: counted(x) for f, x in g.groupby("field")}
        good = read > 0 and few(number - read, number, READ) and few(errors, read, RIGHT) and all(few(wrong_, read_, ITEM_RIGHT) for _, read_, wrong_ in items.values())
        years[int(year)] = {"passed": good, **shares_of(number, read, errors), "by_item": {f: shares_of(*x) for f, x in items.items()},
                            **{f"by_{c}": {str(k): shares_of(*counted(x)) for k, x in g.groupby(c)} for c in ("report_type", "delisted", "chosen")},
                            "by_exchange": {k: shares_of(*counted(x)) for k, x in g.groupby(g["symbol"].str[-2:])}}
    asked_shares = [(i, r) for i, r in known.items() if r["field"] == SHARES]
    facts = {r["announcementId"]: true[i] for i, r in asked_shares}
    legible = {a: x for a, x in facts.items() if isinstance(x, Printed)}
    table = {a: shares_then.get(a, float("nan")) for a in legible}
    apart = [a for a, x in legible.items() if np.isfinite(table[a]) and not alike(Printed(table[a], 1.0), x)]
    there = int(sum(np.isfinite(v) for v in table.values()))
    documents = int((found["year"].eq(2011) & found["report_type"].eq("annual")).sum() / len(FIELDS))
    share_check = {"documents": documents, "read_by_the_readers": len(legible), "table_has_a_number": there,
                   "differ": apart, "passed": bool(legible) and 2 * len(legible) >= documents and there / len(legible) >= SHARES_KNOWN and len(apart) <= SHARES_WRONG}
    return out | {"status": "JUDGED", "years": years, "shares_at_the_end_of_2011": share_check, "not_printed": int(len(state) - len(judged)), "wrong_because_no_unit_is_printed": of_units,
                  "wrong": judged.loc[judged["state"].eq("wrong"), ["announcementId", "symbol", "report_period", "field"]].astype(str).to_dict("records")}


def not_finished(result: dict) -> dict:
    """The verdict when a reader's place was filled a third time in vain: no report year passes."""
    return result | {"status": "NOT FINISHED", "years": {y: {"passed": False} for y in YEARS}, "shares_at_the_end_of_2011": {"passed": False}}


__all__ = ["SEED", "RULES", "answers", "controls", "disputed", "draw", "figures", "for_readers", "judge", "not_finished", "population", "printed", "to_read"]
