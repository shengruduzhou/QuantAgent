"""Made-up books of evening lists, in the form the evening's program writes them. Nothing here is a real list, score or stock figure."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from quantagent.data.manifest import hash_file
from quantagent.research.trial_ledger import TrialLedger

LEARNERS = ("ridge", "trees", "small", "gru")
GROUPS = ("甲", "乙", "丙", "丁", "戊", "己", "标志")


def pair(zh: str, en: str) -> dict:
    return {"zh": zh, "en": en}


#: What the program writes into the notes of every list: its sentence for all, and the fixed one on the model's age.
SAID = [pair("不是交易建议，不进入任何下单程序；贡献是模型的算术来源，不是原因，也不能跨学习器相加。", "This is no advice to trade and goes into no order program; the contributions are where the model's numbers come from, not causes, and must not be added across learners."),
        pair("这个模型只学到 2024 年 12 月 4 日为止的数据；这份名单的日子离那一天，已经超过研究检验过的最长间隔（约一年）。",
             "This model has learned only from data up to 4 December 2024. The day of this list is further from that date than the longest gap the study tested (about one year)."),
        pair("研究时，模型的三项输入在一部分股票上受到计算机微小计算误差的影响；这里已经去掉。按 2025 年 1 至 8 月逐日比较，得分最高的 250 只平均有 4 至 5 只与研究时不同，最多 15 只。",
             "In the study, tiny calculation errors made by the computer affected three of the model's inputs for some of the stocks; they are removed here. Compared day by day from January to August 2025, 4 to 5 of the 250 highest-scoring stocks differ from the study on average, and at most 15.")]


KEPT_WHY = pair("除权变动还没有查明。", "Its ex-rights step is not settled yet.")


def calendar(runtime: Path) -> None:
    """Weekdays as sessions: the list days counted from 2019-01-08 are then Tuesdays."""
    days = pd.bdate_range("2019-01-02", "2027-12-31")
    path = runtime / "data/u0/pit/trading_calendar.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(path, index=False)


def symbol(at: int) -> str:
    return f"{600000 + at:06d}.SH"


def evening(runtime: Path, day: str, *, names: int = 6, verdict: str = "LIST", before: str | None = None, unfinished: bool = False, marks=(), told=(), change=None, change_said=None, change_parts=None, scored: int | None = None, confirmed: bool = True, kept: int = 0) -> Path:
    """One evening: its files, and its line in the ledger. ``unfinished``: the line is there and the folder still has its first name."""
    book = runtime / "paper/hybrid_evening"
    folder = book / "lists" / (f".{day}.unfinished" if unfinished else day)
    folder.mkdir(parents=True)
    held: list[str] = []
    if verdict == "LIST":
        at = range(names)
        table = pd.DataFrame({
            "symbol": [symbol(i) for i in at], "score": [0.4 - 0.05 * i for i in at], "place": [i + 1 for i in at],
            "rank_ridge": [0.49 - 0.1 * i for i in at], "rank_trees": [0.3] * names, "rank_small": [-0.2] * names, "rank_gru": [0.5] + [0.0] * (names - 1),
            "on_the_last_list": [before is not None and i % 2 == 0 for i in at],
            "industry": ["SW2021:银行" if i % 3 else "SW2021:电子" for i in at], "size_third": [("small", "middle", "large")[i % 3] for i in at],
            # a column the page must never pass on
            "close_price": [12.34] * names,
        })
        # the program's form: the last ``kept`` of the names were not chosen. They are on the last list, have no place, score or rank, and
        # no row of scores or parts
        table.insert(table.columns.get_loc("on_the_last_list") + 1, "kept", False)
        if kept:
            table["place"] = table["place"].astype("float")
            table.loc[table.index[-kept:], ["place", "score", *(f"rank_{learner}" for learner in LEARNERS)]] = None
            table.loc[table.index[-kept:], ["on_the_last_list", "kept"]] = True
        table = change(table) if change else table
        held = table.loc[table["kept"], "symbol"].tolist() if "kept" in table else []
        table.to_parquet(folder / "list.parquet", index=False)
        scores = table.loc[~table["symbol"].isin(held), ["symbol", "score"]]
        if scored:  # far more stocks are scored than chosen
            more = pd.DataFrame({"symbol": [f"{900000 + i}.SZ" for i in range(scored - len(scores))], "score": -0.4})
            scores = pd.concat([scores, more], ignore_index=True)
        scores.to_parquet(folder / "scores.parquet", index=False)
        parts = pd.DataFrame([{"symbol": symbol(i), "learner": learner, "group": group, "contribution": 0.001 * (i + 1)}
                      for i in at for learner in LEARNERS[:3] for group in GROUPS]
                     + [{"symbol": symbol(i), "learner": "trees", "group": "the same for every stock", "contribution": 0.003} for i in at]
                     + [{"symbol": symbol(i), "learner": "gru", "group": "the price path of sixty days", "contribution": -0.002} for i in at])
        parts = parts[~parts["symbol"].isin(held)]
        (change_parts(parts) if change_parts else parts).to_parquet(folder / "contributions.parquet", index=False)
    said = {
        "day": day, "verdict": verdict, "why there is no list": None if verdict == "LIST" else "no selection", "names": names, "the list before": before,
        "kept": [{"symbol": one, "why": KEPT_WHY} for one in (held if verdict == "LIST" else [])],
        "last session of its training": "2024-12-04", "to be said": SAID, "rule 3": {"score": True, "against": [], "marks": list(marks), "told": list(told)},
        "made at": f"{day}T14:30:00+00:00"}
    (folder / "list.json").write_text(json.dumps(change_said(said) if change_said else said, ensure_ascii=False), encoding="utf-8")
    TrialLedger(book / "ledger.jsonl").record_trial("hybrid_evening_lists", f"hybrid_evening_lists:{day}", "test", "c0ffee", "config", {"signal": day},
                                                    {"sha256": {p.name: hash_file(p) for p in sorted(folder.glob("*"))}}, verdict, trials=0)
    if confirmed:
        same_again(runtime, day)
    return folder


def same_again(runtime: Path, day: str, files: dict | None = None) -> None:
    """The line by which the program says that the second computation of an evening gave every file of the first, as ``cmd_list`` of the
    evening's program writes it among its tries."""
    ledger = TrialLedger(runtime / "paper/hybrid_evening/ledger.jsonl")
    first = next(row["metrics"]["sha256"] for row in ledger.read("hybrid_evening_lists") if row["window"]["signal"] == day)
    number = sum(row["window"]["signal"] == day for row in ledger.read("hybrid_evening_tries")) + 1
    ledger.record_trial("hybrid_evening_tries", f"hybrid_evening_tries:{day}:{number}", "test", "c0ffee", "config", {"signal": day, "China time": f"{day}T23:10:00+08:00"},
                        {"sha256": files if files is not None else {name: digest for name, digest in first.items() if name != "list.json"}}, "THE SAME AGAIN", trials=0)


def void(runtime: Path, day: str, why: dict | None = None) -> None:
    """The line by which the program makes an evening void, behind the one of its list or the one that there is none, in the form of
    ``Book.void`` of the evening's program: its second computation gave other bits. The form is here alone."""
    ledger = TrialLedger(runtime / "paper/hybrid_evening/ledger.jsonl")
    first = next((row["metrics"]["sha256"] for row in ledger.read("hybrid_evening_lists") if row["window"]["signal"] == day), {})
    said = why or pair(f"同一份输入、同一个存下的模型再算一遍，结果不同（分数）。{day} 这一晚作废：不算有名单，下一份名单不接续它；第一次的文件原样保留，供查明原因。",
                       f"The same inputs and the same kept model, computed once more, gave another result (the scores). The evening of {day} is void: it counts as one without a list, and the next list does not go on from it. The files of the first computation stay as they are, for whoever looks into it.")
    ledger.record_trial("hybrid_evening_lists", f"hybrid_evening_lists:{day}:void", "test", "c0ffee", "config", {"signal": day},
                        {"sha256": first, "again": {**first, "scores.parquet": "0" * 64}, "which differ": ["scores.parquet"], "why": said, "inputs": "made-up", "model": "made-up"}, "VOID", trials=0)


def void_among_the_tries(runtime: Path, day: str, why: dict) -> None:
    """The same for an evening that had no line among the lists yet: the program writes it among its tries."""
    TrialLedger(runtime / "paper/hybrid_evening/ledger.jsonl").record_trial(
        "hybrid_evening_tries", f"hybrid_evening_tries:{day}:{1 + sum(row['window']['signal'] == day for row in TrialLedger(runtime / 'paper/hybrid_evening/ledger.jsonl').read('hybrid_evening_tries'))}", "test", "c0ffee", "config", {"signal": day, "China time": f"{day}T23:00:00+08:00"},
        {"sha256": {}, "again": {}, "which differ": ["scores.parquet"], "why": why}, "VOID", trials=0)


def status(runtime: Path, state: str, day: str, *, at: str | None = None, why=(), step=None, next_try: str | None = None, next_day: str | None = None) -> Path:
    path = runtime / "paper/hybrid_evening/status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"day": day, "state": state, "step": step, "why": list(why), "next try": next_try,
                                "next list day": next_day or (date.fromisoformat(day) + timedelta(days=7)).isoformat(), "at": at or f"{day}T22:05:00+08:00"}, ensure_ascii=False), encoding="utf-8")
    return path
