"""scripts/publish_registered_run.py: a judged run reaches the backtest page, and nothing else does."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys

import pandas as pd
import pytest

from quantagent.backtest.execution_timing import EXECUTION_TIMING_SEMANTICS
from quantagent.backtest.strict_v8 import _compute_metrics
from quantagent.data.manifest import hash_file
from quantagent.research import alpha_result
from quantagent.research.trial_ledger import TrialLedger, TrialRecord
from services.quant_api.adapters.backtests import BacktestAdapter
from services.quant_api.adapters.standing import _criterion
from services.quant_api.language import translate_json
from services.quant_api.adapters.model_result import published_result
from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.config import ApiSettings
from services.quant_api.language import CHINESE, translate
from services.quant_api.runtime_indexer import RuntimeIndexer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import publish_registered_run as publish  # noqa: E402

DAYS = pd.to_datetime(["2016-02-01", "2017-02-01", "2018-02-01"])


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "QuantAgent" / "runtime"
    monkeypatch.setenv("QUANTAGENT_HOME", str(home))
    register = home.parent / "configs/register.json"
    register.parent.mkdir(parents=True)
    register.write_text(json.dumps({"goal": {"comparison": "可交易股票的等权组合"}, "questions": [
        {"id": "FUND_C33", "question": "只用财报选股？", "status": "passed", "result": "通过，但有限制。", "comparison": "同一批股票等权"},
        {"id": "ALPHA_C33", "question": "搜索出的新因子？", "status": "running", "result": "有结果。", "comparison": "可交易股票的等权组合"},
        {"id": "ALPHA_C34", "question": "第二轮？", "status": "closed", "result": "第二轮的结果。", "comparison": "可交易股票的等权组合"},
        {"id": "ALPHA_C37", "question": "混合模型？", "status": "running", "result": "混合模型的结果。", "comparison": "可交易股票的等权组合"}]}))
    monkeypatch.setattr(publish, "REGISTER", register)
    return home


def said(home: Path, status: str) -> None:
    register = home.parent / "configs/register.json"
    register.write_text(register.read_text().replace('"status": "passed"', f'"status": "{status}"'))


def sealed(home: Path, days: pd.DatetimeIndex = DAYS) -> tuple[Path, dict[str, str]]:
    folder = home / "archives" / "run" / "sealed" / "attempt1"
    return folder, {name: priced(folder / name, home / "archives" / "run" / f"{name}.parquet", cash, grown, days) for name, cash, grown in (("strategy", 2e8, 1.2), ("benchmark", 1e9, 1.1))}


def priced(book: Path, names: Path, cash: float, grown: float, days: pd.DatetimeIndex) -> str:
    """A book as the evaluator leaves it, and the hash of its net values."""
    book.mkdir(parents=True)
    pd.DataFrame({"trade_date": days[[0, 0, 1]], "symbol": ["a", "b", "a"]}).to_parquet(names)
    nav = pd.Series([cash, cash * 0.9, cash * grown], index=days, name="nav")
    nav.to_frame().to_parquet(book / "nav.parquet")
    own = _compute_metrics(nav, pd.DataFrame(), initial_nav=cash)
    (book / "result.json").write_text(json.dumps({
        "bench_ann": 0.0974, "predictions": str(names), "weighting": "all_eligible_equal", "initial_cash": cash, "start": "2016-01-29", "end": "2025-08-29",
        "execution_timing_semantics": EXECUTION_TIMING_SEMANTICS,
        "variants": {publish.VARIANT: {"ann": round(own.annualized_return, 4), "total": round(own.total_return, 4), "sharpe": round(own.sharpe, 3), "maxDD": round(own.max_drawdown, 4), "turnover": 0.02, "total_cost_cny": 9.0, "slippage_cost_cny": 4.0}}}))
    return hash_file(book / "nav.parquet")


def log(kind: str, metrics: dict, outcome: str) -> None:
    window = {"start": "2016-01-29", "end": "2025-08-29"}
    TrialLedger().record_trials([TrialRecord("slow_fundamentals", f"FUND_C33:{kind}#1", "run", "c0ffee", "config", window, metrics, outcome, trials=0)])


def judged(folder: Path, hashes: dict[str, str], outcome: str = "PASS", low: float = 2.2135, ci95: tuple[float, float] = (1.7258, 7.3053)) -> None:
    names = {name: folder.parents[1] / f"{name}.parquet" for name in hashes}
    log("attempt", {"names": {name: str(path) for name, path in names.items()}, "sha256": {name: hash_file(path) for name, path in names.items()}}, "started")
    log("g0", {"folder": str(folder), "nav_sha256": hashes}, "PASS")
    log("verdict", {"estimate": 4.5203, "L": low, "U": 6.852, "ci95": list(ci95), "b": -0.26, "delta": 3.0, "deflated_sharpe": {"N=78": 0.7325, "N=381": 0.5427},
                    "window": {"start": "2016-01-29", "end": "2025-08-29"}, "trust_class": "research_certified_panel_st_incomplete; seen before"}, outcome)


def page(home: Path) -> dict[str, dict]:
    settings = ApiSettings(project_root=home.parent, runtime_root=home, cache_root=home / "cache", jobs_root=home / "jobs").ensure()
    return {row["path"].split("/")[3]: row for row in BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings)).list()}


def test_the_page_shows_the_judged_strategy_beside_its_own_comparison(home: Path, capsys) -> None:
    judged(*sealed(home))
    publish.main(["FUND_C33"])
    rows = page(home)
    strategy, control = rows["strategy"], rows["benchmark"]
    # The evaluator gave both books equal weights; the verdict says which one is the comparison.
    assert (strategy["standing"], strategy["isReference"], control["standing"], control["isReference"]) == ("passed", False, "control", True)
    assert (strategy["annualReturn"], control["annualReturn"], strategy["initialCash"], strategy["benchmark"]["annualizedReturn"]) == (0.0952, 0.0487, 2e8, 0.0974)
    assert (strategy["title"], strategy["conclusion"], control["title"], control["conclusion"]) == ("只用财报选股？", "通过，但有限制。", "同一批股票等权", None)
    assert strategy["namesPerSignal"] == {"fewest": 1, "most": 2, "average": 2} and strategy["namesHeld"] is None
    assert (strategy["trustClass"], strategy["validationStatus"]) == ("research_certified_panel_st_incomplete", "verified")
    said = strategy["preregistration"]
    assert said["excess"] == {"point": 4.5203, "low": 1.7258, "high": 7.3053} and not said["inconclusive"] and "control" not in said
    # The two annualised returns differ by 4.65 here: the page names the measure that gives 4.52.
    assert said["measure"] == "每月对数收益之差的平均，乘以 12"
    assert [(item["passed"], item["measured"]) for item in said["criteria"]] == [(True, "区间下限 2.21"), (True, "区间上限 6.85"), (False, "DSR 0.73（同类试验），0.54（全部试验）")]
    publish.main(["FUND_C33"])  # a second call finds it there
    assert "already published" in capsys.readouterr().out


def test_a_verdict_that_cannot_tell_is_not_shown_as_a_failure(home: Path) -> None:
    judged(*sealed(home), outcome="CANNOT TELL", low=-0.4, ci95=(-0.9, 7.3))
    said(home, "inconclusive")
    publish.main(["FUND_C33"])
    row = page(home)["strategy"]
    assert row["standing"] == "failed" and row["preregistration"]["inconclusive"]


def refused(home: Path, why: str, capsys) -> bool:
    with pytest.raises(SystemExit) as stopped:
        publish.main(["FUND_C33"])
    assert stopped.value.code == 3 and why in capsys.readouterr().err
    return not list((home / "research").glob("*"))


def test_nothing_is_published_without_a_verdict_or_before_the_register_says_what_came_out(home: Path, capsys) -> None:
    folder, hashes = sealed(home)
    assert refused(home, "no entry", capsys)
    judged(folder, hashes)
    said(home, "preparing")
    assert refused(home, "register.json says preparing", capsys)


def other_nav(folder: Path) -> None:
    pd.DataFrame({"nav": [2e8, 3e8, 4e8]}, index=DAYS).to_parquet(folder / "strategy/nav.parquet")


def other_list(folder: Path) -> None:
    pd.DataFrame({"trade_date": DAYS[[0]], "symbol": ["z"]}).to_parquet(folder.parents[1] / "strategy.parquet")


def other_figure(folder: Path) -> None:
    record = folder / "strategy/result.json"
    record.write_text(record.read_text().replace('"ann": 0.0952', '"ann": 0.99'))


@pytest.mark.parametrize("change, why", [(other_nav, "net values or the list of strategy"), (other_list, "net values or the list of strategy"), (other_figure, "does not have the ann")])
def test_only_what_was_judged_is_published(home: Path, capsys, change, why: str) -> None:
    folder, hashes = sealed(home)
    judged(folder, hashes)
    change(folder)
    assert refused(home, why, capsys)


@pytest.mark.parametrize("last", ["2025-09-01", "2026-05-19"])
def test_net_values_of_a_blinded_day_are_never_published(home: Path, capsys, last: str) -> None:
    judged(*sealed(home, pd.to_datetime(["2016-02-01", "2017-02-01", last])))
    assert refused(home, "reach into the blinded period", capsys)


@pytest.mark.parametrize("name, before, after", [("verdict.json", "0.0452", "0.99"), ("strategy/backtest/metrics.json", "0.0952", "0.99"),
                                                 ("strategy/evaluator.json", '"turnover": 0.02', '"turnover": 0.01')])
def test_a_published_file_that_changes_withdraws_the_run(home: Path, name: str, before: str, after: str) -> None:
    judged(*sealed(home))
    publish.main(["FUND_C33"])
    file = home / "research/FUND_C33" / name
    text = file.read_text(encoding="utf-8")
    assert before in text
    file.write_text(text.replace(before, after), encoding="utf-8")
    for row in page(home).values():
        assert (row["standing"], row["validationStatus"]) == ("withdrawn", "invalid") and "校验码" in row["standingReasons"][0]


def test_a_pass_needs_the_checksum_of_its_verdict_and_a_comparison_needs_a_verdict(home: Path) -> None:
    judged(*sealed(home))
    publish.main(["FUND_C33"])
    folder = home / "research/FUND_C33"
    (folder / "manifest.json").unlink()                                   # now the verdict could say anything
    (folder / "verdict.json").write_text((folder / "verdict.json").read_text(encoding="utf-8").replace("0.0452", "0.99"), encoding="utf-8")
    assert {row["standing"] for row in page(home).values()} == {"withdrawn"}
    (folder / "verdict.json").unlink()
    assert {(row["standing"], row["isReference"], row["preregistration"]) for row in page(home).values()} == {("unverified", False, None)}


def market(home: Path, days: pd.DatetimeIndex) -> Path:
    """Index levels and futures of these days as scripts/u0_index_futures.py leaves them; CSI 1000 futures exist since 2022."""
    folder = home / "data/u0/index_futures/v1"
    folder.mkdir(parents=True)
    level = [100.0, 110.0, 132.0][:len(days)]
    indexes = pd.concat([pd.DataFrame({"trade_date": days, "index_code": code, "close": level, "total_return_close": [price * 1.01 ** at for at, price in enumerate(level)]})
                         for code in publish.BESIDE])
    futures = pd.concat([pd.DataFrame({"trade_date": days[since:], "contract": f"{product}2512", "product": product, "close": level[since:], "open_interest": 9.0, "multiplier": 200, "sessions_left": 70})
                         for product, since in (("IC", 0), ("IM", 1))])
    for name, rows, since in (("indexes", indexes, dict.fromkeys(publish.BESIDE, 2019)), ("futures", futures, {"IC": 2019, "IM": 2022})):
        rows.to_parquet(folder / f"{name}.parquet", index=False)
        gates = {series: {str(year): {"verdict": "PASS"} for year in range(first, 2026)} for series, first in since.items()}
        (folder / f"{name}.manifest.json").write_text(json.dumps({"content_hashes": {"x": hash_file(folder / f"{name}.parquet")}, "extra": {"gates": gates}}))
    return folder


def searched(home: Path, outcome: str, low: float = 1.0, high: float = 9.0, gap: float = 6.5, met: bool = False, estimate: float = 5.0) -> dict:
    """The factor study as its runner leaves it: two of the sixteen books, the lists beside the attempts, the evaluator's record one level down."""
    sessions = pd.to_datetime(["2019-01-03", "2022-01-04", "2025-08-28"])
    market(home, sessions)
    old, _ = sealed(home, sessions)
    folder = home / "archives/alpha/sealed/attempt1"
    folder.parent.mkdir(parents=True)
    old.rename(folder)
    (folder.parent / "lists").mkdir()
    for was, name in (("strategy", "main_0"), ("benchmark", "everyone_0")):
        (folder / was).rename(folder / f"{name}_8")
        (home / f"archives/run/{was}.parquet").rename(folder.parent / f"lists/{name}.parquet")
        record = folder / f"{name}_8/result.json"
        record.write_text(json.dumps({"turnover": 0.0214, "evaluator": json.loads(record.read_text())}))
    days = pd.bdate_range("2019-01-02", "2025-08-28")
    strategy, benchmark = (pd.Series([up, -0.0005] * (len(days) // 2) + [0.0] * (len(days) % 2), index=days) for up in (0.0015, 0.0012))
    # The gates come from the study's own function: a gate that is renamed there would have no name here.
    gates = alpha_result.gates(strategy, benchmark, dear=(strategy - 1e-5, benchmark), phases={1: strategy - benchmark}, trials=317, turnover=0.0214,
                               lists={"industry": 0.121, "name": 0.0051, "names": 196.0, "capacity": 456_789_012.3}, capital=3e7)
    gates = {name: {**gate, "pass": met or gate["pass"]} for name, gate in gates.items()}
    found = {"net excess a year, pp": {"estimate": estimate, "low": low, "high": high}, "difference of yearly growth, pp": gap, "gates": gates, "folder": str(folder),
             "net values": {f"{name}_8": hash_file(folder / f"{name}_8/nav.parquet") for name in ("main_0", "everyone_0")}}
    lists = {path.stem: hash_file(path) for path in (folder.parent / "lists").glob("*.parquet")}
    window = {"start": "2019-01-01", "end": "2025-08-29"}
    TrialLedger().record_trials([TrialRecord("alpha_discovery", f"ALPHA_C33:round1:{kind}#1", "run", "c0ffee", "config", window, metrics, said, trials=0)
                                 for kind, metrics, said in (("books", {"folder": str(folder), "lists": lists}, "started"), ("verdict", found, outcome))])
    return gates


def test_the_factor_study_shows_every_condition_in_plain_words(home: Path) -> None:
    gates = searched(home, "EFFECTIVE")
    register = home.parent / "configs/register.json"
    register.write_text(register.read_text().replace('"status": "running"', '"status": "effective"'))
    publish.main(["ALPHA_C33"])
    rows = page(home)
    strategy, control = rows["main_0_8"], rows["everyone_0_8"]
    assert (strategy["standing"], control["standing"], control["isReference"], control["title"]) == ("effective", "control", True, "可交易股票的等权组合")
    assert strategy["trustClass"] == "walk_forward_oos" and strategy["trustNote"] is None and strategy["validationStatus"] == "verified"
    judged = strategy["preregistration"]
    assert judged["excess"] == {"point": 5.0, "low": 1.0, "high": 9.0} and not judged["inconclusive"]
    assert [item["passed"] for item in judged["criteria"]] == [True, False, *(gate["pass"] for gate in gates.values())]
    measured = {item["id"]: item["measured"] for item in judged["criteria"]}
    assert len(measured) == 16 and None not in measured.values()
    assert (measured["growth_10_above"], measured["capacity"], measured["names"], measured["turnover"]) == ("扣除成本后比对照高 6.50 个百分点；这个差没有算区间", "约 4.57 亿元", "最少 196 只", "换手 2.14%")
    assert judged["measure"] == f"每日对数收益之差的平均，乘以 {publish.alpha_result.SESSIONS}"
    words = [text for item in judged["criteria"] for text in (item["label"], item["measured"])] + strategy["standingReasons"] + [judged["measure"]]
    assert [text for text in words if CHINESE.search(translate(text))] == []
    assert not {item["id"] for item in judged["criteria"]} & {item["label"] for item in judged["criteria"]}


@pytest.mark.parametrize("outcome, low, high, gap, status, standing, inconclusive", [
    ("GOAL REACHED IN DEVELOPMENT", 1.0, 20.0, 12.0, "passed", "passed", False), ("CANNOT TELL", -2.0, 9.0, 3.0, "inconclusive", "failed", True),
    ("CLOSED (this configuration)", -2.0, 2.0, 0.5, "failed", "failed", False)])           # its interval holds 0, and yet it was decided
def test_every_verdict_of_the_factor_study_has_its_own_word(home: Path, capsys, outcome: str, low: float, high: float, gap: float, status: str, standing: str, inconclusive: bool) -> None:
    searched(home, outcome, low, high, gap, met=True)
    with pytest.raises(SystemExit):                                         # the register still says that it runs
        publish.main(["ALPHA_C33"])
    assert "register.json says running" in capsys.readouterr().err
    register = home.parent / "configs/register.json"
    register.write_text(register.read_text().replace('"status": "running"', f'"status": "{status}"'))
    publish.main(["ALPHA_C33"])
    row = page(home)["main_0_8"]
    assert (row["standing"], row["preregistration"]["inconclusive"]) == (standing, inconclusive)


def second_round(home: Path) -> Path:
    """The second round as its runner leaves it: its own main book, and no benchmark: it took over the one the first round had priced."""
    searched(home, "EFFECTIVE")
    first, window = TrialLedger().read("alpha_discovery")[-1]["metrics"], {"start": "2019-01-01", "end": "2025-08-29"}
    folder = home / "archives/second/sealed/attempt1"
    (folder.parent / "lists").mkdir(parents=True)
    days = pd.to_datetime(["2019-01-03", "2022-01-04", "2025-08-28"])
    nav = priced(folder / "main_0_8", folder.parent / "lists/main_0.parquet", 3e7, 1.7, days)
    found = {**first, "net excess a year, pp": {"estimate": 7.0, "low": 2.0, "high": 12.0}, "folder": str(folder), "net values": {"main_0_8": nav, "first_0_8": "0" * 64}}
    lists = {"main_0": hash_file(folder.parent / "lists/main_0.parquet")}
    TrialLedger().record_trials([TrialRecord("alpha_discovery", f"ALPHA_C34:round2:{kind}#1", "run", "c0ffee", "config", window, metrics, said, trials=0)
                                 for kind, metrics, said in (("books", {"folder": str(folder), "lists": lists}, "started"), ("verdict", found, "EFFECTIVE"))])
    register = home.parent / "configs/register.json"
    register.write_text(register.read_text().replace('"status": "closed"', '"status": "effective"'))
    return folder


def test_the_second_round_stands_beside_the_benchmark_of_the_first(home: Path) -> None:
    second_round(home)
    publish.main(["ALPHA_C34"])
    rows = page(home)
    strategy, control = rows["main_0_8"], rows["everyone_0_8"]
    assert (strategy["title"], strategy["conclusion"], strategy["initialCash"], control["initialCash"]) == ("第二轮？", "第二轮的结果。", 3e7, 1e9)
    assert strategy["annualReturn"] > 0.08 > control["annualReturn"] > 0 and (control["standing"], control["isReference"]) == ("control", True)
    judged = strategy["preregistration"]
    assert judged["excess"] == {"point": 7.0, "low": 2.0, "high": 12.0} and len(judged["criteria"]) == 16
    assert judged["measure"] == f"每日对数收益之差的平均，乘以 {publish.alpha_result.SESSIONS}"
    # The years were used by the first round: the second may not carry the first one's class.
    assert strategy["trustClass"] == "searched_validation" and set(json.loads((home / "research/ALPHA_C34/against_indexes.json").read_text())["books"]) == {"main_0_8", "everyone_0_8"}


@pytest.mark.parametrize("change, why", [("the first round", "net values or the list of everyone_0_8"), ("the second round", "net values or the list of main_0_8")])
def test_a_second_round_with_a_changed_book_on_either_side_is_not_shown(home: Path, capsys, change: str, why: str) -> None:
    folder = second_round(home)
    book = folder / "main_0_8" if change == "the second round" else home / "archives/alpha/sealed/attempt1/everyone_0_8"
    pd.DataFrame({"nav": [2e8, 3e8, 4e8]}, index=DAYS).to_parquet(book / "nav.parquet")
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C34"])
    assert stopped.value.code == 3 and why in capsys.readouterr().err and not list((home / "research").glob("*"))


def test_a_benchmark_with_two_verdicts_is_no_benchmark(home: Path, capsys) -> None:
    second_round(home)
    row = next(row for row in TrialLedger().read("alpha_discovery") if row["trial_id"].startswith("ALPHA_C33:round1:verdict"))
    TrialLedger().record_trials([TrialRecord("alpha_discovery", "ALPHA_C33:round1:verdict#2", "run", "c0ffee", "config", row["window"], row["metrics"], row["verdict"], trials=0)])
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C34"])
    assert stopped.value.code == 3 and "2 entries ALPHA_C33:round1:verdict" in capsys.readouterr().err


def test_a_round_that_broke_off_has_nothing_to_show(home: Path, capsys) -> None:
    window = {"start": "2019-01-01", "end": "2025-08-29"}
    TrialLedger().record_trials([TrialRecord("alpha_discovery", "ALPHA_C33:round1:verdict#1", "run", "c0ffee", "config", window, {"book": "main_0", "why": "no list"}, "BLOCKED", trials=0)])
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C33"])
    assert stopped.value.code == 3 and "there is no figure to show" in capsys.readouterr().err


def entry(home: Path, change) -> None:
    """The verdict entry of the factor study is written differently from the start: the ledger itself cannot be changed."""
    path = home / "state/trial_ledger.jsonl"
    rows = TrialLedger().read("alpha_discovery")
    for file in path.parent.glob("trial_ledger*"):
        file.unlink()
    for row in rows:
        if "verdict" in row["trial_id"]:
            change(row)
        TrialLedger().record_trials([TrialRecord("alpha_discovery", row["trial_id"], "run", "c0ffee", "config", row["window"], row["metrics"], row["verdict"], trials=0)])
    register = home.parent / "configs/register.json"
    register.write_text(register.read_text().replace('"status": "running"', '"status": "effective"'))


def no_gate(row: dict) -> None:
    del row["metrics"]["gates"]["R4 worst fall within a year, %"]


def no_gates(row: dict) -> None:
    row["metrics"]["gates"] = {}


def better(row: dict) -> None:
    row["verdict"] = "GOAL REACHED IN DEVELOPMENT"


@pytest.mark.parametrize("change, why", [(no_gate, "worst fall"), (no_gates, "are not the 14 of the registration"), (better, "its own figures give EFFECTIVE")])
def test_a_verdict_entry_that_does_not_hold_together_is_not_shown(home: Path, capsys, change, why: str) -> None:
    searched(home, "EFFECTIVE")
    entry(home, change)
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C33"])
    assert stopped.value.code == 3 and why in capsys.readouterr().err and not list((home / "research").glob("*"))


def test_a_second_verdict_does_not_win_by_being_later(home: Path, capsys) -> None:
    searched(home, "EFFECTIVE")
    row = TrialLedger().read("alpha_discovery")[-1]
    TrialLedger().record_trials([TrialRecord("alpha_discovery", "ALPHA_C33:round1:verdict#2", "run", "c0ffee", "config", row["window"], row["metrics"], "GOAL REACHED IN DEVELOPMENT", trials=0)])
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C33"])
    assert stopped.value.code == 3 and "judged once" in capsys.readouterr().err


def test_a_condition_nobody_could_compute_is_not_met_and_says_so(home: Path) -> None:
    def unknown(row: dict) -> None:
        row["metrics"]["gates"]["R4 capacity, CNY"] |= {"value": float("nan"), "pass": False}

    searched(home, "EFFECTIVE")
    entry(home, unknown)
    publish.main(["ALPHA_C33"])
    shown = {item["id"]: item for item in page(home)["main_0_8"]["preregistration"]["criteria"]}
    assert (shown["capacity"]["passed"], shown["capacity"]["measured"]) == (False, "算不出来") and not CHINESE.search(translate("算不出来"))


def test_a_round_that_lost_shows_its_difference_and_no_share_of_a_loss(home: Path) -> None:
    searched(home, "CLOSED (this configuration)", -4.0, 1.5, gap=-1.2, estimate=-1.3)
    register = home.parent / "configs/register.json"
    register.write_text(register.read_text().replace('"status": "running"', '"status": "failed"'))
    publish.main(["ALPHA_C33"])
    shown = {item["id"]: item["measured"] for item in page(home)["main_0_8"]["preregistration"]["criteria"]}
    assert shown["growth_10_above"] == "扣除成本后比对照低 1.20 个百分点；这个差没有算区间" and shown["other_days"] == "主结果没有多赚，无从比较"
    assert not CHINESE.search(translate(shown["growth_10_above"]) + translate(shown["other_days"]))


def test_only_a_failure_stands_without_the_checksum_of_its_verdict(home: Path) -> None:
    searched(home, "CLOSED (this configuration)", -2.0, 2.0, 0.5)
    register = home.parent / "configs/register.json"
    register.write_text(register.read_text().replace('"status": "running"', '"status": "failed"'))
    publish.main(["ALPHA_C33"])
    folder = home / "research/ALPHA_C33"
    (folder / "manifest.json").unlink()
    assert page(home)["main_0_8"]["standing"] == "failed"
    text = (folder / "verdict.json").read_text(encoding="utf-8")
    assert '"verdict": "FAIL"' in text
    (folder / "verdict.json").write_text(text.replace('"verdict": "FAIL"', '"verdict": "EFFECTIVE"'), encoding="utf-8")
    assert page(home)["main_0_8"]["standing"] == "withdrawn"


def test_the_factor_study_is_described_beside_three_indexes_and_with_its_market_risk_sold(home: Path) -> None:
    searched(home, "EFFECTIVE")
    entry(home, lambda row: None)
    publish.main(["ALPHA_C33"])
    folder = home / "research/ALPHA_C33"
    said = json.loads((folder / "against_indexes.json").read_text(encoding="utf-8"))
    assert "against_indexes.json" in json.loads((folder / "manifest.json").read_text())["content_hashes"] and said["decides"] == "nothing"
    main = said["books"]["main_0_8"]
    assert set(said["books"]) == {"main_0_8", "everyone_0_8"} and list(main["beside"]) == publish.BESIDE and list(main["hedged"]) == list(publish.HEDGES)
    index, days = main["beside"]["000300"], pd.to_datetime(["2019-01-03", "2025-08-28"])
    # The levels grow from 100 to 132 and the dividends add a hundredth twice; both are bought at the first close.
    assert index["yearly_growth_pct"]["benchmark"] == pytest.approx((1.32 * 1.01 ** 2) ** (365.25 / ((days[1] - days[0]).days + 1)) * 100 - 100)
    assert main["hedged"]["IC"]["points_a_year"]["index"] < 0 and said["tables"]["futures"] == hash_file(home / "data/u0/index_futures/v1/futures.parquet")
    rows = page(home)
    shown, parts = rows["main_0_8"]["againstIndexes"], main["hedged"]["IM_then"]["points_a_year"]
    assert rows["everyone_0_8"]["againstIndexes"] is None and [row["code"] for row in shown["beside"]] == publish.BESIDE and shown["reserve"] == 0.25
    assert shown["beside"][0]["excess"] == {"point": index["excess_a_year_pp"]["estimate"], "low": index["excess_a_year_pp"]["low"], "high": index["excess_a_year_pp"]["high"]}
    assert shown["beside"][0]["annualReturn"] == pytest.approx(index["yearly_growth_pct"]["benchmark"] / 100) and shown["beside"][0]["behind"] >= 0
    assert shown["sameCash"] == {"annualReturn": main["same_cash"]["yearly_growth_pct"] / 100, "maxDrawdown": main["same_cash"]["largest_fall_pct"] / 100}
    assert (shown["hedged"][1]["id"], shown["hedged"][1]["discount"], shown["hedged"][1]["fees"]) == ("IM_then", parts["discount"], parts["fees"] + parts["stock_trades"])


def test_a_description_that_was_changed_afterwards_withdraws_the_run(home: Path) -> None:
    searched(home, "EFFECTIVE")
    entry(home, lambda row: None)
    publish.main(["ALPHA_C33"])
    path = home / "research/ALPHA_C33/against_indexes.json"
    said = json.loads(path.read_text(encoding="utf-8"))
    said["books"]["main_0_8"]["beside"]["000300"]["excess_a_year_pp"]["estimate"] = 99.0          # whole, and still not what was written
    path.write_text(json.dumps(said), encoding="utf-8")
    changed = page(home)["main_0_8"]
    assert (changed["standing"], changed["validationStatus"], changed["againstIndexes"]) == ("withdrawn", "invalid", None)


def test_a_description_is_shown_only_with_its_checksum_whatever_the_verdict(home: Path) -> None:
    searched(home, "CLOSED (this configuration)", -2.0, 2.0, 0.5)
    register = home.parent / "configs/register.json"
    register.write_text(register.read_text().replace('"status": "running"', '"status": "failed"'))
    publish.main(["ALPHA_C33"])
    assert page(home)["main_0_8"]["againstIndexes"]["beside"]
    shutil.rmtree(home / "cache")                                                   # the index of the first look
    (home / "research/ALPHA_C33/manifest.json").unlink()
    row = page(home)["main_0_8"]
    assert (row["standing"], row["againstIndexes"]) == ("failed", None)


def test_a_description_that_was_added_later_is_not_shown(home: Path) -> None:
    searched(home, "EFFECTIVE")
    entry(home, lambda row: None)
    publish.main(["ALPHA_C33"])
    path = home / "research/ALPHA_C33/manifest.json"
    listed = json.loads(path.read_text(encoding="utf-8"))
    listed["output_paths"].remove("against_indexes.json"), listed["content_hashes"].pop("against_indexes.json")
    path.write_text(json.dumps(listed), encoding="utf-8")
    row = page(home)["main_0_8"]
    assert (row["standing"], row["againstIndexes"]) == ("effective", None)


def test_half_a_run_left_by_a_killed_program_is_not_listed(home: Path) -> None:
    searched(home, "EFFECTIVE")
    entry(home, lambda row: None)
    publish.main(["ALPHA_C33"])
    (home / "research/ALPHA_C33").rename(home / "research/.new_ALPHA_C33")
    assert not page(home)


def no_table(folder: Path) -> None:
    (folder / "futures.parquet").unlink()


def other_table(folder: Path) -> None:
    pd.read_parquet(folder / "indexes.parquet").assign(close=1.0).to_parquet(folder / "indexes.parquet")


def gate_failed(folder: Path) -> None:
    path = folder / "indexes.manifest.json"
    path.write_text(path.read_text().replace('"2021": {"verdict": "PASS"}', '"2021": {"verdict": "FAIL"}', 1))


def price_not_there(folder: Path) -> None:
    rows = pd.read_parquet(folder / "futures.parquet")
    rows.assign(close=rows["close"].where(rows["trade_date"] != "2022-01-04")).to_parquet(folder / "futures.parquet", index=False)
    path = folder / "futures.manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "content_hashes": {"x": hash_file(folder / "futures.parquet")}}))


def year_not_there(folder: Path) -> None:
    path = folder / "futures.manifest.json"
    path.write_text(path.read_text().replace('"2020": {"verdict": "PASS"}, ', "", 1))


@pytest.mark.parametrize("change, why", [(no_table, "futures.parquet is missing"), (other_table, "is not the table its manifest describes"),
                                         (gate_failed, "the gates of indexes did not pass for 000300 2021"), (year_not_there, "the gates of futures did not pass for IC 2020"),
                                         (price_not_there, "no comparison with the indexes: no price of IC2512 on 2022-01-04")])
def test_the_description_uses_only_tables_whose_gates_passed(home: Path, capsys, change, why: str) -> None:
    searched(home, "EFFECTIVE")
    entry(home, lambda row: None)
    change(home / "data/u0/index_futures/v1")
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C33"])
    assert stopped.value.code == 3 and why in capsys.readouterr().err
    assert page(home) == {} and not list((home / "research").glob("*"))                  # and no half of it that the page would list


def test_a_run_that_breaks_off_while_it_is_written_leaves_nothing(home: Path, monkeypatch) -> None:
    searched(home, "EFFECTIVE")
    entry(home, lambda row: None)
    monkeypatch.setattr(publish.shutil, "copyfile", lambda *paths: (_ for _ in ()).throw(OSError("no space left")))
    with pytest.raises(OSError, match="no space left"):
        publish.main(["ALPHA_C33"])
    assert not list((home / "research").glob("*"))


PARTS = {name: {"estimate": at - 2.0, "low": at - 4.0, "high": at, "sessions": 1615, "standard_error": 1.0} for at, name in enumerate(publish.WITHOUT)}


NEWEST = publish.LESS_NEWEST + "ALPHA_C34, pp (decides nothing)"
EARLIER = {"ALPHA_C33": "EFFECTIVE", "ALPHA_C34": "EFFECTIVE", "ALPHA_C35 问题一": "THE MORNING IS WORSE", "ALPHA_C35 问题二": "none: see section 11"}


def hybrid(home: Path, change=lambda found: None, outcome: str = "EFFECTIVE") -> Path:
    """The hybrid as its runner leaves it: its own main book with its list, the first round's benchmark, and what each part added."""
    searched(home, "EFFECTIVE")
    first, window = TrialLedger().read("alpha_discovery")[-1]["metrics"], {"start": "2019-01-01", "end": "2025-08-29"}
    folder = home / "archives/hybrid/sealed/attempt1"
    (folder.parent / "lists").mkdir(parents=True)
    days = pd.to_datetime(["2019-01-03", "2022-01-04", "2025-08-28"])
    nav = priced(folder / "main_0_8", folder.parent / "lists/main_0.parquet", 3e7, 1.7, days)
    found = {**first, "net excess a year, pp": {"estimate": 7.0, "low": 2.0, "high": 12.0}, "folder": str(folder), "net values": {"main_0_8": nav},
             publish.CONTRIBUTIONS: {name: dict(one) for name, one in PARTS.items()}, publish.LESS_FIRST: {"estimate": 1.5, "low": -0.5, "high": 3.5},
             "limits of section 10": {"kept": True}, "earlier verdicts": dict(EARLIER), NEWEST: {"estimate": 0.8, "low": -1.2, "high": 2.8}}
    change(found)
    lists = {"main_0": hash_file(folder.parent / "lists/main_0.parquet")}
    TrialLedger().record_trials([TrialRecord("alpha_discovery", f"ALPHA_C37:hybrid:{kind}#1", "run", "c0ffee", "config", window, metrics, said, trials=0)
                                 for kind, metrics, said in (("books", {"folder": str(folder), "lists": lists}, "started"), ("verdict", found, outcome))])
    register = home.parent / "configs/register.json"
    asked = json.loads(register.read_text())
    asked["questions"][-1] |= {"status": "effective", "excess": {"point": 7.0, "low": 2.0, "high": 12.0}}
    register.write_text(json.dumps(asked))
    return folder.parent.parent


def after(out: Path, record_hash: str | None = None) -> Path:
    """What ``scripts/alpha_c37.py after`` leaves beside the sealed books, as far as the publishing program reads it."""
    entry = next(row for row in TrialLedger().read("alpha_discovery") if row["trial_id"].startswith("ALPHA_C37:hybrid:verdict"))
    path = out / "after.json"
    path.write_text(json.dumps({"decides": "nothing", "verdict": {"verdict": entry["verdict"], "record_hash": record_hash or entry["record_hash"], "git_hash": "c0ffee"},
                                publish.STEPS: steps(-0.5),
                                "five styles": {"share of the variance explained": 0.5}, "size": {"mean share of the book": {"small": 0.4}}, "indexes and futures": {}}))
    return path


def steps(correction: float | None, must: str | None = None) -> dict:
    """Section 12's part of after.json, as ``hybrid_after.with_correction`` writes it."""
    return {"correction of the net excess, pp a year": correction, "the gates": "as judged", "the conclusion must say": must, "main book": {}, "benchmark": {}}


def published(home: Path) -> Path:
    return home / "research/ALPHA_C37"


def test_the_hybrid_says_what_each_part_added_and_stands_beside_the_first_round(home: Path) -> None:
    hybrid(home)
    publish.main(["ALPHA_C37"])
    verdict = json.loads((published(home) / "verdict.json").read_text(encoding="utf-8"))
    assert list(verdict["contributions"]) == list(publish.WITHOUT) and verdict["contributions"]["no_own"] == {"point": 0.01, "ci95": [-0.01, 0.03]}
    assert verdict["less_first_round"] == {"point": 0.015, "ci95": [-0.005, 0.035]} and verdict["excess"] == {"point": 0.07, "ci95": [0.02, 0.12]}
    rows = page(home)
    strategy, control = rows["main_0_8"], rows["everyone_0_8"]
    assert (strategy["title"], strategy["trustClass"], strategy["standing"], control["standing"]) == ("混合模型？", "searched_validation", "effective", "control")
    assert strategy["validationStatus"] == "verified" and len(strategy["preregistration"]["criteria"]) == 16
    assert (published(home) / "against_indexes.json").is_file() and not (published(home) / publish.WHERE).exists()


def test_an_earlier_round_is_written_as_before(home: Path) -> None:
    second_round(home)
    publish.main(["ALPHA_C34"])
    verdict = json.loads((home / "research/ALPHA_C34/verdict.json").read_text(encoding="utf-8"))
    assert list(verdict) == ["experiment", "verdict", "said", "inconclusive", "ledger", "control", "window", "trust_class", "excess", "criteria"]


def no_part(found: dict) -> None:
    del found[publish.CONTRIBUTIONS]["no_flows"]


def no_condition(found: dict) -> None:
    found["gates"] = {name: gate for name, gate in found["gates"].items() if "worst fall" not in name}


@pytest.mark.parametrize("change, outcome, why", [(no_part, "EFFECTIVE", "no_flows"), (no_condition, "EFFECTIVE", "worst fall"),
                                                  (lambda found: None, "GOAL REACHED IN DEVELOPMENT", "its own figures give EFFECTIVE")])
def test_a_hybrid_entry_that_does_not_hold_together_is_not_shown(home: Path, capsys, change, outcome: str, why: str) -> None:
    hybrid(home, change, outcome)
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C37"])
    assert stopped.value.code == 3 and why in capsys.readouterr().err and not published(home).exists()


def test_a_hybrid_book_that_was_changed_is_not_shown(home: Path, capsys) -> None:
    out = hybrid(home)
    pd.DataFrame({"nav": [2e8, 3e8, 4e8]}, index=DAYS).to_parquet(out / "sealed/attempt1/main_0_8/nav.parquet")
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C37"])
    assert stopped.value.code == 3 and "net values or the list of main_0_8" in capsys.readouterr().err and not published(home).exists()


@pytest.mark.parametrize("closed", ["NOT RUN", "BLOCKED"])
def test_a_hybrid_that_was_closed_without_figures_has_nothing_to_show(home: Path, capsys, closed: str) -> None:
    window = {"start": "2019-01-01", "end": "2025-08-29"}
    TrialLedger().record_trials([TrialRecord("alpha_discovery", "ALPHA_C37:hybrid:verdict#1", "end", "c0ffee", "config", window, {"why": "a person decided"}, closed, trials=0)])
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C37"])
    assert stopped.value.code == 3 and f"the verdict is {closed}: there is no figure to show" in capsys.readouterr().err and not published(home).exists()


def test_where_the_gain_came_from_is_published_with_the_run_when_it_is_there(home: Path) -> None:
    source = after(hybrid(home))
    publish.main(["ALPHA_C37"])
    said = json.loads((published(home) / publish.WHERE).read_text(encoding="utf-8"))
    assert list(said) == ["decides", "verdict", "from", "five styles", "size", publish.STEPS] and said["from"]["sha256"] == hash_file(source)
    assert said[publish.STEPS] == {"correction of the net excess, pp a year": -0.5, "the gates": "as judged", "the conclusion must say": None}
    assert json.loads((published(home) / "manifest.json").read_text())["content_hashes"][publish.WHERE] == hash_file(published(home) / publish.WHERE)


def test_after_without_the_correction_for_the_price_steps_is_not_published(home: Path, capsys) -> None:
    path = after(hybrid(home))
    found = json.loads(path.read_text())
    del found[publish.STEPS]
    path.write_text(json.dumps(found))
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C37"])
    assert stopped.value.code == 3 and "price steps" in capsys.readouterr().err and not published(home).exists()


@pytest.mark.parametrize("correction, must, told", [
    (-3.0, "with this correction the verdict would be CANNOT TELL, which is worse than EFFECTIVE; the gates were not computed again", {"state": "checked", "correction": -3.0, "worse": "CANNOT TELL"}),
    (-9.0, "with this correction the verdict would be CLOSED (this configuration), which is worse than EFFECTIVE; the gates were not computed again",
     {"state": "checked", "correction": -9.0, "worse": "CLOSED (this configuration)"}),
    (0.4, None, {"state": "checked", "correction": 0.4, "worse": None}),
    (None, "no correction may be quoted: the main book held a stock on a day to which the formula does not apply; find out why first", {"state": "checked", "correction": None, "worse": None}),
    (-3.0, "something else", {"state": "unreadable"}), (None, None, {"state": "unreadable"}),
])
def test_the_model_page_is_told_the_correction_for_the_price_steps(home: Path, correction, must, told) -> None:
    path = after(hybrid(home))
    found = json.loads(path.read_text())
    found[publish.STEPS] = steps(correction, must)
    path.write_text(json.dumps(found))
    full_parts(path)
    publish.main(["ALPHA_C37"])
    assert result(home)["priceSteps"] == told


def test_while_after_has_not_run_the_check_of_the_price_steps_is_open(home: Path) -> None:
    hybrid(home)
    publish.main(["ALPHA_C37"])
    assert result(home)["priceSteps"] is None


def test_where_the_gain_came_from_can_be_added_later_and_only_that(home: Path, capsys) -> None:
    out = hybrid(home)
    with pytest.raises(SystemExit):
        publish.main(["ALPHA_C37", "--add-where-from"])
    assert "not published yet" in capsys.readouterr().err
    publish.main(["ALPHA_C37"])
    with pytest.raises(SystemExit):
        publish.main(["ALPHA_C37", "--add-where-from"])
    assert "run scripts/alpha_c37.py after first" in capsys.readouterr().err
    before = {path: path.read_bytes() for path in published(home).rglob("*") if path.is_file()}
    after(out)
    publish.main(["ALPHA_C37"])
    assert "already published" in capsys.readouterr().out and not (published(home) / publish.WHERE).exists()
    publish.main(["ALPHA_C37", "--add-where-from"])
    now = {path: path.read_bytes() for path in published(home).rglob("*") if path.is_file()}
    assert set(now) - set(before) == {published(home) / publish.WHERE}
    assert [path.name for path in before if now[path] != before[path]] == ["manifest.json"]
    assert page(home)["main_0_8"]["validationStatus"] == "verified"
    publish.main(["ALPHA_C37", "--add-where-from"])
    assert "is there already" in capsys.readouterr().out


def test_nothing_is_added_to_a_run_that_changed_or_from_another_verdict(home: Path, capsys) -> None:
    out = hybrid(home)
    publish.main(["ALPHA_C37"])
    after(out, "0" * 64)
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C37", "--add-where-from"])
    assert stopped.value.code == 3 and "after another verdict" in capsys.readouterr().err
    after(out)
    verdict = published(home) / "verdict.json"
    verdict.write_text(verdict.read_text(encoding="utf-8").replace("0.07", "0.17"), encoding="utf-8")
    with pytest.raises(SystemExit):
        publish.main(["ALPHA_C37", "--add-where-from"])
    assert "is not what was published: verdict.json" in capsys.readouterr().err and not (published(home) / publish.WHERE).exists()


def test_only_the_hybrid_says_where_its_gain_came_from(home: Path, capsys) -> None:
    with pytest.raises(SystemExit):
        publish.main(["ALPHA_C34", "--add-where-from"])
    assert "only ALPHA_C37" in capsys.readouterr().err


def result(home: Path):
    """What the model page is told, as the backtest page's own adapter reads the folder."""
    settings = ApiSettings(project_root=home.parent, runtime_root=home, cache_root=home / "cache", jobs_root=home / "jobs").ensure()
    return published_result(BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings)))


def full(out: Path) -> None:
    """after.json in the form of the program that writes it, every figure made up."""
    full_parts(after(out))


def full_parts(path: Path) -> None:
    found = json.loads(path.read_text())
    one = {"estimate": 1.0, "low": -1.0, "high": 3.0}
    found["five styles"] = {"left without the styles, pp a year": one, "share of the variance explained": 0.5,
                            "styles": {name: {"explains, pp a year": float(at), "slope": {"estimate": 0.2, "low": 0.1, "high": 0.3}} for at, name in enumerate(("small size", "low volatility", "low turnover", "reversal", "value"))}}
    found["size"] = {"parts, pp a year": {key: {"estimate": float(at), "low": at - 2.0, "high": at + 2.0} for at, key in enumerate(("chosen among the small third", "chosen among the middle third", "chosen among the large third",
                                                              "weights of the three thirds", "costs and all else"), 1)}, "mean share of the book": {"small": 0.5, "middle": 0.3, "large": 0.2}}
    path.write_text(json.dumps(found))


def test_a_run_published_while_the_server_runs_is_read_at_once_and_a_later_change_is_seen(home: Path) -> None:
    out = hybrid(home)
    settings = ApiSettings(project_root=home.parent, runtime_root=home, cache_root=home / "cache", jobs_root=home / "jobs").ensure()
    backtests = BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings))
    backtests.list()                                                                # the index is built before the run is published
    publish.main(["ALPHA_C37"])
    assert published_result(backtests)["state"] == "published" and published_result(backtests)["whereFrom"] is None
    full(out)
    publish.main(["ALPHA_C37", "--add-where-from"])
    assert published_result(backtests)["whereFrom"]["state"] == "published"
    verdict = published(home) / "verdict.json"
    verdict.write_text(verdict.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert published_result(backtests)["state"] == "unreadable"                     # although the index still calls it verified


def test_the_model_page_gets_the_result_only_from_the_published_run(home: Path) -> None:
    out = hybrid(home)
    assert result(home) is None
    full(out)
    publish.main(["ALPHA_C37"])
    said = result(home)
    assert (said["state"], said["verdict"], said["inconclusive"], said["trustClass"]) == ("published", "EFFECTIVE", False, "searched_validation")
    assert said["excess"] == {"point": 7.0, "low": 2.0, "high": 12.0} and len(said["conditions"]) == 16
    assert [part["id"] for part in said["contributions"]] == list(publish.WITHOUT) and said["contributions"][3] == {"id": "no_own", "point": 1.0, "low": -1.0, "high": 3.0}
    assert said["lessFirstRound"] == {"id": "first", "point": 1.5, "low": -0.5, "high": 3.5}
    assert said["measure"] and said["backtestId"] and said["sourcePath"] == "runtime/research/ALPHA_C37/verdict.json"
    gained = said["whereFrom"]
    assert (gained["state"], gained["explained"], gained["shares"]["small"], [style["explains"] for style in gained["styles"]]) == ("published", 0.5, 0.5, [0.0, 1.0, 2.0, 3.0, 4.0])
    assert [(part["id"], part["point"], part["low"]) for part in gained["size"]] == [("small", 1, -1), ("middle", 2, 0), ("large", 3, 1), ("weights", 4, 2), ("rest", 5, 3)]
    assert gained["left"] == {"id": "left", "point": 1.0, "low": -1.0, "high": 3.0} and list(gained["shares"].values()) == [0.5, 0.3, 0.2]
    assert [text for text in [said["measure"], *said["standingReasons"]] if CHINESE.search(translate(text))] == []


def test_without_after_the_result_says_nothing_about_where_the_gain_came_from(home: Path) -> None:
    hybrid(home)
    publish.main(["ALPHA_C37"])
    assert result(home)["whereFrom"] is None


@pytest.mark.parametrize("name", ["verdict.json", "main_0_8/backtest/nav.csv", "where_from.json"])
def test_a_changed_file_gives_no_figure(home: Path, name: str) -> None:
    full(hybrid(home))
    publish.main(["ALPHA_C37"])
    path = published(home) / name
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    # The backtest page's rule: one changed file, and none of the run's figures counts.
    assert result(home) == {"state": "unreadable", "sourcePath": "runtime/research/ALPHA_C37"}


def test_a_file_that_the_manifest_does_not_name_is_not_read(home: Path) -> None:
    hybrid(home)
    publish.main(["ALPHA_C37"])
    (published(home) / publish.WHERE).write_text("{}", encoding="utf-8")            # written, and the program was killed before it sealed
    said = result(home)
    assert said["state"] == "published" and said["whereFrom"] == {"state": "unreadable", "sourcePath": "runtime/research/ALPHA_C37/where_from.json"}


def test_a_verdict_without_a_contribution_gives_no_figure(home: Path) -> None:
    hybrid(home)
    publish.main(["ALPHA_C37"])
    verdict = json.loads((published(home) / "verdict.json").read_text(encoding="utf-8"))
    del verdict["contributions"]["no_nets"]
    publish.write(published(home) / "verdict.json", verdict)
    publish.seal(published(home), "ALPHA_C37", verdict["window"])                  # the checksums hold and the file does not
    assert result(home) == {"state": "unreadable", "sourcePath": "runtime/research/ALPHA_C37"}


@pytest.mark.parametrize("missed, growth, said", [(1, False, "不能进入下一步的反向检验"), (1, True, "不能进入下一步的反向检验"), (0, False, "按事先登记的规则定")])
def test_the_sentence_of_an_effective_result_follows_the_conditions_it_missed(home: Path, missed: int, growth: bool, said: str) -> None:
    def change(found: dict) -> None:
        found["gates"] = {name: {**gate, "pass": at >= missed} for at, (name, gate) in enumerate(found["gates"].items())}
        found["difference of yearly growth, pp"] = 12.0 if growth else 6.5

    hybrid(home, change)
    publish.main(["ALPHA_C37"])
    row = page(home)["main_0_8"]
    assert row["standing"] == "effective" and said in row["standingReasons"][0] and "不能投入资金" in row["standingReasons"][0]
    assert ("按事先登记的规则定" in row["standingReasons"][0]) == (missed == 0)
    assert not CHINESE.search(translate(row["standingReasons"][0]))


@pytest.mark.parametrize("change, why", [
    ({"excess": None}, "says excess None"), ({"excess": {"point": 10.27, "low": 4.1, "high": 16.42}}, "says excess"), ({"excess": {"point": 7.0, "low": 2.0}}, "says excess"),
    ({"excess": {"point": 7.01, "low": 2.0, "high": 12.0}}, "says excess"), ({"comparison": None}, "says comparison None"), ({"comparison": "别的组合"}, "says comparison"),
])
def test_the_register_must_carry_the_figures_the_start_page_draws(home: Path, capsys, change: dict, why: str) -> None:
    hybrid(home)
    register = home.parent / "configs/register.json"
    asked = json.loads(register.read_text())
    asked["questions"][-1] |= change
    register.write_text(json.dumps(asked))
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C37"])
    assert stopped.value.code == 3 and why in capsys.readouterr().err and not published(home).exists()


def test_the_register_may_round_to_two_decimals_of_a_point(home: Path) -> None:
    def change(found: dict) -> None:
        found["net excess a year, pp"] = {"estimate": 7.004, "low": 1.996, "high": 12.0049}

    hybrid(home, change)
    publish.main(["ALPHA_C37"])
    assert published(home).exists()


def test_the_model_page_is_told_both_books_the_gap_and_what_section_10_and_7_ask(home: Path) -> None:
    def change(found: dict) -> None:
        found["limits of section 10"] = {"kept": False, "machine, GiB": 50.0}
    hybrid(home, change)
    publish.main(["ALPHA_C37"])
    said, rows = result(home), page(home)
    assert said["limitsKept"] is False and said["earlier"] == [{"title": "因子研究第一轮", "said": "EFFECTIVE"}, {"title": "因子研究第二轮", "said": "EFFECTIVE"},
                                                             {"title": "上午成交的检验", "said": "THE MORNING IS WORSE"}, {"title": "按上午重新训练", "said": "not run by the rule"}]
    assert said["lessNewestRound"] == {"id": "newest", "point": 0.8, "low": -1.2, "high": 2.8}
    assert said["growthGap"] == 6.5 and said["goal"]["passed"] is False
    assert said["model"] == {"growth": rows["main_0_8"]["annualReturn"], "fall": rows["main_0_8"]["maxDrawdown"]}
    assert said["comparison"] == {"growth": rows["everyone_0_8"]["annualReturn"], "fall": rows["everyone_0_8"]["maxDrawdown"]}
    assert said["model"] != said["comparison"] and said["worstYear"]["passed"] is True
    assert "ALPHA_C" not in json.dumps({key: said[key] for key in ("earlier", "limitsKept", "lessNewestRound")}, ensure_ascii=False)


def sources(home: Path, slopes: dict[str, tuple[float, float]], explains: dict[str, float], left: tuple[float, float, float], excess_low: float = 2.0) -> str | None:
    """The main source the page is told, for made-up parts."""
    def change(found: dict) -> None:
        found["net excess a year, pp"] = {"estimate": 7.0, "low": excess_low, "high": 12.0}

    path = after(hybrid(home, change))
    register = home.parent / "configs/register.json"
    asked = json.loads(register.read_text())
    asked["questions"][-1]["excess"]["low"] = excess_low
    if excess_low <= 0:
        asked["questions"][-1]["status"] = "inconclusive"
    register.write_text(json.dumps(asked))
    full_parts(path)
    found = json.loads(path.read_text())
    styles = found["five styles"]
    styles["left without the styles, pp a year"] = dict(zip(("estimate", "low", "high"), left))
    for name, one in styles["styles"].items():
        one["explains, pp a year"] = explains.get(name, 0.0)
        one["slope"] = {"estimate": sum(slopes.get(name, (-1, 1))) / 2, "low": slopes.get(name, (-1, 1))[0], "high": slopes.get(name, (-1, 1))[1]}
    path.write_text(json.dumps(found))
    publish.main(["ALPHA_C37"])
    return result(home)["whereFrom"]["main"]


@pytest.mark.parametrize("slopes, explains, left, main", [
    ({"small size": (0.1, 0.3)}, {"small size": 4.0}, (2.0, -1.0, 5.0), "small size"),      # half of the gain or more, and its slope is not zero
    ({"small size": (-0.1, 0.3)}, {"small size": 4.0}, (2.0, -1.0, 5.0), None),             # the slope's interval holds zero
    ({"small size": (0.1, 0.3)}, {"small size": 3.4}, (2.0, 0.5, 5.0), None),               # less than half
    ({}, {"small size": 1.0}, (6.0, 2.0, 10.0), "rest"),
    ({}, {"small size": 1.0}, (6.0, -2.0, 14.0), None),
])
def test_the_main_source_is_named_only_where_the_record_supports_it(home: Path, slopes, explains, left, main) -> None:
    assert sources(home, slopes, explains, left) == main


def test_a_changed_file_is_looked_for_once_not_on_every_request(home: Path, monkeypatch) -> None:
    hybrid(home)
    publish.main(["ALPHA_C37"])
    settings = ApiSettings(project_root=home.parent, runtime_root=home, cache_root=home / "cache", jobs_root=home / "jobs").ensure()
    backtests = BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings))
    verdict = published(home) / "verdict.json"
    verdict.write_text(verdict.read_text(encoding="utf-8") + " ", encoding="utf-8")
    walks, scan = [], backtests.indexer.scan

    def counted(*, force: bool = False, **more):
        walks.append(force)
        return scan(force=force, **more)

    monkeypatch.setattr(backtests.indexer, "scan", counted)
    assert [published_result(backtests)["state"] for _ in range(3)] == ["unreadable"] * 3 and walks.count(True) == 1


def test_a_manifest_left_half_written_by_a_stopped_program_stands_in_no_one_s_way(home: Path) -> None:
    out = hybrid(home)
    publish.main(["ALPHA_C37"])
    (published(home) / ".manifest.tmp").write_text('{"half', encoding="utf-8")       # the program was killed while it sealed again
    full(out)
    publish.main(["ALPHA_C37", "--add-where-from"])
    assert not (published(home) / ".manifest.tmp").exists() and result(home)["whereFrom"]["state"] == "published"


@pytest.mark.parametrize("break_it, field", [
    (lambda found: found["net excess a year, pp"].update(estimate=None), "net excess a year, pp: estimate"),
    (lambda found: found["net excess a year, pp"].pop("high"), "net excess a year, pp: high"),
    (lambda found: found.update({"difference of yearly growth, pp": None}), "difference of yearly growth, pp"),
    (lambda found: found.pop("difference of yearly growth, pp"), "difference of yearly growth, pp"),
    (lambda found: found.pop("limits of section 10"), "limits of section 10: kept"),
    (lambda found: found["limits of section 10"].pop("kept"), "limits of section 10: kept"),
    (lambda found: found[NEWEST].update(low=None), NEWEST + ": low"),
    (lambda found: found.pop(NEWEST), "0 entries"),
    (lambda found: found.pop(publish.CONTRIBUTIONS), "no_company: estimate"),
    (lambda found: found[publish.CONTRIBUTIONS]["no_nets"].update(estimate=float("nan")), "no_nets: estimate"),
    (lambda found: found[publish.LESS_FIRST].update(high=None), publish.LESS_FIRST + ": high"),
], ids=["excess-null", "excess-missing", "gap-null", "gap-missing", "limits-missing", "kept-missing", "newest-null", "newest-missing", "parts-missing", "part-nan", "first-round-null"])
def test_a_figure_the_page_needs_and_has_not_is_refused_and_nothing_is_written(home: Path, capsys, break_it, field: str) -> None:
    hybrid(home, break_it)
    with pytest.raises(SystemExit) as stopped:
        publish.main(["ALPHA_C37"])
    said = capsys.readouterr().err
    assert stopped.value.code == 3 and said.startswith("refused: ") and field in said
    assert not published(home).exists() and not list((home / "research").glob(".new_*"))


def test_a_limit_nobody_could_tell_is_published_as_not_known(home: Path) -> None:
    hybrid(home, lambda found: found["limits of section 10"].update(kept=None))
    publish.main(["ALPHA_C37"])
    assert result(home)["limitsKept"] is None


@pytest.mark.parametrize("explains, left, slopes, told", [
    # two parts reach half: neither is "most of it"
    ({"small size": 6.0, "reversal": -3.0}, (5.0, 1.0, 9.0), {"small size": (0.1, 0.3)}, (None, False)),
    # exactly half is not most
    ({"small size": 3.5}, (1.0, 0.5, 2.0), {"small size": (0.1, 0.3)}, (None, False)),
    # the book leaned against a style that lost: the gain is from the opposite side
    ({"small size": 5.0}, (1.0, -1.0, 3.0), {"small size": (-0.3, -0.1)}, ("small size", True)),
])
def test_the_main_source_is_more_than_half_and_alone_and_names_the_side(home: Path, explains, left, slopes, told) -> None:
    assert (sources(home, slopes, explains, left), result(home)["whereFrom"]["against"]) == told


def test_the_goal_is_all_sixteen_conditions_and_the_worst_year_has_its_figure(home: Path) -> None:
    hybrid(home)
    publish.main(["ALPHA_C37"])
    said = result(home)
    ids = [item["id"] for item in said["conditions"]]
    assert len(ids) == 16 and {"lower_end_95_above_0", "growth_10_above"} <= set(ids)
    verdict = json.loads((published(home) / "verdict.json").read_text(encoding="utf-8"))
    assert said["worstYear"] == {"value": round(verdict["criteria"]["worst_fall"]["value"], 4), "passed": verdict["criteria"]["worst_fall"]["pass"]}


@pytest.mark.parametrize("first, one, two", [
    ("EFFECTIVE", "THE MORNING IS WORSE", "not run by the rule"), ("EFFECTIVE", "THE MORNING IS BETTER", "no verdict"), ("EFFECTIVE", "CANNOT TELL", "no verdict"),
    ("CLOSED (this configuration)", "CANNOT TELL", "not run by the rule"), ("CLOSED (this configuration)", "THE MORNING IS BETTER", "no verdict"),
    ("GOAL REACHED IN DEVELOPMENT", "THE MORNING IS BETTER", "not run by the rule"), ("EFFECTIVE", "none: see section 11", "no verdict"),
])
def test_an_earlier_test_without_a_verdict_is_told_apart_from_one_the_rule_left_out(home: Path, first: str, one: str, two: str) -> None:
    said = {"ALPHA_C33": first, "ALPHA_C34": "none: see section 11", "ALPHA_C35 问题一": one, "ALPHA_C35 问题二": "none: see section 11", "ALPHA_C99": "A NEW WORD"}
    hybrid(home, lambda found: found.update({"earlier verdicts": said}))
    publish.main(["ALPHA_C37"])
    rows = {row["title"]: row["said"] for row in result(home)["earlier"]}
    assert rows["按上午重新训练"] == two and rows["因子研究第一轮"] == first and rows["ALPHA_C99"] == "A NEW WORD"
    assert rows["上午成交的检验"] == (one if not one.startswith("none") else "no verdict")


def test_where_from_of_another_verdict_gives_no_figure(home: Path) -> None:
    full(hybrid(home))
    publish.main(["ALPHA_C37"])
    path = published(home) / publish.WHERE
    gained = json.loads(path.read_text(encoding="utf-8"))
    gained["verdict"]["record_hash"] = "0" * 64
    path.write_text(json.dumps(gained), encoding="utf-8")
    publish.seal(published(home), "ALPHA_C37", ["2019-01-01", "2025-08-29"])          # sealed again: only the record hash is wrong
    said = result(home)
    assert said["whereFrom"]["state"] == "unreadable" and said["priceSteps"] == {"state": "unreadable"}


def test_who_asks_while_the_files_are_walked_waits_and_a_walk_that_failed_is_tried_again(home: Path, monkeypatch) -> None:
    out = hybrid(home)
    settings = ApiSettings(project_root=home.parent, runtime_root=home, cache_root=home / "cache", jobs_root=home / "jobs").ensure()
    backtests = BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings))
    backtests.list()
    publish.main(["ALPHA_C37"])
    scan, started, release = backtests.indexer.scan, threading.Event(), threading.Event()

    def failing(*, force: bool = False, **more):
        if force:
            raise OSError("the walk failed")
        return scan(force=force, **more)

    monkeypatch.setattr(backtests.indexer, "scan", failing)
    with pytest.raises(OSError):
        published_result(backtests)

    def slow(*, force: bool = False, **more):
        if force:
            started.set()
            release.wait(30)
        return scan(force=force, **more)

    monkeypatch.setattr(backtests.indexer, "scan", slow)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(published_result, backtests)
        assert started.wait(30)                               # the failed walk did not count: the files are walked again
        second = pool.submit(published_result, backtests)
        assert not second.done()
        release.set()
        assert [first.result(60)["state"], second.result(60)["state"]] == ["published", "published"]


@pytest.mark.parametrize("name, item, said", [
    ("growth_10_above", {"pass": False, "value": -3.54}, "扣除成本后比对照低 3.54 个百分点；这个差没有算区间"),
    ("growth_10_above", {"pass": False, "value": 3.54}, "扣除成本后比对照高 3.54 个百分点；这个差没有算区间"),
    ("above_at_15_bps", {"pass": False, "value": -0.22}, "比对照低 0.22 个百分点"),
    ("holding", {"pass": True, "value": 16.72}, "平均约持有 33 个交易日；登记的算法，1 ÷ 日换手，得 16.72"),
    ("capacity", {"pass": True, "value": 122.48}, "约 1.22 亿元"),
    ("capacity", {"pass": False, "value": 12.5}, "约 1,250 万元"),
])
def test_a_condition_says_its_sign_its_holding_and_one_unit_of_money(name: str, item: dict, said: str) -> None:
    found = _criterion(name, item)["measured"]
    assert found == said.replace("-", "−") and not CHINESE.search(translate(found))


def test_the_names_of_the_studies_are_read_in_english_too(home: Path) -> None:
    hybrid(home)
    publish.main(["ALPHA_C37"])
    said = json.loads(translate_json(json.dumps({"earlier": result(home)["earlier"]}).encode()))
    assert [row["title"] for row in said["earlier"]] == ["Factor study, round one", "Factor study, round two", "The test of trading in the morning", "Retrained on morning trading"]


def test_a_withdrawn_run_gives_the_model_page_no_figure(home: Path) -> None:
    hybrid(home)
    publish.main(["ALPHA_C37"])
    settings = ApiSettings(project_root=home.parent, runtime_root=home, cache_root=home / "cache", jobs_root=home / "jobs").ensure()
    backtests = BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings))
    assert published_result(backtests)["state"] == "published"
    listed = backtests.list
    backtests.list = lambda: [{**row, "standing": "withdrawn"} for row in listed()]          # every check of the files still holds
    assert published_result(backtests) == {"state": "unreadable", "sourcePath": "runtime/research/ALPHA_C37"}
