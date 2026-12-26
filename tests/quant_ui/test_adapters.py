from __future__ import annotations

import hashlib
import json

import pandas as pd

from services.quant_api.adapters.risk import venue_rules
from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.adapters.utils import minus
from services.quant_api.services.container import ServiceContainer


def test_backtest_adapter_maps_trade_and_missing_fields(quant_ui_settings) -> None:
    services = ServiceContainer.create(quant_ui_settings)
    backtests = services.backtests.list()
    assert len(backtests) == 1
    backtest_id = backtests[0]["id"]

    trades = services.backtests.trades(backtest_id, page=1, page_size=10)["items"]
    assert [item["action"] for item in trades] == ["BUY", "SELL"]
    assert trades[0]["quantity"] == 100
    assert trades[0]["amount"] == 1008
    assert trades[0]["positionAfter"] == 100
    assert trades[0]["cost"] is None  # not recorded by this blotter, so not zero
    assert trades[1]["pnl"] == 76
    assert trades[1]["name"] == "平安银行"


def test_a_missing_price_or_a_refused_order_is_never_a_trade_at_zero(quant_ui_settings) -> None:
    blotter = quant_ui_settings.runtime_root / "reports/v8/deep/fixture_run/short_5d/backtest/trades.csv"
    blotter.write_text(
        "trade_date,client_order_id,status,filled_quantity,avg_price,last_message,symbol,side,quantity,reference_price,commission,slippage\n"
        "2026-01-02,b1,filled,100,10.0,filled,000001.SZ,buy,100,10.0,5.0,1.5\n"
        "2026-01-02,b2,rejected,0,,limit_up_no_buy,600519.SH,buy,100,,,\n"
        "2026-01-05,b3,rejected,0,,limit_up_no_buy,600519.SH,buy,100,,,\n",
        encoding="utf-8",
    )
    services = ServiceContainer.create(quant_ui_settings)
    page = services.backtests.trades(services.backtests.list()[0]["id"])
    filled, refused, _ = page["items"]
    assert (filled["amount"], filled["cost"], filled["positionAfter"]) == (1000, 6.5, 100)
    assert refused["price"] is None and refused["amount"] is None and refused["positionAfter"] is None
    assert refused["reason"] == "limit_up_no_buy"
    # Outcomes cover the whole blotter, not the page on screen.
    assert services.backtests.trades(services.backtests.list()[0]["id"], page_size=1)["outcomes"] == [
        {"status": "rejected", "reason": "limit_up_no_buy", "count": 2},
        {"status": "filled", "reason": None, "count": 1},
    ]


def test_partial_fills_count_and_two_sells_on_one_day_keep_their_own_result(quant_ui_settings) -> None:
    directory = quant_ui_settings.runtime_root / "reports/v8/deep/fixture_run/short_5d/backtest"
    (directory / "trades.csv").write_text(
        "trade_date,client_order_id,status,filled_quantity,avg_price,last_message,symbol,side,quantity,reference_price\n"
        "2026-01-02,b1,filled,1000,10.0,filled,000001.SZ,buy,1000,10.0\n"
        "2026-01-05,s1,partial,400,11.0,partial,000001.SZ,sell,600,11.0\n"
        "2026-01-05,s2,filled,600,12.0,filled,000001.SZ,sell,600,12.0\n",
        encoding="utf-8",
    )
    (directory / "realized_trades.csv").write_text(
        "symbol,sell_date,net_pnl\n000001.SZ,2026-01-05,390\n000001.SZ,2026-01-05,1190\n", encoding="utf-8")
    services = ServiceContainer.create(quant_ui_settings)
    orders = services.backtests.trades(services.backtests.list()[0]["id"])["items"]
    assert [item["positionAfter"] for item in orders] == [1000, 600, 0]
    assert [item["pnl"] for item in orders] == [None, 390, 1190]


def test_a_backtest_an_audit_voided_or_whose_hash_is_wrong_is_not_listed(quant_ui_settings) -> None:
    for name in ("_VOID_lookahead/run", "changed_after_the_run"):
        directory = quant_ui_settings.runtime_root / "reports" / name
        directory.mkdir(parents=True)
        (directory / "nav.csv").write_text("trade_date,nav\n2026-01-02,1\n", encoding="utf-8")
        (directory / "summary.json").write_text('{"window": "2024-01-01..2024-12-31"}', encoding="utf-8")
    (directory / "manifest.json").write_text(json.dumps({"content_hashes": {"summary.json": "0" * 64}}), encoding="utf-8")
    names = {item["name"] for item in ServiceContainer.create(quant_ui_settings).backtests.list()}
    assert names == {"v8/deep/fixture_run/short_5d"}


def test_securities_are_found_by_code_or_name_with_delisted_names_last(quant_ui_settings) -> None:
    services = ServiceContainer.create(quant_ui_settings)
    assert [row["symbol"] for row in services.securities.search("贵州茅台", 5)] == ["600519.SH"]
    assert [row["symbol"] for row in services.securities.search("0000", 5)] == ["000001.SZ", "000003.SZ"]
    assert services.securities.name("999999.SZ") is None


def _closing(runtime, day: str, names: dict[str, str]) -> None:
    folder = runtime / "data/u0/eod_snapshots/published" / day
    folder.mkdir(parents=True)
    pd.DataFrame({"symbol": list(names), "security_name": list(names.values())}).to_parquet(folder / "security_evidence.parquet")
    digest = hashlib.sha256((folder / "security_evidence.parquet").read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"files": {"security_evidence.parquet": {"sha256": digest}}}))


def test_names_and_new_stocks_come_from_the_closing_snapshots(quant_ui_settings) -> None:
    """The security master is months old: stocks have been listed and renamed since, and it holds the shortened names of the day it was made."""
    runtime, directory = quant_ui_settings.runtime_root, SecurityDirectory(quant_ui_settings)
    assert directory.name("600519.SH") == "贵州茅台" and directory.name("301660.SZ") is None
    _closing(runtime, "2026-12-24", {"600519.SH": "贵州茅台", "000001.SZ": "平安银行", "301660.SZ": "粤芯半导体-U", "920002.BJ": "XD万达轴"})
    _closing(runtime, "2026-12-25", {"600519.SH": "XD贵州茅", "000001.SZ": "平 安 控 股", "301660.SZ": "粤芯半导体－Ｕ", "nonsense": "空"})
    assert {symbol: directory.name(symbol) for symbol in ("600519.SH", "000001.SZ", "000003.SZ", "301660.SZ", "920002.BJ", "nonsense")} == {
        "600519.SH": "贵州茅台", "000001.SZ": "平安控股", "000003.SZ": "PT金田Ａ", "301660.SZ": "粤芯半导体-U", "920002.BJ": "XD万达轴", "nonsense": None}
    assert directory.listings()["301660.SZ"] == {"board": "ChiNext", "listed": None}
    found = lambda needle: [(row["symbol"], row["status"], row["former"]) for row in directory.search(needle, 5)]  # noqa: E731
    assert found("平安") == [("000001.SZ", "listed", None)] and found("平安银行") == [("000001.SZ", "listed", "平安银行")]
    assert found("金田a") == [("000003.SZ", "delisted", None)] and found("半导体-u") == [("301660.SZ", "listed", None)]
    assert found("SZ") == [("000001.SZ", "listed", None), ("301660.SZ", "listed", None), ("000003.SZ", "delisted", None)]
    # the name of an ex-date or of the first day is no earlier name
    path = runtime / "data/u0/security_master.parquet"
    pd.read_parquet(path).assign(name=["XD平安控", "PT金田Ａ", "N贵州"]).to_parquet(path)
    assert found("XD") == [("920002.BJ", "listed", None)] and found("N贵州") == [] and found("平安控") == [("000001.SZ", "listed", None)]
    # the list itself was made again
    pd.read_parquet(path).assign(name=["平安银行", "PT金田Ａ", "茅台酒"]).to_parquet(path)
    assert found("茅台酒") == [("600519.SH", "listed", "茅台酒")]
    # a stock that has left the exchange since the master was made
    gone = runtime / "data/u0/pit/delisting_fresh/delisting_intervals.parquet"
    gone.parent.mkdir(parents=True)
    pd.DataFrame({"symbol": ["000001.SZ", "600519.SH"], "status": ["delisted"] * 2, "effective_start": ["2026-09-01", "2999-01-01"]}).to_parquet(gone)
    assert found("000001") == [("000001.SZ", "delisted", None)] and found("600519") == [("600519.SH", "listed", None)]
    assert directory.delisted_since("000001.SZ") == "2026-09-01"
    # a table that is not the one its manifest names says nothing
    (runtime / "data/u0/eod_snapshots/published/2026-12-25/security_evidence.parquet").write_bytes(b"another")
    (runtime / "data/u0/eod_snapshots/published/2026-12-25/manifest.json").write_text(json.dumps({"files": {"security_evidence.parquet": {"sha256": "0" * 64}}, "changed": True}))
    assert directory.name("000001.SZ") == "平安银行" and found("平安控") == []


def test_models_carry_their_training_record(quant_ui_settings) -> None:
    services = ServiceContainer.create(quant_ui_settings)
    models = {model["modelType"]: services.models.detail(model["id"]) for model in services.models.list()}
    assert set(models) == {"ft_transformer", "ppo_policy", "do_t_model_bundle"}

    deep = models["ft_transformer"]
    assert deep["name"] == "v8/deep/fixture_run/short_5d"
    assert deep["trainingCurve"][0]["validationLoss"] == 0.2
    assert next(item for item in deep["metrics"] if item["key"] == "max_drawdown")["value"] == -0.07
    assert any(item["path"].endswith("ft_transformer.pt") and item["sizeBytes"] > 0 for item in deep["files"])


def test_a_negative_figure_gets_a_minus_sign_and_a_date_or_a_name_keeps_its_hyphens() -> None:
    assert minus("年化超额 -3.20%，区间 -6.9 到 +1.2，要求(-0.5)") == "年化超额 −3.20%，区间 −6.9 到 +1.2，要求(−0.5)"
    for text in ("2026-12-25 至 2026-12-26", "T-1 收盘", "PCG64-01", "列 a-b 不存在"):
        assert minus(text) == text


def test_empty_runtime_adapters_degrade_gracefully(empty_quant_ui_settings) -> None:
    services = ServiceContainer.create(empty_quant_ui_settings)
    assert services.backtests.list() == []
    assert services.models.list() == []


def test_a_research_event_table_is_not_a_backtest_and_its_rows_are_not_trades(quant_ui_settings) -> None:
    directory = quant_ui_settings.runtime_root / "reports" / "research_event_fixture"
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text(json.dumps({"window": "2026-01-01..2026-01-02"}), encoding="utf-8")
    (directory / "trades.csv").write_text("trade_date,symbol,weight,executed,uplift\n2026-01-02,000001.SZ,0.02,false,0.0\n", encoding="utf-8")

    services = ServiceContainer.create(quant_ui_settings)
    assert "research_event_fixture" not in {item["name"] for item in services.backtests.list()}

    (directory / "nav.csv").write_text("trade_date,nav\n2026-01-01,100\n2026-01-02,101\n", encoding="utf-8")
    services = ServiceContainer.create(quant_ui_settings)
    run = next(item for item in services.backtests.list() if item["name"] == "research_event_fixture")
    assert (run["startDate"], run["endDate"]) == ("2026-01-01", "2026-01-02")
    assert run["capabilities"] == {"equity": True, "trades": False}
    trades = services.backtests.trades(run["id"])
    assert trades["items"] == [] and trades["outcomes"] == []
    assert trades["issues"][0]["code"] == "unsupported_trade_schema"


def test_risk_rules_are_the_limits_the_paper_venue_enforces() -> None:
    """Round-29 R8: the UI used to show V6RiskLimits/KillSwitchLimits (5% / 15% /
    3%), config no order path reads, while the venue enforced its own RiskLimits."""
    from quantagent.paper.broker import BrokerConfig
    from quantagent.paper.risk import RiskLimits

    rules = {item["id"]: item for item in venue_rules()}
    enforced = RiskLimits()

    assert rules["max_single_name_weight"]["threshold"] == enforced.max_single_name_weight
    assert rules["max_drawdown"]["threshold"] == enforced.max_drawdown
    assert rules["max_daily_loss"]["threshold"] == enforced.max_daily_loss_fraction
    # It halts buys for one session; the page used to claim a manual unlock.
    assert "下一个交易日恢复" in rules["max_daily_loss"]["description"]
    # The venue refuses every buy of an ST stock; "restricted" was too weak a word.
    assert BrokerConfig().allow_st_buy is False and "不买 ST" in rules["t_plus_one_and_price_limits"]["description"]


def test_runtime_cleanup_does_not_mark_new_qa_captures_as_stale(quant_ui_settings) -> None:
    cleanup_dir = quant_ui_settings.runtime_root / "reports" / "quant_ui" / "cleanup"
    cleanup_dir.mkdir(parents=True)
    (cleanup_dir / "cleanup_20260620T000000Z.json").write_text("{}", encoding="utf-8")
    qa_dir = quant_ui_settings.runtime_root / "reports" / "quant_ui" / "qa"
    qa_dir.mkdir(parents=True)
    (qa_dir / "current-model-lab.png").write_bytes(b"current")

    services = ServiceContainer.create(quant_ui_settings)
    categories = {item["category"] for item in services.cleanup.analyze()["candidates"]}

    assert "stale_ui_captures" not in categories
