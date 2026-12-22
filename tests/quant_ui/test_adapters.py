from __future__ import annotations

import json

from services.quant_api.adapters.models import _metric_group
from services.quant_api.adapters.risk import venue_rules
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


def test_securities_are_found_by_code_or_name_with_delisted_names_last(quant_ui_settings) -> None:
    services = ServiceContainer.create(quant_ui_settings)
    assert [row["symbol"] for row in services.securities.search("贵州茅台", 5)] == ["600519.SH"]
    assert [row["symbol"] for row in services.securities.search("0000", 5)] == ["000001.SZ", "000003.SZ"]
    assert services.securities.name("999999.SZ") is None


def test_factor_explanation_and_empty_independent_trades(quant_ui_settings) -> None:
    services = ServiceContainer.create(quant_ui_settings)
    factor = services.factors.get("alpha001")
    assert factor is not None
    assert factor["sourceKind"] in {"registry", "alpha181"}
    assert factor["formula"]
    assert services.factors.explanation("alpha001")["factor"]["name"] == "alpha001"
    assert services.factors.backtest("alpha001")["ic"] == 0.02
    assert services.factors.backtest("alpha001")["trades"] == []


def test_model_and_do_t_adapters(quant_ui_settings) -> None:
    services = ServiceContainer.create(quant_ui_settings)

    models = services.models.list()
    assert {model["modelFamily"] for model in models} >= {
        "deep_alpha",
        "reinforcement_learning",
        "intraday_t_plus_one",
    }
    model = next(item for item in models if item["modelFamily"] == "deep_alpha")
    assert services.models.training_metrics(model["id"])[0]["validationLoss"] == 0.2
    assert services.models.predictions(model["id"], symbol="000001.SZ")
    model_observability = services.models.observability(model["id"])
    assert any(item["name"] == "metrics.json" for item in model_observability["evaluations"])
    assert any(item["key"] == "total_return" for item in model_observability["metrics"])
    assert any(item["name"] == "ft_transformer.pt" for item in model_observability["artifacts"])
    assert model_observability["checkpoint"]["sizeBytes"] > 0

    rl_model = next(item for item in models if item["modelFamily"] == "reinforcement_learning")
    rl_observability = services.models.observability(rl_model["id"])
    assert rl_observability["availability"]["predictions"] is True
    assert services.models.predictions(rl_model["id"])[0]["symbol"] == "000001.SZ"

    source = next(item for item in services.do_t.list_sources() if item["name"] == "intraday_dot_factor_combo_fixture")
    analysis = services.do_t.analyze(source["id"], "000001.SZ")
    assert analysis["summary"]["pairCount"] == 1
    assert analysis["pairs"][0]["quantity"] == 100
    assert analysis["pairs"][0]["buyPrice"] == 10.5


def test_empty_runtime_adapters_degrade_gracefully(empty_quant_ui_settings) -> None:
    services = ServiceContainer.create(empty_quant_ui_settings)
    assert services.backtests.list() == []
    assert services.models.list() == []
    assert services.do_t.list_sources() == []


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
    from quantagent.paper.risk import RiskLimits

    rules = {item["id"]: item for item in venue_rules()}
    enforced = RiskLimits()

    assert rules["max_single_name_weight"]["threshold"] == enforced.max_single_name_weight
    assert rules["max_drawdown"]["threshold"] == enforced.max_drawdown
    assert rules["max_daily_loss"]["threshold"] == enforced.max_daily_loss_fraction
    assert rules["max_daily_loss"]["unit"] == "fraction_of_session_opening_equity"
    assert all(rule["codeLocation"].startswith("src/quantagent/paper/") for rule in rules.values())


def test_runtime_cleanup_requires_confirmation_and_writes_audit(quant_ui_settings) -> None:
    runtime = quant_ui_settings.runtime_root
    registry = runtime / "models" / "v7_alpha" / "registry"
    registry.mkdir(parents=True)
    external_test_output = quant_ui_settings.project_root.parent / "pytest-model-output"
    (registry / "test_model.json").write_text(
        json.dumps({
            "model_version": "test_model",
            "metadata": {"output_dir": str(external_test_output)},
        }),
        encoding="utf-8",
    )
    smoke = runtime / "reports" / "fixture_smoke"
    smoke.mkdir(parents=True)
    (smoke / "result.json").write_text("{}", encoding="utf-8")

    services = ServiceContainer.create(quant_ui_settings)
    analysis = services.cleanup.analyze()
    safe = [item for item in analysis["candidates"] if item["safeDefault"]]
    assert {item["category"] for item in safe} >= {"invalid_test_registry", "smoke_reports"}

    try:
        services.cleanup.execute([safe[0]["id"]], "WRONG")
    except ValueError as exc:
        assert "confirmation" in str(exc)
    else:
        raise AssertionError("cleanup accepted an invalid confirmation")

    result = services.cleanup.execute([item["id"] for item in safe], "DELETE")
    assert result["errors"] == []
    assert result["freedBytes"] > 0
    assert not registry.exists()
    assert not smoke.exists()
    assert (quant_ui_settings.project_root / result["auditPath"]).exists()


def test_model_metric_group_does_not_treat_diagnostics_as_ic() -> None:
    assert _metric_group("diagnostics.total_rows") == "scale"
    assert _metric_group("diagnostics.feature_count") == "scale"
    assert _metric_group("metrics.rank_ic_mean") == "quality"
    assert _metric_group("metrics.max_drawdown") == "risk"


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
