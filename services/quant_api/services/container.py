from __future__ import annotations

from dataclasses import dataclass
from threading import Thread

from services.quant_api.adapters.backtests import BacktestAdapter
from services.quant_api.adapters.evening_list import EveningListAdapter
from services.quant_api.adapters.factors import FactorAdapter
from services.quant_api.adapters.model_result import published_result
from services.quant_api.adapters.model_inputs import ModelInputsAdapter
from services.quant_api.adapters.fusion import FusionAdapter
from services.quant_api.adapters.models import ModelAdapter
from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.config import ApiSettings, default_settings
from services.quant_api.events import EventBroker
from services.quant_api.runtime_indexer import RuntimeIndexer
from services.quant_api.services.connections import ConnectionManager
from services.quant_api.services.chart_formulas import ChartFormulas
from services.quant_api.services.council import CouncilService
from services.quant_api.services.data_manager import DataManagerService
from services.quant_api.services.data_sources import DataSourcesService
from services.quant_api.services.feedback import FeedbackService
from services.quant_api.services.governance import GovernanceService
from services.quant_api.services.jobs import JobManager
from services.quant_api.services.market_day import MarketDayService
from services.quant_api.services.market_data import MarketDataService
from services.quant_api.services.operations_health import OperationsHealthService
from services.quant_api.services.paper_market import PaperMarket
from services.quant_api.services.paper_orders import PaperOrderService
from services.quant_api.services.register import RegisterService
from services.quant_api.services.schedule import ScheduleService
from services.quant_api.services.stock_history import StockHistories
from services.quant_api.services.runtime_cleanup import RuntimeCleanupService
from services.quant_api.services.strategies import StrategyService


def _rebuild_index(indexer: RuntimeIndexer) -> None:
    """Warm the artifact index off the request path; a cold cache is not fatal."""
    try:
        indexer.scan()
    except Exception:
        pass


@dataclass
class ServiceContainer:
    settings: ApiSettings
    indexer: RuntimeIndexer
    backtests: BacktestAdapter
    factors: FactorAdapter
    model_inputs: ModelInputsAdapter
    evening_list: EveningListAdapter
    fusion: FusionAdapter
    models: ModelAdapter
    securities: SecurityDirectory
    events: EventBroker
    connections: ConnectionManager
    data_manager: DataManagerService
    data_sources: DataSourcesService
    market: MarketDataService
    strategies: StrategyService
    jobs: JobManager
    cleanup: RuntimeCleanupService
    governance: GovernanceService
    council: CouncilService
    operations: OperationsHealthService
    register: RegisterService
    schedule: ScheduleService
    market_day: MarketDayService
    chart_formulas: ChartFormulas
    feedback: FeedbackService
    paper_orders: PaperOrderService

    @classmethod
    def create(cls, settings: ApiSettings | None = None) -> "ServiceContainer":
        resolved = (settings or default_settings()).ensure()
        indexer = RuntimeIndexer(resolved)
        securities = SecurityDirectory(resolved)
        backtests = BacktestAdapter(resolved, indexer, securities)
        histories = StockHistories(resolved.runtime_root)
        market_day = MarketDayService(resolved, securities, histories)
        operations = OperationsHealthService(resolved)
        events = EventBroker()
        connections = ConnectionManager()
        factors = FactorAdapter(resolved)
        fusion = FusionAdapter(resolved)

        def invalidate_runtime() -> None:
            indexer.invalidate()
            # A rebuild takes seconds on a large runtime: pay for it here, not in
            # the first request after the job.
            Thread(
                target=_rebuild_index,
                args=(indexer,),
                name="runtime-index-refresh",
                daemon=True,
            ).start()

        # The single-writer lock is held for the API process's lifetime. Two
        # API processes against one paper account would each size orders from
        # their own in-memory portfolio, so the second is refused at startup
        # rather than allowed to over-commit the same cash.
        paper_orders = PaperOrderService(
            resolved.runtime_root / "paper_orders",
            market_source=PaperMarket(resolved.runtime_root, names=securities.name, listings=securities.listings),
            sector_map_path=resolved.paper_sector_map,
        )
        return cls(
            settings=resolved,
            indexer=indexer,
            backtests=backtests,
            factors=factors,
            model_inputs=ModelInputsAdapter(resolved),
            evening_list=EveningListAdapter(resolved, securities, lambda: published_result(backtests)),
            fusion=fusion,
            models=ModelAdapter(resolved),
            securities=securities,
            events=events,
            connections=connections,
            data_manager=DataManagerService(resolved, securities.name),
            data_sources=DataSourcesService(resolved, holding=paper_orders.holding),
            market=MarketDataService(connections),
            strategies=StrategyService(resolved),
            jobs=JobManager(
                resolved,
                events,
                invalidate_runtime,
                connection_environment=connections.environment_for,
            ),
            cleanup=RuntimeCleanupService(resolved),
            governance=GovernanceService(resolved, market_day, operations.runs),
            council=CouncilService(resolved, fusion),
            operations=operations,
            register=RegisterService(resolved, backtests),
            schedule=ScheduleService(resolved),
            market_day=market_day,
            chart_formulas=ChartFormulas(resolved.project_root, resolved.runtime_root, histories, securities),
            feedback=FeedbackService(resolved.runtime_root),
            paper_orders=paper_orders,
        )

    def start(self) -> None:
        self.events.start()
        self.events.publish(
            topic="system",
            event_type="service.started",
            payload={"service": "quant_api"},
            source="quant_api.lifecycle",
        )
        # Indexing a multi-terabyte-capable runtime tree takes tens of seconds.
        # Doing it lazily meant the first operator to open any page paid for it
        # while every other request queued behind the same lock. Warm it here so
        # the cost lands before anyone is waiting on it.
        Thread(
            target=_rebuild_index,
            args=(self.indexer,),
            name="runtime-index-warmup",
            daemon=True,
        ).start()
        self.paper_orders.start()

    def stop(self) -> None:
        self.paper_orders.close()
        self.events.publish(
            topic="system",
            event_type="service.stopping",
            payload={"service": "quant_api"},
            source="quant_api.lifecycle",
        )
        self.events.close()
