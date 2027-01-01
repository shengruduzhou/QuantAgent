from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.adapters.standing import DESCRIPTION, described_beside_indexes, preregistered_verdict, quarantine_overlap, registered, standing
from services.quant_api.adapters.utils import (
    clean_value,
    page_slice,
    read_csv_columns,
    read_csv_rows,
    read_json,
    require_relative_path,
)
from services.quant_api.config import ApiSettings, input_path, safe_project_path, stable_id
from services.quant_api.runtime_indexer import RuntimeIndexer
from quantagent.backtest.execution_timing import EXECUTION_TIMING_SEMANTICS
from quantagent.data.ashare.st_sz_backup import FIRST_SESSION as ST_REGISTER_FROM

#: The certified panel. Its ST status has gaps: Shanghai and Beijing have no evidence before the daily register began.
ST_INCOMPLETE = "research_certified_panel_st_incomplete"


def _is_voided(directory: Path) -> bool:
    """Directories an audit voided (``_VOID_*``) are evidence, not results."""
    return any(part.startswith("_VOID") for part in directory.parts)


def _trust_class(artifact: dict[str, Any], metrics: dict[str, Any]) -> str:
    """The manifest's class, else the one the evaluator stamped into its metrics."""
    declared = artifact.get("trustClass") or "unclassified"
    return str(metrics.get("trust_class") or declared) if declared == "unclassified" else declared


def _st_gap(end: str | None, bought_unknown: float | None) -> str:
    """What a test on the certified panel could not know about ST stocks."""
    first = ST_REGISTER_FROM.date().isoformat()
    facts = ["沪市和北交所全程没有 ST 证据" if end and end < first else f"沪市和北交所 {first} 以前没有 ST 证据"]
    if bought_unknown is not None:
        facts.append(f"{bought_unknown:.0%} 的买入金额落在状态未知的股票上")
    return "；".join(facts)


@lru_cache(maxsize=16)
def _names_per_signal(path: Path, _modified: int) -> dict[str, int] | None:
    """How many stocks a run was asked to hold on its signal days."""
    try:
        counts = pd.read_parquet(path, columns=["trade_date"])["trade_date"].value_counts()
    except (OSError, ValueError, KeyError):
        return None
    return {"fewest": int(counts.min()), "most": int(counts.max()), "average": round(counts.mean())} if len(counts) else None


def _evaluation_caveats(metrics: dict[str, Any], start: object, end: object) -> dict[str, Any]:
    """What a reader must know before trusting this backtest's numbers.

    ``timingSemantics`` is the clock stamp the run declared; runs without the
    canonical stamp predate the next-session execution fix and their headline
    numbers cannot be cited. ``quarantineOverlap`` names every quarantined
    holdout the evaluation window touches.
    """
    stamp = metrics.get("execution_timing_semantics")
    return {
        "timingSemantics": stamp or "unstamped_pre_timing_fix",
        "timingCanonical": stamp == EXECUTION_TIMING_SEMANTICS,
        "quarantineOverlap": quarantine_overlap(start, end),
    }


#: ``total_cost`` written by the strict engine after round-29 R1-F14 covers every
#: fill (explicit fees + impact + slippage). Before it, the same key summed fees
#: on FIFO-matched round trips only and left slippage out (a 43% understatement
#: on the certified daily book), so an unlabelled ``total_cost`` is read as that.
COST_BASIS_ALL_FILLS = "all_fills_explicit_fees_plus_impact_plus_slippage"
COST_BASIS_PRE_FIX = "matched_round_trip_fees_only_pre_fix"


def _cost_and_benchmark(metrics: dict[str, Any], *, has_benchmark_nav: bool) -> dict[str, Any]:
    """Cost basis and benchmark identity a reader needs before comparing runs.

    Absent fields stay ``None``: a run that recorded no cost is "not recorded",
    never a zero-cost run, and a run with no benchmark has no excess.
    """
    total = metrics.get("total_cost")
    if total is None:
        total = metrics.get("total_cost_cny")
    basis = metrics.get("total_cost_basis")
    if total is None:
        basis = None
    elif basis is None:
        # baseline_protocol's post-fix export publishes the breakdown instead of
        # the basis string; the strict engine's pre-fix metrics have neither.
        basis = COST_BASIS_ALL_FILLS if "slippage_cost_cny" in metrics or "slippage_cost" in metrics else COST_BASIS_PRE_FIX
    slippage = metrics.get("slippage_cost")
    if slippage is None:
        slippage = metrics.get("slippage_cost_cny")

    mode = metrics.get("benchmark_mode") or metrics.get("benchmark")
    source = "metrics.benchmark_mode" if mode else None
    if not mode and "benchmark_annualized_return" in metrics:
        # scripts/baseline_protocol.py is the only producer of this key, and
        # its benchmark is the frictionless equal-weight all-A mean.
        mode, source = "universe_equal_weight", "baseline_protocol_export"
    if not mode and has_benchmark_nav:
        mode, source = "unlabelled", "nav.csv benchmark_nav column"
    caveat = None
    if mode and str(mode).startswith("universe_equal_weight"):
        caveat = (
            "universe_equal_weight includes untradeable names (limit-up, suspended, ST) "
            "and pays no costs: nobody could have earned it, so an excess against it proves nothing"
        )
    elif mode == "unlabelled":
        caveat = "benchmark column present but its identity was not recorded"
    return {
        "totalCost": clean_value(total) if total is not None else None,
        "totalCostBasis": basis,
        "slippageCost": clean_value(slippage) if slippage is not None else None,
        "benchmark": {
            "mode": str(mode) if mode else None,
            "source": source,
            "annualizedReturn": clean_value(metrics.get("benchmark_annualized_return")),
            "gapSessions": clean_value(metrics.get("benchmark_nav_gap_sessions")),
            "caveat": caveat,
        } if mode else None,
    }


class BacktestAdapter:
    def __init__(self, settings: ApiSettings, indexer: RuntimeIndexer, securities: SecurityDirectory) -> None:
        self.settings = settings
        self.indexer = indexer
        self.securities = securities
        self._runs: dict[str, Path] = {}
        self._runs_lock = threading.Lock()

    def list(self) -> list[dict[str, Any]]:
        """Every directory holding a net-value series or an order blotter, newest first, a strategy before its control.

        The strict engine writes ``metrics.json``; older research scripts wrote
        ``summary.json``. A directory with both is described by its metrics.
        """
        rows: list[dict[str, Any]] = []
        # Built privately and published in one assignment: concurrent requests
        # used to read the index while another request had just emptied it,
        # returning spurious 404s that the UI rendered as "no backtests".
        runs: dict[str, Path] = {}
        changed = [item["path"] for item in self.indexer.scan() if item["validationStatus"] == "invalid"]
        filed = {item["path"] for item in self.indexer.scan() if item["name"] in ("verdict.json", DESCRIPTION) and item["validationStatus"] == "verified"}
        described = [
            *(item for item in self.indexer.filter(kind="backtest") if item["name"] == "metrics.json"),
            *(item for item in self.indexer.scan() if item["name"] == "summary.json" and item["validationStatus"] != "invalid"),
        ]
        for artifact in described:
            path = safe_project_path(self.settings, artifact["path"])
            directory = path.parent
            relative = require_relative_path(self.settings, directory)
            backtest_id = stable_id("backtest", relative)
            has = {
                "equity": any((directory / name).exists() for name in ("pnl.csv", "nav.csv")),
                "trades": _is_order_blotter(set(read_csv_columns(directory / "trades.csv"))),
            }
            if backtest_id in runs or _is_voided(directory) or not any(has.values()):
                continue
            runs[backtest_id] = directory
            rows.append(self._record(backtest_id, artifact, path, relative, has, changed, filed))
        with self._runs_lock:
            self._runs = runs
        return sorted(rows, key=lambda row: (row["endDate"] or "", not row["isReference"]), reverse=True)

    def _record(
        self, backtest_id: str, artifact: dict[str, Any], path: Path, relative: str, has: dict[str, bool], changed: list[str], filed: set[str],
    ) -> dict[str, Any]:
        directory = path.parent
        payload = read_json(path, {}) or {}
        if path.name == "summary.json":
            metrics = _best_metrics_payload(payload)
            config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
        else:
            metrics, config = payload, self._nearby_json(directory, "run_config.json")
        window = _window_dates(payload.get("window"))
        start, end = (
            _day(_first(metrics, key) or fallback)
            for key, fallback in zip(("start_date", "end_date"), window)
        )
        # The evaluator's own summary holds what the metrics leave out. A book of equal weights is the comparison, unless
        # the verdict names another one: a strategy that hands the evaluator its own list has equal weights as well.
        evaluator = self._nearby_json(directory, "evaluator.json")
        verdict = preregistered_verdict(directory)
        listed = evaluator.get("weighting") == "all_eligible_equal"
        control = verdict.pop("control") if verdict else None
        reference = verdict is not None and (directory.parent.name == control if control else listed)
        evaluated = (evaluator.get("variants") or {}).get(metrics.get("variant")) or {}
        trust_class = _trust_class(artifact, metrics)
        asked = registered(self.settings.project_root, verdict["experiment"]) if verdict else {}
        judged = verdict and verdict.pop("path")
        if verdict is not None:
            verdict["sourcePath"] = require_relative_path(self.settings, judged)
        # A verdict and the books it judged stand or fall together: one changed file, or a verdict better than a failure without its
        # checksum, and none of their figures counts.
        run = f"{Path(verdict['sourcePath']).parent if verdict else relative}/"
        altered = any(name.startswith(run) for name in changed) or bool(verdict and verdict["verdict"] != "FAIL" and verdict["sourcePath"] not in filed)
        # The verdict is about the strategy; its comparison book passed or failed nothing.
        verdict = None if reference else verdict
        # Nothing but its own checksum vouches for the description beside the indexes, whatever the verdict was.
        beside = described_beside_indexes(judged.parent, directory.parent.name) if verdict and not altered and run + DESCRIPTION in filed else None
        caveats = _evaluation_caveats(metrics, start, end)
        return {
            "id": backtest_id,
            "name": "/".join(part for part in Path(relative).parts if part not in {"runtime", "reports", "research", "backtest"}),
            "startDate": start,
            "endDate": end,
            # A book made from a list writes every stock it ever held as its size.
            "namesHeld": None if listed else _first(metrics, "top_k") or _first(config, "top_k"),
            "namesPerSignal": self._names_per_signal(evaluator.get("predictions")) if listed else None,
            "isReference": reference,
            "initialCash": _first(config, "initial_cash"),
            "totalReturn": _first(metrics, "total_return", "total"),
            "annualReturn": _first(metrics, "annualized_return", "annualised_return", "annualized", "annualised", "ann"),
            "maxDrawdown": _first(metrics, "max_drawdown", "maxDD"),
            "sharpe": _first(metrics, "sharpe"),
            "calmar": _first(metrics, "calmar"),
            "turnover": _first(metrics, "turnover", "mean_daily_turnover") or _first(evaluated, "turnover"),
            "tradeCount": _first(metrics, "n_trades", "trade_count", "executed_legs"),
            "fillCount": _first(metrics, "n_fills"),
            **_cost_and_benchmark(metrics, has_benchmark_nav=_has_benchmark_nav(directory)),
            "path": relative,
            "title": asked.get("comparison" if reference else "question"),
            "conclusion": None if reference else asked.get("result"),
            "trustClass": trust_class,
            "trustNote": _st_gap(end, _float(evaluated.get("st_unknown_buy_value_share"))) if trust_class == ST_INCOMPLETE else None,
            "validationStatus": "invalid" if altered else artifact.get("validationStatus", "unverified"),
            "manifestPath": artifact.get("manifestPath"),
            "capabilities": has,
            **caveats,
            **standing(
                directory,
                timing_canonical=caveats["timingCanonical"],
                quarantine_overlap=caveats["quarantineOverlap"],
                config=config,
                verdict=verdict["verdict"] if verdict else None,
                control=reference,
                changed=altered,
                criteria=verdict["criteria"] if verdict else None,
            ),
            "preregistration": verdict,
            "againstIndexes": beside,
        }

    def equity(self, backtest_id: str) -> list[dict[str, Any]]:
        directory = self._resolve(backtest_id)
        rows = read_csv_rows(directory / "pnl.csv") or read_csv_rows(directory / "nav.csv")
        points: list[dict[str, Any]] = []
        peak = 0.0
        for row in rows:
            nav = _float(row.get("nav"))
            if nav is None:
                continue
            peak = max(peak, nav)
            points.append({
                "datetime": str(row.get("trade_date") or row.get("") or ""),
                "nav": nav,
                "drawdown": nav / peak - 1.0 if peak else None,
                "benchmarkNav": _float(row.get("benchmark_nav")),
            })
        return points

    def trades(
        self,
        backtest_id: str,
        *,
        symbol: str | None = None,
        page: int = 1,
        page_size: int = 100,
    ) -> dict[str, Any]:
        directory = self._resolve(backtest_id)
        path = directory / "trades.csv"
        if not path.exists():
            return {
                **page_slice([], page, min(page_size, self.settings.max_table_rows)),
                "sourceSchema": None,
                "outcomes": [],
                "issues": [{
                    "code": "trade_artifact_missing",
                    "message": "该实验没有标准成交回报文件。",
                    "recoverable": True,
                }],
            }
        columns = set(read_csv_columns(path))
        if not _is_order_blotter(columns):
            return {
                **page_slice([], page, min(page_size, self.settings.max_table_rows)),
                "sourceSchema": "research_event_table",
                "outcomes": [],
                "issues": [{
                    "code": "unsupported_trade_schema",
                    "message": "该 trades.csv 是研究事件表，不包含可验证的 side/status/quantity 成交字段；未映射为 Trade。",
                    "path": require_relative_path(self.settings, path),
                    "recoverable": True,
                }],
            }
        rows = read_csv_rows(path)
        realized = self._realized_lookup(directory, symbol)
        positions: dict[str, float] = defaultdict(float)
        outcomes: Counter[tuple[str, str]] = Counter()
        records: list[dict[str, Any]] = []
        source_path = require_relative_path(self.settings, path)
        for index, row in enumerate(rows):
            row_symbol = str(row.get("symbol") or "")
            if not row_symbol or (symbol is not None and row_symbol != symbol):
                continue
            status = str(row.get("status") or "").lower()
            side = str(row.get("side") or "").lower()
            filled = status in {"filled", "partial"}
            reason = None if filled else (row.get("last_message") or row.get("risk_reason"))
            outcomes[(status or "unknown", str(reason or ""))] += 1
            quantity = _float(row.get("filled_quantity")) or _float(row.get("quantity"))
            price = _float(row.get("avg_price")) or _float(row.get("reference_price"))
            if filled and quantity is not None:
                positions[row_symbol] += quantity if side == "buy" else -quantity
            pnl = None
            if side == "sell":
                queue = realized.get((row_symbol, str(row.get("trade_date") or "")[:10]), [])
                pnl = queue.pop(0) if queue else None
            costs = [_float(row.get(key)) for key in ("commission", "stamp_duty", "transfer_fee", "impact_cost", "slippage")]
            records.append({
                "id": str(row.get("client_order_id") or stable_id("trade", f"{source_path}:{index}")),
                "datetime": str(row.get("trade_date") or row.get("datetime") or ""),
                "symbol": row_symbol,
                "name": self.securities.name(row_symbol),
                "action": "BUY" if side == "buy" else ("SELL" if side == "sell" else "UNKNOWN"),
                "price": price,
                "quantity": quantity,
                "amount": price * quantity if price is not None and quantity is not None else None,
                "cost": None if all(item is None for item in costs) else sum(item or 0.0 for item in costs),
                "positionAfter": positions[row_symbol] if filled else None,
                "pnl": pnl,
                "status": status or None,
                "reason": reason,
            })
        return {
            **page_slice(records, page, min(page_size, self.settings.max_table_rows)),
            "sourceSchema": "order_blotter",
            "sourcePath": source_path,
            "outcomes": [
                {"status": status, "reason": reason or None, "count": count}
                for (status, reason), count in outcomes.most_common()
            ],
            "issues": [],
        }

    def _resolve(self, backtest_id: str) -> Path:
        if backtest_id not in self._runs:
            self.list()
        return self._runs[backtest_id]

    def _names_per_signal(self, predictions: object) -> dict[str, int] | None:
        try:
            path = input_path(self.settings, str(predictions))
            return _names_per_signal(path, path.stat().st_mtime_ns)
        except (OSError, ValueError):
            return None

    def _nearby_json(self, directory: Path, name: str) -> dict[str, Any]:
        for candidate in (directory / name, directory.parent / name, directory.parent.parent / name):
            if candidate.exists():
                return read_json(candidate, {}) or {}
        return {}

    def _realized_lookup(self, directory: Path, symbol: str | None) -> dict[tuple[str, str], list[float]]:
        path = directory / "realized_trades.csv"
        rows = read_csv_rows(path)
        result: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in rows:
            row_symbol = str(row.get("symbol") or "")
            if symbol and row_symbol != symbol:
                continue
            value = _float(row.get("net_pnl"))
            if value is not None:
                result[(row_symbol, str(row.get("sell_date") or "")[:10])].append(value)
        return result


def _float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        number = float(value)
        return number if number == number else None
    except (TypeError, ValueError):
        return None


def _first(payload: dict[str, Any], *keys: str) -> Any:
    return next((clean_value(payload[key]) for key in keys if payload.get(key) is not None), None)


def _day(value: Any) -> str | None:
    return str(value)[:10] if value else None


def _best_metrics_payload(payload: dict[str, Any]) -> dict[str, Any]:
    for key in ("paper_account", "metrics", "summary", "executable_eqw_all_A"):
        value = payload.get(key)
        if isinstance(value, dict) and value:
            merged = dict(payload)
            merged.update(value)
            return merged
    return payload


def _has_benchmark_nav(directory: Path) -> bool:
    path = directory / "nav.csv"
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            header = handle.readline()
    except OSError:
        return False
    return "benchmark_nav" in [column.strip() for column in header.split(",")]


def _window_dates(value: Any) -> tuple[str | None, str | None]:
    if not isinstance(value, str) or ".." not in value:
        return None, None
    start, end = value.split("..", 1)
    return start or None, end or None


def _is_order_blotter(columns: set[str]) -> bool:
    return (
        {"symbol", "side", "status"}.issubset(columns)
        and bool(columns & {"quantity", "filled_quantity"})
        and bool(columns & {"avg_price", "reference_price", "price"})
    )
