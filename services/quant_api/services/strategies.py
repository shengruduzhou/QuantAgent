from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from threading import RLock
from typing import Any
from uuid import uuid4

import pandas as pd

from quantagent.backtest.quarantine import last_clean_date, windows_near_the_end
from quantagent.data.label_contract import (
    CONVENTION_TEXT,
    LABEL_ENDS_MANIFEST,
    STAMPED_BASES,
    read_label_convention,
)
from quantagent.portfolio.multi_horizon_blender import blended_horizons
from quantagent.research.verdict import required_oos_days as _required_oos_days
from services.quant_api.adapters.trading_calendar import read_sessions
from services.quant_api.config import CERTIFIED_DATASET, ApiSettings, input_path, project_relative
from services.quant_api.schemas.strategy import StrategyDraft
from services.quant_api.services.council import (
    COUNCIL_POLICY_FINGERPRINT,
    COUNCIL_PROTOCOL_VERSION,
    COUNCIL_ROLES,
)
from services.quant_api.services.jobs import stock_codes
from services.quant_api.services.run_results import RunResultResolver


HORIZON_COLUMN = re.compile(r"^forward_return_(\d+)d$")
LABEL_END_COLUMN = re.compile(r"^label_end_(\d+)d$")
_RUN_FOLDER = re.compile(r"/runs/(run_[0-9a-f]+)")

# `run-full-real-training-v7` fixes the per-fold validation window at 20 trading
# days and the web layer does not expose it, so the OOS days a run will produce
# are determined entirely by the fold count chosen here.
OOS_DAYS_PER_FOLD = 20

# Mirrors the CLI defaults for `run-full-real-training-v7`; the web layer does
# not expose them, so the pre-flight projection has to assume them.
_MIN_TRAIN_DAYS = 120
_EMBARGO_DAYS = 5
_MIN_SELECTION_PRESSURE = 3

#: Shorter than this is a placeholder, not a hypothesis.
_MIN_STATEMENT = 10

#: A file of symbols small enough to try a configuration on this machine.
PILOT_SYMBOLS = Path("data/u0/pilot_symbols.txt")

_INPUT_LABELS = {
    "marketPanelPath": "行情面板",
    "labelsPath": "收益标签",
    "sectorMapPath": "行业归属",
    "synthesizedFactorsPath": "新因子",
    "fundamentalsRoot": "财务数据",
    "valuationPath": "估值数据",
    "disclosuresPath": "披露日期",
    "minutePanelPath": "分钟行情",
    "universeSymbolsFile": "股票清单",
}

#: Which issues each council role answers for; governance answers for all.
_ROLE_ISSUES: dict[str, set[str]] = {
    "data_acquisition": {"input_missing", "labels_unreadable", "pilot_empty", "pilot_unreadable"},
    "data_quality": {
        "input_missing", "input_unsafe", "input_lineage_mismatch", "legacy_input", "labels_unreadable",
        "labels_unstamped", "missing_horizons", "fundamentals_missing",
    },
    "factor_integrity": {"fundamentals_missing"},
    "model_validation": {
        "missing_horizons", "label_end_missing", "labels_without_end_dates", "insufficient_oos_days",
        "panel_too_short", "insufficient_memory",
    },
    "fusion_search": {"insufficient_oos_days", "too_few_candidates"},
    "portfolio_risk": {"benchmark_missing", "benchmark_absent", "selection_pressure", "too_few_candidates"},
    "execution_realism": {"benchmark_absent"},
    "challenger": {"labels_without_end_dates", "pilot_scope", "statement_missing"},
}

_SYMBOL_CACHE: dict[tuple[str, float, str], bool] = {}

AddIssue = Callable[..., None]


@dataclass(frozen=True)
class LabelsFile:
    """What a labels file can support, read once per version of the file."""

    rows: int
    symbols: frozenset[str]
    horizons: tuple[int, ...]
    #: Horizons whose label also states the date it was realised on, in the file or issued beside it.
    measured_ends: tuple[int, ...]
    days: pd.DatetimeIndex
    #: The last day that carries a label, per horizon.
    last_labelled: dict[int, pd.Timestamp]
    stamped: bool

    def usable_days(self, horizons: list[int]) -> pd.DatetimeIndex:
        """Trading days up to the last one every requested horizon can be judged on."""
        ends = [self.last_labelled[horizon] for horizon in horizons if horizon in self.last_labelled]
        return self.days[self.days <= min(ends)] if ends else self.days[:0]


def read_labels(path: Path, symbols: Iterable[str] | None = None) -> LabelsFile:
    """What the file holds, or what it holds for ``symbols``."""
    issued = path.parent / LABEL_ENDS_MANIFEST
    return _read_labels(str(path), path.stat().st_mtime_ns, issued.stat().st_mtime_ns if issued.is_file() else 0,
                        None if symbols is None else frozenset(symbols))


def _issued_ends(path: Path) -> list[str]:
    """Columns of the end dates issued for a certified file. The run itself compares the hashes."""
    try:
        manifest = json.loads((path.parent / LABEL_ENDS_MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    return list(manifest["columns"]) if path.name in manifest["issued_for"] else []


@lru_cache(maxsize=8)
def _read_labels(path: str, _mtime_ns: int, _issued_ns: int, symbols: frozenset[str] | None) -> LabelsFile:
    import pyarrow.compute as compute
    import pyarrow.dataset as parquet_dataset

    dataset = parquet_dataset.dataset(path, format="parquet")
    names = dataset.schema.names

    def horizons(pattern: re.Pattern[str], names: list[str] = names) -> tuple[int, ...]:
        return tuple(sorted({int(match.group(1)) for name in names if (match := pattern.fullmatch(name))}))

    asked = compute.field("symbol").isin(sorted(symbols)) if symbols is not None else compute.scalar(True)
    keys = dataset.to_table(columns=["symbol", "trade_date"], filter=asked)
    last_labelled, measured = {}, set(horizons(LABEL_END_COLUMN, _issued_ends(Path(path))))
    for horizon in horizons(HORIZON_COLUMN):
        label = compute.field(f"forward_return_{horizon}d")
        labelled = asked & label.is_valid() & ~label.is_nan()
        dates = dataset.to_table(columns=["trade_date"], filter=labelled).column("trade_date")
        if len(dates):
            last_labelled[horizon] = pd.Timestamp(compute.max(dates).as_py())
        end = f"label_end_{horizon}d"
        # The run refuses the whole file for one label without its end date.
        if end in names and not dataset.count_rows(filter=labelled & ~compute.field(end).is_valid()):
            measured.add(horizon)
    convention, basis = read_label_convention(path)
    return LabelsFile(
        rows=keys.num_rows,
        symbols=frozenset(compute.unique(keys.column("symbol")).to_pylist()),
        horizons=horizons(HORIZON_COLUMN),
        measured_ends=tuple(sorted(measured)),
        days=pd.DatetimeIndex(compute.unique(keys.column("trade_date")).to_pandas()).sort_values(),
        last_labelled=last_labelled,
        stamped=basis in STAMPED_BASES and convention in CONVENTION_TEXT,
    )


def _panel_contains_symbol(path: Path, symbol: str) -> bool | None:
    """Is this symbol present in the panel? None when it cannot be determined.

    A benchmark that is not in the panel aborts the run late, after the whole
    training has been paid for, so it is worth one scan of a single column to
    find out before launching.
    """
    try:
        key = (str(path), path.stat().st_mtime, symbol)
    except OSError:
        return None
    if key in _SYMBOL_CACHE:
        return _SYMBOL_CACHE[key]
    try:
        import pyarrow.compute as compute
        import pyarrow.dataset as parquet_dataset

        dataset = parquet_dataset.dataset(path, format="parquet")
        if "symbol" not in dataset.schema.names:
            return None
        table = dataset.to_table(
            columns=["symbol"],
            filter=compute.field("symbol") == symbol,
        )
        found = table.num_rows > 0
    except Exception:
        return None
    if len(_SYMBOL_CACHE) > 64:
        _SYMBOL_CACHE.clear()
    _SYMBOL_CACHE[key] = found
    return found


class StrategyService:
    """Strategies as durable entities: versions, runs, results and deletion.

    Every save used to create a standalone file and the list endpoint returned
    each file as if it were a separate strategy, so three edits of one idea
    looked like three strategies and there was no way to remove any of them.
    A strategy is now one identity with an ordered version history and the runs
    launched from it, and it can be archived or deleted like any other record.
    """

    RUNS_FILENAME = "runs.jsonl"

    def __init__(self, settings: ApiSettings, runs: "RunResultResolver | None" = None) -> None:
        self.settings = settings
        self.root = settings.runtime_root / "strategies"
        self.root.mkdir(parents=True, exist_ok=True)
        self.archive_root = settings.runtime_root / "archives" / "strategies"
        self.results = runs or RunResultResolver(settings)
        self._lock = RLock()

    # ------------------------------------------------------------------
    # identity + versions
    # ------------------------------------------------------------------

    def list(self, *, include_versions: bool = False) -> list[dict[str, Any]]:
        """One entry per strategy, newest first, with its version history."""
        strategies: list[dict[str, Any]] = []
        for directory in sorted(self.root.iterdir() if self.root.exists() else []):
            if not directory.is_dir():
                continue
            versions = self._versions(directory)
            if not versions:
                continue
            latest = versions[0]
            runs = self.runs(directory.name)
            entry = {
                **latest,
                "versionCount": len(versions),
                "firstCreatedAt": versions[-1]["createdAt"],
                "updatedAt": latest["createdAt"],
                "runCount": len(runs),
                "lastRun": runs[0] if runs else None,
            }
            if include_versions:
                entry["versions"] = versions
            strategies.append(entry)
        strategies.sort(key=lambda item: item.get("updatedAt") or "", reverse=True)
        return strategies

    def get(self, strategy_id: str, version: str | None = None) -> dict[str, Any] | None:
        directory = self._strategy_dir(strategy_id)
        if directory is None:
            return None
        versions = self._versions(directory)
        if not versions:
            return None
        selected = next((item for item in versions if version in (None, item["version"])), None)
        if selected is None:
            return None
        return {
            **selected,
            "versions": versions,
            "versionCount": len(versions),
            "runs": self.runs(strategy_id),
        }

    def _strategy_dir(self, strategy_id: str) -> Path | None:
        """The folder of a strategy that exists. An id selects one; it never becomes a path."""
        return next((path for path in self.root.iterdir() if path.name == strategy_id and path.is_dir()), None)

    @staticmethod
    def _manifests(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
        """Every readable version of a strategy, with the file that holds it."""
        manifests = []
        for path in directory.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if "draft" in payload and "id" in payload:
                manifests.append((path, payload))
        return manifests

    def _versions(self, directory: Path) -> list[dict[str, Any]]:
        versions = [self._public(payload, path) for path, payload in self._manifests(directory)]
        return sorted(versions, key=lambda item: item["version"], reverse=True)

    # ------------------------------------------------------------------
    # runs
    # ------------------------------------------------------------------

    def register_run(
        self,
        *,
        strategy_id: str,
        version: str,
        job_id: str,
        output_dir: str,
        name: str,
    ) -> dict[str, Any]:
        """Record that a job was launched from a specific strategy version.

        Without this link a finished job is an anonymous output directory: the
        parameters that produced it, the hypothesis behind it and the artifacts
        it wrote could not be connected to each other.
        """
        record = {
            "runId": Path(output_dir).name,
            "strategyId": strategy_id,
            "strategyVersion": version,
            "strategyName": name,
            "jobId": job_id,
            "outputDir": output_dir,
            "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        path = self.root / strategy_id / self.RUNS_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def runs(self, strategy_id: str | None = None) -> list[dict[str, Any]]:
        directories = sorted(self.root.iterdir()) if strategy_id is None else [self._strategy_dir(strategy_id)]
        paths = [directory / self.RUNS_FILENAME for directory in directories if directory]
        runs: dict[str, dict[str, Any]] = {}
        for path in paths:
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    # A run is its output directory. Records written before
                    # 2026-12 also carry a random id that nothing else knows.
                    run_id = Path(record["outputDir"]).name
                except (ValueError, KeyError, TypeError):
                    continue
                # A retry writes into the same directory, so the earlier record
                # would otherwise be listed with the later attempt's results.
                attempts = runs[run_id]["attempts"] + 1 if run_id in runs else 1
                runs[run_id] = {**record, "runId": run_id, "attempts": attempts}
        return sorted(runs.values(), key=lambda item: item.get("createdAt") or "", reverse=True)

    def run(self, run_id: str) -> dict[str, Any] | None:
        return next((item for item in self.runs() if item.get("runId") == run_id), None)

    def judged_runs(self, strategy_id: str | None = None) -> list[dict[str, Any]]:
        """Every run with its conclusion and what its numbers may be used for."""
        judged = []
        for run in self.runs(strategy_id):
            summary = self.results.summary(run["outputDir"])
            judged.append({**run, **{key: summary[key] for key in ("conclusion", "standing", "standingReasons")}})
        return judged

    def with_runs(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Each job with its registered run, and once it is finished what its numbers may be used for.

        A folder named like a run is not enough: the strategy may be archived, and then no page shows that run.
        """
        folders = {run.get("runId"): run["outputDir"] for run in self.runs()}

        def joined(job: dict[str, Any]) -> dict[str, Any]:
            named = _RUN_FOLDER.search(" ".join(job.get("outputPaths") or ()))
            run_id = named[1] if named and named[1] in folders else None
            standing = self.results.summary(folders[run_id])["standing"] if run_id and job["terminal"] else None
            return {**job, "runId": run_id, "standing": standing}

        return [joined(job) for job in jobs]

    def run_result(self, run_id: str) -> dict[str, Any] | None:
        record = self.run(run_id)
        if record is None:
            return None
        return {**record, "result": self.results.resolve(record["outputDir"])}

    # Comparable fields, with the direction that counts as better. `None` means
    # there is no universally better direction and the UI must not imply one.
    COMPARISON_METRICS: tuple[tuple[str, str, str, str | None, str], ...] = (
        ("acceptance.passedCount", "通过的检查数", "验收", "higher", "count"),
        ("training.rankIcMean", "Rank IC 均值", "训练", "higher", "number"),
        ("training.icir", "ICIR", "训练", "higher", "number"),
        ("training.hitRate", "命中率", "训练", "higher", "percent"),
        ("training.evaluatedDays", "评估交易日", "训练", None, "count"),
        ("governance.pbo", "过拟合概率（PBO）", "过拟合检验", "lower", "number"),
        ("governance.dsrProbability", "DSR", "过拟合检验", "higher", "number"),
        ("governance.spaPValue", "SPA 检验 p 值", "过拟合检验", "lower", "number"),
        ("governance.cumulativeTrials", "累计试验", "过拟合检验", None, "count"),
        ("backtest.totalReturn", "区间收益", "扣成本后回测", "higher", "percent"),
        ("backtest.maxDrawdown", "最大回撤", "扣成本后回测", "higher", "percent"),
        ("backtest.orderCount", "成交笔数", "扣成本后回测", None, "count"),
        ("backtest.skippedOrderCount", "被交易规则拦下", "扣成本后回测", "lower", "count"),
    )
    COMPARISON_LIMIT = 4

    def compare_runs(self, run_ids: list[str]) -> dict[str, Any]:
        """Align several runs on the same fields so they can be judged together.

        Bounded to four: beyond that the table stops being readable and starts
        inviting the selection of a winner from noise. Every cell is copied from
        a run's own artifacts — a run that never produced a field shows a gap,
        not a zero. No cell is marked better when the runs cover different
        windows or stocks, and a withdrawn run never wins one.
        """
        if not run_ids:
            raise ValueError("compare requires at least one run")
        if len(run_ids) > self.COMPARISON_LIMIT:
            raise ValueError(
                f"compare is bounded to {self.COMPARISON_LIMIT} runs; received {len(run_ids)}"
            )
        known = {item["runId"]: item for item in self.runs()}
        missing = [run_id for run_id in run_ids if run_id not in known]
        if missing:
            raise KeyError(", ".join(missing))

        resolved = [
            {**known[run_id], "result": self.results.resolve(known[run_id]["outputDir"])}
            for run_id in run_ids
        ]

        def read(payload: dict[str, Any], path: str) -> Any:
            node: Any = payload["result"]
            for part in path.split("."):
                if not isinstance(node, dict):
                    return None
                node = node.get(part)
            return node

        differences = [
            label for label, values in (
                ("评估区间", {json.dumps((item["result"].get("training") or {}).get("dataRange"), sort_keys=True) for item in resolved}),
                ("训练股票数", {_gate_value(item["result"], "training_symbols") for item in resolved}),
            ) if len(values) > 1
        ]
        usable = [item["result"].get("standing") != "withdrawn" for item in resolved]

        metrics = []
        for path, label, group, direction, unit in self.COMPARISON_METRICS:
            values = [read(item, path) for item in resolved]
            if all(value is None for value in values):
                continue
            ranked = [
                (value, index) for index, value in enumerate(values)
                if usable[index] and isinstance(value, (int, float))
            ]
            best_index = None
            if direction and not differences and len({value for value, _ in ranked}) > 1:
                best_index = (max if direction == "higher" else min)(ranked, key=lambda item: item[0])[1]
            metrics.append({
                "key": path,
                "label": label,
                "group": group,
                "direction": direction,
                "unit": unit,
                "values": values,
                "bestIndex": best_index,
            })

        gates: dict[str, dict[str, Any]] = {}
        for index, item in enumerate(resolved):
            for gate in (item["result"].get("acceptance") or {}).get("gates") or []:
                row = gates.setdefault(gate["name"], {"name": gate["name"], "label": gate["label"], "values": [None] * len(resolved)})
                row["values"][index] = {key: gate[key] for key in ("outcome", "measured", "requirement")}

        return {
            "runs": [
                {
                    **{key: item[key] for key in ("runId", "strategyId", "strategyName", "createdAt")},
                    **{key: item["result"].get(key) for key in ("conclusion", "standing", "standingReasons")},
                }
                for item in resolved
            ],
            "metrics": metrics,
            "gates": list(gates.values()),
            "differences": differences,
        }

    # ------------------------------------------------------------------
    # deletion
    # ------------------------------------------------------------------

    def delete(self, strategy_id: str, *, version: str | None = None) -> dict[str, Any]:
        """Move a strategy, or one of its versions, into ``runtime/archives``.

        A research record that can disappear without a trace is not an auditable one.
        """
        directory = self._strategy_dir(strategy_id)
        if directory is None:
            raise KeyError(strategy_id)
        manifests = self._manifests(directory)
        wanted = [path for path, payload in manifests if version in (None, payload["version"])]
        if version is not None and not wanted:
            raise KeyError(f"{strategy_id}@{version}")
        # With its last version the strategy itself goes, and everything recorded with it.
        whole = len(wanted) == len(manifests)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = self.archive_root / f"{directory.name}_{stamp}"
        destination.mkdir(parents=True, exist_ok=True)
        moved = []
        for item in sorted(directory.iterdir()) if whole else wanted:
            shutil.move(str(item), str(destination / item.name))
            moved.append(project_relative(self.settings, destination / item.name))
        if whole:
            directory.rmdir()
        return {
            "id": strategy_id,
            "version": version,
            "archivedTo": project_relative(self.settings, destination),
            "archivedFiles": moved,
        }

    def defaults(self) -> dict[str, Any] | None:
        """The certified inputs a new strategy starts from, or None when not built.

        Nothing else on disk is offered: the other panels are refuted, unstamped
        or unadjusted, so any result from them would be void.
        """
        root = self.settings.runtime_root / CERTIFIED_DATASET
        panel, labels = root / "adjusted_market_panel.parquet", root / "labels.parquet"
        if not panel.is_file() or not labels.is_file():
            return None
        facts = read_labels(labels)
        pilot = self.settings.runtime_root / PILOT_SYMBOLS
        return {
            "marketPanelPath": project_relative(self.settings, panel),
            "labelsPath": project_relative(self.settings, labels),
            "symbolsFile": project_relative(self.settings, pilot) if pilot.is_file() else None,
            "horizons": list(facts.horizons),
            "start": str(facts.days[0].date()),
            "end": str(facts.days[-1].date()),
            "rows": facts.rows,
            "symbols": len(facts.symbols),
        }

    # ------------------------------------------------------------------
    # pre-flight: everything the pipeline is known to refuse, before it costs
    # an hour to find out
    # ------------------------------------------------------------------

    def validate(self, draft: StrategyDraft) -> dict[str, Any]:
        issues: list[dict[str, Any]] = []

        def add(code: str, title: str, detail: str, *, blocking: bool = True, **evidence: Any) -> None:
            issue = {"code": code, "severity": "blocking" if blocking else "warning", "title": title, "detail": detail}
            issues.append({**issue, "evidence": evidence} if evidence else issue)

        unwritten = [
            label for label, text, shortest in (
                ("名称", draft.name, 1),
                ("研究假设", draft.hypothesis, _MIN_STATEMENT),
                ("放弃条件", draft.invalidation_criteria, _MIN_STATEMENT),
            ) if len(text.strip()) < shortest
        ]
        if unwritten:
            add(
                "statement_missing", "还没有写清要验证什么",
                f"请填写{'、'.join(unwritten)}。假设和放弃条件至少 {_MIN_STATEMENT} 个字；看到结果之后再写就没有意义了。",
            )
        paths = self._check_inputs(draft, add)
        pilot = self._pilot_codes(draft, paths, add)
        labels = self._check_labels(draft, paths.get("labelsPath"), pilot, add)
        evaluation = None
        if labels is not None:
            if labels.rows or pilot is None:     # none of the listed stocks: _check_scope says so
                evaluation = self._check_evaluation(draft, labels, add)
            self._check_scope(draft, pilot, labels, add)
        self._check_preferences(draft, paths, add)

        issues.sort(key=lambda issue: issue["severity"] != "blocking")
        valid = not any(issue["severity"] == "blocking" for issue in issues)
        return {
            "councilProtocolVersion": COUNCIL_PROTOCOL_VERSION,
            "councilPolicyFingerprint": COUNCIL_POLICY_FINGERPRINT,
            "valid": valid,
            "issues": issues,
            "evaluation": evaluation,
            "availableHorizons": list(labels.horizons) if labels else [],
            "launch": {
                "jobType": "strategy-pipeline",
                "commandId": "run-full-real-training-v7",
                "parameters": self.launch_parameters(draft),
                "armed": draft.human_approved and valid,
            },
            "decisionCouncil": _council(draft, issues),
        }

    def _check_inputs(self, draft: StrategyDraft, add: AddIssue) -> dict[str, Path]:
        inputs = {
            "marketPanelPath": draft.market_panel_path,
            "labelsPath": draft.labels_path,
            "sectorMapPath": draft.sector_map_path,
            "synthesizedFactorsPath": draft.synthesized_factors_path,
            "fundamentalsRoot": draft.fundamentals_root,
            "valuationPath": draft.valuation_path,
            "disclosuresPath": draft.disclosures_path,
            "minutePanelPath": draft.minute_panel_path,
            "universeSymbolsFile": draft.universe_symbols_file if draft.universe_scope == "pilot" else None,
        }
        paths: dict[str, Path] = {}
        for key, value in inputs.items():
            if not value:
                continue
            try:
                path = input_path(self.settings, value)
            except ValueError:
                add("input_unsafe", f"{_INPUT_LABELS[key]}不能从这里读", "只能读 runtime 目录里的数据文件，盲测和归档除外。", field=key)
                continue
            if path.exists():
                paths[key] = path
            else:
                # The job runner refuses any missing path, optional or not.
                add("input_missing", f"{_INPUT_LABELS[key]}不存在", value, field=key)
            if _input_family(value) == "v7":
                required = key in {"marketPanelPath", "labelsPath"}
                add(
                    "legacy_input",
                    f"{_INPUT_LABELS[key]}来自旧数据",
                    "这份数据已被证伪，用它得到的结果一律作废。" if required
                    else "旧数据没有认证，可能含有当时还不知道的信息。",
                    blocking=required, field=key,
                )
        # Row sets, adjustment and calendars differ between builds.
        families = {_input_family(draft.market_panel_path), _input_family(draft.labels_path)}
        if len(families) > 1 and None not in families:
            add("input_lineage_mismatch", "行情和标签不是同一次构建", "标签必须由同一份行情面板算出来。")
        return paths

    @staticmethod
    def _pilot_codes(draft: StrategyDraft, paths: dict[str, Path], add: AddIssue) -> frozenset[str] | None:
        """The stocks of a pilot run; None for the whole market, or for a list that names none."""
        if draft.universe_scope != "pilot":
            return None
        try:
            asked = stock_codes(draft.universe_symbols, paths.get("universeSymbolsFile"))
        except ValueError as exc:
            add("pilot_unreadable", "股票清单读不懂", str(exc))
            return None
        if not asked:
            add("pilot_empty", "还没有选股票", "请填股票代码，或给出一份清单文件。")
            return None
        return frozenset(asked)

    @staticmethod
    def _check_labels(
        draft: StrategyDraft, path: Path | None, pilot: frozenset[str] | None, add: AddIssue,
    ) -> LabelsFile | None:
        """The labels of the stocks that take part: a pilot can start and end later than the file."""
        if path is None:
            return None
        try:
            labels = read_labels(path, pilot)
        except Exception as exc:  # noqa: BLE001 - any unreadable file is one finding
            add("labels_unreadable", "标签文件读不出来", f"{type(exc).__name__}。请改用认证标签。")
            return None
        if not labels.stamped:
            add("labels_unstamped", "标签没有写明计算口径", "数据集构建会拒绝它。请改用认证标签。")
        requested = _horizons(draft)
        missing = [horizon for horizon in requested if horizon not in labels.horizons]
        if missing:
            add(
                "missing_horizons", "标签里没有这些周期",
                f"缺少 {_days(missing)}，现有 {_days(labels.horizons)}。",
                missing=missing, available=list(labels.horizons),
            )
        undated = sorted(set(requested) - set(missing) - set(labels.measured_ends))
        if undated and windows_near_the_end(
            pd.DataFrame({"trade_date": labels.days}).assign(**{f"forward_return_{h}d": 0.0 for h in undated})
        ):
            add(
                "labels_without_end_dates", "标签没有写明结束日期",
                f"{_days(undated)}的标签没有结束日期，无法证明它们没用到盲测期的价格。运行会在建完数据集之后中止。",
            )
        elif undated and draft.model == "ft_transformer":
            add(
                "label_end_missing", "这份标签训练不了 FT-Transformer",
                "它要靠每个标签的结束日期隔离验证数据，这份标签没有记录。运行会在建完数据集之后失败。",
            )
        return labels

    def _check_evaluation(self, draft: StrategyDraft, labels: LabelsFile, add: AddIssue) -> dict[str, Any] | None:
        """The days this run would be judged on: the last ones it keeps.

        The pipeline leaves out every label that could read a price of a sealed window
        (``exclude_blinded_rows``). A label is bought at the next close and sold
        ``horizon`` closes later, so the last days before a window go too.
        """
        from quantagent.training.splitters import WalkForwardSplitConfig, split_walk_forward

        horizons = _horizons(draft)
        purge = max(blended_horizons(horizons, method=draft.horizon_blend_method, primary_horizon=draft.primary_horizon))
        required = _required_oos_days(draft.selection_min_oos_days, draft.selection_min_holdout_days, purge)
        requested = draft.n_splits * OOS_DAYS_PER_FOLD
        minimum = -(-required // OOS_DAYS_PER_FOLD)
        hold = 1 + max(horizons)
        # The calendar may start later, or be missing: the days of the file are sessions too.
        sessions = pd.DatetimeIndex(read_sessions(self.settings.runtime_root)[0]).union(labels.days)
        days, cutoff = labels.usable_days(horizons), last_clean_date(labels.days.min()) if len(labels.days) else None
        if cutoff is not None:
            settled = sessions[sessions <= cutoff]
            days = days[days <= settled[-1 - hold]] if len(settled) > hold else days[:0]
        folds = split_walk_forward(pd.DataFrame({"trade_date": days}), config=WalkForwardSplitConfig(
            n_splits=draft.n_splits,
            valid_size_days=OOS_DAYS_PER_FOLD,
            min_train_days=_MIN_TRAIN_DAYS,
            embargo_days=_EMBARGO_DAYS,
            purge_days=max(horizons),
            mode=draft.split_mode,
        )) if len(days) else []
        achieved = len(folds) * OOS_DAYS_PER_FOLD
        if requested < required:
            add(
                "insufficient_oos_days", "滚动折数不够",
                f"{draft.n_splits} 折共 {requested} 个评估交易日；挑选组合、隔开 {purge} 天再最终验收，共需要 {required} 天，至少 {minimum} 折。",
                projectedDays=requested, requiredDays=required, minimumSplits=minimum,
            )
        elif achieved < requested:
            sealed = f"（{cutoff.date()} 之后是盲测期，不能用）" if cutoff is not None and labels.days.max() > cutoff else ""
            add(
                "panel_too_short", "标签覆盖的时间太短",
                f"标签有 {len(days)} 个可用交易日{sealed}，只排得下 {len(folds)} 折共 {achieved} 天，少于要求的 {draft.n_splits} 折。"
                "请换用时间更长的标签，或去掉较长的预测周期。",
                achievedDays=achieved, requiredDays=required,
            )
        if not folds:
            return None
        end = folds[-1].valid_dates[1]
        exits = sessions[sessions > end]
        return {
            "start": str(folds[0].valid_dates[0].date()), "end": str(end.date()), "days": achieved,
            "readsUntil": str(exits[hold - 1].date()) if len(exits) >= hold else None,
        }

    @staticmethod
    def _check_scope(draft: StrategyDraft, pilot: frozenset[str] | None, labels: LabelsFile, add: AddIssue) -> None:
        """How many stocks take part, and whether this machine can hold them."""
        import psutil

        from quantagent.cli.v7_train import DATASET_BUILD_BYTES_PER_ROW, DATASET_BUILD_MEMORY_HEADROOM

        count = len(labels.symbols)
        if draft.universe_scope == "pilot":
            if pilot is None:
                return
            absent = f"另有 {len(pilot) - count} 只不在标签里。" if len(pilot) > count else ""
            if not count:
                add("pilot_empty", "清单里的股票都不在标签里", "请检查代码格式，例如 600519.SH。")
                return
            add("pilot_scope", "只用一部分股票", f"结论只对这 {count} 只股票成立，不能外推到全市场。{absent}", blocking=False)
        crowded = sorted({top_k for top_k in draft.top_k_candidates if count < top_k * _MIN_SELECTION_PRESSURE})
        if crowded:
            add(
                "selection_pressure", "可选股票太少",
                f"持仓 {'、'.join(map(str, crowded))} 只的方案会被拒绝：可选股票至少要是持仓的 {_MIN_SELECTION_PRESSURE} 倍，现在有 {count} 只。",
                blocking=len(crowded) == len(set(draft.top_k_candidates)),
                crowded=crowded,
            )
        needed = labels.rows * DATASET_BUILD_BYTES_PER_ROW
        machine = psutil.virtual_memory().total * DATASET_BUILD_MEMORY_HEADROOM
        if needed > machine:
            add(
                "insufficient_memory", "这台机器内存不够",
                f"为 {count} 只股票构建训练数据约需 {needed / 2**30:.0f} GiB，本机能用的约 {machine / 2**30:.0f} GiB。"
                f"请先用不超过 {int(count * machine / needed)} 只股票。",
            )

    @staticmethod
    def _check_preferences(draft: StrategyDraft, paths: dict[str, Path], add: AddIssue) -> None:
        panel = paths.get("marketPanelPath")
        if not draft.benchmark_symbol:
            if draft.objective_weights.excess_return > 0:
                add("benchmark_missing", "没有基准，算不了超额", "给超额设了权重，但没有选基准。")
        elif panel is not None and panel.is_file() and _panel_contains_symbol(panel, draft.benchmark_symbol) is False:
            add(
                "benchmark_absent", "行情面板里没有这个基准",
                f"{draft.benchmark_symbol} 不在所选面板里，面板通常只有个股。运行会在训练之后的组合阶段中止。",
            )
        if draft.candidate_count() < 2:
            add("too_few_candidates", "至少要有两个候选组合", "过拟合检验是在候选之间比较，请至少给两个持仓数量。")
        if "fundamental" in draft.stock_selection_modes and "fundamentalsRoot" not in paths:
            baseline = "none" in draft.stock_selection_modes
            add(
                "fundamentals_missing", "基本面预筛没有数据",
                "没有财务数据，做预筛的方案都会失败，只剩不预筛的方案。" if baseline
                else "没有财务数据，做预筛的方案都会失败，也没有别的方案可选。",
                blocking=not baseline,
            )

    def identity(self, draft: StrategyDraft) -> str:
        """The strategy a draft belongs to; an unnamed draft never joins another one.

        Ids come from the ASCII part of the name, so two Chinese names used to
        become versions of the same strategy.
        """
        if draft.id:
            return draft.id
        slug = self._slug(draft.name)
        directory = self._strategy_dir(slug)
        versions = self._versions(directory) if directory else []
        if slug != "strategy" and (not versions or versions[0]["name"] == draft.name):
            return slug
        return f"{slug[:41]}-{sha256(draft.name.encode('utf-8')).hexdigest()[:6]}"

    def save(self, draft: StrategyDraft) -> dict[str, Any]:
        if not draft.name.strip():
            raise ValueError("请先给策略起个名字。")
        validation = self.validate(draft)
        strategy_id = self.identity(draft)
        strategy_dir = self.root / strategy_id
        strategy_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        version = now.strftime("%Y%m%dT%H%M%S%fZ")
        payload = {
            "schemaVersion": "quantagent.strategy.v1",
            "id": strategy_id,
            "version": version,
            "createdAt": now.isoformat(timespec="seconds"),
            "trustClass": "research_only",
            "draft": draft.model_dump(by_alias=True),
            "validation": validation,
        }
        content = json.dumps(payload, ensure_ascii=False, indent=2)
        payload["contentHash"] = sha256(content.encode("utf-8")).hexdigest()
        path = strategy_dir / f"{version}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._public(payload, path)

    @staticmethod
    def new_run_dir(strategy_id: str) -> str:
        """Where one run writes everything, its training dataset included."""
        return f"runtime/reports/strategy_studio/{strategy_id}/runs/run_{uuid4().hex[:12]}"

    @staticmethod
    def launch_parameters(draft: StrategyDraft) -> dict[str, Any]:
        parameters: dict[str, Any] = {
            "market_panel_path": draft.market_panel_path,
            "labels_path": draft.labels_path,
            "factor_library": draft.factor_library,
            "model": draft.model,
            "horizons": draft.horizons,
            "primary_horizon": draft.primary_horizon,
            "horizon_blend_method": draft.horizon_blend_method,
            "split_mode": draft.split_mode,
            "n_splits": draft.n_splits,
            "require_gpu": draft.require_gpu,
            "top_k": draft.top_k,
            "top_k_candidates": draft.top_k_candidates,
            "stock_selection_modes": draft.stock_selection_modes,
            "fundamental_selection_mode": draft.fundamental_selection_mode,
            "fundamental_selection_threshold": draft.fundamental_selection_threshold,
            "fundamental_blend_weight": draft.fundamental_blend_weight,
            "fundamental_threshold_candidates": draft.fundamental_threshold_candidates,
            "fundamental_blend_candidates": draft.fundamental_blend_candidates,
            "selection_max_candidates": draft.selection_max_candidates,
            "selection_min_oos_days": draft.selection_min_oos_days,
            "selection_min_holdout_days": draft.selection_min_holdout_days,
            "max_pbo": draft.max_pbo,
            "min_dsr_probability": draft.min_dsr_probability,
            "max_spa_pvalue": draft.max_spa_pvalue,
            "factor_screening_mode": draft.factor_screening_mode,
            "do_t_mode": draft.do_t_mode,
            "max_weight_per_name": draft.max_weight_per_name,
            "max_sector_weight": draft.max_sector_weight,
            "max_turnover": draft.max_turnover,
            "objective": draft.objective,
            "weighting": draft.weighting,
            "initial_cash": draft.initial_cash,
            "objective_excess_weight": draft.objective_weights.excess_return,
            "objective_annual_weight": draft.objective_weights.annual_return,
            "objective_drawdown_weight": draft.objective_weights.drawdown_control,
            "acceptance_max_drawdown": draft.risk_limits.max_drawdown,
            "acceptance_min_sharpe": draft.risk_limits.min_sharpe,
        }
        optional = {
            "sector_map_path": draft.sector_map_path,
            "synthesized_factors_path": draft.synthesized_factors_path,
            "benchmark_symbol": draft.benchmark_symbol,
            "fundamentals_root": draft.fundamentals_root,
            "valuation_path": draft.valuation_path,
            "disclosures_path": draft.disclosures_path,
            "minute_panel_path": draft.minute_panel_path,
        }
        if draft.universe_scope == "pilot":
            optional |= {"symbols": draft.universe_symbols, "symbols_file": draft.universe_symbols_file}
        parameters.update({key: value for key, value in optional.items() if value})
        return parameters

    def _public(self, payload: dict[str, Any], path: Path) -> dict[str, Any]:
        return {
            "id": payload["id"],
            "version": payload["version"],
            "name": payload["draft"]["name"],
            "createdAt": payload["createdAt"],
            "trustClass": payload["trustClass"],
            "contentHash": payload.get("contentHash"),
            "path": project_relative(self.settings, path),
            "valid": bool(payload.get("validation", {}).get("valid")),
            "humanApproved": bool(payload["draft"].get("humanApproved")),
            "draft": payload["draft"],
        }

    @staticmethod
    def _slug(value: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", value.strip()).strip("-").lower()
        return (slug or "strategy")[:48]


def _horizons(draft: StrategyDraft) -> list[int]:
    return sorted({int(value) for value in draft.horizons.split(",")})


def _days(horizons: Iterable[int]) -> str:
    return f"{'、'.join(map(str, horizons))} 天"


def _council(draft: StrategyDraft, issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The same issues, by the Council v2 role that answers for them."""
    roles = []
    for role in COUNCIL_ROLES:
        relevant = issues if role["id"] == "governance" else [
            issue for issue in issues if issue["code"] in _ROLE_ISSUES.get(role["id"], ())
        ]
        blocking = [issue for issue in relevant if issue["severity"] == "blocking"]
        if blocking:
            status = "blocked"
        elif role["id"] == "governance":
            status = "approved" if draft.human_approved else "waiting"
        else:
            status = "ready"
        roles.append({
            "id": role["id"],
            "label": role["label"],
            "veto": bool(role["veto"]),
            "status": status,
            "finding": next((issue["title"] for issue in (*blocking, *relevant)), ""),
        })
    return roles


def _gate_value(result: dict[str, Any], name: str) -> Any:
    gates = (result.get("acceptance") or {}).get("gates") or []
    return next((gate["actual"] for gate in gates if gate["name"] == name), None)


def _input_family(path: str | None) -> str | None:
    """Which data build an input path belongs to (e.g. 'gold/full_universe', 'v7').

    Used only to refuse mixing a market panel and labels from different builds.
    """
    if not path:
        return None
    parts = Path(str(path)).as_posix().split("/")
    try:
        index = parts.index("data")
    except ValueError:
        return None
    rest = parts[index + 1:]
    if not rest:
        return None
    if rest[0] == "gold" and len(rest) > 1:
        return f"gold/{rest[1]}"
    return rest[0]
