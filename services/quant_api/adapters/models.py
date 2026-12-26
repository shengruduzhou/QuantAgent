"""Models that left a training record, and what that record says about them.

Binary files are never opened; only the metadata beside them is read. A loose
binary without a training record is an artifact and stays in the runtime
catalogue: a pickled score table used to be listed here as a model.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from services.quant_api.adapters.standing import pipeline_inputs, quarantine_overlap, ran_on_fixed_clock, standing
from services.quant_api.adapters.utils import read_json, require_relative_path
from services.quant_api.config import ApiSettings, safe_project_path, stable_id

#: Evaluation keys worth reading, with their label and unit, in display order.
#: Everything else a run wrote (batch size, GPU memory, seeds) stays in its file.
_METRICS: dict[str, tuple[str, str]] = {
    "rank_ic_mean": ("Rank IC 均值", "number"),
    "ICIR": ("ICIR", "number"),
    "hit_rate": ("命中率", "ratio"),
    "annualized_return": ("年化收益", "ratio"),
    "annualised_return": ("年化收益", "ratio"),
    "strict_policy.ann": ("年化收益", "ratio"),
    "strict_annualized": ("年化收益", "ratio"),
    "strict_passive_holdband.ann": ("对照组合年化", "ratio"),
    "bench_ann": ("基准年化", "ratio"),
    "excess_return_after_costs": ("扣成本后的超额", "ratio"),
    "total_return": ("总收益", "ratio"),
    "strict_policy.total": ("总收益", "ratio"),
    "strict_total": ("总收益", "ratio"),
    "max_drawdown": ("最大回撤", "drawdown"),
    "strict_policy.maxDD": ("最大回撤", "drawdown"),
    "strict_maxDD": ("最大回撤", "drawdown"),
    "sharpe": ("Sharpe", "number"),
    "annualised_sharpe": ("Sharpe", "number"),
    "strict_policy.sharpe": ("Sharpe", "number"),
    "strict_sharpe": ("Sharpe", "number"),
    "turnover": ("日均换手", "ratio"),
    "mean_daily_turnover_policy": ("日均换手", "ratio"),
    "evaluated_days": ("评估交易日", "count"),
    "n_fills": ("成交笔数", "count"),
    "executed_legs": ("成交笔数", "count"),
}


@dataclass(frozen=True)
class _Model:
    summary: dict[str, Any]
    #: Everything that belongs to the model, for the file list.
    files: tuple[Path, ...]
    #: The measured block of the evaluation record.
    evaluation: dict[str, Any]
    curve: tuple[dict[str, Any], ...] = ()


class ModelAdapter:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self._models: dict[str, _Model] = {}
        self._discovery = Lock()
        #: Registry records whose training directory is gone or outside the
        #: project (test runs used to register here). Counted, never listed.
        self.registrations_without_artifact = 0

    def list(self) -> list[dict[str, Any]]:
        # Built privately and published once: a concurrent lookup must never see
        # a half-filled index and answer 404 for a model that exists.
        with self._discovery:
            self.registrations_without_artifact = 0
            models = [*self._deep(), *self._registered(), *self._policies(), *self._do_t()]
            self._models = {model.summary["id"]: model for model in models}
        return sorted((model.summary for model in models), key=lambda item: (item["createdAt"], item["id"]), reverse=True)

    def detail(self, model_id: str) -> dict[str, Any]:
        if model_id not in self._models:
            self.list()
        model = self._models[model_id]
        return {
            **model.summary,
            "metrics": _metrics(model.evaluation),
            "trainingCurve": list(model.curve),
            "files": [{
                "path": require_relative_path(self.settings, path),
                "sizeBytes": path.stat().st_size,
                "modifiedAt": _written_at(path),
            } for path in model.files if path.exists()],
        }

    def _deep(self) -> Iterator[_Model]:
        """FT-Transformer runs: ``<run>/<horizon>/ft`` beside its own backtest."""
        for metrics_path in self.settings.runtime_root.glob("reports/**/ft/ft_transformer_metrics.json"):
            directory, run = metrics_path.parent, metrics_path.parent.parent
            config, schema, record, backtest = (_payload(path) for path in (
                directory / "ft_transformer_config.json", directory / "ft_transformer_feature_schema.json",
                metrics_path, run / "backtest" / "metrics.json"))
            run_config = _payload(run / "run_config.json")
            relative = Path(require_relative_path(self.settings, run))
            yield _Model(
                summary=self._summary(
                    directory,
                    run,
                    name="/".join(part for part in relative.parts if part not in {"runtime", "reports"}),
                    model_type=str(schema.get("architecture") or "ft_transformer"),
                    created_at=_written_at(metrics_path),
                    config=run_config,
                    window=(backtest.get("start_date"), backtest.get("end_date") or run_config.get("test_end")),
                    train=(run_config.get("train_start"), run_config.get("train_end")),
                    horizons=schema.get("horizons") or config.get("horizons"),
                    features=len(schema.get("feature_columns") or config.get("feature_columns") or []) or None,
                    samples=record.get("sample_count"),
                    verdict=None,
                ),
                files=(directory / "ft_transformer.pt", metrics_path, run / "run_config.json",
                       run / "backtest" / "metrics.json", run / "predictions.parquet"),
                evaluation=backtest,
                curve=tuple(
                    {"epoch": row.get("epoch", index), "loss": row.get("loss"), "validationLoss": row.get("val_loss")}
                    for index, row in enumerate(record.get("training_history") or [])
                ),
            )

    def _registered(self) -> Iterator[_Model]:
        for path in self.settings.runtime_root.glob("models/**/registry/*.json"):
            payload = _payload(path)
            if path.name == "latest.json" or not payload.get("model_version"):
                continue
            metadata, metrics = payload.get("metadata") or {}, payload.get("metrics") or {}
            directory = self._training_directory(metadata.get("output_dir"))
            if directory is None:
                self.registrations_without_artifact += 1
                continue
            manifest = _payload(directory / "training_manifest.json")
            window = manifest.get("data_range") or {}
            created_at = str(payload.get("created_at") or manifest.get("created_at") or _written_at(path))
            yield _Model(
                summary=self._summary(
                    path,
                    directory.parent,
                    name=str(payload["model_version"]),
                    model_type=str(metadata.get("model") or "registered_model"),
                    created_at=created_at,
                    config=pipeline_inputs(directory.parent),
                    window=(window.get("start"), window.get("end")),
                    train=(metadata.get("train_start"), metadata.get("train_end")),
                    horizons=metadata.get("horizons"),
                    features=metrics.get("feature_count"),
                    samples=metrics.get("prediction_rows"),
                    verdict=None,
                    timing_canonical=ran_on_fixed_clock(created_at),
                ),
                files=(path, directory / "training_config.json", directory / "acceptance_report.json",
                       directory / "model_coefficients.json"),
                evaluation=_per_date(metrics, metadata.get("horizons")),
            )

    def _training_directory(self, output_dir: object) -> Path | None:
        if not output_dir:
            return None
        try:
            directory = safe_project_path(self.settings, str(output_dir))
        except ValueError:
            return None
        return directory if directory.is_dir() else None

    def _policies(self) -> Iterator[_Model]:
        """Reinforcement-learning policies, judged only on a strict replay.

        ``eval_2026.json`` is the frictionless environment's own claim, which the
        strict evaluation rejects as a basis, so it is never read as a result.
        """
        root = self.settings.runtime_root
        for path in sorted({*root.glob("models/**/policy.zip"), *root.glob("reports/v8/**/policy.zip")}):
            directory = path.parent.parent if path.parent.name == "policy" else path.parent
            record = next((directory / name for name in ("verdict.json", "strict_eval_2026.json")
                           if (directory / name).exists()), None)
            evaluation = _payload(record) if record else {}
            training = _payload(directory / "training_summary.json")
            start, _, end = str(evaluation.get("window") or "").partition("..")
            yield _Model(
                summary=self._summary(
                    directory,
                    directory,
                    name=directory.name,
                    model_type="ppo_policy",
                    created_at=_written_at(path),
                    config={},
                    window=(start or None, end or None),
                    train=(None, evaluation.get("train_end")),
                    horizons=None,
                    features=None,
                    samples=training.get("timesteps") or evaluation.get("timesteps"),
                    verdict=evaluation.get("verdict"),
                ),
                files=(path, *((record,) if record else ()), directory / "training_summary.json"),
                evaluation=evaluation,
            )

    def _do_t(self) -> Iterator[_Model]:
        for path in self.settings.runtime_root.glob("reports/**/do_t_models.joblib"):
            directory = path.parent
            report = _payload(directory / "ev_backtest_report.json")
            evaluation = report.get("metrics") or {}
            yield _Model(
                summary=self._summary(
                    directory,
                    directory,
                    name=directory.name,
                    model_type="do_t_model_bundle",
                    created_at=_written_at(path),
                    config={},
                    window=(None, None),
                    train=(None, None),
                    horizons=None,
                    features=(report.get("diagnostics") or {}).get("feature_count"),
                    samples=report.get("n_train_rows"),
                    verdict=report.get("verdict"),
                ),
                files=(path, directory / "ev_backtest_report.json"),
                # Nothing traded, so its zero hit rate and zero edge measured nothing.
                evaluation={"executed_legs": 0} if evaluation.get("executed_legs") == 0 else evaluation,
            )

    def _summary(
        self, source: Path, run: Path, *, name: str, model_type: str, created_at: str, config: dict[str, Any],
        window: tuple[Any, Any], train: tuple[Any, Any], horizons: Any, features: Any, samples: Any, verdict: Any,
        timing_canonical: bool | None = None,
    ) -> dict[str, Any]:
        relative = require_relative_path(self.settings, source)
        return {
            "id": stable_id("model", relative),
            "name": name,
            "modelType": model_type,
            "createdAt": created_at,
            "trainStart": _day(train[0]),
            "trainEnd": _day(train[1]),
            "evaluationStart": _day(window[0]),
            "evaluationEnd": _day(window[1]),
            "horizons": [int(value) for value in horizons or []],
            "featureCount": None if features is None else int(features),
            "sampleCount": None if samples is None else int(samples),
            "dataset": _relative(self.settings, config.get("dataset_path") or config.get("market_panel_path")),
            "path": relative,
            "runPath": require_relative_path(self.settings, run),
            **standing(source, config=config, verdict=verdict, quarantine_overlap=quarantine_overlap(*window),
                       timing_canonical=timing_canonical),
        }


def _relative(settings: ApiSettings, path: Any) -> str | None:
    if not path:
        return None
    try:
        return require_relative_path(settings, safe_project_path(settings, str(path)))
    except ValueError:
        return str(path)


def _per_date(metrics: dict[str, Any], horizons: Any) -> dict[str, Any]:
    """The trainer counts an evaluation day once per horizon; report real days."""
    days, count = metrics.get("evaluated_days"), len(horizons or [])
    if not days or not count or days % count:
        return {key: value for key, value in metrics.items() if key != "evaluated_days"}
    return {**metrics, "evaluated_days": days // count}


def _payload(path: Path) -> dict[str, Any]:
    payload = read_json(path, None)
    return payload if isinstance(payload, dict) else {}


def _metrics(evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for key, (label, unit) in _METRICS.items():
        value: Any = evaluation
        for part in key.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        rows.append({
            "key": key,
            "label": label,
            "value": -abs(value) if unit == "drawdown" else value,
            "unit": "ratio" if unit == "drawdown" else unit,
        })
    return rows


def _day(value: Any) -> str | None:
    return str(value)[:10] if value else None


def _written_at(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
