"""Which factor formulas exist, and what the certified data says about each.

Formulas come from the code. Evidence comes only from evaluations that declare
the current certified panel and label windows outside the quarantine; anything
else is reported as unused, with the reason, and never as a reading.
"""
from __future__ import annotations

from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import re
from threading import RLock
from typing import Any
from uuid import uuid4

from quantagent.research.trial_ledger import FAMILY_RDAGENT_FACTOR, LEDGER_FILENAME, TrialLedger, TrialLedgerCorruption
from services.quant_api.adapters.certified_panel import read_certified_panel
from services.quant_api.adapters.utils import minus, read_csv_rows, read_json
from services.quant_api.config import CERTIFIED_DATASET, ApiSettings, project_relative, safe_project_path
from services.quant_api.language import factor_notes

_FAMILIES = {
    "alpha101": "Alpha101",
    "cicc_ashare80": "中金量价",
    "cicc_high_freq": "中金微观结构",
    "technical_indicators": "技术指标",
    "gtja191": "国泰君安 191",
}
_REPOSITORY = Path(__file__).resolve().parents[3]
#: ``alpha101`` registers a formula it cannot compute under this prefix.
_PLACEHOLDER = "[placeholder]"

#: What ``scripts/evaluate_full_universe_price_factors.py`` says it does not do.
_CAVEATS = (
    "这是初筛，不是入选：没有扣成本，没有检验衰减和容量，也没有去掉互相重复的因子。",
    "很多因子一起比较，没有按试验次数校正，排在最前面的读数会偏高。",
)
#: What was wrong with the input of a reading (``quantagent.factors.price_inputs``), the lesser fault first.
_FAULTS = {
    "volume": "成交量在送转除权日会跳变，算这个读数时没有调整；影响多大没有量过，要重新评估。",
    "average_price": "算这个读数用的成交均价没有复权，其他价格都复权了，所以它不代表这个因子的定义，要重新评估。",
}
_STATES = ("measured", "not_computable", "unmeasured")


class FactorAdapter:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self._formulas: list[dict[str, Any]] | None = None
        self._review_lock = RLock()

    # ------------------------------------------------------------- library

    def list(self) -> list[dict[str, Any]]:
        """Every formula once. The 80 ``alpha102``.. names are aliases, not factors."""
        if self._formulas is None:
            noted = bool(factor_notes())  # empty while their file is half there: that answer is not kept
            formulas = self._read_formulas()
            if not noted:
                return formulas
            self._formulas = formulas
        return self._formulas

    def get(self, name: str) -> dict[str, Any] | None:
        return next((item for item in self.list() if name in (item["name"], item["alias"])), None)

    def _read_formulas(self) -> list[dict[str, Any]]:
        from quantagent.factors import alpha101, cicc_ashare80, cicc_high_freq, technical_indicators  # noqa: F401
        from quantagent.factors.alpha181 import ALPHA181_CICC_NAME_MAP
        from quantagent.factors.gtja191 import gtja191_names
        from quantagent.factors.registry import default_registry

        formulas = []
        for name, meta in default_registry.metas().items():
            missing = meta.description.startswith(_PLACEHOLDER)
            formulas.append({
                "name": name,
                "alias": ALPHA181_CICC_NAME_MAP.get(name),
                "family": _FAMILIES.get(meta.category or "", meta.category or "其他"),
                **_explained(name),
                **({"description": "代码里没有公式，只登记了名字"} if missing else {}),
                "codeLocation": self._code_location(meta.compute),
                "missingInput": missing,
            })
        formulas.extend({
            "name": name, "alias": None, "family": _FAMILIES["gtja191"], **_explained(name),
            "codeLocation": "src/quantagent/factors/gtja191.py", "missingInput": False,
        } for name in gtja191_names())
        return sorted(formulas, key=lambda item: item["name"])

    def _code_location(self, compute: Any) -> str | None:
        """The file only: most formulas are registered in a loop, whose line says nothing."""
        try:
            return Path(inspect.getsourcefile(compute)).resolve().relative_to(_REPOSITORY).as_posix()
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------ evidence

    def overview(self) -> dict[str, Any]:
        """Every factor with its reading: those that can be quoted first, each group by the size of its rank IC."""
        evaluations, unused = self._evaluations()
        readings: dict[str, dict[str, Any]] = {}
        for evaluation in evaluations:  # newest first: the first reading of a factor stands
            for name, reading in evaluation.pop("readings").items():
                readings.setdefault(name, {**reading, "evaluation": evaluation["id"]})
        panels = {evaluation["id"]: Path(evaluation["dataset"]).parent.name for evaluation in evaluations}
        factors = [_with_reading(item, readings, panels) for item in self.list()]
        faults = (None, *_FAULTS)
        factors.sort(key=lambda item: (_STATES.index(item["state"]), faults.index(item["fault"]), -abs(item["rankIc"] or 0.0), item["name"]))
        return {
            "factors": factors,
            "evaluations": evaluations,
            "unused": unused,
            "caveats": list(_CAVEATS) if evaluations else [],
            "discovery": self._discovery_inputs(),
        }

    def _evaluations(self) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        root = self.settings.runtime_root / "reports" / "factor_evaluation"
        manifest = read_json(self.settings.runtime_root / CERTIFIED_DATASET / "manifest.json", None)
        built = _timestamp((manifest or {}).get("generated"))
        used, unused = [], []
        for path in sorted(root.glob("**/factor_summary.csv"), key=lambda item: (item.stat().st_mtime, str(item)), reverse=True):
            rows = read_csv_rows(path)
            written = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            source = project_relative(self.settings, path)
            reason = _unusable(rows, written, built)
            if reason:
                unused.append({"path": source, "reason": reason})
                continue
            used.append({
                "id": project_relative(self.settings, path.parent),
                "sourcePath": source,
                "evaluatedAt": written.isoformat(timespec="seconds"),
                "horizonDays": _horizon(rows[0]["label"]),
                "dataset": rows[0]["dataset"],
                "readings": {
                    row["factor_name"]: {
                        "rankIc": _number(row.get("rank_ic")),
                        "icir": _number(row.get("rank_icir")),
                        "dates": int(_number(row.get("n_dates")) or 0),
                    }
                    for row in rows if row.get("factor_name")
                },
            })
        return used, unused

    # ----------------------------------------------------------- discovery

    def _discovery_inputs(self) -> dict[str, Any] | None:
        """What a discovery run launched from the workstation reads, or None without a certified panel."""
        panel = read_certified_panel(self.settings)
        if panel is None or panel["marketPanelPath"] is None:
            return None
        ledger = TrialLedger(self.settings.runtime_root / "state" / LEDGER_FILENAME)
        try:
            prior: int | None = ledger.family_count(FAMILY_RDAGENT_FACTOR)
        except TrialLedgerCorruption:
            prior = None
        keys = ("marketPanelPath", "labelsPath", "horizons", "start", "quarantinedFrom", "rows", "symbols")
        return {**{key: panel[key] for key in keys}, "priorTrials": prior}

    def discoveries(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Finished discovery runs, newest first. The job says what data was read; the artifact does not."""
        found = []
        for job in jobs:
            if job["type"] != "factor-discovery" or job["status"] != "succeeded" or not job.get("outputPaths"):
                continue
            directory = safe_project_path(self.settings, job["outputPaths"][0])
            candidates = read_json(directory / "rd_agent_task_feedback.json", None)
            if not isinstance(candidates, list):
                continue
            parameters = job.get("parameters") or {}
            certified = CERTIFIED_DATASET.as_posix() in str(parameters.get("market_panel_path") or "")
            trials = read_json(directory / "trial_ledger.json", None) or {}
            rounds = read_json(directory / "rd_agent_trace.json", None) or []
            standing, reason = (
                ("withdrawn", "输入不是当前认证的面板") if not certified
                else ("unverified", "入选只说明在一段验证数据上显著，还没有独立确认") if any(row.get("decision") is True for row in candidates)
                else ("failed", "没有一个公式过了验证段的门槛")
            )
            found.append({
                "id": job["id"],
                "path": project_relative(self.settings, directory),
                "finishedAt": job.get("finishedAt"),
                "standing": standing,
                "standingReasons": [reason],
                "horizonDays": _horizon(parameters.get("label_column")),
                # The loop falls back to its templates without failing, so what was
                # asked for says nothing: only the trace shows who proposed a round.
                "modelRounds": sum(item.get("source") == "llm" for item in rounds) if parameters.get("use_llm") else None,
                "cumulativeTrials": trials.get("cumulativeTrials"),
                "candidates": [_candidate(row) for row in candidates],
            })
        return found

    # ------------------------------------------------------------- reviews

    def reviews(self, name: str) -> list[dict[str, Any]]:
        factor = self._require(name)
        path = self._review_path()
        if not path.exists():
            return []
        records = []
        with self._review_lock:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("factorName") == factor["name"]:
                records.append(record)
        return sorted(records, key=lambda item: str(item.get("createdAt") or ""), reverse=True)

    def record_review(self, name: str, action: str, note: str) -> dict[str, Any]:
        """Append an opinion. It changes nothing about how the factor is used."""
        factor = self._require(name)
        if action == "approve" and not any(item["state"] == "measured" and not item["fault"] for item in self.overview()["factors"] if item["name"] == factor["name"]):
            raise ValueError("这个因子没有可以引用的读数，不能赞成使用")
        record = {
            "id": f"factor_review_{uuid4().hex[:16]}",
            "factorName": factor["name"],
            "action": action,
            "note": note.strip(),
            "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scope": "research_review",
            "registryMutation": False,
            "liveExecution": False,
        }
        path = self._review_path()
        with self._review_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
        return record

    def _review_path(self) -> Path:
        return self.settings.runtime_root / "governance" / "factor_reviews.jsonl"

    def _require(self, name: str) -> dict[str, Any]:
        factor = self.get(name)
        if factor is None:
            raise KeyError(name)
        return factor


def _explained(name: str) -> dict[str, Any]:
    """What the factor is, its formula, and which quantities a high value goes with. Nobody has explained most factors."""
    note = factor_notes().get(name)
    if note is None:
        return {"description": None, "formula": None, "rises": [], "falls": []}
    return {"description": note["zh"], "formula": note["formula"], **{way: [words[0] for words in note[way].values()] for way in ("rises", "falls")}}


def _unusable(rows: list[dict[str, Any]], written: datetime, built: datetime | None) -> str | None:
    """Why an evaluation cannot be quoted, or None when it can."""
    if not rows:
        return "文件是空的"
    if built is None:
        return "没有当前认证的面板可以对照"
    if any(Path(str(row.get("dataset") or "")).parent.name != CERTIFIED_DATASET.name for row in rows):
        return "没有声明用的是当前认证的面板"
    if any("quarantine-clean" not in str(row.get("domain") or "") for row in rows):
        return "没有声明标签窗口避开了隔离窗"
    if written < built:
        return "评估早于当前认证的面板"
    return None


def _with_reading(formula: dict[str, Any], readings: dict[str, dict[str, Any]], panels: dict[str, str]) -> dict[str, Any]:
    """``fault`` is what was wrong with the input of a reading, ``note`` says it in words, or why there is none. ``panels`` by evaluation."""
    from quantagent.factors.price_inputs import wrong_input

    reading = readings.get(formula["name"]) or readings.get(formula["alias"] or "") or {}
    public = {key: value for key, value in formula.items() if key != "missingInput"}
    base = {**public, "rankIc": None, "icir": None, "dates": 0, "evaluation": None, "fault": None, "note": None, **reading}
    if formula["missingInput"]:
        return {**base, "state": "not_computable", "note": "公式要用行业分类或市值，还没有接入"}
    if base["rankIc"] is not None:
        fault = wrong_input(formula["name"], panels[reading["evaluation"]])
        return {**base, "state": "measured", "fault": fault, "note": _FAULTS.get(fault)}
    if reading:
        return {**base, "state": "not_computable", "note": "评估过，但没有一天凑够 20 只有值的股票"}
    return {**base, "state": "unmeasured"}


#: The loop writes its reasons as English sentences; the last one decides.
_REASONS: tuple[tuple[str, str], ...] = (
    (r"Accepted into the SOTA", "过了全部门槛"),
    (r"already attempted", "公式和之前试过的重复"),
    (r"data unknown at the decision close \((.+)\)", "用到了决策时还不知道的数据：{0}"),
    (r"Execution failed: (.+)", "算不出来：{0}"),
    (r"viable training fitness", "训练段没有预测力"),
    (r"validation execution failed: (.+)", "验证段算不出来：{0}"),
    (r"(?:finite value ratio is below|validation finite ratio)", "有效值太少"),
    (r"validation RankIC (\S+) is below (\S+?)\.?$", "验证段 rank IC {0:.4f}，要求至少 {1:g}"),
    (r"validation ICIR (\S+) is below (\S+)", "验证段 ICIR {0:.2f}，要求至少 {1:g}"),
    (r"IC t-stat (\S+) is below (\S+)", "验证段 t 值 {0:.2f}，要求至少 {1:g}，和噪声分不开"),
    (r"SOTA/reference Spearman correlation (\S+) exceeds", "和本次已入选的因子太像，相关 {0:.2f}"),
    (r"reference Spearman correlation (\S+) exceeds", "和已有因子太像，相关 {0:.2f}"),
)


def _candidate(row: dict[str, Any]) -> dict[str, Any]:
    last = (str(row.get("feedback") or "").strip().splitlines() or [""])[-1]
    reason = last
    for pattern, text in _REASONS:
        if match := re.search(pattern, last):
            values = [value if (number := _number(value)) is None else number for value in match.groups()]
            reason = minus(text.format(*values))
            break
    return {
        "name": row.get("factor_name"),
        "formula": row.get("factor_formulation"),
        "description": row.get("factor_description"),
        "accepted": row.get("decision") is True,
        "trainRankIc": _number(row.get("train_rank_ic")),
        "validationRankIc": _number(row.get("validation_rank_ic")),
        "reason": reason,
    }


def _horizon(label: Any) -> int | None:
    match = re.fullmatch(r"forward_return_(\d+)d", str(label or ""))
    return int(match.group(1)) if match else None


def _timestamp(value: Any) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


__all__ = ["FactorAdapter"]
