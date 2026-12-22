from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat as stat_module
from threading import RLock, Thread
import time
from services.quant_api.config import ApiSettings, project_relative, stable_id
from services.quant_api.runtime_indexer.contracts import ManifestLookup, resolve_artifact_contract
from services.quant_api.runtime_indexer.parsers import parser_for


CACHE_SCHEMA_VERSION = 4

#: Runtime subtrees the index never enters.
EXCLUDED_SUBTREES = frozenset({
    # Orders, fills and scores of the blind-paper window: browsing them would
    # reveal candidate results before the window opens.
    "paper/fresh_blind",
    # Evidence of past audits, not current results.
    "archives",
    # Vendor binary stores with one directory per symbol.
    "data/raw/qlib/cn_data",
    "data/raw/qlib/cn_data_1min",
})
_EXCLUDED_NAMES = frozenset({"node_modules", "__pycache__", "feature_cache", "outcome_cache"})

#: A directory holding more files than this is one sharded dataset (one file per
#: symbol or per day) and is listed as a single entry with its file count.
SHARD_THRESHOLD = 100


@dataclass
class IndexedArtifact:
    id: str
    kind: str
    name: str
    path: str
    extension: str
    sizeBytes: int
    modifiedAt: str
    status: str = "ready"
    parser: str | None = None
    runId: str | None = None
    horizon: str | None = None
    rows: int | None = None
    dateStart: str | None = None
    dateEnd: str | None = None
    schemaVersion: str | None = None
    trustClass: str = "unclassified"
    validationStatus: str = "unverified"
    freshnessStatus: str = "unknown"
    staleReason: str | None = None
    sourceTime: str | None = None
    manifestPath: str | None = None
    contentHash: str | None = None
    declaredKind: str | None = None
    kindSource: str = "path_heuristic"
    runIdSource: str | None = None
    producer: str | None = None
    qualityStatus: str | None = None
    dataAsOf: str | None = None
    upstreamPaths: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=lambda: ["metadata"])
    issues: list[dict] = field(default_factory=list)
    #: More than one when the entry stands for a directory of shards.
    fileCount: int = 1


class RuntimeIndexer:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self.cache_path = settings.cache_root / "runtime_index.json"
        self._lock = RLock()
        self._rebuild_lock = RLock()
        self._refreshing = False
        #: Bumped by invalidate(); a rebuild whose walk started before the bump
        #: cannot have seen the new artifacts, so it must not mark the index fresh.
        self._generation = 0
        self._artifacts: list[dict] = []
        self._indexed_at = 0.0

    def scan(self, *, force: bool = False) -> list[dict]:
        if not force:
            with self._lock:
                if not self._artifacts:
                    self._load_cache()
                if self._artifacts:
                    if time.time() - self._indexed_at < self.settings.index_ttl_seconds:
                        return list(self._artifacts)
                    if self.settings.index_background_refresh:
                        # Stale-while-revalidate: answer now, rebuild once behind.
                        self._refresh_in_background()
                        return list(self._artifacts)
        return self._rebuild()

    def _refresh_in_background(self) -> None:
        if self._refreshing:
            return
        self._refreshing = True

        def run() -> None:
            try:
                while True:
                    with self._lock:
                        generation = self._generation
                    self._rebuild()
                    with self._lock:
                        if self._generation == generation:
                            break
            finally:
                self._refreshing = False

        Thread(target=run, name="runtime-index-refresh", daemon=True).start()

    def _rebuild(self) -> list[dict]:
        # One walk at a time; readers are not blocked by the walk itself.
        with self._rebuild_lock:
            with self._lock:
                generation = self._generation
            artifacts = self._walk()
            with self._lock:
                self._artifacts = artifacts
                if self._generation == generation:
                    self._indexed_at = time.time()
                    self._write_cache()
                else:
                    # Invalidated mid-walk (Round 31 V-02): serve what we have but
                    # stay stale so the next scan rebuilds again.
                    self._indexed_at = 0.0
                return list(self._artifacts)

    def _walk(self) -> list[dict]:
        runtime = self.settings.runtime_root.resolve()
        internal = {self.settings.cache_root.resolve(), self.settings.jobs_root.resolve()}
        manifests = ManifestLookup(runtime)
        artifacts: list[IndexedArtifact] = []
        for root, dirs, files in os.walk(runtime):
            directory = Path(root)
            dirs[:] = [
                name for name in dirs
                if name not in _EXCLUDED_NAMES
                and directory / name not in internal
                and (directory / name).relative_to(runtime).as_posix() not in EXCLUDED_SUBTREES
            ]
            logical = (Path("runtime") / directory.relative_to(runtime)).as_posix()
            if len(files) > SHARD_THRESHOLD:
                artifacts.append(self._shards(directory, logical, files))
                continue
            artifacts.extend(
                self._file(directory / name, f"{logical}/{name}", manifests) for name in files
            )
        artifacts.sort(key=lambda item: item.modifiedAt, reverse=True)
        return [asdict(item) for item in artifacts]

    @staticmethod
    def _shards(directory: Path, relative: str, files: list[str]) -> IndexedArtifact:
        size, modified = 0, 0.0
        for name in files:
            try:
                info = (directory / name).lstat()
            except OSError:  # a writer replaced the shard mid-walk
                continue
            size += info.st_size
            modified = max(modified, info.st_mtime)
        return IndexedArtifact(
            id=stable_id("artifact", relative),
            kind=_classify(f"{relative}/", directory.name),
            name=directory.name,
            path=relative,
            extension="",
            sizeBytes=size,
            modifiedAt=_iso(modified),
            fileCount=len(files),
        )

    def _file(self, path: Path, relative: str, manifests: ManifestLookup) -> IndexedArtifact:
        try:
            info = path.lstat()
            if stat_module.S_ISLNK(info.st_mode):
                # A link may leave the runtime; the shared helper refuses that.
                relative = project_relative(self.settings, path)
                info = path.stat()
            contract = resolve_artifact_contract(path, self.settings, manifests)
        except (OSError, ValueError) as exc:
            return IndexedArtifact(
                id=stable_id("artifact", relative),
                kind="unknown",
                name=path.name,
                path=relative,
                extension=path.suffix.lower(),
                sizeBytes=0,
                modifiedAt="",
                status="error",
                issues=[{"code": "index_error", "message": str(exc), "recoverable": True}],
            )
        declared_kind = _canonical_declared_kind(contract.declaredKind)
        fallback_run_id = _run_id(relative)
        return IndexedArtifact(
            id=stable_id("artifact", relative),
            kind=declared_kind or _classify(relative, path.name),
            name=path.name,
            path=relative,
            extension=path.suffix.lower(),
            sizeBytes=int(info.st_size),
            modifiedAt=_iso(info.st_mtime),
            status=(
                "error" if contract.validationStatus == "invalid"
                else "partial" if contract.freshnessStatus == "stale"
                else "ready"
            ),
            parser=parser_for(path)[0],
            runId=contract.runId or fallback_run_id,
            horizon=contract.horizon or _horizon(relative),
            rows=contract.rows,
            dateStart=contract.dateStart,
            dateEnd=contract.dateEnd,
            schemaVersion=contract.schemaVersion,
            trustClass=contract.trustClass,
            validationStatus=contract.validationStatus,
            freshnessStatus=contract.freshnessStatus,
            staleReason=contract.staleReason,
            sourceTime=contract.sourceTime,
            manifestPath=contract.manifestPath,
            contentHash=contract.contentHash,
            declaredKind=contract.declaredKind,
            kindSource="manifest" if declared_kind else "path_heuristic",
            runIdSource="manifest" if contract.runId else "path_heuristic" if fallback_run_id else None,
            producer=contract.producer,
            qualityStatus=contract.qualityStatus,
            dataAsOf=contract.dataAsOf,
            upstreamPaths=contract.upstreamPaths,
            capabilities=contract.capabilities,
            issues=contract.contractIssues,
        )

    def filter(
        self,
        *,
        kind: str | None = None,
        query: str | None = None,
        extension: str | None = None,
        run_id: str | None = None,
        horizon: str | None = None,
        modified_after: str | None = None,
        modified_before: str | None = None,
        strategy: str | None = None,
        model: str | None = None,
        symbol: str | None = None,
        trust_class: str | None = None,
        validation_status: str | None = None,
        freshness_status: str | None = None,
        capability: str | None = None,
        sort_by: str = "modifiedAt",
        sort_direction: str = "desc",
    ) -> list[dict]:
        items = self.scan()
        if kind:
            items = [item for item in items if item["kind"] == kind]
        if extension:
            normalized = extension if extension.startswith(".") else f".{extension}"
            items = [item for item in items if item["extension"] == normalized]
        if query:
            needle = query.lower()
            items = [item for item in items if needle in item["path"].lower()]
        if run_id:
            items = [item for item in items if str(item.get("runId") or "") == run_id]
        if horizon:
            items = [item for item in items if str(item.get("horizon") or "") == horizon]
        if trust_class:
            items = [item for item in items if str(item.get("trustClass") or "") == trust_class]
        if validation_status:
            items = [item for item in items if str(item.get("validationStatus") or "") == validation_status]
        if freshness_status:
            items = [item for item in items if str(item.get("freshnessStatus") or "") == freshness_status]
        if capability:
            items = [item for item in items if capability in item.get("capabilities", [])]
        if modified_after:
            items = [item for item in items if item.get("modifiedAt", "") >= modified_after]
        if modified_before:
            items = [item for item in items if item.get("modifiedAt", "") <= modified_before]
        for value in (strategy, model, symbol):
            if value:
                needle = value.lower()
                items = [
                    item for item in items
                    if needle in " ".join([
                        str(item.get("path") or ""),
                        str(item.get("runId") or ""),
                        str(item.get("horizon") or ""),
                    ]).lower()
                ]
        sort_fields = {"modifiedAt", "sizeBytes", "name", "kind", "runId", "trustClass", "validationStatus"}
        resolved_sort = sort_by if sort_by in sort_fields else "modifiedAt"
        reverse = sort_direction.lower() != "asc"
        return sorted(
            items,
            key=lambda item: (item.get(resolved_sort) is not None, item.get(resolved_sort) or ""),
            reverse=reverse,
        )

    def get(self, artifact_id: str) -> dict | None:
        return next((item for item in self.scan() if item["id"] == artifact_id), None)

    def invalidate(self) -> None:
        with self._lock:
            self._generation += 1
            if getattr(self.settings, "index_background_refresh", False) and self._artifacts:
                # Keep serving the current index; the next scan refreshes it.
                self._indexed_at = 0.0
                self._refresh_in_background()
                return
            self._artifacts = []
            self._indexed_at = 0.0
            if self.cache_path.exists():
                self.cache_path.unlink()

    def stats(self) -> dict:
        items = self.scan()
        by_kind: dict[str, int] = {}
        by_trust: dict[str, int] = {}
        by_validation: dict[str, int] = {}
        by_freshness: dict[str, int] = {}
        by_capability: dict[str, int] = {}
        by_status: dict[str, int] = {}
        total_size = 0
        for item in items:
            by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
            trust_class = str(item.get("trustClass") or "unclassified")
            validation_status = str(item.get("validationStatus") or "unverified")
            by_trust[trust_class] = by_trust.get(trust_class, 0) + 1
            by_validation[validation_status] = by_validation.get(validation_status, 0) + 1
            freshness_status = str(item.get("freshnessStatus") or "unknown")
            by_freshness[freshness_status] = by_freshness.get(freshness_status, 0) + 1
            status = str(item.get("status") or "unavailable")
            by_status[status] = by_status.get(status, 0) + 1
            for capability in item.get("capabilities", []):
                by_capability[capability] = by_capability.get(capability, 0) + 1
            total_size += int(item["sizeBytes"])
        return {
            "artifactCount": len(items),
            "totalSizeBytes": total_size,
            "byKind": by_kind,
            "byTrust": by_trust,
            "byValidation": by_validation,
            "byFreshness": by_freshness,
            "byCapability": by_capability,
            "byStatus": by_status,
            "runCount": len(self.runs(items=items)),
            "manifestCoverage": (
                sum(bool(item.get("manifestPath")) for item in items) / len(items)
                if items else 0.0
            ),
            "indexedAt": datetime.fromtimestamp(self._indexed_at, tz=timezone.utc).isoformat(),
        }

    def runs(self, *, items: list[dict] | None = None) -> list[dict]:
        grouped: dict[str, list[dict]] = {}
        for item in items if items is not None else self.scan():
            run_id = item.get("runId")
            if run_id:
                grouped.setdefault(str(run_id), []).append(item)

        runs: list[dict] = []
        for run_id, artifacts in grouped.items():
            runs.append({
                "id": run_id,
                "artifactCount": len(artifacts),
                "totalSizeBytes": sum(int(item.get("sizeBytes") or 0) for item in artifacts),
                "kinds": sorted({str(item.get("kind") or "unknown") for item in artifacts}),
                "trustClasses": sorted({str(item.get("trustClass") or "unclassified") for item in artifacts}),
                "validationStatuses": sorted({str(item.get("validationStatus") or "unverified") for item in artifacts}),
                "capabilities": sorted({cap for item in artifacts for cap in item.get("capabilities", [])}),
                "issueCount": sum(len(item.get("issues", [])) for item in artifacts),
                "latestModifiedAt": max(str(item.get("modifiedAt") or "") for item in artifacts),
                "dateStart": min((str(item["dateStart"]) for item in artifacts if item.get("dateStart")), default=None),
                "dateEnd": max((str(item["dateEnd"]) for item in artifacts if item.get("dateEnd")), default=None),
            })
        return sorted(runs, key=lambda item: item["latestModifiedAt"], reverse=True)

    def catalog(self) -> dict:
        items = self.scan()
        return {
            "summary": self.stats(),
            "runs": self.runs(items=items),
            "roots": [project_relative(self.settings, self.settings.runtime_root)],
        }

    def lineage(self, artifact_id: str) -> dict | None:
        items = self.scan()
        artifact = next((item for item in items if item["id"] == artifact_id), None)
        if artifact is None:
            return None

        by_path = {str(item["path"]): item for item in items}
        upstream = []
        for reference in artifact.get("upstreamPaths", []):
            match = by_path.get(reference)
            if match is None:
                candidates = [item for path, item in by_path.items() if path.endswith(f"/{reference}")]
                match = candidates[0] if len(candidates) == 1 else None
            upstream.append({"reference": reference, "artifact": match})

        downstream = [
            item for item in items
            if artifact["path"] in item.get("upstreamPaths", [])
            or any(artifact["path"].endswith(f"/{reference}") for reference in item.get("upstreamPaths", []))
        ]
        unresolved = [edge["reference"] for edge in upstream if edge["artifact"] is None]
        return {
            "artifact": artifact,
            "upstream": upstream,
            "downstream": downstream,
            "status": "complete" if upstream and not unresolved else "partial" if upstream else "undeclared",
            "issues": ([{
                "code": "lineage_reference_unresolved",
                "message": f"{len(unresolved)} declared upstream reference(s) are not indexed",
                "recoverable": True,
            }] if unresolved else []),
        }

    def _load_cache(self) -> None:
        """Restore the last persisted index, whatever its age; scan() judges it."""
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
                return
            indexed_at = float(payload["indexed_at_epoch"])
            self._artifacts = list(payload["artifacts"])
            self._indexed_at = indexed_at
        except (OSError, ValueError, TypeError, KeyError):
            return

    def _write_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "indexed_at_epoch": self._indexed_at,
            "artifacts": self._artifacts,
        }
        temp = self.cache_path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.cache_path)


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


_IC_NAME = re.compile(r"(?:^|_)ic(?:ir)?(?:_|\.|$)")


def _classify(relative: str, name: str) -> str:
    """Best guess from the path when no manifest declares the kind."""
    path, name = relative.lower(), name.lower()
    suffix = Path(name).suffix
    if "manifest" in name:
        return "manifest"
    if "/backtest/" in path or name in {"nav.csv", "pnl.csv", "realized_trades.csv", "failed_orders.csv"}:
        return "backtest"
    if suffix in {".pt", ".pth", ".joblib", ".zip"} or "/models/" in path:
        return "model"
    if "prediction" in name:
        return "prediction"
    if "target_weight" in name or name.startswith("targets_"):
        return "target_weights"
    if path.startswith("runtime/data/"):
        return "log" if suffix in {".log", ".jsonl"} else "dataset"
    if "factor" in path or _IC_NAME.search(name):
        return "factor"
    if "stock_pool" in path or "selection" in path:
        return "selection"
    if "risk" in path or "failed_order" in name:
        return "risk"
    if "do_t" in path or "dot_" in path:
        return "do_t"
    if "/logs/" in path or suffix in {".log", ".jsonl"}:
        return "log"
    if "/reports/" in path or suffix in {".md", ".html"}:
        return "report"
    return "unknown"


def _canonical_declared_kind(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    direct = {
        "backtest", "model", "prediction", "target_weights", "factor", "selection",
        "risk", "do_t", "log", "dataset", "report", "manifest",
    }
    if normalized in direct:
        return normalized
    prefixes = {
        "backtest": "backtest",
        "model": "model",
        "prediction": "prediction",
        "factor": "factor",
        "selection": "selection",
        "risk": "risk",
        "dataset": "dataset",
        "report": "report",
        "target_weight": "target_weights",
    }
    return next((kind for prefix, kind in prefixes.items() if normalized.startswith(prefix)), None)


def _run_id(relative: str) -> str | None:
    parts = Path(relative).parts
    for marker in ("deep", "pipeline", "v89_closed_loop"):
        if marker in parts:
            index = parts.index(marker)
            if index + 1 < len(parts):
                return parts[index + 1]
    if "backtest" in parts:
        index = parts.index("backtest")
        return parts[index - 1] if index > 0 else None
    return None


def _horizon(relative: str) -> str | None:
    for value in ("short_5d", "mid_5d_30d", "long_30d_120d"):
        if value in relative:
            return value
    return None
