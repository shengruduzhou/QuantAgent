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


CACHE_SCHEMA_VERSION = 5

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
        run_id: str | None = None,
        horizon: str | None = None,
        modified_after: str | None = None,
    ) -> list[dict]:
        """Matching entries, newest first."""
        needle = (query or "").lower()
        return [
            item for item in self.scan()
            if (not kind or item["kind"] == kind)
            and needle in item["path"].lower()
            and (not run_id or item["runId"] == run_id)
            and (not horizon or item["horizon"] == horizon)
            and (not modified_after or item["modifiedAt"] >= modified_after)
        ]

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

    @property
    def indexed_at(self) -> str | None:
        with self._lock:
            return _iso(self._indexed_at) if self._indexed_at else None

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
        "backtest", "model", "prediction", "target_weights", "factor",
        "risk", "do_t", "log", "dataset", "report", "manifest",
    }
    if normalized in direct:
        return normalized
    prefixes = {
        "backtest": "backtest",
        "model": "model",
        "prediction": "prediction",
        "factor": "factor",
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
