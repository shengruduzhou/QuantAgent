from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import stat as stat_module
from threading import RLock, Thread
import time
from typing import Any, Callable, TypeVar

from services.quant_api.config import CLOSED_SUBTREES, ApiSettings, project_relative, stable_id
from services.quant_api.runtime_indexer.contracts import UNCLASSIFIED, ManifestLookup, resolve_artifact_contract


logger = logging.getLogger(__name__)
_Made = TypeVar("_Made")

CACHE_SCHEMA_VERSION = 7

#: After a walk that failed no other starts for this long. Each request started one, and a page that hears of a newer list asks every two seconds.
RETRY_AFTER_SECONDS = 60

#: Runtime subtrees the index never enters.
EXCLUDED_SUBTREES = frozenset({
    *(path.as_posix() for path in CLOSED_SUBTREES),
    # Vendor binary stores with one directory per symbol.
    "data/raw/qlib/cn_data",
    "data/raw/qlib/cn_data_1min",
    "data/u0/second_source/unpacked",
})
_EXCLUDED_NAMES = frozenset({"node_modules", "__pycache__", "feature_cache", "outcome_cache"})
#: Left by running processes: locks and SQLite's working files hold no result.
_EXCLUDED_ENDINGS = (".lock", "-shm", "-wal")

#: A directory holding more files than this is one sharded dataset (one file per
#: symbol or per day) and is listed as a single entry with its file count.
SHARD_THRESHOLD = 100


@dataclass
class IndexedArtifact:
    id: str
    kind: str
    name: str
    path: str
    sizeBytes: int
    modifiedAt: str
    runId: str | None = None
    horizon: str | None = None
    rows: int | None = None
    dateStart: str | None = None
    dateEnd: str | None = None
    trustClass: str = UNCLASSIFIED
    validationStatus: str = "unverified"
    manifestPath: str | None = None
    producer: str | None = None
    upstreamPaths: list[str] = field(default_factory=list)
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
        #: When the last walk behind a request failed (`time.monotonic`); None after one that went through.
        self._failed_at: float | None = None
        #: Bumped by invalidate(); a rebuild whose walk started before the bump
        #: cannot have seen the new artifacts, so it must not mark the index fresh.
        self._generation = 0
        self._artifacts: list[dict] = []
        #: When the served list was made; 0.0 without one.
        self._indexed_at = 0.0
        #: Something was written since: the list is served, and the next scan makes another.
        self._stale = False

    def scan(self, *, force: bool = False) -> list[dict]:
        if not force:
            with self._lock:
                if not self._artifacts:
                    self._load_cache()
                if self._artifacts:
                    if not self._stale and time.time() - self._indexed_at < self.settings.index_ttl_seconds:
                        return list(self._artifacts)
                    if self.settings.index_background_refresh:
                        # Stale-while-revalidate: answer now, rebuild once behind.
                        self._refresh_in_background()
                        return list(self._artifacts)
        return self._rebuild()

    def _refresh_in_background(self) -> None:
        if self._refreshing or (self._failed_at is not None and time.monotonic() - self._failed_at < RETRY_AFTER_SECONDS):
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
            except Exception:
                self._failed_at = time.monotonic()
                logger.exception("the runtime index could not be rebuilt; the last one stays, and the next try is in %d s at the earliest", RETRY_AFTER_SECONDS)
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
                self._artifacts, self._indexed_at, self._failed_at = artifacts, time.time(), None
                # Invalidated mid-walk (Round 31 V-02): serve what we have but
                # stay stale so the next scan rebuilds again.
                self._stale = self._generation != generation
                if not self._stale:
                    self._write_cache()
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
                and not name.startswith(".")                # still being written, or left by a program that was killed while it wrote
                and directory / name not in internal
                and (directory / name).relative_to(runtime).as_posix() not in EXCLUDED_SUBTREES
            ]
            files = [name for name in files if not name.endswith(_EXCLUDED_ENDINGS)]
            logical = (Path("runtime") / directory.relative_to(runtime)).as_posix()
            if len(files) > SHARD_THRESHOLD:
                artifacts.append(self._shards(directory, logical, files))
                continue
            artifacts.extend(
                self._file(directory / name, f"{logical}/{name}", manifests) for name in files
            )
        artifacts.sort(key=lambda item: (item.modifiedAt, item.path, item.name), reverse=True)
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
                sizeBytes=0,
                modifiedAt="",
                validationStatus="invalid",
                issues=[{"code": "index_error", "message": f"读不到这个文件：{exc}", "recoverable": True}],
            )
        return IndexedArtifact(
            id=stable_id("artifact", relative),
            kind=_canonical_declared_kind(contract.kind) or _classify(relative, path.name),
            name=path.name,
            path=relative,
            sizeBytes=int(info.st_size),
            modifiedAt=_iso(info.st_mtime),
            runId=contract.runId or _run_id(relative),
            horizon=contract.horizon or _horizon(relative),
            rows=contract.rows,
            dateStart=contract.dateStart,
            dateEnd=contract.dateEnd,
            trustClass=contract.trustClass,
            validationStatus=contract.validationStatus,
            manifestPath=contract.manifestPath,
            producer=contract.producer,
            upstreamPaths=contract.upstreamPaths,
            issues=contract.issues,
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
                self._stale = True
                self._refresh_in_background()
                return
            self._artifacts = []
            self._indexed_at = 0.0
            if self.cache_path.exists():
                self.cache_path.unlink()

    def read(self, make: Callable[[], _Made]) -> tuple[_Made, dict[str, Any]]:
        """What ``make`` reads from this index, and what to say beside it: from when the index is, whether a newer one is
        being built or came meanwhile, and else whether the last attempt to build one failed."""
        self.scan()  # a walk that a reader has to wait for happens here, not between the two looks at the clock
        before = self.indexed_at
        made = make()
        # In this order: a walk that ends between the two has already left its time.
        refreshing = self.refreshing or self.indexed_at != before
        return made, {"indexedAt": before, "refreshing": refreshing, "refreshFailed": not refreshing and self._failed_at is not None}

    @property
    def refreshing(self) -> bool:
        """Whether a newer list is being built behind the one that is served."""
        return self._refreshing

    @property
    def indexed_at(self) -> str | None:
        with self._lock:
            return _iso(self._indexed_at) if self._indexed_at else None

    def _load_cache(self) -> None:
        """Restore the last persisted index, whatever its age. What was written while no service ran is not in it, so it is
        served and never taken for fresh."""
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
                return
            indexed_at = float(payload["indexed_at_epoch"])
            self._artifacts = list(payload["artifacts"])
            self._indexed_at, self._stale = indexed_at, True
        except (OSError, ValueError, TypeError, KeyError):
            return

    def _write_cache(self) -> None:
        """For the next start of the service. The list is right without it, so a full disk is no failed walk."""
        payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "indexed_at_epoch": self._indexed_at,
            "artifacts": self._artifacts,
        }
        temp = self.cache_path.with_suffix(".tmp")
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            temp.replace(self.cache_path)
        except OSError:
            logger.warning("the runtime index could not be saved; the next start of the service reads the folder again", exc_info=True)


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
