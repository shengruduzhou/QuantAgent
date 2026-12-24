from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1
import os
from pathlib import Path

from quantagent.config.paths import quant_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: The one certified research dataset in force (docs/DATA.md).
CERTIFIED_DATASET = Path("data/gold/full_universe_r29")


@dataclass(frozen=True)
class ApiSettings:
    project_root: Path = PROJECT_ROOT
    runtime_root: Path = PROJECT_ROOT / "runtime"
    cache_root: Path = PROJECT_ROOT / "runtime" / "cache" / "quant_ui"
    jobs_root: Path = PROJECT_ROOT / "runtime" / "jobs" / "quant_ui"
    index_ttl_seconds: int = 900
    max_table_rows: int = 1_000
    max_chart_points: int = 10_000
    #: Optional symbol/industry table for the paper venue's industry limit
    #: (env ``QUANTAGENT_PAPER_SECTOR_MAP``). Without it a paper BUY is refused
    #: ``industry_unmeasured`` rather than waved through.
    paper_sector_map: Path | None = None
    #: Serve the last runtime index while a single background thread rebuilds
    #: it, instead of blocking the request that finds it stale (a full rescan
    #: of the ~99 GB runtime took 30-47 s; Round 31 F3). Off by default so
    #: library/test callers keep synchronous, immediately-consistent scans; the
    #: production default_settings() turns it on.
    index_background_refresh: bool = False

    def ensure(self) -> "ApiSettings":
        for path in (self.runtime_root, self.cache_root, self.jobs_root):
            path.mkdir(parents=True, exist_ok=True)
        return self


def default_settings() -> ApiSettings:
    # Respect the canonical QuantAgent storage resolver, including
    # QUANTAGENT_HOME.  The Web control plane must inspect the same runtime
    # that research/training jobs write instead of silently falling back to a
    # repository-local directory.
    paths = quant_paths()
    sector_map = os.environ.get("QUANTAGENT_PAPER_SECTOR_MAP", "").strip()
    return ApiSettings(
        project_root=PROJECT_ROOT,
        runtime_root=paths.home,
        cache_root=paths.cache / "quant_ui",
        jobs_root=paths.home / "jobs" / "quant_ui",
        paper_sector_map=Path(sector_map).expanduser() if sector_map else None,
        index_background_refresh=True,
    ).ensure()


#: Sealed until the blind window opens (scripts/fresh_blind_daily.py). No API
#: code path has a reason to touch these, so the path helper refuses them.
SEALED_RUNTIME_PATHS = (
    Path("paper/fresh_blind/encrypted_performance"),
    Path("paper/fresh_blind/.unblind_key"),
)
#: Never read for a request: orders and scores of the blind-paper window, which
#: would show how the candidates do, and the archive, where past audits keep
#: copies of them.
CLOSED_SUBTREES = (Path("paper/fresh_blind"), Path("archives"))


def safe_project_path(settings: ApiSettings, value: str | Path) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        parts = candidate.parts
        if parts and parts[0] == "runtime":
            candidate = settings.runtime_root.joinpath(*parts[1:])
        else:
            candidate = settings.project_root / candidate
    resolved = candidate.resolve()
    allowed_roots = {
        settings.project_root.resolve(),
        settings.runtime_root.resolve(),
    }
    if not any(resolved == root or root in resolved.parents for root in allowed_roots):
        raise ValueError("path is outside the QuantAgent project and runtime roots")
    for sealed in SEALED_RUNTIME_PATHS:
        blocked = settings.runtime_root.resolve() / sealed
        if resolved == blocked or blocked in resolved.parents:
            raise ValueError("path is sealed by the blind-paper protocol")
    return resolved


def overlaps(first: Path, second: Path) -> bool:
    """Whether one path is the other or contains it."""
    return first == second or first in second.parents or second in first.parents


def input_path(settings: ApiSettings, value: str) -> Path:
    """Where a request may read from: the one rule for every file it names.

    Only the runtime holds data; the rest of the project holds .env and settings.
    """
    path, runtime = safe_project_path(settings, value), settings.runtime_root.resolve()
    if runtime not in path.parents or any(part.startswith(".") for part in path.relative_to(runtime).parts):
        raise ValueError("只能读 runtime 目录里的数据文件。")
    if any(overlaps(path, runtime / closed) for closed in CLOSED_SUBTREES):
        raise ValueError("这里存着盲测的打分和归档，盲测开封前不能读。")
    if len(os.fsencode(path)) > 4095 or any(len(os.fsencode(part)) > 255 for part in path.parts):
        raise ValueError("文件名太长，系统打不开。")
    return path


def project_relative(settings: ApiSettings, path: str | Path) -> str:
    resolved = safe_project_path(settings, path)
    runtime_root = settings.runtime_root.resolve()
    if resolved == runtime_root:
        return "runtime"
    if runtime_root in resolved.parents:
        return (Path("runtime") / resolved.relative_to(runtime_root)).as_posix()
    return resolved.relative_to(settings.project_root.resolve()).as_posix()


def stable_id(prefix: str, value: str) -> str:
    return f"{prefix}_{sha1(value.encode('utf-8')).hexdigest()[:16]}"
