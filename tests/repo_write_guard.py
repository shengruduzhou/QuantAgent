"""Refuse writes inside the repository while the test suite runs.

The suite used to create files under cwd-relative ``runtime/``; run from the
main checkout that is the operator's live data. Two layers:

* an audit hook blocks the write at the call, so the offending test fails and
  nothing reaches disk. It sees every Python-level ``open``, ``mkdir``,
  ``rename`` and ``remove`` of this process, but not native writers (pyarrow)
  or child processes;
* a before/after listing of the tree catches those. It runs in CI, or locally
  with ``QUANTAGENT_TEST_CHECK_TREE=1``; elsewhere cron, the workstation or an
  editor may legitimately change files while the suite runs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_ROOT = str(REPO) + os.sep
#: Interpreter/tool caches, never product output.
_CACHE_PARTS = {"__pycache__", ".pytest_cache", ".git", "node_modules", "quantagent.egg-info"}
_CACHE_NAMES = (".coverage",)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

violations: list[str] = []
_allowed: set[str] = set()
_allowed_prefixes: list[str] = []
_active = False


def _inside(path: object) -> str | None:
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not isinstance(path, (str, os.PathLike)):
        return None
    full = os.path.abspath(os.fspath(path))
    if not full.startswith(_ROOT) or full in _allowed or full.startswith(tuple(_allowed_prefixes)):
        return None
    relative = full[len(_ROOT):]
    parts = relative.split(os.sep)
    if _CACHE_PARTS.intersection(parts) or parts[-1].startswith(_CACHE_NAMES):
        return None
    return relative


def _is_write(event: str, args: tuple) -> object | None:
    """The path a mutating event would touch, or None for reads."""
    if event == "open":
        path, mode, flags = args
        if isinstance(mode, str):
            return path if set(mode) & set("wax+") else None
        return path if isinstance(flags, int) and flags & _WRITE_FLAGS else None
    fds = {"os.mkdir": args[2:3], "os.rename": args[3:4], "os.remove": args[1:2], "os.rmdir": args[1:2]}
    if any(isinstance(fd, int) and fd >= 0 for fd in fds.get(event, ())):
        return None  # relative to a directory handle, not to cwd (shutil.rmtree)
    if event == "os.mkdir":
        # mkdir(exist_ok=True) on an existing directory changes nothing.
        return None if os.path.isdir(args[0]) else args[0]
    if event == "os.rename":
        return args[1]
    if event in ("os.remove", "os.rmdir", "os.truncate"):
        return args[0] if os.path.lexists(args[0]) else None
    return None


def _hook(event: str, args: tuple) -> None:
    if not _active or event not in _EVENTS:
        return
    relative = _inside(_is_write(event, args))
    if relative is None:
        return
    test = os.environ.get("PYTEST_CURRENT_TEST", "outside a test")
    violations.append(f"{event} {relative}  ({test})")
    raise PermissionError(f"tests must not write inside the repository: {event} {relative}")


_EVENTS = frozenset({"open", "os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.truncate"})


def listing() -> dict[str, tuple[int, int]]:
    """Path -> (mtime_ns, size) for the tree the listing layer watches."""
    if not (os.environ.get("CI") or os.environ.get("QUANTAGENT_TEST_CHECK_TREE") == "1"):
        return {}
    found: dict[str, tuple[int, int]] = {}
    for directory, names, files in os.walk(REPO):
        names[:] = [n for n in names if n not in _CACHE_PARTS]
        for name in names:
            relative = _inside(os.path.join(directory, name))
            if relative:
                found[relative + os.sep] = (0, 0)
        for name in files:
            relative = _inside(os.path.join(directory, name))
            if relative:
                stat = os.lstat(os.path.join(directory, name))
                found[relative] = (stat.st_mtime_ns, stat.st_size)
    return found


def differences(before: dict[str, tuple[int, int]], after: dict[str, tuple[int, int]]) -> list[str]:
    changed = [f"changed on disk: {p}" for p in sorted(after) if before.get(p) != after[p]]
    return changed + [f"removed from disk: {p}" for p in sorted(before) if p not in after]


def allow_pytest_output(config) -> None:
    """Accept what pytest itself was told to write, each by its own path."""
    paths = [config.option.basetemp]
    if config.pluginmanager.hasplugin("cacheprovider"):
        cache = config.rootpath / config.getini("cache_dir")
        paths.append(cache)
        # A new cache is built in a sibling directory and then renamed.
        _allowed_prefixes.append(str(cache.parent / "pytest-cache-files-"))
    if junit := getattr(config.option, "xmlpath", None):
        report = Path(os.path.abspath(os.path.expanduser(os.path.expandvars(junit))))
        report.parent.mkdir(parents=True, exist_ok=True)
        paths.append(report)
    for path in filter(None, paths):
        _allowed.add(os.path.abspath(path))
        _allowed_prefixes.append(os.path.abspath(path) + os.sep)


def start() -> dict[str, tuple[int, int]]:
    global _active
    before = listing()
    if not _active:
        sys.addaudithook(_hook)
        _active = True
    return before


def finish(before: dict[str, tuple[int, int]]) -> list[str]:
    global _active
    _active = False
    return violations + differences(before, listing())
