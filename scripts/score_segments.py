#!/usr/bin/env python3
"""Score the blinded window in segments, so that no score knows which halted stock will trade again.

The frozen scorer (``forward_daily_inference.py``) ranks every stock that has a bar in the sessions it is asked for,
over 420 days of history. Asked for the whole window at once, it lets a stock that trades again in June change the
scores of May. The rule (EXPERIMENT_LEDGER.md, "分数的股票范围"): the scores of a session use only stocks with a bar
between ``FIRST`` and that session. A segment ends before each session on which such a stock with older history has
its first bar in the window. Each segment is one run of the scorer from ``FIRST`` to its last session, of which only
its own sessions are kept. The limits come from the panel each time. A stock without older history needs none: it has
no row that an earlier session could read.

Used by ``fresh_blind_daily.py --rescore``, ``state_before_second_source.py`` and ``fresh_blind_status.py``.
"""
from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import pandas as pd

#: the first scored session; the books start on 2026-05-19, after their moving averages have settled
FIRST = pd.Timestamp("2026-05-08")
#: what the scorer reads before it (its ``--warmup-days``)
HISTORY = pd.Timedelta(days=420)
#: column of the score files: the last session of the run that made the row; a daily run leaves it empty
SCORED_TO = "scored_to"


def limits(panel: Path) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """The sessions of the window, and those on which a new segment begins."""
    rows = pd.read_parquet(panel, columns=["symbol", "trade_date", "close"], filters=[("trade_date", ">=", FIRST - HISTORY)])
    rows["trade_date"] = pd.to_datetime(rows["trade_date"])
    window = rows[rows["trade_date"] >= FIRST]
    sessions = pd.DatetimeIndex(window["trade_date"].unique()).sort_values()
    begins = window[window["close"] > 0].groupby("symbol")["trade_date"].min()
    older = rows.groupby("symbol")["trade_date"].min().reindex(begins.index) < begins
    return sessions, pd.DatetimeIndex(begins[older & (begins > sessions.min())].unique()).sort_values()


def score(run: Callable[..., subprocess.CompletedProcess], files: list[Path], panel: Path) -> subprocess.CompletedProcess:
    """Make the blend and the sleeve scores (``files``) of the whole window; ``run`` starts the scorer with its arguments.

    Returns the last run. When one fails it is that one, and no file is written."""
    stamp = panel.stat().st_mtime_ns
    sessions, begins = limits(panel)
    ends = [sessions[sessions < day].max() for day in begins] + [sessions.max()]
    parts: list[list[pd.DataFrame]] = [[] for _ in files]
    done = pd.Timestamp.min
    with tempfile.TemporaryDirectory(dir=files[0].parent, prefix=".segments_") as folder:
        for end in ends:
            made = [Path(folder) / f"{end:%Y%m%d}_{path.name}" for path in files]
            result = run("--start", f"{FIRST:%Y-%m-%d}", "--end", f"{end:%Y-%m-%d}",
                         "--output", str(made[0]), "--sleeve-scores-output", str(made[1]))
            if result.returncode:
                return result
            for part, path in zip(parts, made, strict=True):
                rows = pd.read_parquet(path)
                rows = rows[rows["trade_date"] > done].assign(**{SCORED_TO: end})
                if set(rows["trade_date"]) != set(sessions[(sessions > done) & (sessions <= end)]):
                    raise ValueError(f"the scorer left out sessions up to {end.date()}")
                part.append(rows)
            done = end
    if panel.stat().st_mtime_ns != stamp:
        raise ValueError("the panel changed while the window was scored")
    for path, part in zip(files, parts, strict=True):
        pd.concat(part, ignore_index=True).to_parquet(path, index=False)
    return result


def whole(path: Path) -> bool:
    """Whether nothing in the score file was made by segments."""
    return bool(_scored_to(path)[SCORED_TO].isna().all())


def not_by_segments(files: list[Path], panel: Path) -> int | None:
    """How many sessions have scores that were not made by segments, or with other limits than the panel has now.

    None if a file or the panel cannot be read, or holds nothing."""
    try:
        rows = pd.concat([_scored_to(path) for path in files]).drop_duplicates()
        if rows.empty:
            return None
        begins = limits(panel)[1]
    except (OSError, ValueError, KeyError):
        return None
    same = begins.searchsorted(rows["trade_date"], side="right") == begins.searchsorted(rows[SCORED_TO].fillna(pd.Timestamp.min), side="right")
    return int(rows.loc[~same | rows[SCORED_TO].isna(), "trade_date"].nunique())


def _scored_to(path: Path) -> pd.DataFrame:
    """The sessions of a score file with the end of the run that made them; older files have no such column."""
    return pd.read_parquet(path).reindex(columns=["trade_date", SCORED_TO]).astype("datetime64[ns]").drop_duplicates()
