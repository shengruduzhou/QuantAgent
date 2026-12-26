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
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

#: the first scored session; the books start on 2026-05-19, after their moving averages have settled
FIRST = pd.Timestamp("2026-05-08")
#: what the scorer reads before it (its ``--warmup-days``)
HISTORY = pd.Timedelta(days=420)
#: column of the score files: the last session of the run that made the row; a daily run leaves it empty
SCORED_TO = "scored_to"
#: how the folder of the unfinished parts begins; one that is killed stays behind
PARTS = ".segments_"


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
    with tempfile.TemporaryDirectory(dir=files[0].parent, prefix=PARTS) as folder:
        for end in ends:
            started = time.monotonic()
            made = [Path(folder) / f"{end:%Y%m%d}_{path.name}" for path in files]
            result = run("--start", f"{FIRST:%Y-%m-%d}", "--end", f"{end:%Y-%m-%d}",
                         "--output", str(made[0]), "--sleeve-scores-output", str(made[1]))
            if result.returncode:
                return result
            print(f"scored to {end.date()} ({ends.index(end) + 1} of {len(ends)}) in {time.monotonic() - started:.0f} s", flush=True)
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
    """How many sessions of the window have no scores made by segments, with the limits the panel has now, in every file.

    None if a file or the panel cannot be read."""
    try:
        sessions, begins = limits(panel)
        good, every = set(sessions), set(sessions)
        for path in files:
            rows = _scored_to(path)
            days, made = rows["trade_date"], rows[SCORED_TO]
            same = begins.searchsorted(days, side="right") == begins.searchsorted(made.fillna(pd.Timestamp.min), side="right")
            every |= set(days)
            good &= set(days) - set(days[made.isna() | ~same])
    except (OSError, ValueError, KeyError):
        return None
    return len(every - good) if every else None


def _scored_to(path: Path) -> pd.DataFrame:
    """The sessions of a score file with the end of the run that made them; older files have no such column."""
    return pd.read_parquet(path).reindex(columns=["trade_date", SCORED_TO]).astype("datetime64[ns]").drop_duplicates()
